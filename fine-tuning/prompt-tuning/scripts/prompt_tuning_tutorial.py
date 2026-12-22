"""
Prompt Tuning Tutorial — Training Virtual Tokens, Compared with LoRA and QLoRA

Requirements: uv sync --group prompt-tuning   (on Windows, see README.md for CUDA torch)
Models: Qwen/Qwen2.5-0.5B-Instruct and Qwen/Qwen2.5-1.5B-Instruct (HuggingFace)
Hardware: NVIDIA GPU with ~5 GB of free VRAM (required, there is no CPU fallback)

Prompt tuning freezes the whole model and trains only a few "virtual tokens":
vectors placed in front of the prompt that do not belong to any word. The tickets,
the evaluation and the LoRA and QLoRA runs are imported from the two earlier
tutorials, so the three methods are measured the same way.
"""

import re
import sys
from pathlib import Path

import torch
from peft import PeftModel, PromptTuningConfig, get_peft_model
from transformers import PrinterCallback
from trl import SFTConfig, SFTTrainer

# Same data, metric and LoRA/QLoRA runs as the two earlier tutorials
TUTORIAL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TUTORIAL_DIR.parent / "lora" / "scripts"))
sys.path.insert(0, str(TUTORIAL_DIR.parent / "qlora" / "scripts"))
from lora_tutorial import (  # noqa: E402
    EVAL_TICKETS,
    RULES_PROMPT,
    SHORT_PROMPT,
    build_training_set,
    free_memory,
    generate,
    lora_config,
    tokenizer,
)
import qlora_tutorial  # noqa: E402
from qlora_tutorial import HAS_BF16, load_model  # noqa: E402
from qlora_tutorial import benchmark as lora_benchmark  # noqa: E402

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

OUTPUT_DIR = TUTORIAL_DIR / "outputs"
qlora_tutorial.OUTPUT_DIR = OUTPUT_DIR  # the LoRA and QLoRA runs save their adapters here too
SEEDS = (0,)  # use (0, 1, 2) to see how much the scores move between runs
VIRTUAL_TOKENS = 20
LEARNING_RATE = 0.1  # about 500 times LoRA's 2e-4, see section 3


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def prompt_config(tokens=VIRTUAL_TOKENS):
    """Virtual tokens that start as random vectors."""
    return PromptTuningConfig(task_type="CAUSAL_LM", num_virtual_tokens=tokens)


def evaluate_unpadded(model, system_prompt=SHORT_PROMPT):
    """Same scores as the LoRA tutorial's evaluate(), one ticket at a time.

    Batching pads the shorter prompts on the left, which puts the padding between
    the virtual tokens and the prompt and shifts their positions (section 2).
    """
    answers = [
        generate(model, [[{"role": "system", "content": system_prompt}, {"role": "user", "content": t}]])[0]
        for t, _ in EVAL_TICKETS
    ]
    hits = {"format": 0, "queue": 0, "priority": 0, "exact": 0}
    for answer, (_, expected) in zip(answers, EVAL_TICKETS):
        match = re.fullmatch(r"(FIN|LOG|ENG|IAM)/(P[123])", answer)
        if match:
            queue, priority = expected.split("/")
            hits["format"] += 1
            hits["queue"] += match[1] == queue
            hits["priority"] += match[2] == priority
            hits["exact"] += answer == expected
    return {k: v / len(EVAL_TICKETS) for k, v in hits.items()}, answers


def train_prompt(model, learning_rate=LEARNING_RATE, seed=0, epochs=10):
    """Train the virtual tokens with the same trainer settings as the LoRA runs."""
    trainer = SFTTrainer(
        model=model,
        args=SFTConfig(
            output_dir=str(OUTPUT_DIR / "checkpoints"),
            num_train_epochs=epochs,
            per_device_train_batch_size=8,
            learning_rate=learning_rate,
            bf16=HAS_BF16,
            fp16=not HAS_BF16,
            gradient_checkpointing=False,
            disable_tqdm=True,
            save_strategy="no",
            report_to="none",
            seed=seed,
        ),
        train_dataset=build_training_set(),
        processing_class=tokenizer,
    )
    trainer.remove_callback(PrinterCallback)
    return trainer.train().metrics["train_runtime"]


def prompt_path(size):
    """Folder where the benchmark saves the virtual tokens."""
    return OUTPUT_DIR / f"{size}-prompt"


def prompt_benchmark(size, seed=0):
    """Train virtual tokens on a 16-bit base, save them, and return cost and scores."""
    free_memory()
    torch.manual_seed(seed)
    model = get_peft_model(load_model(size, "16-bit"), prompt_config())
    free_memory()
    torch.cuda.reset_peak_memory_stats()
    seconds = train_prompt(model, seed=seed)
    peak = torch.cuda.max_memory_allocated() / 1e9
    scores, _ = evaluate_unpadded(model)
    model.save_pretrained(prompt_path(size))
    return {"seconds": seconds, "peak": peak, **scores}


def nearest_words(vectors, table):
    """Cosine similarity of each vector to its closest row of the embedding table."""
    vectors = torch.nn.functional.normalize(vectors.float(), dim=-1)
    table = torch.nn.functional.normalize(table.float(), dim=-1)
    return (vectors @ table.T).max(dim=-1)


def print_row(method, size, seed, r):
    print(
        f"{method:<15}{size:<6}{seed:<6}{r['seconds']:<7.0f}{r['peak']:<11.2f}"
        f"{r['queue']:<8.0%}{r['priority']:<10.0%}{r['exact']:.0%}"
    )


# ---------------------------------------------------------------------------
# 1. A Prompt Is a List of Vectors
# ---------------------------------------------------------------------------


def demo_prompt_is_vectors():
    print("=== 1. A Prompt Is a List of Vectors ===\n")

    model = load_model("0.5B", "16-bit").requires_grad_(False)  # no training here
    embeddings = model.get_input_embeddings()
    ids = tokenizer(RULES_PROMPT, return_tensors="pt").input_ids.to(model.device)

    # The model never sees words: each token id is replaced by a row of this table
    vectors = embeddings(ids)
    print(f"Embedding table: {embeddings.weight.shape[0]:,} tokens x {embeddings.weight.shape[1]} numbers")
    print(f"The rules prompt: {ids.shape[1]} tokens -> vectors of shape {tuple(vectors.shape[1:])}")

    # Passing the vectors directly gives the same prediction as passing the ids
    from_ids = model(input_ids=ids).logits[0, -1]
    from_vectors = model(inputs_embeds=vectors).logits[0, -1]
    print(f"Same next-token scores from ids or vectors: {torch.allclose(from_ids, from_vectors)}")

    # Any vector can be fed in, including ones that are no word at all
    random_vector = torch.randn_like(vectors[0, 0]) * embeddings.weight.std()
    best, ids = nearest_words(random_vector[None], embeddings.weight)
    print(f"Closest word to a random vector: {tokenizer.decode(ids[0])!r}, "
          f"cosine similarity {best[0]:.2f}\n")


# ---------------------------------------------------------------------------
# 2. Adding Virtual Tokens with PEFT
# ---------------------------------------------------------------------------


def demo_adding_virtual_tokens():
    print("=== 2. Adding Virtual Tokens with PEFT ===\n")

    free_memory()
    base = load_model("0.5B", "16-bit")
    torch.manual_seed(0)
    model = get_peft_model(base, prompt_config())
    model.print_trainable_parameters()
    print(f"Trainable table: {tuple(model.prompt_encoder['default'].embedding.weight.shape)}")

    # For comparison, the r=8 LoRA adapter of the earlier tutorials on the same model
    lora = get_peft_model(load_model("0.5B", "16-bit"), lora_config(rank=8))
    lora_trainable, _ = lora.get_nb_trainable_parameters()
    tokens_trainable, _ = model.get_nb_trainable_parameters()
    print(f"LoRA r=8 trains {lora_trainable:,} parameters, {lora_trainable / tokens_trainable:.0f}x more\n")
    del lora
    free_memory()

    # Batching pads short prompts on the left, which lands between the virtual tokens
    # and the ticket. LoRA does not mind, virtual tokens do.
    texts = [
        tokenizer.apply_chat_template(
            [{"role": "system", "content": SHORT_PROMPT}, {"role": "user", "content": t}],
            tokenize=False, add_generation_prompt=True,
        )
        for t in ("My account is locked.", "The courier delivered the wrong box and nobody answers the phone.")
    ]
    model.eval()
    with torch.no_grad():
        alone = tokenizer(texts[:1], return_tensors="pt").to(model.device)
        batch = tokenizer(texts, return_tensors="pt", padding=True).to(model.device)
        logits_alone = model(**alone).logits[0, -1].float()
        logits_batch = model(**batch).logits[0, -1].float()
    pads = int((batch["attention_mask"][0] == 0).sum())
    print(f"Short ticket batched with a long one gets {pads} padding tokens")
    print(f"Largest change in its next-token scores: {(logits_alone - logits_batch).abs().max():.2f}")
    print("So prompt tuning is evaluated one ticket at a time here.\n")
    return model


# ---------------------------------------------------------------------------
# 3. Training: the Learning Rate
# ---------------------------------------------------------------------------


def demo_learning_rate(model):
    print("=== 3. Training: the Learning Rate ===\n")

    # 20 vectors are all the model can change, so each step must move them far
    for learning_rate in (2e-4, LEARNING_RATE):
        free_memory()
        torch.manual_seed(0)
        candidate = model if learning_rate == LEARNING_RATE else get_peft_model(
            load_model("0.5B", "16-bit"), prompt_config()
        )
        seconds = train_prompt(candidate, learning_rate=learning_rate)
        scores, answers = evaluate_unpadded(candidate)
        print(f"learning rate {learning_rate:<7}: exact {scores['exact']:.0%}, "
              f"queue {scores['queue']:.0%}, priority {scores['priority']:.0%} ({seconds:.0f}s)")
        print(f"  first answers: {answers[:4]}")
        if candidate is not model:
            del candidate
    print()


# ---------------------------------------------------------------------------
# 4. Prompt Tuning vs LoRA vs QLoRA
# ---------------------------------------------------------------------------


def demo_benchmark():
    print("=== 4. Prompt Tuning vs LoRA vs QLoRA ===\n")

    print(f"{'method':<15}{'model':<6}{'seed':<6}{'time':<7}{'peak VRAM':<11}{'queue':<8}{'priority':<10}exact")
    for size in ("0.5B", "1.5B"):
        for seed in SEEDS:
            print_row("prompt tuning", size, seed, prompt_benchmark(size, seed))
            print_row("LoRA", size, seed, lora_benchmark(size, "16-bit", seed))
            print_row("QLoRA", size, seed, lora_benchmark(size, "4-bit", seed))
    print()


# ---------------------------------------------------------------------------
# 5. What the Virtual Tokens Learned
# ---------------------------------------------------------------------------


@torch.no_grad()
def demo_what_was_learned():
    print("=== 5. What the Virtual Tokens Learned ===\n")

    folder = prompt_path("0.5B")
    size_kb = (folder / "adapter_model.safetensors").stat().st_size / 1e3
    lora_kb = (OUTPUT_DIR / "0.5B-16-bit" / "adapter_model.safetensors").stat().st_size / 1e3
    print(f"Saved virtual tokens: {size_kb:.0f} KB on disk (the LoRA adapter of section 4: {lora_kb:,.0f} KB)")

    free_memory()
    model = PeftModel.from_pretrained(load_model("0.5B", "16-bit"), folder)
    scores, _ = evaluate_unpadded(model)
    print(f"Reloaded: exact {scores['exact']:.0%}")

    # Is each trained vector close to a real word?
    table = model.get_input_embeddings().weight
    learned = model.get_prompt_embedding_to_save("default").to(table.device)
    best, ids = nearest_words(learned, table)
    words = [tokenizer.decode(i) for i in ids]
    print("Closest word to each virtual token, with its cosine similarity:")
    # ascii() keeps non-Latin tokens printable on any console
    print("  " + ", ".join(f"{ascii(w)} {s:.2f}" for w, s in zip(words, best.tolist())))

    # Real words sit at similarity 1 with themselves; here is how close words get to each other
    rows = torch.randperm(table.shape[0], generator=torch.Generator().manual_seed(0))[:200]
    normal = torch.nn.functional.normalize(table.float(), dim=-1)
    second = (normal[rows.to(table.device)] @ normal.T).topk(2, dim=-1).values[:, 1]
    print(f"For comparison, a real token's closest other token: {second.median():.2f} (median)\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    demo_prompt_is_vectors()
    model = demo_adding_virtual_tokens()
    demo_learning_rate(model)
    del model
    demo_benchmark()
    demo_what_was_learned()
    print("All demos completed!")


if __name__ == "__main__":
    main()
