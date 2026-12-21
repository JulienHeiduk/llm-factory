"""
LoRA Tutorial — Fine-Tuning Qwen2.5-0.5B with PEFT and TRL

Requirements: uv sync --group lora   (on Windows, see README.md for CUDA torch)
Model: Qwen/Qwen2.5-0.5B-Instruct (downloaded from HuggingFace on first run)
Hardware: NVIDIA GPU with ~4 GB of free VRAM; falls back to CPU, much slower

The task is routing support tickets to made-up house codes such as `FIN/P1`.
The base model cannot know those codes, so any improvement comes from training.
Accuracy is measured on hand-written tickets that share no template with the
training set, before and after fine-tuning.
"""

import copy
import gc
import random
import re
from pathlib import Path

import torch
from datasets import Dataset, disable_progress_bars
from peft import LoraConfig, PeftModel, get_peft_model
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer, PrinterCallback
from transformers.utils import logging as hf_logging
from trl import SFTConfig, SFTTrainer

# ---------------------------------------------------------------------------
# Model setup
# ---------------------------------------------------------------------------

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs"

# Keep the output readable: no progress bars, errors only
disable_progress_bars()
hf_logging.disable_progress_bar()
hf_logging.set_verbosity_error()

tokenizer = AutoTokenizer.from_pretrained(MODEL)
tokenizer.padding_side = "left"  # batched generation needs prompts flush right


def load_base():
    """Load a fresh base model. float32 is slower than bf16 but runs anywhere."""
    return AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(DEVICE)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

SHORT_PROMPT = "Route the support ticket."

RULES_PROMPT = """Route the support ticket. Reply with only QUEUE/PRIORITY, for example LOG/P2.
QUEUE: FIN = payments and invoices, LOG = delivery, ENG = bugs and crashes, IAM = login and access.
PRIORITY: P1 = customer is blocked or has a deadline, P3 = no rush, P2 = everything else."""

ISSUES = {
    "FIN": [
        "I was charged twice this month.",
        "My refund has not arrived.",
        "The invoice shows the wrong VAT number.",
        "My card was declined at checkout.",
        "The discount code was not applied to my bill.",
        "I need a copy of last month's receipt.",
    ],
    "LOG": [
        "My parcel has not arrived.",
        "The tracking page has not updated for days.",
        "The courier delivered the wrong box.",
        "My order was sent to my old address.",
        "The package arrived damaged.",
        "One item is missing from the shipment.",
    ],
    "ENG": [
        "The app crashes when I open settings.",
        "The export button does nothing.",
        "The dashboard shows a 500 error.",
        "Search returns no results since the update.",
        "Uploading a photo freezes the page.",
        "The report is generated with empty columns.",
    ],
    "IAM": [
        "I cannot log in to my account.",
        "The password reset email never comes.",
        "My two-factor code is rejected.",
        "My account is locked.",
        "A new colleague needs access to our workspace.",
        "I need to change the email address I sign in with.",
    ],
}

URGENCY = {
    "P1": [
        "I am completely blocked.",
        "I have a deadline today.",
        "Our whole team is stuck until this is fixed.",
        "I need this solved within the hour.",
    ],
    "P2": ["", "Can you help?", "Please look into it.", "What should I do?"],
    "P3": [
        "No rush.",
        "Whenever you have time.",
        "It is not urgent.",
        "Next week is fine.",
    ],
}

# Hand-written, never used for training: three tickets per queue and priority.
EVAL_TICKETS = [
    ("You billed me for a plan I cancelled and now my account is overdrawn, fix it right now!", "FIN/P1"),
    ("Our accountant closes the books tonight and the March invoice is still missing.", "FIN/P1"),
    ("Payment keeps failing and we can't buy the licences we need to start work this morning.", "FIN/P1"),
    ("There is a 12 euro fee on my statement that I don't recognise.", "FIN/P2"),
    ("I paid for the annual plan but was billed monthly.", "FIN/P2"),
    ("The total on my bill doesn't match the price on your website.", "FIN/P2"),
    ("Could you add our purchase order number to future invoices? Take your time.", "FIN/P3"),
    ("Just curious whether I can switch to paying by bank transfer at some point.", "FIN/P3"),
    ("Small thing, the company name on my receipt has a typo. Happy to wait.", "FIN/P3"),
    ("The wedding is tomorrow and the dress still hasn't been delivered!", "LOG/P1"),
    ("Production has stopped because the spare part you shipped is not here.", "LOG/P1"),
    ("I leave the country in three hours and the driver never showed up with my order.", "LOG/P1"),
    ("I received somebody else's shoes.", "LOG/P2"),
    ("It says delivered but there is nothing on my doorstep.", "LOG/P2"),
    ("The box was open and soaking wet when the postman handed it over.", "LOG/P2"),
    ("Could future deliveries go to my neighbour? No hurry at all.", "LOG/P3"),
    ("The spare cable wasn't in the parcel, but I can live without it for a month.", "LOG/P3"),
    ("When you get a moment, can you tell me which carrier you use?", "LOG/P3"),
    ("Your API has been down since 9 and none of our customers can order.", "ENG/P1"),
    ("The editor just wiped my slides and I present in twenty minutes!", "ENG/P1"),
    ("Nothing loads on any of our machines, work has come to a halt.", "ENG/P1"),
    ("The calendar displays every meeting one hour late.", "ENG/P2"),
    ("Charts turn black when I switch to dark mode.", "ENG/P2"),
    ("Copy and paste stopped working in the latest version.", "ENG/P2"),
    ("There's a tiny glitch in the menu animation, fix it whenever.", "ENG/P3"),
    ("Low priority: the tooltip on the save icon is cut off.", "ENG/P3"),
    ("The logo looks blurry on my screen, not a big deal.", "ENG/P3"),
    ("Nobody in the office can sign in and the audit starts in ten minutes.", "IAM/P1"),
    ("I'm locked out and have to submit my tax form before midnight.", "IAM/P1"),
    ("The admin left, we have no credentials and the shop is closed until we get in.", "IAM/P1"),
    ("It says my username does not exist.", "IAM/P2"),
    ("I got a new phone and the authenticator no longer works.", "IAM/P2"),
    ("My permissions changed and I can't see the shared folder any more.", "IAM/P2"),
    ("Please remove a former employee's account sometime this month.", "IAM/P3"),
    ("I'd like to rename my user profile, it can wait.", "IAM/P3"),
    ("At your convenience, could you give our intern read-only rights?", "IAM/P3"),
]


def build_training_set(seed=0):
    """Combine every issue with every priority, twice, as prompt/completion pairs."""
    rng = random.Random(seed)
    rows = []
    for queue, issues in ISSUES.items():
        for issue in issues:
            for priority, phrases in URGENCY.items():
                for phrase in rng.sample(phrases, 2):
                    parts = [issue, phrase]
                    rng.shuffle(parts)
                    ticket = " ".join(p for p in parts if p)
                    rows.append({
                        "prompt": [
                            {"role": "system", "content": SHORT_PROMPT},
                            {"role": "user", "content": ticket},
                        ],
                        "completion": [
                            {"role": "assistant", "content": f"{queue}/{priority}"},
                        ],
                    })
    rng.shuffle(rows)
    return Dataset.from_list(rows)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


@torch.no_grad()
def generate(model, conversations, max_new_tokens=16):
    """Greedy, batched generation. Returns only the newly generated text."""
    model.eval()
    texts = [
        tokenizer.apply_chat_template(c, tokenize=False, add_generation_prompt=True)
        for c in conversations
    ]
    inputs = tokenizer(texts, return_tensors="pt", padding=True).to(DEVICE)
    output = model.generate(
        **inputs, max_new_tokens=max_new_tokens,
        do_sample=False, temperature=None, top_p=None, top_k=None,
    )
    new_tokens = output[:, inputs["input_ids"].shape[1]:]
    return [t.strip() for t in tokenizer.batch_decode(new_tokens, skip_special_tokens=True)]


def evaluate(model, system_prompt):
    """Score the model on the held-out tickets. Returns (scores, answers)."""
    conversations = [
        [{"role": "system", "content": system_prompt}, {"role": "user", "content": t}]
        for t, _ in EVAL_TICKETS
    ]
    answers = generate(model, conversations)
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


def show(name, scores):
    """Print one row of scores."""
    print(f"{name:<28}" + "  ".join(f"{k} {v:>4.0%}" for k, v in scores.items()))


def lora_config(rank):
    """LoRA on the attention projections, with the scale alpha/r fixed at 2."""
    return LoraConfig(
        r=rank,
        lora_alpha=2 * rank,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        task_type="CAUSAL_LM",
    )


def train(model, epochs=10):
    """Fine-tune the adapter. TRL computes the loss on the completion only."""
    trainer = SFTTrainer(
        model=model,
        args=SFTConfig(
            output_dir=str(OUTPUT_DIR / "checkpoints"),
            num_train_epochs=epochs,
            per_device_train_batch_size=8,
            learning_rate=2e-4,
            logging_steps=20,
            disable_tqdm=True,
            save_strategy="no",
            report_to="none",
            bf16=False,                    # TRL turns this on by default
            gradient_checkpointing=False,  # the model is small enough without it
            seed=0,
        ),
        train_dataset=build_training_set(),
        processing_class=tokenizer,
    )
    trainer.remove_callback(PrinterCallback)  # section 4 prints the losses itself
    trainer.train()
    return trainer


def free_memory():
    """Release GPU memory held by models that were just deleted."""
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# 1. LoRA from Scratch
# ---------------------------------------------------------------------------


class LoRALinear(nn.Module):
    """A frozen linear layer plus a trainable low-rank update B @ A."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.A = nn.Parameter(torch.randn(rank, base.in_features) / rank**0.5)
        self.B = nn.Parameter(torch.zeros(base.out_features, rank))
        self.scale = alpha / rank

    def forward(self, x):
        return self.base(x) + self.scale * (x @ self.A.T @ self.B.T)

    def merge(self) -> nn.Linear:
        """Fold the update into a copy of the frozen weight."""
        merged = copy.deepcopy(self.base)
        merged.weight.data += self.scale * (self.B @ self.A)
        return merged


def demo_lora_from_scratch():
    print("=== 1. LoRA from Scratch ===\n")

    torch.manual_seed(0)
    layer = LoRALinear(nn.Linear(896, 896, bias=False), rank=8, alpha=16)
    x = torch.randn(4, 896)

    # B starts at zero, so the wrapped layer begins as an exact copy of the base
    print(f"Same output at init: {torch.equal(layer(x), layer.base(x))}")

    frozen = layer.base.weight.numel()
    trainable = layer.A.numel() + layer.B.numel()
    print(f"Frozen: {frozen:,}  Trainable: {trainable:,} ({trainable / frozen:.1%})")

    # Train it for a few steps on a random target: only A and B move
    before = layer.base.weight.clone()
    target = torch.randn(4, 896)
    optimizer = torch.optim.AdamW([layer.A, layer.B], lr=1e-2)
    for step in range(51):
        loss = nn.functional.mse_loss(layer(x), target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 25 == 0:
            print(f"  step {step:>2}: loss {loss.item():.4f}")
    print(f"Base weight untouched: {torch.equal(before, layer.base.weight)}")

    # The update is just a matrix, so it can be added to the base weight
    same = torch.allclose(layer(x), layer.merge()(x), atol=1e-4)
    print(f"Merged layer gives the same output: {same}\n")


# ---------------------------------------------------------------------------
# 2. Dataset & Baseline
# ---------------------------------------------------------------------------


def demo_dataset_and_baseline():
    print("=== 2. Dataset & Baseline ===\n")

    dataset = build_training_set()
    print(f"{len(dataset)} training tickets, {len(EVAL_TICKETS)} held-out tickets")
    for row in dataset.select(range(3)):
        print(f"  {row['prompt'][1]['content']}  ->  {row['completion'][0]['content']}")

    # The fair comparison is not only the bare model, but also the model given the rules
    model = load_base()
    results = {}
    results["base, short prompt"], answers = evaluate(model, SHORT_PROMPT)
    results["base, rules in prompt"], ruled_answers = evaluate(model, RULES_PROMPT)

    print(f"\nTicket: {EVAL_TICKETS[0][0]}")
    print(f"  Expected:        {EVAL_TICKETS[0][1]}")
    print(f"  Short prompt:    {answers[0]!r}")
    print(f"  Rules in prompt: {ruled_answers[0]!r}\n")
    for name, scores in results.items():
        show(name, scores)
    print()
    return model, results


# ---------------------------------------------------------------------------
# 3. Adding LoRA with PEFT
# ---------------------------------------------------------------------------


def demo_adding_lora(model):
    print("=== 3. Adding LoRA with PEFT ===\n")

    torch.manual_seed(0)
    model = get_peft_model(model, lora_config(rank=8))
    model.print_trainable_parameters()

    # Same structure as section 1: a frozen base layer with A and B beside it
    print(model.base_model.model.model.layers[0].self_attn.q_proj)
    print()
    return model


# ---------------------------------------------------------------------------
# 4. Training
# ---------------------------------------------------------------------------


def demo_training(model):
    print("=== 4. Training ===\n")

    trainer = train(model)
    for log in trainer.state.log_history:
        if "loss" in log:
            print(f"  step {log['step']:>3}: loss {log['loss']:.4f}")
    print(f"Took {trainer.state.log_history[-1]['train_runtime']:.0f}s on {DEVICE}")
    if DEVICE == "cuda":
        print(f"Peak VRAM: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    print()


# ---------------------------------------------------------------------------
# 5. Evaluation
# ---------------------------------------------------------------------------


def demo_evaluation(model, results):
    print("=== 5. Evaluation ===\n")

    results["LoRA r=8, short prompt"], answers = evaluate(model, SHORT_PROMPT)
    for name, scores in results.items():
        show(name, scores)

    print("\nMistakes:")
    for answer, (ticket, expected) in zip(answers, EVAL_TICKETS):
        if answer != expected:
            print(f"  expected {expected}, got {answer}: {ticket}")

    # Did training on one narrow task leak into everything else?
    questions = [
        "What is the capital of Italy?",
        "Write a one-sentence tip for sleeping better.",
        "My parcel is late. Write a polite one-sentence email to the shop.",
    ]
    conversations = [[{"role": "user", "content": q}] for q in questions]
    tuned = generate(model, conversations, max_new_tokens=50)
    with model.disable_adapter():
        original = generate(model, conversations, max_new_tokens=50)
    print("\nOff-task prompts:")
    for question, off, on in zip(questions, original, tuned):
        print(f"  Q: {question}\n    adapter off: {off}\n    adapter on:  {on}")
    print()


# ---------------------------------------------------------------------------
# 6. Saving, Reloading & Merging
# ---------------------------------------------------------------------------


def demo_saving_and_merging(model):
    print("=== 6. Saving, Reloading & Merging ===\n")

    adapter_dir = OUTPUT_DIR / "ticket-router"
    # The embeddings are unchanged, so there is no need to check whether to save them
    model.save_pretrained(adapter_dir, save_embedding_layers=False)
    adapter_mb = (adapter_dir / "adapter_model.safetensors").stat().st_size / 1e6
    base_mb = sum(p.numel() for n, p in model.named_parameters() if "lora_" not in n) * 4 / 1e6
    print(f"Adapter on disk: {adapter_mb:.1f} MB (base model in float32: {base_mb:,.0f} MB)")

    # An adapter is useless alone: load the base first, then attach it
    reloaded = PeftModel.from_pretrained(load_base(), adapter_dir)
    scores, answers = evaluate(reloaded, SHORT_PROMPT)
    show("reloaded adapter", scores)

    # Merging gives back a plain transformers model, with no PEFT needed to run it
    merged = reloaded.merge_and_unload()
    scores, merged_answers = evaluate(merged, SHORT_PROMPT)
    show("merged model", scores)
    print(f"{type(merged).__name__}, identical answers: {answers == merged_answers}\n")


# ---------------------------------------------------------------------------
# 7. Choosing the Rank
# ---------------------------------------------------------------------------


def demo_choosing_the_rank(results):
    print("=== 7. Choosing the Rank ===\n")

    for rank in (1, 64):
        torch.manual_seed(0)
        candidate = get_peft_model(load_base(), lora_config(rank))
        trainable, _ = candidate.get_nb_trainable_parameters()
        train(candidate)
        name = f"LoRA r={rank}, short prompt"
        results[name], _ = evaluate(candidate, SHORT_PROMPT)
        print(f"r={rank}: {trainable:,} trainable parameters")
        del candidate
        free_memory()

    print()
    for name, scores in results.items():
        show(name, scores)
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    demo_lora_from_scratch()
    model, results = demo_dataset_and_baseline()
    model = demo_adding_lora(model)
    demo_training(model)
    demo_evaluation(model, results)
    demo_saving_and_merging(model)
    del model
    free_memory()
    demo_choosing_the_rank(results)
    print("All demos completed!")


if __name__ == "__main__":
    main()
