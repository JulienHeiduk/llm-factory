"""
QLoRA Tutorial — Fine-Tuning in 4-bit, Compared with LoRA

Requirements: uv sync --group qlora   (on Windows, see README.md for CUDA torch)
Models: Qwen/Qwen2.5-0.5B-Instruct and Qwen/Qwen2.5-1.5B-Instruct (HuggingFace)
Hardware: NVIDIA GPU with ~5 GB of free VRAM (required, there is no CPU fallback)

QLoRA is LoRA on top of a base model stored in 4-bit. The tickets, the evaluation
and the adapter settings are imported from the LoRA tutorial, so the way the base
model is stored is the only thing that changes between two rows of the benchmark.
"""

import sys
from pathlib import Path

import bitsandbytes as bnb
import torch
from peft import PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, BitsAndBytesConfig, PrinterCallback
from trl import SFTConfig, SFTTrainer

# Same data, metric and adapter settings as the LoRA tutorial
TUTORIAL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TUTORIAL_DIR.parent / "lora" / "scripts"))
from lora_tutorial import (  # noqa: E402
    SHORT_PROMPT,
    build_training_set,
    evaluate,
    free_memory,
    lora_config,
    show,
    tokenizer,
)

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

if not torch.cuda.is_available():
    raise SystemExit("This tutorial needs an NVIDIA GPU and a CUDA build of torch.")

MODELS = {
    "0.5B": "Qwen/Qwen2.5-0.5B-Instruct",
    "1.5B": "Qwen/Qwen2.5-1.5B-Instruct",
}
OUTPUT_DIR = TUTORIAL_DIR / "outputs"
SEEDS = (0,)  # use (0, 1, 2) to see how much the scores move between runs

# bf16 is the better 16-bit format, but cards before the RTX 30 series lack it
HAS_BF16 = torch.cuda.is_bf16_supported(including_emulation=False)
HALF = torch.bfloat16 if HAS_BF16 else torch.float16


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def load_model(size, storage):
    """Load a base model stored as "float32", "16-bit" or "4-bit"."""
    if storage == "4-bit":
        config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",        # 4-bit values spaced for normal weights
            bnb_4bit_use_double_quant=True,   # also compress the scaling factors
            bnb_4bit_compute_dtype=HALF,      # weights are expanded to this to compute
        )
        return AutoModelForCausalLM.from_pretrained(
            MODELS[size], quantization_config=config, dtype=HALF, device_map={"": 0}
        )
    dtype = torch.float32 if storage == "float32" else HALF
    # device_map loads straight to the GPU, without a full copy in RAM first
    return AutoModelForCausalLM.from_pretrained(MODELS[size], dtype=dtype, device_map={"": 0})


def add_adapter(model, storage, seed=0):
    """Attach the same r=8 adapter in every case."""
    if storage == "4-bit":
        # Freezes the model and moves its non-quantized layers to float32 for stability
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    torch.manual_seed(seed)
    return get_peft_model(model, lora_config(rank=8))


def adapter_path(size, storage):
    """Folder where the benchmark saves an adapter."""
    return OUTPUT_DIR / f"{size}-{storage}"


def benchmark(size, storage, seed=0, epochs=10):
    """Train one configuration, save its adapter, and return what it cost and scored."""
    free_memory()
    model = add_adapter(load_model(size, storage), storage, seed)
    free_memory()
    torch.cuda.reset_peak_memory_stats()

    trainer = SFTTrainer(
        model=model,
        args=SFTConfig(
            output_dir=str(OUTPUT_DIR / "checkpoints"),
            num_train_epochs=epochs,
            per_device_train_batch_size=8,
            learning_rate=2e-4,
            bf16=storage != "float32" and HAS_BF16,
            fp16=storage != "float32" and not HAS_BF16,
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
    seconds = trainer.train().metrics["train_runtime"]
    peak = torch.cuda.max_memory_allocated() / 1e9

    scores, _ = evaluate(model, SHORT_PROMPT)
    model.save_pretrained(adapter_path(size, storage), save_embedding_layers=False)
    return {"seconds": seconds, "peak": peak, **scores}


def gigabytes(model):
    """Memory taken by the weights of a model."""
    return sum(p.numel() * p.element_size() for p in model.parameters()) / 1e9


# ---------------------------------------------------------------------------
# 1. What 4-bit Storage Does to a Layer
# ---------------------------------------------------------------------------


def demo_four_bit_layer():
    print("=== 1. What 4-bit Storage Does to a Layer ===\n")

    # Take one real layer of the model and quantize it
    model = load_model("0.5B", "16-bit")
    weight = model.model.layers[0].self_attn.q_proj.weight.detach().float()
    quantized, state = bnb.functional.quantize_4bit(weight, quant_type="nf4")
    restored = bnb.functional.dequantize_4bit(quantized, state).float()

    print(f"16-bit size: {weight.numel() * 2 / 1e6:.2f} MB")
    print(f" 4-bit size: {quantized.numel() * quantized.element_size() / 1e6:.2f} MB")

    # Each block of 64 weights keeps only 16 possible values
    block, block_restored = weight.flatten()[:64], restored.flatten()[:64]
    print(f"Distinct values in one block: {block.unique().numel()} -> {block_restored.unique().numel()}")
    print(f"Average error: {(weight - restored).abs().mean() / weight.abs().mean():.1%} of a typical weight")
    print(f"First weights before: {[round(v, 4) for v in block[:5].tolist()]}")
    print(f"First weights after:  {[round(v, 4) for v in block_restored[:5].tolist()]}\n")


# ---------------------------------------------------------------------------
# 2. Loading a Model in 4-bit
# ---------------------------------------------------------------------------


def demo_loading_in_four_bit():
    print("=== 2. Loading a Model in 4-bit ===\n")

    for size in MODELS:
        for storage in ("16-bit", "4-bit"):
            free_memory()
            model = load_model(size, storage)
            print(f"{size} {storage:<7} weights: {gigabytes(model):.2f} GB")
            del model

    # Not everything is quantized: the embedding table stays in 16-bit
    free_memory()
    model = load_model("0.5B", "4-bit")
    embeddings = model.get_input_embeddings().weight
    share = embeddings.numel() * embeddings.element_size() / 1e9 / gigabytes(model)
    print(f"\nEmbeddings: {embeddings.dtype}, {share:.0%} of the 4-bit 0.5B model")
    print(f"Attention:  {type(model.model.layers[0].self_attn.q_proj).__name__}\n")


# ---------------------------------------------------------------------------
# 3. Adding the Adapter
# ---------------------------------------------------------------------------


def demo_adding_the_adapter():
    print("=== 3. Adding the Adapter ===\n")

    free_memory()
    model = load_model("0.5B", "4-bit")
    before = gigabytes(model)
    model = add_adapter(model, "4-bit")
    print(f"Weights before: {before:.2f} GB, after: {gigabytes(model):.2f} GB")

    # The 4-bit weights are frozen, the adapter is trained in float32
    layer = model.base_model.model.model.layers[0].self_attn.q_proj
    print(f"Base weight: {layer.base_layer.weight.dtype}, trainable: {layer.base_layer.weight.requires_grad}")
    adapter = layer.lora_A["default"].weight
    print(f"Adapter:     {adapter.dtype}, trainable: {adapter.requires_grad}\n")


# ---------------------------------------------------------------------------
# 4. LoRA vs QLoRA
# ---------------------------------------------------------------------------


def demo_lora_vs_qlora():
    print("=== 4. LoRA vs QLoRA ===\n")

    runs = [
        ("0.5B", "float32"),  # the setup of the LoRA tutorial
        ("0.5B", "16-bit"),
        ("0.5B", "4-bit"),
        ("1.5B", "16-bit"),
        ("1.5B", "4-bit"),
    ]
    print(f"{'model':<6}{'base':<9}{'seed':<6}{'time':<7}{'peak VRAM':<11}{'queue':<8}{'priority':<10}exact")
    for size, storage in runs:
        for seed in SEEDS:
            r = benchmark(size, storage, seed)
            print(
                f"{size:<6}{storage:<9}{seed:<6}{r['seconds']:<7.0f}{r['peak']:<11.2f}"
                f"{r['queue']:<8.0%}{r['priority']:<10.0%}{r['exact']:.0%}"
            )
    print()


# ---------------------------------------------------------------------------
# 5. Using the Adapter Without 4-bit
# ---------------------------------------------------------------------------


def demo_adapter_without_four_bit():
    print("=== 5. Using the Adapter Without 4-bit ===\n")

    # The adapter was trained on 4-bit weights. Does it still work on the originals?
    for storage in ("4-bit", "16-bit"):
        free_memory()
        base = load_model("1.5B", storage)
        model = PeftModel.from_pretrained(base, adapter_path("1.5B", "4-bit"))
        scores, _ = evaluate(model, SHORT_PROMPT)
        show(f"QLoRA adapter, {storage} base", scores)
        del base, model
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    demo_four_bit_layer()
    demo_loading_in_four_bit()
    demo_adding_the_adapter()
    demo_lora_vs_qlora()
    demo_adapter_without_four_bit()
    print("All demos completed!")


if __name__ == "__main__":
    main()
