# QLoRA — Fine-Tuning in 4-bit, Compared with LoRA

**QLoRA** ([Dettmers et al., 2023](https://arxiv.org/abs/2305.14314)) is LoRA on top of a base model stored in 4-bit. This tutorial explains how it works, then compares it with plain LoRA on the ticket-routing task of the [LoRA tutorial](../lora/README.md): training time, memory and quality.

> Needs an NVIDIA GPU with ~5 GB of free VRAM. There is no CPU fallback. Models come from HuggingFace, not Ollama.

## LoRA vs QLoRA: what we measured

Same tickets, adapter (`r=8`), learning rate and 10 epochs. Averages over several seeds on an RTX 2070 Super (8 GB); exact match is on 36 held-out tickets.

| Model | Base stored in | Seeds | Training time | Peak VRAM | Exact match (mean) | Exact match (range) |
|---|---|---|---|---|---|---|
| 0.5B | float32 | 3 | 39 s | 3.27 GB | 61% | 56% to 69% |
| 0.5B | 16-bit | 3 | 41 s | 1.87 GB | 57% | 50% to 64% |
| 0.5B | **4-bit (QLoRA)** | 3 | 55 s | 1.92 GB | 52% | 47% to 61% |
| 1.5B | 16-bit | 6 | 50 s | 4.56 GB | 69% | 58% to 78% |
| 1.5B | **4-bit (QLoRA)** | 6 | 68 s | 3.67 GB | 59% | 42% to 78% |

Compare the 4-bit rows with the 16-bit ones. The float32 row is the setup of the LoRA tutorial, and differs in more than storage.

- **Time**: QLoRA is about 35% slower at both sizes.
- **Memory**: no gain at 0.5B, about 20% off the peak at 1.5B. The gain grows with the model.
- **Quality**: lower on average, but not proven. At 1.5B, each method wins on three of the six seeds.
- **Changing the base hurts.** A QLoRA adapter moved to the 16-bit base falls from 59% to 40% on average, and all six got worse. The reverse swap hurts too. Evaluate on the exact setup you will deploy.

## Which one?

| Your situation | Use |
|---|---|
| The model fits in 16-bit on your GPU | LoRA: faster, and no quality given up |
| It does not fit | QLoRA |
| You will serve in 16-bit | LoRA if you can. Otherwise, evaluate the QLoRA adapter on the 16-bit base |
| It still does not fit in 4-bit | A smaller model, or `gradient_checkpointing` |

## Contents

| Path | What it is |
|---|---|
| [`notebooks/qlora-tutorial.ipynb`](notebooks/qlora-tutorial.ipynb) | The tutorial, 5 sections, runs top-to-bottom |
| [`scripts/qlora_tutorial.py`](scripts/qlora_tutorial.py) | Same content as `demo_*()` functions, `main()` runs them in order |
| `outputs/` | The trained adapters, created by a run (gitignored) |

The data, evaluation and adapter settings are imported from [`../lora/scripts/lora_tutorial.py`](../lora/scripts/lora_tutorial.py). Changing them there changes both tutorials.

## How to run

**Linux**

```bash
uv sync --group qlora
uv run python fine-tuning/qlora/scripts/qlora_tutorial.py    # whole script
uv run jupyter lab                                           # or the notebook
```

**Windows.** PyPI only ships a CPU build of torch for Windows, so replace it with a CUDA one. The [LoRA README](../lora/README.md#how-to-run) explains why the suffix and `--no-sync` matter.

```bash
uv sync --group qlora
uv pip install "torch==2.13.0+cu126" --index-url https://download.pytorch.org/whl/cu126
uv run --no-sync python fine-tuning/qlora/scripts/qlora_tutorial.py
uv run --no-sync jupyter lab
```

A full run trains five models in about 6 minutes on an RTX 2070 Super. Have about 5 GB of RAM free as well, because loading the 1.5B model briefly needs it. To reproduce the averages above, change `SEEDS` in the script.

## Sections

1. **What 4-bit Storage Does to a Layer** — quantize one real layer and look at the error
2. **Loading a Model in 4-bit** — `BitsAndBytesConfig`, and what is not quantized
3. **Adding the Adapter** — `prepare_model_for_kbit_training()`
4. **LoRA vs QLoRA** — the benchmark
5. **Using the Adapter Without 4-bit** — what happens when the base changes
