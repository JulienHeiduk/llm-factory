# Prompt Tuning — Training Virtual Tokens, Compared with LoRA and QLoRA

**Prompt tuning** ([Lester et al., 2021](https://arxiv.org/abs/2104.08691)) freezes the whole model and trains only a few **virtual tokens**: vectors placed in front of every prompt that do not belong to any word. This tutorial explains how it works, then compares it with [LoRA](../lora/README.md) and [QLoRA](../qlora/README.md) on the same ticket-routing task: training time, memory and quality.

> Needs an NVIDIA GPU with ~5 GB of free VRAM. There is no CPU fallback. Models come from HuggingFace, not Ollama.

## Prompt tuning vs LoRA vs QLoRA: what we measured

Same 144 training tickets, 10 epochs, 36 held-out tickets. Prompt tuning uses 20 virtual tokens and a learning rate of 0.1. LoRA and QLoRA use the `r=8` adapter and the `2e-4` learning rate of the earlier tutorials. Averages over several seeds on an RTX 2070 Super (8 GB).

| Model | Method | Seeds | Trainable parameters | Training time | Peak VRAM | Exact match (mean) | Exact match (range) |
|---|---|---|---|---|---|---|---|
| 0.5B | **Prompt tuning** | 3 | 17,920 | 26 s | 2.08 GB | 43% | 25% to 58% |
| 0.5B | LoRA, 16-bit | 3 | 1,081,344 | 41 s | 1.87 GB | 57% | 50% to 64% |
| 0.5B | QLoRA, 4-bit | 3 | 1,081,344 | 55 s | 1.92 GB | 52% | 47% to 61% |
| 1.5B | **Prompt tuning** | 6 | 30,720 | 40 s | 4.81 GB | 45% | 17% to 78% |
| 1.5B | LoRA, 16-bit | 6 | 2,179,072 | 50 s | 4.56 GB | 69% | 58% to 78% |
| 1.5B | QLoRA, 4-bit | 6 | 2,179,072 | 68 s | 3.67 GB | 59% | 42% to 78% |

- **Time**: prompt tuning is the fastest, about 35% faster than LoRA at 0.5B and 20% at 1.5B.
- **Memory**: no saving. Its peak is a little above LoRA's, because the gradient still flows through the whole model and every sequence is 20 tokens longer.
- **Quality**: clearly lower and much less stable. LoRA scored higher on 7 of the 9 seeds. Prompt tuning learns the queue (about 80% right) much better than the priority (about 55%).
- **The comparison favours prompt tuning a little**: its learning rate was picked on the held-out tickets, and it still came last. The original paper only saw prompt tuning catch up on models of about 10B parameters.
- **The learning rate is fragile.** At LoRA's `2e-4` nothing is learned. `0.3` was best at 0.5B and collapsed at 1.5B. `0.1` was the only value tried that worked at both sizes.
- **Batching needs care.** Left padding lands between the virtual tokens and the prompt and changes the answers, so prompt tuning is scored one ticket at a time. LoRA is not affected.

## Which one?

| Your situation | Use |
|---|---|
| The model fits in 16-bit on your GPU | LoRA |
| It does not fit | QLoRA |
| A very large model, or many tasks on one frozen model, where each task file must be tiny (72 KB here) | Prompt tuning, and evaluate it against LoRA |

## Contents

| Path | What it is |
|---|---|
| [`notebooks/prompt-tuning-tutorial.ipynb`](notebooks/prompt-tuning-tutorial.ipynb) | The tutorial, 5 sections, runs top-to-bottom |
| [`scripts/prompt_tuning_tutorial.py`](scripts/prompt_tuning_tutorial.py) | Same content as `demo_*()` functions, `main()` runs them in order |
| `outputs/` | The trained virtual tokens and adapters, created by a run (gitignored) |

The data, evaluation, model loading and the LoRA and QLoRA runs are imported from [`../lora/scripts/lora_tutorial.py`](../lora/scripts/lora_tutorial.py) and [`../qlora/scripts/qlora_tutorial.py`](../qlora/scripts/qlora_tutorial.py). Changing them there changes all three tutorials.

## How to run

**Linux**

```bash
uv sync --group prompt-tuning
uv run python fine-tuning/prompt-tuning/scripts/prompt_tuning_tutorial.py    # whole script
uv run jupyter lab                                                           # or the notebook
```

**Windows.** PyPI only ships a CPU build of torch for Windows, so replace it with a CUDA one. The [LoRA README](../lora/README.md#how-to-run) explains why the suffix and `--no-sync` matter.

```bash
uv sync --group prompt-tuning
uv pip install "torch==2.13.0+cu126" --index-url https://download.pytorch.org/whl/cu126
uv run --no-sync python fine-tuning/prompt-tuning/scripts/prompt_tuning_tutorial.py
uv run --no-sync jupyter lab
```

A full run trains eight models in about 7 minutes on an RTX 2070 Super. Have about 5 GB of RAM free as well, because loading the 1.5B model briefly needs it. To reproduce the averages above, change `SEEDS` in the script.

## Sections

1. **A Prompt Is a List of Vectors** — what the model actually receives, and why any vector can be fed in
2. **Adding Virtual Tokens with PEFT** — `PromptTuningConfig`, the size against LoRA, and the padding trap
3. **Training: the Learning Rate** — why LoRA's learning rate learns nothing here
4. **Prompt Tuning vs LoRA vs QLoRA** — the benchmark
5. **What the Virtual Tokens Learned** — file size, and how far the trained vectors are from real words
