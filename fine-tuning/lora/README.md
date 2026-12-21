# LoRA — Fine-Tuning with Small Adapters

Fine-tuning Qwen2.5-0.5B with **LoRA** ([Hu et al., 2021](https://arxiv.org/abs/2106.09685)), using [PEFT](https://huggingface.co/docs/peft) and [TRL](https://huggingface.co/docs/trl). The model learns to route support tickets to made-up house codes such as `FIN/P1`, and is scored on hand-written tickets before and after training.

> Loads the model from HuggingFace, not Ollama. An NVIDIA GPU with ~4 GB of free VRAM is recommended; it falls back to CPU, much slower.

## Why LoRA?

**The problem it addresses.** Full fine-tuning updates every weight, so you hold gradients and optimizer states for the whole model in memory, and each task leaves you with another full-size copy.

**What it gives you.** The base model stays frozen and a small low-rank correction is trained next to selected layers. Here that is 0.22% of the parameters and a 4.4 MB adapter, against about 2 GB for the base model in float32.

**Use it when**

- You need a consistent format, style or narrow skill that prompting does not deliver reliably.
- You want several specialised variants of one base model.
- Your GPU can run the model but not fully fine-tune it.

**Skip it when**

- A better prompt or a larger model already does the job. Measure that first, as section 2 does.
- The model needs facts that change often. Use retrieval instead.
- You have no evaluation set. You will not know whether training helped.

## Alternatives

| Instead of | Consider | Why |
|---|---|---|
| Fine-tuning at all | Prompting, few-shot examples | No training, and instant to change |
| Teaching facts | RAG (see the [LangChain tutorial](../../inference/langchain/README.md)) | Update the documents, not the model |
| LoRA on a large model | QLoRA | Loads the frozen base in 4-bit to save memory |
| LoRA | Full fine-tuning | More capacity for a broad change, at a much higher memory cost |

## Contents

| Path | What it is |
|---|---|
| [`notebooks/lora-tutorial.ipynb`](notebooks/lora-tutorial.ipynb) | The tutorial, 7 sections, runs top-to-bottom |
| [`scripts/lora_tutorial.py`](scripts/lora_tutorial.py) | Same content as `demo_*()` functions, `main()` runs them in order |
| `outputs/` | The trained adapter, created by a run (gitignored) |

## How to run

**Linux**

```bash
uv sync --group lora
uv run python fine-tuning/lora/scripts/lora_tutorial.py    # whole script
uv run jupyter lab                                         # or the notebook
```

**Windows with an NVIDIA GPU.** PyPI only ships a CPU build of torch for Windows, so replace it with a CUDA one:

```bash
uv sync --group lora
uv pip install "torch==2.13.0+cu126" --index-url https://download.pytorch.org/whl/cu126
uv run --no-sync python fine-tuning/lora/scripts/lora_tutorial.py
uv run --no-sync jupyter lab
```

- Keep the `+cu126` suffix. Without it, uv considers the CPU build good enough and changes nothing.
- Keep `--no-sync`. A plain `uv run` puts the CPU build back.

Both the script and the notebook take about 3 minutes on an RTX 2070 Super (8 GB), with a 3.3 GB VRAM peak.

## Sections

1. **LoRA from Scratch** — a 20-line PyTorch module: zero init, frozen base, merging
2. **Dataset & Baseline** — generated training set, hand-written evaluation set, and the model with the rules in its prompt
3. **Adding LoRA with PEFT** — `LoraConfig`, target modules, trainable parameters
4. **Training** — `SFTTrainer` with the loss on the completion only
5. **Evaluation** — before/after scores, mistakes, and the effect on unrelated prompts
6. **Saving, Reloading & Merging** — separate adapter or plain merged model
7. **Choosing the Rank** — `r=1`, `8` and `64`, and why one seed is not enough

## What we measured

Scores on 36 held-out tickets, from the run stored in the notebook:

| Model | Valid format | Queue | Priority | Exact match |
|---|---|---|---|---|
| Base, short prompt | 0% | 0% | 0% | 0% |
| Base, rules in the prompt | 100% | 25% | 33% | 8% |
| LoRA `r=8`, short prompt | 100% | 89% | 78% | 69% |

- **The seed matters.** Over three seeds, `r=8` scores 56% to 69% exact match, and `r=64` scores 47% to 67%. Neither is measurably better.
- **The adapter leaks.** Asked for a polite email about a late parcel, with no routing prompt, the tuned model answers `LOG/P3`. Section 5 covers what to do about it.
