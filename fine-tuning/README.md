# Fine-Tuning

Teaching an existing model a new behaviour by training it on examples.

## Tutorials

| Folder | What it covers | Install |
|---|---|---|
| [`lora/`](lora/) | LoRA from scratch, then with PEFT and TRL: baseline, training, evaluation, merging, choosing the rank | `uv sync --group lora` |
| [`qlora/`](qlora/) | The same adapter on a 4-bit base, benchmarked against LoRA for time, memory and quality | `uv sync --group qlora` |

Planned ground: dataset preparation, and serving adapters.

## Layout

```
fine-tuning/<tutorial>/
├── README.md        # what it covers + how to run
├── notebooks/       # the tutorial, runs top-to-bottom
└── scripts/         # the same content as demo_*() functions
```

Add the tutorial's dependencies as a new group in [`pyproject.toml`](../pyproject.toml), then list it here and in the [root README](../README.md). Training data belongs in [`data/`](../data/), not in the tutorial folder.
