# RUNME: reproduce the LoRA fine-tuning experiments

These steps rerun the four experiments behind the fourth TaxAid system, a
Qwen3.5-27B model fine-tuned with QLoRA on the synthetic dataset in
`data/finetune/`, scored against BM25 on the same 50 held-out cases.

| Experiment | Model | Label accuracy | Hit | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| BM25 (top 3) | n/a | n/a | 0.77 | 0.40 | 0.76 | 0.50 |
| 1 | base model, no training | 64% | 0.63 | 0.63 | 0.63 | 0.63 |
| 2 | after 1 epoch | 80% | 0.81 | 0.81 | 0.81 | 0.81 |
| 3 | after 2 epochs (best) | 82% | 0.86 | 0.86 | 0.86 | 0.86 |
| 4 | after 3 epochs | 82% | 0.84 | 0.84 | 0.84 | 0.84 |

Label accuracy is over all 50 held-out cases. The retrieval metrics are over
the 43 cases whose label maps to a catalog resource, the same way BM25, MiniLM,
and Jev are scored. Full output is in `lora/results/`.

## What you need

- A Mac with Apple silicon and **64 GB of unified memory** (the original run
  used a 64 GB M5 Pro; 48 GB may work with the tips at the end, untested). MLX does not run on Linux or NVIDIA; for
  an NVIDIA GPU, see `lora/OSC_PROMPT.md`.
- About 20 GB of free disk for the base model.
- [uv](https://docs.astral.sh/uv/) and Python 3.12.

## 1. Set up (about 15 minutes, mostly the download)

From the repo root:

```bash
uv venv --python 3.12 .venv-mlx
VIRTUAL_ENV=.venv-mlx uv pip install mlx-lm==0.32.2
.venv-mlx/bin/python lora/prepare.py     # writes lora/data/train.jsonl (2,826) and valid.jsonl (312)
```

The first command that loads the model downloads
`mlx-community/Qwen3.5-27B-4bit` (about 15 GB) into `~/.cache/huggingface/`.

## 2. Quick check: score the trained adapter (about 7 minutes)

The best adapter (experiment 3, two epochs) is committed in
`lora/best_adapter/`, so you can reproduce the headline number without
training:

```bash
.venv-mlx/bin/python lora/benchmark.py --name check_best \
    --adapter lora/best_adapter/adapters.safetensors
```

It prints each of the 50 cases as `ok` or `MISS` and should end with
`label_accuracy` 0.82. Decoding is greedy, so the result should match exactly.
Results go to `lora/results/check_best.json`; delete that file afterwards, or
it will show up as an extra row in the comparison table.

To ask the model your own question:

```python
import sys; sys.path.insert(0, "lora")
from common import MODEL, SYSTEM_PROMPT
from mlx_lm import load, generate

model, tok = load(MODEL, adapter_path="lora/best_adapter")
msgs = [{"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "I got a 1099-K for rideshare driving. Where do I report it?"}]
prompt = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                 enable_thinking=False, tokenize=False)
print(generate(model, tok, prompt=prompt, max_tokens=160))
```

## 3. Rerun all four experiments (about 21 hours)

```bash
# Experiment 1: the base model, no adapter (about 6 minutes)
.venv-mlx/bin/python lora/benchmark.py --name exp1_base

# Experiments 2-4: train 3 epochs, then benchmark each epoch's checkpoint
nohup caffeinate -i lora/run_experiments.sh > lora/adapters/run.log 2>&1 &
```

`caffeinate` keeps the Mac awake, and `nohup` keeps the job running after you
close the terminal. To check on it:

```bash
tail -3 lora/adapters/run.log                                # stage and timestamps
tail -c 400 lora/adapters/train.log                          # current step and loss
```

On a 64 GB M5 Pro, training runs at about 8.6 seconds per step: 2,826 steps
(about 6.8 hours) per epoch, 8,478 steps in all. The script saves a checkpoint
after each epoch, benchmarks all three, and writes the table to
`lora/results/comparison.txt`. To print the table again at any time:

```bash
.venv-mlx/bin/python lora/compare.py
```

Training uses a fixed seed (7), but GPU arithmetic is not perfectly
deterministic, so a retrained model can differ from ours by a case or two.

## How it works

| File | Role |
|---|---|
| `lora/common.py` | System prompt listing the 18 labels, and the answer parser. Shared by training and evaluation. |
| `lora/prepare.py` | Converts `data/finetune/export/*_chat.jsonl` into MLX training files with that system prompt. |
| `lora/config.yaml` | Training settings: QLoRA rank 8 on the last 16 of 64 layers, learning rate 2e-5 (constant), effective batch 4 (batch 1 with 4 accumulation steps), 3 epochs, loss on the answer only. |
| `lora/run_experiments.sh` | Trains, then benchmarks each epoch checkpoint. |
| `lora/benchmark.py` | Runs the model on the 50 held-out cases and scores them. |
| `lora/compare.py` | Prints the table with BM25 alongside every result. |
| `lora/best_adapter/` | The trained weights for experiment 3 (56 MB), loaded on top of the base model. |
| `lora/results/` | One JSON per experiment, with each case's prediction and raw output. |

- Every experiment, including the untrained base model, gets the same system
  prompt, so differences in score come from training alone. Thinking mode is
  off in training and evaluation.
- The 50 held-out cases in `data/finetune/holdout_test.csv` are used only for
  scoring. They were never shown to the agents that generated the training
  data, and nothing was tuned on them.
- The MiniLM row needs `sentence-transformers` in the same environment, and
  the Jev row needs its API key (`python -m jev evaluate`); neither runs in
  `.venv-mlx` by default.

## If something goes wrong

- **Out of memory (Metal `OutOfMemory` error):** keep `batch_size: 1` and
  `grad_checkpoint: true` in `lora/config.yaml`. With less than 64 GB, try
  `max_seq_length: 768` (the longest training example is about 620 tokens).
- **The model downloads again every time:** check that `HF_HOME` is not set to
  a temporary folder.
- **Training stopped partway:** checkpoints in `lora/adapters/` are kept. Set
  `resume_adapter_file` in `lora/config.yaml` to the last one and lower `iters`
  by the number of steps already done. The epoch numbering in
  `run_experiments.sh` assumes one uninterrupted run, so rename checkpoints
  accordingly.
