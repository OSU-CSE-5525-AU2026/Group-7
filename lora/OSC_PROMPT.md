# OSC prompt: run the four LoRA experiments on an OSC GPU

Paste everything below the line into Claude Code (or follow it yourself) in a
login shell on OSC, from a clone of this repo on branch `finetuning-prototype`.
Fill in the two placeholders first.

- `<PROJECT>`: your OSC project code (for example PAS1234), used for `--account` and scratch.
- `<CLUSTER>`: `ascend` (A100 80GB) or `cardinal` (H100). Either works; Cardinal is faster.

---

You are on the Ohio Supercomputer Center (OSC), cluster `<CLUSTER>`, project
`<PROJECT>`. The repo is cloned here on branch `finetuning-prototype`. Your job
is to reproduce, on one GPU with PyTorch, the four LoRA experiments that
currently run on a Mac with MLX, and push the results back to this branch.

## What already exists (read these first, do not change their behavior)

- `lora/common.py`: `SYSTEM_PROMPT`, the 18 `LABELS`, and `parse_label()`. Use
  them unchanged so the scores compare with the Mac run.
- `lora/prepare.py`: writes `lora/data/train.jsonl` (2,826) and
  `lora/data/valid.jsonl` (312) in chat format. Run it; it has no MLX dependency.
- `lora/benchmark.py`: the MLX benchmark. Port its logic exactly (same prompt,
  same `enable_thinking=False` chat template, `max_tokens=160`, greedy decoding,
  same `parse_label`, same label-to-resource mapping through `csv_goals` in
  `data/irs_resources.json`, same `taxaid.metrics`, same JSON report schema).
- `lora/config.yaml`: the Mac hyperparameters (below).
- `data/finetune/holdout_test.csv`: the 50 held-out test cases. Use them **only**
  for benchmarking. Never train on them, never use them to tune anything.

## Experiments

1. `exp1_base`: base model, no adapter.
2. `exp2_epoch1`: adapter after 1 epoch.
3. `exp3_epoch2`: adapter after 2 epochs.
4. `exp4_epoch3`: adapter after 3 epochs.

Train once for 3 epochs with a constant learning rate and save an adapter at the
end of each epoch, so each checkpoint is exactly "N epochs".

## Training setup (match the Mac run)

- Base model: `Qwen/Qwen3.5-27B` from Hugging Face, loaded in 4-bit NF4 with
  bf16 compute (QLoRA via `bitsandbytes`), to mirror the Mac's 4-bit base.
- LoRA: rank 8, dropout 0, `lora_alpha=160` (MLX `scale: 20` means a multiplier
  of 20; PEFT's multiplier is alpha/rank, so 160/8 = 20). Apply LoRA to all
  linear projections (attention, linear-attention, and MLP) in **the last 16 of
  the 64 decoder layers only** (`layers_to_transform` = 48..63). Print the
  trainable parameter count.
- Loss only on the assistant answer (mask system and user tokens). The chat
  template must render the assistant turn exactly as at inference, with
  `enable_thinking=False` (Qwen3.5 inserts an empty `<think>\n\n</think>\n\n`).
- Effective batch 4 (for example per-device batch 4, or 1 × grad accumulation 4;
  keep effective batch 4 so steps per epoch match), Adam/AdamW with weight
  decay 0, learning rate 2e-5 constant, no warmup, max sequence length 1024,
  gradient checkpointing on, seed 7, 3 epochs.
- Report validation loss on `valid.jsonl` at the end of each epoch.
- Use TRL `SFTTrainer` + PEFT, or Unsloth if it supports Qwen3.5. Whichever you
  choose, install `flash-linear-attention` (the `fla` package) and confirm the
  model's Gated DeltaNet layers use it. Without those kernels training falls back
  to a very slow path. If it cannot be installed, stop and report why rather than
  running slowly.

## Environment

- Use a Python venv or conda env under `/fs/scratch/<PROJECT>/$USER/taxaid`
  (home quota is small). Set `HF_HOME` there too; the model is about 55 GB.
- Use `module avail cuda` / `module load` for a CUDA that matches the PyTorch
  wheel. Do installs and the model download on a login node or a short
  interactive job, not inside the long batch job.
- If the Hugging Face download needs a token, ask me; do not hardcode one.

## Steps

1. Create the env, install `torch`, `transformers`, `peft`, `trl`,
   `bitsandbytes`, `accelerate`, `flash-linear-attention` (and Unsloth if used).
   Pin the versions you end up with in `lora/osc/requirements.txt`.
2. Write `lora/osc/train.py`, `lora/osc/benchmark.py` (the port), and a Slurm
   script `lora/osc/job.sbatch` (`--account=<PROJECT>`, 1 GPU, enough CPU RAM
   for loading, `--time` with headroom).
3. **Smoke test first** in a short interactive GPU job (`salloc` or
   `sinteractive`): train 20 steps, save, benchmark 3 holdout cases with that
   adapter. Check that the loss is masked correctly (print one decoded training
   example showing which tokens carry loss), and that outputs parse. Measure
   seconds per step and estimate the full run's time; set `--time` from that.
4. Submit the full job with `sbatch`. The job runs, in order: training (3 epochs,
   adapter per epoch), then the four benchmarks. Put adapters and logs in
   `/fs/scratch/<PROJECT>/$USER/taxaid/adapters`, not in the repo.
5. Benchmark reports go to `lora/results/osc/exp1_base.json`,
   `exp2_epoch1.json`, `exp3_epoch2.json`, `exp4_epoch3.json`, with the same
   schema as `lora/results/exp1_base.json` plus fields for GPU type,
   training seconds, and per-epoch validation loss.
6. Write `lora/results/osc/comparison.txt`: a table with label accuracy and the
   top-3 retrieval metrics (n, hit rate, precision, recall, F1) for the four OSC
   experiments, next to BM25 on the same 50 cases (reuse `lora/compare.py`'s
   BM25 code) and the Mac `exp1_base` row from `lora/results/exp1_base.json`.
   Note in one line any big gap between Mac and OSC `exp1_base` (they differ in
   quantization, so small gaps are expected).
7. **Only after all four benchmark JSONs and comparison.txt exist**, create
   `lora/results/osc/DONE` containing the finish time and the four label
   accuracies, then commit `lora/osc/` and `lora/results/osc/` (no adapters, no
   model weights, no data) and push to `origin finetuning-prototype`.
   A watcher on the Mac stops the Mac run as soon as `DONE` appears on that
   branch, so do not push `DONE` early, and do not push it if any experiment
   failed. If something fails, push whatever results exist without `DONE` and
   explain in `lora/results/osc/FAILED.md`.

Check the job with `squeue -u $USER` and the log file; if it dies (out of memory,
time limit), fix the cause, resume from the last saved epoch adapter if possible,
and resubmit.
