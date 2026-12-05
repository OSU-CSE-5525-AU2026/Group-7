# TaxAid `train.jsonl` Review UI

A lightweight, zero-dependency localhost web UI for reviewing and approving records in `data/finetune/train.jsonl`.

## Run locally

From the repository root:

```bash
python3 review_ui/server.py
```

Then open [http://127.0.0.1:8765](http://127.0.0.1:8765) in your browser.

Optional flags:

- `--port 9000`: use a different port
- `--train PATH`: point to another JSONL file
- `--reviews PATH`: store review verdicts elsewhere (default: `review_ui/reviews.json`)

## How it works

- `data/finetune/train.jsonl` is opened **read-only** and is never modified.
- Verdicts (`ok`, `wrong_label`, `wrong_fact`, `overclaims`, `unclear`) and notes are saved atomically to `review_ui/reviews.json`.
- Click **Reload** in the UI to pick up new batches appended to `train.jsonl`.
- Click **Export CSV** to download a CSV matching the §10 `review_sample.csv` format (`reviewer_verdict`, `reviewer_note`).
