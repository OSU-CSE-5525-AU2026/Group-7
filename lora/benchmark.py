"""Benchmark Qwen3.5-27B (base or with a LoRA checkpoint) on the 50 held-out cases.

Usage (from the repo root, with the MLX venv):
  .venv-mlx/bin/python lora/benchmark.py --name exp1_base
  .venv-mlx/bin/python lora/benchmark.py --name exp2_epoch1 --adapter lora/adapters/0000706_adapters.safetensors

Writes lora/results/<name>.json. Scores two ways:
  - label accuracy over all 50 cases (the model picks one of 18 labels);
  - the same top-3 retrieval metrics BM25, MiniLM, and Jev report, on the
    cases whose label maps to a catalog resource, so all systems compare.
"""
import argparse
import json
import shutil
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "lora"))

from common import MODEL, SYSTEM_PROMPT, parse_label  # noqa: E402
from taxaid import load_cases, load_resources, metrics  # noqa: E402

HOLDOUT = ROOT / "data" / "finetune" / "holdout_test.csv"
RESULTS = ROOT / "lora" / "results"


def adapter_dir(adapter_file):
    """mlx_lm.load wants a directory; point one at a specific checkpoint file."""
    src = Path(adapter_file).resolve()
    tmp = Path(tempfile.mkdtemp(prefix="taxaid_adapter_"))
    shutil.copy(src.parent / "adapter_config.json", tmp / "adapter_config.json")
    (tmp / "adapters.safetensors").symlink_to(src)
    return tmp


def goal_resources():
    goals = defaultdict(list)
    for r in load_resources(ROOT / "data" / "irs_resources.json"):
        for g in r["csv_goals"]:
            goals[g].append(r["id"])
    return goals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--adapter", help="path to a *_adapters.safetensors checkpoint")
    ap.add_argument("--max-tokens", type=int, default=160)
    args = ap.parse_args()

    from mlx_lm import generate, load

    adir = adapter_dir(args.adapter) if args.adapter else None
    model, tokenizer = load(MODEL, adapter_path=str(adir) if adir else None)

    goals = goal_resources()
    cases = load_cases(HOLDOUT)
    records, start = [], time.time()
    for i, case in enumerate(cases, 1):
        messages = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": case["text"]}]
        prompt = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, enable_thinking=False, tokenize=False)
        out = generate(model, tokenizer, prompt=prompt, max_tokens=args.max_tokens)
        label, how = parse_label(out)
        expected = goals.get(case["goal"], [])
        ranking = [{"resource_id": rid} for rid in goals.get(label, [])][:3]
        records.append({
            "row": case["row"], "scenario": case["text"], "goal": case["goal"],
            "predicted": label, "parse": how, "correct": label == case["goal"],
            "expected_resources": expected, "ranking": ranking,
            "metrics": metrics(ranking, expected) if expected else None,
            "output": out,
        })
        mark = "ok " if label == case["goal"] else "MISS"
        print(f"[{i:2d}/{len(cases)}] {mark} pred={label!r} gold={case['goal']!r}", flush=True)

    scored = [r["metrics"] for r in records if r["metrics"]]
    report = {
        "name": args.name, "model": MODEL, "adapter": args.adapter,
        "cases": len(records),
        "label_accuracy": sum(r["correct"] for r in records) / len(records),
        "parse_counts": dict(Counter(r["parse"] for r in records)),
        "retrieval_evaluated_cases": len(scored),
        "retrieval_metrics": {k: sum(m[k] for m in scored) / len(scored) for k in scored[0]} if scored else None,
        "seconds": round(time.time() - start, 1),
        "records": records,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{args.name}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "records"}, indent=2))
    if adir:
        shutil.rmtree(adir, ignore_errors=True)


if __name__ == "__main__":
    main()
