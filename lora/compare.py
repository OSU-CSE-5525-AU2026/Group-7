"""Compare every finished experiment with BM25 (and MiniLM if installed) on the same 50 held-out cases."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from taxaid import BM25, evaluate, load_cases, load_resources  # noqa: E402

cases = load_cases(ROOT / "data" / "finetune" / "holdout_test.csv")
resources = load_resources(ROOT / "data" / "irs_resources.json")
rows = []
bm = evaluate(cases, BM25(resources))
rows.append(("BM25 (top 3)", None, bm["evaluated_cases"], bm["metrics"]))
try:
    from minilm import MiniLM
    mm = evaluate(cases, MiniLM(resources))
    rows.append(("MiniLM (top 3)", None, mm["evaluated_cases"], mm["metrics"]))
except Exception as e:  # sentence-transformers not installed in this env
    print(f"(MiniLM skipped: {e.__class__.__name__})")
for p in sorted((ROOT / "lora" / "results").glob("*.json")):
    r = json.loads(p.read_text())
    rows.append((r["name"], r["label_accuracy"], r["retrieval_evaluated_cases"], r["retrieval_metrics"]))

print(f"{'system':22} {'label acc (50)':>14} {'n':>3} {'hit':>6} {'prec':>6} {'rec':>6} {'f1':>6}")
for name, acc, n, m in rows:
    a = f"{acc:.0%}" if acc is not None else "n/a"
    print(f"{name:22} {a:>14} {n:>3} {m['hit_rate']:6.2f} {m['precision']:6.2f} {m['recall']:6.2f} {m['f1']:6.2f}")
print("Jev needs its API key; run `python -m jev evaluate` separately for its row.")
