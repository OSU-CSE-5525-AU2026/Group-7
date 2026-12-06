"""Score both saved E5 models with the team's per-case metrics."""
import csv
import json
from pathlib import Path
from statistics import mean

from e5_retrieval import Retriever, holdout
from taxaid import metrics


def main():
    with Path("test_cases.csv").open(encoding="utf-8-sig", newline="") as stream:
        cases = list(csv.DictReader(stream))
    held = {int(c["source_row"]): c for c in holdout()}
    summary = []
    for condition in ("human-only", "human-plus-synthetic"):
        folder = Path("results") / ("e5-" + condition)
        model = Retriever(folder / "model")
        run = json.loads((folder / "summary.json").read_text())
        rows = []
        for number, (case, ranking) in enumerate(zip(cases, model.rank([c["scenario"] for c in cases])), 1):
            if number in held:
                assert all(case[k] == held[number][k] for k in ("scenario", "goal"))
            ids = model.expected.get(case["goal"].strip(), [])
            ranked = [{"resource_id": model.resources[i]["id"]} for i in ranking]
            values = metrics(ranked, [model.resources[i]["id"] for i in ids]) if ids else {}
            rows.append(dict(source_row=number, split="held-out" if number in held else "seed",
                             scored=bool(ids), scenario=case["scenario"], goal=case["goal"],
                             top3=" | ".join(r["resource_id"] for r in ranked), **values))
        fields = ["hit_rate", "precision", "recall", "f1"]
        for scope in ("all", "held-out"):
            selected = [r for r in rows if scope == "all" or r["split"] == scope]
            scored = [r for r in selected if r["scored"]]
            summary.append(dict(condition=condition, scope=scope, total=len(selected), scored=len(scored),
                                **{k: mean(r[k] for r in scored) for k in fields}))
            if scope == "held-out":
                assert len(scored) == run["scored"] and sum(r["hit_rate"] for r in scored) == run["hit3"]
        with (folder / "team-evaluation.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=["source_row","split","scored","scenario","goal","top3",*fields])
            writer.writeheader()
            writer.writerows(rows)
    with Path("results/e5-team-comparison.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=summary[0])
        writer.writeheader()
        writer.writerows(summary)
    for row in summary:
        print(row)


if __name__ == "__main__":
    main()
