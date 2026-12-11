import csv
import json
from pathlib import Path
import numpy as np

from taxaid import metrics


IRS_RESOURCES = json.loads(Path("data/irs_resources.json").read_text(encoding="utf-8"))
IRS_IDS = [r["id"] for r in IRS_RESOURCES]
GOALS = {}
for index, resource in enumerate(IRS_RESOURCES):
    for goal in resource["csv_goals"]:
        GOALS.setdefault(goal, []).append(index)
MODES = ("top3", "top1", "threshold")


# reads in data from csv paths
def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


# reads in synthetic chat data from data/finetune/export
def read_export(name):
    records = []
    for line in Path(f"data/finetune/export/{name}_chat.jsonl").read_text(encoding="utf-8-sig").splitlines():
        messages = {m["role"]: m["content"] for m in json.loads(line)["messages"]}
        label = messages["assistant"].splitlines()[0].removeprefix("Most relevant: ").strip()
        if label in GOALS:
            records.append((messages["user"], GOALS[label]))
    return records


# split data into train, val, and test lists
def load_data(includeSynthetic=True):
    heldout = {int(c["source_row"]) : c for c in read_csv("data/finetune/holdout_test.csv")}
    human = [r for i, r in enumerate(read_csv("test_cases.csv"), 1) if i not in heldout]
    train = [(r["scenario"], GOALS[r["goal"].strip()]) for r in human if r["goal"].strip() in GOALS]
    if includeSynthetic:
        train += read_export("train")
    val = read_export("val")
    test = [(c["scenario"], GOALS[c["goal"].strip()]) for c in heldout.values() if c["goal"].strip() in GOALS]
    return train, val, test


# chooses which index of the best probabilies based on the chosen mode
def select(scores, mode, tau=None):
    order = np.argsort(-scores, kind="stable")
    if mode == "top1":
        return order[:1].tolist()
    if mode == "top3":
        return order[:3].tolist()
    return [order[0]] + [i for i in order[1:3] if scores[i] >= tau]


# gets metrics for every case
def score(split, all_scores, mode, tau=None):
    rows = [metrics([{"resource_id": IRS_IDS[i]} for i in select(s, mode, tau)], [IRS_IDS[i] for i in ids])
            for (_, ids), s in zip(split, all_scores)]
    return {key: float(np.mean([r[key] for r in rows])) for key in rows[0]}


# picks the threshold with the best validation
def tune_threshold(val, val_scores):
    candidates = np.quantile(val_scores, np.linspace(0, 1, 201))
    return float(max(candidates, key=lambda tau: (score(val, val_scores, "threshold", tau)["f1"], tau)))


# 
def report(output, test, test_scores, tau, info):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "rankings.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["scenario", "expected", *MODES])
        for (text, ids), s in zip(test, test_scores):
            writer.writerow([text, " | ".join(IRS_IDS[i] for i in ids),
                             *(" | ".join(IRS_IDS[i] for i in select(s, m, tau)) for m in MODES)])
    summary = {**info, "threshold": tau, "test_cases": len(test),
               "results": {m: score(test, test_scores, m, tau) for m in MODES}}
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for mode, values in summary["results"].items():
        print(f"{mode:9s} " + "  ".join(f"{k} {v:.4f}" for k, v in values.items()))
    return summary