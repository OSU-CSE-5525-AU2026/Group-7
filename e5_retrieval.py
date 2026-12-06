import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


def setup(default_output):
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/e5-small-v2")
    parser.add_argument("--output", type=Path, default=Path(default_output))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    return args


class Retriever:
    def __init__(self, model_path):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = AutoModel.from_pretrained(model_path).to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.resources = json.loads(Path("data/irs_resources.json").read_text(encoding="utf-8"))
        self.expected = defaultdict(list)
        self.passages = []
        for i, r in enumerate(self.resources):
            for label in r["csv_goals"]:
                self.expected[label].append(i)
            self.passages.append("passage: " + " ".join(r[k] for k in ("title", "summary", "search_terms")))

    def embed(self, texts):
        tokens = self.tokenizer(texts, padding=True, truncation=True, max_length=512, return_tensors="pt").to(self.device)
        hidden = self.model(**tokens).last_hidden_state
        mask = tokens.attention_mask.unsqueeze(-1)
        return F.normalize((hidden * mask).sum(1) / mask.sum(1), dim=1)

    @torch.no_grad()
    def rank(self, texts):
        self.model.eval()
        catalog = self.embed(self.passages)
        ranks = []
        for start in range(0, len(texts), 32):
            vectors = self.embed(["query: " + t for t in texts[start:start + 32]])
            ranks.extend((vectors @ catalog.T).argsort(descending=True, stable=True)[:, :3].tolist())
        return ranks


def holdout():
    with Path("data/finetune/holdout_test.csv").open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def evaluate(retriever, cases, output, summary):
    rankings = retriever.rank([case["scenario"] for case in cases])
    rows = []
    for case, ranking in zip(cases, rankings):
        ids = retriever.expected.get(case["goal"].strip(), [])
        row = {key: case[key] for key in ("source_row", "scenario", "goal")}
        row["scored"] = bool(ids)
        row["top3"] = " | ".join(retriever.resources[i]["id"] for i in ranking)
        for k in (1, 3):
            row[f"hit{k}"] = int(bool(set(ranking[:k]).intersection(ids))) if ids else None
        rows.append(row)
    with (output / "rankings.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    scored = [row for row in rows if row["scored"]]
    summary.update(total=len(rows), scored=len(scored))
    for k in (1, 3):
        summary[f"hit{k}"] = sum(row[f"hit{k}"] for row in scored)
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(summary)
