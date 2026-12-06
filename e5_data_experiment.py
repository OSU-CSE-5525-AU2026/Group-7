"""Compare the original human training split with the same split plus synthetic data."""
import csv
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F

from e5_retrieval import Retriever, evaluate, holdout, setup


def run(augmented):
    experiment = "human-plus-synthetic" if augmented else "human-only"
    args = setup("results/e5-" + experiment)
    random.seed(42)
    retriever = Retriever(args.model)
    model = retriever.model
    cases = holdout()
    with Path("test_cases.csv").open(encoding="utf-8-sig", newline="") as stream:
        original = list(csv.DictReader(stream))
    held = {int(c["source_row"]): c for c in cases}
    for idx, case in held.items():
        assert original[idx-1]["scenario"] == case["scenario"] and original[idx-1]["goal"] == case["goal"]
    human_rows = [(idx, row) for idx, row in enumerate(original, 1) if idx not in held]
    assert len(held) == 50 and len(human_rows) == 10
    train = [(r["scenario"], retriever.expected[r["goal"]]) for _, r in human_rows
             if retriever.expected.get(r["goal"])]
    human_count = len(train)
    def read_export(name):
        export = Path("data/finetune/export") / f"{name}_chat.jsonl"
        records = []
        for line in export.read_text(encoding="utf-8-sig").splitlines():
            msgs = {m["role"]: m["content"] for m in json.loads(line)["messages"]}
            label = msgs["assistant"].splitlines()[0].removeprefix("Most relevant: ").strip()
            if retriever.expected.get(label):
                records.append((msgs["user"], retriever.expected[label]))
        return records

    if augmented:
        train.extend(read_export("train"))
    validation = read_export("val")
    valid_texts = [text for text, _ in validation]
    def normalized(texts):
        return {" ".join(t.lower().split()) for t in texts}
    train_keys = normalized(t for t, _ in train)
    valid_keys = normalized(valid_texts)
    test_keys = normalized(c["scenario"] for c in cases)
    if train_keys & valid_keys or test_keys & (train_keys | valid_keys):
        raise ValueError("Scenario text overlaps between splits")
    history = []
    best_hits = -1
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
    for epoch in range(3):
        random.shuffle(train)
        model.train()
        for start in range(0, len(train), 32):
            batch = train[start:start + 32]
            scores = retriever.embed(["query: " + t for t, _ in batch]) @ retriever.embed(retriever.passages).T / 0.05
            targets = torch.zeros_like(scores)
            for row, (_, ids) in enumerate(batch):
                targets[row, ids] = 1 / len(ids)
            loss = F.cross_entropy(scores, targets)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        ranks = retriever.rank(valid_texts)
        hits = sum(rank[0] in ids for rank, (_, ids) in zip(ranks, validation))
        history.append(hits)
        print(f"Epoch {epoch + 1}: validation Hit@1 {hits}/{len(validation)}", flush=True)
        if hits > best_hits:
            best_hits = hits
            model.save_pretrained(args.output / "model")
            retriever.tokenizer.save_pretrained(args.output / "model")
    selected = Retriever(args.output / "model")
    evaluate(selected, cases, args.output, dict(experiment=experiment, epochs=3,
             selected_epoch=history.index(best_hits)+1, validation=len(validation),
             validation_hits=history, selection_metric="Hit@1; earliest epoch wins ties",
             human_train_rows=[i for i,r in human_rows], human_train_scored=human_count,
             synthetic_train=len(train)-human_count, total_train=len(train)))
