"""Rewrite the exported chat data with the shared system prompt.

Reads data/finetune/export/{train,val}_chat.jsonl and writes
lora/data/{train,valid}.jsonl for mlx_lm.lora.
"""
import json
from pathlib import Path

from common import SYSTEM_PROMPT

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "finetune" / "export"
OUT = ROOT / "lora" / "data"


def convert(src, dst):
    n = 0
    with src.open(encoding="utf-8") as f, dst.open("w", encoding="utf-8") as g:
        for line in f:
            msgs = json.loads(line)["messages"]
            assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
            msgs[0]["content"] = SYSTEM_PROMPT
            g.write(json.dumps({"messages": msgs}, ensure_ascii=False) + "\n")
            n += 1
    return n


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    print("train", convert(SRC / "train_chat.jsonl", OUT / "train.jsonl"))
    print("valid", convert(SRC / "val_chat.jsonl", OUT / "valid.jsonl"))
