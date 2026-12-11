"""Ask the fine-tuned TaxAid model questions from the terminal.

Interactive (type a question, Enter; empty line or Ctrl-D to quit):
  .venv-mlx/bin/python lora/demo.py

One-off questions:
  .venv-mlx/bin/python lora/demo.py -q "I sold some stock at a loss. What form?"

Compare with the untrained base model (loads it twice, about 32 GB):
  .venv-mlx/bin/python lora/demo.py --compare

Each question is answered on its own, the way the model was trained; there
is no memory of earlier questions.
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lora"))

from common import MODEL, SYSTEM_PROMPT, parse_label  # noqa: E402

DEFAULT_ADAPTER = ROOT / "lora" / "best_adapter"


def answer(model, tok, question, max_tokens):
    from mlx_lm import stream_generate

    msgs = [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question}]
    prompt = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                     enable_thinking=False, tokenize=False)
    text = ""
    for r in stream_generate(model, tok, prompt=prompt, max_tokens=max_tokens):
        print(r.text, end="", flush=True)
        text += r.text
    print()
    label, how = parse_label(text)
    print(f"  -> label: {label}" + ("" if how == "exact" else f" ({how})"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-q", "--question", action="append", help="ask this and exit (repeatable)")
    ap.add_argument("--adapter", default=str(DEFAULT_ADAPTER), help="adapter folder")
    ap.add_argument("--base", action="store_true", help="base model only, no adapter")
    ap.add_argument("--compare", action="store_true", help="answer with base and fine-tuned")
    ap.add_argument("--max-tokens", type=int, default=300)
    args = ap.parse_args()

    from mlx_lm import load

    t = time.time()
    print("Loading model (first run downloads about 15 GB)...", flush=True)
    models = []
    if args.base or args.compare:
        models.append(("BASE", *load(MODEL)))
    if not args.base:
        models.append(("FINE-TUNED", *load(MODEL, adapter_path=args.adapter)))
    print(f"Ready in {time.time() - t:.0f}s.\n")

    def ask(q):
        for name, model, tok in models:
            if len(models) > 1:
                print(f"--- {name} ---")
            answer(model, tok, q, args.max_tokens)
        print()

    if args.question:
        for q in args.question:
            print(f"Q: {q}")
            ask(q)
        return

    print("Describe a tax situation. Empty line or Ctrl-D to quit.")
    while True:
        try:
            q = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            break
        ask(q)


if __name__ == "__main__":
    main()
