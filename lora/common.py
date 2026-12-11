"""Shared prompt, labels, and answer parsing for the TaxAid LoRA experiments.

Every experiment (base model and each fine-tuned checkpoint) sees the same
system prompt, so score differences come from training, not from prompting.
"""
import difflib
import re

MODEL = "mlx-community/Qwen3.5-27B-4bit"

LABELS = [
    "Schedule C (Form 1040)",
    "Form W-2",
    "Form 1098-T",
    "Form 1099-INT",
    "Form 8949 and Schedule D (Form 1040)",
    "Form 8863",
    "Schedule 1 (Form 1040)",
    "No form required if sold at a loss",
    "Form 8233",
    "Schedule A (Form 1040)",
    "No federal employee expense deduction generally",
    "No form required for loan proceeds",
    "No form required solely for purchase",
    "Schedule C (Form 1040) if sole proprietor",
    "Form 4562 and Schedule C (Form 1040) if self-employed",
    "Form 8949 and Schedule D (Form 1040) if sold at a gain",
    "Form 8863 if eligible",
    "No federal income tax reporting event",
]

SYSTEM_PROMPT = (
    "You are TaxAid, an assistant that helps U.S. college students identify which "
    "federal IRS form, schedule, or statement relates to a situation they describe. "
    "You route and explain; you do not determine eligibility, compute tax, or give "
    "state tax advice.\n\n"
    "Answer in this format:\n"
    "Most relevant: <exactly one label from the list below>\n"
    "Related: <optional comma-separated related forms>\n\n"
    "<a short plain-English explanation naming the condition that matters most and "
    "where to confirm>\n\n"
    "Labels:\n" + "\n".join(f"- {label}" for label in LABELS)
)

_FIRST = re.compile(r"most relevant\s*:\s*(.+)", re.I)


def parse_label(text):
    """Return (label or None, how) from a model answer."""
    m = _FIRST.search(text)
    if m:
        cand = m.group(1).strip().strip("*`\"' .")
        for label in LABELS:
            if cand.lower() == label.lower():
                return label, "exact"
        close = difflib.get_close_matches(cand, LABELS, n=1, cutoff=0.85)
        if close:
            return close[0], "fuzzy"
    # Fallback for free-form answers: earliest, longest label mentioned anywhere.
    hits = [(text.lower().find(l.lower()), -len(l), l) for l in LABELS if l.lower() in text.lower()]
    if hits:
        return min(hits)[2], "mentioned"
    return None, "unparsed"
