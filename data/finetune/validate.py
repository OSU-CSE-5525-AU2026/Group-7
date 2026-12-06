#!/usr/bin/env python3
"""Validator and exporter for the TaxAid fine-tuning dataset.

Usage (run from the repo root):
  python3 data/finetune/validate.py --coverage
  python3 data/finetune/validate.py --batch data/finetune/state/batch.jsonl
  python3 data/finetune/validate.py --export

--batch appends passing records to train.jsonl, failing ones to rejected.jsonl,
and rewrites state/coverage.json. Held-out scenarios are compared but never
printed.
"""
import argparse
import csv
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FT = ROOT / "data" / "finetune"
STATE = FT / "state"
TRAIN = FT / "train.jsonl"
REJECTED = FT / "rejected.jsonl"
SEEDS = FT / "seed_examples.jsonl"
HOLDOUT = FT / "holdout_test.csv"
COVERAGE = STATE / "coverage.json"

LABELS = {
    "Schedule C (Form 1040)": 330,
    "Form W-2": 330,
    "Form 1098-T": 230,
    "Form 1099-INT": 200,
    "Form 8949 and Schedule D (Form 1040)": 230,
    "Form 8863": 230,
    "Schedule 1 (Form 1040)": 330,
    "No form required if sold at a loss": 130,
    "Form 8233": 110,
    "Schedule A (Form 1040)": 130,
    "No federal employee expense deduction generally": 110,
    "No form required for loan proceeds": 110,
    "No form required solely for purchase": 110,
    "Schedule C (Form 1040) if sole proprietor": 90,
    "Form 4562 and Schedule C (Form 1040) if self-employed": 90,
    "Form 8949 and Schedule D (Form 1040) if sold at a gain": 90,
    "Form 8863 if eligible": 90,
    "No federal income tax reporting event": 60,
}
TARGET_TOTAL = 3000
EXTRA_SLUGS = {"1099-nec", "1099-misc", "1099-k", "w-2g", "1040-nr", "4562",
               "1098", "schedule-b", "8843", "8833", "w-8ben", "1040-es",
               "2106", "1099-c"}
STYLES = {"plain", "casual", "typos", "question", "amount_given",
          "multi_event", "long", "terse"}
STATUSES = {"undergrad", "grad", "community_college", "part_time", "recent_grad"}
INTERNATIONAL = {False, "nonresident", "resident_alien"}
DEPENDENT = {"yes", "no", "unknown"}
SOURCES = {
    "About Schedule C", "About Form W-2", "About Form 1098-T",
    "About Form 1099-INT", "About Form 8949", "About Schedule D",
    "About Form 8863", "About Form 1040", "Schedule 1 instructions",
    "About Form 8233", "About Schedule A", "About Schedule SE",
    "About Form 1098-E", "About Form 1099-B", "About Form 4562",
    "Publication 17", "Publication 334", "Publication 519", "Publication 525",
    "Publication 550", "Publication 970", "Publication 502", "Publication 529",
    "Publication 946", "Form 1099-K FAQ", "Tax Topic 421", "Tax Topic 456",
    "Tax Topic 505", "Tax Topic 409",
}
REQUIRED_KEYS = {"id", "iteration", "scenario", "label", "related_resources",
                 "assumptions", "explanation", "sources", "persona", "style",
                 "confusable_with", "generator_confidence", "review_flag",
                 "review_note"}

# Forbidden claims (section 5.2). Each is (regex, reason).
FORBIDDEN = [
    (r"1099-?(k|nec|misc)[^.]{0,80}\$\s?\d", "dollar threshold stated for 1099-K/NEC/MISC"),
    (r"\$\s?\d[^.]{0,80}1099-?(k|nec|misc)", "dollar threshold stated for 1099-K/NEC/MISC"),
    (r"standard deduction[^.]{0,60}\$\s?\d", "standard deduction amount stated"),
    (r"\$\s?\d[^.]{0,60}standard deduction", "standard deduction amount stated"),
    (r"\b(tax )?bracket\b[^.]{0,40}\d{1,2}\s?%", "tax bracket stated"),
    (r"\b\d{1,2}(\.\d)?\s?%\s?(tax|marginal|rate)", "tax rate stated"),
    (r"(cents|¢)\s?(per|a)\s?mile|mileage rate[^.]{0,40}\d", "mileage rate stated"),
    (r"phase[- ]?out[^.]{0,60}\$\s?\d", "phaseout amount stated"),
    (r"(?<!if )(?<!whether )(?<!unless )\byou (qualify|are eligible|will get|will receive|owe nothing|don'?t owe)\b", "overclaims eligibility or outcome"),
    (r"\b(refund of|get back|receive)\s?\$\s?\d", "dollar outcome stated"),
    (r"\b(screenshot|image|attachment|upload|photo|picture)\b", "refers to an image or upload"),
    (r"\b(don'?t|do not|no need to|never)( have to| need to)? (report|tell the irs about|declare)[^.]{0,40}\b(income|earnings|wages|tips|pay)\b", "advises not reporting income"),
    (r"\b(cash|venmo|zelle)[^.]{0,40}(invisible|untraceable|can'?t (see|track))", "suggests income is invisible"),
]
YEAR = re.compile(r"\b(20[0-3][0-9]|19[89][0-9])\b")  # plausible years only; "2106" is a form
HEDGE = re.compile(r"\b(generally|may|might|if eligible|if you|depends|usually)\b", re.I)
CONFIRM = re.compile(r"(publication \d+|instructions|tax topic|1099-K FAQ|tax professional|international office|irs\.gov)", re.I)
TREATY_AMOUNT = re.compile(r"treaty[^.]{0,80}\$\s?\d|\$\s?\d[^.]{0,80}treaty", re.I)

STOP = set("i my me a an the and or to of for in on at it is was with from this that "
           "do did have had got get some any just also but so if as am be been".split())

# Generic words exempt from the 4% vocabulary rule, which is meant to catch
# over-used platforms, jobs, and products, not ordinary English. Stemmed forms.
GENERIC = set("""
year paid pay student does form claim school sold sell about they them their
this that what have need from with will would could should when where which
than then there here also just like some more most much very really think know
anything something nothing everything thing things still only even ever never
make made making take took taking give gave getting went going come came
semester class credit income money cash check account bank taxes taxable
report reporting file filing return federal irs deduct deduction deductible
back last next first time week month spring summer fall winter break
roommate parent parents mom dad family friend friends campus college university
freshman sophomore junior senior undergrad grad graduate program degree major
part full part-time full-time hour hours week weekend online total around maybe since
because though whether every each other another these those been being
through bought buy work working worked loan loans campus tuition anything
interest scholarship business stock stocks treaty country wages hired payment
sale sold selling earned earn expense expenses fees tax taxes dollars bucks
""".split())


def stem(w):
    for suf in ("ing", "ers", "er", "ed", "es", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            w = w[: -len(suf)]
            break
    if len(w) > 4 and w.endswith("e"):
        w = w[:-1]
    return w


GENERIC = {stem(w) for w in GENERIC} | GENERIC

# Platforms, employers, and job titles the 4% vocabulary rule is meant to catch.
BRANDS = {stem(w) for w in """
uber lyft doordash grubhub instacart etsy ebay depop poshmark mercari amazon
robinhood fidelity schwab vanguard webull coinbase binance kraken venmo zelle
paypal cashapp chase wells ally marcus sofi discover capital starbucks barista
youtube twitch tiktok instagram onlyfans patreon spotify shopify fiverr upwork
tutor tutoring photographer photography doordasher rideshare lifeguard
""".split()}



def tokens(text):
    return {stem(w) for w in re.findall(r"[a-z0-9']+", text.lower()) if w not in STOP}


def jaccard(a, b):
    return len(a & b) / len(a | b) if a | b else 0.0


def similar(a, b, jac):
    """Jaccard at or above `jac`, or most of the shorter set contained in the longer."""
    if not a or not b:
        return False
    if jaccard(a, b) >= jac:
        return True
    # Containment catches a short paraphrase buried in a longer scenario, but
    # on tiny sets it fires on chance overlap, so require at least 5 tokens.
    smaller = min(len(a), len(b))
    return smaller >= 5 and len(a & b) / smaller >= 0.7


def read_jsonl(path):
    if not path.exists():
        return []
    out = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def catalog_ids():
    with (ROOT / "data" / "irs_resources.json").open(encoding="utf-8") as f:
        return {r["id"] for r in json.load(f)}


def holdout_tokens():
    if not HOLDOUT.exists():
        return []
    with HOLDOUT.open(encoding="utf-8-sig") as f:
        return [tokens(r["scenario"]) for r in csv.DictReader(f)]


def check_record(rec, allowed_ids, existing_toks, holdout_toks, seen_ids):
    """Return a list of reasons; empty means pass."""
    reasons = []
    if not isinstance(rec, dict):
        return ["not an object"]
    missing = REQUIRED_KEYS - rec.keys()
    if missing:
        return [f"missing keys: {sorted(missing)}"]
    if rec["id"] in seen_ids:
        reasons.append("duplicate id")
    if rec["label"] not in LABELS:
        reasons.append(f"unknown label: {rec['label']!r}")
    sc = rec["scenario"]
    if not isinstance(sc, str):
        return ["scenario not a string"]
    n = len(sc.split())
    if n < 6 or n > 90:
        reasons.append(f"scenario length {n} words (need 6-90)")
    ex = rec["explanation"]
    sents = [s for s in re.split(r"(?<=[.!?])\s+", ex.strip()) if s]
    if len(sents) < 2 or len(sents) > 5:
        reasons.append(f"explanation has {len(sents)} sentences (need 2-5)")
    rr = rec["related_resources"]
    if not isinstance(rr, list) or len(rr) > 4:
        reasons.append("related_resources must be a list of 0-4")
    else:
        bad = [r for r in rr if r not in allowed_ids and r not in EXTRA_SLUGS]
        if bad:
            reasons.append(f"unknown resource slugs: {bad}")
    if not isinstance(rec["assumptions"], list) or len(rec["assumptions"]) > 3:
        reasons.append("assumptions must be a list of 0-3")
    src = rec["sources"]
    if not isinstance(src, list) or not 1 <= len(src) <= 3:
        reasons.append("sources must be a list of 1-3")
    else:
        bad = [s for s in src if s not in SOURCES]
        if bad:
            reasons.append(f"sources not in allowed list: {bad}")
    p = rec["persona"]
    if not isinstance(p, dict):
        reasons.append("persona must be an object")
    else:
        if p.get("status") not in STATUSES:
            reasons.append(f"bad persona.status {p.get('status')!r}")
        if p.get("international") not in INTERNATIONAL:
            reasons.append(f"bad persona.international {p.get('international')!r}")
        if p.get("dependent") not in DEPENDENT:
            reasons.append(f"bad persona.dependent {p.get('dependent')!r}")
        if p.get("international") == "nonresident" and rec["review_flag"] is not True:
            reasons.append("nonresident record must set review_flag true")
    if rec["style"] not in STYLES:
        reasons.append(f"bad style {rec['style']!r}")
    cw = rec["confusable_with"]
    if cw is not None and cw not in LABELS:
        reasons.append(f"confusable_with not a label: {cw!r}")
    if cw == rec["label"]:
        reasons.append("confusable_with equals label")
    if rec["generator_confidence"] not in {"high", "medium"}:
        reasons.append("generator_confidence must be high or medium")

    text = f"{sc} {ex} {' '.join(rec['assumptions'] or [])}"
    low = text.lower()
    for pat, why in FORBIDDEN:
        if re.search(pat, low, re.I):
            reasons.append(f"forbidden: {why}")
            break
    if TREATY_AMOUNT.search(text) and "china" not in low:
        reasons.append("forbidden: treaty amount for a country other than China")
    years_in_answer = set(YEAR.findall(ex + " " + " ".join(rec["assumptions"] or [])))
    if years_in_answer - set(YEAR.findall(sc)):
        reasons.append("forbidden: explanation mentions a year the scenario does not")
    if not HEDGE.search(ex):
        reasons.append("hedging: explanation has no generally/may/if")
    if not CONFIRM.search(ex):
        reasons.append("hedging: explanation does not say where to confirm")
    if re.search(r"\$\s?\d", text) and rec["review_flag"] is not True:
        reasons.append("dollar amount present but review_flag not true")

    toks = tokens(sc)
    for other in existing_toks:
        if similar(toks, other, 0.6):
            reasons.append("near-duplicate of an existing train/seed scenario")
            break
    for other in holdout_toks:
        if similar(toks, other, 0.5):
            reasons.append("too similar to a held-out test scenario")
            break
    return reasons


def coverage(records):
    labels = Counter(r["label"] for r in records)
    styles = Counter(r["style"] for r in records)
    status = Counter(r["persona"]["status"] for r in records)
    intl = Counter(str(r["persona"]["international"]) for r in records)
    dep = Counter(r["persona"]["dependent"] for r in records)
    conf = sum(1 for r in records if r["confusable_with"])
    nouns = Counter()
    for r in records:
        nouns.update(w for w in tokens(r["scenario"])
                     if len(w) > 3 and w not in GENERIC)
    total = len(records)
    return {
        "total": total,
        "target_total": TARGET_TOTAL,
        "labels": {k: {"count": labels.get(k, 0), "quota": q,
                       "remaining": max(0, q - labels.get(k, 0))}
                   for k, q in LABELS.items()},
        "style": dict(styles),
        "persona_status": dict(status),
        "persona_international": dict(intl),
        "persona_dependent": dict(dep),
        "confusable_with_nonnull_pct": round(100 * conf / total, 1) if total else 0,
        "top_words": nouns.most_common(30),
        "top_word_pct": [(w, round(100 * c / total, 1)) for w, c in nouns.most_common(10)] if total else [],
    }


def stop_condition(cov, log_tail):
    reasons = []
    if cov["total"] < TARGET_TOTAL:
        reasons.append(f"total {cov['total']} < {TARGET_TOTAL}")
    for k, v in cov["labels"].items():
        if v["remaining"]:
            reasons.append(f"{k}: {v['remaining']} short")
    t = cov["total"] or 1
    s = cov["style"]
    if any(c / t > 0.25 for c in s.values()):
        reasons.append("a style exceeds 25%")
    if (s.get("typos", 0) + s.get("casual", 0)) / t < 0.20:
        reasons.append("typos+casual < 20%")
    if s.get("multi_event", 0) / t < 0.10:
        reasons.append("multi_event < 10%")
    if s.get("question", 0) / t < 0.15:
        reasons.append("question < 15%")
    if s.get("amount_given", 0) / t < 0.15:
        reasons.append("amount_given < 15%")
    ps = cov["persona_status"]
    if ps.get("undergrad", 0) / t > 0.55:
        reasons.append("undergrad > 55%")
    if ps.get("grad", 0) / t < 0.15:
        reasons.append("grad < 15%")
    if (ps.get("community_college", 0) + ps.get("part_time", 0)) / t < 0.10:
        reasons.append("community_college+part_time < 10%")
    pi = cov["persona_international"]
    if (pi.get("nonresident", 0) + pi.get("resident_alien", 0)) / t < 0.10:
        reasons.append("international < 10%")
    if cov["persona_dependent"].get("yes", 0) / t < 0.15:
        reasons.append("dependent=yes < 15%")
    if cov["confusable_with_nonnull_pct"] < 40:
        reasons.append("confusable_with non-null < 40%")
    for w, pct in cov["top_word_pct"]:
        if w in BRANDS and pct > 4:
            reasons.append(f"platform/job word '{w}' in {pct}% of scenarios (max 4%)")
        elif pct > 8:
            reasons.append(f"word '{w}' in {pct}% of scenarios (max 8% for any non-generic word)")
    if len(log_tail) < 3 or any(n > 5 for n in log_tail[-3:]):
        reasons.append("last three iterations must each have <= 5 rejections")
    return reasons


def recent_rejection_counts():
    log = STATE / "iteration_log.md"
    if not log.exists():
        return []
    counts = []
    for line in log.read_text(encoding="utf-8").splitlines():
        m = re.search(r"rejected[:=]?\s*(\d+)", line, re.I)
        if m:
            counts.append(int(m.group(1)))
    return counts


def cmd_coverage():
    recs = read_jsonl(TRAIN)
    cov = coverage(recs)
    STATE.mkdir(parents=True, exist_ok=True)
    COVERAGE.write_text(json.dumps(cov, indent=2), encoding="utf-8")
    print(f"accepted: {cov['total']} / {TARGET_TOTAL}")
    print("labels furthest below quota:")
    for k, v in sorted(cov["labels"].items(), key=lambda kv: -kv[1]["remaining"])[:8]:
        print(f"  {v['remaining']:4d} short  {k}  ({v['count']}/{v['quota']})")
    print("style:", dict(cov["style"]))
    print("status:", dict(cov["persona_status"]))
    print("international:", dict(cov["persona_international"]))
    print("dependent:", dict(cov["persona_dependent"]))
    print("confusable_with non-null %:", cov["confusable_with_nonnull_pct"])
    print("top words %:", cov["top_word_pct"])
    unmet = stop_condition(cov, recent_rejection_counts())
    print("STOP CONDITION:", "MET" if not unmet else "not met")
    for r in unmet[:15]:
        print("  -", r)
    if len(unmet) > 15:
        print(f"  ... and {len(unmet) - 15} more")


def cmd_batch(path):
    batch = read_jsonl(Path(path))
    if not batch:
        sys.exit("batch is empty")
    STATE.mkdir(parents=True, exist_ok=True)
    # Serialize concurrent generator agents: the read-check-append sequence
    # must see every record already accepted by another agent.
    import fcntl
    with (STATE / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            _cmd_batch_locked(batch)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _cmd_batch_locked(batch):
    allowed = catalog_ids()
    existing = read_jsonl(TRAIN)
    seeds = read_jsonl(SEEDS)
    existing_toks = [tokens(r["scenario"]) for r in existing + seeds]
    seen_ids = {r["id"] for r in existing}
    hold = holdout_tokens()
    accepted, rejected = [], []
    for rec in batch:
        reasons = check_record(rec, allowed, existing_toks, hold, seen_ids)
        if reasons:
            rejected.append({"record": rec, "reasons": reasons})
        else:
            accepted.append(rec)
            seen_ids.add(rec["id"])
            existing_toks.append(tokens(rec["scenario"]))
    STATE.mkdir(parents=True, exist_ok=True)
    with TRAIN.open("a", encoding="utf-8") as f:
        for r in accepted:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with REJECTED.open("a", encoding="utf-8") as f:
        for r in rejected:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"accepted: {len(accepted)}  rejected: {len(rejected)}")
    for r in rejected:
        rid = r["record"].get("id", "?") if isinstance(r["record"], dict) else "?"
        print(f"  {rid}: {'; '.join(r['reasons'])}")
    print()
    cmd_coverage()


SYSTEM_PROMPT = (
    "You are TaxAid, an assistant that helps U.S. college students identify which "
    "federal IRS form, schedule, or statement relates to a situation they describe. "
    "You route and explain; you do not determine eligibility, compute tax, or give "
    "state tax advice. Answer with the single most relevant resource, related "
    "resources, a short plain-English explanation with the main condition that "
    "matters, and where to confirm."
)


def to_chat(rec):
    lines = [f"Most relevant: {rec['label']}"]
    if rec["related_resources"]:
        lines.append("Related: " + ", ".join(rec["related_resources"]))
    if rec["assumptions"]:
        lines.append("Assuming: " + " ".join(rec["assumptions"]))
    lines.append("")
    lines.append(rec["explanation"])
    return {"messages": [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": rec["scenario"]},
        {"role": "assistant", "content": "\n".join(lines)},
    ]}


def cmd_export():
    recs = read_jsonl(TRAIN)
    cov = coverage(recs)
    unmet = stop_condition(cov, recent_rejection_counts())
    if unmet:
        print("stop condition not met; refusing to export:")
        for r in unmet[:10]:
            print("  -", r)
        sys.exit(1)
    out = FT / "export"
    out.mkdir(exist_ok=True)
    rng = random.Random(7)
    by_label = {}
    for r in recs:
        by_label.setdefault(r["label"], []).append(r)
    train, val, sample = [], [], []
    for label, rs in by_label.items():
        rng.shuffle(rs)
        k = max(1, round(len(rs) * 0.10))
        val.extend(rs[:k])
        train.extend(rs[k:])
        sample.extend(rs[: max(1, round(len(rs) * 0.03))])
    rng.shuffle(train)
    rng.shuffle(val)
    with (out / "train_chat.jsonl").open("w", encoding="utf-8") as f:
        for r in train:
            f.write(json.dumps(to_chat(r), ensure_ascii=False) + "\n")
    with (out / "val_chat.jsonl").open("w", encoding="utf-8") as f:
        for r in val:
            f.write(json.dumps(to_chat(r), ensure_ascii=False) + "\n")
    flagged = [r for r in recs if r["review_flag"]]
    ids = {r["id"] for r in sample}
    review = sample + [r for r in flagged if r["id"] not in ids]
    with (out / "review_sample.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "label", "scenario", "assumptions", "explanation",
                    "sources", "review_flag", "review_note",
                    "reviewer_verdict", "reviewer_note"])
        for r in review:
            w.writerow([r["id"], r["label"], r["scenario"],
                        " | ".join(r["assumptions"]), r["explanation"],
                        " | ".join(r["sources"]), r["review_flag"],
                        r["review_note"], "", ""])
    print(f"train: {len(train)}  val: {len(val)}  review rows: {len(review)}")


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--coverage", action="store_true")
    g.add_argument("--batch", metavar="PATH")
    g.add_argument("--export", action="store_true")
    a = ap.parse_args()
    if a.coverage:
        cmd_coverage()
    elif a.batch:
        cmd_batch(a.batch)
    else:
        cmd_export()


if __name__ == "__main__":
    main()
