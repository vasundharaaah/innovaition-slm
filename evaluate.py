"""Score a predictions.csv against labels (official metric).

Usage:
  python evaluate.py predictions.csv labels.jsonl [--details]

predictions.csv: columns id,answer   (answer = the raw extracted answer string)
labels.jsonl:    id, family, answer_type, answer, split   (split in seen/harder/unseen,
                 or anything else, e.g. "dev" -> reported as a single split)

Metric: for each split, accuracy is macro-averaged over families; the objective is the
WEIGHTED GEOMETRIC MEAN of the split accuracies:
  objective = seen^0.3 * harder^0.3 * unseen^0.4   (weights renormalised over the splits present;
  a split accuracy below 0.01 counts as 0.01).
A collapse on any one split costs a lot, so specialising on the public families does not pay.
Missing / unparseable predictions count as wrong.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict

import re  # noqa: E402
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation  # noqa: E402

# ---- answer extraction / normalisation (identical to the organisers' scorer) ----
ANSWER_TYPES = {
    "name",        # a single person name / label, e.g. "Rohan" or "C"
    "integer",     # e.g. 42, -3
    "decimal",     # numeric with up to 2 decimals, e.g. 7.25
    "day",         # weekday, e.g. "Tuesday"
    "direction",   # one of North, South, East, West, North-East, ...
    "word",        # a single word / token, e.g. "GRAPE" or "aunt"
    "sequence",    # a short token string, e.g. "BDFH" or "17"
    "time",        # HH:MM 24h, e.g. "07:45"
}

ANSWER_FORMAT_HINT = {
    "name": "Answer with just the name.",
    "integer": "Answer with just the integer.",
    "decimal": "Answer with just the number, rounded to 2 decimal places if needed.",
    "day": "Answer with just the day of the week.",
    "direction": "Answer with just the direction (e.g. North, South-West).",
    "word": "Answer with just the word.",
    "sequence": "Answer with just the term, no spaces.",
    "time": "Answer in 24-hour HH:MM format.",
}

_DIRECTIONS = {
    "n": "North", "north": "North",
    "s": "South", "south": "South",
    "e": "East", "east": "East",
    "w": "West", "west": "West",
    "ne": "North-East", "northeast": "North-East",
    "nw": "North-West", "northwest": "North-West",
    "se": "South-East", "southeast": "South-East",
    "sw": "South-West", "southwest": "South-West",
}


_HEDGE_RE = re.compile(r"\b(or|and|to|not|is|either|neither|nor|maybe|about|approx\w*|more|less|than|so|"
                       r"half|plus|minus|between)\b", re.I)
_NUM_RE = re.compile(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d{1,2}(?:,\d{2})+,\d{3}|\d+)(?:\.\d+)?")


def normalize_answer(ans: str, answer_type: str) -> str:
    """Canonicalise an answer string for exact-match scoring.

    Robust to case, surrounding whitespace, trailing punctuation, quotes,
    markdown bold/backticks and (for numerics) formatting like "12.50" or "1,200".
    Returns "" if the answer cannot be parsed for the given type.
    """
    if ans is None:
        return ""
    s = re.sub(r"[\u200b-\u200d\u2060\ufeff]", "", str(ans))  # zero-width characters
    s = s.replace("\u2013", "-").replace("\u2014", "-").replace("\u2212", "-")  # en/em dash, minus
    prev = None
    while s != prev:  # wrappers and trailing punctuation, repeatedly: '**12**.', '"Ravi".'
        prev = s
        s = s.strip().strip("*`\"' ")
        s = re.sub(r"[\s.。,;:!]+$", "", s)  # trailing punctuation
    s = s.strip()
    if answer_type in ("integer", "decimal"):
        t = (s.replace("₹", "").replace("INR", "").replace("Rs.", "").replace("Rs", "")
             .replace("%", "").strip())
        # tolerate a trailing unit, e.g. "3 km", "45 degrees", "120°", "250 rupees",
        # but not a hedge such as "12 or more" / "12 or thirteen"
        m = re.search(r"\s*(°|[A-Za-z][A-Za-z ./-]*)$", t)
        if m:
            if _HEDGE_RE.search(m.group(1)):
                return ""
            t = t[:m.start()].strip()
        if not _NUM_RE.fullmatch(t):  # commas only as thousands separators: '1,2' is not 12
            return ""
        try:
            val = Decimal(t.replace(",", ""))
        except InvalidOperation:
            return ""
        if answer_type == "integer":
            if val != val.to_integral_value():
                return ""
            return str(int(val))
        q = val.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)  # half-up, as the generators round
        out = f"{q:.2f}".rstrip("0").rstrip(".")
        return "0" if out in ("-0", "") else out
    if answer_type == "day":
        t = s.lower()
        for d in ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]:
            if t == d or t == d[:3]:
                return d.capitalize()
        return ""
    if answer_type == "direction":
        t = re.sub(r"[\s\-_]", "", s.lower())
        return _DIRECTIONS.get(t, "")
    if answer_type == "time":
        m = re.fullmatch(r"(\d{1,2}):(\d{2})", s)
        if not m:
            return ""
        h, mi = int(m.group(1)), int(m.group(2))
        if not (0 <= h < 24 and 0 <= mi < 60):
            return ""
        return f"{h:02d}:{mi:02d}"
    if answer_type == "sequence":
        return re.sub(r"\s+", "", s).upper()
    # name / word: case-insensitive; ignore a leading article; treat spaces and hyphens alike
    t = re.sub(r"\s+", " ", s).strip().lower()
    t = re.sub(r"^(a|an|the)\s+(?=\S{2,})", "", t)  # keep single-letter labels: 'A C' != 'C'
    if answer_type == "word":
        t = re.sub(r"[\s\-]+", "-", t)
    return t


ANSWER_LINE_RE = re.compile(r"ANSWER[*_`]*\s*[:：]\s*(.+)", re.IGNORECASE)  # also '**Answer**: X'
_NESTED_ANSWER_RE = re.compile(r"[*_`#\s]*(?:final\s+)?ANSWER[*_`]*\s*[:：]\s*(.+)", re.IGNORECASE)


def extract_answer(generated_text: str) -> str:
    """Return the raw answer from the LAST 'ANSWER: ...' line, or ''."""
    if not generated_text:
        return ""
    matches = ANSWER_LINE_RE.findall(generated_text)
    if not matches:
        return ""
    ans = matches[-1].strip().splitlines()[0].strip()
    # 'Final Answer:\nANSWER: X': \s* crossed the newline, so the capture is 'ANSWER: X' -> unwrap it
    m = _NESTED_ANSWER_RE.match(ans)
    while m:
        ans = m.group(1).strip()
        m = _NESTED_ANSWER_RE.match(ans)
    return ans

# ---- metric ----

import math  # noqa: E402

SPLIT_WEIGHTS = {"seen": 0.3, "harder": 0.3, "unseen": 0.4}
FLOOR = 0.01


def objective_from_splits(split_acc: dict) -> float:
    """Weighted geometric mean over the seen/harder/unseen splits present (plain mean for other splits)."""
    present = [s for s in split_acc if s in SPLIT_WEIGHTS]
    if not present:
        return sum(split_acc.values()) / len(split_acc)
    wsum = sum(SPLIT_WEIGHTS[s] for s in present)
    return math.exp(sum(SPLIT_WEIGHTS[s] * math.log(max(split_acc[s], FLOOR)) for s in present) / wsum)


def load_predictions(path):
    preds = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            preds[str(row["id"])] = row.get("answer", "") or ""
    return preds


def score(preds: dict, labels: list[dict]):
    per = defaultdict(lambda: defaultdict(lambda: [0, 0]))  # split -> family -> [correct, total]
    for lab in labels:
        p = normalize_answer(preds.get(lab["id"], ""), lab["answer_type"])
        g = normalize_answer(lab["answer"], lab["answer_type"])
        c = per[lab.get("split", "all")][lab["family"]]
        c[0] += int(p != "" and p == g)
        c[1] += 1
    split_acc = {}
    for s, fams in per.items():
        split_acc[s] = sum(c / t for c, t in fams.values()) / len(fams)
    return objective_from_splits(split_acc), split_acc, per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("predictions")
    ap.add_argument("labels")
    ap.add_argument("--details", action="store_true")
    args = ap.parse_args()
    labels = [json.loads(l) for l in open(args.labels)]
    obj, split_acc, per = score(load_predictions(args.predictions), labels)
    print(f"OBJECTIVE: {obj:.4f}")
    for s, a in split_acc.items():
        print(f"  {s}: {a:.4f}")
        if args.details:
            for fam, (c, t) in sorted(per[s].items()):
                print(f"      {fam:18s} {c}/{t} = {c/t:.3f}")


if __name__ == "__main__":
    main()
