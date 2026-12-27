"""Validate a predictions.csv (and its generations.jsonl) before submitting.

Usage:
  python validate.py predictions.csv inputs.jsonl [generations.jsonl]

predictions.csv: header is exactly id,answer; every input id appears exactly once; no unknown ids;
answers are single-line strings of <= 64 characters.
generations.jsonl (required for the final submission; the template writes it next to predictions.csv):
one JSON object per generation call {id, sample, n_tokens, text}; every id is a known input id;
n_tokens <= 1024; every non-empty answer has at least one generation. Prints the mean generated
tokens per puzzle (summed over all samples), which is the first tie-breaker.
Prints a summary; exit 1 on error.
"""
from __future__ import annotations

import csv
import json
import sys

MAX_TOKENS = 1024


def check_generations(path, ids, answers, errors):
    known = set(ids)
    per_id: dict[str, int] = {}
    with open(path, encoding="utf-8-sig") as f:
        for n, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                g = json.loads(line)
            except json.JSONDecodeError:
                errors.append(f"generations line {n}: not valid JSON")
                continue
            if not isinstance(g, dict) or not {"id", "sample", "n_tokens", "text"} <= set(g):
                errors.append(f"generations line {n}: needs fields id, sample, n_tokens, text")
                continue
            if g["id"] not in known:
                errors.append(f"generations line {n}: unknown id {g['id']!r}")
                continue
            if not isinstance(g["n_tokens"], int) or not 0 <= g["n_tokens"] <= MAX_TOKENS:
                errors.append(f"generations line {n}: n_tokens must be an int in 0..{MAX_TOKENS}, got {g['n_tokens']!r}")
                continue
            per_id[g["id"]] = per_id.get(g["id"], 0) + g["n_tokens"]
    no_gen = [i for i, a in answers.items() if a.strip() and i not in per_id]
    if no_gen:
        errors.append(f"{len(no_gen)} non-empty answers have no generation logged (e.g. {sorted(no_gen)[:3]})")
    mean = sum(per_id.values()) / max(1, len(ids))
    print(f"generations: {len(per_id)} puzzles logged, mean {mean:.1f} generated tokens/puzzle (tie-breaker)")


def main():
    if len(sys.argv) not in (3, 4):
        print(__doc__)
        sys.exit(2)
    pred_path, inp_path = sys.argv[1], sys.argv[2]
    import os
    if not os.path.exists(pred_path):
        print(f"INVALID:\n  - {pred_path} does not exist")
        sys.exit(1)
    ids = [json.loads(l)["id"] for l in open(inp_path, encoding="utf-8-sig") if l.strip()]
    errors = []
    seen = {}
    with open(pred_path, newline="", encoding="utf-8-sig") as f:  # utf-8-sig: tolerate a BOM
        reader = csv.reader(f)
        header = next(reader, None)
        if header != ["id", "answer"]:
            errors.append(f"header must be ['id', 'answer'], got {header}")
        for n, row in enumerate(reader, start=2):
            if len(row) != 2:
                errors.append(f"line {n}: expected 2 columns, got {len(row)}")
                continue
            i, a = row
            if i in seen:
                errors.append(f"line {n}: duplicate id {i}")
            seen[i] = a
            if "\n" in a or "\r" in a or len(a) > 64:
                errors.append(f"line {n}: answer must be one line, <= 64 chars")
    missing = set(ids) - set(seen)
    unknown = set(seen) - set(ids)
    if missing:
        errors.append(f"{len(missing)} ids missing (e.g. {sorted(missing)[:3]})")
    if unknown:
        errors.append(f"{len(unknown)} unknown ids (e.g. {sorted(unknown)[:3]})")
    empty = sum(1 for a in seen.values() if not a.strip())
    print(f"rows={len(seen)} expected={len(ids)} empty_answers={empty}")
    if len(sys.argv) == 4:
        check_generations(sys.argv[3], ids, seen, errors)
    else:
        print("note: no generations.jsonl given; it is required for the final submission")
    if errors:
        print("INVALID:")
        for e in errors[:20]:
            print("  -", e)
        sys.exit(1)
    print("VALID")


if __name__ == "__main__":
    main()
