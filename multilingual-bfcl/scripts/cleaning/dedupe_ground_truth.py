"""
dedupe_ground_truth.py — remove accepted ground-truth values that the BFCL AST checker
already treats as identical, e.g. ["Divorce law", "Divorce Law"] -> ["Divorce law"].

The checker (bfcl_eval/eval_checker/ast_eval/ast_checker.py) compares strings after
standardize_string(): drop spaces and ,./-_*^, lowercase, ' -> ". It does so only when the
parameter's schema type is string/any (string_checker), array/tuple (list_checker: each string
item), dict (dict_checker: each string value) or array of dicts (list_dict_checker). Values of
other types, and "variable" answers (answer type differs from the schema type), are compared
exactly, so they are left alone. Removing a value that standardizes to the same thing as an
earlier one therefore cannot change any score. The first occurrence is kept.

Also deduplicates the final_ground_truth column of the review CSVs of the same benchmark, so
the review page does not show the removed duplicates as "added" values.

Files are rewritten in place; unchanged lines are kept byte-for-byte, and each changed file
is backed up first to data/benchmark_backups/<benchmark>/<rel path>.<timestamp>.<ext>.

Usage
  python scripts/cleaning/dedupe_ground_truth.py --benchmark bfcl_multiple_translatable --dry-run
  python scripts/cleaning/dedupe_ground_truth.py --benchmark bfcl_multiple_translatable
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import shutil
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = PACKAGE_ROOT / "data"
BENCHMARKS_ROOT = DATA_ROOT / "benchmarks"
REVIEWS_ROOT = DATA_ROOT / "benchmark_reviews"
BACKUP_ROOT = DATA_ROOT / "benchmark_backups"

# Mirrors bfcl_eval.eval_checker.ast_eval.ast_checker (not imported: bfcl_eval pulls in every
# model SDK at import time).
PYTHON_TYPE_MAPPING = {"string": str, "integer": int, "float": float, "boolean": bool,
                       "array": list, "tuple": list, "dict": dict, "any": str}
NESTED_TYPES = ("array", "tuple")


def standardize_string(s: str) -> str:
    return re.sub(r"[ \,\.\/\-\_\*\^]", "", s).lower().replace("'", '"')


def std(x):
    return standardize_string(x) if isinstance(x, str) else x


def canon_dict(d) -> object:
    """dict_checker: per key, the set of standardized acceptable values."""
    if not isinstance(d, dict):
        return ("raw", json.dumps(d, sort_keys=True, ensure_ascii=False))
    return {k: sorted({json.dumps(std(x), sort_keys=True, ensure_ascii=False) for x in v})
            if isinstance(v, list) else json.dumps(v, sort_keys=True, ensure_ascii=False)
            for k, v in d.items()}


def equivalence_key(value, schema: dict | None, answers: list):
    """Key under which the checker cannot tell two accepted values apart, or None if the value
    is compared exactly (then it is never merged)."""
    if value == "" or not schema:
        return None
    t = PYTHON_TYPE_MAPPING.get(schema.get("type"))
    if t is None:
        return None
    first = next((a for a in answers if a != ""), None)
    if first is not None and type(first) is not t:
        return None  # "variable" answer: plain `value in possible_answer`
    if t is str and isinstance(value, str):
        return ("str", standardize_string(value))
    if t is list and isinstance(value, list):
        nested = (schema.get("items") or {}).get("type") if schema.get("type") in NESTED_TYPES else None
        if PYTHON_TYPE_MAPPING.get(nested) is dict:
            return ("list_dict", json.dumps([canon_dict(d) for d in value], sort_keys=True, ensure_ascii=False))
        return ("list", json.dumps([std(x) for x in value], sort_keys=True, ensure_ascii=False))
    if t is dict and isinstance(value, dict):
        return ("dict", json.dumps(canon_dict(value), sort_keys=True, ensure_ascii=False))
    return None


def props_for(entry: dict, fn: str) -> dict:
    f = next((f for f in entry.get("function") or [] if f.get("name") == fn), None)
    return ((f or {}).get("parameters") or {}).get("properties") or {}


def dedupe_gt(gt: list, entry: dict, on_drop) -> int:
    """Dedupe in place; returns number of values removed."""
    removed = 0
    for call in gt or []:
        for fn, params in call.items():
            props = props_for(entry, fn)
            for p, answers in params.items():
                if not isinstance(answers, list):
                    continue
                seen, keep = {}, []
                for v in answers:
                    k = equivalence_key(v, props.get(p), answers)
                    if k is not None and k in seen:
                        on_drop(fn, p, seen[k], v)
                        removed += 1
                        continue
                    if k is not None:
                        seen[k] = v
                    keep.append(v)
                params[p] = keep
    return removed


def backup(path: Path, bench: str, stamp: str) -> Path:
    rel = path.relative_to(BENCHMARKS_ROOT / bench) if path.is_relative_to(BENCHMARKS_ROOT / bench) \
        else Path("_reviews") / path.relative_to(REVIEWS_ROOT / bench)
    dst = BACKUP_ROOT / bench / rel.parent / f"{path.stem}.{stamp}{path.suffix}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, dst)
    return dst


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--benchmark", required=True, help="Folder under data/benchmarks/.")
    ap.add_argument("--dry-run", action="store_true", help="Only report what would be removed.")
    ap.add_argument("--quiet", action="store_true", help="Per-file totals only, not every removed value.")
    args = ap.parse_args()

    bench_root = BENCHMARKS_ROOT / args.benchmark
    if not bench_root.is_dir():
        sys.exit(f"Benchmark folder not found: {bench_root}")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    total, entries_by_file = Counter(), {}

    for path in sorted(bench_root.rglob("*.jsonl")):
        rel = path.relative_to(bench_root).as_posix()
        lines = path.read_text(encoding="utf-8").split("\n")
        entries, n_removed, n_entries = {}, 0, 0
        for i, line in enumerate(lines):
            if not line.strip():
                continue
            entry = json.loads(line)
            entries[entry["id"]] = entry
            drops = []
            r = dedupe_gt(entry.get("ground_truth"), entry,
                          lambda fn, p, kept, v: drops.append(f"{fn}.{p}: drop {v!r} (same as {kept!r})"))
            if r:
                n_removed += r
                n_entries += 1
                lines[i] = json.dumps(entry, ensure_ascii=False)
                if not args.quiet:
                    for d in drops:
                        print(f"  {rel} {entry['id']}: {d}")
        entries_by_file[rel] = entries
        print(f"{rel:45s} removed {n_removed} value(s) in {n_entries} entr{'y' if n_entries == 1 else 'ies'}")
        total["values"] += n_removed
        if n_removed and not args.dry_run:
            backup(path, args.benchmark, stamp)
            path.write_text("\n".join(lines), encoding="utf-8")
            total["files"] += 1

    # Review CSVs: final_ground_truth, using the schema of the entry in the reviewed file.
    rev_dir = REVIEWS_ROOT / args.benchmark
    for csv_path in sorted(rev_dir.glob("*.review.csv")) if rev_dir.is_dir() else []:
        raw = csv_path.read_text(encoding="utf-8-sig")
        rows = list(csv.DictReader(io.StringIO(raw, newline="")))
        if not rows:
            continue
        fields = list(rows[0].keys())
        n = 0
        for row in rows:
            fgt = row.get("final_ground_truth")
            rel = (row.get("file") or "").split("/", 1)[-1]  # "<bench>/<lang>/<f>.jsonl" -> "<lang>/<f>.jsonl"
            entry = entries_by_file.get(rel, {}).get(row["id"])
            if not fgt or entry is None:
                continue
            gt = json.loads(fgt)
            if dedupe_gt(gt, entry, lambda *a: None):
                row["final_ground_truth"] = json.dumps(gt, ensure_ascii=False)
                n += 1
        print(f"{csv_path.relative_to(DATA_ROOT).as_posix():45s} final_ground_truth deduped in {n} row(s)")
        if n and not args.dry_run:
            backup(csv_path, args.benchmark, stamp)
            buf = io.StringIO(newline="")
            w = csv.DictWriter(buf, fieldnames=fields, lineterminator="\r\n")
            w.writeheader()
            w.writerows(rows)
            csv_path.write_text("﻿" + buf.getvalue(), encoding="utf-8", newline="")
            total["csvs"] += 1

    print(f"\n{total['values']} duplicate value(s) " + ("found (dry run: nothing written)." if args.dry_run else
          f"removed; rewrote {total['files']} data file(s) and {total['csvs']} review CSV(s). "
          f"Backups: {(BACKUP_ROOT / args.benchmark).relative_to(PACKAGE_ROOT).as_posix()}/"))


if __name__ == "__main__":
    main()
