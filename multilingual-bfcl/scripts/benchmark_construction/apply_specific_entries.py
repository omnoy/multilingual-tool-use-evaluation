"""
apply_specific_entries.py — Splice re-translated entries back into their benchmark files.

For each locale and experiment, reads
    <category>/<locale>/<locale>_<experiment>_specific_entries.jsonl
(written by translate_benchmark.py --specific_entries) and replaces ONLY the query
(`messages`) and `ground_truth` of the matching entries (by id) in
    <category>/<locale>/<locale>_<experiment>.jsonl
Every other field, and every other line, is left byte-for-byte unchanged.

Usage:
    python scripts/benchmark_construction/apply_specific_entries.py \
        --category bfcl_multiple_translatable --locales de zh tr he
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
BENCHMARKS_ROOT = PACKAGE_ROOT / "data" / "benchmarks"

EXPERIMENTS = ("native_query_native_target", "native_query_eng_target")
FIELDS = ("messages", "ground_truth")
SUFFIX = "_specific_entries"


def apply(target: Path, specific: Path, dry_run: bool) -> int:
    replacements = {}
    for line in specific.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            replacements[rec["id"]] = rec

    lines = target.read_text(encoding="utf-8").splitlines(keepends=True)
    found: set[str] = set()
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        entry = json.loads(line)
        new = replacements.get(entry["id"])
        if new is None:
            continue
        for field in FIELDS:
            if field not in new:
                sys.exit(f"ERROR: {specific.name}: {entry['id']} has no {field!r}.")
            entry[field] = new[field]
        ending = "\n" if line.endswith("\n") else ""
        lines[i] = json.dumps(entry, ensure_ascii=False) + ending
        found.add(entry["id"])

    missing = set(replacements) - found
    if missing:
        sys.exit(f"ERROR: {target.name}: id(s) not found: {', '.join(sorted(missing))}")

    if not dry_run:
        target.write_text("".join(lines), encoding="utf-8", newline="")
    print(f"[{'dry' if dry_run else 'ok'}] {target.relative_to(BENCHMARKS_ROOT)}: "
          f"replaced {', '.join(sorted(found))}")
    return len(found)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--category", default="bfcl_multiple_translatable")
    parser.add_argument("--locales", nargs="+", default=["de", "zh", "tr", "he"])
    parser.add_argument("--experiments", nargs="+", default=list(EXPERIMENTS))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    total = 0
    for locale in args.locales:
        for exp in args.experiments:
            folder = BENCHMARKS_ROOT / args.category / locale
            target = folder / f"{locale}_{exp}.jsonl"
            specific = folder / f"{locale}_{exp}{SUFFIX}.jsonl"
            if not specific.exists():
                print(f"[skip] {specific.relative_to(BENCHMARKS_ROOT)} not found")
                continue
            if not target.exists():
                sys.exit(f"ERROR: {target} not found.")
            total += apply(target, specific, args.dry_run)
    print(f"Total entries replaced: {total}")


if __name__ == "__main__":
    main()
