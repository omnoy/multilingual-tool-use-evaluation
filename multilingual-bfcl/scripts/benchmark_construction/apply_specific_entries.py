"""
apply_specific_entries.py — Splice re-translated entries back into their benchmark files.

For each locale and experiment, reads
    <category>/<locale>/<locale>_<experiment>_specific_entries.jsonl
(written by translate_benchmark.py --specific_entries) and replaces ONLY the query
(`messages`), the `ground_truth`, and the enum options and default values inside
`function` (translated together with the ground truth) of the matching entries (by id) in
    <category>/<locale>/<locale>_<experiment>.jsonl
Every other field (including the function descriptions) and every other line is left
unchanged.

With --targets, the replacements from one --source are written into other files of
the same locale instead (e.g. derived benchmarks that differ from their base only in
function descriptions / language cues). --source is either an experiment, whose
<locale>_<source>_specific_entries.jsonl is used, or "en", meaning the English
baseline (en/en_baseline.jsonl), matched by source_id, for the ids the specific-entries
files hold.

Usage:
    # Each experiment from its own specific-entries file:
    python scripts/benchmark_construction/apply_specific_entries.py \
        --category bfcl_multiple_translatable --locales de zh tr he

    # Derived native-query files from the l2_query_l2_target translation:
    python scripts/benchmark_construction/apply_specific_entries.py --locales de zh tr he \
        --source l2_query_l2_target \
        --targets l2_qt_lang_inds l2_qt_all_cues l2_qt_transl_tool_descs

    # English-query derived files from the English baseline:
    python scripts/benchmark_construction/apply_specific_entries.py --locales zh tr \
        --source en --targets baseline_l2_transl_tool_descs
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
BENCHMARKS_ROOT = PACKAGE_ROOT / "data" / "benchmarks"
sys.path.insert(0, str(PACKAGE_ROOT / "src"))

from multilingual_bfcl.localization.translator import copy_enums_and_defaults  # noqa: E402

EXPERIMENTS = ("l2_query_l2_target", "l2_query_eng_target")
FIELDS = ("messages", "ground_truth")
SUFFIX = "_specific_entries"


def load_by_id(path: Path) -> dict[str, dict]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            out[rec["id"]] = rec
    return out


def english_replacements(category: str, locale: str) -> dict[str, dict]:
    """English-baseline records keyed by <id>_<locale>, for the ids the
    specific-entries files of this locale hold."""
    folder = BENCHMARKS_ROOT / category / locale
    ids: set[str] = set()
    for spec in folder.glob(f"{locale}_*{SUFFIX}.jsonl"):
        ids |= {rec.get("source_id", "") for rec in load_by_id(spec).values()}
    if not ids:
        sys.exit(f"ERROR: no {SUFFIX} files in {folder} to take entry ids from.")
    english = load_by_id(BENCHMARKS_ROOT / category / "en" / "en_baseline.jsonl")
    missing = ids - set(english)
    if missing:
        sys.exit(f"ERROR: id(s) not in the English baseline: {', '.join(sorted(missing))}")
    return {f"{eid}_{locale}": english[eid] for eid in ids}


def apply(target: Path, replacements: dict[str, dict], label: str, dry_run: bool) -> int:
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
                sys.exit(f"ERROR: {label}: {entry['id']} has no {field!r}.")
            entry[field] = new[field]
        try:
            entry["function"] = copy_enums_and_defaults(
                new.get("function", []), entry.get("function", []))
        except ValueError as exc:
            sys.exit(f"ERROR: {target.name}: {entry['id']}: can't take enums/defaults "
                     f"from {label}: {exc}.")
        ending = "\n" if line.endswith("\n") else ""
        lines[i] = json.dumps(entry, ensure_ascii=False) + ending
        found.add(entry["id"])

    missing = set(replacements) - found
    if missing:
        sys.exit(f"ERROR: {target.name}: id(s) not found: {', '.join(sorted(missing))}")

    if not dry_run:
        target.write_text("".join(lines), encoding="utf-8", newline="")
    print(f"[{'dry' if dry_run else 'ok'}] {target.relative_to(BENCHMARKS_ROOT)}: "
          f"replaced {', '.join(sorted(found))} (from {label})")
    return len(found)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--category", default="bfcl_multiple_translatable")
    parser.add_argument("--locales", nargs="+", default=["de", "zh", "tr", "he"])
    parser.add_argument("--experiments", nargs="+", default=list(EXPERIMENTS),
                        help="Without --targets: experiments to patch, each from its own "
                             "specific-entries file.")
    parser.add_argument("--source", default=None,
                        help="With --targets: experiment whose specific-entries file "
                             "supplies the values, or 'en' for the English baseline.")
    parser.add_argument("--targets", nargs="+", default=None,
                        help="Experiments (file stems after '<locale>_') to patch from --source.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if bool(args.source) != bool(args.targets):
        parser.error("--source and --targets go together.")

    total = 0
    for locale in args.locales:
        folder = BENCHMARKS_ROOT / args.category / locale
        if args.targets:
            if args.source == "en":
                replacements, label = english_replacements(args.category, locale), "en_baseline"
            else:
                specific = folder / f"{locale}_{args.source}{SUFFIX}.jsonl"
                if not specific.exists():
                    sys.exit(f"ERROR: {specific} not found.")
                replacements, label = load_by_id(specific), specific.name
            pairs = [(folder / f"{locale}_{t}.jsonl", replacements, label) for t in args.targets]
        else:
            pairs = []
            for exp in args.experiments:
                specific = folder / f"{locale}_{exp}{SUFFIX}.jsonl"
                if not specific.exists():
                    print(f"[skip] {specific.relative_to(BENCHMARKS_ROOT)} not found")
                    continue
                pairs.append((folder / f"{locale}_{exp}.jsonl", load_by_id(specific), specific.name))
        for target, replacements, label in pairs:
            if not target.exists():
                print(f"[skip] {target.relative_to(BENCHMARKS_ROOT)} not found")
                continue
            total += apply(target, replacements, label, args.dry_run)
    print(f"Total entries replaced: {total}")


if __name__ == "__main__":
    main()
