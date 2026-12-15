"""
add_case_variants.py — add German/Turkish case variants of ground-truth values that the BFCL
checker's Python .lower() would otherwise reject.

The AST checker compares strings after standardize_string(), which uses str.lower(). That is
locale-blind, so a correctly cased answer can fail:

  Turkish  "ISPARTA".lower() == "isparta"   but the answer "ısparta" stays "ısparta"
           "İSTANBUL".lower() == "i̇stanbul" (i + U+0307)  but "istanbul" stays "istanbul"
           "Iğdır".lower() == "iğdır"        but the Turkish lowercase is "ığdır"
  German   "STRASSE".lower() == "strasse"   but "Straße".lower() == "straße"

Fix: next to every affected accepted value, add the forms a model can write that standardize
differently from every value already accepted:

  Turkish (tr files with Turkish target values: *native_target*, *_qt_*)
    Turkish lowercase   I->ı, İ->i, then lower       "ISPARTA"     -> "ısparta"
    Turkish Title Case  per word: first letter Turkish-upper, rest Turkish-lower
    Turkish UPPERCASE   i->İ, ı->I, then upper       "istanbul"    -> "İSTANBUL"
    Only for values that look Turkish: they contain one of çğıöşüâîû/ÇĞİÖŞÜÂÎÛ, or a word that
    starts with i/I (where title case changes the dotted/dotless letter). English values such as
    enum options ("Violin Lessons") are left alone.
  German (all de files)
    Values with ß/ẞ get their uppercase form (ß -> SS): "Straße" -> "STRASSE".

Only parameters the checker standardizes are touched (string/any, list of strings, dict), see
dedupe_ground_truth.equivalence_key. For list values the transform is applied to every string
item. A variant is added only if it standardizes to something not already accepted, so running
the script twice adds nothing. New values go right after the value they were made from.

The final_ground_truth column of the benchmark's review CSVs gets the same variants, so the
review page does not show them as added values.

Files are rewritten in place (unchanged lines byte-for-byte) after a backup to
data/benchmark_backups/<benchmark>/.

Usage
  python scripts/cleaning/add_case_variants.py --benchmark bfcl_multiple_translatable --dry-run
  python scripts/cleaning/add_case_variants.py --benchmark bfcl_multiple_translatable
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dedupe_ground_truth import (  # noqa: E402
    BACKUP_ROOT, BENCHMARKS_ROOT, DATA_ROOT, PACKAGE_ROOT, REVIEWS_ROOT,
    backup, equivalence_key, props_for,
)

TR_LETTERS = set("çğıöşüâîûÇĞİÖŞÜÂÎÛ")
WORD_START_I = re.compile(r"(?:^|[\s\-/(,.'\"])[iIıİ]")


ROMAN = re.compile(r"\b[IVXLCDM]+\b")  # "III. Innocentius": a Latin I, not a Turkish dotless one


def keep_roman(f):
    """Apply f to the text between Roman numerals; the numerals themselves stay as written
    (their plain .lower() already matches what the checker does to them)."""
    def g(s: str) -> str:
        out, pos = [], 0
        for m in ROMAN.finditer(s):
            out += [f(s[pos:m.start()], pos == 0), m.group()]
            pos = m.end()
        out.append(f(s[pos:], pos == 0))
        return "".join(out)
    return g


def _tr_lower(s: str, _first=True) -> str:
    return s.replace("I", "ı").replace("İ", "i").lower()


def _tr_upper(s: str, _first=True) -> str:
    return s.replace("i", "İ").replace("ı", "I").upper()


def _tr_title(s: str, first=True) -> str:
    # Upper-case the first letter of each word (after start, space, hyphen, slash, bracket, quote).
    out, start = [], first
    for ch in s:
        out.append(_tr_upper(ch) if start else _tr_lower(ch))
        start = not ch.isalnum() and ch not in "'’"
    return "".join(out)


tr_lower, tr_upper, tr_title = keep_roman(_tr_lower), keep_roman(_tr_upper), keep_roman(_tr_title)


def de_upper(s: str) -> str:
    return s.replace("ẞ", "ß").upper()  # str.upper(): ß -> SS


def looks_turkish(s: str) -> bool:
    return any(c in TR_LETTERS for c in s) or bool(WORD_START_I.search(s))


def tr_target_file(stem: str) -> bool:
    return "native_target" in stem or "_qt_" in stem


def map_strings(v, f):
    if isinstance(v, str):
        return f(v)
    if isinstance(v, list):
        return [map_strings(x, f) for x in v]
    if isinstance(v, dict):
        return {k: map_strings(x, f) for k, x in v.items()}
    return v


def strings_in(v):
    if isinstance(v, str):
        yield v
    elif isinstance(v, list):
        for x in v:
            yield from strings_in(x)
    elif isinstance(v, dict):
        for x in v.values():
            yield from strings_in(x)


def transforms_for(lang: str, value) -> list:
    strs = list(strings_in(value))
    if lang == "tr" and any(looks_turkish(s) for s in strs):
        return [tr_lower, tr_title, tr_upper]
    if lang == "de" and any(c in s for s in strs for c in "ßẞ"):
        return [de_upper]
    return []


def add_variants(gt: list, entry: dict, lang: str, on_add) -> int:
    added = 0
    for call in gt or []:
        for fn, params in call.items():
            props = props_for(entry, fn)
            for p, answers in params.items():
                if not isinstance(answers, list):
                    continue
                schema = props.get(p)
                keys = {equivalence_key(v, schema, answers) for v in answers} - {None}
                out = []
                for v in answers:
                    out.append(v)
                    if equivalence_key(v, schema, answers) is None:
                        continue
                    for t in transforms_for(lang, v):
                        nv = map_strings(v, t)
                        k = equivalence_key(nv, schema, answers)
                        if k is not None and k not in keys:
                            keys.add(k)
                            out.append(nv)
                            on_add(fn, p, v, nv)
                            added += 1
                params[p] = out
    return added


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--benchmark", required=True, help="Folder under data/benchmarks/.")
    ap.add_argument("--dry-run", action="store_true", help="Only report what would be added.")
    ap.add_argument("--quiet", action="store_true", help="Per-file totals only.")
    args = ap.parse_args()

    bench_root = BENCHMARKS_ROOT / args.benchmark
    if not bench_root.is_dir():
        sys.exit(f"Benchmark folder not found: {bench_root}")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    total_vals = total_files = total_csvs = 0
    entries_by_file: dict[str, dict] = {}
    langs: dict[str, str] = {}

    for lang in ("de", "tr"):
        for path in sorted((bench_root / lang).glob("*.jsonl")):
            rel = path.relative_to(bench_root).as_posix()
            if lang == "tr" and not tr_target_file(path.stem):
                print(f"{rel:45s} skipped (English target values)")
                continue
            langs[rel] = lang
            lines = path.read_text(encoding="utf-8").split("\n")
            entries, n_added, n_entries = {}, 0, 0
            for i, line in enumerate(lines):
                if not line.strip():
                    continue
                entry = json.loads(line)
                entries[entry["id"]] = entry
                adds = []
                r = add_variants(entry.get("ground_truth"), entry, lang,
                                 lambda fn, p, v, nv: adds.append(f"{fn}.{p}: {v!r} + {nv!r}"))
                if r:
                    n_added += r
                    n_entries += 1
                    lines[i] = json.dumps(entry, ensure_ascii=False)
                    if not args.quiet:
                        for a in adds:
                            print(f"  {rel} {entry['id']}: {a}")
            entries_by_file[rel] = entries
            print(f"{rel:45s} added {n_added} value(s) in {n_entries} entr{'y' if n_entries == 1 else 'ies'}")
            total_vals += n_added
            if n_added and not args.dry_run:
                backup(path, args.benchmark, stamp)
                path.write_text("\n".join(lines), encoding="utf-8")
                total_files += 1

    rev_dir = REVIEWS_ROOT / args.benchmark
    for csv_path in sorted(rev_dir.glob("*.review.csv")) if rev_dir.is_dir() else []:
        rows = list(csv.DictReader(io.StringIO(csv_path.read_text(encoding="utf-8-sig"), newline="")))
        if not rows:
            continue
        fields, n = list(rows[0].keys()), 0
        for row in rows:
            rel = (row.get("file") or "").split("/", 1)[-1]
            entry = entries_by_file.get(rel, {}).get(row["id"])
            if not row.get("final_ground_truth") or entry is None:
                continue
            gt = json.loads(row["final_ground_truth"])
            if add_variants(gt, entry, langs[rel], lambda *a: None):
                row["final_ground_truth"] = json.dumps(gt, ensure_ascii=False)
                n += 1
        if not n:
            continue
        print(f"{csv_path.relative_to(DATA_ROOT).as_posix():45s} final_ground_truth updated in {n} row(s)")
        if not args.dry_run:
            backup(csv_path, args.benchmark, stamp)
            buf = io.StringIO(newline="")
            w = csv.DictWriter(buf, fieldnames=fields, lineterminator="\r\n")
            w.writeheader()
            w.writerows(rows)
            csv_path.write_text("﻿" + buf.getvalue(), encoding="utf-8", newline="")
            total_csvs += 1

    print(f"\n{total_vals} variant value(s) " + ("found (dry run: nothing written)." if args.dry_run else
          f"added; rewrote {total_files} data file(s) and {total_csvs} review CSV(s). "
          f"Backups: {(BACKUP_ROOT / args.benchmark).relative_to(PACKAGE_ROOT).as_posix()}/"))


if __name__ == "__main__":
    main()
