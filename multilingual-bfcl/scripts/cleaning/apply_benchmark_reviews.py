"""
apply_benchmark_reviews.py — apply the ground-truth review (from "analysis gui/benchmark_review.html") to a
benchmark and to the variants derived from the reviewed file, writing the result to a
separate benchmark folder.

Input
  data/benchmark_reviews/<benchmark>/<stem>.review.csv     one row per entry id
  data/benchmarks/<benchmark>/<lang>/*.jsonl

Which files a review CSV is applied to
  <stem>.review.csv always applies to <lang>/<stem>.jsonl. When <stem> is the
  native_query_native_target experiment (level "full", e.g. he_native_query_native_target)
  it is also applied to the variants built from it:

    <lang>_native_qt_lang_hints   everything; edited descriptions keep the appended
                       " Languages: English, Hebrew." descriptor
    <lang>_native_qt_func_descs   everything EXCEPT function/parameter description text (those
                       are translated there); defaults and enums ARE changed, because
                       build_native_all_cues.py requires func_desc and lang_desc to have
                       identical function structure
    <lang>_native_qt_all_cues  is NOT written: rebuild it afterwards with
                       build_native_all_cues.py --benchmark <output-benchmark>

  English edits (en_<stem>.review.csv, e.g. en_baseline.review.csv, made in the page's
  "English benchmark" mode) apply to en/en_<stem>.jsonl the same way. They are NOT propagated
  to the translated files.

  Every other file (other locales, unreviewed en/ files, _query, manifests) is copied unchanged.

What is applied, per reviewed entry
  entry_removed          the entry is dropped
  query_changes          message content replaced (only if it still equals "old")
  removed/added_params   ground-truth parameters deleted / created
  removed/added_values   acceptable values removed / appended
  function_desc_changes  function description replaced   (not in _func_desc)
  param_desc_changes     parameter description replaced  (not in _func_desc)
  removed_defaults       "default" key deleted
  enum_changes           enum (or items.enum) replaced, or deleted when removed
  For the reviewed file itself, the resulting ground truth is checked against the CSV's
  final_ground_truth column.

Output
  data/benchmarks/<output-benchmark>/<lang>/<same file name>.jsonl
  data/benchmarks/<output-benchmark>/gt_fix_manifest.json
  Unchanged lines are copied byte-for-byte.

Single files (--file, repeatable)
  Only the named data files are fixed; nothing else is copied. A file gets its own review, or,
  for a _lang_hints / _func_descs variant, the review of the file it was built from (files that
  share that review but were not named are listed, not changed). The result goes to
  <output-benchmark>/<lang>/<file>.jsonl (other files there are left alone, the manifest is
  merged), or with --in-place overwrites the source file after backing it up to
  data/benchmark_backups/<benchmark>/<lang>/<file>.<timestamp>.jsonl. Re-applying a review to
  an already fixed file is harmless (edits already present are counted as "already").

Usage
  python scripts/cleaning/apply_benchmark_reviews.py --benchmark X --dry-run          # report only
  python scripts/cleaning/apply_benchmark_reviews.py --benchmark X                    # X -> X_gt
  python scripts/cleaning/apply_benchmark_reviews.py --benchmark X --output-benchmark Y --force
  python scripts/cleaning/apply_benchmark_reviews.py --benchmark X --file en_baseline              # -> X_gt/en/en_baseline.jsonl
  python scripts/cleaning/apply_benchmark_reviews.py --benchmark X --file en_baseline --in-place   # fix X/en/en_baseline.jsonl
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[2]  # scripts/cleaning/ -> multilingual-bfcl/
sys.path.insert(0, str(PACKAGE_ROOT / "src"))
from multilingual_bfcl.experiment_names import derived_stem, level_of_stem  # noqa: E402
DATA_ROOT = PACKAGE_ROOT / "data"
BENCHMARKS_ROOT = DATA_ROOT / "benchmarks"
REVIEWS_ROOT = DATA_ROOT / "benchmark_reviews"

# Appended by add_language_hints.py, e.g. " Languages: English, Hebrew."
LANG_SUFFIX_RE = re.compile(r"( Languages?: [^.]*\.)$")

# variant built on a level-"full" file (e.g. he_native_query_native_target) -> mode.
# derived_stem() maps (stem, "lang_desc") -> <lang>_native_qt_lang_hints, etc.
DERIVED = {"lang_desc": "lang_desc", "func_desc": "func_desc"}
REBUILD_VARIANT = "full_full"  # full + full_full == full_full_full (<lang>_native_qt_all_cues)


def pkg_rel(p: Path) -> str:
    """Path relative to the package root when possible (for printing and the manifest)."""
    p = p.resolve()
    return p.relative_to(PACKAGE_ROOT).as_posix() if p.is_relative_to(PACKAGE_ROOT) else str(p)


def jkey(v) -> str:
    return json.dumps(v, sort_keys=True, ensure_ascii=False)


def jload(s: str, default):
    return json.loads(s) if s and s.strip() else default


# ---------------------------------------------------------------- review CSV
def load_review(csv_path: Path) -> dict[str, dict]:
    """id -> parsed change set (only rows that change something)."""
    out = {}
    with open(csv_path, encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            if row.get("entry_removed") != "true" and row.get("has_changes") != "true":
                continue
            out[row["id"]] = {
                "removed": row.get("entry_removed") == "true",
                "query": jload(row.get("query_changes", ""), []),
                "fn_desc": jload(row.get("function_desc_changes", ""), []),
                "param_desc": jload(row.get("param_desc_changes", ""), []),
                "defaults": jload(row.get("removed_defaults", ""), []),
                "enums": jload(row.get("enum_changes", ""), []),
                "rm_vals": jload(row.get("removed_values", ""), {}),
                "add_vals": jload(row.get("added_values", ""), {}),
                "rm_params": jload(row.get("removed_params", ""), []),
                "add_params": jload(row.get("added_params", ""), []),
                "final_gt": jload(row.get("final_ground_truth", ""), None),
            }
    return out


# ---------------------------------------------------------------- appliers
def split_key(k: str) -> tuple[str, str]:
    fn, p = k.rsplit(".", 1)  # function names may contain dots, params don't
    return fn, p


def gt_call(gt: list, fn: str) -> dict | None:
    for call in gt:
        if fn in call:
            return call[fn]
    return None


def apply_gt(entry: dict, ch: dict, stats: Counter, warn) -> None:
    gt = entry.get("ground_truth") or []
    for k in ch["rm_params"]:
        fn, p = split_key(k)
        call = gt_call(gt, fn)
        if call is not None and p in call:
            del call[p]
            stats["gt_params_removed"] += 1
    for k in ch["add_params"]:
        fn, p = split_key(k)
        call = gt_call(gt, fn)
        if call is None:
            warn(f"ground truth has no call to {fn} (adding param {p})")
        elif p not in call:
            call[p] = []
            stats["gt_params_added"] += 1
    for k, vals in ch["rm_vals"].items():
        fn, p = split_key(k)
        call = gt_call(gt, fn)
        if call is None or p not in call:
            continue  # parameter removed as a whole
        drop = {jkey(v) for v in vals}
        before = len(call[p])
        call[p] = [v for v in call[p] if jkey(v) not in drop]
        stats["gt_values_removed"] += before - len(call[p])
    for k, vals in ch["add_vals"].items():
        fn, p = split_key(k)
        call = gt_call(gt, fn)
        if call is None or p not in call:
            warn(f"cannot add values to missing ground-truth param {k}")
            continue
        have = {jkey(v) for v in call[p]}
        for v in vals:
            if jkey(v) not in have:
                call[p].append(v)
                have.add(jkey(v))
                stats["gt_values_added"] += 1


def apply_query(entry: dict, ch: dict, stats: Counter, warn) -> None:
    msgs = (entry.get("messages") or [[]])[0]
    for q in ch["query"]:
        i = q["index"]
        if i >= len(msgs):
            warn(f"query turn {i + 1} does not exist")
        elif msgs[i].get("content") == q["new"]:
            stats["query_already_applied"] += 1
        elif msgs[i].get("content") == q["old"]:
            msgs[i]["content"] = q["new"]
            stats["query_edited"] += 1
        else:
            warn(f"query turn {i + 1} differs from the reviewed original; not changed")


def replace_desc(holder: dict, old: str, new: str) -> str:
    """Returns 'changed' | 'already' | 'mismatch'. Keeps a trailing Languages: descriptor."""
    cur = holder.get("description", "")
    suffix = ""
    m = LANG_SUFFIX_RE.search(cur)
    if cur not in (old, new) and m:
        cur, suffix = cur[: m.start()], m.group(1)
    if cur == new:
        return "already"
    if cur != old:
        return "mismatch"
    holder["description"] = new + suffix
    return "changed"


def find_fn(entry: dict, name: str) -> dict | None:
    return next((f for f in entry.get("function") or [] if f.get("name") == name), None)


def props_of(fn: dict | None) -> dict:
    return ((fn or {}).get("parameters") or {}).get("properties") or {}


def apply_schema(entry: dict, ch: dict, mode: str, stats: Counter, warn) -> None:
    if mode != "func_desc":
        for c in ch["fn_desc"]:
            fn = find_fn(entry, c["name"])
            if fn is None:
                warn(f"function {c['name']} not found (description edit)")
                continue
            r = replace_desc(fn, c["old"], c["new"])
            stats[f"fn_desc_{r}"] += 1
            if r == "mismatch":
                warn(f"description of {c['name']} differs from the reviewed original; not changed")
        for c in ch["param_desc"]:
            sp = props_of(find_fn(entry, c["function"])).get(c["param"])
            if sp is None:
                warn(f"parameter {c['function']}.{c['param']} not found (description edit)")
                continue
            r = replace_desc(sp, c["old"], c["new"])
            stats[f"param_desc_{r}"] += 1
            if r == "mismatch":
                warn(f"description of {c['function']}.{c['param']} differs from the reviewed original; not changed")
    for c in ch["defaults"]:
        sp = props_of(find_fn(entry, c["function"])).get(c["param"])
        if sp is None:
            warn(f"parameter {c['function']}.{c['param']} not found (default removal)")
        elif "default" in sp:
            del sp["default"]
            stats["defaults_removed"] += 1
        else:
            stats["default_already_absent"] += 1
    for c in ch["enums"]:
        sp = props_of(find_fn(entry, c["function"])).get(c["param"])
        if sp is not None and c["scope"] == "items.enum":
            sp = sp.get("items")
        if not isinstance(sp, dict):
            warn(f"{c['function']}.{c['param']} ({c['scope']}) not found (enum edit)")
            continue
        if "enum" in sp and jkey(sp["enum"]) not in (jkey(c["old"]), jkey(c["new"])):
            warn(f"enum of {c['function']}.{c['param']} differs from the reviewed original; overwritten anyway")
        if c["removed"]:
            if "enum" in sp:
                del sp["enum"]
                stats["enums_removed"] += 1
        elif sp.get("enum") != c["new"]:
            sp["enum"] = c["new"]
            stats["enums_edited"] += 1


# ---------------------------------------------------------------- per file
def process_file(src: Path, dst: Path, review: dict, mode: str, check_final: bool, dry_run: bool) -> dict:
    stats: Counter = Counter()
    warnings: list[str] = []
    seen = set()
    out_lines = []
    for line in src.read_text(encoding="utf-8").split("\n"):
        if not line.strip():
            out_lines.append(line)
            continue
        entry = json.loads(line)
        stats["entries"] += 1
        ch = review.get(entry["id"])
        if ch is None:
            out_lines.append(line)
            continue
        seen.add(entry["id"])
        if ch["removed"]:
            stats["entries_dropped"] += 1
            continue
        warn = lambda msg, _id=entry["id"]: warnings.append(f"{_id}: {msg}")
        before = json.dumps(entry, ensure_ascii=False)
        apply_query(entry, ch, stats, warn)
        apply_gt(entry, ch, stats, warn)
        apply_schema(entry, ch, mode, stats, warn)
        if ch["final_gt"] is not None and entry.get("ground_truth") != ch["final_gt"]:
            if check_final:
                warn("resulting ground truth differs from the CSV's final_ground_truth")
            else:
                stats["gt_differs_from_reviewed_final"] += 1
        after = json.dumps(entry, ensure_ascii=False)
        if after != before:
            stats["entries_changed"] += 1
            out_lines.append(after)
        else:
            out_lines.append(line)
    if not dry_run:
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text("\n".join(out_lines), encoding="utf-8")
    return {"mode": mode, "stats": dict(stats), "warnings": warnings,
            "reviewed_ids_not_in_file": sorted(set(review) - seen)}


def resolve_targets(src_root: Path, names: list[str]) -> list[Path]:
    """--file values (stem, file name or <lang>/<file>.jsonl) -> data files in src_root."""
    out = []
    for name in names:
        direct = src_root / name
        if direct.is_file():
            out.append(direct.resolve())
            continue
        fname = Path(name).name
        if not fname.endswith(".jsonl"):
            fname += ".jsonl"
        hits = [p for p in src_root.rglob(fname) if p.is_file()]
        if len(hits) != 1:
            sys.exit(f"--file {name}: {'no' if not hits else len(hits)} matching .jsonl file(s) in {src_root}")
        out.append(hits[0].resolve())
    return out


def merge_manifest(path: Path, fields: dict, files: dict) -> None:
    """Single-file runs add their files to the target folder's manifest; existing top-level
    fields (how the folder was built) are kept, and the run's details go on each file entry."""
    old = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    files = {k: {**v, **fields} for k, v in files.items()}
    top = {k: v for k, v in fields.items() if k != "applied_at"}
    merged = {**top, **old, "updated_at": fields["applied_at"], "files": {**old.get("files", {}), **files}}
    path.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", required=True, help="Source folder under data/benchmarks/.")
    ap.add_argument("--reviews-dir", type=Path, help="Folder with *.review.csv (default: data/benchmark_reviews/<benchmark>).")
    ap.add_argument("--output-benchmark", help="Output folder under data/benchmarks/ (default: <benchmark>_gt).")
    ap.add_argument("--file", action="append", metavar="NAME",
                    help="Only fix this data file (stem, file name or <lang>/<file>.jsonl); repeatable. "
                         "Nothing else is copied or written.")
    ap.add_argument("--in-place", action="store_true",
                    help="With --file: overwrite the file in the source benchmark (a backup goes to "
                         "data/benchmark_backups/<benchmark>/) instead of writing to the output benchmark.")
    ap.add_argument("--dry-run", action="store_true", help="Report what would change without writing anything.")
    ap.add_argument("--force", action="store_true", help="Overwrite existing output files.")
    args = ap.parse_args()

    src_root = BENCHMARKS_ROOT / args.benchmark
    rev_dir = args.reviews_dir or REVIEWS_ROOT / args.benchmark
    if args.in_place and not args.file:
        sys.exit("--in-place needs --file.")
    if args.in_place and args.output_benchmark:
        sys.exit("--in-place and --output-benchmark are mutually exclusive.")
    out_name = args.benchmark if args.in_place else (args.output_benchmark or f"{args.benchmark}_gt")
    out_root = BENCHMARKS_ROOT / out_name
    if not src_root.is_dir():
        sys.exit(f"Benchmark folder not found: {src_root}")
    csvs = sorted(rev_dir.glob("*.review.csv"))
    if not csvs:
        sys.exit(f"No *.review.csv files in {rev_dir}")
    if not args.in_place and out_root.resolve() == src_root.resolve():
        sys.exit("Output folder must differ from the source benchmark folder (use --file ... --in-place to fix in place).")
    targets = resolve_targets(src_root, args.file) if args.file else None
    if targets is None and out_root.exists() and any(out_root.rglob("*.jsonl")) and not args.force and not args.dry_run:
        sys.exit(f"{out_root} already has .jsonl files; pass --force to overwrite.")

    # plan: target file -> (review, mode, check_final, review csv)
    plan: dict[Path, tuple] = {}
    no_rebuild: dict[Path, Path] = {}  # all_cues file -> review CSV it depends on
    for csv_path in csvs:
        stem = csv_path.name[: -len(".review.csv")]
        lang = stem.split("_")[0]
        base = (src_root / lang / f"{stem}.jsonl").resolve()
        if not base.is_file():
            if targets is None:
                sys.exit(f"{csv_path.name}: matching data file not found: {base}")
            continue  # unrelated stale review; irrelevant when fixing single files
        review = load_review(csv_path)
        plan[base] = (review, "base", True, csv_path)
        if level_of_stem(stem, lang) == "full":
            for variant, mode in DERIVED.items():
                p = (src_root / lang / f"{derived_stem(stem, lang, variant)}.jsonl").resolve()
                if p.is_file():
                    plan[p] = (review, mode, False, csv_path)
            fff = (src_root / lang / f"{derived_stem(stem, lang, REBUILD_VARIANT)}.jsonl").resolve()
            if fff.is_file() and review:
                no_rebuild[fff] = csv_path

    if targets is None:
        files = [p.resolve() for p in sorted(src_root.rglob("*")) if p.is_file()]
    else:
        files = targets
        for t in targets:
            if t in no_rebuild:
                sys.exit(f"{t.relative_to(src_root.resolve()).as_posix()} is built from other files: fix those, "
                         f"then rebuild it with build_native_all_cues.py.")
            if t not in plan:
                sys.exit(f"No review CSV in {pkg_rel(rev_dir)} applies to {t.name}.")
    for csv_path in sorted({plan[f][3] for f in files if f in plan}):
        review = load_review(csv_path)
        n_rm = sum(c["removed"] for c in review.values())
        print(f"{pkg_rel(csv_path)}: {len(review)} entries with changes ({n_rm} removed)")
    print()

    report, problems = {}, False
    backups = []
    for src in files:
        rel = src.relative_to(src_root.resolve())
        dst = out_root / rel
        if src in no_rebuild:
            print(f"{rel.as_posix():45s} NOT written: rebuild with build_native_all_cues.py")
            continue
        if src not in plan:
            if src.name in ("gt_fix_manifest.json",):
                continue
            if not args.dry_run:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
            if src.suffix == ".jsonl":
                print(f"{rel.as_posix():45s} copied unchanged")
            continue
        review, mode, check_final, csv_path = plan[src]
        if targets is not None and not args.in_place and dst.exists() and not args.force and not args.dry_run:
            sys.exit(f"{pkg_rel(dst)} already exists; pass --force to overwrite.")
        if args.in_place and not args.dry_run:
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            bak = DATA_ROOT / "benchmark_backups" / args.benchmark / rel.parent / f"{src.stem}.{stamp}.jsonl"
            bak.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, bak)
            backups.append(bak)
        res = process_file(src, dst, review, mode, check_final, args.dry_run)
        res["review_csv"] = pkg_rel(csv_path)
        report[rel.as_posix()] = res
        s = res["stats"]
        print(f"{rel.as_posix():45s} [{mode}] entries {s.get('entries', 0)} -> changed {s.get('entries_changed', 0)}, "
              f"dropped {s.get('entries_dropped', 0)}")
        detail = {k: v for k, v in s.items() if k not in ("entries", "entries_changed", "entries_dropped") and v}
        if detail:
            print("    " + ", ".join(f"{k}={v}" for k, v in sorted(detail.items())))
        if res["reviewed_ids_not_in_file"]:
            print(f"    reviewed ids not in this file (skipped): {', '.join(res['reviewed_ids_not_in_file'])}")
        for w in res["warnings"]:
            problems = True
            print(f"    ! {w}")

    # Other files built from the same review that were not part of this single-file run.
    if targets is not None:
        used = {plan[t][3] for t in targets}
        for p in sorted(p for p, v in plan.items() if v[3] in used and p not in targets):
            print(f"note: {p.relative_to(src_root.resolve()).as_posix()} also uses this review and was not changed "
                  f"(add --file {p.stem} to include it)")

    if not args.dry_run:
        fields = {
            "created_at" if targets is None else "applied_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source_benchmark": args.benchmark,
            "review_dir": pkg_rel(rev_dir),
        }
        manifest_path = out_root / "gt_fix_manifest.json"
        if targets is None:
            fields["needs_rebuild"] = [p.relative_to(src_root.resolve()).as_posix() for p in no_rebuild]
            manifest_path.write_text(json.dumps({**fields, "files": report}, ensure_ascii=False, indent=2), encoding="utf-8")
        else:
            out_root.mkdir(parents=True, exist_ok=True)
            merge_manifest(manifest_path, fields, report)
        for b in backups:
            print(f"Backup: {pkg_rel(b)}")
        print(f"\nWrote {pkg_rel(out_root) if targets is None else ', '.join(pkg_rel(out_root / r) for r in report)}")
    else:
        print("\nDry run: nothing written.")
    # all_cues is built from the func_desc + lang_desc variants: rebuild it when one of those changed.
    rebuild = list(no_rebuild) if targets is None else \
        [p for p, c in no_rebuild.items() if any(plan[t][3] == c and plan[t][1] != "base" for t in targets)]
    for p in rebuild:
        lang = p.parent.name
        print(f"Next: python scripts/benchmark_construction/build_native_all_cues.py --benchmark {out_name} --locale {lang}")
    if problems:
        print("WARNING: some changes could not be applied cleanly (see '!' lines above).")


if __name__ == "__main__":
    main()
