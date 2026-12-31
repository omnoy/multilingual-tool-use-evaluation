"""
build_review_site.py: package data/benchmarks/**/*.jsonl for the hosted review page
(review_site/index.html, published as a Claude artifact for native-speaker reviewers).

Writes
  review_site/data/<benchmark>/<lang>/<file>.json   one JSON array, one entry per line
  review_site/data/manifest.json                    [{path, name, bench, lang, n}, ...]

`path` keeps the original "<benchmark>/<lang>/<file>.jsonl" form, so the CSV "file" column
matches what benchmark_review.html writes.

Usage:  python "analysis gui/build_review_site.py"   (from multilingual-bfcl/)
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent / "data" / "benchmarks"
OUT = HERE / "review_site" / "data"
SKIP_DIR = re.compile(r"^(backups?|old|\.)", re.I)
REVIEW = re.compile(r"_l2_qt_transl_tool_descs\.jsonl$")


def read_jsonl(p: Path):
    """Same rules as benchmark_review.html: one object per line, or several concatenated
    objects on a line; lines that still don't parse are skipped with a warning."""
    out = []
    for n, line in enumerate(p.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
            continue
        except json.JSONDecodeError:
            pass
        try:
            out.extend(json.loads(x) for x in re.sub(r'}\s*{"id"', '}\n{"id"', line).split("\n"))
        except json.JSONDecodeError:
            print(f"  ! skipped unparseable line {n} of {p.name}")
    return out


def main():
    manifest = []
    paths = [p for p in sorted(BENCH.rglob("*.jsonl"))
             if not any(SKIP_DIR.match(part) for part in p.relative_to(BENCH).parts[:-1])]
    # Reviewers only tag the <lang>_l2_qt_transl_tool_descs files (native query, native ground truth and
    # translated descriptions in one); the English file of the same benchmark ships as the reference.
    # Beside each, the <lang>_l2_query_eng_target file is shown for query-only review.
    review = [p for p in paths if REVIEW.search(p.name)]
    benches = {p.relative_to(BENCH).parts[0] for p in review}
    query = [q for p in review if (q := p.with_name(p.name.replace("_l2_qt_transl_tool_descs", "_l2_query_eng_target"))).exists()]
    roles = {**{p: "primary" for p in review}, **{p: "query" for p in query}}
    paths = review + query + [p for p in paths if p.parent.name == "en" and p.relative_to(BENCH).parts[0] in benches]
    for p in paths:
        rel = p.relative_to(BENCH)
        entries = read_jsonl(p)
        dest = OUT / rel.with_suffix(".json")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text("[\n" + ",\n".join(json.dumps(e, ensure_ascii=False) for e in entries) + "\n]\n", encoding="utf-8")
        parts = rel.parts
        manifest.append({"path": rel.as_posix(), "name": p.name, "bench": parts[0] if len(parts) > 2 else "",
                         "lang": parts[-2] if len(parts) > 1 else "", "n": len(entries), "role": roles.get(p, "reference")})
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(manifest)} files -> {OUT}")


if __name__ == "__main__":
    main()
