"""Build the full-ingest manifest: stream the entire BeIR/nq corpus, group by
title into per-page chunk-groups, and write a JSONL manifest (one line per
page) for the Step Functions Distributed Map to iterate.

Each line matches the ingest Lambda's event shape exactly — {"title": ...,
"chunks": [...]} — so no handler changes are needed. A page is split across
multiple lines when it would exceed either limit below; each part gets a
distinct display title ("<title> (part 2)"), which slugify_title() turns into
a distinct source key.

Splitting is capped by BOTH constraints, because either can bite first:
  - AWS's 1,000-annotations-per-object limit (one title has 1,137 passages).
  - Step Functions' 256KB per-item limit — the ItemReader rejects the *whole*
    manifest if any single line exceeds it, and a few large passages can blow
    the budget well before 1,000 chunks. Splitting measures the actual
    json.dumps() size and halves the slice until it fits.

Usage:
    uv run python scripts/prepare_manifest.py [--force]
"""

import argparse
import json
import sys
from pathlib import Path

from datasets import load_dataset

OUT_PATH = Path(__file__).resolve().parents[1] / ".data_cache" / "ingest_manifest.jsonl"
MAX_CHUNKS_PER_OBJECT = 1000  # AWS annotation-per-object limit
MAX_ITEM_BYTES = 200_000  # margin under Step Functions' 262,144-byte (256KB) state-input limit


def corpus_sort_key(corpus_id: str) -> int:
    return int(corpus_id.replace("doc", ""))


def make_chunks(row_slice: list[tuple[int, str, str]]) -> list[dict]:
    return [
        {"annotation_name": f"chunk-{i:04d}", "passage_id": doc_id, "text": text}
        for i, (_, doc_id, text) in enumerate(row_slice, start=1)
    ]


def line_bytes(part_title: str, row_slice: list[tuple[int, str, str]]) -> int:
    return len(json.dumps({"title": part_title, "chunks": make_chunks(row_slice)}).encode("utf-8"))


def split_rows(rows: list[tuple[int, str, str]]) -> list[list[tuple[int, str, str]]]:
    """Split into parts capped by both MAX_CHUNKS_PER_OBJECT and MAX_ITEM_BYTES.

    Byte cap is checked against the actual serialized size (worst-case title
    placeholder, since the real part title's length is negligible next to
    chunk text) rather than an estimate, and enforced by halving — simple
    and correct, not byte-optimal, which is fine for the handful of titles
    this ever applies to.
    """
    parts = []
    start = 0
    while start < len(rows):
        end = min(start + MAX_CHUNKS_PER_OBJECT, len(rows))
        while end > start + 1 and line_bytes("X" * 40, rows[start:end]) > MAX_ITEM_BYTES:
            end = start + (end - start) // 2
        parts.append(rows[start:end])
        start = end
    return parts


def build_manifest() -> tuple[int, int]:
    print("streaming full corpus (this holds ~2-3GB in memory, takes a few minutes)...", file=sys.stderr)
    corpus_stream = load_dataset("BeIR/nq", "corpus", split="corpus", streaming=True)

    by_title: dict[str, list[tuple[int, str, str]]] = {}
    for i, row in enumerate(corpus_stream):
        by_title.setdefault(row["title"], []).append((corpus_sort_key(row["_id"]), row["_id"], row["text"]))
        if i % 500_000 == 0 and i > 0:
            print(f"  streamed {i:,} passages, {len(by_title):,} titles so far...", file=sys.stderr)

    print(f"streamed {sum(len(v) for v in by_title.values()):,} passages, {len(by_title):,} titles. writing manifest...", file=sys.stderr)

    n_entries = 0
    n_split_titles = 0
    max_line_bytes = 0
    OUT_PATH.parent.mkdir(exist_ok=True)
    with OUT_PATH.open("w") as f:
        for title, rows in by_title.items():
            rows.sort(key=lambda r: r[0])
            parts = split_rows(rows)
            if len(parts) > 1:
                n_split_titles += 1
                print(f"  splitting {title!r} ({len(rows)} chunks) into {len(parts)} parts", file=sys.stderr)

            for part_idx, part_rows in enumerate(parts, start=1):
                part_title = title if part_idx == 1 else f"{title} (part {part_idx})"
                line = json.dumps({"title": part_title, "chunks": make_chunks(part_rows)}) + "\n"
                max_line_bytes = max(max_line_bytes, len(line.encode("utf-8")))
                f.write(line)
                n_entries += 1

    print(f"max manifest line size: {max_line_bytes:,} bytes (cap: {MAX_ITEM_BYTES:,})", file=sys.stderr)
    assert max_line_bytes <= 262_144, f"a manifest line still exceeds Step Functions' 256KB limit: {max_line_bytes}"

    return n_entries, n_split_titles


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if OUT_PATH.exists() and not args.force:
        print(f"{OUT_PATH} already exists, skipping (use --force to rebuild)", file=sys.stderr)
        n_entries = sum(1 for _ in OUT_PATH.open())
        print(f"manifest entries: {n_entries}")
        return

    n_entries, n_split_titles = build_manifest()
    size_mb = OUT_PATH.stat().st_size / 1e6
    print(f"\nwrote {OUT_PATH} ({size_mb:.1f} MB)")
    print(f"manifest entries (Distributed Map items): {n_entries}")
    print(f"titles split across multiple objects: {n_split_titles}")


if __name__ == "__main__":
    main()
