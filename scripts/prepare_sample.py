"""Build a ~100-Wikipedia-page quickstart slice of BEIR Natural Questions.

Pages are chosen so the sample is demonstrably answerable, not at random:
work backward from real NQ test queries' gold passages — pick queries, pull
their gold corpus ids from qrels, fetch just those passages (streamed, not
the full ~2.68M-passage download), group into pages by title, and keep a
query only if at least one of its gold passages survives into the final page
set. scripts/ask.py then has queries it can answer correctly against the
ingested sample.

Schema (verified empirically against the live HF datasets, not assumed):
  - BeIR/nq "queries" split "queries": {_id, title, text} — title is empty
    for NQ; text is the question.
  - BeIR/nq-qrels split "test": {query-id, corpus-id, score} — corpus-id
    values like "doc123".
  - BeIR/nq "corpus" split "corpus": {_id, title, text} — _id like "doc123",
    title is the Wikipedia page title.
  - Surprise: every qrels corpus-id observed falls in [0, 117680], out of a
    corpus with ~2.68M passages — BEIR puts the queries' relevant passages
    first and pads with distractors after. So streaming only needs to cover
    roughly the first ~120k corpus rows, not the whole corpus.

Usage:
    uv run python scripts/prepare_sample.py [--force] [--target-pages 100]
"""

import argparse
import json
import sys
from pathlib import Path

from datasets import load_dataset

OUT_PATH = Path(__file__).resolve().parents[1] / ".data_cache" / "nq_sample_100pages.json"
CORPUS_SCAN_CAP = 130_000  # qrels corpus-ids observed to max out at 117680
QUERY_POOL_STEP = 30


def query_sort_key(query_id: str) -> int:
    return int(query_id.replace("test", ""))


def corpus_sort_key(corpus_id: str) -> int:
    return int(corpus_id.replace("doc", ""))


def load_queries_and_qrels() -> tuple[dict, dict]:
    print("loading queries + qrels (small, full load)...", file=sys.stderr)
    queries_ds = load_dataset("BeIR/nq", "queries", split="queries")
    queries = {r["_id"]: r["text"] for r in queries_ds}

    qrels_ds = load_dataset("BeIR/nq-qrels", split="test")
    qrels: dict[str, list[str]] = {}
    for r in qrels_ds:
        if r["score"] > 0:
            qrels.setdefault(r["query-id"], []).append(r["corpus-id"])

    return queries, qrels


def fetch_corpus_passages(target_ids: set[str]) -> dict[str, dict]:
    """Stream the corpus, collecting only rows whose _id is in target_ids."""
    print(f"streaming corpus for {len(target_ids)} target passages...", file=sys.stderr)
    corpus_stream = load_dataset("BeIR/nq", "corpus", split="corpus", streaming=True)
    found: dict[str, dict] = {}
    remaining = set(target_ids)
    for i, row in enumerate(corpus_stream):
        if row["_id"] in remaining:
            found[row["_id"]] = {"title": row["title"], "text": row["text"]}
            remaining.discard(row["_id"])
            if not remaining:
                break
        if i >= CORPUS_SCAN_CAP:
            print(
                f"  hit scan cap ({CORPUS_SCAN_CAP}) with {len(remaining)} ids still unresolved",
                file=sys.stderr,
            )
            break
    return found


def build_sample(target_pages: int) -> dict:
    queries, qrels = load_queries_and_qrels()
    sorted_query_ids = sorted(qrels.keys(), key=query_sort_key)

    pool_size = QUERY_POOL_STEP
    passages: dict[str, dict] = {}
    pool_query_ids: list[str] = []

    while True:
        pool_query_ids = sorted_query_ids[:pool_size]
        target_ids = {cid for qid in pool_query_ids for cid in qrels[qid]}
        passages = fetch_corpus_passages(target_ids)

        pages_so_far = {p["title"] for p in passages.values()}
        print(
            f"pool_size={pool_size} -> {len(target_ids)} target passages, "
            f"{len(passages)} resolved, {len(pages_so_far)} unique pages",
            file=sys.stderr,
        )
        if len(pages_so_far) >= target_pages or pool_size >= len(sorted_query_ids):
            break
        pool_size += QUERY_POOL_STEP

    # Deterministic trim to exactly target_pages: sort titles alphabetically.
    all_titles = sorted({p["title"] for p in passages.values()})
    kept_titles = set(all_titles[:target_pages])

    pages: dict[str, list[dict]] = {}
    for corpus_id, p in passages.items():
        if p["title"] not in kept_titles:
            continue
        pages.setdefault(p["title"], []).append({"passage_id": corpus_id, "text": p["text"]})

    for title, chunk_list in pages.items():
        chunk_list.sort(key=lambda c: corpus_sort_key(c["passage_id"]))
        for i, chunk in enumerate(chunk_list, start=1):
            chunk["annotation_name"] = f"chunk-{i:04d}"

    demo_queries = []
    for qid in pool_query_ids:
        gold_ids = qrels[qid]
        answer_pages = sorted(
            {passages[cid]["title"] for cid in gold_ids if cid in passages and passages[cid]["title"] in kept_titles}
        )
        if answer_pages:
            demo_queries.append(
                {
                    "query_id": qid,
                    "text": queries[qid],
                    "answer_pages": answer_pages,
                    "gold_passage_ids": gold_ids,
                }
            )

    return {
        "pages": {
            title: [
                {"annotation_name": c["annotation_name"], "passage_id": c["passage_id"], "text": c["text"]}
                for c in chunk_list
            ]
            for title, chunk_list in pages.items()
        },
        "demo_queries": demo_queries,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--target-pages", type=int, default=100)
    args = parser.parse_args()

    if OUT_PATH.exists() and not args.force:
        print(f"{OUT_PATH} already exists, skipping (use --force to rebuild)", file=sys.stderr)
        sample = json.loads(OUT_PATH.read_text())
    else:
        sample = build_sample(args.target_pages)
        OUT_PATH.parent.mkdir(exist_ok=True)
        OUT_PATH.write_text(json.dumps(sample, indent=2))
        print(f"wrote {OUT_PATH}", file=sys.stderr)

    n_pages = len(sample["pages"])
    n_chunks = sum(len(v) for v in sample["pages"].values())
    n_demo = len(sample["demo_queries"])
    print(f"\npages: {n_pages}")
    print(f"total chunks/passages: {n_chunks}")
    print(f"demo queries: {n_demo}")
    if sample["demo_queries"]:
        ex = sample["demo_queries"][0]
        print(f"example demo query: {ex['text']!r} -> {ex['answer_pages']}")


if __name__ == "__main__":
    main()
