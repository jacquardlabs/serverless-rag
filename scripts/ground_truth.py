"""Exact ground truth: the top-100 nearest passages per test query, by
brute-force cosine similarity over the full corpus embedding matrix
(~2.68M x 384 float32, ~4.1GB — fits in memory, so a batched NumPy matmul
locally is enough; no ANN index needed for the reference set).

Reads the Parquet shards the ingest Lambda wrote (`parquet-shards/*.parquet`,
passage_id + vector), so the corpus is never re-embedded. Query embedding
uses the exact same path as the query Lambda (no instruction prefix, queries
embedded identically to passages) — otherwise recall@k would measure an
embedding mismatch rather than search quality.

Vectors are L2-normalized at ingest, so cosine similarity is a plain dot
product here.

Usage:
    uv run python scripts/ground_truth.py [--top-k 100] [--query-batch-size 100]

Prereq: sync the Parquet shards locally first, e.g.
    aws s3 sync s3://<source-bucket>/parquet-shards/ .data_cache/parquet-shards/
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.common.embedder import OnnxBgeEmbedder  # noqa: E402
SHARD_DIR = REPO_ROOT / ".data_cache" / "parquet-shards"
QUERIES_PATH = REPO_ROOT / ".data_cache" / "test_queries.json"
OUT_PATH = REPO_ROOT / ".data_cache" / "ground_truth_top100.json"
MODEL_PATH = REPO_ROOT / ".model_cache" / "model_int8.onnx"
TOKENIZER_PATH = REPO_ROOT / ".model_cache" / "tokenizer.json"

TOP_K = 100
QUERY_BATCH_SIZE = 100  # 100 * 2.68M * 4 bytes ~= 1GB transient sim matrix per batch
QUERY_EMBED_BATCH_SIZE = 64
SHARD_LOAD_WORKERS = 32


def read_shard(path: Path) -> tuple[list[str], np.ndarray]:
    table = pq.read_table(path, columns=["passage_id", "vector"])
    ids = table.column("passage_id").to_pylist()
    vector_array = table.column("vector").combine_chunks()
    vecs = vector_array.values.to_numpy(zero_copy_only=False).reshape(-1, 384).astype(np.float32)
    return ids, vecs


def load_corpus_matrix() -> tuple[np.ndarray, list[str]]:
    import concurrent.futures

    shard_paths = sorted(SHARD_DIR.glob("*.parquet"))
    if not shard_paths:
        raise SystemExit(f"no parquet shards found under {SHARD_DIR} — run the sync first")
    print(f"loading {len(shard_paths):,} parquet shards...", file=sys.stderr)

    all_ids: list[str] = []
    all_vecs: list[np.ndarray] = []
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=SHARD_LOAD_WORKERS) as pool:
        for i, (ids, vecs) in enumerate(pool.map(read_shard, shard_paths)):
            all_ids.extend(ids)
            all_vecs.append(vecs)
            if i % 10_000 == 0 and i > 0:
                elapsed = time.time() - t0
                print(f"  {i:,}/{len(shard_paths):,} shards, {elapsed:.0f}s elapsed", file=sys.stderr)

    matrix = np.concatenate(all_vecs, axis=0)
    print(f"corpus matrix: {matrix.shape}, {matrix.nbytes / 1e9:.2f} GB, {time.time() - t0:.0f}s total", file=sys.stderr)
    return matrix, all_ids


def embed_queries(embedder: OnnxBgeEmbedder, query_ids: list[str], texts: list[str]) -> np.ndarray:
    print(f"embedding {len(texts):,} test queries...", file=sys.stderr)
    vectors: list[list[float]] = []
    for start in range(0, len(texts), QUERY_EMBED_BATCH_SIZE):
        vectors.extend(embedder.embed(texts[start : start + QUERY_EMBED_BATCH_SIZE]))
    return np.array(vectors, dtype=np.float32)


def top_k_sorted(sims: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized top-k (indices, scores) per row, sorted descending."""
    k = min(k, sims.shape[1])
    unsorted_idx = np.argpartition(sims, -k, axis=1)[:, -k:]
    row_idx = np.arange(sims.shape[0])[:, None]
    unsorted_scores = sims[row_idx, unsorted_idx]
    order = np.argsort(-unsorted_scores, axis=1)
    return np.take_along_axis(unsorted_idx, order, axis=1), np.take_along_axis(unsorted_scores, order, axis=1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--top-k", type=int, default=TOP_K)
    parser.add_argument("--query-batch-size", type=int, default=QUERY_BATCH_SIZE)
    args = parser.parse_args()

    matrix, passage_ids = load_corpus_matrix()

    queries = json.loads(QUERIES_PATH.read_text())
    query_ids = list(queries.keys())
    embedder = OnnxBgeEmbedder(MODEL_PATH, TOKENIZER_PATH)
    query_vectors = embed_queries(embedder, query_ids, [queries[qid] for qid in query_ids])

    ground_truth: dict[str, list[dict]] = {}
    t0 = time.time()
    for start in range(0, len(query_ids), args.query_batch_size):
        batch_qids = query_ids[start : start + args.query_batch_size]
        batch_vecs = query_vectors[start : start + args.query_batch_size]
        sims = batch_vecs @ matrix.T
        top_idx, top_scores = top_k_sorted(sims, args.top_k)

        for row, qid in enumerate(batch_qids):
            ground_truth[qid] = [
                {"passage_id": passage_ids[i], "score": float(s)}
                for i, s in zip(top_idx[row], top_scores[row])
            ]

        done = start + len(batch_qids)
        elapsed = time.time() - t0
        print(f"  {done:,}/{len(query_ids):,} queries, {elapsed:.0f}s elapsed", file=sys.stderr)

    OUT_PATH.write_text(json.dumps(ground_truth))
    print(f"wrote {OUT_PATH} ({len(ground_truth):,} queries x top-{args.top_k})", file=sys.stderr)


if __name__ == "__main__":
    main()
