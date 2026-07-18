"""Retrieval quality: recall@10 and recall@100 vs the brute-force ground
truth, plus nDCG@10 vs the qrels relevance judgments.

Queries the REAL S3 Vectors index directly (boto3 QueryVectors, topK=100 —
one call covers both recall@10 and recall@100, no need for two topK
passes) rather than going through the query Lambda/Function URL: this eval
is about ANN search quality, not the deployed request path (that's
scripts/bench_latency.py's job). Query embedding matches the deployed
query Lambda exactly — no instruction prefix — same reasoning as
scripts/ground_truth.py.

recall@k definition (standard ANN-benchmark convention): of the ground
truth's exact top-k nearest passages, what fraction does the real system's
top-k also return? |system_topk ∩ groundtruth_topk| / k.

nDCG@10: binary relevance from qrels (BeIR NQ qrels are all score=1),
standard formula, ideal ranking puts all relevant docs first.

Usage:
    uv run python scripts/eval_retrieval.py [--query-limit N]

Prereq: scripts/ground_truth.py must have already written
.data_cache/ground_truth_top100.json.
"""

import argparse
import concurrent.futures
import json
import math
import sys
import time
from pathlib import Path

import boto3
import numpy as np
from botocore.config import Config

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.common.embedder import OnnxBgeEmbedder  # noqa: E402
from src.common.timing import summarize  # noqa: E402

QUERIES_PATH = REPO_ROOT / ".data_cache" / "test_queries.json"
QRELS_PATH = REPO_ROOT / ".data_cache" / "qrels.json"
GROUND_TRUTH_PATH = REPO_ROOT / ".data_cache" / "ground_truth_top100.json"
MODEL_PATH = REPO_ROOT / ".model_cache" / "model_int8.onnx"
TOKENIZER_PATH = REPO_ROOT / ".model_cache" / "tokenizer.json"
OUT_PATH = REPO_ROOT / "results" / "retrieval_eval.json"

REGION = "us-east-1"
# Bucket name mirrors infra-stack.ts (serverless-rag-vectors-<account>).
ACCOUNT_ID = boto3.client("sts", region_name=REGION).get_caller_identity()["Account"]
VECTOR_BUCKET = f"serverless-rag-vectors-{ACCOUNT_ID}"
VECTOR_INDEX = "chunks"
TOP_K = 100
QUERY_EMBED_BATCH_SIZE = 64
QUERY_CONCURRENCY = 20  # QueryVectors calls are network I/O bound - safe to parallelize

RETRY_CONFIG = Config(retries={"mode": "adaptive", "max_attempts": 8})
S3VECTORS = boto3.client("s3vectors", region_name=REGION, config=RETRY_CONFIG)


def recall_at_k(system_ids: list[str], truth_ids: list[str], k: int) -> float:
    truth_k = set(truth_ids[:k])
    if not truth_k:
        return float("nan")
    system_k = set(system_ids[:k])
    return len(system_k & truth_k) / len(truth_k)


def ndcg_at_10(system_ids: list[str], relevant: dict[str, int]) -> float:
    dcg = sum(
        relevant.get(pid, 0) / math.log2(rank + 2) for rank, pid in enumerate(system_ids[:10])
    )
    ideal_gains = sorted(relevant.values(), reverse=True)[:10]
    idcg = sum(gain / math.log2(rank + 2) for rank, gain in enumerate(ideal_gains))
    if idcg == 0:
        return float("nan")
    return dcg / idcg


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--query-limit", type=int, default=None)
    args = parser.parse_args()

    queries = json.loads(QUERIES_PATH.read_text())
    qrels = json.loads(QRELS_PATH.read_text())
    ground_truth = json.loads(GROUND_TRUTH_PATH.read_text())

    query_ids = list(queries.keys())
    if args.query_limit:
        query_ids = query_ids[: args.query_limit]
    print(f"evaluating {len(query_ids):,} test queries against the live S3 Vectors index", file=sys.stderr)

    embedder = OnnxBgeEmbedder(MODEL_PATH, TOKENIZER_PATH)

    print("embedding queries...", file=sys.stderr)
    query_vectors: dict[str, list[float]] = {}
    for start in range(0, len(query_ids), QUERY_EMBED_BATCH_SIZE):
        batch_qids = query_ids[start : start + QUERY_EMBED_BATCH_SIZE]
        batch_vecs = embedder.embed([queries[qid] for qid in batch_qids])
        query_vectors.update(zip(batch_qids, batch_vecs))

    def run_one(qid: str) -> tuple[str, dict, float]:
        q0 = time.perf_counter()
        result = S3VECTORS.query_vectors(
            vectorBucketName=VECTOR_BUCKET,
            indexName=VECTOR_INDEX,
            topK=TOP_K,
            queryVector={"float32": query_vectors[qid]},
            returnMetadata=True,
            returnDistance=True,
        )
        ms = (time.perf_counter() - q0) * 1000

        system_ids = [hit["metadata"]["passage_id"] for hit in result["vectors"]]
        truth_ids = [e["passage_id"] for e in ground_truth.get(qid, [])]

        metrics = {
            "recall@10": recall_at_k(system_ids, truth_ids, 10),
            "recall@100": recall_at_k(system_ids, truth_ids, 100),
            "ndcg@10": ndcg_at_10(system_ids, qrels.get(qid, {})),
        }
        return qid, metrics, ms

    recalls_10, recalls_100, ndcgs = [], [], []
    query_ms_samples = []
    per_query_results = {}
    t0 = time.time()
    done = 0

    print(f"querying live index ({QUERY_CONCURRENCY}-way concurrency)...", file=sys.stderr)
    with concurrent.futures.ThreadPoolExecutor(max_workers=QUERY_CONCURRENCY) as pool:
        for qid, metrics, ms in pool.map(run_one, query_ids):
            query_ms_samples.append(ms)
            per_query_results[qid] = metrics
            if not math.isnan(metrics["recall@10"]):
                recalls_10.append(metrics["recall@10"])
            if not math.isnan(metrics["recall@100"]):
                recalls_100.append(metrics["recall@100"])
            if not math.isnan(metrics["ndcg@10"]):
                ndcgs.append(metrics["ndcg@10"])

            done += 1
            if done % 200 == 0:
                elapsed = time.time() - t0
                print(f"  {done:,}/{len(query_ids):,} queries, {elapsed:.0f}s elapsed", file=sys.stderr)

    summary = {
        "n_queries": len(query_ids),
        "recall@10_mean": float(np.mean(recalls_10)),
        "recall@100_mean": float(np.mean(recalls_100)),
        "ndcg@10_mean": float(np.mean(ndcgs)),
        "query_vectors_latency_ms": summarize(query_ms_samples),
        "per_query": per_query_results,
    }

    OUT_PATH.parent.mkdir(exist_ok=True)
    OUT_PATH.write_text(json.dumps(summary, indent=2))
    print(f"\nrecall@10:  {summary['recall@10_mean']:.4f}  (threshold: >= 0.90)", file=sys.stderr)
    print(f"recall@100: {summary['recall@100_mean']:.4f}", file=sys.stderr)
    print(f"nDCG@10:    {summary['ndcg@10_mean']:.4f}", file=sys.stderr)
    print(f"wrote {OUT_PATH}", file=sys.stderr)


if __name__ == "__main__":
    main()
