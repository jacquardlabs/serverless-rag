"""Freshness lag: write-to-queryable latency for S3 Vectors.

20 samples at idle: each sample writes one uniquely-keyed canary vector
(`PutVectors`), then polls `GetVectors` (exact key lookup — a direct
existence check, not an ANN search that could plausibly miss a fresh write
even after it's visible) until that key comes back, timing the gap.

Usage:
    uv run python scripts/freshness_check.py [--n 20] [--poll-interval-ms 50] [--timeout-s 30]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import boto3
from botocore.config import Config

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.common.timing import summarize  # noqa: E402

REGION = "us-east-1"
# Bucket name mirrors infra-stack.ts (serverless-rag-vectors-<account>).
ACCOUNT_ID = boto3.client("sts", region_name=REGION).get_caller_identity()["Account"]
VECTOR_BUCKET = f"serverless-rag-vectors-{ACCOUNT_ID}"
VECTOR_INDEX = "chunks"
OUT_PATH = REPO_ROOT / "results" / "freshness_check.json"

RETRY_CONFIG = Config(retries={"mode": "adaptive", "max_attempts": 8})
S3VECTORS = boto3.client("s3vectors", region_name=REGION, config=RETRY_CONFIG)


def run_one(sample_idx: int, poll_interval_s: float, timeout_s: float) -> dict:
    key = f"canary-freshness-check-{sample_idx}"
    vector = [0.0] * 384
    vector[sample_idx % 384] = 1.0  # cheap way to keep each canary distinct, unit-norm

    t_write = time.perf_counter()
    S3VECTORS.put_vectors(
        vectorBucketName=VECTOR_BUCKET,
        indexName=VECTOR_INDEX,
        vectors=[{"key": key, "data": {"float32": vector}, "metadata": {"canary": True}}],
    )

    polls = 0
    while True:
        polls += 1
        resp = S3VECTORS.get_vectors(
            vectorBucketName=VECTOR_BUCKET,
            indexName=VECTOR_INDEX,
            keys=[key],
            returnData=False,
            returnMetadata=False,
        )
        if resp.get("vectors"):
            lag_s = time.perf_counter() - t_write
            return {"key": key, "lag_ms": lag_s * 1000, "polls": polls}
        if time.perf_counter() - t_write > timeout_s:
            return {"key": key, "lag_ms": None, "polls": polls, "timed_out": True}
        time.sleep(poll_interval_s)


def cleanup(keys: list[str]) -> None:
    S3VECTORS.delete_vectors(vectorBucketName=VECTOR_BUCKET, indexName=VECTOR_INDEX, keys=keys)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--poll-interval-ms", type=float, default=50)
    parser.add_argument("--timeout-s", type=float, default=30)
    args = parser.parse_args()

    print(f"running {args.n} canary write -> poll-until-visible samples at idle...", file=sys.stderr)
    samples = []
    for i in range(args.n):
        result = run_one(i, args.poll_interval_ms / 1000, args.timeout_s)
        samples.append(result)
        status = f"{result['lag_ms']:.1f}ms ({result['polls']} polls)" if result["lag_ms"] is not None else "TIMED OUT"
        print(f"  sample {i + 1}/{args.n}: {status}", file=sys.stderr)

    cleanup([s["key"] for s in samples])

    lags = [s["lag_ms"] for s in samples if s["lag_ms"] is not None]
    n_timed_out = sum(1 for s in samples if s["lag_ms"] is None)
    results = {
        "n": args.n,
        "n_timed_out": n_timed_out,
        "poll_interval_ms": args.poll_interval_ms,
        "lag_ms": summarize(lags) if lags else None,
        "samples": samples,
    }

    OUT_PATH.parent.mkdir(exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=2))
    if lags:
        s = results["lag_ms"]
        print(f"\nfreshness lag (n={len(lags)}, {n_timed_out} timed out): p50={s['p50']:.1f}ms p95={s['p95']:.1f}ms max={s['max']:.1f}ms", file=sys.stderr)
    print(f"wrote {OUT_PATH}", file=sys.stderr)


if __name__ == "__main__":
    main()
