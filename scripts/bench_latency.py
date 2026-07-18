"""Latency benchmark for the deployed query Lambda.

Reports warm query p95 for the retrieval path only (embed + QueryVectors +
hydration, excluding the LLM). The handler computes this breakdown per
invocation (its timing_ms field); this script collects it across many
invocations and summarizes.

Most warm/cold samples pass `skip_generation: true` so they don't pay for an
Anthropic call — the retrieval metric excludes generation. A small separate
batch runs without the flag for the full-path (incl. LLM) numbers.

Invokes the Lambda directly (boto3 `invoke` with LogType=Tail) rather than
through the Function URL: the timing_ms fields are identical either way, and
direct invoke also returns the CloudWatch REPORT line with a precise "Init
Duration" for cold-start measurement. Warm samples run sequentially so they
reuse one warm container; cold samples force a fresh container by touching an
env var (update_function_configuration + waiter) before each call.

Usage:
    uv run python scripts/bench_latency.py [--warm-n 120] [--cold-n 10]
"""

import argparse
import base64
import json
import sys
import time
from pathlib import Path

import boto3

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.common.timing import summarize  # noqa: E402

REGION = "us-east-1"
OUT_PATH = REPO_ROOT / "results" / "latency_bench.json"
RETRIEVAL_P95_THRESHOLD_MS = 500

LAMBDA = boto3.client("lambda", region_name=REGION)


def load_function_arn() -> str:
    outputs = json.loads((REPO_ROOT / ".cdk-outputs.json").read_text())
    return next(iter(outputs.values()))["QueryFunctionArn"]


def load_sample_questions(n: int) -> list[str]:
    queries = json.loads((REPO_ROOT / ".data_cache" / "test_queries.json").read_text())
    texts = list(queries.values())
    # cycle if more samples requested than distinct queries available
    return [texts[i % len(texts)] for i in range(n)]


def invoke(function_arn: str, question: str, skip_generation: bool = True) -> tuple[dict, str]:
    payload = {"body": json.dumps({"question": question, "skip_generation": skip_generation})}
    resp = LAMBDA.invoke(
        FunctionName=function_arn,
        InvocationType="RequestResponse",
        LogType="Tail",
        Payload=json.dumps(payload).encode("utf-8"),
    )
    raw = json.loads(resp["Payload"].read())
    if resp.get("FunctionError"):
        raise RuntimeError(f"invoke failed: {json.dumps(raw, indent=2)}")
    body = json.loads(raw["body"])
    log_tail = base64.b64decode(resp["LogResult"]).decode()
    return body, log_tail


def parse_report(log_tail: str) -> dict:
    # Field order in the REPORT line isn't guaranteed (Init Duration comes
    # last, after Max Memory Used), so parse each field independently.
    report_line = next((l for l in log_tail.splitlines() if l.startswith("REPORT")), None)
    if not report_line:
        return {"init_duration_ms": None, "cold": None}
    fields = {}
    for part in report_line.split("\t"):
        part = part.strip()
        if ":" not in part:
            continue
        key, _, val = part.partition(":")
        fields[key.strip()] = val.strip()
    init = fields.get("Init Duration")
    return {
        "init_duration_ms": float(init.replace("ms", "").strip()) if init else None,
        "cold": "Init Duration" in fields,
    }


def force_cold_start(function_arn: str, n: int) -> None:
    # Environment.Variables REPLACES the whole map rather than merging, so
    # fetch and spread the existing config first — otherwise this wipes
    # SOURCE_BUCKET and the function breaks on its next invoke.
    current = LAMBDA.get_function_configuration(FunctionName=function_arn)
    env = current.get("Environment", {}).get("Variables", {})
    LAMBDA.update_function_configuration(
        FunctionName=function_arn, Environment={"Variables": {**env, "CACHE_BUST": str(n)}}
    )
    LAMBDA.get_waiter("function_updated").wait(FunctionName=function_arn)


def run_warm(function_arn: str, questions: list[str], skip_generation: bool = True) -> list[dict]:
    print("warming container with 1 throwaway request...", file=sys.stderr)
    invoke(function_arn, questions[0], skip_generation=skip_generation)

    samples = []
    for i, q in enumerate(questions):
        t0 = time.perf_counter()
        body, _ = invoke(function_arn, q, skip_generation=skip_generation)
        wall_ms = (time.perf_counter() - t0) * 1000
        samples.append({**body["timing_ms"], "wall_ms": wall_ms})
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{len(questions)} warm samples", file=sys.stderr)
    return samples


def run_cold(function_arn: str, questions: list[str], n: int) -> list[dict]:
    samples = []
    for i in range(n):
        force_cold_start(function_arn, i)
        t0 = time.perf_counter()
        body, log_tail = invoke(function_arn, questions[i % len(questions)], skip_generation=True)
        wall_ms = (time.perf_counter() - t0) * 1000
        report = parse_report(log_tail)
        samples.append({**body["timing_ms"], "wall_ms": wall_ms, **report})
        print(f"cold sample {i + 1}/{n}: init_duration_ms={report['init_duration_ms']}, wall_ms={wall_ms:.0f}", file=sys.stderr)
    return samples


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--warm-n", type=int, default=120)
    parser.add_argument("--cold-n", type=int, default=10)
    parser.add_argument("--full-path-n", type=int, default=15, help="samples WITH real LLM generation, for the secondary full-path metric")
    args = parser.parse_args()

    function_arn = load_function_arn()
    questions = load_sample_questions(max(args.warm_n, args.cold_n, args.full_path_n))

    print(f"running {args.warm_n} warm samples (skip_generation=true) against {function_arn}...", file=sys.stderr)
    warm = run_warm(function_arn, questions[: args.warm_n], skip_generation=True)

    print(f"\nrunning {args.cold_n} forced-cold samples (skip_generation=true)...", file=sys.stderr)
    cold = run_cold(function_arn, questions[: args.cold_n], args.cold_n)

    print(f"\nrunning {args.full_path_n} warm samples WITH real LLM generation (full-path secondary metric)...", file=sys.stderr)
    full_path = run_warm(function_arn, questions[: args.full_path_n], skip_generation=False)

    retrieval_ms = [s["retrieval_total"] for s in warm]
    embed_ms = [s["embed"] for s in warm]
    query_vectors_ms = [s["query_vectors"] for s in warm]
    hydrate_ms = [s["hydrate"] for s in warm]
    full_path_total_ms = [s["total"] for s in full_path]
    full_path_llm_ms = [s["llm_generate"] for s in full_path]

    results = {
        "warm_n": len(warm),
        "cold_n": len(cold),
        "full_path_n": len(full_path),
        "warm": {
            "embed_ms": summarize(embed_ms),
            "query_vectors_ms": summarize(query_vectors_ms),
            "hydrate_ms": summarize(hydrate_ms),
            "retrieval_total_ms": summarize(retrieval_ms),
        },
        "full_path_incl_llm": {
            "llm_generate_ms": summarize(full_path_llm_ms),
            "total_ms": summarize(full_path_total_ms),
        },
        "cold": cold,
        "gate_metric": "warm.retrieval_total_ms.p95",
        "gate_threshold_ms": RETRIEVAL_P95_THRESHOLD_MS,
        "warm_raw": warm,
        "full_path_raw": full_path,
    }
    results["gate_pass"] = results["warm"]["retrieval_total_ms"]["p95"] <= RETRIEVAL_P95_THRESHOLD_MS

    OUT_PATH.parent.mkdir(exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=2))

    print(f"\nwarm retrieval_total p50/p95: {results['warm']['retrieval_total_ms']['p50']:.1f}ms / {results['warm']['retrieval_total_ms']['p95']:.1f}ms (threshold: <= {RETRIEVAL_P95_THRESHOLD_MS}ms)", file=sys.stderr)
    print(f"gate_pass: {results['gate_pass']}", file=sys.stderr)
    print(f"wrote {OUT_PATH}", file=sys.stderr)


if __name__ == "__main__":
    main()
