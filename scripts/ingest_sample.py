"""Quickstart ingest: invoke the ingest Lambda directly, once per page, over
the small answerable-page sample that scripts/prepare_sample.py builds.

For the full corpus use scripts/run_ingest.sh instead — it runs the Step
Functions Distributed Map over the whole manifest.
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import boto3

from src.common.timing import summarize

REPO_ROOT = Path(__file__).resolve().parents[1]
REGION = "us-east-1"


def load_function_name() -> str:
    outputs = json.loads((REPO_ROOT / ".cdk-outputs.json").read_text())
    stack_outputs = next(iter(outputs.values()))
    return stack_outputs["IngestFunctionName"]


def main() -> None:
    dataset = json.loads((REPO_ROOT / ".data_cache" / "nq_sample_100pages.json").read_text())
    pages = dataset["pages"]

    lam = boto3.client("lambda", region_name=REGION)
    function_name = load_function_name()

    latencies = []
    failures = []
    for i, (title, chunks) in enumerate(pages.items(), 1):
        t0 = time.perf_counter()
        resp = lam.invoke(
            FunctionName=function_name,
            InvocationType="RequestResponse",
            Payload=json.dumps({"title": title, "chunks": chunks}).encode(),
        )
        body = json.loads(resp["Payload"].read())
        ms = (time.perf_counter() - t0) * 1000
        latencies.append(ms)

        if resp.get("FunctionError"):
            failures.append({"title": title, "error": body})
            print(f"[{i}/{len(pages)}] FAILED {title}: {body}", file=sys.stderr)
        else:
            print(f"[{i}/{len(pages)}] {title} -> {body['chunks_ingested']} chunks ({ms:.0f}ms)")

    print(f"\ndone: {len(pages) - len(failures)}/{len(pages)} pages ingested")
    print(f"latency: {json.dumps(summarize(latencies), indent=2)}")
    if failures:
        print(f"\n{len(failures)} FAILURES:", file=sys.stderr)
        for f in failures:
            print(f"  {f['title']}: {f['error']}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
