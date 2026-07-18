"""scripts/ask.py "<question>" — signs a request to the query Lambda's
Function URL (IAM auth) and prints the grounded, cited answer.

Reads the Function URL from infra/.cdk-outputs.json (written by
scripts/deploy.sh) unless --url is passed explicitly.
"""

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

import boto3
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest

REPO_ROOT = Path(__file__).resolve().parents[1]
REGION = "us-east-1"


def load_function_url() -> str:
    outputs_path = REPO_ROOT / ".cdk-outputs.json"
    outputs = json.loads(outputs_path.read_text())
    stack_outputs = next(iter(outputs.values()))
    return stack_outputs["QueryFunctionUrl"]


def sign_and_post(url: str, payload: dict) -> tuple[int, str]:
    session = boto3.Session()
    credentials = session.get_credentials().get_frozen_credentials()

    body = json.dumps(payload).encode("utf-8")
    parsed = urlparse(url)
    request = AWSRequest(method="POST", url=url, data=body, headers={"Host": parsed.netloc})
    SigV4Auth(credentials, "lambda", REGION).add_auth(request)

    req = urllib.request.Request(url, data=body, headers=dict(request.headers), method="POST")
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return resp.status, resp.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--url", default=None, help="Function URL override")
    args = parser.parse_args()

    url = args.url or load_function_url()

    t0 = time.perf_counter()
    status, body_text = sign_and_post(url, {"question": args.question})
    wall_ms = (time.perf_counter() - t0) * 1000

    if status != 200:
        print(f"HTTP {status}: {body_text}", file=sys.stderr)
        sys.exit(1)

    result = json.loads(body_text)
    print(f"Q: {result['question']}\n")
    print(f"A: {result['answer']}\n")
    print("Retrieved chunks:")
    for c in result["retrieved_chunks"]:
        print(f"  - {c['title']} ({c['source_key']}#{c['annotation_name']}) distance={c['distance']:.4f}")
    print(f"\nTiming (ms): {json.dumps(result['timing_ms'])}")
    print(f"Wall clock (incl. HTTP + signing): {wall_ms:.1f}ms")


if __name__ == "__main__":
    main()
