"""Query Lambda: embed -> QueryVectors -> parallel GetObjectAnnotation
hydration -> Anthropic generation. Behind a Function URL with IAM auth.

The embedder and clients load at module scope (see src/ingest/handler.py).
The function needs close to a full vCPU: top-k annotation hydration runs in
parallel, and below ~1769MB (where Lambda grants ~1 vCPU) the retrieval p95
misses the 500ms target.
"""

import base64
import concurrent.futures
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import anthropic
import boto3

from src.common.embedder import OnnxBgeEmbedder
from src.common.timing import log_timing

REGION = os.environ.get("AWS_REGION", "us-east-1")
SOURCE_BUCKET = os.environ["SOURCE_BUCKET"]
VECTOR_BUCKET = os.environ["VECTOR_BUCKET"]
VECTOR_INDEX = os.environ["VECTOR_INDEX"]
ANTHROPIC_MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-6")
ANTHROPIC_API_KEY_PARAM = os.environ["ANTHROPIC_API_KEY_PARAM"]
TOP_K = int(os.environ.get("TOP_K", "10"))

MODEL_PATH = "/var/task/model_int8.onnx"
TOKENIZER_PATH = "/var/task/tokenizer.json"

EMBEDDER = OnnxBgeEmbedder(MODEL_PATH, TOKENIZER_PATH)
S3 = boto3.client("s3", region_name=REGION)
S3VECTORS = boto3.client("s3vectors", region_name=REGION)
SSM = boto3.client("ssm", region_name=REGION)

# CloudFormation dynamic references to SSM SecureString params aren't
# supported in Lambda environment variables, so the key is fetched (and
# decrypted) here at cold start instead of injected via the stack.
_anthropic_api_key = SSM.get_parameter(Name=ANTHROPIC_API_KEY_PARAM, WithDecryption=True)["Parameter"]["Value"]
ANTHROPIC_CLIENT = anthropic.Anthropic(api_key=_anthropic_api_key)

SYSTEM_PROMPT = (
    "Answer the question using ONLY the numbered sources below. Cite sources "
    "inline like [1], [2]. If the sources don't contain the answer, say so "
    "plainly instead of guessing."
)


def hydrate_chunk(hit: dict) -> dict:
    metadata = hit["metadata"]
    resp = S3.get_object_annotation(
        Bucket=SOURCE_BUCKET,
        Key=metadata["source_key"],
        AnnotationName=metadata["annotation_name"],
    )
    payload = resp["AnnotationPayload"]
    payload = payload.read() if hasattr(payload, "read") else payload
    return json.loads(payload)


def build_prompt(question: str, chunks: list[dict]) -> str:
    sources = "\n\n".join(
        f"[{i + 1}] (source: {c['title']}, passage_id: {c['passage_id']})\n{c['text']}"
        for i, c in enumerate(chunks)
    )
    return f"Sources:\n{sources}\n\nQuestion: {question}"


def handler(event, context):
    body = event.get("body", "{}") or "{}"
    if event.get("isBase64Encoded"):
        body = base64.b64decode(body).decode()
    payload = json.loads(body)
    question = payload.get("question")
    if not question:
        return {"statusCode": 400, "body": json.dumps({"error": "missing 'question'"})}
    # Lets a caller measure the retrieval path alone (embed + search + hydrate)
    # without paying for LLM generation — used by the latency benchmark.
    skip_generation = payload.get("skip_generation", False)

    t0 = time.perf_counter()
    query_vector = EMBEDDER.embed([question])[0]
    embed_ms = (time.perf_counter() - t0) * 1000
    log_timing("query_embed", embed_ms)

    t0 = time.perf_counter()
    result = S3VECTORS.query_vectors(
        vectorBucketName=VECTOR_BUCKET,
        indexName=VECTOR_INDEX,
        topK=TOP_K,
        queryVector={"float32": query_vector},
        returnMetadata=True,
        returnDistance=True,
    )
    query_ms = (time.perf_counter() - t0) * 1000
    log_timing("query_vectors", query_ms, hit_count=len(result["vectors"]))

    hits = result["vectors"]
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(len(hits), 1)) as pool:
        chunks = list(pool.map(hydrate_chunk, hits))
    hydrate_ms = (time.perf_counter() - t0) * 1000
    log_timing("hydrate", hydrate_ms, chunk_count=len(chunks))

    retrieval_ms = embed_ms + query_ms + hydrate_ms

    answer_text = None
    llm_ms = 0.0
    if not skip_generation:
        t0 = time.perf_counter()
        response = ANTHROPIC_CLIENT.messages.create(
            model=ANTHROPIC_MODEL,
            max_tokens=1024,
            thinking={"type": "adaptive"},
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": build_prompt(question, chunks)}],
        )
        llm_ms = (time.perf_counter() - t0) * 1000
        log_timing("anthropic_generate", llm_ms, model=ANTHROPIC_MODEL)
        answer_text = next((b.text for b in response.content if b.type == "text"), "")

    return {
        "statusCode": 200,
        "headers": {"Content-Type": "application/json"},
        "body": json.dumps(
            {
                "question": question,
                "answer": answer_text,
                "retrieved_chunks": [
                    {
                        "title": c["title"],
                        "passage_id": c["passage_id"],
                        "source_key": h["metadata"]["source_key"],
                        "annotation_name": h["metadata"]["annotation_name"],
                        "distance": h.get("distance"),
                    }
                    for c, h in zip(chunks, hits)
                ],
                "timing_ms": {
                    "embed": round(embed_ms, 2),
                    "query_vectors": round(query_ms, 2),
                    "hydrate": round(hydrate_ms, 2),
                    "retrieval_total": round(retrieval_ms, 2),
                    "llm_generate": round(llm_ms, 2),
                    "total": round(retrieval_ms + llm_ms, 2),
                },
            }
        ),
    }
