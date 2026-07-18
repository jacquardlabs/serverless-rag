"""Ingest Lambda: for one page, embed its chunks and fan them out to S3.

Per invocation: write the page object, one annotation per chunk (the chunk
text), one vector per chunk, a Parquet shard of the embeddings, and a
telemetry record.

Event shape: {"title": "...", "chunks": [{"annotation_name": "chunk-0001",
"passage_id": "...", "text": "..."}, ...]}

The embedder and clients load at module scope so a warm container reuses them
instead of reloading the ONNX model on every invocation.
"""

import concurrent.futures
import json
import os
import sys
import time
from io import BytesIO
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import boto3
import pyarrow as pa
import pyarrow.parquet as pq
from botocore.config import Config

from src.common.embedder import OnnxBgeEmbedder
from src.common.slug import slugify_title
from src.common.timing import log_timing

REGION = os.environ.get("AWS_REGION", "us-east-1")
SOURCE_BUCKET = os.environ["SOURCE_BUCKET"]
VECTOR_BUCKET = os.environ["VECTOR_BUCKET"]
VECTOR_INDEX = os.environ["VECTOR_INDEX"]

MODEL_PATH = "/var/task/model_int8.onnx"
TOKENIZER_PATH = "/var/task/tokenizer.json"

RETRY_CONFIG = Config(retries={"mode": "adaptive", "max_attempts": 8})

EMBEDDER = OnnxBgeEmbedder(MODEL_PATH, TOKENIZER_PATH)
S3 = boto3.client("s3", region_name=REGION, config=RETRY_CONFIG)
S3VECTORS = boto3.client("s3vectors", region_name=REGION, config=RETRY_CONFIG)

PUT_VECTORS_BATCH_MAX = 500  # S3 Vectors PutVectors hard limit
EMBED_BATCH_MAX = 32  # kept small on purpose — see embed_all()
ANNOTATION_POOL_SIZE = 32
PARQUET_SCHEMA = pa.schema([("passage_id", pa.string()), ("vector", pa.list_(pa.float32(), 384))])


def embed_all(texts: list[str]) -> list[list[float]]:
    """Embed all chunks, batching them in TOKEN-length order.

    The tokenizer pads every sequence in a batch to the batch's longest token
    count, and attention cost scales ~O(n^2) in sequence length. One long
    chunk in a batch of short ones inflates the whole batch's compute. Sorting
    by token length and keeping EMBED_BATCH_MAX small isolates long chunks
    into their own small batches instead of dragging a large batch up to one
    outlier's length. Mixed-script text makes this sharper: dense scripts
    tokenize to far more tokens than their character count suggests, so
    character length is a poor proxy for the real cost.
    """
    # sum(attention_mask), not len(ids): padding is enabled on the tokenizer,
    # so encode_batch() pads every item here to a uniform length — len(ids)
    # would report that padded length for all of them and defeat the sort.
    token_lengths = [sum(enc.attention_mask) for enc in EMBEDDER.tokenizer.encode_batch(texts)]
    order = sorted(range(len(texts)), key=lambda i: token_lengths[i])
    sorted_texts = [texts[i] for i in order]

    sorted_vectors: list[list[float]] = []
    for start in range(0, len(sorted_texts), EMBED_BATCH_MAX):
        sorted_vectors.extend(EMBEDDER.embed(sorted_texts[start : start + EMBED_BATCH_MAX]))

    vectors: list[list[float] | None] = [None] * len(texts)
    for original_idx, vector in zip(order, sorted_vectors):
        vectors[original_idx] = vector
    return vectors


def put_one_annotation(source_key: str, title: str, chunk: dict) -> int:
    resp = S3.put_object_annotation(
        Bucket=SOURCE_BUCKET,
        Key=source_key,
        AnnotationName=chunk["annotation_name"],
        AnnotationPayload=json.dumps(
            {"text": chunk["text"], "title": title, "passage_id": chunk["passage_id"]}
        ).encode("utf-8"),
    )
    return resp["ResponseMetadata"].get("RetryAttempts", 0)


def write_parquet_shard(shard_name: str, chunks: list[dict], embeddings: list[list[float]]) -> None:
    # Persist embeddings so recall evaluation can build exact brute-force
    # ground truth from them later without re-embedding the corpus.
    table = pa.table(
        {"passage_id": [c["passage_id"] for c in chunks], "vector": embeddings},
        schema=PARQUET_SCHEMA,
    )
    buf = BytesIO()
    pq.write_table(table, buf)
    S3.put_object(Bucket=SOURCE_BUCKET, Key=f"parquet-shards/{shard_name}.parquet", Body=buf.getvalue())


def write_telemetry(shard_name: str, records: list[dict]) -> None:
    S3.put_object(
        Bucket=SOURCE_BUCKET,
        Key=f"telemetry/{shard_name}.json",
        Body=json.dumps(records).encode("utf-8"),
    )


def handler(event, context):
    title = event["title"]
    chunks = event["chunks"]
    source_key = slugify_title(title)
    shard_name = source_key.removeprefix("pages/").removesuffix(".txt")
    telemetry = []

    def record(stage, ms, **extra):
        entry = {"stage": stage, "ms": round(ms, 3), "batch_size": len(chunks), **extra}
        telemetry.append(entry)
        log_timing(stage, ms, **extra)

    t0 = time.perf_counter()
    body = "\n\n".join(c["text"] for c in chunks)
    resp = S3.put_object(Bucket=SOURCE_BUCKET, Key=source_key, Body=body.encode("utf-8"))
    record("put_page_object", (time.perf_counter() - t0) * 1000, retry_count=resp["ResponseMetadata"].get("RetryAttempts", 0))

    t0 = time.perf_counter()
    embeddings = embed_all([c["text"] for c in chunks])
    record("embed_batch", (time.perf_counter() - t0) * 1000)

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(ANNOTATION_POOL_SIZE, len(chunks))) as pool:
        retry_counts = list(pool.map(lambda c: put_one_annotation(source_key, title, c), chunks))
    record("put_object_annotations", (time.perf_counter() - t0) * 1000, retry_count=sum(retry_counts))

    vectors = [
        {
            "key": f"{source_key}#{chunk['annotation_name']}",
            "data": {"float32": vector},
            "metadata": {
                "title": title,
                "source_key": source_key,
                "annotation_name": chunk["annotation_name"],
                "passage_id": chunk["passage_id"],
            },
        }
        for chunk, vector in zip(chunks, embeddings)
    ]

    t0 = time.perf_counter()
    put_vectors_retries = 0
    for start in range(0, len(vectors), PUT_VECTORS_BATCH_MAX):
        resp = S3VECTORS.put_vectors(
            vectorBucketName=VECTOR_BUCKET,
            indexName=VECTOR_INDEX,
            vectors=vectors[start : start + PUT_VECTORS_BATCH_MAX],
        )
        put_vectors_retries += resp["ResponseMetadata"].get("RetryAttempts", 0)
    record("put_vectors", (time.perf_counter() - t0) * 1000, retry_count=put_vectors_retries)

    t0 = time.perf_counter()
    write_parquet_shard(shard_name, chunks, embeddings)
    record("write_parquet_shard", (time.perf_counter() - t0) * 1000)

    write_telemetry(shard_name, telemetry)

    return {"title": title, "source_key": source_key, "chunks_ingested": len(chunks)}
