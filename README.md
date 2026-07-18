# Serverless RAG on S3

**Write-up:** [Serverless RAG on S3: a feasibility build](https://miseenprod.dev/serverless-rag-on-s3-a-feasibility-build/) — the thesis, the four measured thresholds, and what broke along the way.

A RAG system where **S3 is the only stateful component**. A RAG system needs
somewhere to put four things — source documents, the chunks it retrieves, the
embeddings it searches, and a queryable analytics table. Here all four live in
S3:

- **Source text** — plain S3 objects
- **Chunk text** — [S3 Annotations](https://docs.aws.amazon.com/AmazonS3/latest/userguide/annotations-overview.html) on those objects
- **Embeddings** — [S3 Vectors](https://docs.aws.amazon.com/AmazonS3/latest/userguide/s3-vectors.html), a native vector index in S3
- **Analytics** — the [S3 Metadata](https://docs.aws.amazon.com/AmazonS3/latest/userguide/metadata-tables-overview.html) annotation table (Iceberg), populated automatically

No OpenSearch, no vector database, no VPC, and nothing running when traffic is
zero. Compute is Lambda; orchestration is Step Functions; generation is the
Anthropic API. The embedder (`bge-small-en-v1.5`, int8 ONNX) runs in-process in
the Lambda container. IaC is CDK (TypeScript); application code is Python.

The bet is idle cost. For low-traffic, bursty RAG — internal tools, a docs
assistant, a fleet of them across a company — the bill is dominated by what you
pay at rest, not per query. An architecture that costs almost nothing at rest
changes whether these are worth building at all.

```mermaid
flowchart LR
    SFN["Step Functions<br/>Distributed Map"] --> IL["Ingest Lambda<br/>(embeds in-process)"]
    subgraph s3 ["S3 — the only stateful layer"]
      OBJ["Source objects"]
      ANN["Annotations<br/>(chunk text)"]
      VEC["S3 Vectors<br/>(embeddings)"]
      META["S3 Metadata<br/>(Iceberg table)"]
    end
    IL --> OBJ
    IL --> ANN
    IL --> VEC
    ANN -. auto .-> META
    QL["Query Lambda"] -->|QueryVectors| VEC
    QL -->|hydrate| ANN
    QL -->|generate| CLAUDE["Claude API"]
```

## Verdict

Four thresholds were fixed before running anything, over BEIR Natural Questions
(2.68M passages, 108,593 pages, 3,452 test queries). All four pass.

| # | Claim | Metric | Threshold | Result |
|---|---|---|---|---|
| 1 | It works | Grounded, cited answer over the full corpus | Demo passes | ✅ |
| 2 | Good enough | recall@10 vs. exact brute-force ground truth | ≥ 0.90 | **0.9105** |
| 3 | Fast enough | Warm query p95, retrieval only (embed + search + hydrate) | ≤ 500ms | **302.1ms** |
| 4 | Cheap idle | At-rest cost, full corpus indexed, zero traffic | ≤ $5/mo | **$0.35–0.55/mo** |

Full numbers, including cold-start latency, full-path latency, freshness lag,
and nDCG@10, are in [`results/RESULTS.md`](results/RESULTS.md), generated from
the raw run outputs by `scripts/build_results.py`.

## Reproduce

```bash
uv sync                        # Python deps
(cd infra && npm install)      # CDK deps
# an authenticated AWS CLI session is required (aws configure sso, aws-vault, ...)

# 1. Store the Anthropic key (the only secret) as an SSM SecureString:
aws ssm put-parameter --name /serverless-rag/anthropic-api-key \
  --type SecureString --value <your-key>

# 2. Deploy (Docker required for the Lambda container images):
./scripts/deploy.sh

# 3a. Quickstart — ingest a ~100-page answerable sample and query it:
uv run python scripts/prepare_sample.py
uv run python scripts/ingest_sample.py
uv run python scripts/ask.py "who plays the joker in the dark knight"

# 3b. Full corpus — build the manifest and run the Distributed Map:
uv run python scripts/prepare_manifest.py
./scripts/run_ingest.sh

# 4. Measure (ground truth -> recall/nDCG, latency, freshness, cost -> RESULTS.md):
uv run python scripts/ground_truth.py
uv run python scripts/eval_retrieval.py
uv run python scripts/bench_latency.py
uv run python scripts/freshness_check.py
uv run python scripts/cost_estimate.py
uv run python scripts/build_results.py

# 5. Tear everything down (no lingering billable resources):
./scripts/teardown.sh
```

## Layout

```
infra/       # CDK app (TypeScript)
src/common/  # embedder (ONNX bge-small), S3 key slug, timing utils
src/ingest/  # ingest Lambda: embed -> annotations + vectors + Parquet shard
src/query/   # query Lambda: embed -> QueryVectors -> hydrate -> Claude
scripts/     # prepare/ingest/measure/deploy/teardown
results/     # RESULTS.md verdict table + raw measurement outputs
tests/       # unit tests (embedder pooling, S3 key collisions)
```

## Notes

- The S3 Metadata annotation table is populated automatically (the "free
  analytics byproduct"). Querying it from Athena needs a one-time Glue Data
  Catalog / Lake Formation integration that isn't wired up here — a follow-up.
- Built with the assistance of Claude (Anthropic).
