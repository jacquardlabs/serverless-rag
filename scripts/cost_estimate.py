"""At-rest monthly cost with the full corpus indexed and zero traffic, plus
the comparison against OpenSearch Serverless.

At zero traffic there is no Lambda / Step Functions / request cost, so the
only ongoing charge is storage. Storage sizes are measured (`aws s3 ls
--summarize` on the deployed bucket; real manifest data for the vector and
annotation logical-byte estimates), and prices are read from the live AWS
pricing pages rather than assumed.

It splits the "core production footprint" (needed to keep serving) from
"build artifacts" (the Parquet ground-truth shards and ingest manifest, kept
for reproducibility but not required to serve a query) — a real distinction
for anyone deciding what to keep at rest.

Usage:
    uv run python scripts/cost_estimate.py
"""

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = REPO_ROOT / "results" / "cost_estimate.json"

# Read from the live AWS pricing pages. S3 Vectors pricing in particular is
# new, so verify these against aws.amazon.com/s3/pricing/ before relying on them.
S3_VECTORS_STORAGE_PER_GB_MO = 0.06
S3_STANDARD_STORAGE_PER_GB_MO = 0.0265

# Verified live against aws.amazon.com/opensearch-service/pricing/.
OPENSEARCH_OCU_PER_HOUR = 0.24
OPENSEARCH_HOURS_PER_MONTH = 730
# Classic collections: 1 OCU indexing (primary+standby) + 1 OCU search
# (primary+replica for HA) = 2 OCU minimum, always on, cannot scale to zero.
OPENSEARCH_CLASSIC_MIN_OCU = 2
# NextGen collections: no minimum, scales to zero after 10min idle — but
# managed storage still bills even at zero compute.
OPENSEARCH_NEXTGEN_STORAGE_PER_GB_MO = 0.02

# Measured with `aws s3 ls --summarize` on the deployed bucket after ingest.
PAGES_BYTES = 1_273_822_402
PARQUET_SHARDS_BYTES = 6_065_865_835
TELEMETRY_BYTES = 40_129_344
MANIFEST_BYTES = 1_486_866_931

# From scripts/prepare_manifest.py's manifest (real corpus data, not
# estimated): average field byte lengths across all 2,681,468 chunks.
AVG_TITLE_BYTES = 20.17
AVG_KEY_BYTES = 40.83  # vector key: "{source_key}#{annotation_name}"
AVG_ANNOTATION_NAME_BYTES = 10.0
AVG_PASSAGE_ID_BYTES = 9.59
AVG_SOURCE_KEY_BYTES = 29.83
AVG_PASSAGE_TEXT_BYTES = 473  # corpus mean, bytes per passage

N_VECTORS = 2_679_676  # count actually stored (after the slug-collision loss)
VECTOR_DIM = 384
VECTOR_DATA_BYTES = VECTOR_DIM * 4  # float32

# Annotation JSON payload: {"text": ..., "title": ..., "passage_id": ...}
ANNOTATION_JSON_SYNTAX_BYTES = len('{"text": "', ) + len('", "title": "') + len('", "passage_id": "') + len('"}')


def gb(bytes_: float) -> float:
    return bytes_ / 1e9


def main() -> None:
    # --- S3 Vectors index logical storage (AWS bills vector+metadata+key) ---
    per_vector_logical_bytes = (
        VECTOR_DATA_BYTES + AVG_KEY_BYTES + AVG_TITLE_BYTES + AVG_SOURCE_KEY_BYTES
        + AVG_ANNOTATION_NAME_BYTES + AVG_PASSAGE_ID_BYTES
    )
    vector_storage_bytes = N_VECTORS * per_vector_logical_bytes
    vector_storage_cost = gb(vector_storage_bytes) * S3_VECTORS_STORAGE_PER_GB_MO

    # --- S3 annotation storage (annotations bill at S3 Standard rates) ---
    per_annotation_overhead_bytes = ANNOTATION_JSON_SYNTAX_BYTES + AVG_TITLE_BYTES + AVG_PASSAGE_ID_BYTES
    annotation_storage_bytes = N_VECTORS * (AVG_PASSAGE_TEXT_BYTES + per_annotation_overhead_bytes)
    annotation_storage_cost = gb(annotation_storage_bytes) * S3_STANDARD_STORAGE_PER_GB_MO

    # --- S3 Standard: page objects (annotation anchors) ---
    pages_cost = gb(PAGES_BYTES) * S3_STANDARD_STORAGE_PER_GB_MO

    # --- S3 Metadata annotation table (Iceberg) ---
    # Estimated, not measured: the annotation table's real Iceberg storage
    # can't be read until its backfill of every existing annotation finishes
    # (hours to days per AWS docs). ~150 bytes/row covers the columnar
    # per-row overhead for the annotation identity/timestamp/size columns,
    # not the payload text.
    annotation_table_estimated_bytes = N_VECTORS * 150
    annotation_table_cost = gb(annotation_table_estimated_bytes) * S3_STANDARD_STORAGE_PER_GB_MO
    annotation_table_cost_is_estimate = True

    core_footprint = {
        "s3_vectors_index": {"bytes": vector_storage_bytes, "gb": gb(vector_storage_bytes), "monthly_cost": vector_storage_cost},
        "s3_annotations": {"bytes": annotation_storage_bytes, "gb": gb(annotation_storage_bytes), "monthly_cost": annotation_storage_cost},
        "s3_page_objects": {"bytes": PAGES_BYTES, "gb": gb(PAGES_BYTES), "monthly_cost": pages_cost},
        "s3_metadata_annotation_table": {
            "bytes": annotation_table_estimated_bytes, "gb": gb(annotation_table_estimated_bytes),
            "monthly_cost": annotation_table_cost, "is_estimate": annotation_table_cost_is_estimate,
        },
    }
    core_total = sum(v["monthly_cost"] for v in core_footprint.values())

    build_artifacts = {
        "parquet_shards_ground_truth": {"bytes": PARQUET_SHARDS_BYTES, "gb": gb(PARQUET_SHARDS_BYTES), "monthly_cost": gb(PARQUET_SHARDS_BYTES) * S3_STANDARD_STORAGE_PER_GB_MO},
        "ingest_manifest": {"bytes": MANIFEST_BYTES, "gb": gb(MANIFEST_BYTES), "monthly_cost": gb(MANIFEST_BYTES) * S3_STANDARD_STORAGE_PER_GB_MO},
        "telemetry": {"bytes": TELEMETRY_BYTES, "gb": gb(TELEMETRY_BYTES), "monthly_cost": gb(TELEMETRY_BYTES) * S3_STANDARD_STORAGE_PER_GB_MO},
    }
    build_artifacts_total = sum(v["monthly_cost"] for v in build_artifacts.values())

    grand_total_with_artifacts = core_total + build_artifacts_total

    # --- OpenSearch Serverless comparison (idle floor) ---
    opensearch_classic_monthly = OPENSEARCH_CLASSIC_MIN_OCU * OPENSEARCH_OCU_PER_HOUR * OPENSEARCH_HOURS_PER_MONTH
    # NextGen: compute scales to zero, but managed storage doesn't. Estimate
    # storage at a size comparable to what OpenSearch would need to index
    # the same corpus (source text + vector data + index overhead) — using
    # our own core-footprint byte total as a stand-in, since that's the same
    # underlying corpus this system indexes.
    equivalent_indexed_gb = gb(vector_storage_bytes + annotation_storage_bytes + PAGES_BYTES)
    opensearch_nextgen_monthly = equivalent_indexed_gb * OPENSEARCH_NEXTGEN_STORAGE_PER_GB_MO

    results = {
        "core_production_footprint": core_footprint,
        "core_production_footprint_total_monthly": core_total,
        "build_artifacts_not_required_for_serving": build_artifacts,
        "build_artifacts_total_monthly": build_artifacts_total,
        "grand_total_monthly_incl_build_artifacts": grand_total_with_artifacts,
        "gate_metric": "core_production_footprint_total_monthly",
        "gate_threshold_usd": 5.0,
        "gate_pass": core_total <= 5.0,
        "gate_pass_incl_build_artifacts": grand_total_with_artifacts <= 5.0,
        "opensearch_serverless_comparison": {
            "classic_collection_min_monthly": opensearch_classic_monthly,
            "classic_collection_basis": f"{OPENSEARCH_CLASSIC_MIN_OCU} OCU minimum (1 indexing HA + 1 search HA) x ${OPENSEARCH_OCU_PER_HOUR}/OCU-hr x {OPENSEARCH_HOURS_PER_MONTH}hr/mo, always-on regardless of traffic",
            "nextgen_collection_estimated_monthly": opensearch_nextgen_monthly,
            "nextgen_collection_basis": f"compute scales to zero after 10min idle (no minimum OCU) but managed storage still bills at ${OPENSEARCH_NEXTGEN_STORAGE_PER_GB_MO}/GB-mo for ~{equivalent_indexed_gb:.2f}GB equivalent indexed data",
            "note": "NextGen is a materially better idle story than the classic always-on OCU floor this project's design doc anticipated — verified live against aws.amazon.com/opensearch-service/pricing/, not assumed from training data.",
        },
    }

    OUT_PATH.parent.mkdir(exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=2))

    print(f"core production footprint: ${core_total:.4f}/mo (threshold: <= $5.00/mo) -> {'PASS' if results['gate_pass'] else 'FAIL'}", file=sys.stderr)
    print(f"  + build artifacts (parquet/manifest/telemetry): ${build_artifacts_total:.4f}/mo", file=sys.stderr)
    print(f"  grand total incl. build artifacts: ${grand_total_with_artifacts:.4f}/mo -> {'PASS' if results['gate_pass_incl_build_artifacts'] else 'FAIL'}", file=sys.stderr)
    print(f"\nvs. OpenSearch Serverless classic (always-on floor): ${opensearch_classic_monthly:.2f}/mo", file=sys.stderr)
    print(f"vs. OpenSearch Serverless NextGen (scales to zero, storage only): ${opensearch_nextgen_monthly:.4f}/mo", file=sys.stderr)
    print(f"\nwrote {OUT_PATH}", file=sys.stderr)


if __name__ == "__main__":
    main()
