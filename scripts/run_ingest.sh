#!/usr/bin/env bash
# Run the full-corpus ingest: upload the manifest to the source bucket, then
# start the Step Functions Distributed Map that fans one Lambda invocation out
# per manifest line.
#
# Build the manifest first:  uv run python scripts/prepare_manifest.py
# Run with the deploying credentials, e.g.:  aws-vault exec <profile> -- ./scripts/run_ingest.sh
set -euo pipefail
cd "$(dirname "$0")/.."

REGION="${AWS_REGION:-us-east-1}"
OUTPUTS=".cdk-outputs.json"
LOCAL_MANIFEST=".data_cache/ingest_manifest.jsonl"

read_output() { python3 -c "import json;print(next(iter(json.load(open('$OUTPUTS')).values()))['$1'])"; }
SOURCE_BUCKET=$(read_output SourceBucketName)
STATE_MACHINE_ARN=$(read_output IngestStateMachineArn)
MANIFEST_KEY=$(read_output IngestManifestKey)

[ -f "$LOCAL_MANIFEST" ] || { echo "missing $LOCAL_MANIFEST — run scripts/prepare_manifest.py first"; exit 1; }

echo "uploading manifest -> s3://$SOURCE_BUCKET/$MANIFEST_KEY"
aws s3 cp "$LOCAL_MANIFEST" "s3://$SOURCE_BUCKET/$MANIFEST_KEY" --region "$REGION"

echo "starting ingest execution..."
aws stepfunctions start-execution \
  --state-machine-arn "$STATE_MACHINE_ARN" \
  --name "ingest-$(date +%Y%m%d-%H%M%S)" \
  --region "$REGION" \
  --query executionArn --output text
