#!/usr/bin/env bash
# Tear down every billable resource this project creates.
#
# Order matters. S3 Metadata's Iceberg tables (journal + annotation) live in
# AWS's *managed* S3 Tables bucket, not the stack's own source bucket, so
# `cdk destroy` alone leaves them behind. Remove the metadata configuration
# and those tables first, then destroy the stack, then belt-and-suspenders the
# S3 Vectors resources in case they linger.
#
# Run with whatever credentials deployed the stack, e.g.:
#   aws-vault exec sandbox -- ./scripts/teardown.sh
set -uo pipefail
cd "$(dirname "$0")/.."

REGION="${AWS_REGION:-us-east-1}"
STACK="ServerlessRagStack"
OUTPUTS=".cdk-outputs.json"

read_output() {  # $1 = output key; prefer the deploy outputs file, else CFN
  if [ -f "$OUTPUTS" ]; then
    python3 -c "import json,sys; print(next(iter(json.load(open('$OUTPUTS')).values()))['$1'])"
  else
    aws cloudformation describe-stacks --stack-name "$STACK" --region "$REGION" \
      --query "Stacks[0].Outputs[?OutputKey=='$1'].OutputValue" --output text
  fi
}

SOURCE_BUCKET=$(read_output SourceBucketName)
VECTOR_BUCKET=$(read_output VectorBucketName)
VECTOR_INDEX=$(read_output VectorIndexName)
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
TABLE_BUCKET_ARN="arn:aws:s3tables:${REGION}:${ACCOUNT}:bucket/aws-s3"
NAMESPACE="b_${SOURCE_BUCKET}"

echo "== 1/4: remove S3 Metadata config + orphaned Iceberg tables =="
aws s3api delete-bucket-metadata-configuration --bucket "$SOURCE_BUCKET" --region "$REGION" 2>/dev/null \
  && echo "  metadata configuration removed" || echo "  (no metadata configuration)"
for t in annotation journal; do
  aws s3tables delete-table --table-bucket-arn "$TABLE_BUCKET_ARN" --namespace "$NAMESPACE" \
    --name "$t" --region "$REGION" 2>/dev/null && echo "  deleted table: $t" || echo "  ($t not present)"
done

echo "== 2/4: cdk destroy (Lambdas, buckets, Step Functions, roles, vector index/bucket) =="
( cd infra && BUILDX_NO_DEFAULT_ATTESTATIONS=1 npx cdk destroy --force )

echo "== 3/4: belt-and-suspenders — S3 Vectors index + bucket (if they linger) =="
aws s3vectors delete-index --vector-bucket-name "$VECTOR_BUCKET" --index-name "$VECTOR_INDEX" \
  --region "$REGION" 2>/dev/null && echo "  deleted index" || echo "  (index already gone)"
aws s3vectors delete-vector-bucket --vector-bucket-name "$VECTOR_BUCKET" \
  --region "$REGION" 2>/dev/null && echo "  deleted vector bucket" || echo "  (vector bucket already gone)"

echo "== 4/4: verify no billing surface remains =="
echo "-- stack status (want: does not exist) --"
aws cloudformation describe-stacks --stack-name "$STACK" --region "$REGION" \
  --query "Stacks[0].StackStatus" --output text 2>/dev/null || echo "  stack gone ✅"
echo "-- vector buckets matching serverless-rag (want: none) --"
aws s3vectors list-vector-buckets --region "$REGION" \
  --query "vectorBuckets[?contains(vectorBucketName, 'serverless-rag')].vectorBucketName" --output text 2>/dev/null || true
echo "-- S3 Metadata tables in namespace (want: none) --"
aws s3tables list-tables --table-bucket-arn "$TABLE_BUCKET_ARN" --namespace "$NAMESPACE" \
  --region "$REGION" --query "tables[].name" --output text 2>/dev/null || echo "  namespace gone ✅"

echo
echo "Teardown complete. Re-check the Cost Explorer surface after the ~24h billing lag."
