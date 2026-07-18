#!/usr/bin/env bash
# Deploy the CDK stack. BUILDX_NO_DEFAULT_ATTESTATIONS=1 is required — plain
# `docker build` on modern Docker Desktop emits an OCI manifest list (image
# index) with an attestation manifest by default, which Lambda's
# CreateFunction rejects with "image manifest ... not supported". CDK's own
# docker-build invocation doesn't pass --provenance=false, so without this
# env var `cdk deploy` fails on both Lambda functions.
set -euo pipefail
cd "$(dirname "$0")/../infra"
export BUILDX_NO_DEFAULT_ATTESTATIONS=1
npx cdk deploy --require-approval never --outputs-file ../.cdk-outputs.json "$@"
