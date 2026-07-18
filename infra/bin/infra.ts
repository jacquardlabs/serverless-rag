#!/usr/bin/env node
import * as cdk from 'aws-cdk-lib';
import { ServerlessRagStack } from '../lib/infra-stack';

const app = new cdk.App();
new ServerlessRagStack(app, 'ServerlessRagStack', {
  // Account resolves from the deploying credentials (CDK_DEFAULT_ACCOUNT);
  // region is pinned to the one with S3 Vectors + Annotations + Metadata.
  env: { account: process.env.CDK_DEFAULT_ACCOUNT, region: 'us-east-1' },
});
