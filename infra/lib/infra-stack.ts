import * as path from 'path';
import * as cdk from 'aws-cdk-lib';
import { Construct } from 'constructs';
import * as s3 from 'aws-cdk-lib/aws-s3';
import * as s3vectors from 'aws-cdk-lib/aws-s3vectors';
import * as lambda from 'aws-cdk-lib/aws-lambda';
import * as iam from 'aws-cdk-lib/aws-iam';
import * as sfn from 'aws-cdk-lib/aws-stepfunctions';
import * as tasks from 'aws-cdk-lib/aws-stepfunctions-tasks';

const REPO_ROOT = path.join(__dirname, '..', '..');
const VECTOR_INDEX_NAME = 'chunks';
// At ~1769MB Lambda grants roughly one vCPU; below that, the query's parallel
// annotation hydration misses the retrieval latency target.
const QUERY_LAMBDA_MEMORY_MB = 1769;
// Ingest embeds a whole page's chunks at once, so it needs more memory than
// query. 3008MB covers the long tail of large pages (and is the max this
// account allows this function).
const INGEST_LAMBDA_MEMORY_MB = 3008;
// Uploaded to the source bucket separately (scripts/prepare_manifest.py),
// not bundled as a CDK asset.
const INGEST_MANIFEST_KEY = 'manifests/ingest_manifest.jsonl';

export class ServerlessRagStack extends cdk.Stack {
  constructor(scope: Construct, id: string, props?: cdk.StackProps) {
    super(scope, id, props);

    // ---- Source bucket: general-purpose, with S3 Metadata + annotation table ----
    const sourceBucket = new s3.Bucket(this, 'SourceBucket', {
      encryption: s3.BucketEncryption.S3_MANAGED,
      removalPolicy: cdk.RemovalPolicy.DESTROY,
      autoDeleteObjects: true,
    });

    // Role S3 Metadata assumes to read annotations off this bucket and keep the
    // annotation table populated. Required whenever the annotation table is
    // ENABLED. Trust principal + least-privilege actions per the S3 Metadata
    // permissions guide.
    const annotationTableRole = new iam.Role(this, 'AnnotationTableRole', {
      assumedBy: new iam.ServicePrincipal('metadata.s3.amazonaws.com'),
    });
    annotationTableRole.addToPolicy(
      new iam.PolicyStatement({
        actions: [
          's3:GetObjectAnnotation',
          's3:GetObjectVersionAnnotation',
          's3:ListBucket',
          's3:ListBucketVersions',
        ],
        resources: [sourceBucket.bucketArn, sourceBucket.arnForObjects('*')],
      }),
    );

    // No L2 support yet for MetadataConfiguration — set via the L1 escape hatch.
    const cfnSourceBucket = sourceBucket.node.defaultChild as s3.CfnBucket;
    cfnSourceBucket.metadataConfiguration = {
      journalTableConfiguration: {
        recordExpiration: { expiration: 'DISABLED' },
      },
      annotationTableConfiguration: {
        configurationState: 'ENABLED',
        role: annotationTableRole.roleArn,
      },
    };

    // ---- Vector bucket + 384-d cosine index ----
    const vectorBucketName = `serverless-rag-vectors-${this.account}`;
    const vectorBucket = new s3vectors.CfnVectorBucket(this, 'VectorBucket', {
      vectorBucketName,
    });

    const vectorIndex = new s3vectors.CfnIndex(this, 'VectorIndex', {
      vectorBucketName,
      indexName: VECTOR_INDEX_NAME,
      dataType: 'float32',
      dimension: 384,
      distanceMetric: 'cosine',
      metadataConfiguration: {
        nonFilterableMetadataKeys: ['source_key', 'annotation_name', 'passage_id'],
      },
    });
    vectorIndex.addDependency(vectorBucket);

    // ---- Anthropic API key ----
    // Create this SecureString parameter out of band before deploying:
    //   aws ssm put-parameter --name /serverless-rag/anthropic-api-key \
    //     --type SecureString --value <key>
    // CloudFormation can't inject a SecureString into a Lambda env var, so the
    // stack passes only the parameter *name*; the query Lambda fetches and
    // decrypts the secret itself at cold start.
    const anthropicApiKeyParamName = '/serverless-rag/anthropic-api-key';

    // ---- Ingest Lambda ----
    const ingestFn = new lambda.DockerImageFunction(this, 'IngestFunction', {
      code: lambda.DockerImageCode.fromImageAsset(REPO_ROOT, { file: 'src/ingest/Dockerfile' }),
      architecture: lambda.Architecture.ARM_64,
      memorySize: INGEST_LAMBDA_MEMORY_MB,
      // A large page fans out ~1000 parallel PutObjectAnnotation calls to a
      // single object, which S3 throttles (per-object write contention). The
      // long timeout absorbs that worst case.
      timeout: cdk.Duration.seconds(240),
      environment: {
        SOURCE_BUCKET: sourceBucket.bucketName,
        VECTOR_BUCKET: vectorBucketName,
        VECTOR_INDEX: VECTOR_INDEX_NAME,
      },
    });
    sourceBucket.grantReadWrite(ingestFn);
    ingestFn.addToRolePolicy(
      new iam.PolicyStatement({
        actions: ['s3:PutObjectAnnotation'],
        resources: [sourceBucket.arnForObjects('*')],
      }),
    );
    ingestFn.addToRolePolicy(
      new iam.PolicyStatement({
        actions: ['s3vectors:PutVectors'],
        resources: [vectorIndex.attrIndexArn],
      }),
    );

    // ---- Query Lambda + Function URL (IAM auth) ----
    const queryFn = new lambda.DockerImageFunction(this, 'QueryFunction', {
      code: lambda.DockerImageCode.fromImageAsset(REPO_ROOT, { file: 'src/query/Dockerfile' }),
      architecture: lambda.Architecture.ARM_64,
      memorySize: QUERY_LAMBDA_MEMORY_MB,
      timeout: cdk.Duration.seconds(60),
      environment: {
        SOURCE_BUCKET: sourceBucket.bucketName,
        VECTOR_BUCKET: vectorBucketName,
        VECTOR_INDEX: VECTOR_INDEX_NAME,
        ANTHROPIC_API_KEY_PARAM: anthropicApiKeyParamName,
      },
    });
    sourceBucket.grantRead(queryFn);
    queryFn.addToRolePolicy(
      new iam.PolicyStatement({
        actions: ['s3:GetObjectAnnotation'],
        resources: [sourceBucket.arnForObjects('*')],
      }),
    );
    queryFn.addToRolePolicy(
      new iam.PolicyStatement({
        actions: ['s3vectors:QueryVectors', 's3vectors:GetVectors'],
        resources: [vectorIndex.attrIndexArn],
      }),
    );
    queryFn.addToRolePolicy(
      new iam.PolicyStatement({
        actions: ['ssm:GetParameter'],
        resources: [
          `arn:aws:ssm:${this.region}:${this.account}:parameter${anthropicApiKeyParamName}`,
        ],
      }),
    );
    queryFn.addToRolePolicy(
      new iam.PolicyStatement({
        actions: ['kms:Decrypt'],
        resources: [`arn:aws:kms:${this.region}:${this.account}:alias/aws/ssm`],
      }),
    );

    const queryFnUrl = queryFn.addFunctionUrl({
      authType: lambda.FunctionUrlAuthType.AWS_IAM,
    });

    // ---- Full-corpus ingest: Step Functions Distributed Map ----
    // One Lambda invocation per manifest line. Standard execution type (the
    // default) keeps per-iteration history, which is worth the small state-
    // transition cost for a run of this size.
    //
    // Do NOT set payloadResponseOnly together with an explicit `payload` on
    // LambdaInvoke: that combination mis-renders the ASL and passes the literal
    // string "$" as the Lambda event instead of the manifest item. The default
    // (no payloadResponseOnly, no explicit payload) renders `Payload.$: "$"`
    // correctly, and nothing downstream reads a per-iteration output anyway.
    const ingestTask = new tasks.LambdaInvoke(this, 'IngestTask', {
      lambdaFunction: ingestFn,
      retryOnServiceExceptions: true,
    });

    // Per-object annotation writes throttle under load, so keep concurrency
    // moderate by default (overridable at deploy time via -c ingestMaxConcurrency=N).
    const ingestMaxConcurrency = Number(this.node.tryGetContext('ingestMaxConcurrency') ?? 100);
    const ingestToleratedFailurePercentage = Number(
      this.node.tryGetContext('ingestToleratedFailurePercentage') ?? 1,
    );

    // Discard the Map's result: aggregating every iteration's Lambda output
    // into one array exceeds Step Functions' 256KB state-output limit at this
    // scale (States.DataLimitExceeded). Nothing downstream reads it.
    const ingestDistributedMap = new sfn.DistributedMap(this, 'IngestDistributedMap', {
      itemReader: new sfn.S3JsonLItemReader({
        bucket: sourceBucket,
        key: INGEST_MANIFEST_KEY,
      }),
      maxConcurrency: ingestMaxConcurrency,
      toleratedFailurePercentage: ingestToleratedFailurePercentage,
      resultPath: sfn.JsonPath.DISCARD,
    });
    ingestDistributedMap.itemProcessor(ingestTask);

    const ingestStateMachine = new sfn.StateMachine(this, 'IngestStateMachine', {
      definitionBody: sfn.DefinitionBody.fromChainable(ingestDistributedMap),
      timeout: cdk.Duration.hours(12),
    });

    new cdk.CfnOutput(this, 'IngestStateMachineArn', { value: ingestStateMachine.stateMachineArn });
    new cdk.CfnOutput(this, 'IngestManifestKey', { value: INGEST_MANIFEST_KEY });

    new cdk.CfnOutput(this, 'SourceBucketName', { value: sourceBucket.bucketName });
    new cdk.CfnOutput(this, 'VectorBucketName', { value: vectorBucketName });
    new cdk.CfnOutput(this, 'VectorIndexName', { value: VECTOR_INDEX_NAME });
    new cdk.CfnOutput(this, 'IngestFunctionName', { value: ingestFn.functionName });
    new cdk.CfnOutput(this, 'QueryFunctionArn', { value: queryFn.functionArn });
    new cdk.CfnOutput(this, 'QueryFunctionUrl', { value: queryFnUrl.url });
  }
}
