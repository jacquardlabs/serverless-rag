# Ingest Lambda: bge-small-en-v1.5 (int8 ONNX) + a boto3 new enough for the
# S3 Vectors / S3 Annotations APIs (newer than the base image's bundled boto3).
FROM public.ecr.aws/lambda/python:3.12

RUN pip install --no-cache-dir \
    onnxruntime==1.27.0 \
    tokenizers==0.23.1 \
    numpy==2.5.1 \
    boto3==1.43.51 \
    pyarrow==25.0.0

ADD https://huggingface.co/Xenova/bge-small-en-v1.5/resolve/main/onnx/model_int8.onnx ${LAMBDA_TASK_ROOT}/model_int8.onnx
ADD https://huggingface.co/Xenova/bge-small-en-v1.5/resolve/main/tokenizer.json ${LAMBDA_TASK_ROOT}/tokenizer.json
# ADD-from-URL writes root-owned 0600 files; the Lambda runtime is non-root
# and can't read them without this.
RUN chmod 644 ${LAMBDA_TASK_ROOT}/model_int8.onnx ${LAMBDA_TASK_ROOT}/tokenizer.json

COPY src/common/__init__.py ${LAMBDA_TASK_ROOT}/src/common/__init__.py
COPY src/common/embedder.py ${LAMBDA_TASK_ROOT}/src/common/embedder.py
COPY src/common/slug.py ${LAMBDA_TASK_ROOT}/src/common/slug.py
COPY src/common/timing.py ${LAMBDA_TASK_ROOT}/src/common/timing.py
COPY src/ingest/__init__.py ${LAMBDA_TASK_ROOT}/src/ingest/__init__.py
COPY src/ingest/handler.py ${LAMBDA_TASK_ROOT}/src/ingest/handler.py

CMD ["src.ingest.handler.handler"]
