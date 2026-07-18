# Query Lambda: bge-small-en-v1.5 (int8 ONNX) + boto3 fresh enough for
# S3 Vectors / S3 Annotations, plus the Anthropic SDK for generation.
FROM public.ecr.aws/lambda/python:3.12

RUN pip install --no-cache-dir \
    onnxruntime==1.27.0 \
    tokenizers==0.23.1 \
    numpy==2.5.1 \
    boto3==1.43.51 \
    anthropic>=0.117.0

ADD https://huggingface.co/Xenova/bge-small-en-v1.5/resolve/main/onnx/model_int8.onnx ${LAMBDA_TASK_ROOT}/model_int8.onnx
ADD https://huggingface.co/Xenova/bge-small-en-v1.5/resolve/main/tokenizer.json ${LAMBDA_TASK_ROOT}/tokenizer.json
RUN chmod 644 ${LAMBDA_TASK_ROOT}/model_int8.onnx ${LAMBDA_TASK_ROOT}/tokenizer.json

COPY src/common/__init__.py ${LAMBDA_TASK_ROOT}/src/common/__init__.py
COPY src/common/embedder.py ${LAMBDA_TASK_ROOT}/src/common/embedder.py
COPY src/common/timing.py ${LAMBDA_TASK_ROOT}/src/common/timing.py
COPY src/query/__init__.py ${LAMBDA_TASK_ROOT}/src/query/__init__.py
COPY src/query/handler.py ${LAMBDA_TASK_ROOT}/src/query/handler.py

CMD ["src.query.handler.handler"]
