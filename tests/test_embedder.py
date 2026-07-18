import numpy as np
import pytest

from src.common.embedder import OnnxBgeEmbedder


def cosine(a: list[float], b: list[float]) -> float:
    a, b = np.array(a), np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def test_embed_shape_and_normalization(bge_model_files):
    embedder = OnnxBgeEmbedder(bge_model_files["model_int8.onnx"], bge_model_files["tokenizer.json"])
    vectors = embedder.embed(["hello world"])

    assert len(vectors) == 1
    assert len(vectors[0]) == embedder.dimension == 384
    assert np.linalg.norm(vectors[0]) == pytest.approx(1.0, abs=1e-4)


def test_embed_batch_matches_single(bge_model_files):
    # Not bit-identical: padding to the batch's longest sequence shifts which
    # kernel paths run in the int8-quantized graph, even with correct
    # attention masking. A real bug here (e.g. dropping attention_mask) would
    # show up as a much larger deviation than quantization noise, so a high
    # similarity bar still catches regressions without asserting exactness.
    embedder = OnnxBgeEmbedder(bge_model_files["model_int8.onnx"], bge_model_files["tokenizer.json"])
    single = embedder.embed(["Paris is the capital of France."])[0]
    batch = embedder.embed(["some other sentence to pad the batch", "Paris is the capital of France."])[1]

    assert cosine(single, batch) > 0.99


def test_semantic_similarity_ranks_correctly(bge_model_files):
    embedder = OnnxBgeEmbedder(bge_model_files["model_int8.onnx"], bge_model_files["tokenizer.json"])
    query = embedder.embed(["What is the capital of France?"])[0]
    relevant = embedder.embed(["Paris is the capital and most populous city of France."])[0]
    irrelevant = embedder.embed(["Bananas are a good source of potassium."])[0]

    assert cosine(query, relevant) > cosine(query, irrelevant)
    assert cosine(query, relevant) > 0.6
