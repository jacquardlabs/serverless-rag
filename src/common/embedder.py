"""Embedder protocol + the in-process ONNX bge-small-en-v1.5 implementation.

`bge-small-en-v1.5`, int8 ONNX, 384-d, cosine, run in-process inside the
Lambda container. The Protocol exists so an API-backed embedder could slot in
later; only the ONNX implementation is built.

BGE uses CLS-token pooling (not mean pooling) + L2 normalization, per the
model card: `last_hidden_state[:, 0, :]` then L2-normalize. Getting the
pooling wrong produces valid-looking vectors with silently degraded recall,
so it's pinned by tests/test_embedder.py.

The optional query-time instruction prefix ("Represent this sentence for
searching relevant passages:") is NOT applied — queries and passages are
embedded identically, so ground-truth evaluation matches the live path.
"""

from pathlib import Path
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    dimension: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class OnnxBgeEmbedder:
    """int8 ONNX bge-small-en-v1.5, CLS-pooled, L2-normalized, 384-d cosine."""

    dimension = 384
    max_length = 512

    def __init__(self, model_path: Path | str, tokenizer_path: Path | str):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        self.tokenizer.enable_truncation(max_length=self.max_length)
        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        encodings = self.tokenizer.encode_batch(texts)
        input_ids = np.array([e.ids for e in encodings], dtype=np.int64)
        attention_mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)
        token_type_ids = np.zeros_like(input_ids)

        (last_hidden_state,) = self.session.run(
            None,
            {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "token_type_ids": token_type_ids,
            },
        )
        cls_embeddings = last_hidden_state[:, 0, :]  # CLS pooling, per BGE model card
        norms = np.linalg.norm(cls_embeddings, axis=1, keepdims=True)
        normalized = cls_embeddings / norms
        return normalized.tolist()
