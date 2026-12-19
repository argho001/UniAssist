from __future__ import annotations

import os
from pathlib import Path

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


class EmbeddingEncoder:
    """Normalized multilingual sentence-transformers encoder (with E5 prefixes)."""

    def __init__(self, model_name: str = "intfloat/multilingual-e5-small", device: str = "cpu") -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.is_e5 = "e5" in model_name.lower()
        self.device = device
        self.model = SentenceTransformer(model_name, device=device)

    def encode_passages(self, texts: list[str], batch_size: int = 32, show_progress_bar: bool = True) -> np.ndarray:
        inputs = [f"passage: {t}" if self.is_e5 else t for t in texts]
        return self.model.encode(
            inputs,
            batch_size=batch_size,
            show_progress_bar=show_progress_bar,
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype(np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        inp = f"query: {query}" if self.is_e5 else query
        return self.model.encode(
            [inp],
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype(np.float32)

    @staticmethod
    def save(path: Path, embeddings: np.ndarray) -> None:
        np.save(str(path), embeddings)

    @staticmethod
    def load(path: Path) -> np.ndarray:
        return np.load(str(path))
