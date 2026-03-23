from __future__ import annotations

from dataclasses import dataclass
from typing import List
import hashlib
import numpy as np


class BaseEmbedder:
    def embed(self, texts: List[str]) -> np.ndarray:
        raise NotImplementedError


@dataclass
class LocalFallbackEmbedder(BaseEmbedder):
    dim: int = 384

    def _hash_token(self, token: str) -> int:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        return int.from_bytes(digest[:4], byteorder="little") % self.dim

    def embed(self, texts: List[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for token in text.lower().split():
                idx = self._hash_token(token)
                vectors[i, idx] += 1.0
            norm = np.linalg.norm(vectors[i])
            if norm > 0:
                vectors[i] /= norm
        return vectors


@dataclass
class SentenceTransformersEmbedder(BaseEmbedder):
    model_name: str

    def __post_init__(self) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is not installed. "
                "Install it or switch to local_fallback."
            ) from exc
        self._model = SentenceTransformer(self.model_name)

    def embed(self, texts: List[str]) -> np.ndarray:
        vectors = self._model.encode(texts, normalize_embeddings=True)
        return np.array(vectors, dtype=np.float32)


@dataclass
class OpenAIEmbedder(BaseEmbedder):
    model_name: str

    def __post_init__(self) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("openai package is not installed.") from exc
        self._client = OpenAI()

    def embed(self, texts: List[str]) -> np.ndarray:
        # Batch for efficiency; OpenAI embeds expects list input.
        response = self._client.embeddings.create(model=self.model_name, input=texts)
        vectors = [item.embedding for item in response.data]
        return np.array(vectors, dtype=np.float32)


def build_embedder(provider: str, model_name: str) -> BaseEmbedder:
    if provider == "sentence_transformers":
        return SentenceTransformersEmbedder(model_name=model_name)
    if provider == "openai":
        return OpenAIEmbedder(model_name=model_name)
    return LocalFallbackEmbedder()
