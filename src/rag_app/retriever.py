from __future__ import annotations

from dataclasses import dataclass
from typing import List

from .embeddings import BaseEmbedder
from .vector_store import VectorStore, SearchResult


@dataclass
class RetrieverConfig:
    top_k: int
    score_threshold: float


class Retriever:
    def __init__(self, embedder: BaseEmbedder, store: VectorStore, config: RetrieverConfig) -> None:
        self._embedder = embedder
        self._store = store
        self._config = config

    def retrieve(self, query: str) -> List[SearchResult]:
        query_vector = self._embedder.embed([query])[0]
        results = self._store.search(query_vector=query_vector, top_k=self._config.top_k)
        filtered = [r for r in results if r.score >= self._config.score_threshold]
        return filtered
