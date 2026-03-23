from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple
import json
from pathlib import Path
import numpy as np

from .chunking import Chunk


@dataclass
class SearchResult:
    chunk: Chunk
    score: float


class VectorStore:
    def __init__(self, embeddings: np.ndarray, chunks: List[Chunk]) -> None:
        if len(embeddings) != len(chunks):
            raise ValueError("Embeddings and chunks length mismatch.")
        self._embeddings = embeddings.astype(np.float32)
        self._chunks = chunks

    @property
    def chunks(self) -> List[Chunk]:
        return self._chunks

    def search(self, query_vector: np.ndarray, top_k: int) -> List[SearchResult]:
        if query_vector.ndim == 1:
            query_vector = query_vector.reshape(1, -1)
        query_vector = query_vector.astype(np.float32)

        # Cosine similarity (embeddings are normalized for best results)
        scores = (self._embeddings @ query_vector.T).squeeze(axis=1)
        top_indices = np.argsort(scores)[::-1][:top_k]
        results: List[SearchResult] = []
        for idx in top_indices:
            results.append(SearchResult(chunk=self._chunks[int(idx)], score=float(scores[int(idx)])))
        return results

    def save(self, index_dir: str) -> None:
        path = Path(index_dir)
        path.mkdir(parents=True, exist_ok=True)

        np.save(path / "embeddings.npy", self._embeddings)
        metadata = [
            {
                "chunk_id": c.chunk_id,
                "doc_id": c.doc_id,
                "text": c.text,
                "start_word": c.start_word,
                "end_word": c.end_word,
                "source_path": c.source_path,
            }
            for c in self._chunks
        ]
        with open(path / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

    @staticmethod
    def load(index_dir: str) -> "VectorStore":
        path = Path(index_dir)
        embeddings = np.load(path / "embeddings.npy")
        with open(path / "metadata.json", "r", encoding="utf-8") as f:
            metadata = json.load(f)
        chunks = [
            Chunk(
                chunk_id=item["chunk_id"],
                doc_id=item["doc_id"],
                text=item["text"],
                start_word=item["start_word"],
                end_word=item["end_word"],
                source_path=item["source_path"],
            )
            for item in metadata
        ]
        return VectorStore(embeddings=embeddings, chunks=chunks)
