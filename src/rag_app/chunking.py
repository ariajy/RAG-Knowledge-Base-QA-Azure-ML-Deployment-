from __future__ import annotations

from dataclasses import dataclass
from typing import List

from .data_loader import Document


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    start_word: int
    end_word: int
    source_path: str


def _normalize_whitespace(text: str) -> str:
    return " ".join(text.split())


def chunk_document(document: Document, max_words: int, overlap_words: int) -> List[Chunk]:
    clean_text = _normalize_whitespace(document.text)
    words = clean_text.split(" ")

    chunks: List[Chunk] = []
    if not words:
        return chunks

    step = max(1, max_words - overlap_words)
    chunk_index = 0
    for start in range(0, len(words), step):
        end = min(start + max_words, len(words))
        chunk_words = words[start:end]
        chunk_text = " ".join(chunk_words)
        chunk_id = f"{document.doc_id}::chunk_{chunk_index}"
        chunks.append(
            Chunk(
                chunk_id=chunk_id,
                doc_id=document.doc_id,
                text=chunk_text,
                start_word=start,
                end_word=end,
                source_path=document.source_path,
            )
        )
        chunk_index += 1
        if end >= len(words):
            break
    return chunks


def chunk_documents(documents: List[Document], max_words: int, overlap_words: int) -> List[Chunk]:
    all_chunks: List[Chunk] = []
    for doc in documents:
        all_chunks.extend(chunk_document(doc, max_words, overlap_words))
    return all_chunks
