from __future__ import annotations

from dataclasses import dataclass
from typing import List

from .vector_store import SearchResult


class BaseGenerator:
    def generate(self, query: str, results: List[SearchResult]) -> str:
        raise NotImplementedError


@dataclass
class ExtractiveGenerator(BaseGenerator):
    max_context_chunks: int = 4

    def generate(self, query: str, results: List[SearchResult]) -> str:
        if not results:
            return "I could not find relevant context in the indexed documents."
        top = results[: self.max_context_chunks]
        answer_lines = [
            "Answer (extractive fallback):",
        ]
        for item in top:
            snippet = item.chunk.text
            answer_lines.append(f"- {snippet} [source: {item.chunk.doc_id}]")
        return "\n".join(answer_lines)


@dataclass
class OpenAIGenerator(BaseGenerator):
    model_name: str
    max_context_chunks: int = 4

    def __post_init__(self) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("openai package is not installed.") from exc
        self._client = OpenAI()

    def generate(self, query: str, results: List[SearchResult]) -> str:
        if not results:
            return "I could not find relevant context in the indexed documents."

        context_chunks = results[: self.max_context_chunks]
        context_text = "\n\n".join(
            f"[{item.chunk.doc_id}] {item.chunk.text}" for item in context_chunks
        )

        system_prompt = (
            "You are a financial risk analyst assistant. "
            "Answer using only the provided context. "
            "Cite sources in brackets like [doc_id]."
        )
        user_prompt = f"Question: {query}\n\nContext:\n{context_text}"

        response = self._client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
        )
        return response.choices[0].message.content.strip()


def build_generator(provider: str, model_name: str, max_context_chunks: int) -> BaseGenerator:
    if provider == "openai":
        return OpenAIGenerator(model_name=model_name, max_context_chunks=max_context_chunks)
    return ExtractiveGenerator(max_context_chunks=max_context_chunks)
