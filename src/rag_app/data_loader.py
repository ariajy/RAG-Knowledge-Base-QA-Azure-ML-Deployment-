from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List


@dataclass
class Document:
    doc_id: str
    text: str
    source_path: str


SUPPORTED_EXTENSIONS = {".txt", ".md"}


def load_documents(docs_dir: str) -> List[Document]:
    docs_path = Path(docs_dir)
    documents: List[Document] = []
    if not docs_path.exists():
        return documents

    for path in sorted(docs_path.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            text = path.read_text(encoding="utf-8")
            documents.append(
                Document(
                    doc_id=path.name,
                    text=text,
                    source_path=str(path),
                )
            )
    return documents
