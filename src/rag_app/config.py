from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict
import yaml


@dataclass
class AppConfig:
    app: Dict[str, Any]
    chunking: Dict[str, Any]
    embeddings: Dict[str, Any]
    retrieval: Dict[str, Any]
    generation: Dict[str, Any]


def load_config(path: str) -> AppConfig:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return AppConfig(
        app=data.get("app", {}),
        chunking=data.get("chunking", {}),
        embeddings=data.get("embeddings", {}),
        retrieval=data.get("retrieval", {}),
        generation=data.get("generation", {}),
    )
