from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class Chunk:
    chunk_id: str
    text: str
    university: str = ""
    title: str = ""
    url: str = ""
    last_checked: str = ""
    score: float = 0.0
    metadata: dict = field(default_factory=dict)

    def to_source_dict(self) -> dict[str, str]:
        return {
            "chunk_id": self.chunk_id,
            "university": self.university,
            "title": self.title or self.chunk_id,
            "url": self.url,
            "last_checked": self.last_checked,
        }


@dataclass
class RetrievalResult:
    chunks: list[Chunk]
    top_score: float
    kb_ready: bool
    message: str = ""


class BaseRetriever(ABC):
    """Drop-in interface for any UniAssist RAG backend (FAISS, hybrid, etc.)."""

    kb_ready: bool = False
    backend_name: str = "none"
    num_chunks: int = 0
    is_dummy: bool = False

    @abstractmethod
    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        university: str | None = None,
    ) -> RetrievalResult:
        raise NotImplementedError
