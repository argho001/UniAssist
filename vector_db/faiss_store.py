from __future__ import annotations

import json
import os
from pathlib import Path

from embeddings import EmbeddingEncoder

from .base import BaseRetriever, Chunk, RetrievalResult

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


class PendingKBRetriever(BaseRetriever):
    """Placeholder retriever used until the FAISS index is placed in data/index/."""

    kb_ready = False
    backend_name = "pending_kb"
    num_chunks = 0
    is_dummy = False

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        university: str | None = None,
    ) -> RetrievalResult:
        return RetrievalResult(
            chunks=[],
            top_score=0.0,
            kb_ready=False,
            message="Knowledge base is not connected yet. Add your FAISS index to data/index/.",
        )


def _load_chunks(chunks_path: Path, allow_dummy: bool) -> tuple[list[Chunk], bool]:
    chunks: list[Chunk] = []
    is_dummy = False
    with chunks_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("is_dummy") or str(row.get("title", "")).upper().startswith("DUMMY"):
                is_dummy = True
            chunks.append(
                Chunk(
                    chunk_id=str(row.get("chunk_id", row.get("id", ""))),
                    text=str(row.get("text", "")),
                    university=str(row.get("university", "")),
                    title=str(row.get("title", "")),
                    url=str(row.get("source_url", row.get("url", ""))),
                    last_checked=str(row.get("last_checked", "")),
                    metadata=row,
                )
            )
    if is_dummy and not allow_dummy:
        raise RuntimeError(
            "Refusing to serve DUMMY knowledge base data as real. "
            "Set retrieval.allow_dummy_data=true only for local testing."
        )
    return chunks, is_dummy


class FAISSPQRetriever(BaseRetriever):
    """Pure dense FAISS IndexIVFPQ retriever (no BM25)."""

    def __init__(
        self,
        index_dir: Path,
        over_retrieve_k: int = 50,
        nprobe: int = 8,
        allow_dummy: bool = False,
        device: str = "cpu",
    ) -> None:
        import faiss

        faiss.omp_set_num_threads(1)

        self.index_dir = index_dir
        self.over_retrieve_k = over_retrieve_k

        meta_path = index_dir / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        self.embedding_model_name = str(meta.get("embedding_model", "intfloat/multilingual-e5-small"))
        self.index_type = str(meta.get("index_type", "IndexHNSWFlat"))

        self.chunks, self.is_dummy = _load_chunks(index_dir / "chunks.jsonl", allow_dummy)
        self.num_chunks = len(self.chunks)
        self.kb_ready = self.num_chunks > 0
        self.backend_name = f"faiss_{self.index_type.lower()}"

        self.index = faiss.read_index(str(index_dir / "index.faiss"))
        if hasattr(self.index, "nprobe"):
            self.index.nprobe = int(meta.get("nprobe", nprobe))
        if hasattr(self.index, "hnsw"):
            self.index.hnsw.efSearch = int(meta.get("efSearch", 64))

        self.encoder = EmbeddingEncoder(model_name=self.embedding_model_name, device=device)

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        university: str | None = None,
    ) -> RetrievalResult:
        if not self.kb_ready:
            return RetrievalResult(chunks=[], top_score=0.0, kb_ready=False)

        uni_filter = university.upper() if university else None
        cand_k = max(self.over_retrieve_k, top_k * 5) if uni_filter else top_k

        q_vec = self.encoder.encode_query(query)
        scores, ids = self.index.search(q_vec, min(cand_k, self.num_chunks))

        top_chunks: list[Chunk] = []
        for idx, score in zip(ids[0].tolist(), scores[0].tolist()):
            if idx < 0:
                continue
            ch = self.chunks[idx]
            if uni_filter and ch.university and ch.university.upper() != uni_filter:
                continue
            top_chunks.append(
                Chunk(
                    chunk_id=ch.chunk_id,
                    text=ch.text,
                    university=ch.university,
                    title=ch.title,
                    url=ch.url,
                    last_checked=ch.last_checked,
                    score=round(float(score), 4),
                    metadata=ch.metadata,
                )
            )
            if len(top_chunks) >= top_k:
                break

        top_score = top_chunks[0].score if top_chunks else 0.0
        return RetrievalResult(chunks=top_chunks, top_score=top_score, kb_ready=True)


def load_retriever(
    index_dir: Path,
    allow_dummy: bool = False,
    over_retrieve_k: int = 50,
    nprobe: int = 8,
    **_ignored,
) -> BaseRetriever:
    """Load pure dense FAISS IndexIVFPQ retriever if index exists, else PendingKBRetriever."""
    chunks_path = index_dir / "chunks.jsonl"
    faiss_path = index_dir / "index.faiss"
    if faiss_path.exists() and chunks_path.exists() and chunks_path.stat().st_size > 0:
        return FAISSPQRetriever(
            index_dir=index_dir,
            over_retrieve_k=over_retrieve_k,
            nprobe=nprobe,
            allow_dummy=allow_dummy,
        )
    return PendingKBRetriever()
