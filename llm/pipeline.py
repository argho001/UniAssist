from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from classifier import RouteDecision, Router
from vector_db import BaseRetriever, Chunk

from .client import LLMClient, LLMError
from .prompts import (
    ABSTENTION_NO_CONTEXT,
    ABSTENTION_NO_KB,
    build_grounded_messages,
    build_route_a_messages,
)


@dataclass
class PipelineOutput:
    answer: str
    route: str
    raw_classifier_route: str
    confidence: float
    probs: dict[str, float]
    escalated_by_threshold: bool
    safety_triggered: bool = False
    safety_reasons: list[str] = field(default_factory=list)
    universities: list[str] = field(default_factory=list)
    sources: list[dict[str, str]] = field(default_factory=list)
    abstained: bool = False
    abstention_reason: str = ""
    latency_ms: float = 0.0
    llm_calls: int = 0
    retrieval_steps: int = 0
    kb_ready: bool = False
    provider: str = ""
    model: str = ""
    cached: bool = False


def _merge_unique_chunks(chunks: list[Chunk], limit: int) -> list[Chunk]:
    seen: dict[str, Chunk] = {}
    for ch in chunks:
        if ch.chunk_id not in seen or ch.score > seen[ch.chunk_id].score:
            seen[ch.chunk_id] = ch
    return sorted(seen.values(), key=lambda c: c.score, reverse=True)[:limit]


class UniAssistPipeline:
    """Pure Adaptive-RAG pipeline (Jeong et al., NAACL 2024): Classifier -> A / B / C."""

    def __init__(
        self,
        router: Router,
        retriever: BaseRetriever,
        llm: LLMClient,
        retrieval_cfg: dict[str, Any] | None = None,
    ) -> None:
        self.router = router
        self.retriever = retriever
        self.llm = llm
        cfg = retrieval_cfg or {}
        self.top_k = int(cfg.get("top_k", 5))
        self.score_threshold = float(cfg.get("score_threshold", 0.25))
        self.max_multi_step_rounds = int(cfg.get("max_multi_step_rounds", 3))

    def _base_output(self, decision: RouteDecision, answer: str, t0: float) -> PipelineOutput:
        return PipelineOutput(
            answer=answer,
            route=decision.route,
            raw_classifier_route=decision.raw_classifier_route,
            confidence=round(decision.confidence, 4),
            probs={k: round(v, 4) for k, v in decision.probs.items()},
            escalated_by_threshold=decision.escalated_by_threshold,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            kb_ready=self.retriever.kb_ready,
        )

    def answer(
        self,
        question: str,
        history: list[dict[str, str]] | None = None,
    ) -> PipelineOutput:
        t0 = time.perf_counter()
        decision = self.router.route(question)
        history = history or []

        # Route A: Direct LLM (no retrieval)
        if decision.route == "A":
            try:
                resp = self.llm.generate(build_route_a_messages(question, history=history))
                out = self._base_output(decision, resp.text, t0)
                out.llm_calls = 1
                out.provider = resp.provider
                out.model = resp.model
                out.cached = resp.cached
                return out
            except LLMError:
                out = self._base_output(
                    decision,
                    "I'm temporarily unable to answer right now. Please try again in a moment.",
                    t0,
                )
                out.abstained = True
                out.abstention_reason = "llm_unavailable"
                return out

        # Routes B & C require the FAISS IndexIVFPQ knowledge base
        if not self.retriever.kb_ready:
            out = self._base_output(decision, ABSTENTION_NO_KB.format(route=decision.route), t0)
            out.abstained = True
            out.abstention_reason = "kb_not_connected"
            return out

        retrieval_steps = 0
        if decision.route == "B":
            res = self.retriever.retrieve(question, top_k=self.top_k)
            retrieval_steps = 1
            chunks = res.chunks
            top_score = res.top_score
        else:
            subqueries = [
                question,
                f"admission eligibility tuition fee {question}",
                f"scholarship waiver deadline programs {question}",
            ][: self.max_multi_step_rounds]
            collected: list[Chunk] = []
            for subq in subqueries:
                res = self.retriever.retrieve(subq, top_k=self.top_k)
                retrieval_steps += 1
                collected.extend(res.chunks)
            chunks = _merge_unique_chunks(collected, limit=self.top_k * 2)
            top_score = chunks[0].score if chunks else 0.0

        sources = [ch.to_source_dict() for ch in chunks]

        if not chunks or top_score < self.score_threshold:
            out = self._base_output(decision, ABSTENTION_NO_CONTEXT, t0)
            out.sources = sources[:3]
            out.abstained = True
            out.abstention_reason = "low_retrieval_score"
            out.retrieval_steps = retrieval_steps
            return out

        try:
            resp = self.llm.generate(build_grounded_messages(question, chunks, history=history))
        except LLMError:
            out = self._base_output(
                decision,
                "I found relevant official sources below, but I'm temporarily unable to generate a summary right now. Please try again shortly.",
                t0,
            )
            out.sources = sources
            out.abstained = True
            out.abstention_reason = "llm_unavailable"
            out.retrieval_steps = retrieval_steps
            return out

        if "INSUFFICIENT_CONTEXT" in resp.text.upper():
            out = self._base_output(decision, ABSTENTION_NO_CONTEXT, t0)
            out.sources = sources[:3]
            out.abstained = True
            out.abstention_reason = "unsupported_by_context"
            out.llm_calls = 1
            out.retrieval_steps = retrieval_steps
            out.provider = resp.provider
            out.model = resp.model
            out.cached = resp.cached
            return out

        out = self._base_output(decision, resp.text, t0)
        out.sources = sources
        out.llm_calls = 1
        out.retrieval_steps = retrieval_steps
        out.provider = resp.provider
        out.model = resp.model
        out.cached = resp.cached
        return out
