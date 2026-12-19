from __future__ import annotations

import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from classifier import FlanT5Classifier, Router
from config import load_config, resolve_path
from llm import LLMClient
from llm.pipeline import UniAssistPipeline
from vector_db import load_retriever

STATIC_DIR = Path(__file__).resolve().parent / "static"


class HistoryMessage(BaseModel):
    role: str = Field(..., pattern="^(user|assistant)$")
    content: str = Field(..., min_length=1, max_length=8000)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Student question in English, Bangla, or Banglish.")
    history: list[HistoryMessage] = Field(default_factory=list, description="Recent conversation turns.")


class SourceItem(BaseModel):
    chunk_id: str = ""
    university: str = ""
    title: str
    url: str = ""
    last_checked: str = ""


class AskResponse(BaseModel):
    answer: str
    route: str
    raw_classifier_route: str
    confidence: float
    probs: dict[str, float]
    escalated_by_threshold: bool
    safety_triggered: bool
    safety_reasons: list[str]
    universities: list[str]
    sources: list[SourceItem]
    abstained: bool
    abstention_reason: str
    latency_ms: float
    llm_calls: int
    retrieval_steps: int
    kb_ready: bool
    provider: str
    model: str
    cached: bool


class RateLimiter:
    """Simple in-memory per-IP sliding window rate limiter."""

    def __init__(self, limit_per_minute: int = 30) -> None:
        self.limit = limit_per_minute
        self.window = 60.0
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, client_id: str) -> bool:
        now = time.time()
        q = self._hits[client_id]
        while q and now - q[0] > self.window:
            q.popleft()
        if len(q) >= self.limit:
            return False
        q.append(now)
        return True


def create_app(
    pipeline_override: UniAssistPipeline | None = None,
    config_override: dict[str, Any] | None = None,
) -> FastAPI:
    cfg = config_override if config_override is not None else load_config()
    api_cfg = cfg.get("api", {})
    max_len = int(api_cfg.get("max_question_length", 600))
    rate_limiter = RateLimiter(int(api_cfg.get("rate_limit_per_minute", 30)))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if pipeline_override is not None:
            app.state.pipeline = pipeline_override
            app.state.cfg = cfg
            yield
            return

        cls_cfg = cfg.get("classifier", {})
        llm_cfg = cfg.get("llm", {})
        ret_cfg = cfg.get("retrieval", {})
        ivfpq_cfg = ret_cfg.get("ivfpq", {})

        classifier = FlanT5Classifier(
            model_dir=resolve_path(cls_cfg.get("model_dir", "models/adaptive_rag_flan_t5_small")),
            prompt_template=cls_cfg.get("prompt_template"),
            max_length=int(cls_cfg.get("max_length", 256)),
            confidence_threshold=float(cls_cfg.get("confidence_threshold", 0.6)),
            device=str(cls_cfg.get("device", "auto")),
        )
        router = Router(classifier)
        retriever = load_retriever(
            index_dir=resolve_path(ret_cfg.get("index_dir", "data/index")),
            allow_dummy=bool(ret_cfg.get("allow_dummy_data", False)),
            over_retrieve_k=int(ret_cfg.get("over_retrieve_k", 50)),
            nprobe=int(ivfpq_cfg.get("nprobe", 8)),
        )
        llm = LLMClient(
            llm_cfg=llm_cfg,
            cache_path=resolve_path(llm_cfg.get("cache_path", "data/cache/llm_cache.sqlite")),
        )
        app.state.pipeline = UniAssistPipeline(
            router=router,
            retriever=retriever,
            llm=llm,
            retrieval_cfg=ret_cfg,
        )
        app.state.cfg = cfg
        yield

    app = FastAPI(
        title="UniAssist API",
        description="Adaptive-RAG assistant for Bangladeshi private university admissions.",
        version="0.2.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=api_cfg.get("cors_origins", ["*"]),
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    async def index():
        return FileResponse(str(STATIC_DIR / "index.html"))

    @app.get("/health")
    async def health(request: Request):
        pipeline: UniAssistPipeline | None = getattr(request.app.state, "pipeline", None)
        if pipeline is None:
            return {"status": "starting"}
        llm = pipeline.llm
        return {
            "status": "ok",
            "classifier_loaded": True,
            "kb_ready": pipeline.retriever.kb_ready,
            "kb_backend": pipeline.retriever.backend_name,
            "kb_chunks": pipeline.retriever.num_chunks,
            "llm_configured": llm.has_any_key(),
            "llm_provider": llm.provider,
            "llm_model": llm.gemini_model if llm.provider == "gemini" else llm.groq_model,
            "fallback_provider": llm.fallback_provider,
            "confidence_threshold": pipeline.router.classifier.confidence_threshold,
        }

    @app.post("/ask", response_model=AskResponse)
    async def ask(payload: AskRequest, request: Request):
        client_ip = request.client.host if request.client else "unknown"
        if not rate_limiter.allow(client_ip):
            raise HTTPException(status_code=429, detail="Rate limit exceeded. Please wait a minute.")

        question = payload.question.strip()
        if not question:
            raise HTTPException(status_code=400, detail="Question cannot be empty.")
        if len(question) > max_len:
            raise HTTPException(
                status_code=400,
                detail=f"Question is too long (max {max_len} characters).",
            )

        pipeline: UniAssistPipeline = request.app.state.pipeline
        history_payload = [m.model_dump() for m in payload.history[-10:]]
        result = pipeline.answer(question, history=history_payload)
        return AskResponse(
            answer=result.answer,
            route=result.route,
            raw_classifier_route=result.raw_classifier_route,
            confidence=result.confidence,
            probs=result.probs,
            escalated_by_threshold=result.escalated_by_threshold,
            safety_triggered=result.safety_triggered,
            safety_reasons=result.safety_reasons,
            universities=result.universities,
            sources=[SourceItem(**s) for s in result.sources],
            abstained=result.abstained,
            abstention_reason=result.abstention_reason,
            latency_ms=result.latency_ms,
            llm_calls=result.llm_calls,
            retrieval_steps=result.retrieval_steps,
            kb_ready=result.kb_ready,
            provider=result.provider,
            model=result.model,
            cached=result.cached,
        )

    return app


app = create_app()
