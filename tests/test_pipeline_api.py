from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from classifier import RouteDecision
from llm import LLMResponse
from llm.pipeline import UniAssistPipeline
from vector_db import PendingKBRetriever
from web_app.app import create_app


class FakeRouter:
    def __init__(self, decision: RouteDecision) -> None:
        self._decision = decision

    def route(self, question: str) -> RouteDecision:
        return self._decision


class FakeLLM:
    def __init__(self, text: str = "General answer.") -> None:
        self.text = text
        self.provider = "gemini"
        self.groq_model = "qwen/qwen3.8-27b"
        self.gemini_model = "gemini-3.5-flash-lite"
        self.fallback_provider = "groq"
        self.calls = 0

    def has_any_key(self) -> bool:
        return True

    def generate(self, messages):
        self.calls += 1
        return LLMResponse(text=self.text, provider="gemini", model=self.gemini_model, cached=False)


def _decision(route: str) -> RouteDecision:
    return RouteDecision(
        route=route,
        raw_classifier_route=route,
        confidence=0.92,
        probs={
            "A": 0.92 if route == "A" else 0.04,
            "B": 0.92 if route == "B" else 0.04,
            "C": 0.92 if route == "C" else 0.04,
        },
        escalated_by_threshold=False,
        safety_triggered=False,
        safety_reasons=[],
        universities=[],
    )


def test_route_b_abstains_when_kb_not_connected():
    llm = FakeLLM()
    pipe = UniAssistPipeline(
        router=FakeRouter(_decision("B")),
        retriever=PendingKBRetriever(),
        llm=llm,
    )
    out = pipe.answer("NSU tuition fee per credit?")
    assert out.abstained is True
    assert out.abstention_reason == "kb_not_connected"
    assert out.kb_ready is False
    assert llm.calls == 0


def test_route_a_calls_llm_directly():
    llm = FakeLLM()
    pipe = UniAssistPipeline(
        router=FakeRouter(_decision("A")),
        retriever=PendingKBRetriever(),
        llm=llm,
    )
    out = pipe.answer("What is a credit hour?")
    assert out.abstained is False
    assert out.route == "A"
    assert out.llm_calls == 1


def test_api_health_and_ask_endpoints():
    class DummyCls:
        confidence_threshold = 0.6

    router = FakeRouter(_decision("B"))
    router.classifier = DummyCls()
    pipe = UniAssistPipeline(
        router=router,
        retriever=PendingKBRetriever(),
        llm=FakeLLM(),
    )
    app = create_app(pipeline_override=pipe)
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"
        assert h.json()["kb_ready"] is False

        r = client.post("/ask", json={"question": "BRACU tuition fee?"})
        assert r.status_code == 200
        body = r.json()
        assert body["route"] == "B"
        assert body["abstained"] is True
        assert body["abstention_reason"] == "kb_not_connected"
