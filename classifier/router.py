from __future__ import annotations

from dataclasses import dataclass, field

from .model import FlanT5Classifier


@dataclass
class RouteDecision:
    route: str
    raw_classifier_route: str
    confidence: float
    probs: dict[str, float]
    escalated_by_threshold: bool
    safety_triggered: bool = False
    safety_reasons: list[str] = field(default_factory=list)
    universities: list[str] = field(default_factory=list)


class Router:
    """Pure Adaptive-RAG router (Jeong et al., NAACL 2024): FLAN-T5-small classifier only."""

    def __init__(self, classifier: FlanT5Classifier) -> None:
        self.classifier = classifier

    def route(self, question: str) -> RouteDecision:
        pred = self.classifier.predict(question)
        return RouteDecision(
            route=pred.label,
            raw_classifier_route=pred.raw_label,
            confidence=pred.confidence,
            probs=pred.probs,
            escalated_by_threshold=pred.escalated_by_threshold,
            safety_triggered=False,
            safety_reasons=[],
            universities=[],
        )
