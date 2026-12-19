from __future__ import annotations

from .safety import apply_safety_rule, detect_universities


class AlwaysBRouter:
    """Baseline router that sends every query to single-step retrieval (Route B)."""

    name = "always_b"

    def route(self, question: str) -> str:
        return "B"


class KeywordRuleRouter:
    """Baseline heuristic router using only university detection and keyword rules."""

    name = "keyword_rule"

    def route(self, question: str) -> str:
        # Start from A and let safety rules upgrade to B or C when signals exist.
        result = apply_safety_rule(question, "A")
        if result.triggered:
            return result.route
        # Extra check: any mention of university in general -> B
        unis = detect_universities(question)
        return "B" if unis else "A"
