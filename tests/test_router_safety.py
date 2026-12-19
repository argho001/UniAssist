from __future__ import annotations

from classifier import AlwaysBRouter, KeywordRuleRouter, apply_safety_rule, detect_universities


def test_detect_universities_multilingual():
    assert detect_universities("What is NSU CSE fee?") == ["NSU"]
    assert detect_universities("ব্র্যাক ইউনিভার্সিটির টিউশন ফি কত?") == ["BRACU"]
    assert detect_universities("UIU ar EWU er moddhe konta bhalo?") == ["UIU", "EWU"]
    assert detect_universities("Compare North South University and American International University") == [
        "NSU",
        "AIUB",
    ]


def test_safety_rule_never_allows_route_a_for_university_or_facts():
    for q in [
        "NSU admission fee?",
        "What is the last date to apply?",
        "BRACU deadline kobe?",
        "টিউশন ফি এবং স্কলারশিপ কত?",
        "AIUB eligibility criteria",
    ]:
        res = apply_safety_rule(q, "A")
        assert res.route != "A", f"Expected non-A for {q!r}, got {res}"
        assert res.triggered


def test_safety_rule_forces_route_c_for_compare_and_constraints():
    for q in [
        "Compare NSU and BRACU for CSE",
        "তুলনা করো UIU এবং EWU",
        "Which university is best for my GPA 4.5 and budget 8 lakh?",
        "BRACU vs AIUB tuition fee",
    ]:
        res = apply_safety_rule(q, "B")
        assert res.route == "C", f"Expected C for {q!r}, got {res}"
        assert res.triggered


def test_general_question_stays_route_a():
    res = apply_safety_rule("What is the difference between semester and trimester?", "A")
    assert res.route == "A"
    assert not res.triggered


def test_baselines():
    always_b = AlwaysBRouter()
    assert always_b.route("hello") == "B"

    kw = KeywordRuleRouter()
    assert kw.route("What is a credit hour?") == "A"
    assert kw.route("NSU tuition fee?") == "B"
    assert kw.route("Compare UIU and EWU") == "C"
