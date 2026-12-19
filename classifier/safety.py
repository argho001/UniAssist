from __future__ import annotations

import re
from dataclasses import dataclass

# Canonical ID -> regex aliases (English, abbreviations, Bangla, Banglish)
UNIVERSITY_ALIASES: dict[str, list[str]] = {
    "NSU": [
        r"\bnsu\b",
        r"\bnorth\s+south(?:\s+university)?\b",
        r"নর্থ\s*সাউথ",
        r"\benesu\b",
        r"\bnorthsouth\b",
    ],
    "BRACU": [
        r"\bbracu\b",
        r"\bbrac\s*u\b",
        r"\bbrac\s+university\b",
        r"\bbrac\b",
        r"ব্র্যাক(?:\s*ইউনিভার্সিটি|\s*বিশ্ববিদ্যালয়)?",
        r"\bbrak\b",
    ],
    "AIUB": [
        r"\baiub\b",
        r"\bamerican\s+international\s+university\b",
        r"এআইইউবি",
        r"আমেরিকান\s+ইন্টারন্যাশনাল",
    ],
    "UIU": [
        r"\buiu\b",
        r"\bunited\s+international\s+university\b",
        r"ইউআইইউ",
        r"ইউনাইটেড\s+ইন্টারন্যাশনাল",
    ],
    "EWU": [
        r"\bewu\b",
        r"\beast\s+west(?:\s+university)?\b",
        r"ইস্ট\s*ওয়েস্ট",
        r"ইডব্লিউইউ",
    ],
    "IUB": [
        r"\biub\b",
        r"\bindependent\s+university\b",
        r"আইইউবি",
        r"ইন্ডিপেন্ডেন্ট\s+ইউনিভার্সিটি",
    ],
    "AUST": [
        r"\baust\b",
        r"\bahsanullah\b",
        r"আহসানউল্লাহ",
        r"এইউএসটি",
    ],
    "DIU": [
        r"\bdiu\b",
        r"\bdaffodil(?:\s+international\s+university)?\b",
        r"ড্যাফোডিল",
        r"ডিআইইউ",
    ],
    "ULAB": [
        r"\bulab\b",
        r"\buniversity\s+of\s+liberal\s+arts\b",
        r"ইউল্যাব",
    ],
    "SEU": [
        r"\bseu\b",
        r"\bsoutheast(?:\s+university)?\b",
        r"সাউথইস্ট",
    ],
    "UAP": [
        r"\buap\b",
        r"\buniversity\s+of\s+asia\s+pacific\b",
        r"এশিয়া\s+প্যাসিফিক",
    ],
    "BUBT": [
        r"\bbubt\b",
        r"বিইউবিটি",
    ],
    "GUB": [
        r"\bgub\b",
        r"\bgreen\s+university\b",
        r"গ্রিন\s+ইউনিভার্সিটি",
    ],
    "STAMFORD": [
        r"\bstamford(?:\s+university)?\b",
        r"স্ট্যামফোর্ড",
    ],
    "SUB": [
        r"\bsub\b",
        r"\bstate\s+university(?:\s+of\s+bangladesh)?\b",
        r"\bstate\s+uni\b",
        r"স্টেট\s+ইউনিভার্সিটি",
    ],
    "UITS": [
        r"\buits\b",
        r"\buniversity\s+of\s+information\s+technology\s+and\s+sciences\b",
        r"ইউআইটিএস",
    ],
    "UU": [
        r"\buu\b",
        r"\buttara(?:\s+university|\s+uni)?\b",
        r"উত্তরা\s+ইউনিভার্সিটি",
        r"উত্তরা\s+বিশ্ববিদ্যালয়",
    ],
}

_COMPILED_UNIS = {
    code: [re.compile(pat, re.IGNORECASE) for pat in patterns]
    for code, patterns in UNIVERSITY_ALIASES.items()
}

# Facts that can NEVER be answered by direct LLM (Route A)
_FACT_PATTERNS = [
    # Deadlines / dates
    r"\bdeadline\b", r"\blast\s+date\b", r"\badmission\s+date\b", r"\bexam\s+date\b",
    r"\bkobe\b", r"\bshesh\s+tarikh\b", r"\btarikh\b",
    r"ডেডলাইন", r"শেষ\s*তারিখ", r"তারিখ", r"কবে", r"আবেদনের\s*সময়",
    # Fees / costs / waivers
    r"\bfee\b", r"\bfees\b", r"\btuition\b", r"\bcost\b",
    r"\bwaiver\b", r"\bscholarship\b", r"\bform\s+price\b", r"\bkhoroch\b",
    r"\btaka\b", r"\bbdt\b", r"\bper\s+credit\b", r"\bcredit\s+fee\b", r"\bcredit\s+cost\b",
    r"\btotal\s+credits?\b", r"\bhow\s+many\s+credits?\b",
    r"ফি", r"টিউশন", r"খরচ", r"টাকা", r"ওয়েভার", r"বৃত্তি", r"স্কলারশিপ", r"ক্রেডিট",
    # Eligibility / requirements
    r"\beligib", r"\brequirement", r"\bminimum\b", r"\bcriteria\b",
    r"\bjoggota\b", r"\blagbe\b", r"\bapply\b", r"\badmission\s+form\b",
    r"যোগ্যতা", r"আবেদন", r"ভর্তি", r"লাগবে", r"শর্ত", r"ন্যূনতম",
]

# Multi-step / comparison / personal constraint triggers -> force Route C
_MULTI_STEP_PATTERNS = [
    r"\bcompare\b", r"\bcomparison\b", r"\bvs\.?\b", r"\bversus\b",
    r"\bbetter\b", r"\bparthokko\b", r"\bkon\s*ta\s*bhalo\b",
    r"\bkonta\s+bhalo\b", r"\bbest\s+university\b", r"\bwhich\s+university\b",
    r"তুলনা", r"পার্থক্য", r"কোনটি\s*ভালো", r"কোনটা\s*ভালো",
    # Personal constraints (GPA, budget, score)
    r"\bgpa\b", r"\bcgpa\b", r"\bbudget\b", r"\bmy\s+budget\b",
    r"\bamar\s+gpa\b", r"\bamar\s+budget\b", r"\bi\s+have\b.*\b(lakh|lac|gpa|ssc|hsc)\b",
    r"\bssc\b", r"\bhsc\b", r"\baffordable\b", r"\bunder\s+\d+",
    r"জিপিএ", r"বাজেট", r"আমার\s*জিপিএ", r"আমার\s*বাজেট", r"এসএসসি", r"এইচএসসি",
]

_COMPILED_FACTS = [re.compile(p, re.IGNORECASE) for p in _FACT_PATTERNS]
_COMPILED_MULTI = [re.compile(p, re.IGNORECASE) for p in _MULTI_STEP_PATTERNS]


@dataclass
class SafetyResult:
    route: str
    triggered: bool
    reasons: list[str]
    universities: list[str]


def detect_universities(question: str) -> list[str]:
    """Return canonical university codes detected in the question (preserving order of first match)."""
    hits: list[tuple[int, str]] = []
    for code, patterns in _COMPILED_UNIS.items():
        earliest: int | None = None
        for pat in patterns:
            m = pat.search(question)
            if m and (earliest is None or m.start() < earliest):
                earliest = m.start()
        if earliest is not None:
            hits.append((earliest, code))
    hits.sort(key=lambda x: x[0])
    return [code for _, code in hits]


def apply_safety_rule(question: str, predicted_route: str) -> SafetyResult:
    """Apply deterministic safety overrides after the classifier.

    - 2+ universities, compare/তুলনা, or personal constraint (GPA/budget/SSC/HSC) -> force C.
    - Single university named, or deadline/fee/eligibility asked -> never A (upgrade A -> B).
    """
    universities = detect_universities(question)
    has_fact_kw = any(p.search(question) for p in _COMPILED_FACTS)
    has_multi_kw = any(p.search(question) for p in _COMPILED_MULTI)

    route = predicted_route
    reasons: list[str] = []

    if len(universities) >= 2:
        if route != "C":
            route = "C"
            reasons.append(f"multiple_universities:{','.join(universities)}")
    elif has_multi_kw:
        if route != "C":
            route = "C"
            reasons.append("comparison_or_personal_constraint")

    if route == "A":
        if universities:
            route = "B"
            reasons.append(f"mentions_university:{','.join(universities)}")
        elif has_fact_kw:
            route = "B"
            reasons.append("asks_deadline_fee_or_eligibility")

    return SafetyResult(
        route=route,
        triggered=bool(reasons),
        reasons=reasons,
        universities=universities,
    )
