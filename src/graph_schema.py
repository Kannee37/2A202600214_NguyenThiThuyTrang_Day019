from __future__ import annotations


ALLOWED_RELATION_TYPES = {
    "ACQUIRED",
    "ACQUIRED_BY",
    "ASSOCIATED_WITH",
    "BASED_IN",
    "DEVELOPED",
    "FOCUSES_ON",
    "FOUNDED_BY",
    "FORMERLY_WORKED_AT",
    "HEADQUARTERED_IN",
    "INVESTED_BY",
    "INVESTED_IN",
    "MERGED_WITH",
    "PARTNERED_WITH",
    "RELEASED",
    "SUBSIDIARY_OF",
}


RELATION_PRIORITY = {
    "FOUNDED_BY": 7,
    "FORMERLY_WORKED_AT": 7,
    "ACQUIRED_BY": 6,
    "ACQUIRED": 6,
    "MERGED_WITH": 6,
    "SUBSIDIARY_OF": 6,
    "INVESTED_BY": 5,
    "PARTNERED_WITH": 5,
    "HEADQUARTERED_IN": 5,
    "BASED_IN": 4,
    "DEVELOPED": 4,
    "RELEASED": 4,
    "FOCUSES_ON": 3,
    "INVESTED_IN": 3,
    "ASSOCIATED_WITH": 1,
}


RELATION_KEYWORDS = {
    "FOUNDED_BY": {"founder", "founders", "founded", "co-founded"},
    "FORMERLY_WORKED_AT": {"former", "worked at", "previously worked", "employee"},
    "ACQUIRED_BY": {"acquired by", "bought by"},
    "ACQUIRED": {"acquired", "bought", "purchase", "purchased"},
    "MERGED_WITH": {"merged", "merge"},
    "SUBSIDIARY_OF": {"subsidiary", "owned by"},
    "INVESTED_BY": {"investment", "invested", "stake", "funding"},
    "PARTNERED_WITH": {"partner", "partnership", "cloud", "tpu"},
    "HEADQUARTERED_IN": {"headquartered", "headquarters"},
    "BASED_IN": {"based"},
    "DEVELOPED": {"developed", "created", "built", "responsible for"},
    "RELEASED": {"released", "launched", "introduced", "unveiled"},
    "FOCUSES_ON": {"focuses", "focus", "safety"},
}


def normalize_relation_type(value: str | None) -> str:
    if not value:
        return "ASSOCIATED_WITH"
    relation_type = value.strip().upper().replace(" ", "_").replace("-", "_")
    relation_type = "_".join(part for part in relation_type.split("_") if part)
    if relation_type in {"RELATED", "RELATED_TO", "MENTIONED_WITH"}:
        return "ASSOCIATED_WITH"
    if relation_type not in ALLOWED_RELATION_TYPES:
        return "ASSOCIATED_WITH"
    return relation_type


def relation_types_for_question(question: str) -> list[str]:
    lowered = question.lower()
    matched = [
        relation_type
        for relation_type, keywords in RELATION_KEYWORDS.items()
        if any(keyword in lowered for keyword in keywords)
    ]
    if matched:
        return matched
    return ["FOUNDED_BY", "FORMERLY_WORKED_AT", "ACQUIRED_BY", "INVESTED_BY", "DEVELOPED", "RELEASED"]
