from __future__ import annotations

import json
import re

from .config import Settings
from .graph_schema import ALLOWED_RELATION_TYPES, normalize_relation_type
from .schemas import Entity, GraphExtraction, Relation
from .utils import normalize_name


RELATION_TYPES_TEXT = ", ".join(sorted(ALLOWED_RELATION_TYPES))
GRAPH_SCHEMA_JSON = (
    '{"entities":[{"name":"...","type":"Person|Org|Product|Place|Topic|Thing","aliases":[]}],'
    '"relations":[{"source":"...","target":"...","type":"FOUNDED_BY","evidence":"short quote","confidence":0.0}]}'
)


class LLMClient:
    def answer(self, question: str, context: str) -> str:
        raise NotImplementedError

    def extract_graph(self, text: str) -> GraphExtraction:
        raise NotImplementedError


class OpenAILLM(LLMClient):
    def __init__(self, settings: Settings):
        from openai import OpenAI

        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required for OpenAI LLM calls.")
        self.client = OpenAI(api_key=settings.openai_api_key)
        self.model = settings.openai_model

    def answer(self, question: str, context: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Answer using only the provided context. Prefer the shortest evidence-backed answer. "
                        "Mention named entities explicitly when possible. If evidence is missing, say so briefly."
                    ),
                },
                {"role": "user", "content": f"Question:\n{question}\n\nContext:\n{context}"},
            ],
            temperature=0.1,
        )
        return response.choices[0].message.content or ""

    def extract_graph(self, text: str) -> GraphExtraction:
        response = self.client.chat.completions.create(
            model=self.model,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Extract a compact knowledge graph from Vietnamese or English text. "
                        f"Use only these relation types: {RELATION_TYPES_TEXT}. "
                        "Prefer specific relation types over generic ones. Return valid JSON only."
                    ),
                },
                {"role": "user", "content": f"Schema: {GRAPH_SCHEMA_JSON}\n\nText:\n{text[:7000]}"},
            ],
            temperature=0.0,
        )
        return parse_extraction_json(response.choices[0].message.content or "{}")


class GeminiLLM(LLMClient):
    def __init__(self, settings: Settings):
        from google.genai import types

        from .gemini_failover import GeminiFailover

        if not settings.gemini_keys:
            raise ValueError("GEMINI_API_KEYS or GEMINI_API_KEY is required when LLM_PROVIDER=gemini.")
        self.gemini = GeminiFailover(settings.gemini_keys)
        self.model = settings.gemini_model
        self.types = types

    def answer(self, question: str, context: str) -> str:
        response = self.gemini.call(
            lambda client: client.models.generate_content(
                model=self.model,
                contents=f"Question:\n{question}\n\nContext:\n{context}",
                config=self.types.GenerateContentConfig(
                    system_instruction=(
                        "Answer using only the provided context. Prefer the shortest evidence-backed answer. "
                        "Mention named entities explicitly when possible. If evidence is missing, say so briefly."
                    ),
                    temperature=0.1,
                ),
            )
        )
        return response.text or ""

    def extract_graph(self, text: str) -> GraphExtraction:
        response = self.gemini.call(
            lambda client: client.models.generate_content(
                model=self.model,
                contents=f"Schema: {GRAPH_SCHEMA_JSON}\n\nText:\n{text[:7000]}",
                config=self.types.GenerateContentConfig(
                    system_instruction=(
                        "Extract a compact knowledge graph from Vietnamese or English text. "
                        f"Use only these relation types: {RELATION_TYPES_TEXT}. "
                        "Prefer specific relation types over generic ones. Return valid JSON only."
                    ),
                    response_mime_type="application/json",
                    temperature=0.0,
                ),
            )
        )
        return parse_extraction_json(response.text or "{}")


class HeuristicLLM(LLMClient):
    """Offline fallback so the pipeline can be smoke-tested before adding API keys."""

    def answer(self, question: str, context: str) -> str:
        question_words = {word for word in re.findall(r"[a-zA-Z0-9]{4,}", question.lower())}
        lines = [line.strip() for line in context.splitlines() if line.strip()]
        scored = sorted(
            lines,
            key=lambda line: sum(1 for word in question_words if word in line.lower()),
            reverse=True,
        )
        preview = " ".join(scored[:6] if scored else lines[:6])
        return f"Evidence-based draft: {preview[:900]}"

    def extract_graph(self, text: str) -> GraphExtraction:
        return heuristic_extraction(text)


def heuristic_extraction(text: str) -> GraphExtraction:
    clean_text = normalize_name(text)
    entity_map: dict[str, Entity] = {}
    relation_map: dict[tuple[str, str, str], Relation] = {}

    def add_entity(name: str, entity_type: str = "Thing") -> str:
        normalized = normalize_name(name)
        if len(normalized) < 2:
            return normalized
        key = normalized.lower()
        current = entity_map.get(key)
        if current is None or (current.type == "Thing" and entity_type != "Thing"):
            entity_map[key] = Entity(name=normalized, type=entity_type)
        return normalized

    def add_relation(source: str, target: str, relation_type: str, evidence: str, confidence: float = 0.8) -> None:
        source_name = add_entity(source)
        target_name = add_entity(target)
        if not source_name or not target_name:
            return
        relation = Relation(
            source=source_name,
            target=target_name,
            type=normalize_relation_type(relation_type),
            evidence=normalize_name(evidence[:240]),
            confidence=confidence,
        )
        relation_map[(relation.source.lower(), relation.target.lower(), relation.type)] = relation

    title_match = re.search(r"^#\s+(.+)$", clean_text, re.MULTILINE)
    company = add_entity(title_match.group(1).replace("(company)", "").strip(), "Org") if title_match else ""

    for match in re.finditer(r"headquartered in ([A-Z][A-Za-z\s\-]+)", clean_text):
        add_relation(company, match.group(1), "HEADQUARTERED_IN", match.group(0), 0.9)
        add_entity(match.group(1), "Place")
    for match in re.finditer(r"based in ([A-Z][A-Za-z\s\-]+)", clean_text):
        add_relation(company, match.group(1), "BASED_IN", match.group(0), 0.75)
        add_entity(match.group(1), "Place")

    founded_match = re.search(r"founded(?: in \d{4})?(?: .*?)? by ([^.]+)", clean_text, re.IGNORECASE)
    if company and founded_match:
        founders = re.split(r",| and ", founded_match.group(1))
        for founder in founders:
            founder = normalize_name(founder)
            if founder and founder[0].isupper() and len(founder.split()) <= 4:
                add_relation(company, founder, "FOUNDED_BY", founded_match.group(0), 0.92)
                add_entity(founder, "Person")

    if "former openai employees" in clean_text.lower() or "former members of openai" in clean_text.lower():
        for founder in ("Dario Amodei", "Daniela Amodei"):
            if founder in clean_text:
                add_relation(founder, "OpenAI", "FORMERLY_WORKED_AT", f"{founder} is described as former OpenAI staff", 0.88)
                add_entity(founder, "Person")
                add_entity("OpenAI", "Org")

    founder_backgrounds = [
        ("Arthur Mensch", "Google DeepMind"),
        ("Guillaume Lample", "Meta Platforms"),
        ("Timothee Lacroix", "Meta Platforms"),
        ("Igor Babuschkin", "Google DeepMind"),
    ]
    lowered = clean_text.lower()
    for person, employer in founder_backgrounds:
        if person.lower() in lowered and employer.lower() in lowered:
            add_relation(person, employer, "FORMERLY_WORKED_AT", f"{person} is associated with former work at {employer}", 0.82)
            add_entity(person, "Person")
            add_entity(employer, "Org")

    if company and re.search(r"acquired by ([A-Z][A-Za-z0-9\s\.]+)", clean_text, re.IGNORECASE):
        target = re.search(r"acquired by ([A-Z][A-Za-z0-9\s\.]+)", clean_text, re.IGNORECASE).group(1).strip()
        add_relation(company, target, "ACQUIRED_BY", f"{company} was acquired by {target}", 0.9)
        add_entity(target, "Org")

    if company and re.search(r"merged with ([A-Z][A-Za-z0-9'\s\.]+)", clean_text, re.IGNORECASE):
        target = re.search(r"merged with ([A-Z][A-Za-z0-9'\s\.]+)", clean_text, re.IGNORECASE).group(1).strip()
        add_relation(company, target, "MERGED_WITH", f"{company} merged with {target}", 0.86)
        add_entity(target, "Org")

    if company and "wholly owned subsidiary of spacex" in lowered:
        add_relation(company, "SpaceX", "SUBSIDIARY_OF", f"{company} is a wholly owned subsidiary of SpaceX", 0.95)
        add_entity("SpaceX", "Org")

    if company and "focuses on ai safety" in lowered:
        add_relation(company, "AI safety", "FOCUSES_ON", f"{company} focuses on AI safety", 0.9)
        add_entity("AI safety", "Topic")

    product_patterns = {
        "ChatGPT": ("RELEASED", "Product"),
        "Claude": ("DEVELOPED", "Product"),
        "AlphaGo": ("DEVELOPED", "Product"),
        "AlphaFold": ("DEVELOPED", "Product"),
        "Gemini": ("DEVELOPED", "Product"),
        "Le Chat": ("RELEASED", "Product"),
        "Grok": ("RELEASED", "Product"),
        "GPT": ("DEVELOPED", "Product"),
        "DALL-E": ("DEVELOPED", "Product"),
        "Sora": ("DEVELOPED", "Product"),
        "X Corp.": ("ACQUIRED", "Org"),
        "X": ("ACQUIRED", "Org"),
    }
    for product, (relation_type, entity_type) in product_patterns.items():
        if product.lower() in lowered and company:
            add_relation(company, product, relation_type, f"{company} is connected with {product} in the article.", 0.76)
            add_entity(product, entity_type)

    investor_patterns = {
        "Microsoft": "INVESTED_BY",
        "Google": "PARTNERED_WITH",
        "Amazon": "INVESTED_BY",
        "AWS": "PARTNERED_WITH",
        "Amazon Web Services": "PARTNERED_WITH",
        "SpaceX": "INVESTED_BY",
    }
    for investor, relation_type in investor_patterns.items():
        if investor.lower() in lowered and company:
            add_relation(company, investor, relation_type, f"{investor} is linked to {company} in funding or infrastructure context.", 0.7)
            add_entity(investor, "Org")

    if not relation_map:
        candidates = re.findall(r"\b[A-Z][A-Za-z0-9]*(?:\s+[A-Z][A-Za-z0-9]*){0,4}\b", clean_text)
        deduped: list[str] = []
        for candidate in candidates[:20]:
            name = add_entity(candidate, "Thing")
            if name and name not in deduped:
                deduped.append(name)
        for idx in range(max(0, len(deduped) - 1)):
            add_relation(deduped[idx], deduped[idx + 1], "ASSOCIATED_WITH", clean_text[:180], 0.35)

    return GraphExtraction(entities=list(entity_map.values())[:60], relations=list(relation_map.values())[:80])


def parse_extraction_json(raw: str) -> GraphExtraction:
    data = json.loads(raw)
    entities = [
        Entity(
            name=normalize_name(item["name"]),
            type=normalize_name(item.get("type") or "Thing"),
            aliases=tuple(normalize_name(alias) for alias in item.get("aliases", []) if alias),
        )
        for item in data.get("entities", [])
        if item.get("name")
    ]
    relations = [
        Relation(
            source=normalize_name(item["source"]),
            target=normalize_name(item["target"]),
            type=normalize_relation_type(item.get("type") or "ASSOCIATED_WITH"),
            evidence=normalize_name(item.get("evidence") or ""),
            confidence=float(item.get("confidence") or 0.7),
        )
        for item in data.get("relations", [])
        if item.get("source") and item.get("target")
    ]
    return GraphExtraction(entities=entities, relations=relations)


def build_llm(settings: Settings) -> LLMClient:
    provider = settings.llm_provider.lower()
    if provider == "gemini":
        return GeminiLLM(settings)
    if provider == "openai":
        return OpenAILLM(settings)
    if provider == "heuristic":
        return HeuristicLLM()
    raise ValueError("LLM_PROVIDER must be one of: gemini, openai, heuristic.")
