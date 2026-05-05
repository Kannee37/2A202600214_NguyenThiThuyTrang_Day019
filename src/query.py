from __future__ import annotations

from .config import Settings, settings
from .embeddings import build_embedder
from .graph_schema import RELATION_PRIORITY, relation_types_for_question
from .llm import build_llm
from .neo4j_store import Neo4jStore
from .utils import question_terms
from .vector_store import VectorStore


def format_flat_context(rows: list[dict]) -> str:
    return "\n\n".join(f"[{idx + 1}] source={row['metadata'].get('source')}\n{row['text']}" for idx, row in enumerate(rows))


def rank_graph_facts(question: str, graph: dict, limit: int) -> list[dict]:
    terms = question_terms(question)
    preferred_relations = set(relation_types_for_question(question))

    def score_fact(fact: dict) -> tuple[int, float]:
        text = " ".join(
            str(value)
            for value in (fact.get("source"), fact.get("target"), fact.get("type"), fact.get("evidence"), fact.get("chunk_source"))
            if value
        ).lower()
        overlap = sum(1 for term in terms if term in text)
        relation_bonus = RELATION_PRIORITY.get(fact.get("type", ""), 0)
        if fact.get("type") in preferred_relations:
            relation_bonus += 3
        confidence = float(fact.get("confidence") or 0.0)
        return overlap + relation_bonus, confidence

    ranked = sorted(graph.get("facts", []), key=score_fact, reverse=True)
    return ranked[:limit]


def rank_graph_paths(question: str, graph: dict, limit: int) -> list[dict]:
    terms = question_terms(question)
    preferred_relations = set(relation_types_for_question(question))

    def score_path(path: dict) -> tuple[int, int]:
        node_text = " ".join(path.get("nodes", [])).lower()
        relation_types = path.get("relation_types", [])
        overlap = sum(1 for term in terms if term in node_text)
        relation_hits = sum(RELATION_PRIORITY.get(relation_type, 0) for relation_type in relation_types)
        preferred_hits = sum(2 for relation_type in relation_types if relation_type in preferred_relations)
        return overlap + relation_hits + preferred_hits, -len(relation_types)

    ranked = sorted(graph.get("paths", []), key=score_path, reverse=True)
    return ranked[:limit]


def format_graph_context(seed_rows: list[dict], graph: dict, question: str) -> str:
    top_facts = rank_graph_facts(question, graph, limit=8)
    top_paths = rank_graph_paths(question, graph, limit=6)
    parts = [
        "# Vector seed chunks",
        format_flat_context(seed_rows),
        "# Relevant graph entities",
    ]
    parts.extend(f"- {entity['name']} ({entity.get('type')})" for entity in graph.get("entities", [])[:12])
    parts.append("# High-value graph facts")
    parts.extend(
        f"- {fact.get('source')} -[{fact.get('type')}]-> {fact.get('target')} | evidence: {fact.get('evidence')}"
        for fact in top_facts
    )
    parts.append("# Multi-hop paths")
    parts.extend(
        " -> ".join(
            f"{node} ({rel})" if idx < len(path.get("relation_types", [])) else node
            for idx, (node, rel) in enumerate(zip(path.get("nodes", []), path.get("relation_types", []) + [""]))
        )
        for path in top_paths
        if path.get("nodes")
    )
    parts.append("# Supporting graph chunks")
    used_chunks: set[str] = set()
    for idx, fact in enumerate(top_facts, start=1):
        chunk_id = fact.get("chunk_id")
        if chunk_id and chunk_id not in used_chunks:
            used_chunks.add(chunk_id)
            parts.append(f"[G{idx}] source={fact.get('chunk_source')}\n{fact.get('chunk_text')}")
    return "\n\n".join(part for part in parts if part)


class RAGPipeline:
    def __init__(self, config: Settings = settings):
        self.settings = config
        self.embedder = build_embedder(config)
        self.vector_store = VectorStore(config, self.embedder)
        self.llm = build_llm(config)
        self.graph = Neo4jStore(config)

    def flat_query(self, question: str) -> dict:
        rows = self.vector_store.search(question, self.settings.top_k)
        context = format_flat_context(rows)
        answer = self.llm.answer(question, context)
        return {"mode": "flat", "question": question, "answer": answer, "context": context, "chunks": rows}

    def graph_query(self, question: str) -> dict:
        seed_rows = self.vector_store.search(question, self.settings.top_k)
        chunk_ids = [row["chunk_id"] for row in seed_rows]
        graph_context = self.graph.context_from_seed_chunks(chunk_ids, self.settings.graph_hops, self.settings.graph_neighbor_limit)
        context = format_graph_context(seed_rows, graph_context, question)
        answer = self.llm.answer(question, context)
        return {
            "mode": "graph",
            "question": question,
            "answer": answer,
            "context": context,
            "chunks": seed_rows,
            "graph": graph_context,
        }
