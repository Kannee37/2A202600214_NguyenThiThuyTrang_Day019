from __future__ import annotations

from neo4j import GraphDatabase

from .config import Settings
from .graph_schema import ALLOWED_RELATION_TYPES
from .schemas import Chunk, Document, GraphExtraction, Relation
from .utils import slug, stable_id


class Neo4jStore:
    def __init__(self, settings: Settings):
        self.database = settings.neo4j_database
        self.driver = GraphDatabase.driver(settings.neo4j_uri, auth=(settings.neo4j_user, settings.neo4j_password))

    def close(self) -> None:
        self.driver.close()

    def verify(self) -> None:
        self.driver.verify_connectivity()

    def reset(self) -> None:
        with self.driver.session(database=self.database) as session:
            session.run("MATCH (n) DETACH DELETE n").consume()

    def ensure_schema(self) -> None:
        statements = [
            "CREATE CONSTRAINT document_id IF NOT EXISTS FOR (d:Document) REQUIRE d.id IS UNIQUE",
            "CREATE CONSTRAINT chunk_id IF NOT EXISTS FOR (c:Chunk) REQUIRE c.id IS UNIQUE",
            "CREATE CONSTRAINT entity_key IF NOT EXISTS FOR (e:Entity) REQUIRE e.key IS UNIQUE",
            "CREATE CONSTRAINT fact_id IF NOT EXISTS FOR (f:Fact) REQUIRE f.id IS UNIQUE",
            "CREATE INDEX entity_name IF NOT EXISTS FOR (e:Entity) ON (e.name)",
            "CREATE INDEX fact_type IF NOT EXISTS FOR (f:Fact) ON (f.type)",
        ]
        with self.driver.session(database=self.database) as session:
            for statement in statements:
                session.run(statement).consume()

    def upsert_documents(self, docs: list[Document], chunks: list[Chunk]) -> None:
        with self.driver.session(database=self.database) as session:
            for doc in docs:
                session.run(
                    """
                    MERGE (d:Document {id: $id})
                    SET d.source = $source, d.path = $path
                    """,
                    id=doc.doc_id,
                    source=doc.metadata.get("source"),
                    path=str(doc.path),
                ).consume()
            for chunk in chunks:
                session.run(
                    """
                    MATCH (d:Document {id: $doc_id})
                    MERGE (c:Chunk {id: $id})
                    SET c.text = $text, c.ordinal = $ordinal, c.source = $source
                    MERGE (d)-[:HAS_CHUNK]->(c)
                    """,
                    doc_id=chunk.doc_id,
                    id=chunk.chunk_id,
                    text=chunk.text,
                    ordinal=chunk.ordinal,
                    source=chunk.metadata.get("source"),
                ).consume()

    def upsert_extraction(self, chunk: Chunk, extraction: GraphExtraction) -> None:
        with self.driver.session(database=self.database) as session:
            for entity in extraction.entities:
                session.run(
                    """
                    MATCH (c:Chunk {id: $chunk_id})
                    MERGE (e:Entity {key: $key})
                    SET e.name = $name, e.type = $type, e.aliases = $aliases
                    MERGE (c)-[:MENTIONS]->(e)
                    """,
                    chunk_id=chunk.chunk_id,
                    key=slug(entity.name),
                    name=entity.name,
                    type=entity.type,
                    aliases=list(entity.aliases),
                ).consume()
            for relation in extraction.relations:
                self._upsert_relation(session, chunk, relation)

    def _upsert_relation(self, session, chunk: Chunk, relation: Relation) -> None:
        rel_id = stable_id(relation.source, relation.target, relation.type, relation.evidence)
        relation_label = relation.type if relation.type in ALLOWED_RELATION_TYPES else "ASSOCIATED_WITH"
        query = f"""
            MATCH (c:Chunk {{id: $chunk_id}})
            MERGE (s:Entity {{key: $source_key}})
            ON CREATE SET s.name = $source, s.type = 'Thing'
            MERGE (t:Entity {{key: $target_key}})
            ON CREATE SET t.name = $target, t.type = 'Thing'
            MERGE (s)-[r:{relation_label} {{id: $rel_id}}]->(t)
            SET r.confidence = $confidence, r.evidence = $evidence
            MERGE (f:Fact {{id: $rel_id}})
            SET f.type = $type, f.evidence = $evidence, f.confidence = $confidence
            MERGE (f)-[:FROM_ENTITY]->(s)
            MERGE (f)-[:TO_ENTITY]->(t)
            MERGE (c)-[:SUPPORTS]->(f)
        """
        session.run(
            query,
            chunk_id=chunk.chunk_id,
            source_key=slug(relation.source),
            target_key=slug(relation.target),
            source=relation.source,
            target=relation.target,
            rel_id=rel_id,
            type=relation.type,
            evidence=relation.evidence,
            confidence=relation.confidence,
        ).consume()

    def context_from_seed_chunks(self, chunk_ids: list[str], hops: int, neighbor_limit: int) -> dict:
        with self.driver.session(database=self.database) as session:
            seed_row = session.run(
                """
                MATCH (seed:Chunk)
                WHERE seed.id IN $chunk_ids
                OPTIONAL MATCH (seed)-[:MENTIONS]->(e:Entity)
                RETURN
                  [c IN collect(DISTINCT seed) | {id: c.id, text: c.text, source: c.source}] AS seeds,
                  [e IN collect(DISTINCT e) WHERE e IS NOT NULL | {name: e.name, type: e.type, key: e.key}] AS entities
                """,
                chunk_ids=chunk_ids,
            ).single()

            if not seed_row:
                return {"seeds": [], "entities": [], "paths": [], "facts": []}

            seeds = list(seed_row["seeds"] or [])
            seed_entities = list(seed_row["entities"] or [])
            if not seed_entities:
                return {"seeds": seeds, "entities": [], "paths": [], "facts": []}

            max_hops = max(1, min(hops, 4))
            visited_keys = {entity["key"] for entity in seed_entities if entity.get("key")}
            frontier_keys = set(visited_keys)
            collected_entities = {entity["key"]: entity for entity in seed_entities if entity.get("key")}
            fact_map: dict[str, dict] = {}
            path_map: dict[tuple[str, str, str], dict] = {}

            for _ in range(max_hops):
                if not frontier_keys or len(fact_map) >= neighbor_limit:
                    break
                fact_rows = session.run(
                    """
                    MATCH (support:Chunk)-[:SUPPORTS]->(fact:Fact)-[:FROM_ENTITY]->(source:Entity)
                    MATCH (fact)-[:TO_ENTITY]->(target:Entity)
                    WHERE source.key IN $entity_keys OR target.key IN $entity_keys
                    RETURN
                      fact.id AS fact_id,
                      fact.type AS type,
                      fact.evidence AS evidence,
                      fact.confidence AS confidence,
                      source.name AS source_name,
                      source.key AS source_key,
                      source.type AS source_type,
                      target.name AS target_name,
                      target.key AS target_key,
                      target.type AS target_type,
                      support.id AS chunk_id,
                      support.source AS chunk_source,
                      support.text AS chunk_text
                    ORDER BY fact.confidence DESC
                    LIMIT $neighbor_limit
                    """,
                    entity_keys=list(frontier_keys),
                    neighbor_limit=neighbor_limit * 3,
                )

                next_frontier: set[str] = set()
                for row in fact_rows:
                    fact_id = row["fact_id"]
                    if not fact_id:
                        continue
                    fact_map.setdefault(
                        fact_id,
                        {
                            "chunk_id": row["chunk_id"],
                            "source": row["source_name"],
                            "target": row["target_name"],
                            "type": row["type"],
                            "evidence": row["evidence"],
                            "confidence": row["confidence"],
                            "chunk_source": row["chunk_source"],
                            "chunk_text": row["chunk_text"],
                        },
                    )

                    source_key = row["source_key"]
                    target_key = row["target_key"]
                    if source_key:
                        collected_entities.setdefault(
                            source_key,
                            {"name": row["source_name"], "type": row["source_type"], "key": source_key},
                        )
                    if target_key:
                        collected_entities.setdefault(
                            target_key,
                            {"name": row["target_name"], "type": row["target_type"], "key": target_key},
                        )

                    path_key = (row["source_name"], row["type"], row["target_name"])
                    path_map.setdefault(
                        path_key,
                        {
                            "nodes": [row["source_name"], row["target_name"]],
                            "relation_types": [row["type"]],
                        },
                    )

                    for key in (source_key, target_key):
                        if key and key not in visited_keys:
                            visited_keys.add(key)
                            next_frontier.add(key)
                frontier_keys = next_frontier

            return {
                "seeds": seeds,
                "entities": list(collected_entities.values())[:neighbor_limit],
                "paths": list(path_map.values())[:neighbor_limit],
                "facts": list(fact_map.values())[:neighbor_limit],
            }

    def stats(self) -> dict[str, int]:
        with self.driver.session(database=self.database) as session:
            row = session.run(
                """
                RETURN
                  count { MATCH (:Document) } AS documents,
                  count { MATCH (:Chunk) } AS chunks,
                  count { MATCH (:Entity) } AS entities,
                  count { MATCH (:Fact) } AS relations,
                  count { MATCH (:Fact) } AS facts
                """
            ).single()
        return dict(row) if row else {}
