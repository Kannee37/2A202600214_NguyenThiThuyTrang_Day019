from __future__ import annotations

import json
import shutil

from rich.console import Console
from tqdm import tqdm

from .config import Settings, settings
from .embeddings import build_embedder
from .llm import build_llm, parse_extraction_json
from .loaders import load_documents
from .neo4j_store import Neo4jStore
from .schemas import Chunk, GraphExtraction
from .splitter import split_documents
from .vector_store import VectorStore


console = Console()


def cache_path_for_chunk(config: Settings, chunk: Chunk) -> str:
    return str(config.graph_cache_dir / f"{chunk.chunk_id}.json")


def extraction_to_json(extraction: GraphExtraction) -> str:
    return json.dumps(
        {
            "entities": [
                {"name": entity.name, "type": entity.type, "aliases": list(entity.aliases)}
                for entity in extraction.entities
            ],
            "relations": [
                {
                    "source": relation.source,
                    "target": relation.target,
                    "type": relation.type,
                    "evidence": relation.evidence,
                    "confidence": relation.confidence,
                }
                for relation in extraction.relations
            ],
        },
        ensure_ascii=False,
    )


def load_cached_extraction(config: Settings, chunk: Chunk) -> GraphExtraction | None:
    path = config.graph_cache_dir / f"{chunk.chunk_id}.json"
    if not path.exists():
        return None
    return parse_extraction_json(path.read_text(encoding="utf-8"))


def save_cached_extraction(config: Settings, chunk: Chunk, extraction: GraphExtraction) -> None:
    config.graph_cache_dir.mkdir(parents=True, exist_ok=True)
    path = config.graph_cache_dir / f"{chunk.chunk_id}.json"
    path.write_text(extraction_to_json(extraction), encoding="utf-8")


def run_index(config: Settings = settings, reset: bool = False) -> dict:
    docs = load_documents(config.raw_data_dir)
    chunks = split_documents(docs, config.chunk_size, config.chunk_overlap)

    embedder = build_embedder(config)
    vector_store = VectorStore(config, embedder)
    graph_store = Neo4jStore(config)
    llm = build_llm(config)

    try:
        graph_store.verify()
        graph_store.ensure_schema()
        if reset:
            console.print("[yellow]Resetting Neo4j graph and Chroma collection...[/yellow]")
            graph_store.reset()
            vector_store.reset()
            if config.graph_cache_dir.exists():
                shutil.rmtree(config.graph_cache_dir)
            graph_store.ensure_schema()

        console.print(f"Loaded {len(docs)} documents -> {len(chunks)} chunks")
        if not chunks:
            console.print("[yellow]No data found. Add files into data/raw/ and run index again.[/yellow]")
            return {"documents": 0, "chunks": 0, **graph_store.stats()}

        vector_store.upsert_chunks(chunks)
        graph_store.upsert_documents(docs, chunks)
        cached = 0
        pending = sum(1 for chunk in chunks if load_cached_extraction(config, chunk) is None)
        console.print(f"[cyan]Graph extraction pending:[/cyan] {pending}/{len(chunks)} chunks")
        progress = tqdm(chunks, desc="Extracting graph")
        for index, chunk in enumerate(progress, start=1):
            extraction = load_cached_extraction(config, chunk)
            if extraction is None:
                if index == 1 or index % 25 == 0:
                    progress.write(
                        f"Calling {config.llm_provider} for chunk {index}/{len(chunks)} "
                        f"from {chunk.metadata.get('source', chunk.doc_id)}"
                    )
                extraction = llm.extract_graph(chunk.text)
                save_cached_extraction(config, chunk, extraction)
            else:
                cached += 1
            graph_store.upsert_extraction(chunk, extraction)

        stats = graph_store.stats()
        if cached:
            console.print(f"[cyan]Reused cached graph extractions:[/cyan] {cached}/{len(chunks)} chunks")
        console.print(f"[green]Index complete:[/green] {stats}")
        return {"documents": len(docs), "chunks": len(chunks), **stats}
    finally:
        graph_store.close()
