from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console

from .config import settings


app = typer.Typer(help="Neo4j Knowledge Graph + GraphRAG pipeline")
console = Console()


@app.command()
def doctor() -> None:
    """Check Neo4j connection and configured paths."""
    from neo4j.exceptions import ServiceUnavailable

    from .neo4j_store import Neo4jStore

    graph = Neo4jStore(settings)
    try:
        graph.verify()
        graph.ensure_schema()
        console.print("[green]Neo4j connection OK[/green]")
        console.print(graph.stats())
    except ServiceUnavailable as exc:
        console.print("[red]Neo4j connection failed.[/red]")
        console.print(f"URI: {settings.neo4j_uri}")
        console.print("Start Neo4j or update NEO4J_URI/NEO4J_PASSWORD in .env.")
        raise typer.Exit(code=1) from exc
    finally:
        graph.close()


@app.command()
def index(reset: bool = typer.Option(False, help="Clear Neo4j and Chroma before indexing.")) -> None:
    """Build Chroma vectors and Neo4j knowledge graph from data/raw."""
    from .indexer import run_index

    run_index(settings, reset=reset)


@app.command("fetch-wikipedia-ai-companies")
def fetch_wikipedia_ai_companies(
    language: str = typer.Option("en", help="Wikipedia language code."),
    index_after: bool = typer.Option(False, help="Run indexing after fetching articles."),
    reset: bool = typer.Option(False, help="When indexing after fetch, clear Neo4j and Chroma first."),
) -> None:
    """Fetch 10 Wikipedia articles about AI companies into data/raw."""
    from .wiki_fetcher import fetch_ai_company_articles

    fetch_ai_company_articles(language=language)
    if index_after:
        from .indexer import run_index

        run_index(settings, reset=reset)


@app.command("query-flat")
def query_flat(question: str) -> None:
    """Run baseline FlatRAG using vector search only."""
    from .query import RAGPipeline

    result = RAGPipeline(settings).flat_query(question)
    console.print(result["answer"])


@app.command("query-graph")
def query_graph(question: str) -> None:
    """Run GraphRAG using vector seeds plus Neo4j multi-hop expansion."""
    from .query import RAGPipeline

    result = RAGPipeline(settings).graph_query(question)
    console.print(result["answer"])


@app.command()
def benchmark(output: Path = Path("reports/benchmark.jsonl")) -> None:
    """Compare FlatRAG and GraphRAG on data/benchmarks/questions.jsonl."""
    from .benchmark import run_benchmark

    run_benchmark(settings, output)


if __name__ == "__main__":
    app()
