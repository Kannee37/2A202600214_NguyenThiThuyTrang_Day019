from __future__ import annotations

import json
from pathlib import Path

from rich.console import Console
from rich.table import Table

from .config import Settings, settings
from .query import RAGPipeline
from .utils import Timer, read_jsonl


console = Console()


def simple_score(answer: str, expected: str, expected_entities: list[str] | None = None) -> float:
    expected_terms = {term.lower() for term in expected.split() if len(term) > 3}
    answer_lower = answer.lower()
    entity_terms = {entity.lower() for entity in (expected_entities or []) if entity}
    if not expected_terms and not entity_terms:
        return 0.0
    answer_hits = sum(1 for term in expected_terms if term in answer_lower)
    entity_hits = sum(1 for entity in entity_terms if entity in answer_lower)
    total_weight = len(expected_terms) + len(entity_terms)
    return (answer_hits + entity_hits) / max(1, total_weight)


def approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def estimate_cost(config: Settings, prompt: str, answer: str) -> float:
    input_tokens = approx_tokens(prompt)
    output_tokens = approx_tokens(answer)
    return (input_tokens / 1_000_000 * config.input_cost_per_1m_tokens) + (
        output_tokens / 1_000_000 * config.output_cost_per_1m_tokens
    )


def run_benchmark(config: Settings = settings, output_path: Path = Path("reports/benchmark.jsonl")) -> list[dict]:
    questions = read_jsonl(config.benchmark_path)
    if not questions:
        console.print(f"[yellow]No benchmark questions found at {config.benchmark_path}[/yellow]")
        return []

    pipeline = RAGPipeline(config)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    with output_path.open("w", encoding="utf-8") as handle:
        for item in questions:
            question = item["question"]
            expected = item.get("answer", "")
            expected_entities = item.get("expected_entities", [])
            with Timer() as flat_timer:
                flat = pipeline.flat_query(question)
            with Timer() as graph_timer:
                graph = pipeline.graph_query(question)
            row = {
                "question": question,
                "expected": expected,
                "flat_answer": flat["answer"],
                "graph_answer": graph["answer"],
                "flat_score": simple_score(flat["answer"], expected, expected_entities),
                "graph_score": simple_score(graph["answer"], expected, expected_entities),
                "flat_latency_sec": flat_timer.elapsed,
                "graph_latency_sec": graph_timer.elapsed,
                "flat_context_tokens": approx_tokens(flat["context"]),
                "graph_context_tokens": approx_tokens(graph["context"]),
                "flat_estimated_cost_usd": estimate_cost(config, flat["context"], flat["answer"]),
                "graph_estimated_cost_usd": estimate_cost(config, graph["context"], graph["answer"]),
                "flat_context_chunks": len(flat["chunks"]),
                "graph_paths": len(graph["graph"].get("paths", [])),
                "tags": item.get("tags", []),
            }
            row["flat_failed_graph_passed"] = row["flat_score"] < 0.5 and row["graph_score"] >= 0.7
            rows.append(row)
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    show_benchmark_table(rows)
    write_markdown_report(rows, output_path.with_suffix(".md"))
    return rows


def show_benchmark_table(rows: list[dict]) -> None:
    table = Table(title="FlatRAG vs GraphRAG Benchmark")
    table.add_column("Metric")
    table.add_column("FlatRAG")
    table.add_column("GraphRAG")
    flat_score = sum(row["flat_score"] for row in rows) / len(rows)
    graph_score = sum(row["graph_score"] for row in rows) / len(rows)
    flat_latency = sum(row["flat_latency_sec"] for row in rows) / len(rows)
    graph_latency = sum(row["graph_latency_sec"] for row in rows) / len(rows)
    flat_cost = sum(row["flat_estimated_cost_usd"] for row in rows)
    graph_cost = sum(row["graph_estimated_cost_usd"] for row in rows)
    wins = sum(1 for row in rows if row["flat_failed_graph_passed"])
    table.add_row("Answer score", f"{flat_score:.2%}", f"{graph_score:.2%}")
    table.add_row("Avg latency", f"{flat_latency:.2f}s", f"{graph_latency:.2f}s")
    table.add_row("Estimated cost", f"${flat_cost:.6f}", f"${graph_cost:.6f}")
    table.add_row("Delta", "-", f"{graph_score - flat_score:+.2%}")
    table.add_row("Flat fail / Graph pass", "-", str(wins))
    console.print(table)


def write_markdown_report(rows: list[dict], path: Path) -> None:
    flat_score = sum(row["flat_score"] for row in rows) / len(rows)
    graph_score = sum(row["graph_score"] for row in rows) / len(rows)
    flat_latency = sum(row["flat_latency_sec"] for row in rows) / len(rows)
    graph_latency = sum(row["graph_latency_sec"] for row in rows) / len(rows)
    flat_cost = sum(row["flat_estimated_cost_usd"] for row in rows)
    graph_cost = sum(row["graph_estimated_cost_usd"] for row in rows)
    cases = [row for row in rows if row["flat_failed_graph_passed"]]

    lines = [
        "# GraphRAG Benchmark Report",
        "",
        "| Metric | FlatRAG | GraphRAG |",
        "|---|---:|---:|",
        f"| Average answer score | {flat_score:.2%} | {graph_score:.2%} |",
        f"| Average latency | {flat_latency:.2f}s | {graph_latency:.2f}s |",
        f"| Estimated total cost | ${flat_cost:.6f} | ${graph_cost:.6f} |",
        f"| Accuracy delta | - | {graph_score - flat_score:+.2%} |",
        "",
        "## FlatRAG Failures Recovered By GraphRAG",
        "",
    ]
    if not cases:
        lines.append("No recovered cases met the current score thresholds.")
    for row in cases:
        lines.extend(
            [
                f"### {row['question']}",
                "",
                f"- Expected: {row['expected']}",
                f"- FlatRAG score: {row['flat_score']:.2%}",
                f"- GraphRAG score: {row['graph_score']:.2%}",
                f"- Graph paths: {row['graph_paths']}",
                "",
                "**FlatRAG answer**",
                "",
                row["flat_answer"],
                "",
                "**GraphRAG answer**",
                "",
                row["graph_answer"],
                "",
            ]
        )
    path.write_text("\n".join(lines), encoding="utf-8")
    console.print(f"[green]Markdown report:[/green] {path}")
