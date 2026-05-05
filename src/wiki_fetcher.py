from __future__ import annotations

from pathlib import Path
from urllib.parse import quote

import requests
from rich.console import Console

from .config import settings
from .utils import slug


console = Console()


AI_COMPANY_TITLES = [
    "OpenAI",
    "Google DeepMind",
    "Anthropic",
    "Cohere",
    "Mistral AI",
    "Hugging Face",
    "Scale AI",
    "xAI (company)",
    "Perplexity AI",
    "Stability AI",
]


def fetch_wikipedia_extract(title: str, language: str = "en") -> dict:
    endpoint = f"https://{language}.wikipedia.org/w/api.php"
    response = requests.get(
        endpoint,
        params={
            "action": "query",
            "format": "json",
            "formatversion": "2",
            "prop": "extracts|info",
            "explaintext": "1",
            "redirects": "1",
            "inprop": "url",
            "titles": title,
        },
        headers={
            "User-Agent": "day019-graphrag/1.0 (educational GraphRAG project)",
        },
        timeout=30,
    )
    response.raise_for_status()
    pages = response.json().get("query", {}).get("pages", [])
    if not pages or pages[0].get("missing"):
        raise ValueError(f"Wikipedia page not found: {title}")
    page = pages[0]
    return {
        "title": page.get("title", title),
        "url": page.get("fullurl") or f"https://{language}.wikipedia.org/wiki/{quote(title.replace(' ', '_'))}",
        "extract": page.get("extract", "").strip(),
    }


def write_article(article: dict, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    title = article["title"]
    path = output_dir / f"{slug(title)}.md"
    body = [
        f"# {title}",
        "",
        f"Source: {article['url']}",
        "",
        article["extract"],
        "",
    ]
    path.write_text("\n".join(body), encoding="utf-8")
    return path


def fetch_ai_company_articles(output_dir: Path | None = None, language: str = "en") -> list[Path]:
    target_dir = output_dir or settings.raw_data_dir / "wikipedia_ai_companies"
    written: list[Path] = []
    for title in AI_COMPANY_TITLES:
        article = fetch_wikipedia_extract(title, language=language)
        if not article["extract"]:
            console.print(f"[yellow]Skipping empty page:[/yellow] {title}")
            continue
        path = write_article(article, target_dir)
        console.print(f"[green]Fetched[/green] {article['title']} -> {path}")
        written.append(path)
    console.print(f"[green]Done:[/green] fetched {len(written)} Wikipedia articles into {target_dir}")
    return written
