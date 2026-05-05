from __future__ import annotations

from pathlib import Path

from .schemas import Document
from .utils import stable_id


SUPPORTED_EXTENSIONS = {".txt", ".md", ".markdown", ".csv", ".json", ".jsonl"}


def load_documents(raw_dir: Path) -> list[Document]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    docs: list[Document] = []
    for path in sorted(raw_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore").strip()
        if not text:
            continue
        rel = path.relative_to(raw_dir).as_posix()
        docs.append(
            Document(
                doc_id=stable_id(rel, text[:500]),
                path=path,
                text=text,
                metadata={"source": rel, "extension": path.suffix.lower()},
            )
        )
    return docs

