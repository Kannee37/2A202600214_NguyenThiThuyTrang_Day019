from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any


def stable_id(*parts: str, length: int = 16) -> str:
    raw = "::".join(parts).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:length]


def normalize_name(value: str) -> str:
    value = re.sub(r"\s+", " ", value.strip())
    return value


def slug(value: str) -> str:
    value = normalize_name(value).lower()
    value = re.sub(r"[^a-z0-9A-Z\u00C0-\u1EF9]+", "_", value)
    return value.strip("_") or "item"


def question_terms(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-zA-Z0-9]{3,}", text.lower())
        if token not in {"which", "what", "when", "where", "with", "from", "that", "this", "their", "have", "been", "were"}
    }


def batched(items: list[Any], size: int) -> Iterable[list[Any]]:
    for idx in range(0, len(items), size):
        yield items[idx : idx + size]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


class Timer:
    def __enter__(self) -> "Timer":
        self.start = time.perf_counter()
        self.elapsed = 0.0
        return self

    def __exit__(self, *_: object) -> None:
        self.elapsed = time.perf_counter() - self.start
