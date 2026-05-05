from __future__ import annotations

import re

from .schemas import Chunk, Document
from .utils import stable_id


def split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    current = ""
    for paragraph in paragraphs:
        candidate = f"{current}\n\n{paragraph}".strip() if current else paragraph
        if len(candidate) <= chunk_size:
            current = candidate
            continue
        if current:
            chunks.append(current)
        while len(paragraph) > chunk_size:
            chunks.append(paragraph[:chunk_size])
            paragraph = paragraph[max(0, chunk_size - overlap) :]
        current = paragraph
    if current:
        chunks.append(current)
    if overlap <= 0 or len(chunks) <= 1:
        return chunks
    overlapped: list[str] = []
    previous_tail = ""
    for chunk in chunks:
        merged = f"{previous_tail}\n{chunk}".strip() if previous_tail else chunk
        overlapped.append(merged[-chunk_size:])
        previous_tail = chunk[-overlap:]
    return overlapped


def split_documents(docs: list[Document], chunk_size: int, overlap: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc in docs:
        for ordinal, text in enumerate(split_text(doc.text, chunk_size, overlap)):
            chunks.append(
                Chunk(
                    chunk_id=stable_id(doc.doc_id, str(ordinal), text[:200]),
                    doc_id=doc.doc_id,
                    text=text,
                    ordinal=ordinal,
                    metadata={**doc.metadata, "ordinal": ordinal},
                )
            )
    return chunks

