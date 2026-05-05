from __future__ import annotations

import chromadb

from .config import Settings
from .embeddings import Embedder
from .schemas import Chunk
from .utils import batched


class VectorStore:
    def __init__(self, settings: Settings, embedder: Embedder):
        self.embedder = embedder
        self.batch_size = settings.embedding_batch_size
        self.client = chromadb.PersistentClient(path=str(settings.chroma_path))
        self.collection_name = settings.chroma_collection
        self.collection = self.client.get_or_create_collection(self.collection_name)

    def reset(self) -> None:
        # Recreate the collection so Chroma can accept a new embedding dimension
        # when the embedding provider changes, for example Gemini -> local.
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.get_or_create_collection(self.collection_name)

    def upsert_chunks(self, chunks: list[Chunk]) -> None:
        for batch in batched(chunks, self.batch_size):
            embeddings = self.embedder.embed([chunk.text for chunk in batch])
            self.collection.upsert(
                ids=[chunk.chunk_id for chunk in batch],
                documents=[chunk.text for chunk in batch],
                metadatas=[chunk.metadata | {"doc_id": chunk.doc_id, "chunk_id": chunk.chunk_id} for chunk in batch],
                embeddings=embeddings,
            )

    def search(self, query: str, top_k: int) -> list[dict]:
        embedding = self.embedder.embed([query])[0]
        result = self.collection.query(query_embeddings=[embedding], n_results=top_k)
        rows: list[dict] = []
        for idx, chunk_id in enumerate(result["ids"][0]):
            rows.append(
                {
                    "chunk_id": chunk_id,
                    "text": result["documents"][0][idx],
                    "metadata": result["metadatas"][0][idx],
                    "distance": result["distances"][0][idx] if result.get("distances") else None,
                }
            )
        return rows
