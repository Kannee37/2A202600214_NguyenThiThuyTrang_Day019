from __future__ import annotations

from typing import Protocol

from .config import Settings


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]:
        ...


class OpenAIEmbedder:
    def __init__(self, settings: Settings):
        from openai import OpenAI

        self.client = OpenAI(api_key=settings.openai_api_key)
        self.model = settings.openai_embedding_model

    def embed(self, texts: list[str]) -> list[list[float]]:
        response = self.client.embeddings.create(model=self.model, input=texts)
        return [item.embedding for item in response.data]


class GeminiEmbedder:
    def __init__(self, settings: Settings):
        from .gemini_failover import GeminiFailover

        self.gemini = GeminiFailover(settings.gemini_keys)
        self.model = settings.gemini_embedding_model

    def embed(self, texts: list[str]) -> list[list[float]]:
        result = self.gemini.call(lambda client: client.models.embed_content(model=self.model, contents=texts))
        return [embedding.values for embedding in result.embeddings]


class LocalEmbedder:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer

        try:
            self.model = SentenceTransformer(model_name, local_files_only=True)
        except Exception as exc:
            raise RuntimeError(
                "Local embedding model is not available in the local cache. "
                "Connect to the internet once to download "
                f"'{model_name}', or switch EMBEDDING_PROVIDER to gemini/openai."
            ) from exc

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(texts, normalize_embeddings=True).tolist()


def build_embedder(settings: Settings) -> Embedder:
    provider = settings.embedding_provider.lower()
    if provider == "gemini":
        if not settings.gemini_keys:
            raise ValueError("GEMINI_API_KEYS or GEMINI_API_KEY is required when EMBEDDING_PROVIDER=gemini.")
        return GeminiEmbedder(settings)
    if provider == "openai":
        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required when EMBEDDING_PROVIDER=openai.")
        return OpenAIEmbedder(settings)
    if provider == "local":
        return LocalEmbedder()
    raise ValueError("EMBEDDING_PROVIDER must be one of: gemini, openai, local.")
