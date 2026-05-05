from __future__ import annotations

from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


load_dotenv()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "password123"
    neo4j_database: str = "neo4j"

    llm_provider: str = "gemini"
    embedding_provider: str = "local"

    gemini_api_keys: Optional[str] = None
    gemini_api_key: Optional[str] = None
    gemini_model: str = "gemini-2.5-flash"
    gemini_embedding_model: str = "gemini-embedding-001"

    openai_api_key: Optional[str] = None
    openai_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"

    chroma_path: Path = Path(".chroma")
    graph_cache_dir: Path = Path(".cache/graph_extractions")
    chroma_collection: str = "day019_docs"
    raw_data_dir: Path = Path("data/raw")
    benchmark_path: Path = Path("data/benchmarks/questions.jsonl")

    chunk_size: int = Field(default=900, ge=200)
    chunk_overlap: int = Field(default=140, ge=0)
    top_k: int = Field(default=6, ge=1)
    embedding_batch_size: int = Field(default=16, ge=1, le=128)
    graph_hops: int = Field(default=2, ge=1, le=4)
    graph_neighbor_limit: int = Field(default=24, ge=1)
    input_cost_per_1m_tokens: float = 0.15
    output_cost_per_1m_tokens: float = 0.60

    @property
    def gemini_keys(self) -> list[str]:
        keys: list[str] = []
        if self.gemini_api_keys:
            keys.extend(key.strip() for key in self.gemini_api_keys.split(","))
        if self.gemini_api_key:
            keys.append(self.gemini_api_key.strip())
        return [key for key in keys if key]


settings = Settings()
