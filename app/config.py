from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    database_url: str = "sqlite:///./rag_lab.db"
    chunk_size_words: int = 120
    chunk_overlap_words: int = 25
    default_top_k: int = 5

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            database_url=os.getenv("DATABASE_URL", cls.database_url),
            chunk_size_words=int(os.getenv("CHUNK_SIZE_WORDS", cls.chunk_size_words)),
            chunk_overlap_words=int(os.getenv("CHUNK_OVERLAP_WORDS", cls.chunk_overlap_words)),
            default_top_k=int(os.getenv("DEFAULT_TOP_K", cls.default_top_k)),
        )
