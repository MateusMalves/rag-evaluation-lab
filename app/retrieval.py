from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from app.text import tokenize


@dataclass(frozen=True)
class IndexedChunk:
    chunk_id: int
    document_id: int
    document_slug: str
    position: int
    text: str


@dataclass(frozen=True)
class SearchHit:
    chunk: IndexedChunk
    score: float
    rank: int


class BM25Index:
    """Pure-Python BM25 (Okapi) over chunks. No embeddings, no external calls.

    Deterministic ranking: score descending, ties broken by chunk_id so
    evaluation results are reproducible run after run.
    """

    def __init__(self, chunks: list[IndexedChunk], *, k1: float = 1.5, b: float = 0.75):
        self.chunks = list(chunks)
        self.k1 = k1
        self.b = b
        self._term_freqs: list[Counter[str]] = []
        self._doc_freq: Counter[str] = Counter()
        total_len = 0
        for chunk in self.chunks:
            tokens = tokenize(chunk.text)
            freqs = Counter(tokens)
            self._term_freqs.append(freqs)
            total_len += len(tokens)
            for term in freqs:
                self._doc_freq[term] += 1
        self._avg_len = total_len / len(self.chunks) if self.chunks else 0.0
        self._lengths = [sum(f.values()) for f in self._term_freqs]

    def __len__(self) -> int:
        return len(self.chunks)

    def _idf(self, term: str) -> float:
        n = len(self.chunks)
        df = self._doc_freq.get(term, 0)
        # Robertson/Spärck Jones idf with +1 smoothing, always positive.
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def search(self, query: str, *, top_k: int = 5) -> list[SearchHit]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        query_terms = tokenize(query)
        if not query_terms or not self.chunks:
            return []
        scored: list[tuple[float, int]] = []
        for idx, freqs in enumerate(self._term_freqs):
            length = self._lengths[idx]
            score = 0.0
            for term in query_terms:
                tf = freqs.get(term, 0)
                if tf == 0:
                    continue
                denom = tf + self.k1 * (
                    1 - self.b + self.b * (length / self._avg_len if self._avg_len else 1)
                )
                score += self._idf(term) * (tf * (self.k1 + 1)) / denom
            if score > 0:
                scored.append((score, idx))
        scored.sort(key=lambda item: (-item[0], self.chunks[item[1]].chunk_id))
        return [
            SearchHit(chunk=self.chunks[idx], score=round(score, 6), rank=rank + 1)
            for rank, (score, idx) in enumerate(scored[:top_k])
        ]
