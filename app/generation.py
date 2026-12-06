from __future__ import annotations

from dataclasses import dataclass, field

from app.retrieval import SearchHit
from app.text import split_sentences, tokenize


@dataclass(frozen=True)
class Citation:
    chunk_id: int
    document_id: int
    document_slug: str
    position: int
    score: float


@dataclass(frozen=True)
class GeneratedAnswer:
    text: str
    citations: list[Citation] = field(default_factory=list)
    groundedness: float = 0.0


def groundedness(answer_text: str, cited_texts: list[str]) -> float:
    """Heuristic: share of answer content tokens present in cited chunks.

    1.0 means every content word of the answer appears in its citations.
    It is a lexical proxy, not semantic faithfulness — documented as such.
    """
    answer_tokens = set(tokenize(answer_text))
    if not answer_tokens:
        return 0.0
    cited_tokens: set[str] = set()
    for text in cited_texts:
        cited_tokens.update(tokenize(text))
    return round(len(answer_tokens & cited_tokens) / len(answer_tokens), 6)


class ExtractiveGenerator:
    """Mock generator: stitches the most query-relevant sentences from hits.

    This is deliberately NOT an LLM. It exists so the evaluation harness can
    measure retrieval and citation quality end to end at zero cost. Swapping
    in a real model means implementing the same ``generate`` signature.
    """

    def __init__(self, *, max_sentences: int = 3):
        self.max_sentences = max_sentences

    def generate(self, question: str, hits: list[SearchHit]) -> GeneratedAnswer:
        if not hits:
            return GeneratedAnswer(
                text="I could not find relevant passages in the indexed documents.",
                citations=[],
                groundedness=0.0,
            )
        query_terms = set(tokenize(question))
        # Relative score floor: weak hits sharing a generic term ("production")
        # would otherwise pollute citations and tank citation precision.
        floor = 0.5 * hits[0].score if hits else 0.0
        candidates: list[tuple[float, int, str, SearchHit]] = []
        for hit in hits:
            if hit.score < floor:
                continue
            for sentence in split_sentences(hit.chunk.text):
                overlap = len(query_terms & set(tokenize(sentence)))
                if overlap:
                    candidates.append(
                        (overlap + hit.score / 100, hit.chunk.chunk_id, sentence, hit)
                    )
        if not candidates:
            top = hits[0]
            sentence = split_sentences(top.chunk.text)[0]
            candidates = [(0.0, top.chunk.chunk_id, sentence, top)]
        candidates.sort(key=lambda item: (-item[0], item[1], item[2]))

        chosen: list[tuple[str, SearchHit]] = []
        seen_sentences: set[str] = set()
        for _, _, sentence, hit in candidates:
            if sentence in seen_sentences:
                continue
            seen_sentences.add(sentence)
            chosen.append((sentence, hit))
            if len(chosen) >= self.max_sentences:
                break

        citations: list[Citation] = []
        seen_chunks: set[int] = set()
        parts: list[str] = []
        for sentence, hit in chosen:
            parts.append(f"{sentence} [chunk:{hit.chunk.chunk_id}]")
            if hit.chunk.chunk_id not in seen_chunks:
                seen_chunks.add(hit.chunk.chunk_id)
                citations.append(
                    Citation(
                        chunk_id=hit.chunk.chunk_id,
                        document_id=hit.chunk.document_id,
                        document_slug=hit.chunk.document_slug,
                        position=hit.chunk.position,
                        score=hit.score,
                    )
                )
        text = " ".join(parts)
        return GeneratedAnswer(
            text=text,
            citations=citations,
            groundedness=groundedness(
                " ".join(s for s, _ in chosen), [h.chunk.text for _, h in chosen]
            ),
        )
