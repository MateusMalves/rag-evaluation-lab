from __future__ import annotations

from dataclasses import dataclass, field

from app.evaluators import LexicalGroundednessEvaluator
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
    # Lexical diagnostic only: with this extractive generator it is 1.0 by
    # construction, so it is not evidence of semantic quality. See
    # app.evaluators.LexicalGroundednessEvaluator.
    lexical_groundedness: float = 0.0

    @property
    def groundedness(self) -> float:
        """Deprecated alias for lexical_groundedness."""
        return self.lexical_groundedness


def groundedness(answer_text: str, cited_texts: list[str]) -> float:
    """Deprecated alias: lexical diagnostic, not semantic faithfulness."""
    return LexicalGroundednessEvaluator().evaluate(answer_text, cited_texts)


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
                lexical_groundedness=0.0,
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
            lexical_groundedness=groundedness(
                " ".join(s for s, _ in chosen), [h.chunk.text for _, h in chosen]
            ),
        )
