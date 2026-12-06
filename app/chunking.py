from __future__ import annotations

from dataclasses import dataclass

from app.text import split_sentences


@dataclass(frozen=True)
class TextChunk:
    position: int
    text: str
    word_count: int


def chunk_text(
    text: str, *, chunk_size_words: int = 120, overlap_words: int = 25
) -> list[TextChunk]:
    """Sentence-aware chunking with word overlap.

    Sentences are packed until the word budget is reached; the next chunk
    re-includes trailing sentences worth roughly ``overlap_words`` so context
    is not lost at boundaries. A single sentence longer than the budget is
    hard-split by words. Fully deterministic: same input, same chunks.
    """
    if chunk_size_words <= 0:
        raise ValueError("chunk_size_words must be positive")
    if not 0 <= overlap_words < chunk_size_words:
        raise ValueError("overlap_words must be >= 0 and < chunk_size_words")
    sentences = split_sentences(text)
    if not sentences:
        return []

    # Expand over-long sentences into word windows first.
    units: list[str] = []
    for sentence in sentences:
        words = sentence.split()
        if len(words) <= chunk_size_words:
            units.append(sentence)
        else:
            step = chunk_size_words - overlap_words
            for start in range(0, len(words), step):
                units.append(" ".join(words[start : start + chunk_size_words]))
                if start + chunk_size_words >= len(words):
                    break

    chunks: list[TextChunk] = []
    current: list[str] = []
    current_words = 0
    for unit in units:
        unit_words = len(unit.split())
        if current and current_words + unit_words > chunk_size_words:
            chunks.append(_make(len(chunks), current))
            # Carry trailing sentences as overlap.
            carry: list[str] = []
            carry_words = 0
            for prev in reversed(current):
                prev_words = len(prev.split())
                if carry_words + prev_words > overlap_words:
                    break
                carry.insert(0, prev)
                carry_words += prev_words
            current = carry
            current_words = carry_words
        current.append(unit)
        current_words += unit_words
    if current:
        chunks.append(_make(len(chunks), current))
    return chunks


def _make(position: int, sentences: list[str]) -> TextChunk:
    text = " ".join(sentences)
    return TextChunk(position=position, text=text, word_count=len(text.split()))
