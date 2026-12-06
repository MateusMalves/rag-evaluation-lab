import pytest

from app.chunking import chunk_text


def test_empty_text_yields_no_chunks():
    assert chunk_text("") == []
    assert chunk_text("   ") == []


def test_short_text_single_chunk():
    chunks = chunk_text("Backups run every six hours. They are encrypted.")
    assert len(chunks) == 1
    assert chunks[0].position == 0
    assert "six hours" in chunks[0].text


def test_chunking_respects_budget_and_positions():
    text = " ".join(f"Sentence number {i} has five words here." for i in range(30))
    chunks = chunk_text(text, chunk_size_words=40, overlap_words=10)
    assert len(chunks) > 1
    assert [c.position for c in chunks] == list(range(len(chunks)))
    # Budget plus at most the carried overlap sentence.
    assert all(c.word_count <= 40 + 10 for c in chunks)


def test_overlap_carries_context():
    text = " ".join(f"Unique{i} alpha beta gamma delta epsilon." for i in range(20))
    chunks = chunk_text(text, chunk_size_words=30, overlap_words=12)
    assert len(chunks) > 1
    first_words = set(chunks[0].text.split())
    second_words = set(chunks[1].text.split())
    assert first_words & second_words  # some shared context


def test_long_sentence_hard_split():
    text = " ".join(f"word{i}" for i in range(100)) + "."
    chunks = chunk_text(text, chunk_size_words=30, overlap_words=5)
    assert len(chunks) >= 4
    assert all(c.word_count <= 30 for c in chunks)


def test_invalid_parameters():
    with pytest.raises(ValueError):
        chunk_text("hello world.", chunk_size_words=0)
    with pytest.raises(ValueError):
        chunk_text("hello world.", chunk_size_words=10, overlap_words=10)


def test_deterministic():
    text = " ".join(f"Fact {i} matters for evaluation quality." for i in range(25))
    assert chunk_text(text, chunk_size_words=25, overlap_words=5) == chunk_text(
        text, chunk_size_words=25, overlap_words=5
    )
