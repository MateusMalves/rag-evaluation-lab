import pytest

from app.retrieval import BM25Index, IndexedChunk


def chunk(cid, slug, text):
    return IndexedChunk(chunk_id=cid, document_id=cid, document_slug=slug, position=0, text=text)


@pytest.fixture
def index():
    return BM25Index(
        [
            chunk(1, "backups", "Database backups run every six hours and are encrypted."),
            chunk(2, "deploys", "Blue-green deploys shift traffic after smoke tests."),
            chunk(3, "billing", "Refunds are issued within ten business days."),
        ]
    )


def test_relevant_chunk_ranks_first(index):
    hits = index.search("how often are database backups encrypted", top_k=3)
    assert hits[0].chunk.document_slug == "backups"
    assert hits[0].rank == 1
    assert hits[0].score > 0


def test_scores_descending(index):
    hits = index.search("backups deploys refunds traffic", top_k=3)
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)


def test_no_match_returns_empty(index):
    assert index.search("quantum entanglement photon", top_k=3) == []


def test_stopword_only_query_returns_empty(index):
    assert index.search("what is the", top_k=3) == []


def test_top_k_limits_results(index):
    hits = index.search("backups deploys refunds", top_k=2)
    assert len(hits) == 2


def test_invalid_top_k(index):
    with pytest.raises(ValueError):
        index.search("backups", top_k=0)


def test_empty_index():
    assert BM25Index([]).search("anything") == []


def test_ties_broken_by_chunk_id():
    index = BM25Index([chunk(9, "b", "identical text here"), chunk(4, "a", "identical text here")])
    hits = index.search("identical text", top_k=2)
    assert [h.chunk.chunk_id for h in hits] == [4, 9]
