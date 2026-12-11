from app.generation import groundedness
from app.metrics import (
    citation_coverage,
    citation_precision,
    mean,
    recall_at_k,
    reciprocal_rank,
)


def test_recall_at_k():
    assert recall_at_k(["a", "b", "c"], {"a", "c"}) == 1.0
    assert recall_at_k(["a", "b"], {"a", "c"}) == 0.5
    assert recall_at_k(["x", "y"], {"a"}) == 0.0
    assert recall_at_k(["a"], set()) == 0.0
    # Duplicate retrieved chunks of same doc do not inflate recall.
    assert recall_at_k(["a", "a", "a"], {"a", "b"}) == 0.5


def test_reciprocal_rank():
    assert reciprocal_rank(["a", "b"], {"a"}) == 1.0
    assert reciprocal_rank(["x", "a"], {"a"}) == 0.5
    assert reciprocal_rank(["x", "y", "a"], {"a"}) == round(1 / 3, 6)
    assert reciprocal_rank(["x"], {"a"}) == 0.0
    # Document-level: duplicate chunks count once, so document-b is rank 2.
    assert reciprocal_rank(["document-a", "document-a", "document-b"], {"document-b"}) == 0.5


def test_citation_precision_and_coverage():
    cited = ["a", "x", "a"]
    relevant = {"a", "b"}
    assert citation_precision(cited, relevant) == round(2 / 3, 6)
    assert citation_coverage(cited, relevant) == 0.5
    assert citation_precision([], relevant) == 0.0
    assert citation_coverage([], relevant) == 0.0


def test_mean():
    assert mean([1.0, 0.5]) == 0.75
    assert mean([]) == 0.0


def test_groundedness():
    assert groundedness("backups encrypted", ["backups are encrypted daily"]) == 1.0
    assert groundedness("backups quantum", ["backups are encrypted"]) == 0.5
    assert groundedness("", ["anything"]) == 0.0
    assert groundedness("backups", []) == 0.0
