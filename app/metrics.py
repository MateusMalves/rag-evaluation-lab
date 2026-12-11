from __future__ import annotations

import math


def _deduped(slugs: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for slug in slugs:
        if slug not in seen:
            seen.add(slug)
            out.append(slug)
    return out


def recall_at_k(retrieved_doc_slugs: list[str], relevant_doc_slugs: set[str]) -> float:
    """Share of relevant documents present in the retrieved list (already cut at k).

    With no relevant documents (unanswerable question) recall is 1.0 only
    when nothing was retrieved: returning passages is the failure measured.
    """
    if not relevant_doc_slugs:
        return 1.0 if not retrieved_doc_slugs else 0.0
    found = relevant_doc_slugs & set(retrieved_doc_slugs)
    return round(len(found) / len(relevant_doc_slugs), 6)


def precision_at_k(
    retrieved_doc_slugs: list[str], relevant_doc_slugs: set[str], *, k: int | None = None
) -> float:
    """Share of the top-k slots holding a relevant document.

    Document-level: duplicate chunks of one document count once, and empty
    slots (fewer than k retrieved) count against precision.
    """
    slots = k if k is not None else len(retrieved_doc_slugs)
    if slots <= 0:
        return 0.0
    if not relevant_doc_slugs:
        return 1.0 if not retrieved_doc_slugs else 0.0
    found = sum(1 for slug in _deduped(retrieved_doc_slugs)[:slots] if slug in relevant_doc_slugs)
    return round(found / slots, 6)


def reciprocal_rank(retrieved_doc_slugs: list[str], relevant_doc_slugs: set[str]) -> float:
    """1/rank of the first relevant document, 0 if none retrieved.

    Document-level, like recall/precision/nDCG: duplicate chunks of one
    document count once, at their first rank, so
    ["document-a", "document-a", "document-b"] puts document-b at rank 2.
    """
    if not relevant_doc_slugs:
        return 1.0 if not retrieved_doc_slugs else 0.0
    for index, slug in enumerate(_deduped(retrieved_doc_slugs), start=1):
        if slug in relevant_doc_slugs:
            return round(1 / index, 6)
    return 0.0


def ndcg_at_k(
    retrieved_doc_slugs: list[str], relevance_grades: dict[str, int], *, k: int | None = None
) -> float:
    """Normalised discounted cumulative gain with graded relevance.

    Gain is 2^grade - 1, discounted by log2(rank + 1); the ideal ranking is
    every graded document sorted by grade descending. Duplicate chunks of
    one document count once, at their first rank.
    """
    slots = k if k is not None else len(retrieved_doc_slugs)
    if slots <= 0:
        return 0.0
    if not relevance_grades:
        return 1.0 if not retrieved_doc_slugs else 0.0

    def dcg(grades: list[int]) -> float:
        return sum((2**grade - 1) / math.log2(rank + 1) for rank, grade in enumerate(grades, 1))

    actual = [relevance_grades.get(slug, 0) for slug in _deduped(retrieved_doc_slugs)[:slots]]
    ideal = sorted(relevance_grades.values(), reverse=True)[:slots]
    ideal_dcg = dcg(ideal)
    return round(dcg(actual) / ideal_dcg, 6) if ideal_dcg else 0.0


def document_relevance_precision(cited_doc_slugs: list[str], relevant_doc_slugs: set[str]) -> float:
    """Share of citations pointing at relevant documents.

    This measures document relevance only: citing the backup policy's
    retention paragraph for a backup-frequency claim still scores here.
    Whether the cited excerpt supports the claim is claim_support_rate.
    """
    if not cited_doc_slugs:
        return 0.0
    good = sum(1 for slug in cited_doc_slugs if slug in relevant_doc_slugs)
    return round(good / len(cited_doc_slugs), 6)


# Backwards-compatible alias; the precise name is document_relevance_precision.
citation_precision = document_relevance_precision


def citation_coverage(cited_doc_slugs: list[str], relevant_doc_slugs: set[str]) -> float:
    """Share of relevant documents cited at least once."""
    if not relevant_doc_slugs:
        return 1.0 if not cited_doc_slugs else 0.0
    return round(len(relevant_doc_slugs & set(cited_doc_slugs)) / len(relevant_doc_slugs), 6)


def mean(values: list[float]) -> float:
    return round(sum(values) / len(values), 6) if values else 0.0
