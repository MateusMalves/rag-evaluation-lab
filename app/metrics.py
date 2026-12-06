from __future__ import annotations


def recall_at_k(retrieved_doc_slugs: list[str], relevant_doc_slugs: set[str]) -> float:
    """Share of relevant documents present in the retrieved list (already cut at k)."""
    if not relevant_doc_slugs:
        return 0.0
    found = relevant_doc_slugs & set(retrieved_doc_slugs)
    return round(len(found) / len(relevant_doc_slugs), 6)


def reciprocal_rank(retrieved_doc_slugs: list[str], relevant_doc_slugs: set[str]) -> float:
    """1/rank of the first relevant document, 0 if none retrieved."""
    for index, slug in enumerate(retrieved_doc_slugs, start=1):
        if slug in relevant_doc_slugs:
            return round(1 / index, 6)
    return 0.0


def citation_precision(cited_doc_slugs: list[str], relevant_doc_slugs: set[str]) -> float:
    """Share of citations pointing at relevant documents."""
    if not cited_doc_slugs:
        return 0.0
    good = sum(1 for slug in cited_doc_slugs if slug in relevant_doc_slugs)
    return round(good / len(cited_doc_slugs), 6)


def citation_coverage(cited_doc_slugs: list[str], relevant_doc_slugs: set[str]) -> float:
    """Share of relevant documents cited at least once."""
    if not relevant_doc_slugs:
        return 0.0
    return round(len(relevant_doc_slugs & set(cited_doc_slugs)) / len(relevant_doc_slugs), 6)


def mean(values: list[float]) -> float:
    return round(sum(values) / len(values), 6) if values else 0.0
