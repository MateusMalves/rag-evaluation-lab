from __future__ import annotations

from dataclasses import asdict, dataclass

from app.corpus import LabelledQuestion
from app.generation import ExtractiveGenerator
from app.metrics import (
    citation_coverage,
    citation_precision,
    mean,
    recall_at_k,
    reciprocal_rank,
)
from app.retrieval import BM25Index


@dataclass
class QuestionResult:
    question: str
    relevant_doc_slugs: list[str]
    retrieved_doc_slugs: list[str]
    cited_doc_slugs: list[str]
    recall_at_k: float
    reciprocal_rank: float
    citation_precision: float
    citation_coverage: float
    groundedness: float
    keyword_hit_rate: float
    answer: str


@dataclass
class EvaluationReport:
    top_k: int
    question_count: int
    recall_at_k: float
    mrr: float
    citation_precision: float
    citation_coverage: float
    groundedness: float
    keyword_hit_rate: float
    results: list[QuestionResult]

    def to_dict(self) -> dict:
        return asdict(self)


def run_evaluation(
    index: BM25Index,
    questions: list[LabelledQuestion],
    *,
    top_k: int = 5,
    generator: ExtractiveGenerator | None = None,
) -> EvaluationReport:
    generator = generator or ExtractiveGenerator()
    results: list[QuestionResult] = []
    for labelled in questions:
        relevant = set(labelled.relevant_doc_slugs)
        hits = index.search(labelled.question, top_k=top_k)
        retrieved_slugs = [hit.chunk.document_slug for hit in hits]
        answer = generator.generate(labelled.question, hits)
        cited_slugs = [c.document_slug for c in answer.citations]
        keywords = labelled.expected_keywords
        keyword_hit_rate = (
            round(
                sum(1 for kw in keywords if kw.lower() in answer.text.lower()) / len(keywords),
                6,
            )
            if keywords
            else 0.0
        )
        results.append(
            QuestionResult(
                question=labelled.question,
                relevant_doc_slugs=sorted(relevant),
                retrieved_doc_slugs=retrieved_slugs,
                cited_doc_slugs=cited_slugs,
                recall_at_k=recall_at_k(retrieved_slugs, relevant),
                reciprocal_rank=reciprocal_rank(retrieved_slugs, relevant),
                citation_precision=citation_precision(cited_slugs, relevant),
                citation_coverage=citation_coverage(cited_slugs, relevant),
                groundedness=answer.groundedness,
                keyword_hit_rate=keyword_hit_rate,
                answer=answer.text,
            )
        )
    return EvaluationReport(
        top_k=top_k,
        question_count=len(results),
        recall_at_k=mean([r.recall_at_k for r in results]),
        mrr=mean([r.reciprocal_rank for r in results]),
        citation_precision=mean([r.citation_precision for r in results]),
        citation_coverage=mean([r.citation_coverage for r in results]),
        groundedness=mean([r.groundedness for r in results]),
        keyword_hit_rate=mean([r.keyword_hit_rate for r in results]),
        results=results,
    )
