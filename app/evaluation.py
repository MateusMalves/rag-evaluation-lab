from __future__ import annotations

from dataclasses import asdict, dataclass

from app.corpus import LabelledQuestion
from app.evaluators import (
    ClaimSupportEvaluator,
    GroundednessEvaluator,
    LexicalGroundednessEvaluator,
    claim_support_rate,
)
from app.generation import ExtractiveGenerator
from app.metrics import (
    citation_coverage,
    document_relevance_precision,
    mean,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from app.retrieval import BM25Index
from app.text import tokenize


@dataclass
class QuestionResult:
    question: str
    category: str
    relevant_doc_slugs: list[str]
    retrieved_doc_slugs: list[str]
    cited_doc_slugs: list[str]
    recall_at_k: float
    precision_at_k: float
    ndcg_at_k: float
    reciprocal_rank: float
    document_relevance_precision: float
    claim_support_rate: float
    citation_coverage: float
    # Lexical diagnostic only (1.0 by construction for the extractive
    # generator); not independent evidence of semantic quality.
    lexical_groundedness: float
    keyword_hit_rate: float
    answer: str

    @property
    def citation_precision(self) -> float:
        return self.document_relevance_precision

    @property
    def groundedness(self) -> float:
        return self.lexical_groundedness


@dataclass
class EvaluationReport:
    top_k: int
    question_count: int
    recall_at_k: float
    precision_at_k: float
    ndcg_at_k: float
    mrr: float
    document_relevance_precision: float
    claim_support_rate: float
    citation_coverage: float
    lexical_groundedness: float
    keyword_hit_rate: float
    results: list[QuestionResult]

    @property
    def citation_precision(self) -> float:
        return self.document_relevance_precision

    @property
    def groundedness(self) -> float:
        return self.lexical_groundedness

    def to_dict(self) -> dict:
        return asdict(self)


def keyword_hit_rate(answer_text: str, keywords: tuple[str, ...]) -> float:
    """Share of expected keywords present as normalized token phrases.

    Token-sequence matching, not substring: 'ten' does not match 'tenth',
    and 'six hours' must appear as adjacent normalized tokens.
    """
    if not keywords:
        return 0.0
    answer_tokens = tokenize(answer_text)
    hits = 0
    for keyword in keywords:
        phrase = tokenize(keyword)
        if not phrase:
            continue
        width = len(phrase)
        if any(
            answer_tokens[i : i + width] == phrase for i in range(len(answer_tokens) - width + 1)
        ):
            hits += 1
    return round(hits / len(keywords), 6)


def validate_relevant_slugs(questions: list[LabelledQuestion], known_doc_slugs: set[str]) -> None:
    unknown = sorted({slug for q in questions for slug in q.relevant_doc_slugs} - known_doc_slugs)
    if unknown:
        raise ValueError(f"relevant_doc_slugs not in corpus: {', '.join(unknown)}")


def run_evaluation(
    index: BM25Index,
    questions: list[LabelledQuestion],
    *,
    top_k: int = 5,
    generator: ExtractiveGenerator | None = None,
    groundedness_evaluator: GroundednessEvaluator | None = None,
    claim_evaluator: ClaimSupportEvaluator | None = None,
    known_doc_slugs: set[str] | None = None,
) -> EvaluationReport:
    if known_doc_slugs is not None:
        validate_relevant_slugs(questions, known_doc_slugs)
    generator = generator or ExtractiveGenerator()
    groundedness_evaluator = groundedness_evaluator or LexicalGroundednessEvaluator()
    results: list[QuestionResult] = []
    for labelled in questions:
        relevant = set(labelled.relevant_doc_slugs)
        hits = index.search(labelled.question, top_k=top_k)
        retrieved_slugs = [hit.chunk.document_slug for hit in hits]
        answer = generator.generate(labelled.question, hits)
        cited_slugs = [c.document_slug for c in answer.citations]
        cited_ids = {c.chunk_id for c in answer.citations}
        cited_texts = [hit.chunk.text for hit in hits if hit.chunk.chunk_id in cited_ids]
        results.append(
            QuestionResult(
                question=labelled.question,
                category=labelled.category,
                relevant_doc_slugs=sorted(relevant),
                retrieved_doc_slugs=retrieved_slugs,
                cited_doc_slugs=cited_slugs,
                recall_at_k=recall_at_k(retrieved_slugs, relevant),
                precision_at_k=precision_at_k(retrieved_slugs, relevant, k=top_k),
                ndcg_at_k=ndcg_at_k(retrieved_slugs, labelled.grades, k=top_k),
                reciprocal_rank=reciprocal_rank(retrieved_slugs, relevant),
                document_relevance_precision=document_relevance_precision(cited_slugs, relevant),
                claim_support_rate=claim_support_rate(answer.text, cited_texts, claim_evaluator),
                citation_coverage=citation_coverage(cited_slugs, relevant),
                lexical_groundedness=groundedness_evaluator.evaluate(answer.text, cited_texts),
                keyword_hit_rate=keyword_hit_rate(answer.text, labelled.expected_keywords),
                answer=answer.text,
            )
        )
    return EvaluationReport(
        top_k=top_k,
        question_count=len(results),
        recall_at_k=mean([r.recall_at_k for r in results]),
        precision_at_k=mean([r.precision_at_k for r in results]),
        ndcg_at_k=mean([r.ndcg_at_k for r in results]),
        mrr=mean([r.reciprocal_rank for r in results]),
        document_relevance_precision=mean([r.document_relevance_precision for r in results]),
        claim_support_rate=mean([r.claim_support_rate for r in results]),
        citation_coverage=mean([r.citation_coverage for r in results]),
        lexical_groundedness=mean([r.lexical_groundedness for r in results]),
        keyword_hit_rate=mean([r.keyword_hit_rate for r in results]),
        results=results,
    )
