from __future__ import annotations

from dataclasses import asdict

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.config import Settings
from app.corpus import LabelledQuestion
from app.services import RagLab


class DocumentIn(BaseModel):
    slug: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$", max_length=120)
    title: str = Field(min_length=1, max_length=300)
    body: str = Field(min_length=1)


class SearchIn(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=50)


class AskIn(BaseModel):
    question: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=50)


class LabelledQuestionIn(BaseModel):
    question: str = Field(min_length=1)
    relevant_doc_slugs: list[str] = []
    expected_keywords: list[str] = []
    relevance_grades: dict[str, int] = {}


class EvaluateIn(BaseModel):
    top_k: int = Field(default=5, ge=1, le=50)
    questions: list[LabelledQuestionIn] | None = None
    benchmark: str = Field(default="sample", pattern=r"^(sample|hard)$")


def create_app(lab: RagLab | None = None) -> FastAPI:
    lab = lab or RagLab(Settings.from_env())
    lab.init_db()
    app = FastAPI(
        title="RAG Evaluation Lab",
        description=(
            "Deterministic BM25 retrieval + extractive mock generation + "
            "labelled evaluation harness. No paid AI APIs, no real LLM."
        ),
        version="0.1.0",
    )
    app.state.lab = lab

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "indexed_chunks": len(lab.index())}

    @app.post("/seed")
    def seed() -> dict:
        count = lab.seed_sample_corpus()
        return {"seeded_documents": count, "indexed_chunks": len(lab.index())}

    @app.post("/documents", status_code=201)
    def create_document(payload: DocumentIn) -> dict:
        try:
            doc = lab.ingest_document(slug=payload.slug, title=payload.title, body=payload.body)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {
            "id": doc.id,
            "slug": doc.slug,
            "title": doc.title,
            "chunks": len(doc.chunks),
        }

    @app.get("/documents")
    def list_documents() -> list[dict]:
        return [
            {"id": d.id, "slug": d.slug, "title": d.title, "chunks": len(d.chunks)}
            for d in lab.list_documents()
        ]

    @app.post("/search")
    def search(payload: SearchIn) -> dict:
        hits = lab.search(payload.query, top_k=payload.top_k)
        return {
            "query": payload.query,
            "hits": [
                {
                    "rank": hit.rank,
                    "score": hit.score,
                    "chunk_id": hit.chunk.chunk_id,
                    "document_slug": hit.chunk.document_slug,
                    "position": hit.chunk.position,
                    "text": hit.chunk.text,
                }
                for hit in hits
            ],
        }

    @app.post("/ask")
    def ask(payload: AskIn) -> dict:
        answer = lab.ask(payload.question, top_k=payload.top_k)
        return {
            "question": payload.question,
            "answer": answer.text,
            "lexical_groundedness": answer.lexical_groundedness,
            "groundedness_note": "lexical diagnostic, not semantic faithfulness",
            "citations": [asdict(c) for c in answer.citations],
            "generator": "extractive-mock (not an LLM)",
        }

    @app.post("/evaluations/run")
    def run_evaluation_endpoint(payload: EvaluateIn) -> dict:
        questions = None
        if payload.questions is not None:
            questions = [
                LabelledQuestion(
                    question=q.question,
                    relevant_doc_slugs=tuple(q.relevant_doc_slugs),
                    expected_keywords=tuple(q.expected_keywords),
                    relevance_grades=tuple(q.relevance_grades.items()),
                )
                for q in payload.questions
            ]
        try:
            report, run_id = lab.evaluate(
                questions, top_k=payload.top_k, benchmark=payload.benchmark
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"run_id": run_id, **report.to_dict()}

    @app.get("/evaluations")
    def list_evaluations() -> list[dict]:
        return [
            {
                "id": run.id,
                "top_k": run.top_k,
                "question_count": run.question_count,
                "recall_at_k": run.recall_at_k,
                "precision_at_k": run.precision_at_k,
                "ndcg_at_k": run.ndcg_at_k,
                "mrr": run.mrr,
                "document_relevance_precision": run.citation_precision,
                "claim_support_rate": run.claim_support_rate,
                "citation_coverage": run.citation_coverage,
                "lexical_groundedness": run.groundedness,
                "keyword_hit_rate": run.keyword_hit_rate,
                "created_at": run.created_at.isoformat() if run.created_at else None,
            }
            for run in lab.list_eval_runs()
        ]

    @app.get("/evaluations/{run_id}")
    def get_evaluation(run_id: int) -> dict:
        run = lab.get_eval_run(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="evaluation run not found")
        return {"run_id": run.id, **(run.details or {})}

    return app
