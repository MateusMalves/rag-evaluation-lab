from __future__ import annotations

from sqlalchemy import create_engine, select
from sqlalchemy.orm import selectinload, sessionmaker

from app.chunking import chunk_text
from app.config import Settings
from app.corpus import SAMPLE_DOCUMENTS, SAMPLE_QUESTIONS, LabelledQuestion
from app.evaluation import EvaluationReport, run_evaluation
from app.generation import ExtractiveGenerator, GeneratedAnswer
from app.models import Base, Chunk, Document, EvalRun
from app.retrieval import BM25Index, IndexedChunk, SearchHit


class RagLab:
    """Service layer: ingestion, index rebuild, search, ask, evaluate, persist."""

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or Settings.from_env()
        connect_args = (
            {"check_same_thread": False} if self.settings.database_url.startswith("sqlite") else {}
        )
        self.engine = create_engine(self.settings.database_url, connect_args=connect_args)
        self.session_factory = sessionmaker(bind=self.engine, expire_on_commit=False)
        self.generator = ExtractiveGenerator()
        self._index: BM25Index | None = None

    def init_db(self) -> None:
        Base.metadata.create_all(self.engine)

    # -- ingestion ---------------------------------------------------------
    def ingest_document(self, *, slug: str, title: str, body: str) -> Document:
        """Insert or replace a document and its chunks atomically."""
        pieces = chunk_text(
            body,
            chunk_size_words=self.settings.chunk_size_words,
            overlap_words=self.settings.chunk_overlap_words,
        )
        if not pieces:
            raise ValueError("document body produced no chunks")
        with self.session_factory() as session:
            existing = session.scalar(select(Document).where(Document.slug == slug))
            if existing is not None:
                session.delete(existing)
                session.flush()
            document = Document(slug=slug, title=title, body=body)
            document.chunks = [
                Chunk(position=p.position, text=p.text, word_count=p.word_count) for p in pieces
            ]
            session.add(document)
            session.commit()
            session.refresh(document)
            _ = len(document.chunks)
        self._index = None  # invalidate cached index
        return document

    def seed_sample_corpus(self) -> int:
        for doc in SAMPLE_DOCUMENTS:
            self.ingest_document(slug=doc.slug, title=doc.title, body=doc.body)
        return len(SAMPLE_DOCUMENTS)

    def list_documents(self) -> list[Document]:
        with self.session_factory() as session:
            return list(
                session.scalars(
                    select(Document).options(selectinload(Document.chunks)).order_by(Document.slug)
                )
            )

    # -- retrieval / generation -------------------------------------------
    def index(self) -> BM25Index:
        if self._index is None:
            with self.session_factory() as session:
                rows = session.execute(
                    select(Chunk, Document.slug)
                    .join(Document, Chunk.document_id == Document.id)
                    .order_by(Chunk.id)
                ).all()
            self._index = BM25Index(
                [
                    IndexedChunk(
                        chunk_id=chunk.id,
                        document_id=chunk.document_id,
                        document_slug=slug,
                        position=chunk.position,
                        text=chunk.text,
                    )
                    for chunk, slug in rows
                ]
            )
        return self._index

    def search(self, query: str, *, top_k: int | None = None) -> list[SearchHit]:
        return self.index().search(query, top_k=top_k or self.settings.default_top_k)

    def ask(self, question: str, *, top_k: int | None = None) -> GeneratedAnswer:
        return self.generator.generate(question, self.search(question, top_k=top_k))

    # -- evaluation --------------------------------------------------------
    def evaluate(
        self,
        questions: list[LabelledQuestion] | None = None,
        *,
        top_k: int | None = None,
        persist: bool = True,
    ) -> tuple[EvaluationReport, int | None]:
        report = run_evaluation(
            self.index(),
            questions if questions is not None else SAMPLE_QUESTIONS,
            top_k=top_k or self.settings.default_top_k,
            generator=self.generator,
        )
        run_id: int | None = None
        if persist:
            with self.session_factory() as session:
                run = EvalRun(
                    top_k=report.top_k,
                    question_count=report.question_count,
                    recall_at_k=report.recall_at_k,
                    mrr=report.mrr,
                    citation_precision=report.citation_precision,
                    citation_coverage=report.citation_coverage,
                    groundedness=report.groundedness,
                    keyword_hit_rate=report.keyword_hit_rate,
                    details=report.to_dict(),
                )
                session.add(run)
                session.commit()
                run_id = run.id
        return report, run_id

    def list_eval_runs(self, *, limit: int = 20) -> list[EvalRun]:
        with self.session_factory() as session:
            return list(session.scalars(select(EvalRun).order_by(EvalRun.id.desc()).limit(limit)))

    def get_eval_run(self, run_id: int) -> EvalRun | None:
        with self.session_factory() as session:
            return session.get(EvalRun, run_id)
