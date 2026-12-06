from app.corpus import SAMPLE_DOCUMENTS, SAMPLE_QUESTIONS, LabelledQuestion
from app.evaluation import run_evaluation
from app.generation import ExtractiveGenerator
from app.retrieval import BM25Index, IndexedChunk


def sample_index():
    return BM25Index(
        [
            IndexedChunk(
                chunk_id=i + 1,
                document_id=i + 1,
                document_slug=doc.slug,
                position=0,
                text=doc.body,
            )
            for i, doc in enumerate(SAMPLE_DOCUMENTS)
        ]
    )


def test_answer_has_citations_to_retrieved_chunks():
    index = sample_index()
    hits = index.search("how often are databases backed up", top_k=3)
    answer = ExtractiveGenerator().generate("how often are databases backed up", hits)
    assert answer.citations
    assert answer.citations[0].document_slug == "backup-policy"
    assert f"[chunk:{answer.citations[0].chunk_id}]" in answer.text
    assert answer.groundedness == 1.0  # extractive: words come from citations


def test_no_hits_answer_is_honest_and_uncited():
    answer = ExtractiveGenerator().generate("anything", [])
    assert answer.citations == []
    assert "could not find" in answer.text
    assert answer.groundedness == 0.0


def test_citations_deduplicated_by_chunk():
    index = sample_index()
    hits = index.search("backups retained thirty days encrypted", top_k=5)
    answer = ExtractiveGenerator().generate("backups retained thirty days", hits)
    ids = [c.chunk_id for c in answer.citations]
    assert len(ids) == len(set(ids))


def test_evaluation_on_sample_corpus_is_strong():
    report = run_evaluation(sample_index(), SAMPLE_QUESTIONS, top_k=5)
    assert report.question_count == len(SAMPLE_QUESTIONS)
    assert report.recall_at_k == 1.0
    assert report.mrr >= 0.8
    assert report.citation_coverage == 1.0
    assert report.groundedness == 1.0


def test_evaluation_records_miss():
    questions = [LabelledQuestion("unrelated zebra question", ("backup-policy",))]
    report = run_evaluation(sample_index(), questions, top_k=3)
    assert report.recall_at_k == 0.0
    assert report.results[0].retrieved_doc_slugs == []
