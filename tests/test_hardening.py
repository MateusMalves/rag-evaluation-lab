import math

import pytest

from app.config import Settings
from app.corpus import LabelledQuestion
from app.evaluation import keyword_hit_rate, run_evaluation
from app.evaluators import (
    LexicalClaimSupportEvaluator,
    LexicalGroundednessEvaluator,
    claim_support_rate,
)
from app.hard_benchmark import HARD_DOCUMENTS, HARD_QUESTIONS, build_hard_index
from app.metrics import document_relevance_precision, ndcg_at_k, precision_at_k
from app.services import RagLab
from app.text import tokenize


def test_stemming_backed_backs_backups_meet():
    assert tokenize("backed backs backups backup") == ["back"] * 4
    assert tokenize("group setup") == ["group", "setup"]


def test_groundedness_diagnostic_cannot_see_negation_or_contradiction():
    evaluator = LexicalGroundednessEvaluator()
    # Contradictory answer, perfect lexical score: the documented limit.
    assert evaluator.evaluate("Backups are not encrypted.", ["Backups are encrypted."]) == 1.0
    # Unsupported content does lower it.
    assert evaluator.evaluate("Backups use quantum storage.", ["Backups are encrypted."]) < 0.5


def test_claim_support_distinguishes_relevant_doc_wrong_excerpt():
    retention = ["Backup archives are retained for thirty days in hot storage."]
    claim = "Production databases are backed up every six hours."
    # Document is relevant, excerpt does not support the claim.
    assert document_relevance_precision(["backup-retention"], {"backup-retention"}) == 1.0
    assert claim_support_rate(claim, retention) == 0.0
    schedule = ["Production databases are backed up every six hours."]
    assert claim_support_rate(claim, schedule) == 1.0


def test_claim_support_rejects_invented_numbers():
    evaluator = LexicalClaimSupportEvaluator()
    cited = ["Backups are retained for thirty days."]
    assert evaluator.supports("Backups are retained for 90 days.", cited) is False
    assert evaluator.supports("Backups are retained for thirty days.", cited) is True


def test_precision_at_k_hand_computed():
    # 2 relevant among top 5 slots.
    assert precision_at_k(["a", "x", "b", "y", "z"], {"a", "b"}, k=5) == 0.4
    # Duplicate chunks of one doc count once; empty slots count against.
    assert precision_at_k(["a", "a", "a"], {"a"}, k=5) == 0.2
    assert precision_at_k([], {"a"}, k=5) == 0.0
    assert precision_at_k([], set(), k=5) == 1.0


def test_ndcg_at_k_hand_computed():
    grades = {"a": 3, "b": 2, "c": 1}
    # Perfect ranking.
    assert ndcg_at_k(["a", "b", "c"], grades, k=3) == 1.0
    # Reversed: DCG = 1/log2(2) + 3/log2(3) + 7/log2(4); ideal = 7 + 3/log2(3) + 1/log2(4)
    expected = (1 + 3 / math.log2(3) + 7 / 2) / (7 + 3 / math.log2(3) + 0.5)
    assert ndcg_at_k(["c", "b", "a"], grades, k=3) == round(expected, 6)
    assert ndcg_at_k(["x", "y"], grades, k=2) == 0.0


def test_keyword_hit_rate_token_phrases_not_substring():
    assert keyword_hit_rate("issued within tenth day", ("ten",)) == 0.0
    assert keyword_hit_rate("backed up every six hours", ("six hours",)) == 1.0
    assert keyword_hit_rate("six long hours", ("six hours",)) == 0.0


def test_unknown_relevant_slug_rejected():
    index = build_hard_index()
    questions = [LabelledQuestion("anything?", ("no-such-doc",))]
    with pytest.raises(ValueError, match="no-such-doc"):
        run_evaluation(index, questions, known_doc_slugs={d.slug for d in HARD_DOCUMENTS})


def test_hard_benchmark_fails_in_measured_ways():
    report = run_evaluation(
        build_hard_index(),
        HARD_QUESTIONS,
        top_k=5,
        known_doc_slugs={d.slug for d in HARD_DOCUMENTS},
    )
    assert report.question_count == 20
    categories = {r.category for r in report.results}
    assert {
        "paraphrase",
        "synonym",
        "multi-document",
        "unanswerable",
        "ambiguous",
        "distractor",
    } <= categories
    # Well below the toy corpus: failures are the point of this benchmark.
    assert report.recall_at_k < 1.0
    assert report.keyword_hit_rate < 0.8
    unanswerable = [r for r in report.results if r.category == "unanswerable"]
    assert all(r.recall_at_k == 0.0 for r in unanswerable)  # passages returned anyway


def test_two_instances_see_each_others_ingestion(tmp_path):
    url = f"sqlite:///{tmp_path}/shared.db"
    first = RagLab(Settings(database_url=url))
    second = RagLab(Settings(database_url=url))
    first.init_db()
    second.init_db()
    first.ingest_document(slug="alpha", title="Alpha", body="Alpha bravo charlie delta.")
    assert second.search("alpha bravo", top_k=3)  # builds second's index
    first.ingest_document(slug="beta", title="Beta", body="Echo foxtrot golf hotel.")
    # Corpus version bump forces second to rebuild instead of serving stale.
    hits = second.search("echo foxtrot", top_k=3)
    assert hits and hits[0].chunk.document_slug == "beta"
