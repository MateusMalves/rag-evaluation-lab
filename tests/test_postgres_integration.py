import os

import pytest

from app.config import Settings
from app.corpus import LabelledQuestion
from app.services import RagLab

PG_URL = os.getenv("TEST_DATABASE_URL") or (
    os.getenv("DATABASE_URL", "") if os.getenv("DATABASE_URL", "").startswith("postgresql") else ""
)

pytestmark = [
    pytest.mark.postgres,
    pytest.mark.skipif(not PG_URL, reason="TEST_DATABASE_URL PostgreSQL not configured"),
]


@pytest.fixture
def lab():
    instance = RagLab(Settings(database_url=PG_URL))
    instance.init_db()
    return instance


def test_postgres_ingest_search_evaluate_persist(lab):
    lab.seed_sample_corpus()
    hits = lab.search("how often are databases backed up", top_k=3)
    assert hits[0].chunk.document_slug == "backup-policy"
    report, run_id = lab.evaluate(
        [
            LabelledQuestion(
                "How often are production databases backed up?", ("backup-policy",), ("six hours",)
            )
        ],
        top_k=5,
    )
    assert report.recall_at_k == 1.0
    assert run_id is not None
    stored = lab.get_eval_run(run_id)
    assert stored is not None
    assert stored.details["claim_support_rate"] == report.claim_support_rate


def test_postgres_corpus_version_across_instances(lab):
    other = RagLab(Settings(database_url=PG_URL))
    other.init_db()
    assert other.search("backup", top_k=3)
    lab.ingest_document(slug="pg-version-probe", title="Probe", body="Zebra yodel xray whiskey.")
    hits = other.search("zebra yodel", top_k=3)
    assert hits and hits[0].chunk.document_slug == "pg-version-probe"
