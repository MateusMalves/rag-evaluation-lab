import pytest
from fastapi.testclient import TestClient

from app.api import create_app
from app.config import Settings
from app.services import RagLab


@pytest.fixture
def client(tmp_path):
    lab = RagLab(Settings(database_url=f"sqlite:///{tmp_path}/test.db"))
    with TestClient(create_app(lab)) as test_client:
        yield test_client


def test_health_and_seed(client):
    assert client.get("/health").json()["status"] == "ok"
    seeded = client.post("/seed")
    assert seeded.status_code == 200
    assert seeded.json()["seeded_documents"] == 6
    assert seeded.json()["indexed_chunks"] >= 6
    docs = client.get("/documents").json()
    assert {d["slug"] for d in docs} >= {"backup-policy", "deploy-process"}


def test_ingest_search_ask_flow(client):
    created = client.post(
        "/documents",
        json={
            "slug": "cache-policy",
            "title": "Cache Policy",
            "body": "The cache expires entries after fifteen minutes. "
            "Cache stampedes are prevented with request coalescing.",
        },
    )
    assert created.status_code == 201
    assert created.json()["chunks"] >= 1

    hits = client.post("/search", json={"query": "cache expires", "top_k": 3}).json()
    assert hits["hits"][0]["document_slug"] == "cache-policy"
    assert hits["hits"][0]["score"] > 0

    answer = client.post("/ask", json={"question": "When does the cache expire entries?"}).json()
    assert "fifteen minutes" in answer["answer"]
    assert answer["citations"][0]["document_slug"] == "cache-policy"
    assert "not an LLM" in answer["generator"]


def test_reingest_replaces_document(client):
    payload = {"slug": "doc", "title": "Doc", "body": "Alpha bravo charlie."}
    assert client.post("/documents", json=payload).status_code == 201
    payload["body"] = "Delta echo foxtrot golf."
    assert client.post("/documents", json=payload).status_code == 201
    docs = [d for d in client.get("/documents").json() if d["slug"] == "doc"]
    assert len(docs) == 1
    hits = client.post("/search", json={"query": "alpha bravo"}).json()
    assert hits["hits"] == []


def test_evaluation_run_persisted(client):
    client.post("/seed")
    run = client.post("/evaluations/run", json={"top_k": 5})
    assert run.status_code == 200
    body = run.json()
    assert body["run_id"] is not None
    assert body["recall_at_k"] == 1.0
    assert body["question_count"] == 8
    assert len(body["results"]) == 8

    listed = client.get("/evaluations").json()
    assert listed[0]["id"] == body["run_id"]
    fetched = client.get(f"/evaluations/{body['run_id']}").json()
    assert fetched["mrr"] == body["mrr"]
    assert client.get("/evaluations/9999").status_code == 404


def test_custom_evaluation_questions(client):
    client.post("/seed")
    run = client.post(
        "/evaluations/run",
        json={
            "top_k": 3,
            "questions": [
                {
                    "question": "How often are production databases backed up?",
                    "relevant_doc_slugs": ["backup-policy"],
                    "expected_keywords": ["six hours"],
                }
            ],
        },
    ).json()
    assert run["question_count"] == 1
    assert run["recall_at_k"] == 1.0
    assert run["keyword_hit_rate"] == 1.0


def test_validation_errors(client):
    assert (
        client.post("/documents", json={"slug": "Bad Slug!", "title": "x", "body": "y"}).status_code
        == 422
    )
    assert client.post("/search", json={"query": "x", "top_k": 0}).status_code == 422
    assert client.post("/ask", json={"question": ""}).status_code == 422
