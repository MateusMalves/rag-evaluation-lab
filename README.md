# RAG Evaluation Lab

A retrieval-augmented generation **evaluation** lab that runs at zero cost:
deterministic BM25 retrieval implemented from scratch, an extractive mock
generator with citations, and a labelled QA harness that measures retrieval
and citation quality end to end.

> **Honest scope:** there is no LLM and no embedding model here, paid or
> otherwise. The generator stitches together the most relevant sentences from
> retrieved chunks. The point of the project is the part most RAG demos skip:
> measuring whether retrieval and citations are actually good, with numbers
> you can regression-test. Swapping in a real model means implementing one
> `generate(question, hits)` signature; the harness does not change.

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion
        D[Documents] --> C[Sentence-aware chunking<br/>word budget + overlap]
        C --> DB[(SQLite / PostgreSQL<br/>documents, chunks, eval_runs)]
    end
    subgraph Query
        Q[Question] --> R[BM25 index<br/>pure Python, deterministic]
        DB --> R
        R -->|top-k hits + scores| G[Extractive generator<br/>mock, not an LLM]
        G --> A[Answer with<br/>chunk citations]
    end
    subgraph Evaluation
        LQ[Labelled QA set<br/>relevant doc slugs] --> H[Harness]
        H --> R
        H --> M[recall@k · MRR · citation<br/>precision/coverage · groundedness]
        M --> DB
    end
    API[FastAPI service] --> Q
    CLI[CLI: seed / evaluate] --> H
```

## How evaluation works

Each labelled question declares which documents are relevant. For every
question the harness retrieves top-k chunks, generates a cited answer, and
computes:

| Metric | Meaning |
|---|---|
| `recall@k` | Share of relevant documents present in the top-k retrieved chunks |
| `MRR` | Mean reciprocal rank of the first relevant document |
| `citation_precision` | Share of citations pointing at relevant documents |
| `citation_coverage` | Share of relevant documents cited at least once |
| `groundedness` | Lexical heuristic: share of answer content tokens present in cited chunks (a proxy, **not** semantic faithfulness) |
| `keyword_hit_rate` | Share of expected answer keywords actually present |

Runs are persisted (`eval_runs` table, full per-question detail as JSON), so
metric history is queryable and regressions are visible. Ranking is
deterministic (score desc, chunk id tie-break), so identical inputs produce
identical metrics.

On the bundled fictional corpus (6 documents about an imaginary company,
8 labelled questions, top_k=5), measured locally:

```
recall@5            1.000
MRR                 1.000
citation precision  1.000
citation coverage   1.000
groundedness        1.000  (lexical heuristic)
keyword hit rate    0.938
```

These numbers say the harness works on a toy corpus, nothing more. The
interesting use is pointing it at a real corpus with real labels and watching
which metric moves when chunking, k, or the retriever changes. One real
finding from building this: without a relative score floor in the generator,
weak hits sharing a generic term ("production") polluted citations and
citation precision dropped to 0.729; the floor restored it to 1.000.

## Run it

Without Docker (SQLite):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
python -m app.cli evaluate --seed          # seed corpus + run evaluation
python -m app.cli evaluate --json          # full per-question report
uvicorn app.main:app --reload              # API on http://localhost:8000
```

With Docker (API + PostgreSQL):

```bash
docker compose up --build
curl -X POST localhost:8000/seed
curl -X POST localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "How often are production databases backed up?"}'
curl -X POST localhost:8000/evaluations/run -H 'content-type: application/json' \
  -d '{"top_k": 5}'
```

Endpoints: `GET /health`, `POST /seed`, `POST|GET /documents`,
`POST /search`, `POST /ask`, `POST /evaluations/run`,
`GET /evaluations`, `GET /evaluations/{id}`. Custom labelled questions can be
posted to `/evaluations/run`.

## Design decisions

- **BM25 from scratch** (Okapi, k1=1.5, b=0.75) instead of a vector store:
  transparent scores, no model download, reproducible evaluation.
- **Sentence-aware chunking** with word budget and overlap; over-long
  sentences hard-split. Chunk size/overlap are env-configurable because they
  are the first knobs an evaluation should sweep.
- **Extractive generation with a relative score floor** (hits below 50% of
  the top score cannot be cited) to protect citation precision.
- **SQLAlchemy storage** for documents, chunks and eval runs; SQLite locally,
  PostgreSQL via `DATABASE_URL` (Compose wires it up).
- **Light suffix stemming** so "backed"/"backs"/"backups" meet; deliberately
  not a real stemmer.

## Limitations

- No semantic search: synonyms and paraphrases with no shared vocabulary will
  miss. Embeddings would slot in behind the same index interface.
- Groundedness is lexical overlap, not entailment; an answer can score 1.0
  and still misread its citations (the extractive generator cannot, by
  construction, but a real LLM could — which is why the metric exists).
- Relevance labels are document-level, not chunk-level; recall@k over chunks
  of the same document is deduplicated by slug.
- The in-memory index rebuilds from the database on change; fine at lab
  scale, not a serving architecture for millions of chunks.
- Sample corpus and questions are fictional and tiny by design.

## Tests

```bash
python -m pytest -q        # 31 tests: chunking, BM25 ranking, metric math,
                           # citations, evaluation harness, API end to end
ruff check app tests && ruff format --check app tests
```

CI (`.github/workflows/ci.yml`) runs lint, format check, tests, a CLI
evaluation smoke test, and a Docker image build.
