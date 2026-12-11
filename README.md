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
        H --> M[recall@k · MRR · citation<br/>precision/coverage · claim support]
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
| `precision@k` | Share of the top-k slots holding a relevant document (duplicates count once) |
| `nDCG@k` | Ranking quality with graded relevance (gain 2^grade − 1) |
| `MRR` | Mean reciprocal rank of the first relevant document (document-level: duplicate chunks count once) |
| `document_relevance_precision` | Share of citations pointing at relevant documents — document relevance only, not excerpt support |
| `claim_support_rate` | Share of answer claims supported by the cited excerpts (deterministic lexical rules + exact number match). **1.0 here by construction**: the extractive generator selects sentences directly from the cited excerpts, so this tests the evaluation infrastructure, not the ability to detect claims invented by a real generator |
| `citation_coverage` | Share of relevant documents cited at least once |
| `lexical_groundedness` | **Diagnostic only**: share of answer content tokens present in cited chunks. With the extractive generator it is 1.0 by construction and cannot distinguish a good generator from a bad one, nor see negation |
| `keyword_hit_rate` | Share of expected keywords present as normalized token phrases (not substring) |

Evaluators are substitutable (`app/evaluators.py` protocols): a semantic
evaluator can replace the lexical groundedness/claim-support rules when a
real generator exists, without changing the harness. Tests include
contradictory answers that score lexical groundedness 1.0, documenting the
limit instead of hiding it.

Runs are persisted (`eval_runs` table, full per-question detail as JSON), so
metric history is queryable and regressions are visible. Ranking is
deterministic (score desc, chunk id tie-break), so identical inputs produce
identical metrics.

On the bundled fictional corpus (6 documents about an imaginary company,
8 labelled questions, top_k=5), measured locally:

```
recall@5            1.000
precision@5         0.200
nDCG@5              1.000
MRR                 1.000
doc relevance prec  0.938
claim support rate  1.000  (by construction, see below)
citation coverage   1.000
lexical grounded.   1.000  (diagnostic only, by construction)
keyword hit rate    0.938
```

A second, harder benchmark (`--benchmark hard`: 14 larger documents, 20
questions — paraphrases, synonyms, multi-document answers, unanswerable and
ambiguous questions, lexically similar distractors) is built to fail in
measurable ways. Measured locally at top_k=5:

```
recall@5            0.850
precision@5         0.210
nDCG@5              0.783
MRR                 0.787
doc relevance prec  0.600
claim support rate  1.000  (by construction, see below)
citation coverage   0.775
lexical grounded.   1.000  (diagnostic only, by construction)
keyword hit rate    0.550
```

The failures are the point: unanswerable questions still return passages
(no abstention), a synonym question ("who leads a major outage") misses its
document entirely, and keyword hits collapse under paraphrase. These
numbers describe this fictional set only; they support no general claim.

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
python -m app.cli evaluate --benchmark hard  # harder 20-question benchmark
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
- **Light suffix stemming** so "backed"/"backs"/"backups" all meet at
  "back" (tested); deliberately not a real stemmer.
- **Corpus-version invalidation**: every ingestion bumps a `corpus_state`
  version row in the same transaction; each process checks it before
  searching and rebuilds its in-memory index when another instance changed
  the corpus (tested with two instances).

## Limitations

- No semantic search: synonyms and paraphrases with no shared vocabulary will
  miss. Embeddings would slot in behind the same index interface.
- Lexical groundedness is a diagnostic, not entailment and not evidence of
  semantic quality: the extractive generator copies sentences from the
  cited chunks, so it scores 1.0 by construction, and a contradictory
  answer ("backups are not encrypted") also scores 1.0. Claim support is
  likewise lexical rules, not a semantic judge, and it also reaches 1.0 in
  both benchmarks above for the same reason: the extractive generator
  selects sentences directly from the cited excerpts. That is a useful
  test of the evaluation infrastructure, but it does not demonstrate any
  ability to detect claims invented by a real generator — that needs a
  generator that can actually invent claims, judged by the substitutable
  evaluator interface.
- Relevance labels are document-level, not chunk-level; recall@k over chunks
  of the same document is deduplicated by slug.
- The in-memory index rebuilds wholesale when the corpus version changes;
  fine at lab scale, not a serving architecture for millions of chunks.
- Both corpora are fictional; the sample set is tiny by design and the hard
  set (14 documents, 20 questions) is still far too small for conclusions
  beyond regression-testing the harness itself.

## Tests

```bash
python -m pytest -q        # 41 tests + 2 PostgreSQL-gated: chunking, BM25, metrics,
                           # citations, evaluation harness, API end to end
ruff check app tests && ruff format --check app tests
```

CI (`.github/workflows/ci.yml`) runs lint, format check, tests, PostgreSQL
integration tests against a real Postgres service, a CLI evaluation smoke
test, and a Docker image build.
