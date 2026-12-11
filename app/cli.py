from __future__ import annotations

import argparse
import json
import sys

from app.config import Settings
from app.services import RagLab


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rag-lab", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    seed = sub.add_parser("seed", help="ingest the fictional sample corpus")
    seed.add_argument("--database-url", default=None)

    evaluate = sub.add_parser("evaluate", help="run the labelled QA evaluation")
    evaluate.add_argument("--database-url", default=None)
    evaluate.add_argument("--top-k", type=int, default=5)
    evaluate.add_argument("--seed", action="store_true", help="seed corpus first")
    evaluate.add_argument("--benchmark", choices=["sample", "hard"], default="sample")
    evaluate.add_argument("--json", action="store_true", help="print full JSON report")

    args = parser.parse_args(argv)
    settings = Settings.from_env()
    if args.database_url:
        settings = Settings(
            database_url=args.database_url,
            chunk_size_words=settings.chunk_size_words,
            chunk_overlap_words=settings.chunk_overlap_words,
            default_top_k=settings.default_top_k,
        )
    lab = RagLab(settings)
    lab.init_db()

    if args.command == "seed":
        count = lab.seed_sample_corpus()
        print(f"Seeded {count} documents, {len(lab.index())} chunks indexed.")
        return 0

    if args.seed:
        lab.seed_sample_corpus()
    if args.benchmark == "sample" and len(lab.index()) == 0:
        print(
            "No documents indexed. Run with --seed or ingest documents first.",
            file=sys.stderr,
        )
        return 2
    report, run_id = lab.evaluate(top_k=args.top_k, benchmark=args.benchmark)
    if args.json:
        print(json.dumps({"run_id": run_id, **report.to_dict()}, indent=2))
        return 0
    print(f"Evaluation run #{run_id}  (top_k={report.top_k}, questions={report.question_count})")
    print(f"  recall@{report.top_k}        {report.recall_at_k:.3f}")
    print(f"  precision@{report.top_k}     {report.precision_at_k:.3f}")
    print(f"  nDCG@{report.top_k}          {report.ndcg_at_k:.3f}")
    print(f"  MRR               {report.mrr:.3f}")
    print(f"  doc relevance prec {report.document_relevance_precision:.3f}")
    print(f"  claim support rate {report.claim_support_rate:.3f}  (by construction)")
    print(f"  citation coverage  {report.citation_coverage:.3f}")
    print(f"  lexical grounded.  {report.lexical_groundedness:.3f}  (diagnostic only)")
    print(f"  keyword hit rate   {report.keyword_hit_rate:.3f}")
    for result in report.results:
        mark = "ok " if result.recall_at_k == 1.0 else "MISS"
        print(f"  [{mark}] {result.question}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
