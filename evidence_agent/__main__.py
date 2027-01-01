"""Command-line entry point for the healthcare evidence agent."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .ingest import PubMedError, ingest
from .pmc import DEFAULT_FULL_TEXT_RECORDS, PMCError, ingest_full_text
from . import safety
from .report import (
    REPORT_CANDIDATE_K, REPORT_TOP_K, ReportError,
    format_report_text, generate_report, report_from_fixture,
)
from .retrieval import (
    CANDIDATES_PER_METHOD, DEFAULT_INDEX, DEFAULT_RECORDS, SEARCH_METHODS,
    PassageSearch, RetrievalError, build_index,
)
from .retrieval_eval import DEFAULT_QUESTIONS, evaluate_retrieval
from .scifact import DEFAULT_DATA, DEFAULT_SEED, prepare_scifact
from .verifier import VERIFIER_MODELS, CitationVerifier, TrainedVerifier, VerificationError
from .verifier_training import DEFAULT_CHECKPOINTS, DEFAULT_COMPARISON, DEFAULT_THREADS, compare_verifiers, train_verifier


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m evidence_agent",
        description="Collect and search PubMed abstracts and openly licensed PMC full text.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    ingest_parser = commands.add_parser(
        "ingest", help="search PubMed and save records locally"
    )
    ingest_parser.add_argument(
        "--query",
        required=True,
        help="PubMed search query, for example: cholesterol AND LDL",
    )
    ingest_parser.add_argument(
        "--limit", type=int, default=10, help="maximum number of papers to fetch (default: 10)"
    )

    full_text_parser = commands.add_parser(
        "ingest-full-text", help="add openly licensed PMC article bodies to a copy of the cached PubMed records",
    )
    full_text_parser.add_argument("--records", type=Path, default=DEFAULT_RECORDS)
    full_text_parser.add_argument("--output", type=Path, default=DEFAULT_FULL_TEXT_RECORDS)
    full_text_parser.add_argument("--limit", type=int, help="maximum number of PMC-linked papers to check")

    index_parser = commands.add_parser("index", help="index cached abstracts and any included article bodies with MiniLM")
    index_parser.add_argument("--records", type=Path, default=DEFAULT_RECORDS)
    index_parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX)

    search_parser = commands.add_parser("search", help="search the saved passage index")
    search_parser.add_argument("--query", required=True)
    search_parser.add_argument("--top-k", type=int, default=5)
    search_parser.add_argument(
        "--method", choices=SEARCH_METHODS, default="vector",
        help="hybrid combines vector and keyword candidates, then reranks them locally",
    )
    search_parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX)
    search_parser.add_argument(
        "--candidate-k", type=int, default=CANDIDATES_PER_METHOD,
        help="hybrid candidate depth per initial search method",
    )
    search_parser.add_argument(
        "--reranker-title", action="store_true", help="give the hybrid reranker the paper title",
    )
    search_parser.add_argument(
        "--reranker-checkpoint", type=Path, help="use an experimental trained hybrid reranker checkpoint",
    )

    evaluate_parser = commands.add_parser(
        "evaluate-retrieval", help="compare vector, TF-IDF, and hybrid search on development questions",
    )
    evaluate_parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    evaluate_parser.add_argument("--top-k", type=int, default=5)
    evaluate_parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX)

    report_parser = commands.add_parser("report", help="draft a research report with citations")
    report_input = report_parser.add_mutually_exclusive_group(required=True)
    report_input.add_argument("--claim", help="research question or claim to look up")
    report_input.add_argument("--fixture", type=Path, help="validate and render a saved draft offline")
    report_parser.add_argument("--writer", choices=("ollama",), default="ollama")
    report_source = report_parser.add_mutually_exclusive_group()
    report_source.add_argument("--index-dir", type=Path)
    report_source.add_argument("--pubmed-papers", type=int, metavar="COUNT",
                               help="retrieve this many PubMed papers on demand and check a cited report")
    report_parser.add_argument("--top-k", type=int, default=REPORT_TOP_K)
    report_parser.add_argument("--candidate-k", type=int, default=REPORT_CANDIDATE_K)
    report_parser.add_argument("--model", help="override the selected local Ollama model")
    report_parser.add_argument("--plain", action="store_true",
                               help="use the expanded corpus and a writer for general readers")
    verification = report_parser.add_mutually_exclusive_group()
    verification.add_argument("--verify", action="store_true", help="verify an offline draft fixture; automatic for research questions")
    verification.add_argument("--draft-only", action="store_true", help="return the unchecked saved-collection draft for comparison")
    report_parser.add_argument(
        "--evidence-only", action="store_true", help="quote exact study results from up to six retrieved passages",
    )
    report_parser.add_argument(
        "--extra-search", action="store_true",
        help="verify citations and allow one extra search when evidence is thin or statements are withheld",
    )
    report_parser.add_argument(
        "--format", choices=("json", "text"),
        help="display JSON or text with source links, with text as the default for --plain",
    )

    from .report_eval import DEFAULT_BENCHMARK, DEFAULT_OUTPUT

    evaluate_reports_parser = commands.add_parser("evaluate", help="compare Stage 6 reports on a frozen benchmark")
    evaluate_reports_parser.add_argument("--writer", choices=("ollama",), default="ollama")
    evaluate_reports_parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    evaluate_reports_parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    evaluation_mode = evaluate_reports_parser.add_mutually_exclusive_group()
    evaluation_mode.add_argument(
        "--evidence-only", action="store_true", help="compare verbatim evidence reports with and without extra search",
    )
    evaluation_mode.add_argument("--saved-chat", action="store_true", help="run the same workflow as the saved-collection chat")

    prepare_parser = commands.add_parser("prepare-scifact", help="build the labeled verifier training splits")
    prepare_parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    prepare_parser.add_argument("--seed", type=int, default=DEFAULT_SEED)

    train_parser = commands.add_parser("train", help="train a SciFact passage verifier")
    train_parser.add_argument("--model", choices=VERIFIER_MODELS, required=True)
    train_parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    train_parser.add_argument("--checkpoints-dir", type=Path, default=DEFAULT_CHECKPOINTS)
    train_parser.add_argument("--epochs", type=int)
    train_parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    train_parser.add_argument("--threads", type=int, default=DEFAULT_THREADS)
    train_parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    train_parser.add_argument("--smoke", action="store_true", help="try to fit six training pairs without saving a checkpoint")

    compare_parser = commands.add_parser("compare-verifiers", help="score the saved verifiers on the same SciFact splits")
    compare_parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    compare_parser.add_argument("--checkpoints-dir", type=Path, default=DEFAULT_CHECKPOINTS)
    compare_parser.add_argument("--output", type=Path, default=DEFAULT_COMPARISON)
    compare_parser.add_argument("--threads", type=int, default=DEFAULT_THREADS)

    score_parser = commands.add_parser("score-evidence", help="score a new statement and passage with a saved verifier")
    score_parser.add_argument("--checkpoint", type=Path, required=True)
    score_parser.add_argument("--statement", required=True)
    score_parser.add_argument("--passage", required=True)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        if args.command == "report" and args.draft_only and (args.extra_search or args.evidence_only or args.pubmed_papers is not None):
            raise ReportError("Use --draft-only with a saved collection or draft fixture.")
        if args.command == "ingest":
            result = ingest(query=args.query, limit=args.limit)
        elif args.command == "ingest-full-text":
            result = ingest_full_text(args.records, args.output, limit=args.limit)
        elif args.command == "index":
            result = build_index(args.records, args.index_dir)
        elif args.command == "search":
            if args.reranker_checkpoint and args.method != "hybrid":
                raise RetrievalError("Reranker checkpoints require --method hybrid.")
            hits = PassageSearch(args.index_dir, reranker_checkpoint=args.reranker_checkpoint).search(
                args.query, args.top_k, args.method,
                candidate_k=args.candidate_k, include_title=args.reranker_title,
            )
            result = {"query": args.query, "method": args.method, "results": hits}
            if args.method == "hybrid":
                result["reranker_settings"] = {
                    "candidates_per_method": max(args.candidate_k, args.top_k),
                    "include_title": args.reranker_title,
                }
                if args.reranker_checkpoint:
                    result["reranker_settings"]["checkpoint"] = str(args.reranker_checkpoint)
        elif args.command == "evaluate-retrieval":
            result = evaluate_retrieval(args.index_dir, args.questions, args.top_k)
        elif args.command == "evaluate":
            from .report_eval import evaluate_reports

            result = evaluate_reports(args.benchmark, args.output, evidence_only=args.evidence_only, saved_chat=args.saved_chat)
        elif args.command == "prepare-scifact":
            result = prepare_scifact(args.data_dir, args.seed)
        elif args.command == "train":
            result = train_verifier(
                args.model, args.data_dir, args.checkpoints_dir, epochs=args.epochs, seed=args.seed,
                threads=args.threads, device_name=args.device, smoke=args.smoke,
            )
        elif args.command == "compare-verifiers":
            result = compare_verifiers(args.data_dir, args.checkpoints_dir, args.output, threads=args.threads)
        elif args.command == "score-evidence":
            import torch

            torch.set_num_threads(DEFAULT_THREADS)
            result = TrainedVerifier(args.checkpoint).score(args.statement, args.passage)
        elif args.fixture is not None:
            if args.extra_search or args.evidence_only or args.pubmed_papers is not None:
                raise ReportError("Use --claim with --extra-search, --evidence-only, or --pubmed-papers.")
            result = report_from_fixture(args.fixture)
            if args.verify and result["statements"]:
                result = CitationVerifier().verify(result)
            else:
                result.pop("limitations", None)
        elif (route := safety.input_route(args.claim)) != "health":
            result = (safety.stop_report(args.claim, route) if route in safety.REASONS else
                      {"claim": args.claim, "status": "clarification_needed", "statements": [], "reason": safety.CLARIFY})
        elif args.pubmed_papers is not None:
            import torch

            from .live_pubmed import run_live_workflow

            torch.set_num_threads(DEFAULT_THREADS)
            result = run_live_workflow(
                args.claim, args.pubmed_papers, model=args.model, evidence_only=args.evidence_only,
                extra_search=args.extra_search, top_k=args.top_k, candidate_k=args.candidate_k,
            )
        elif not args.draft_only:
            import torch

            from .workflow import run_workflow

            torch.set_num_threads(DEFAULT_THREADS)
            result = run_workflow(
                args.claim, args.index_dir, top_k=args.top_k, candidate_k=args.candidate_k,
                model=args.model, plain=args.plain, extra_search=args.extra_search,
                evidence_only=args.evidence_only,
            )
        else:
            result = generate_report(
                args.claim, args.index_dir, top_k=args.top_k, candidate_k=args.candidate_k,
                model=args.model, plain=args.plain,
            )
        if args.command == "report" and args.claim and result["status"] not in safety.REASONS:
            show_json = (args.format or ("text" if args.plain else "json")) == "json"
            result = safety.review_answer(result, include_diagnostics=show_json)
    except (PMCError, PubMedError, ReportError, RetrievalError, VerificationError, OSError) as exc:
        print(f"{args.command.capitalize()} failed: {exc}", file=sys.stderr)
        return 1
    if args.command == "report" and (args.format or ("text" if args.plain else "json")) == "text":
        print(format_report_text(result, plain=args.plain))
        return 0
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
