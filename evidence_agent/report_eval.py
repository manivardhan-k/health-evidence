"""Run paired Stage 6 report comparisons on a frozen PubMed snapshot."""

from __future__ import annotations

import hashlib
import sys
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from time import perf_counter

import requests
from langsmith import tracing_context
from pydantic import BaseModel, Field, ValidationError

from .bioasq import write_json
from .question import analyze_question
from .report import (
    BRIEF_PLAIN_INSTRUCTIONS, DEFAULT_MODEL, DETAILED_OUTPUT_TOKENS, EVIDENCE_SELECTION_INSTRUCTIONS, OLLAMA_CHAT,
    PLAIN_INSTRUCTIONS, PLAIN_OLLAMA_OPTIONS,
    PUBLIC_INDEX, REPORT_CANDIDATE_K, ReportError, _answer_depth, _ollama_draft, _ollama_select_evidence,
    _plain_instructions,
)
from .retrieval import PassageSearch
from .verifier import CitationVerifier
from .verifier_training import DEFAULT_THREADS
from .workflow import EXTRA_SEARCH_LIMIT, FOLLOWUP_TERMS, REPORT_KEYWORD_METHOD, _add_publication_types, build_workflow, run_workflow

DEFAULT_BENCHMARK = Path("data/benchmark.jsonl")
DEFAULT_OUTPUT = Path("artifacts/runs/stage6-reports.json")


class ExpectedFinding(BaseModel):
    finding: str = Field(min_length=1)
    passage_ids: list[str] = Field(min_length=1)


class BenchmarkQuestion(BaseModel):
    id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    expected: list[ExpectedFinding]


def _ollama_models(endpoint: str) -> list[dict]:
    with requests.Session() as session:
        session.trust_env = False
        try:
            response = session.get(f"{OLLAMA_CHAT.rsplit('/', 1)[0]}/{endpoint}", timeout=5)
            response.raise_for_status()
            return response.json()["models"]
        except (requests.RequestException, ValueError, KeyError) as exc:
            raise ReportError("Could not read local Ollama model information.") from exc


def evaluate_reports(benchmark: Path, output: Path, *, evidence_only: bool = False, saved_chat: bool = False) -> dict:
    """Save the exact same first draft before and after checking it."""
    if output.exists():
        raise ReportError(f"{output} already exists. Pick a new --output path for this run.")
    raw = benchmark.read_bytes()
    try:
        questions = [BenchmarkQuestion.model_validate_json(line) for line in raw.splitlines() if line.strip()]
    except ValidationError as exc:
        raise ReportError(f"Invalid benchmark question in {benchmark}.") from exc
    if not questions or len({item.id for item in questions}) != len(questions):
        raise ReportError("The benchmark needs questions with unique IDs.")

    index = PassageSearch(PUBLIC_INDEX)
    known_ids = {pid for item in questions for finding in item.expected for pid in finding.passage_ids}
    if known_ids:
        found = index._collection().get(ids=sorted(known_ids), include=[])
        if set(found["ids"]) != known_ids:
            raise ReportError("Some benchmark evidence IDs are missing from the public index.")
    model = DEFAULT_MODEL
    tags = _ollama_models("tags")
    writer = next((tag for tag in tags if tag["name"] == model), None)
    if writer is None:
        raise ReportError(f"Local Ollama model {model!r} is unavailable.")

    import torch

    torch.set_num_threads(DEFAULT_THREADS)
    @cache
    def get_checker() -> CitationVerifier:
        return CitationVerifier()
    hits_by_id = {}
    model_calls = []

    @cache
    def search(query: str, count: int) -> list[dict]:
        if FOLLOWUP_TERMS in query:
            hits = index.search_multi([query], count, candidate_k=REPORT_CANDIDATE_K, include_title=True,
                                      expand_siblings=False, keyword_method=REPORT_KEYWORD_METHOD)
        else:
            analysis = analyze_question(query)
            hits = index.search_multi(
                analysis.search_queries, count, candidate_k=REPORT_CANDIDATE_K,
                include_title=True, expand_siblings=True, keyword_method=REPORT_KEYWORD_METHOD,
            )
        hits_by_id.update((hit["passage_id"], hit) for hit in hits)
        return hits

    @cache
    def ask(kind: str, question: str, ids: tuple[str, ...]) -> str | dict:
        passages = [hits_by_id[pid] for pid in ids]
        call = {"kind": kind, "passage_ids": list(ids)}
        model_calls.append(call)
        if kind == "select_evidence":
            return _ollama_select_evidence(question, passages, model, usage=call)
        depth = _answer_depth(analyze_question(question))
        call["answer_depth"] = depth
        return _ollama_draft(
            question, passages, model, instructions=_plain_instructions(depth), options=PLAIN_OLLAMA_OPTIONS,
            keep_alive=0, usage=call, answer_depth=depth,
        )

    def draft(question: str, passages: list[dict]) -> str | dict:
        return ask("draft", question, tuple(hit["passage_id"] for hit in passages))

    def select(question: str, passages: list[dict]) -> str | dict:
        return ask("select_evidence", question, tuple(hit["passage_id"] for hit in passages))

    modes = {} if saved_chat else {
        "citation_check": build_workflow(
            search, draft, get_checker, top_k=EXTRA_SEARCH_LIMIT, extra_search=False,
        ),
        "verified": build_workflow(
            search, draft, get_checker, top_k=EXTRA_SEARCH_LIMIT, extra_search=False,
            select_evidence=select,
        ),
        "verified_extra_search": build_workflow(
            search, draft, get_checker, top_k=EXTRA_SEARCH_LIMIT, extra_search=True,
            select_evidence=select,
        ),
    } if not evidence_only else {
        "evidence_only": build_workflow(
            search, select, get_checker, top_k=EXTRA_SEARCH_LIMIT, extra_search=False, evidence_only=True,
        ),
        "evidence_only_extra_search": build_workflow(
            search, select, get_checker, top_k=EXTRA_SEARCH_LIMIT, extra_search=True, evidence_only=True,
        ),
    }
    run = {
        "started_at_utc": datetime.now(UTC).isoformat(),
        "benchmark": str(benchmark.resolve()),
        "benchmark_sha256": hashlib.sha256(raw).hexdigest(),
        "index": index.index,
        "evaluation_mode": "saved_chat" if saved_chat else "workflow_comparison",
        "keyword_method": REPORT_KEYWORD_METHOD,
        "writer": {"model": model, "digest": writer["digest"], "options": PLAIN_OLLAMA_OPTIONS,
                   "detailed_num_predict": DETAILED_OUTPUT_TOKENS},
        "draft_instructions_sha256": hashlib.sha256(PLAIN_INSTRUCTIONS.encode()).hexdigest(),
        "brief_instructions_sha256": hashlib.sha256(BRIEF_PLAIN_INSTRUCTIONS.encode()).hexdigest(),
        "selection_instructions_sha256": hashlib.sha256(EVIDENCE_SELECTION_INSTRUCTIONS.encode()).hexdigest(),
        "threads": DEFAULT_THREADS,
        "passages_per_draft": EXTRA_SEARCH_LIMIT,
        "candidates_per_search_method": REPORT_CANDIDATE_K,
        "loaded_models_before": [item["name"] for item in _ollama_models("ps")],
        "cases": [],
    }
    print(f"Running {len(questions)} Stage 6 questions in sequence.", file=sys.stderr, flush=True)
    start = perf_counter()
    with tracing_context(enabled=False):
        for item in questions:
            case_start = perf_counter()
            reports = {}
            if saved_chat:
                try:
                    reports["saved_chat"] = run_workflow(item.question, top_k=EXTRA_SEARCH_LIMIT, plain=True)
                except ReportError as exc:
                    reports["saved_chat"] = {"error": str(exc)}
            for name, graph in modes.items():
                try:
                    result = graph.invoke({"claim": item.question})["report"]
                    reports[name] = _add_publication_types(result, index.index)
                    attempts = result["workflow"]["attempts"]
                    if name == "citation_check" and attempts:
                        reports["draft"] = attempts[0]["draft"]
                except ReportError as exc:
                    reports[name] = {"error": str(exc)}
            run["cases"].append({
                **item.model_dump(), "reports": reports,
                **({} if saved_chat else {"model_calls": list(model_calls)}),
                "elapsed_seconds": round(perf_counter() - case_start, 2),
            })
            write_json(output, run)
            statuses = ", ".join(f"{name}={report.get('status', 'error')}" for name, report in reports.items())
            print(f"{item.id} {statuses}", file=sys.stderr, flush=True)
            search.cache_clear()
            ask.cache_clear()
            hits_by_id.clear()
            model_calls.clear()
    run["elapsed_seconds"] = round(perf_counter() - start, 2)
    run["loaded_models_after"] = [item["name"] for item in _ollama_models("ps")]
    write_json(output, run)
    return {"questions": len(questions), "output": str(output.resolve()), "seconds": run["elapsed_seconds"]}
