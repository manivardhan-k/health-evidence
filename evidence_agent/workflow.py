"""Run retrieval, drafting, and citation verification with LangGraph."""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langsmith import tracing_context

from .adjustments import adjusted_endpoint, adjustment_terms, supports_adjustment
from .citation_review import DEFAULT_EVIDENCE_REVIEWER
from .paper_details import DETAIL_REQUEST, paper_reader
from .plain_language import (
    explain_selected_findings, qualify_findings, recover_plain_findings, review_answer_quotes, review_relevance,
)
from .question import analyze_question, prevalence_finding, prevalence_question
from .report import (
    DETAILED_FINDING_LIMIT, EVERYDAY_INSTRUCTIONS, EXCERPT_REWRITE_INSTRUCTIONS, INSTRUCTIONS, PLAIN_OLLAMA_OPTIONS,
    PUBLIC_INDEX, REPORT_CANDIDATE_K, REPORT_TOP_K,
    ReportError, _answer_depth, _ollama_draft, _ollama_select_evidence, _part_key, _plain_instructions, _reconcile_unanswered_parts,
    _resolve_draft, _resolve_evidence_selection, _writer_model,
)
from .retrieval import DEFAULT_INDEX, PassageSearch, _read_records
from .study_reader import select_windows, study_windows
from .study_scope import StudyScope, study_setup
from .verifier import CitationVerifier

EXTRA_SEARCH_LIMIT = 8
REPORT_KEYWORD_METHOD = "bm25"
FOLLOWUP_TERMS = "no difference no significant effect"
STUDY_TYPES = (
    "Systematic Review", "Meta-Analysis", "Randomized Controlled Trial", "Clinical Trial",
    "Observational Study", "Practice Guideline", "Guideline", "Case Reports", "Review",
)


class DraftAttempt(TypedDict):
    kind: Literal["draft", "excerpt"]
    passage_ids: list[str]
    draft: dict
    checked: dict


class WorkflowState(TypedDict, total=False):
    claim: str
    question_analysis: dict
    passages: list[dict]
    searches: list[dict]
    retry_reasons: list[str]
    steps: list[str]
    draft: dict
    attempts: list[DraftAttempt]
    revision: dict
    report: dict


def _prefer_reviewed_comparison(report: dict) -> dict:
    """Keep a reviewed comparison over a redundant inference from paper context."""
    trace = report["workflow"]
    question = trace.get("question_analysis", {})
    if (not trace.get("merged_fallback") or question.get("intent") != "comparison"
            or question.get("is_multipart")):
        return report
    reviewed = {q["statement"] for q in trace.get("quote_reviews", []) if q["decision"] == "answers"}
    findings = report["statements"]
    if not any(s.get("verbatim") and s.get("quote_for_question") == report["claim"]
               and s["statement"] in reviewed for s in findings):
        return report
    # A title may identify the intervention without identifying both arms.
    # Preserve any prose with direct passage support, including duplicate verdicts.
    inferred, direct = set(), set()
    for verdict in report.get("verification", {}).get("verdicts", []):
        if verdict["kept"]:
            for citation in verdict["citations"]:
                if citation["label"] == "SUPPORTED":
                    direct.add(verdict["statement"])
                elif citation.get("combined_paper_support"):
                    inferred.add(verdict["statement"])
    omit = inferred - direct
    kept = [s for s in findings if s.get("verbatim") or s["statement"] not in omit]
    if len(kept) == len(findings):
        return report
    return {**report, "statements": kept,
            "workflow": {**trace, "comparison_paraphrases_omitted": len(findings) - len(kept)}}


def _select_best_attempt(
    attempts: list[DraftAttempt], *, evidence_only: bool, finding_limit: int = 3,
) -> tuple[int, dict, bool]:
    """Choose the best verified attempt, or merge recovered excerpts into a partially verified draft."""
    if not attempts:
        raise ValueError("attempts must be non-empty")

    # If the initial plain-language draft kept some statements and had others withheld,
    # and a subsequent verbatim excerpt attempt recovered findings from new passages, merge them
    # instead of discarding the readable verified draft.
    if not evidence_only and len(attempts) >= 2:
        first_draft = next((i for i, a in enumerate(attempts) if a["kind"] == "draft" and a["checked"]["statements"]), None)
        excerpt_idx = next(
            (i for i in reversed(range(len(attempts))) if attempts[i]["kind"] == "excerpt" and attempts[i]["checked"]["statements"]),
            None,
        )
        if first_draft is not None and excerpt_idx is not None and excerpt_idx > first_draft:
            draft_checked = attempts[first_draft]["checked"]
            excerpt_checked = attempts[excerpt_idx]["checked"]
            draft_withheld = (draft_checked.get("verification") or {}).get("statements_withheld", 0)
            if (draft_withheld == 0 and not draft_checked.get("partial")
                    and len(excerpt_checked["statements"]) <= len(draft_checked["statements"])):
                return first_draft, draft_checked, False
            draft_pids = {
                c.get("passage_id")
                for stmt in draft_checked["statements"]
                for c in stmt["citations"]
            }
            covered_parts = {
                _part_key(part) for stmt in draft_checked["statements"] for part in stmt.get("question_parts", [])
            }
            extra_excerpts = []
            seen_texts = {stmt["statement"] for stmt in draft_checked["statements"]}
            for stmt in excerpt_checked["statements"]:
                parts = {_part_key(part) for part in stmt.get("question_parts", [])}
                if stmt["statement"] in seen_texts:
                    continue
                if parts:
                    if parts <= covered_parts:
                        continue
                elif any(c.get("passage_id") in draft_pids for c in stmt["citations"]):
                    continue
                extra_excerpts.append(stmt)
                covered_parts.update(parts)
                seen_texts.add(stmt["statement"])
            # Matching the source wording isn't a relevance decision. Several
            # quotes for an already covered part must not displace its verified
            # answer just because the quote attempt has a higher item count.
            if not extra_excerpts:
                return first_draft, draft_checked, False
            if len(draft_checked["statements"]) < finding_limit:
                merged_statements = [*draft_checked["statements"], *extra_excerpts][:finding_limit]
                merged = {**draft_checked, "statements": merged_statements}
                merged = _reconcile_unanswered_parts(merged, excerpt_checked)
                return first_draft, merged, True

    # Otherwise prefer the attempt with the most retained supported statements;
    # on a tie, prefer a readable draft over raw excerpts unless evidence_only is requested.
    non_empty = [i for i, a in enumerate(attempts) if a["checked"]["statements"]]
    if not non_empty:
        return len(attempts) - 1, attempts[-1]["checked"], False

    def rank(idx: int) -> tuple[int, int, int]:
        attempt = attempts[idx]
        count = len(attempt["checked"]["statements"])
        kind_pref = 1 if (attempt["kind"] == "draft" and not evidence_only) else 0
        return (count, kind_pref, idx)

    best_idx = max(non_empty, key=rank)
    return best_idx, attempts[best_idx]["checked"], False


def build_workflow(
    search: Callable[[str, int], list[dict]],
    write_draft: Callable[[str, list[dict]], str | dict],
    get_checker: Callable[[], CitationVerifier],
    *,
    top_k: int,
    extra_search: bool,
    select_evidence: Callable[[str, list[dict]], str | dict] | None = None,
    evidence_only: bool = False,
    finding_filter: Callable[[dict], bool] | None = None,
    recover_answers: bool = False,
    finding_limit: int = 3,
):
    """Compile the graph with injectable retrieval, writer, and verifier functions."""
    if top_k < 1:
        raise ReportError("Use a positive number of passages.")
    limit = min(top_k, EXTRA_SEARCH_LIMIT) if extra_search or evidence_only or recover_answers else top_k

    def retrieve(state: WorkflowState) -> dict:
        claim = state["claim"]
        analysis = analyze_question(claim)
        passages = list({hit["passage_id"]: hit for hit in search(claim, limit)}.values())[:limit]
        distinct_papers = len({hit["pmid"] for hit in passages})
        entry = {
            "query": claim, "passage_ids": list(dict.fromkeys(
                pid for hit in passages for pid in hit.get("source_passage_ids", [hit["passage_id"]])
            )),
            "distinct_papers": distinct_papers, "reasons": [],
        }
        reasons = []
        if extra_search and passages:
            if distinct_papers < 3:
                reasons.append("fewer_than_three_papers")
            if not analysis.is_question:
                scores = get_checker().score_pairs([(hit["text"], claim) for hit in passages])
                entry["input_claim_verdicts"] = [
                    {"passage_id": hit["passage_id"], **score}
                    for hit, score in zip(passages, scores, strict=True)
                ]
                if not any(score["label"] == "CONTRADICTED" for score in scores):
                    reasons.append("no_contradicting_evidence_found")
        return {
            "question_analysis": analysis.model_dump(),
            "passages": passages, "searches": [entry], "retry_reasons": reasons,
            "steps": ["retrieve"], "attempts": [],
        }

    def after_retrieve(state: WorkflowState) -> Literal["retrieve_more", "draft", "render"]:
        if not state["passages"]:
            return "render"
        return "retrieve_more" if state["retry_reasons"] else "draft"

    def retrieve_more(state: WorkflowState) -> dict:
        analysis = state.get("question_analysis") or {}
        expansions = analysis.get("clinical_expansions") or {}
        reasons = state["retry_reasons"]
        base = state["claim"].rstrip("?.! ")
        recovering = "no_supported_finding" in reasons
        if recovering:
            terms = " ".join(dict.fromkeys(expansions.values()))
            query = f"{base} study results {terms}".strip()
        elif (
            expansions
            and "no_contradicting_evidence_found" not in reasons
            and any(r in reasons for r in ("draft_statements_withheld", "draft_found_too_little_evidence"))
        ):
            extra_terms = " ".join(dict.fromkeys(expansions.values()))
            query = f"{base} {extra_terms} {FOLLOWUP_TERMS}"
        else:
            query = f"{base} {FOLLOWUP_TERMS}"
        hits = list({hit["passage_id"]: hit for hit in search(query, 2 * limit if recovering else limit)}.values())
        previous = state["passages"]
        previous_ids = {hit["passage_id"] for hit in previous}
        unused = [hit for hit in hits if hit["passage_id"] not in previous_ids]
        if recovering:
            previous_papers = {hit["pmid"] for hit in previous}
            new_hits = sorted(unused, key=lambda hit: hit["pmid"] in previous_papers)[:limit]
            context = new_hits + previous[:limit - len(new_hits)]
        else:
            reserve = min(2, max(1, limit - 1))
            new_slots = max(reserve, limit - len(previous))
            new_hits = unused[:new_slots]
            context = previous[:limit - len(new_hits)] + new_hits
        entry = {
            "query": query, "passage_ids": [hit["passage_id"] for hit in hits],
            "distinct_papers": len({hit["pmid"] for hit in hits}),
            "reasons": state["retry_reasons"],
            "added_passage_ids": [hit["passage_id"] for hit in new_hits],
        }
        return {
            "passages": context, "searches": [*state["searches"], entry],
            "retry_reasons": [], "steps": [*state["steps"], "retrieve_more"],
        }

    def after_followup(state: WorkflowState) -> Literal["draft", "render"]:
        if state["attempts"] and not state["searches"][-1]["added_passage_ids"]:
            return "render"
        return "draft"

    def draft(state: WorkflowState) -> dict:
        claim, passages = state["claim"], state["passages"]
        resolve = _resolve_evidence_selection if evidence_only else _resolve_draft
        return {
            "draft": resolve(claim, passages, write_draft(claim, passages)),
            "steps": [*state["steps"], "draft"],
        }

    def verify(state: WorkflowState) -> dict:
        candidate = state["draft"]
        checked = get_checker().verify(candidate) if candidate["statements"] else candidate
        if checked["statements"] and checked.get("verification"):
            withheld_parts = [
                part for item, verdict in zip(candidate["statements"], checked["verification"]["verdicts"], strict=True)
                if not verdict["kept"] for part in item.get("question_parts", [])
            ]
            if withheld_parts:
                checked = _reconcile_unanswered_parts(checked, {"unanswered_parts": withheld_parts})
        if finding_filter is not None and checked["statements"]:
            findings = [item for item in checked["statements"] if finding_filter(item)]
            if len(findings) < len(checked["statements"]):
                papers = {c["pmid"] for item in findings for c in item["citations"]}
                checked = {
                    **checked, "statements": findings,
                    "scope_withheld": len(checked["statements"]) - len(findings),
                    "limitations": [
                        item for item in checked.get("limitations", [])
                        if all(c["pmid"] in papers for c in item["citations"])
                    ],
                }
                if not findings:
                    checked.update(status="insufficient_evidence", reason="The findings did not match the question's scope.")
        attempt = {
            "kind": "excerpt" if evidence_only or state["steps"][-1] == "select_evidence" else "draft",
            "passage_ids": [hit["passage_id"] for hit in state["passages"]],
            "draft": candidate, "checked": checked,
        }
        reasons = []
        if recover_answers and len(state["searches"]) == 1 and not checked["statements"]:
            reasons.append("no_supported_finding")
        elif extra_search and len(state["searches"]) == 1:
            if not candidate["statements"]:
                reasons.append("draft_found_too_little_evidence")
            elif len(checked["statements"]) < len(candidate["statements"]):
                reasons.append("draft_statements_withheld")
        return {
            "attempts": [*state["attempts"], attempt], "retry_reasons": reasons,
            "steps": [*state["steps"], "verify"],
        }

    def after_verify(state: WorkflowState) -> Literal["select_evidence", "retrieve_more", "render"]:
        checked = state["attempts"][-1]["checked"]
        verification = checked.get("verification") or {}
        analysis = state.get("question_analysis") or {}
        parts = {_part_key(part) for part in analysis.get("sub_questions", [])}
        covered = {_part_key(part) for item in checked["statements"] for part in item.get("question_parts", [])}
        incomplete_multipart = verification and analysis.get("is_multipart") and (
            not parts.issubset(covered) if covered & parts else len(checked["statements"]) < len(parts)
        )
        missing_finding = (finding_filter is not None or recover_answers) and not checked["statements"]
        if select_evidence is not None and "revision" not in state:
            if verification.get("statements_withheld") or missing_finding or incomplete_multipart:
                return "select_evidence"
        return "retrieve_more" if state["retry_reasons"] else "render"

    def select(state: WorkflowState) -> dict:
        checked = state["attempts"][-1]["checked"]
        verification = checked.get("verification") or {}
        if verification.get("statements_withheld"):
            reason = "finding_withheld"
        elif not checked["statements"]:
            reason = "no_supported_finding"
        else:
            reason = "multipart_question"
        revision = {"reason": reason}
        updated = {"revision": revision, "steps": [*state["steps"], "select_evidence"]}
        try:
            selected = select_evidence(state["claim"], state["passages"])
            updated["draft"] = _resolve_evidence_selection(state["claim"], state["passages"], selected)
        except ReportError as exc:
            revision["error"] = str(exc)
        return updated

    def after_revision(state: WorkflowState) -> Literal["verify", "retrieve_more", "render"]:
        if "error" not in state["revision"]:
            return "verify"
        return "retrieve_more" if state["retry_reasons"] else "render"

    def render(state: WorkflowState) -> dict:
        attempts = state["attempts"]
        merged_fallback = False
        if attempts:
            attempt_index, result, merged_fallback = _select_best_attempt(
                attempts, evidence_only=evidence_only, finding_limit=finding_limit,
            )
            final_attempt = attempt_index + 1
            passages_sent = len(attempts[attempt_index]["passage_ids"])
        else:
            result = _resolve_draft(state["claim"], [], {"answerable": False, "statements": []})
            final_attempt, passages_sent = None, 0
        workflow = {
            "mode": "evidence_only" if evidence_only else ("extra_search" if extra_search else "verification"),
            "steps": [*state["steps"], "render"],
            "search_rounds": len(state["searches"]), "searches": state["searches"],
            "passage_limit": limit, "final_attempt": final_attempt, "passages_sent": passages_sent,
            "attempts": [
                {
                    "kind": attempt["kind"], "passage_ids": attempt["passage_ids"], "draft": attempt["draft"],
                    "verification": attempt["checked"].get("verification"),
                    "retained_statements": len(attempt["checked"]["statements"]),
                    **(
                        {"scope_withheld": attempt["checked"]["scope_withheld"]}
                        if "scope_withheld" in attempt["checked"] else {}
                    ),
                }
                for attempt in attempts
            ],
        }
        if state.get("question_analysis"):
            workflow["question_analysis"] = state["question_analysis"]
        if merged_fallback:
            workflow["merged_fallback"] = True
        if "revision" in state:
            workflow["revision"] = state["revision"]
        return {"report": {**result, "workflow": workflow}}

    graph = StateGraph(WorkflowState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("retrieve_more", retrieve_more)
    graph.add_node("draft", draft)
    graph.add_node("verify", verify)
    graph.add_node("select_evidence", select)
    graph.add_node("render", render)
    graph.add_edge(START, "retrieve")
    graph.add_conditional_edges("retrieve", after_retrieve)
    graph.add_conditional_edges("retrieve_more", after_followup)
    graph.add_edge("draft", "verify")
    graph.add_conditional_edges("verify", after_verify)
    graph.add_conditional_edges("select_evidence", after_revision)
    graph.add_edge("render", END)
    return graph.compile()


def _saved_records(index: dict) -> dict:
    if not index.get("records_file"):
        return {}
    try:
        raw = Path(index["records_file"]).read_bytes()
    except OSError:
        return {}
    if hashlib.sha256(raw).hexdigest() != index["records_sha256"]:
        return {}
    return _read_records(raw)


def _add_publication_types(report: dict, index: dict, *, records: dict | None = None) -> dict:
    if records is None:
        records = _saved_records(index)
    if not records:
        return report
    statements = []
    for item in report["statements"]:
        citations = []
        for citation in item["citations"]:
            record = records.get(citation["pmid"], {})
            types = record.get("publication_types")
            updated = dict(citation)
            if isinstance(types, list) and all(isinstance(value, str) for value in types):
                updated["publication_types"] = types
                study_type = next((kind for kind in STUDY_TYPES if kind in types), None)
                if study_type:
                    updated["study_type"] = study_type
            pub_date = record.get("publication_date")
            if isinstance(pub_date, str) and pub_date.strip():
                updated["publication_date"] = pub_date.strip()
            citations.append(updated)
        statements.append({**item, "citations": citations})
    return {**report, "statements": statements}


_STUDY_REFERENCE = re.compile(
    r"\b(?:trial|study|cohort|experiment|meta[- ]analysis|systematic review)\b"
    r"|\bthe (?:[\w-]+\s+){0,6}(?:review|overview)\b"
    r"|\b(?:compared (?:with|to)|versus|vs\.?) (?:a |the )?placebo\b"
    r"|\b(?:PMID\s*:?\s*\d+|(?:NCT|ISRCTN)[ -]?\d{8})\b", re.I,
)


def _is_study_lookup(question: str) -> bool:
    """Route a single study or a specific placebo comparison to quoted evidence."""
    if re.search(r"\b(?:across|several|multiple|different|compare (?:the )?(?:two|these)) "
                 r"(?:studies|trials|cohorts|reviews)\b", question, re.I):
        return False
    return bool(_STUDY_REFERENCE.search(question))


def _single_report(selection: dict, passages: list[dict]) -> dict:
    """Keep a single-study answer on one report, preserving missing parts as gaps."""
    papers = {p["passage_id"]: p["pmid"] for p in passages}
    findings = selection["statements"]
    chosen = {papers[pid] for item in findings for pid in item["passage_ids"]}
    if len(chosen) < 2:
        return selection
    # The retriever's first selected report breaks ties independently of the
    # order the model listed the question parts in.
    primary = next(p["pmid"] for p in passages if p["pmid"] in chosen)
    kept, gaps = [], list(selection.get("unanswered_parts", []))
    for item in findings:
        if all(papers[pid] == primary for pid in item["passage_ids"]):
            kept.append(item)
        else:
            gaps.extend(item.get("question_parts", []))
    return {**selection, "statements": kept, "answerable": bool(kept), "partial": True,
            "unanswered_parts": list(dict.fromkeys(gaps))[:3]}


def run_workflow(
    claim: str,
    index_dir: Path | None = None,
    *,
    top_k: int = REPORT_TOP_K,
    candidate_k: int = REPORT_CANDIDATE_K,
    model: str | None = None,
    plain: bool = False,
    evidence_first: bool = False,
    extra_search: bool = False,
    evidence_only: bool = False,
    evidence_instructions: str = "",
    fetch_pmc: bool = False,
    preferred_pmid: str | None = None,
    finding_filter: Callable[[dict], bool] | None = None,
    get_checker: Callable[[], CitationVerifier] | None = None,
) -> dict:
    claim = claim.strip()
    if not claim:
        raise ReportError("Provide a non-empty research question or claim.")
    index_dir = index_dir or (PUBLIC_INDEX if plain else DEFAULT_INDEX)
    index = PassageSearch(index_dir)
    if index.index.get("full_text_passages"):
        index.restrict_to_abstracts()
    analysis = analyze_question(claim)
    # The user's choice determines how answers are produced. Recognizing
    # a study only determines whether all findings must share one report.
    source_first = evidence_first and plain and not evidence_only
    lookup = plain and (source_first or not fetch_pmc) and _is_study_lookup(claim)

    @cache
    def saved_records() -> dict:
        return _saved_records(index.index)

    @cache
    def paper_passages(pmid: str) -> list[dict]:
        parts = index.get_paper_passages(pmid)
        if source_first:
            abstract = saved_records().get(pmid, {}).get("abstract", "")
            return study_windows(parts, abstract)
        return parts

    @cache
    def setup(pmid: str) -> list[dict]:
        return study_setup(claim, paper_passages(pmid))

    scope = StudyScope(claim, paper_passages) if lookup or source_first else None
    single_report = lookup or bool(scope and scope.identified)
    if scope and not (scope.identified or scope.times or scope.subgroup or scope.doses):
        scope = None
    if scope:
        original_filter = finding_filter

        def in_study(item: dict) -> bool:
            return scope.allows(item) and (original_filter is None or original_filter(item))

        finding_filter = in_study
        if scope.times:
            evidence_instructions += (
                " The result itself must report the requested visit or observation window."
                " Keep visit labels with each result. Do not infer outcomes from planned assessments."
            )
    if source_first:
        evidence_instructions += (
            " Match the requested study, phase, analysis population, groups, time and exact outcome."
            " Select the smallest set of results that answers the question. A study description is"
            " context, not an extra question. For a count or a particular estimate, choose the"
            " sentence with that quantity, not a conclusion. For a qualitative comparison, prefer"
            " a direct, specific finding over a list of secondary outcomes or a broad summary."
            " Distinguish changes from levels and event rates from time to first event."
            " Keep the requested uncertainty and comparison. One result can answer several parts."
            " For a single-study question select all results from the same paper. Never complete a"
            " missing part from a second paper. A subgroup result must identify that group explicitly."
            " Return null when only a related study or outcome is available."
        )
    answer_depth = _answer_depth(analysis) if plain and not evidence_only else None
    writer = _writer_model(model, plain=plain)
    options = PLAIN_OLLAMA_OPTIONS if plain or extra_search or evidence_only else None
    instructions = _plain_instructions(answer_depth) if plain else INSTRUCTIONS
    if fetch_pmc and answer_depth == "brief" and not _is_study_lookup(claim):
        instructions = EVERYDAY_INSTRUCTIONS
    prevalence = prevalence_question(claim)
    if prevalence:
        previous_scope = finding_filter
        def prevalence_scope(item: dict) -> bool:
            return (previous_scope is None or previous_scope(item)) and prevalence_finding(item, prevalence)
        finding_filter = prevalence_scope
        evidence_instructions += (
            f" Report whether {prevalence['outcome']} was more or less common in "
            f"{prevalence['group']} with {prevalence['condition']}. Name the studied group and outcome. "
            "Separate prevalence rates for two conditions do not establish an association."
        )
    required_adjustments = adjustment_terms(claim) if not analysis.is_multipart else set()
    if required_adjustments:
        prior_filter = finding_filter
        requested_endpoint = adjusted_endpoint(claim)
        def adjusted_finding(item: dict) -> bool:
            if prior_filter is not None and not prior_filter(item):
                return False
            if requested_endpoint and not requested_endpoint.search(item["statement"]):
                return False
            return any(
                supports_adjustment(citation["text"], required_adjustments) for citation in item["citations"]
            )
        finding_filter = adjusted_finding
        evidence_instructions += (
            " Answer about the analysis adjusted for the factors the question specifies. "
            "Use a passage that explicitly reports that adjustment. Keep the result qualitative "
            "unless the question asks for an estimate. Do not assign measures of variation to patient groups."
        )
    if evidence_instructions:
        instructions = f"{instructions} {evidence_instructions}"
    get_checker = get_checker or cache(CitationVerifier)

    read_paper = paper_reader(index, online=fetch_pmc)
    detail_reads = []

    def search(query: str, count: int) -> list[dict]:
        initial = query == claim
        hits = index.search_multi(
            analysis.search_queries if initial else [query], count, candidate_k=candidate_k,
            include_title=True, expand_siblings=initial, keyword_method=REPORT_KEYWORD_METHOD,
            preferred_pmid=preferred_pmid if initial else None,
        )
        if hits and index.index.get("records_file") and (
            DETAIL_REQUEST.search(claim) or (not initial and "study results" in query)
        ):
            hits = read_paper(claim, hits, count)
            detail_reads.append([h["passage_id"] for h in hits if ":pmc:" in h["passage_id"]])
        if source_first and single_report and not any(":pmc:" in p["passage_id"] for p in hits):
            refs = sorted(scope.pmids) if scope and scope.pmids else list(dict.fromkeys(p["pmid"] for p in hits))
            papers = {pmid: paper_passages(pmid) for pmid in refs[:count]}
            if scope:
                scope.match_titles(papers)
                papers = {pid: [p for p in parts if scope.accepts_passage(p)] for pid, parts in papers.items()}
            hits = select_windows(claim, hits, papers, count)
        elif scope:
            hits = [p for p in hits if scope.accepts_passage(p)]
        if required_adjustments:
            # Favor results for the requested analysis before the writer sees them.
            # Retain other hits for retrieval retries and the existing scope checks.
            hits.sort(key=lambda p: not supports_adjustment(p["text"], required_adjustments))
        if direct_quotes and not lookup and index.index.get("records_file"):
            # The study description is supplemental. It never displaces a
            # ranked result or becomes a selectable quote on its own.
            enriched = []
            for hit in hits:
                if hit.get("pmid") and ":pmc:" not in hit["passage_id"]:
                    context = [p for p in setup(hit["pmid"]) if p["pmid"] == hit["pmid"]
                               and p["passage_id"] < hit["passage_id"]]
                    if context:
                        hit = {**hit, "study_context": context}
                enriched.append(hit)
            hits = enriched
        return hits

    def write_draft(question: str, passages: list[dict]) -> str:
        if scope:
            passages = [{**p, "text": " ".join(scope.results(p))} for p in passages]
        return _ollama_draft(
            question, passages, writer, instructions=instructions,
            options=options, keep_alive=0, answer_depth=answer_depth,
        )

    def read_evidence(question: str, passages: list[dict]) -> dict:
        selected = _ollama_select_evidence(
            question, passages, writer, extra_instructions=evidence_instructions,
            # Live fallback checks scope on the resolved citation in verify(),
            # once the selected text is known to be a real source sentence.
            finding_filter=None if direct_quotes else finding_filter,
            # A lookup can ask for allocation or enrollment as well as the result.
            prefer_results=compose, timed=bool(scope and scope.times), evidence_first=source_first,
        )
        return _single_report(selected, passages) if source_first and single_report else selected

    select_first = source_first or evidence_only
    compose = plain and not select_first
    direct_quotes = compose and fetch_pmc
    graph = build_workflow(
        search, read_evidence if select_first else write_draft, get_checker,
        top_k=top_k, extra_search=extra_search, select_evidence=None if select_first else read_evidence,
        evidence_only=select_first, finding_filter=finding_filter, recover_answers=compose,
        finding_limit=DETAILED_FINDING_LIMIT if answer_depth == "detailed" else 3,
    )
    with tracing_context(enabled=False):
        state = graph.invoke({"claim": claim})
    result = state["report"]
    if source_first:
        result["workflow"]["mode"] = "evidence_first"
        # The selector's free-text part labels are bookkeeping, never answer text.
        # A generic partial notice is enough when a label isn't in the question.
        if result.get("unanswered_parts"):
            safe = [p for p in result["unanswered_parts"] if p.casefold() in claim.casefold()]
            if safe:
                result["unanswered_parts"] = safe
            else:
                result.pop("unanswered_parts")
    # A live fallback is a source quotation. Keep it intact until the
    # question review instead of drafting, checking and editing it again.
    if compose and not direct_quotes:
        result = explain_selected_findings(result, claim, writer, get_checker, finding_filter)
    findings = result["statements"]
    if compose and not direct_quotes and len(findings) == 1 and findings[0].get("verbatim"):
        passages = {
            citation["passage_id"]: citation for item in findings for citation in item["citations"]
        }
        # Interpret a selected result with the study's own population and conclusions.
        pmids = dict.fromkeys(citation["pmid"] for citation in passages.values())
        for pmid in pmids:
            siblings = index.get_paper_passages(pmid)
            siblings.sort(key=lambda p: not re.search(r"conclusion|result|participant", p["heading"], re.I))
            for sibling in siblings:
                if len(passages) >= min(top_k, EXTRA_SEARCH_LIMIT):
                    break
                passages.setdefault(sibling["passage_id"], sibling)
        context = list(passages.values())
        try:
            draft = _ollama_draft(
                claim, context, writer, instructions=EXCERPT_REWRITE_INSTRUCTIONS,
                options=options, keep_alive=0,
                selected_results=[item["statement"] for item in findings],
                answer_depth=answer_depth,
            )
            rewrite = _resolve_draft(claim, context, draft)
        except ReportError:
            rewrite = {"statements": []}
        if rewrite["statements"]:
            checked = get_checker().verify(rewrite)
            if finding_filter is not None:
                checked["statements"] = [item for item in checked["statements"] if finding_filter(item)]
            if checked["statements"]:
                result = {
                    **_reconcile_unanswered_parts(checked, result),
                    "workflow": {**result["workflow"], "rewrote_excerpt": True},
                }
        if not result["workflow"].get("rewrote_excerpt"):
            recovered, trace = recover_plain_findings(
                claim, state["passages"], writer, get_checker(),
                rank=index.rank_sentences, finding_filter=finding_filter,
            )
            result["workflow"]["plain_recovery"] = trace
            if recovered:
                result = {**result, "statements": recovered, "verification": trace["verification"]}
                result["workflow"]["rewrote_excerpt"] = True
    if compose:
        result = review_relevance(result, claim, writer, get_checker, finding_filter, include_quotes=not direct_quotes)
        result = qualify_findings(result, claim, get_checker, finding_filter)
    if compose or source_first:
        reviewer = writer
        if source_first or (direct_quotes and any(s.get("verbatim") for s in result["statements"])):
            # A pinned experiment model still controls both steps.
            reviewer = (model or "").strip() or os.getenv("EVIDENCE_REVIEW_MODEL", "").strip() or DEFAULT_EVIDENCE_REVIEWER
            result["workflow"]["review_model"] = reviewer
        result = review_answer_quotes(
            result, claim, reviewer, None if direct_quotes else finding_filter, get_checker=get_checker,
            evidence_first=source_first, live_records=saved_records() if direct_quotes else None,
        )
        result["answer_depth"] = answer_depth
        if direct_quotes:
            result = _prefer_reviewed_comparison(result)
    if scope:
        result = scope.finish(result)
    if detail_reads:
        result["workflow"]["paper_body_passages"] = detail_reads
    if result["statements"]:
        result = _add_publication_types(result, index.index, records=saved_records())
    workflow = result["workflow"]
    result["retrieval"] = {
        "index_dir": str(index_dir.resolve()), "records_sha256": index.index["records_sha256"],
        "method": "hybrid", "candidates_per_method": max(workflow["passage_limit"], candidate_k),
        "keyword_method": REPORT_KEYWORD_METHOD, "passages_sent": workflow["passages_sent"],
    }
    if workflow["attempts"]:
        result["writer"] = {"backend": "ollama", "model": writer}
        if options:
            result["writer"]["context_tokens"] = options["num_ctx"]
    return result
