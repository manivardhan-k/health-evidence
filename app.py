"""Local research chat for health evidence and public guidance."""

import logging
import os
import re
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from time import monotonic
from typing import TypedDict

import streamlit as st
from dotenv import load_dotenv

from evidence_agent import browser_chats
from evidence_agent.conversation import answer_turn
from evidence_agent.gemini_reader import MODEL as GEMINI_MODEL
from evidence_agent.safety import REASONS
from evidence_agent.ingest import PubMedError
from evidence_agent.live_pubmed import DEFAULT_PAPERS, run_live_workflow
from evidence_agent.medlineplus import TOPIC_URL
from evidence_agent.pmc_library import LIBRARY_INDEX
from evidence_agent.report import ReportError, format_report_text, main_findings
from evidence_agent.retrieval import RetrievalError
from evidence_agent.verifier import VerificationError
from evidence_agent.verifier_training import DEFAULT_THREADS
from evidence_agent.workflow import EXTRA_SEARCH_LIMIT, PUBLIC_INDEX, run_workflow
from evidence_agent.wiki_terms import topic_links

LIVE = "PubMed + MedlinePlus"
LIVE_THREADS = min(4, os.cpu_count() or DEFAULT_THREADS)
SAVED = "Saved collection"
PMC_LIBRARY = "Open-access PMC collection"
STARTERS = (
    "Can regular walking help lower blood pressure in adults?",
    "Is olive oil better than avocado oil for cholesterol?",
)
STYLES = Path(__file__).with_name("app.css")


class Turn(TypedDict, total=False):
    question: str
    searched_question: str
    report: dict
    error: str
    source: str
    paper_limit: int
    evidence_first: bool
    public_test: bool
    job: Future[dict]
    started_at: float
    elapsed_seconds: float


def markdown_text(text: str) -> str:
    return re.sub(r"([\\`*_\[\]<>$#])", r"\\\1", " ".join(text.split()))


def source_url(citation: dict) -> str:
    topic_url = citation.get("source_url") or ""
    if TOPIC_URL.fullmatch(topic_url):
        return topic_url
    pmc_url = citation.get("pmc_url") or ""
    if re.fullmatch(r"https://pmc\.ncbi\.nlm\.nih\.gov/articles/PMC\d+/?", pmc_url):
        return pmc_url
    return f"https://pubmed.ncbi.nlm.nih.gov/{int(citation['pmid'])}/"


def cited_statement(item: dict, source_numbers: dict[str, int]) -> str:
    urls = dict.fromkeys(source_url(citation) for citation in item["citations"])
    links = [f"[\\[{source_numbers[url]}\\]]({url})" for url in urls]
    return " ".join([markdown_text(item["statement"]), *links])


def readable_findings(report: dict, source_numbers: dict[str, int]) -> list[str]:
    answer = []
    for item in main_findings(report):
        statement = cited_statement(item, source_numbers)
        answer.append(f"**Study quote** {statement}" if item.get("verbatim") else statement)
    return list(dict.fromkeys(answer))


def study_reader(report: dict) -> str:
    workflow = report.get("workflow", {})
    if (workflow.get("mode") != "everyday" or not workflow.get("model")
            or workflow.get("ranked_pmids") == []):
        return ""
    model = workflow["model"]
    return "Gemini 3.5 Flash-Lite" if model == GEMINI_MODEL else markdown_text(model)


def show_report(report: dict, question: str) -> None:
    status = report["status"]
    if status in REASONS or status == "clarification_needed":
        st.markdown(markdown_text(report["reason"]))
        return
    if report.get("workflow", {}).get("local_fallback"):
        st.caption("Gemini was unavailable. The local reader checked the same PubMed papers.")

    sections = report["comparison_reports"] if status == "indirect_comparison" else [report]
    searches = [report, *sections] if status == "indirect_comparison" else sections
    guidance = report.get("guidance", [])
    sources: dict[str, dict[str, dict]] = {}
    passage_claims: dict[tuple[str, str], dict[str, None]] = {}
    findings = [
        item for section in searches for item in [*section["statements"], *section.get("limitations", [])]
    ]
    for item in [*guidance, *findings]:
        for citation in item["citations"]:
            url = source_url(citation)
            passage_id = citation["passage_id"]
            sources.setdefault(url, {})[passage_id] = citation
            if not item.get("verbatim"):
                passage_claims.setdefault((url, passage_id), {})[item["statement"]] = None
    for section in searches:
        for citation in section.get("background_sources", []):
            sources.setdefault(source_url(citation), {}).setdefault(citation["passage_id"], citation)

    source_numbers = {url: number for number, url in enumerate(sources, start=1)}
    visible = [readable_findings(section, source_numbers) for section in sections]
    for section in searches:
        workflow = section.get("workflow", {})
        if workflow.get("review_model") and any(
            item.get("decision") == "unavailable" for item in workflow.get("quote_reviews", [])
        ):
            st.caption(
                f"Quote review failed for one or more passages. Check that {workflow['review_model']} "
                "is installed and running in Ollama. Unreviewed quotes stay in Sources."
            )
            break
    if status == "indirect_comparison":
        st.markdown(markdown_text(report["reason"]))
    elif status == "insufficient_evidence" and (report.get("pubmed_error") or not guidance):
        st.markdown(markdown_text(format_report_text(report, plain=True)))
    elif not visible[0] and not guidance:
        if report.get("workflow", {}).get("mode") == "evidence_first":
            st.markdown("I couldn’t confirm that the study text answers this question. You can check the passages in Sources.")
        elif any(item.get("verbatim") for item in report["statements"]):
            st.markdown("I found a study result, but I couldn’t verify a plain-language summary. The original wording is in Sources.")
        else:
            st.markdown("The studies I found leave the answer unclear.")

    if guidance:
        if any(visible):
            st.subheader("MedlinePlus guidance", anchor=False)
        for item in guidance:
            st.markdown(cited_statement(item, source_numbers))

    for section, statements in zip(sections, visible, strict=True):
        if statements:
            if section.get("option"):
                st.subheader(f"Studies on {markdown_text(section['option'])}", anchor=False)
            elif guidance:
                st.subheader("Research findings", anchor=False)
            match = section.get("workflow", {}).get("outcome_match")
            if match == "proxy_or_related":
                st.caption("Indirect evidence · The study measured a related outcome.")
            if section.get("answer_depth") == "detailed" and len(statements) > 2:
                st.markdown(statements[0] + "\n\n" + "\n".join(f"- {item}" for item in statements[1:]))
            else:
                st.markdown(" ".join(statements))
            # The study title can identify the population or setting omitted by a short summary.
            if match in ("direct", "proxy_or_related") and len(section["statements"]) == 1:
                citations = section["statements"][0]["citations"]
                if citations and (title := citations[0].get("title")):
                    st.caption(f"Study · [{markdown_text(title)}]({source_url(citations[0])})")
            if any(item.get("verbatim") and item.get("quote_for_question") != section["claim"]
                   for item in section["statements"]):
                st.caption("Sources show the full excerpts in the papers’ original wording.")
        if section.get("unanswered_parts"):
            unanswered = " ".join(markdown_text(part) for part in section["unanswered_parts"])
            st.markdown(f"I couldn’t verify an answer to this part. {unanswered}")
        elif statements and section.get("partial"):
            st.caption("I could verify only part of the answer.")
    has_details = report["claim"] != question or any(
        section.get("live_pubmed") or section.get("pubmed_error") for section in searches
    )
    if not sources and not has_details:
        return
    with st.expander(f"Sources ({len(sources)})" if sources else "Search details"):
        for url, excerpts in sources.items():
            citation = next(iter(excerpts.values()))
            number = source_numbers[url]
            if number > 1:
                st.divider()
            if TOPIC_URL.fullmatch(url):
                provider = "MedlinePlus"
            elif url.startswith("https://pmc."):
                provider = "PubMed Central"
            else:
                provider = "PubMed"
            title = citation.get("title") or f"{provider} {citation.get('pmid', '')}".strip()
            with st.container(gap="small"):
                st.markdown(f"**{number}. [{markdown_text(title)}]({url})**")
                details = [provider, citation.get("study_type"), str(citation.get("publication_date") or "")[:4],
                           citation.get("license")]
                st.caption(" / ".join(markdown_text(detail) for detail in details if detail))
                for passage_id, excerpt in excerpts.items():
                    for claim in passage_claims.get((url, passage_id), {}):
                        st.caption(f"Checked statement — {markdown_text(claim)}")
                    st.markdown(f"> {markdown_text(excerpt['text'])}")
        if guidance:
            st.caption("Courtesy of MedlinePlus from the National Library of Medicine")
            if reader := study_reader(report):
                st.caption(f"Study review by {reader}. The guidance above comes from MedlinePlus.")
        if status == "indirect_comparison" and (species := report.get("nonhuman_population")):
            st.caption(f"The closest papers from the head-to-head search studied {markdown_text(species)}.")

        if has_details and sources:
            st.divider()
            st.subheader("Search details", anchor=False)
        if report["claim"] != question:
            st.markdown(f"**Question searched**\n\n{markdown_text(report['claim'])}")
        for section in searches:
            if section.get("pubmed_error"):
                st.caption(markdown_text(section["pubmed_error"]))
            if live := section.get("live_pubmed"):
                label = section.get("option") or ("Head-to-head search" if status == "indirect_comparison" else "PubMed search")
                st.markdown(f"**{markdown_text(label)}**")
                earlier = live.get("empty_queries", [live["initial_query"]] if live.get("initial_query") else [])
                for empty_query in earlier:
                    st.caption("This earlier PubMed search returned no matches.")
                    st.text(empty_query)
                st.caption(
                    f"Searched {live['indexed_papers']} abstracts from "
                    f"{len(live['selected_pmids'])} selected papers."
                )
                if searches_used := live.get("searches"):
                    if live.get("focused"):
                        st.caption("The search combines leading results with more specific matches. Counts can overlap.")
                    else:
                        st.caption("Combined searches keep the original papers first. Counts can overlap.")
                    for search in searches_used:
                        st.caption(f"{search['count']:,} records matched in PubMed.")
                        st.text(search["query"])
                else:
                    st.caption(f"{live['search_result_count']:,} records matched in PubMed.")
                    st.text(live["query"])
                for query in live.get("failed_queries", []):
                    st.caption("This additional PubMed search was unavailable.")
                    st.text(query)


def show_answer(turn: Turn) -> None:
    if "report" in turn:
        report = turn["report"]
        show_report(report, turn["question"])
        if report["status"] in {"insufficient_evidence", "indirect_comparison"} or (
            report["status"] == "draft" and (report.get("partial") or report.get("unanswered_parts"))
        ):
            topics = topic_links(report["claim"])
            if topics:
                with st.expander("Related terms and reading"):
                    st.caption("Wikipedia topic pages and papers from their bibliographies. These links are for background reading.")
                    for topic in topics:
                        wiki = f"https://en.wikipedia.org/w/index.php?oldid={topic['revision']}"
                        references = [f"[PubMed {p}](https://pubmed.ncbi.nlm.nih.gov/{p}/)" for p in topic["pmids"]]
                        st.markdown(" · ".join([f"[{topic['name']}]({wiki})", *references]))
    else:
        st.error("I couldn’t complete that search. Try again or switch the search scope.", icon=":material/error:")
        with st.expander("What happened"):
            st.text(turn["error"])


_TORCH_THREADS_LOCK = threading.Lock()
_torch_threads: int | None = None


def _set_torch_threads(threads: int) -> None:
    global _torch_threads
    with _TORCH_THREADS_LOCK:
        if _torch_threads == threads:
            return
        import torch

        torch.set_num_threads(threads)
        _torch_threads = threads


@st.cache_resource(show_spinner=False)
def search_workers() -> ThreadPoolExecutor:
    return ThreadPoolExecutor(max_workers=2, thread_name_prefix="health-search")


def run_search(question: str, previous: list[Turn], source: str, limit: int, *,
               evidence_first: bool = False, public_test: bool = False) -> dict:
    def search(asked: str) -> dict:
        _set_torch_threads(LIVE_THREADS if source == LIVE and not evidence_first else DEFAULT_THREADS)
        if source == LIVE:
            if evidence_first:
                return run_live_workflow(asked, limit, evidence_first=True)
            # answer_turn checks the original and rewritten questions locally.
            # Send only the self-contained question, never the conversation.
            if public_test:
                return run_live_workflow(asked, limit, evidence_only=False, include_guidance=True,
                                         everyday=True, public_test=True)
            return run_live_workflow(asked, limit, evidence_only=False, include_guidance=True, everyday=True)
        if source == PMC_LIBRARY:
            return run_workflow(asked, index_dir=LIBRARY_INDEX, top_k=EXTRA_SEARCH_LIMIT, plain=True)
        return run_workflow(asked, top_k=EXTRA_SEARCH_LIMIT, plain=True, evidence_first=evidence_first)

    try:
        return answer_turn(question, previous, search)
    except (PubMedError, ReportError, RetrievalError, VerificationError, OSError) as exc:
        return {"error": str(exc)}
    except Exception:
        logging.getLogger(__name__).exception("Search failed")
        return {"error": "The search stopped unexpectedly. You can retry it here."}


def retryable(turn: Turn) -> bool:
    report = turn.get("report", {})
    return "error" in turn or report.get("status") == "safety_unavailable" or bool(report.get("pubmed_error"))


def gemini_configured() -> bool:
    return os.getenv("ENABLE_GEMINI_RESEARCH") == "1" and bool(os.getenv("GEMINI_API_KEY", "").strip())


def use_gemini() -> bool:
    return (st.session_state.get("search_scope", LIVE) == LIVE
            and not st.session_state.get("live_evidence_first", False)
            and st.session_state.get("public_research", False) and gemini_configured())


def queue_question(question: str | None = None, *, field: str = "research_question", retry: bool = False) -> None:
    history: list[Turn] = st.session_state.chat_history
    question = (question if question is not None else st.session_state.get(field) or "").strip()
    if not question or (history and "job" in history[-1]):
        return
    if retry and (not history or not retryable(history[-1]) or question != history[-1]["question"]):
        return
    if not retry and bool(history) != (field == "follow_up"):
        return  # This submit came from a composer that is no longer active.
    source = st.session_state.get("search_scope", LIVE)
    evidence_first = (
        (source == LIVE and st.session_state.get("live_evidence_first", False))
        or (source == SAVED and st.session_state.get("evidence_first", False))
    )
    limit = st.session_state.get("pubmed_limit", DEFAULT_PAPERS)
    previous = history[:-1] if retry else list(history)
    public_test = use_gemini()
    turn: Turn = {"question": question, "source": source, "paper_limit": limit,
                  "evidence_first": evidence_first, "public_test": public_test, "started_at": monotonic()}
    try:
        turn["job"] = search_workers().submit(
            run_search, question, previous, source, limit, evidence_first=evidence_first, public_test=public_test,
        )
    except (OSError, RuntimeError):
        logging.getLogger(__name__).exception("Could not start a search")
        turn["error"] = "The search service could not start. You can retry it here."
        browser_chats.request("save")
    if retry:
        history[-1] = turn
    else:
        history.append(turn)


@st.fragment(run_every=1)
def finish_search(turn: Turn, history: list[Turn], job: Future[dict]) -> None:
    if st.session_state.chat_history is not history or turn.get("job") is not job:
        return
    if not job.done():
        started = turn.setdefault("started_at", monotonic())
        elapsed = int(monotonic() - started)
        with st.container(key="search_progress"):
            st.caption(f"Checking your question and the evidence… {elapsed} s")
        return
    if job.cancelled():
        turn["error"] = "The search was interrupted. You can retry it here."
    else:
        turn.update(job.result())
    turn.pop("job")
    turn["elapsed_seconds"] = round(monotonic() - turn.pop("started_at"), 1)
    browser_chats.request("save")
    st.rerun()  # Remove the polling fragment and enable the follow-up box.


def search_settings() -> None:
    scopes = [LIVE]
    if (PUBLIC_INDEX / "index.json").is_file():
        scopes.append(SAVED)
    if (LIBRARY_INDEX / "library.json").is_file() and (LIBRARY_INDEX / "index.json").is_file():
        scopes.append(PMC_LIBRARY)
    if st.session_state.get("search_scope", LIVE) not in scopes:
        st.session_state.pop("search_scope", None)
    with st.popover("Settings", key="search_settings", icon=":material/tune:", type="tertiary"):
        if gemini_configured():
            st.checkbox("Use Gemini 3.5 Flash-Lite", key="public_research",
                        disabled=st.session_state.get("search_scope", LIVE) != LIVE
                        or st.session_state.get("live_evidence_first", False))
            st.caption("For public questions only. Google receives the search question and selected abstracts. "
                       "Follow-ups include relevant context from this chat.")
        with st.expander("Research settings"):
            source = st.radio("Search scope", scopes, key="search_scope") if len(scopes) > 1 else LIVE
            st.selectbox("PubMed paper limit", (DEFAULT_PAPERS, 200), key="pubmed_limit",
                         format_func=lambda papers: f"Up to {papers} papers", disabled=source != LIVE)
            if source in (LIVE, SAVED):
                st.toggle("Study quotes only", key="live_evidence_first" if source == LIVE else "evidence_first",
                          help="Experimental. Show reviewed quotes without generated guidance.")


def chat_menu(history: list[Turn]) -> None:
    state = st.session_state
    with st.popover("History", key=f"history_{state.chat_id}", icon=":material/history:", type="tertiary"):
        st.caption("Saved in this browser. Anyone using this browser profile can read these chats.")
        if not state.saved_chats:
            st.write("No saved chats yet.")
        for chat in state.saved_chats:
            current = chat["id"] == state.chat_id
            st.button(markdown_text(chat["title"]), key=f"open_{chat['id']}", type="tertiary",
                      disabled=current, icon=":material/check:" if current else ":material/chat_bubble_outline:",
                      on_click=browser_chats.change_chat, args=("open", chat["id"]), wrap=True)
        if history and any(chat["id"] == state.chat_id for chat in state.saved_chats):
            with st.expander("Delete this chat"):
                st.button("Permanently delete", key="delete_chat", on_click=browser_chats.change_chat,
                          args=("delete",), icon=":material/delete:")


def main() -> None:
    load_dotenv(".env")
    st.set_page_config(page_title="Health Evidence", layout="centered")
    st.html(STYLES)
    st.session_state.setdefault("chat_history", [])
    browser_chats.sync()
    history: list[Turn] = st.session_state.chat_history
    if queued := st.session_state.pop("pending_question", ""):
        queue_question(queued)
    with st.container(key="masthead", horizontal=True, horizontal_alignment="distribute",
                      vertical_alignment="center", gap="small"):
        st.title("Health Evidence", anchor=False, width="content")
        with st.container(key="actions", horizontal=True, width="content", gap="xsmall", vertical_alignment="center"):
            chat_menu(history)
            search_settings()
            if history:
                st.button("New chat", key="new_chat", icon=":material/add:", on_click=browser_chats.change_chat)

    if not history:
        with st.container(key="welcome", gap="small"):
            st.header("Ask a health question", anchor=False)
            source = st.session_state.get("search_scope", LIVE)
            if source == LIVE and not st.session_state.get("live_evidence_first"):
                st.markdown("Explore research from PubMed and guidance from MedlinePlus.")
            else:
                st.markdown(f"Searching {source if source != LIVE else 'PubMed'} for study findings.")
            with st.form("research_form", clear_on_submit=True, border=False):
                with st.container(horizontal=True, wrap=False, vertical_alignment="center",
                                  gap="small", key="question_row"):
                    st.text_input("Research question", key="research_question", type="search",
                                  placeholder="What would you like to know?", label_visibility="collapsed",
                                  required=True)
                    st.form_submit_button("Ask", icon=":material/arrow_upward:", key="start_search",
                                          type="primary", on_click=queue_question)
            if use_gemini():
                st.caption("Gemini 3.5 Flash-Lite · Public questions only. Chats are saved in this browser.")
            else:
                st.caption("Chats are saved in this browser. Leave out personal details.")
        with st.container(key="starter_questions", gap=None):
            st.caption("Try a question")
            for starter in STARTERS:
                st.button(starter, type="tertiary", icon=":material/north_west:", wrap=True,
                          on_click=queue_question, args=(starter,))
        return

    placeholder = "Ask a follow-up with Gemini · Public questions only" if use_gemini() else "Ask a follow-up…"
    st.chat_input(placeholder, key="follow_up", disabled="job" in history[-1], submit_mode="disable",
                  on_submit=queue_question, kwargs={"field": "follow_up"})
    for turn in history:
        with st.chat_message("user"):
            st.header(markdown_text(turn["question"]), anchor=False)
            if turn.get("evidence_first"):
                st.caption("Evidence-first · " + ("PubMed" if turn["source"] == LIVE else turn["source"]))
            elif turn.get("source", LIVE) != LIVE:
                st.caption(markdown_text(turn["source"]))
        with st.chat_message("assistant"):
            if job := turn.get("job"):
                finish_search(turn, history, job)
                return
            try:
                show_answer(turn)
                if "elapsed_seconds" in turn:
                    report = turn.get("report", {})
                    byline = "MedlinePlus" if report.get("guidance") else study_reader(report)
                    duration = f"[{turn['elapsed_seconds']:.1f}s]"
                    st.caption(f"{byline} · {duration}" if byline else duration)
            except (AttributeError, KeyError, IndexError, TypeError, ValueError):
                logging.getLogger(__name__).exception("Could not display a search result")
                turn.pop("report", None)
                turn.pop("elapsed_seconds", None)
                turn["error"] = "The search returned an incomplete or unreadable result."
                st.rerun()
            if turn is history[-1] and retryable(turn):
                st.button("Retry search", key="retry_search", on_click=queue_question,
                          args=(turn["question"],), kwargs={"retry": True})


if __name__ == "__main__":
    main()
