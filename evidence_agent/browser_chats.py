"""Browser-owned conversations. The server holds only the current chat and menu titles."""

from uuid import uuid4

import streamlit as st

# Each conversation has its own key. A different tab can work on a different
# chat without saving an old copy of the entire history over the new one.
_storage = st.components.v2.component("health_evidence_chats", js="""
export default function ({data, setTriggerValue}) {
    if (!data) return;
    const prefix = "health-evidence:v1:chat:";
    const active = "health-evidence:v1:active";
    const event = {};
    try {
        let id = data.id;
        if (data.op === "start") id = sessionStorage.getItem(active);
        if (data.op === "save") {
            localStorage.setItem(prefix + id, JSON.stringify({updated: Date.now(), turns: data.turns}));
        }
        if (data.op === "delete") localStorage.removeItem(prefix + id);
        if (data.op === "delete" || data.op === "new") sessionStorage.removeItem(active);
        const chats = [];
        for (const key of Object.keys(localStorage)) {
            if (!key.startsWith(prefix)) continue;
            let saved;
            try { saved = JSON.parse(localStorage.getItem(key)); } catch { continue; }
            const title = saved?.turns?.[0]?.question;
            if (typeof title !== "string" || !Array.isArray(saved.turns)) continue;
            const chatId = key.slice(prefix.length);
            chats.push({id: chatId, title: title.slice(0, 90), updated: saved.updated});
            if (chatId === id && (data.op === "start" || data.op === "open")) {
                event.id = id;
                event.turns = saved.turns;
            }
        }
        if (event.id || data.op === "save") sessionStorage.setItem(active, id);
        event.chats = chats.sort((a, b) => b.updated - a.updated);
    } catch {
        event.failed = true;
    }
    setTriggerValue("loaded", event);
}
""")


def _pick(item, fields):
    return {key: item[key] for key in fields.split() if key in item}


def _report(report):
    # Keep enough to render citations and resolve follow-ups. Omit raw model
    # responses, rejected drafts, prompts, retrieval traces and exceptions.
    result = _pick(report, "status claim reason clarification_field partial unanswered_parts option "
                           "nonhuman_population answer_depth pubmed_error")
    result["statements"] = []
    for key in ("guidance", "statements", "limitations"):
        if key in report:
            result[key] = [_pick(item, "statement citations verbatim quote_for_question") for item in report[key]]
    if "background_sources" in report:
        result["background_sources"] = report["background_sources"]
    if "comparison_reports" in report:
        result["comparison_reports"] = [_report(side) for side in report["comparison_reports"]]
    if "workflow" in report:
        workflow = report["workflow"]
        result["workflow"] = _pick(workflow, "mode model outcome_match local_fallback review_model study_scope")
        if workflow.get("ranked_pmids") == []:
            result["workflow"].pop("model", None)
        if any(review.get("decision") == "unavailable" for review in workflow.get("quote_reviews", [])):
            result["workflow"]["quote_reviews"] = [{"decision": "unavailable"}]
    if "live_pubmed" in report:
        result["live_pubmed"] = _pick(report["live_pubmed"], "indexed_papers selected_pmids search_result_count "
                                                          "query initial_query empty_queries searches focused failed_queries")
    if report.get("verification", {}).get("statements_withheld"):
        result["verification"] = {"statements_withheld": True}
    return result


def saved_turn(turn):
    result = _pick(turn, "question searched_question source paper_limit evidence_first elapsed_seconds")
    if not isinstance(result["question"], str) or not result["question"].strip():
        raise ValueError("Invalid chat question")
    if "report" in turn:
        report = _report(turn["report"])
        if not isinstance(report["claim"], str) or not isinstance(report["status"], str):
            raise ValueError("Invalid chat answer")
        result["report"] = report
    else:
        result["error"] = "This search did not finish. You can try it again."
    return result


def request(op, chat_id=None):
    st.session_state.chat_command = {"op": op, "id": chat_id or st.session_state.chat_id}


def sync():
    state = st.session_state
    state.setdefault("saved_chats", [])
    if "chat_id" not in state:
        state.chat_id = uuid4().hex
        request("start")
    command = state.pop("chat_command", None)
    if command and command["op"] == "save":
        try:
            command["turns"] = [saved_turn(t) for t in state.chat_history if "job" not in t]
        except (AttributeError, TypeError, KeyError, ValueError):
            command = None
            state.storage_error = True
    event = _storage(key="browser_chats", data=command, on_loaded_change=lambda: None).loaded
    if event:
        state.storage_error = event.get("failed", False)
        if "chats" in event:
            state.saved_chats = event["chats"]
        if event.get("turns") and not state.chat_history:
            try:
                state.chat_history = [saved_turn(t) for t in event["turns"]]
                state.chat_id = event["id"]
            except (AttributeError, TypeError, KeyError, ValueError, RecursionError):
                state.storage_error = True
    if state.get("storage_error"):
        st.warning("Couldn’t read or save this chat. Check browser storage before closing this tab.")


def change_chat(op="new", chat_id=None):
    history = st.session_state.chat_history
    if history and (job := history[-1].get("job")):
        job.cancel()
    request(op, chat_id)
    st.session_state.chat_id = uuid4().hex
    st.session_state.chat_history = []
    st.session_state.pop("public_research", None)
