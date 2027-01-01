"""Resolve a chat message into the question the evidence pipeline can search."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from . import safety
from .question import QUESTION_START
from .report import EXPLANATION_REQUEST, PLAIN_OLLAMA_OPTIONS, ReportError, _ollama_json, _writer_model

RECENT_TURNS = 4
FOLLOW_UP = re.compile(r"^(?:and\b|(?:what|how) about\b|same\b|(?:for|in|among)\s)", re.I)
SCOPE_FOLLOW_UP = re.compile(r"^(?:(?:and|(?:what|how) about|same)\s+)?(?:for|in|among)\s+", re.I)
EXPLANATION_FOLLOW_UP = re.compile(
    r"(?:why(?: is that)?|(?:(?:can|could) you )?explain(?: (?:more|further|that|it))?|"
    r"(?:(?:can|could) you give(?: me)? )?more details?)(?: please)?", re.I,
)
REFERENCE = re.compile(r"\b(?:it|they|them|those|these|former|latter|(?:this|that|the) (?:study|result|one\b(?!-)))\b", re.I)
EMBEDDED_WHICH = re.compile(
    r"^[\w-]+(?:\s+[\w-]+){0,2}\s+(?:in|of|on|for)\s+which\s+[\w-]+(?:\s+[\w-]+){0,4}\s+"
    r"(?:predict\w*|explain\w*|preced\w*|correlat\w*|was|were|is|are)\b", re.I,
)
UNNAMED_SUBJECT = re.compile(
    r"^(?:does|do|did|can|could|will|would|is|are|was|were|has|have) "
    # In "is it safe to drink it?" the second pronoun needs an antecedent.
    # An introductory "is it ... to" can introduce a complete comparison.
    r"(?:it [\w-]+ to [\w-]+ (?:it|them|this|that)|it(?! (?:safe|healthy|unhealthy|[\w-]+er|possible|okay) to\b)"
    # A gerund can have an unresolved object even when the subject is explicit.
    r"|[\w-]+ing\s+(?:it|them|this|that)|they|this|that)\b",
    re.I,
)
REWRITE_INSTRUCTIONS = (
    "Resolve the latest chat message as a standalone health research question. "
    "Use the most recent question to resolve omitted words or references. "
    "Use older questions only when the user explicitly refers to them. "
    "An answer to a clarification is a continuation. If the user changes the outcome, replace the old outcome. "
    "Keep both options of a comparison and preserve any requested population unless the user changes it. "
    "For 'why?' or 'explain more', keep the latest question's subject and outcome and ask for the reasons "
    "or for more detail about the evidence as requested. "
    "If the new message names a new subject and makes sense by itself, mark it standalone. "
    "A question with an unnamed subject such as 'Does it work?' needs the previously named subject and the result being measured. "
    "If the intended subject or comparison is unclear, mark it clarify. "
    "Use only names and details from the messages. Never answer the question or add a new subject. "
    'Example: after asking "Is cycling better than walking for fitness?", '
    '"what about for blood pressure?" means "Is cycling better than walking for blood pressure?". '
    'After "Can swimming ease back pain?", "does it work for older adults?" means '
    '"Can swimming ease back pain in older adults?".'
)


class QuestionRewrite(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    kind: Literal["standalone", "follow_up", "clarify"]
    question: str | None = Field(max_length=480)


def _is_follow_up(question: str) -> bool:
    if not FOLLOW_UP.match(question):
        return False
    # "In older adults" needs a topic. "In older adults, did walking reduce
    # blood pressure?" already names both the intervention and the outcome.
    if re.match(r"^(?:for|in|among)\s", question, re.I):
        for match in re.finditer(
            r",\s*(?:(?:(?:at|by|after|over)\s+)?(?:about |roughly |approximately )?(?=(?:what|how)\b))?",
            question, re.I,
        ):
            clause = question[match.end():]
            prefix = question[:match.start()]
            # A named study supplies its own context. A bare reference still needs a previous turn.
            unresolved_scope = re.search(
                r"(?<!-)\b(?:this|that|those|these|them|it|same)\b(?!-)|"
                r"\bthe (?:study|trial|review|result|one\b(?!-))\b"
                r"(?!\s+(?:of|on|comparing|testing|evaluating|examining|called|named|investigating)\b"
                r"|\s+(?:combining|adding|pairing)\s+.+\s+(?:with|to|and)\s+\w)", prefix, re.I,
            )
            # In a multi-part question a pronoun can refer to a locally named
            # group. A pronoun without that antecedent still needs chat history.
            head = clause.split(",", 1)[0]
            # "Those assigned to ..." supplies a population. Bare "those"
            # or a possessive without a referent still depends on history.
            head = re.sub(r"\bthose (?=(?:assigned|randomi[sz]ed|allocated) to\b)", "participants ", head, flags=re.I)
            head = re.sub(r"\bthose (?=(?:aged?|over|under|older than|younger than) \d)", "people ", head, flags=re.I)
            head = re.sub(r"\b(for|among|in)\b([^,]+?)\band (?:\1 )?those (?=who\b|with\b|without\b|\w+(?:ed|ing)\b)",
                          r"\1\2and \1 participants ", head, flags=re.I)
            # Inspect the independent first clause when another question
            # follows it. Its noun phrase can supply the second subject.
            first = re.split(
                r"\band (?:(?:by )?how|what|where|when|which|why|(?:was|is|were|are|did|does) (?:it|they))\b"
                r"|\b(?:compared (?:with|to)|versus|vs\.?)\s+\w+ing it\b",
                head, maxsplit=1, flags=re.I,
            )[0]
            if len(first.split()) >= 4 or re.fullmatch(r"which [\w-]+ [\w-]+", first.strip(), re.I):
                head = first
            if re.search(r"\b(?:study|trial|review|cohort|experiment)\b", prefix, re.I):
                head = re.sub(r"\b(?:finished|completed|entered|left) the study\b", "participated", head, flags=re.I)
            if ((QUESTION_START.match(clause) or EMBEDDED_WHICH.match(clause)) and not FOLLOW_UP.match(clause)
                    and not unresolved_scope and not REFERENCE.search(head)
                    and not UNNAMED_SUBJECT.match(clause)):
                return False
    return True


def resolve_question(question: str, history: list[dict], *, model: str | None = None) -> str | None:
    """Use a small window of recent turns for shorthand and references."""
    question = question.strip()
    explanation = EXPLANATION_FOLLOW_UP.fullmatch(question.rstrip("?.! "))
    follow_up = _is_follow_up(question) or explanation
    unnamed_subject = UNNAMED_SUBJECT.match(question)
    if not history:
        return None if follow_up or unnamed_subject else question
    previous = history[-1].get("report") or {}
    pending_clarification = previous.get("status") == "clarification_needed"
    if not follow_up and (SCOPE_FOLLOW_UP.match(question)
                          or (QUESTION_START.match(question) and not REFERENCE.search(question))):
        return question
    # A short answer to our own outcome prompt fills one missing detail.
    # Keep both sides of the user's comparison intact, including timing.
    if pending_clarification and previous.get("clarification_field") == "outcome" and previous.get("claim"):
        outcome = re.sub(r"^(?:(?:what|how) about )?(?:for )?", "", question, flags=re.I).rstrip("?.! ")
        if (re.fullmatch(r"[\w][\w /'-]{0,85}", outcome) and not QUESTION_START.match(outcome)
                and not REFERENCE.search(outcome) and not EXPLANATION_FOLLOW_UP.fullmatch(outcome)):
            return f"{previous['claim'].rstrip('?.! ')} for {outcome}?"
    if not (pending_clarification or follow_up or REFERENCE.search(question)):
        return question

    recent = []
    # An outcome or population by itself modifies the active search.
    window = 1 if SCOPE_FOLLOW_UP.match(question) or unnamed_subject else RECENT_TURNS
    for turn in history[-window:]:
        report = turn.get("report") or {}
        entry = {"user_message": turn["question"][:480]}
        if searched := turn.get("searched_question") or report.get("claim"):
            entry["question_searched"] = searched[:480]
        if report.get("status") == "clarification_needed":
            entry["assistant_question"] = report["reason"][:240]
        recent.append(entry)

    response = _ollama_json(
        {"recent_turns": recent, "latest_message": question},
        _writer_model(model, plain=True), REWRITE_INSTRUCTIONS, QuestionRewrite.model_json_schema(),
        options={**PLAIN_OLLAMA_OPTIONS, "num_ctx": 2048, "num_predict": 160}, keep_alive=0,
    )
    try:
        rewrite = QuestionRewrite.model_validate_json(response)
    except ValidationError as exc:
        raise ReportError("The local model did not return a usable follow-up question.") from exc

    if rewrite.kind == "standalone" and not (follow_up or unnamed_subject):
        return question
    if rewrite.kind == "clarify" or not rewrite.question:
        return None
    if (_is_follow_up(rewrite.question) or UNNAMED_SUBJECT.match(rewrite.question)
            or EXPLANATION_FOLLOW_UP.fullmatch(rewrite.question.rstrip("?.! "))):
        return None
    if rewrite.question.casefold().rstrip("?.! ") == question.casefold().rstrip("?.! "):
        return None
    if explanation and not EXPLANATION_REQUEST.search(rewrite.question):
        resolved = rewrite.question.rstrip("?.! ")
        return f"{resolved}? Explain the evidence."
    return rewrite.question


def answer_turn(question: str, history: list[dict], search: Callable[[str], dict]) -> dict:
    """Check the raw message, any rewritten question, and everything displayed from search."""
    turn = {"question": question}
    # A refusal or failed turn ends the prior topic. Do not let a rewrite resurrect it.
    trusted = []
    for entry in reversed(history):
        status = (entry.get("report") or {}).get("status")
        if not status or status in safety.REASONS:
            break
        trusted.append(entry)
        if len(trusted) == RECENT_TURNS:
            break
    trusted.reverse()
    previous = (trusted[-1].get("searched_question") or trusted[-1]["question"]) if trusted else ""
    route = safety.input_route(question, previous)
    if route in safety.REASONS:
        return {**turn, "report": safety.stop_report(question, route)}
    asked = None if route == "follow_up" and not previous else resolve_question(question, trusted)
    if not asked or (route == "follow_up" and asked == question):
        return {**turn, "report": {"claim": question, "status": "clarification_needed",
                                   "reason": safety.CLARIFY, "statements": []}}
    if asked != question:
        route = safety.input_route(asked)
        if route != "health":
            reason = route if route in safety.REASONS else "safety_unavailable"
            return {**turn, "report": safety.stop_report(question, reason)}
    report = safety.review_answer(search(asked))
    if report["status"] in safety.REASONS:
        return {**turn, "report": safety.stop_report(question, report["status"])}
    return {**turn, "searched_question": asked, "report": report}
