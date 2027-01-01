"""Exercise the select, verify and quote-review path used by live and saved chat."""
import json

import pytest

from evidence_agent import plain_language, report, workflow
from evidence_agent.verifier import CitationVerifier


@pytest.mark.parametrize("question,expected", [
    ("Did the WEST trial report a reduction?", True),
    ("In the cohort, did more sleep predict recovery?", True),
    ("In the atorvastatin review, did pressure fall?", True),
    ("How much did pain change versus placebo?", True),
    ("Can exercise improve mood?", False),
    ("Across trials, did yoga help with sleep?", False),
])
def test_study_lookup(question, expected):
    assert workflow._is_study_lookup(question) is expected


class Index:
    index = {"records_sha256": "fixture"}

    def __init__(self, _):
        pass

    def get_paper_passages(self, pmid):
        return [p for p in self.search_multi() if p["pmid"] == pmid]

    def search_multi(self, *_args, **_kwargs):
        return [{"pmid": "12345678", "passage_id": "12345678:001",
                 "title": "WEST study of pain and function", "heading": "Results",
                 "text": "Pain improved, but function did not differ significantly. The pilot measured sleep."}]


@pytest.fixture
def run(monkeypatch):
    monkeypatch.delenv("EVIDENCE_REVIEW_MODEL", raising=False)
    monkeypatch.setattr(workflow, "PassageSearch", Index)
    monkeypatch.setattr(workflow, "_ollama_draft", lambda *a, **k: pytest.fail("rewrote the source"))
    monkeypatch.setattr(workflow, "explain_selected_findings", lambda *a, **k: pytest.fail("extra rewrite"))
    checker = CitationVerifier.__new__(CitationVerifier)

    def answer(decision="answers", question="In the WEST trial, did pain and function improve?", missing=False,
               models=None, model=None, online=False):
        def choose(payload, selector, *_args, **_kwargs):
            if models is not None:
                models.append(selector)
            choices = [{"question_part": "pain and function", "sentence_id": 1}]
            if missing:
                choices.append({"question_part": "Invented finding", "sentence_id": None})
            return json.dumps({"findings": choices})

        def review(payload, reviewer, *_args, **_kwargs):
            if models is not None:
                models.append(reviewer)
            assert payload["quote"] == "Pain improved, but function did not differ significantly."
            if isinstance(decision, Exception):
                raise decision
            return json.dumps({"decision": decision, "answered_gaps": []})

        monkeypatch.setattr(report, "_ollama_json", choose)
        monkeypatch.setattr(plain_language, "_ollama_json", review)
        return workflow.run_workflow(question, model=model, plain=True, evidence_first=True,
                                     fetch_pmc=online, get_checker=lambda: checker)

    return answer


@pytest.mark.parametrize("question", ["Did pain improve?", "In the WEST trial, did pain improve?"])
def test_live_paper_reader_keeps_reviewed_quotes_without_prose(run, question):
    result = run(online=True, question=question)
    assert result["workflow"]["mode"] == "evidence_first"
    assert result["workflow"]["review_model"] == workflow.DEFAULT_EVIDENCE_REVIEWER
    assert result["statements"][0]["quote_for_question"] == question


def test_live_review_rejection_keeps_quote_out_of_answer(run):
    result = run(online=True, decision="unclear")
    assert result["workflow"]["quote_reviews"][0]["decision"] == "unclear"
    assert not any(item.get("quote_for_question") for item in result["statements"])


def test_reviewer_can_change_without_changing_selection(run, monkeypatch):
    models = []
    monkeypatch.setenv("EVIDENCE_REVIEW_MODEL", "separate-local-model")
    result = run(models=models)
    assert models == [report.DEFAULT_MODEL, "separate-local-model"]
    assert result["workflow"]["review_model"] == models[1]
    assert result["writer"]["model"] == models[0]


def test_explicit_model_still_controls_both_steps(run):
    models = []
    run(models=models, model="my-test-model")
    assert models == ["my-test-model", "my-test-model"]


@pytest.mark.parametrize("decision, reason", [
    ("invalid", "invalid_response"),
    (report.ReportError("unavailable"), "model_request_failed"),
])
def test_unavailable_review_never_promotes_a_quote(run, decision, reason):
    result = run(decision=decision)
    review, = result["workflow"]["quote_reviews"]
    assert review["decision"] == "unavailable"
    assert review["reason"] == reason
    assert not any(item.get("quote_for_question") for item in result["statements"])


def test_compound_quote_is_reviewed_intact(run):
    result = run(missing=True)
    item, = result["statements"]
    assert item["quote_for_question"] == result["claim"]
    assert item["statement"] == "Pain improved, but function did not differ significantly."
    assert item["citations"][0]["passage_id"] == "12345678:001"
    assert result["workflow"]["mode"] == "evidence_first"
    assert result["verification"]["verdicts"][0]["citations"][0]["reason"] == "verbatim_match"
    assert result["partial"] and not result.get("unanswered_parts")


@pytest.mark.parametrize("decision", ["different_scope", "unclear", "invalid"])
def test_bad_scope_cannot_enter_main_answer(run, decision):
    result = run(decision)
    assert all("quote_for_question" not in x for x in result["statements"])
    assert result["workflow"]["quote_reviews"][0]["decision"] != "answers"


def test_missing_specific_paper_abstains(run):
    result = run(question="In the WEST trial (PMID 87654321), did pain improve?")
    assert result["status"] == "insufficient_evidence" and not result["statements"]


@pytest.mark.parametrize("question", [
    "In WEST, did pain and function improve?",
    "Did pain and function improve?",
    "Across trials, did pain and function improve?",
])
def test_explicit_evidence_first_never_silently_uses_the_writer(run, question):
    result = run(question=question)
    assert result["workflow"]["mode"] == "evidence_first"
    assert result["statements"][0]["quote_for_question"] == question


def test_no_writer_fallback_when_a_named_study_lacks_a_visit(run):
    result = run(question="In WEST, did function improve after 9 weeks?")
    assert result["workflow"]["mode"] == "evidence_first"
    assert not result["statements"]


def test_search_query_fragments_are_not_answer_requirements(monkeypatch):
    question = "In the blue versus red pencil study, did accuracy improve?"
    assert len(report.analyze_question(question).sub_questions) > 1
    sent = []

    def select(payload, *args, **kwargs):
        sent.append(payload)
        return json.dumps({"findings": [{"question_part": "accuracy", "sentence_id": 1}]})

    monkeypatch.setattr(report, "_ollama_json", select)
    p = {**Index(None).search_multi()[0], "title": "Pencil colors", "text": "Accuracy improved."}
    result = report._ollama_select_evidence(question, [p], "fake", evidence_first=True)
    assert sent[0]["question"] == question and "question_parts" not in sent[0]
    assert result["statements"][0]["statement"] == p["text"]
