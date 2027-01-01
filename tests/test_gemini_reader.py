"""Offline contracts for the opt-in Gemini reader. Never send test data to an API."""

import json
from types import SimpleNamespace

import pytest
import requests

from evidence_agent import gemini_reader as gemini, live_pubmed
from evidence_agent.report import ReportError


@pytest.fixture
def papers(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
    monkeypatch.setenv("ENABLE_GEMINI_RESEARCH", "1")
    monkeypatch.setattr(gemini, "rank_papers", lambda q, rows: rows)
    return [dict(title=f"Paper {n}", pmid=str(n), pubmed_url=f"https://pubmed.ncbi.nlm.nih.gov/{n}/",
                 abstract=f"Group {n} completed a task. Scores rose by {n} points.", private="not public")
            for n in (10, 20)]


def test_selection_bound_to_one_exact_source_and_no_hidden_notes(monkeypatch, papers):
    calls = []

    def reply(prompt, data, schema, key):
        calls.append(data)
        if prompt == gemini.SELECT:
            assert schema["properties"]["sentence"]["maximum"] == 4
            assert data["papers"][1]["sentences"][-1] == [4, "Scores rose by 20 points."]
            return '{"comparison":"internal note","sentence":4}'
        assert data["paper"]["abstract"] == papers[1]["abstract"]
        assert data["selected_result"] == "Scores rose by 20 points."
        assert "internal note" not in json.dumps(data)
        assert set(schema["properties"]) == {"outcome_match", "answer"}
        return '{"outcome_match":"direct","answer":"Scores rose."}'

    monkeypatch.setattr(gemini, "_generate", reply)
    report = gemini.read_public_studies("What changed?", papers)
    assert report["workflow"]["selected_pmid"] == "20"
    assert report["statements"][0]["citations"][0]["text"] == papers[1]["abstract"]
    assert report["statements"][0]["statement"] == "Scores rose."
    assert len(calls) == 2
    assert not any(x in json.dumps(calls) for x in ["pmid", "pubmed_url", "private", "fake-test-key"])
    assert not any(x in json.dumps(report) for x in ["fake-test-key", "internal note"])


@pytest.mark.parametrize("choice", [-1, 5, True, "3"])
def test_bad_sentence_id_stops_without_a_second_call(monkeypatch, papers, choice):
    def select(prompt, *args):
        assert prompt == gemini.SELECT
        return json.dumps(dict(comparison="Check", sentence=choice))

    monkeypatch.setattr(gemini, "_generate", select)
    with pytest.raises(ReportError, match="invalid selection"):
        gemini.read_public_studies("What changed?", papers)


@pytest.mark.parametrize("text", ["See [1]", "http://example.test", "PMID 321", "x" * 651])
def test_generated_sources_or_oversized_answer_fail_closed(monkeypatch, papers, text):
    results = iter(['{"comparison":"","sentence":1}', json.dumps(dict(outcome_match="direct", answer=text))])
    monkeypatch.setattr(gemini, "_generate", lambda *_: next(results))
    with pytest.raises(ReportError, match="invalid text"):
        gemini.read_public_studies("What changed?", papers)


@pytest.mark.parametrize("selected,outcome_match,answer", [
    (0, "direct", ""),
    (2, "proxy_or_related", ""),
    (2, "mismatch", "Scores rose."),
])
def test_can_abstain_at_either_stage(monkeypatch, papers, selected, outcome_match, answer):
    results = iter([
        json.dumps(dict(comparison="", sentence=selected)),
        json.dumps(dict(outcome_match=outcome_match, answer=answer)),
    ])
    monkeypatch.setattr(gemini, "_generate", lambda *_: next(results))
    report = gemini.read_public_studies("What changed?", papers)
    assert not report["statements"] and report["status"] == "insufficient_evidence"
    assert len(list(results)) == int(selected == 0)


def test_related_measure_keeps_the_qualified_finding_without_extra_text(monkeypatch, papers):
    answer = "Scores rose in group 10. The effect on everyday tasks remains unclear."
    replies = iter(['{"comparison":"","sentence":2}', json.dumps(dict(outcome_match="proxy_or_related", answer=answer))])
    monkeypatch.setattr(gemini, "_generate", lambda *_: next(replies))
    report = gemini.read_public_studies("Did everyday tasks get easier?", papers)
    assert report["workflow"]["outcome_match"] == "proxy_or_related"
    assert report["statements"][0]["statement"] == answer
    assert report["statements"][0]["citations"][0]["pmid"] == "10"


def test_writer_rejects_extra_generated_fields(monkeypatch, papers):
    replies = iter(['{"comparison":"","sentence":2}',
                    '{"outcome_match":"direct","answer":"Scores rose.","limitations":"A guess."}'])
    monkeypatch.setattr(gemini, "_generate", lambda *_: next(replies))
    with pytest.raises(ReportError, match="invalid selection or answer"):
        gemini.read_public_studies("What changed?", papers)


def test_configured_key_alone_cannot_enable_hosted_reader(monkeypatch, papers):
    monkeypatch.delenv("ENABLE_GEMINI_RESEARCH")
    monkeypatch.setattr(gemini, "_generate", lambda *_: pytest.fail("Unexpected external request"))
    with pytest.raises(ReportError, match="disabled"):
        gemini.read_public_studies("What changed?", papers)


@pytest.mark.parametrize("enabled,confirmed", [(True, False), (False, True), (True, True)])
def test_snapshot_requires_both_opt_ins(monkeypatch, papers, enabled, confirmed):
    from evidence_agent import everyday
    monkeypatch.setenv("ENABLE_GEMINI_RESEARCH", str(int(enabled)))
    monkeypatch.setattr(everyday, "answer", lambda *a, **kw: {"path": "local"})
    monkeypatch.setattr(gemini, "read_public_studies", lambda *a: {"path": "hosted"})
    snapshot = dict(query="general", fetched_at=1, requested_limit=10, search_result_count=2,
                    selected_pmids=["10", "20"], records=papers)
    report = live_pubmed.report_from_snapshot("What changed?", snapshot, 10, everyday_model="local",
                                               public_test=confirmed, evidence_only=False)
    assert report["path"] == ("hosted" if enabled and confirmed else "local")


@pytest.mark.parametrize("mode", ["timeout", "redirect", "wrong_model", "safety", "bad_json", "quota", "valid"])
def test_api_boundary_never_logs_provider_data_or_redirects(monkeypatch, mode):
    def post(self, url, **kwargs):
        assert self.trust_env is False and kwargs["allow_redirects"] is False
        assert url == gemini.ENDPOINT and "secret" not in url
        assert kwargs["headers"]["x-goog-api-key"] == "secret"
        if mode == "timeout":
            raise requests.Timeout("secret")
        response = dict(modelVersion="other" if mode == "wrong_model" else gemini.MODEL,
                        candidates=[dict(finishReason="SAFETY" if mode == "safety" else "STOP",
                                         content=dict(parts=[{"thought": True, "text": "private"}, {"text": "ok"}]))])
        code = {"redirect": 302, "quota": 429}.get(mode, 200)
        return SimpleNamespace(status_code=code, json=lambda: [] if mode == "bad_json" else response)

    monkeypatch.setattr(requests.Session, "post", post)
    if mode == "valid":
        assert gemini._generate("", {}, {}, "secret") == "ok"
    else:
        with pytest.raises(ReportError) as info:
            gemini._generate("", {}, {}, "secret")
        assert "secret" not in str(info.value)


@pytest.mark.parametrize("stage,status,expected_calls", [
    ("selection", 429, 3), ("writing", 503, 4), ("selection", "timeout", 3),
])
def test_transient_error_restarts_locally_on_same_evidence(monkeypatch, papers, stage, status, expected_calls):
    from evidence_agent import everyday
    posts = []
    local = []

    def post(self, url, **kwargs):
        posts.append(url)
        if stage == "writing" and len(posts) == 1:
            first = {"modelVersion": gemini.MODEL, "candidates": [{"finishReason": "STOP", "content": {
                "parts": [{"text": '{"comparison":"private","sentence":3}'}]}}]}
            return SimpleNamespace(status_code=200, json=lambda: first)
        if status == "timeout":
            raise requests.Timeout("sensitive")
        return SimpleNamespace(status_code=status)

    def answer(q, recs, model, *, topic):
        local.append((q, recs, model, topic))
        return {"status": "insufficient_evidence", "statements": [], "workflow": {"model": model}}

    monkeypatch.setattr(requests.Session, "post", post)
    monkeypatch.setattr(gemini.time, "sleep", lambda s: None)
    monkeypatch.setattr(everyday, "answer", answer)
    snapshot = dict(query="general", fetched_at=1, requested_limit=10, search_result_count=2,
                    selected_pmids=["10", "20"], records=papers)
    result = live_pubmed.report_from_snapshot("What changed?", snapshot, 10, everyday_model="local",
                                              public_test=True, topic=("task",), evidence_only=False)
    assert len(posts) == expected_calls
    assert local == [("What changed?", papers, "local", ("task",))]
    assert result["workflow"]["local_fallback"]
    assert "selected_pmid" not in result["workflow"]


def test_refused_or_invalid_output_does_not_trigger_local_fallback(monkeypatch, papers):
    from evidence_agent import everyday

    def decline(*args):
        raise ReportError("No publishable output")

    monkeypatch.setattr(gemini, "read_public_studies", decline)
    monkeypatch.setattr(everyday, "answer", lambda *a, **kw: pytest.fail("Unexpected fallback"))
    snapshot = dict(query="general", fetched_at=1, requested_limit=10, search_result_count=2,
                    selected_pmids=["10", "20"], records=papers)
    with pytest.raises(ReportError, match="publishable"):
        live_pubmed.report_from_snapshot("What changed?", snapshot, 10, everyday_model="local",
                                         public_test=True, evidence_only=False)


@pytest.mark.parametrize("match,second,keep", [
    ("direct", "This proves the program always works.", False),
    ("direct", "The other group improved by 2.5 points.", True),
    ("direct", "Results were uncertain at follow-up.", True),
    ("direct", "The difference was not statistically significant.", True),
    ("direct", "The trial included 99 people.", False),
    ("proxy_or_related", "The score does not measure daily functioning.", True),
])
def test_reader_keeps_finding_and_qualifications(monkeypatch, papers, match, second, keep):
    papers[0]["abstract"] += " The other group improved by 2.50 points."
    first = "Scores rose by 10 points."
    text = f"{first} {second}"
    replies = iter(['{"comparison":"","sentence":1}', json.dumps(dict(outcome_match=match, answer=text))])
    monkeypatch.setattr(gemini, "_generate", lambda *_: next(replies))
    report = gemini.read_public_studies("How did the scores change?", papers)
    assert report["statements"][0]["statement"] == (text if keep else first)


@pytest.mark.parametrize("match", ["direct", "proxy_or_related"])
@pytest.mark.parametrize("text, expected", [
    ("Of those surveyed, 17 people (12.5%) replied.", "Of those surveyed, 17 people replied."),
    ("Six sites had 8 patients (20%) and 4 participants (10%).", "Six sites had 8 patients and 4 participants."),
    ("The rate fell by 20% in 8 people.", "The rate fell by 20% in 8 people."),
    ("The dose was 8 mg (20%).", "The dose was 8 mg (20%)."),
    ("Among 8 subjects (95% CI 1 to 3), scores rose.", "Among 8 subjects (95% CI 1 to 3), scores rose."),
])
def test_report_people_as_counts_without_reassigning_a_percentage(match, text, expected):
    assert gemini._finding_text(text, match, text) == expected
