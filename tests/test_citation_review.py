import json

import pytest

from evidence_agent import citation_review
from evidence_agent.verifier import CitationVerifier


def test_live_review_requires_explicit_opt_in(monkeypatch):
    monkeypatch.delenv("LIVE_CITATION_REVIEW", raising=False)
    assert not citation_review.live_review_enabled()
    monkeypatch.setenv("LIVE_CITATION_REVIEW", "1")
    assert citation_review.live_review_enabled()


def verify(monkeypatch, passage, claim, *, label="SUPPORTED", reason=None,
           decision="supported", evidence=(1,), contradiction=0.1):
    calls = []

    def judge(payload, *_args, **_kwargs):
        calls.append(payload)
        if decision == "offline":
            raise citation_review.ReportError("not installed")
        return json.dumps({"evidence": evidence, "decision": decision, "reported_result": passage,
                           "unsupported_detail": ""})

    monkeypatch.setattr(citation_review, "_ollama_json", judge)
    checker = CitationVerifier.__new__(CitationVerifier)
    checker.review = citation_review.citation_reviewer()
    checker.predict_probabilities = lambda pairs: [[0.0, contradiction, 1-contradiction] for _ in pairs]
    checker.score_pairs = lambda pairs, **kw: [dict(label=label, reason=reason, score=0.9) for _ in pairs]
    source = dict(pmid="77", passage_id="77:001", title="Exercise trial", text=passage)
    result = checker.verify({"statements": [{"statement": claim, "citations": [source]}]})
    return result["verification"]["verdicts"][0], calls


@pytest.mark.parametrize("decision", ["wrong_comparison", "wrong_outcome", "missing_evidence"])
def test_review_can_veto_confident_support(monkeypatch, decision):
    checked, _ = verify(monkeypatch, "Strength improved. Pain did not.", "Pain improved.", decision=decision)
    assert not checked["kept"]


@pytest.mark.parametrize("evidence,contradiction,accepted", [
    ([1], 0.12, True), ([2], 0.12, False), ([3], 0.12, False), ([1], 0.9, False), ([], 0.1, False),
])
def test_rescue_requires_the_selected_result_and_no_local_contradiction(monkeypatch, evidence, contradiction, accepted):
    checked, _ = verify(monkeypatch, "In runners, 3·2% stopped. Among cyclists 9.1% stopped.",
                        "In runners, 3.2% stopped.", label="CONTRADICTED",
                        evidence=evidence, contradiction=contradiction)
    assert checked["kept"] is accepted


@pytest.mark.parametrize("claim,reason", [
    ("Pain affected 8% of runners.", None), ("Pain affected 7% of runners.", "scope_mismatch"),
    ("Pain affected 7% of runners.", "percentage_basis_missing"), ("Pain improved.", None),
])
def test_no_override_of_missing_numbers_or_hard_checks(monkeypatch, claim, reason):
    checked, calls = verify(monkeypatch, "Pain affected 7% of runners.", claim, label="INSUFFICIENT", reason=reason)
    assert not checked["kept"] and not calls


@pytest.mark.parametrize("label", ["SUPPORTED", "INSUFFICIENT"])
def test_unavailable_reviewer_cannot_create_support(monkeypatch, label):
    checked, _ = verify(monkeypatch, "Pain affected 6%.", "Pain affected 6%.", label=label, decision="offline")
    assert checked["kept"] == (label == "SUPPORTED")
    assert checked["evidence_reviews"][0]["decision"] == "unavailable"
