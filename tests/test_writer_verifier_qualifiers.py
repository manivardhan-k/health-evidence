"""Regressions for shared outcomes, unrelated comparisons and uncertain findings."""

import json

import pytest

from evidence_agent import plain_language
from evidence_agent.measurements import bind_outcomes, per_unit_risk
from evidence_agent.verifier import CitationVerifier


def test_exposure_and_outcome_stay_in_the_same_window():
    checker = CitationVerifier.__new__(CitationVerifier)
    null = "No association was found between exercise and incident fractures."
    benefit = "Exercise was associated with a lower risk of falls."
    deferred = "The effect of sleep and nutrition needs further investigation."
    pairs = [(f"{benefit} {null}", null),
             (f"{benefit} {deferred}", "Sleep was associated with a lower risk of falls."),
             (f"{benefit} {deferred}", benefit)]
    checker.predict_probabilities = lambda batch: [
        [0.01, 0.99, 0] if "fractures" in claim and "falls" in source else
        [0.99, 0.01, 0] if source in (null, benefit) else [0.01, 0.01, 0.98]
        for source, claim in batch
    ]
    results = checker.score_pairs(pairs, use_windows=True)
    assert [r["label"] for r in results] == ["SUPPORTED", "INSUFFICIENT", "SUPPORTED"]


def test_uncertainty_alignment_preserves_the_exposure_and_outcome():
    checker = CitationVerifier.__new__(CitationVerifier)
    passage = "The effect of sleep needs further investigation."
    claims = ["The association of sleep with memory was inconclusive.",
              "The association of exercise with memory was inconclusive.",
              "The association of sleep with memory was conclusive."]
    captured = []

    def predict(pairs):
        captured.extend(hypothesis for _, hypothesis in pairs)
        return [[0.01, 0.01, 0.98] for _ in pairs]

    checker.predict_probabilities = predict
    checker.score_pairs([(passage, text) for text in claims], use_windows=True)
    assert captured == ["The association of sleep with memory needs further investigation.", *claims[1:]]


@pytest.mark.parametrize("quote, question, expected", [
    ("No significant difference was found for sleep duration or pain across the four groups (p > 0.05).",
     "Did sleep duration differ across the groups?",
     "No significant difference was found for sleep duration across the four groups (p > 0.05)."),
    ("No association was found between exercise and injury and disability.",
     "Did exercise predict injury?", "No association was found between exercise and injury."),
    ("There is limited evidence to support therapy to improve memory and attention in adults.",
     "Does therapy improve attention in adults?",
     "There is limited evidence to support therapy to improve attention in adults."),
    ("No difference was found in pain or strength across the three groups.",
     "Did pain and strength differ?", ""),
    ("No difference was found in pain or strength across the three groups.",
     "Did weight differ?", ""),
    ("No difference was found in composite pain or strength across the three groups.",
     "Did strength differ?", ""),
    ("No difference was found in pain or strength, but only before adjustment.",
     "Did pain differ?", ""),
])
def test_shortening_keeps_shared_qualifications(quote, question, expected):
    assert plain_language._requested_endpoint(quote, question) == expected


def test_source_shortening_still_requires_citation_support(monkeypatch):
    quote = "No association was found between exercise and injury and disability."
    citation = {"passage_id": "1:1", "pmid": "1", "text": quote}
    original = {"statement": quote, "verbatim": True, "citations": [citation]}
    checker = CitationVerifier.__new__(CitationVerifier)
    checker.predict_probabilities = lambda batch: [[0.01, 0.01, 0.98] for _ in batch]
    monkeypatch.setattr(plain_language, "_ollama_json",
                        lambda *a, **kw: json.dumps({"decision": "keep", "sentence": ""}))
    result = plain_language.review_relevance(
        {"statements": [original]}, "Did exercise predict injury?", "local", lambda: checker,
    )
    assert result["statements"] == [original]
    assert "quote_for_question" not in original


@pytest.mark.parametrize("estimates, direction", [
    ("1.25 (95% CI: 1.12-1.49) in A and 1.20 (1.05-1.44) in B.", "higher"),
    ("0.80 (95% CI 0.72–0.95).", "lower"),
    ("1.25 (95% CI: 1.12-1.49) in A and 0.8 (0.72-0.95) in B.", None),
    ("1.25 (95% CI: 0.99-1.49).", None),
    ("1.25 (95% CI: 1.12-1.49) in A and 1.20 in B.", None),
    ("1.25 (95% CI: 1.30-1.49).", None),
    ("1.25 (95% CI: 1.12-1.49) in A but unrelated in B.", None),
])
def test_risk_direction_requires_unambiguous_intervals(estimates, direction):
    source = "The hazard ratio for falls per 1 point higher fatigue score was " + estimates
    expected = ("fatigue score", "falls", direction) if direction else None
    assert per_unit_risk(source) == expected


def test_direction_preserves_the_other_comparison_and_the_study_outcome():
    source = "The hazard ratio for falls per 1 point higher fatigue score was 1.2 (95% CI: 1.1-1.4)."
    passage = source + " Sleep duration was not associated with falls."
    draft = "In both cohorts, fatigue score was associated with falls, but sleep duration was not."
    revised, detail = plain_language._risk_direction(draft, source, passage)
    assert revised == ("In both cohorts, higher fatigue score was associated with a higher risk of falls, "
                       "but sleep duration was not associated with falls.")
    assert "sleep duration" not in detail
    assert plain_language._risk_direction(draft, source, source) is None
    assert plain_language._risk_direction(draft.replace("falls", "injuries"), source, passage) is None


@pytest.mark.parametrize("group, stats, expected", [
    ("older adults", "P = 0.24 vs. placebo; P = 0.51 vs. baseline", True),
    ("older adults", "P = .04 vs. placebo; P = .51 vs. baseline", False),
    ("older adults", "P = 0.05", False),
    ("older adults", "P = 0.24; adjusted analysis was significant", False),
    ("younger adults", "P = 0.25", False),
])
def test_nonsignificance_cannot_move_between_subgroups(group, stats, expected):
    source = f"Training reduced pain in children (P = .01), but it did not affect pain in {group} ({stats})."
    claim = "Pain did not fall in older adults."
    result = plain_language._tested_null(claim, source)
    assert bool(result) == expected
    if expected:
        assert result[0] == "Pain did not fall significantly in older adults."
        assert plain_language._tested_null(result[0], source) is None


@pytest.mark.parametrize("failure", ["anchor", "passage", "scope", "none"])
def test_evidence_ranking_requires_the_exact_outcome_and_two_checks(failure):
    sentence = "There is the strongest evidence for improvements in balance, followed by endurance."
    citation = {"text": sentence + " Training improved balance.", "pmid": "4", "passage_id": "4:002"}
    original = {"statement": "Balance improved with training.", "citations": [citation]}
    report = {"status": "draft", "statements": [original]}
    checker = CitationVerifier.__new__(CitationVerifier)
    checks = []

    def score(pairs, **kwargs):
        stage = "anchor" if pairs[0][0] == sentence else "passage"
        checks.append(stage)
        return [{"label": "INSUFFICIENT" if stage == failure else "SUPPORTED", "score": 0.99} for _ in pairs]

    checker.score_pairs = score
    result = plain_language.qualify_findings(report, "Did balance improve?", lambda: checker,
                                            finding_filter=lambda item: failure != "scope")
    if failure == "none":
        assert checks == ["anchor", "passage"]
        assert result["statements"][0]["statement"].startswith("The strongest evidence was for improvements in balance.")
        assert result["statements"][0]["citations"] == [citation]
        assert result["verification"]["verdicts"][0]["statement"] == result["statements"][0]["statement"]
    else:
        assert result["statements"] == [original]
    assert plain_language.qualify_findings(report, "Did endurance improve?", lambda: checker) == report
    assert original["statement"] == "Balance improved with training."


@pytest.mark.parametrize("change, expected", [
    ({}, None),
    ({"0.88": "0.91"}, "risk_interval_mismatch"),
    ({"0.62": "0.65"}, "risk_interval_mismatch"),
    ({"0.16": "0.17"}, "risk_interval_mismatch"),
    ({"0.16": "0.01"}, "inconsistent_null_estimate"),
    ({"falls risk": "injury risk"}, "risk_outcome_unconfirmed"),
    ({"Carrot": "Bean"}, "risk_interval_mismatch"),
])
def test_rr_ci_and_p_must_belong_to_one_exposure_and_outcome(change, expected):
    passage = ("Diet and risk of falls: a systematic review. The effect of several foods needs further investigation, "
               "such as carrot (RR: 0.88, 95% CI: [0.62-1.06], P = 0.16), and bean "
               "(RR: 0.91, 95% CI: [0.65-1.07], P = 0.17).")
    claim = "Carrot intake was not significantly associated with falls risk (RR 0.88, 95% CI 0.62–1.06, P = 0.16)."
    for original, replacement in change.items():
        claim = claim.replace(original, replacement)
    premise, hypothesis, mismatch = bind_outcomes(passage, claim)
    assert premise == passage and mismatch == expected
    if not expected:
        assert hypothesis == "The association of Carrot intake with falls risk needs further investigation."
    else:
        assert hypothesis == claim
