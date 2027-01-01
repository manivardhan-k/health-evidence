import json

import pytest

from evidence_agent import plain_language
from evidence_agent.verifier import CitationVerifier


@pytest.mark.parametrize(("evidence_fails", "kept"), [("sentence", False), ("passage", False), ("neither", True)])
def test_recovery_requires_support_from_the_sentence_and_the_paper(monkeypatch, evidence_fails, kept):
    sentence = "Training improved balance."
    text = f"A group of participants was followed. {sentence}"
    passage = {"passage_id": "1:001", "pmid": "1", "heading": "Results", "title": "Trial", "text": text}
    checker = CitationVerifier.__new__(CitationVerifier)
    def score(pairs, **_):
        return [
            {"label": "CONTRADICTED" if evidence_fails == ("sentence" if source == sentence else "passage")
             else "SUPPORTED", "score": 0.99} for source, _ in pairs
        ]
    monkeypatch.setattr(checker, "score_pairs", score)
    monkeypatch.setattr(plain_language, "_ollama_json", lambda *_a, **_k: json.dumps({"answer": "Training helped balance."}))
    results, trace = plain_language.recover_plain_findings(
        "Did training help balance?", [passage], "local", checker, rank=lambda _, s: s, finding_filter=None,
    )
    assert bool(results) is kept
    assert trace["checked"][0]["source_sentence"] == sentence
    if kept:
        assert results[0]["citations"][0]["text"] == text
        assert results[0]["citations"][0]["supporting_sentence"] == sentence
        assert trace["verification"]["verdicts"][0]["statement"] == results[0]["statement"]


def test_recovery_does_not_substitute_qualitative_evidence_for_a_dose():
    assert plain_language.recover_plain_findings(
        "What dose was studied?", [], "local", None, rank=lambda *_: pytest.fail("Unexpected search"),
        finding_filter=None,
    )[0] == []


def test_scope_review_recovers_supported_heart_finding_after_unsuccessful_model_edit(monkeypatch):
    original = ("Oil consumption was associated with a lower risk of cardiovascular disease "
                "and all-cause mortality, but not with cancer risk.")
    citation = {"pmid": "123", "passage_id": "123:002", "text": original}
    report = {"status": "draft", "statements": [{"statement": original, "citations": [citation]}]}
    def reply(payload, *_args, **_kwargs):
        if "remove_outcomes" in payload:
            return json.dumps({"answer": original})
        return json.dumps({"decision": "keep", "sentence": ""})
    monkeypatch.setattr(plain_language, "_ollama_json", reply)
    checker = CitationVerifier.__new__(CitationVerifier)
    checker.score_pairs = lambda pairs, **kw: [{"label": "SUPPORTED", "score": 1.0} for _ in pairs]
    result = plain_language.review_relevance(report, "What about heart health?", "local", lambda: checker)
    assert result["statements"][0]["statement"] == "Oil consumption was associated with a lower risk of cardiovascular disease."
    assert result["statements"][0]["citations"] == [citation]
    multi = plain_language.review_relevance(report, "What about heart health, all-cause mortality, and cancer?", "local", lambda: checker)
    assert multi["statements"] == report["statements"]


def test_coordinated_nouns_do_not_drop_single_outcome_guidance(monkeypatch):
    text = "Avocado oil contains plant stanols and sterols that help prevent cholesterol absorption."
    report = {"statements": [{"statement": text, "citations": []}]}
    monkeypatch.setattr(plain_language, "_ollama_json", lambda *a, **kw: pytest.fail("No second outcome"))
    result = plain_language.review_relevance(report, "What guidance is available for heart health?",
                                            "local", None, general_guidance=True)
    assert result["statements"][0]["statement"] == text


def test_each_checked_quote_is_edited_in_place_or_kept_with_its_source(monkeypatch):
    a = "Treatment showed no significant differences in sleep onset latency."
    b = "It was less common in those participants."
    def quote(t, ident):
        return {"statement": t, "verbatim": True, "question_parts": [ident], "citations": [
            {"pmid": "1", "title": "Trial", "passage_id": ident, "text": t}]}
    first = {"statement": "Treatment improved sleep duration.", "citations": [{"text": "Treatment improved sleep duration."}]}
    report = {"status": "draft", "claim": "Did treatment help sleep?", "statements": [first, quote(a, "a"), quote(b, "b")]}
    checker = CitationVerifier.__new__(CitationVerifier)
    checker.predict_probabilities = lambda pairs: [[.98, .01, .01] if p == h else [.01, .98, .01] for p, h in pairs]
    monkeypatch.setattr(plain_language, "_ollama_json", lambda *a, **kw: '{"answer":"It cures insomnia."}')
    out = plain_language.explain_selected_findings(report, report["claim"], "model", lambda: checker)
    answered, edited, fallback = out["statements"]
    assert answered == first and fallback == report["statements"][2]
    assert edited["question_parts"] == ["a"] and edited["citations"] == report["statements"][1]["citations"]
    assert edited["statement"] == "Treatment showed no clear difference in the time it took to fall asleep."
    for wrong in (edited["statement"].replace("no clear difference", "a clear improvement"), "Treatment helped everyone."):
        assert not checker.verify({"statements": [{**edited, "statement": wrong}]})["statements"]
    assert not checker.verify({"statements": [{**edited, "citations": [{"text": "Unrelated passage."}]}]})["statements"]


def test_abbreviations_require_same_study_context_and_preserve_comparison_and_quantity():
    from evidence_agent.reader_wording import reader_wording
    quote = "RT and aerobic training showed no significant difference in HbA1c (p=0.42)."
    assert reader_wording(quote, {"title": "A review of resistance training"}).startswith("Strength training and aerobic exercise")
    ambiguous = reader_wording(quote, {"title": "Radiotherapy and resistance training"})
    assert ambiguous.startswith("RT") and "no clear difference" in ambiguous and "p=0.42" in ambiguous
    assert "RT" in reader_wording("RT reduced pain.", {"title": "A review of resistance training"})
    assert reader_wording("There were no serious adverse events.", {}) == "There were no serious adverse events."
    assert reader_wording("Each 1000 IU/day vitamin D3 supplementation slightly reduced symptoms.", {}) == (
        "Each 1000 IU per day of vitamin D3 supplements slightly reduced symptoms."
    )


@pytest.mark.parametrize("scenario", ["new_quantity", "one_direction_only", "wrong_scope", "accurate"])
def test_generated_rewording_requires_quantity_fidelity_two_way_support_and_scope(monkeypatch, scenario):
    quote = "The trial reported fewer falls in the intervention group."
    answer = "The group had 7 fewer falls." if scenario == "new_quantity" else "The group had fewer falls."
    item = {"statement": quote, "verbatim": True, "citations": [{"pmid": "1", "passage_id": "1:1",
            "title": "Study", "text": quote}], "question_parts": ["falls"]}
    monkeypatch.setattr(plain_language, "_ollama_json", lambda *a, **kw: json.dumps({"answer": answer}))
    checker = CitationVerifier.__new__(CitationVerifier)
    checker.predict_probabilities = lambda pairs: [
        [.02, .02, .96] if scenario == "one_direction_only" and p == answer and h == quote else [.98, .01, .01]
        for p, h in pairs]
    out = plain_language.explain_selected_findings({"status": "draft", "statements": [item]}, "What about falls?",
                                                  "local", lambda: checker, lambda _: scenario != "wrong_scope")
    assert out["statements"][0]["statement"] == (answer if scenario == "accurate" else quote)


def test_rewrite_preserves_the_negative_finding_and_uses_the_cited_population():
    from evidence_agent.reader_wording import reader_wording
    sample = "The results of this randomized clinical trial found no meaningful benefit of using treatment with X to reduce fatigue in patients with HGG."
    assert reader_wording(sample, {"title": "Fatigue in patients with high-grade glioma"}) == (
        "This randomized trial found no meaningful benefit from X to reduce fatigue in patients with high-grade glioma."
    )
    assert "HGG" in reader_wording(sample, {"title": "Fatigue"})
