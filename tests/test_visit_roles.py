"""Input contrasts for study descriptions, outcome units and measurement windows."""
import json

import pytest

from evidence_agent import plain_language, report, workflow
from evidence_agent.study_scope import StudyScope, evidence_spans, exact_quote, visits
from evidence_agent.verifier import CitationVerifier


def passage(text, *, pid="731", title="A training study", part=1, heading="Results"):
    return dict(pmid=pid, title=title, passage_id=f"{pid}:{part:03}", heading=heading, text=text,
                pubmed_url=f"https://pubmed.ncbi.nlm.nih.gov/{pid}/")


def allowed(q, p, *rest):
    scope = StudyScope(q, lambda _: [p, *rest])
    return scope.allows({"statement": p["text"], "citations": [p]})


@pytest.mark.parametrize("wording", [
    "In the 14-week training study, how many participants enrolled?",
    "How many people were enrolled in the 14-week study of training?",
])
def test_duration_can_identify_a_study_without_dating_enrollment(wording):
    n = passage("The investigators enrolled 83 participants.")
    methods = passage("Participants completed a 14-week course.", heading="Methods", part=2)
    assert allowed(wording, n, methods)
    assert not allowed(wording, n, {**methods, "text": "This was a 6-week trial."})
    assert not allowed(wording, n, {**methods, "pmid": "782"})
    assert not allowed(wording, n, {**methods, "text": "An earlier 14-week trial enrolled 25 patients."})
    assert not allowed(wording, n, {**methods, "text": "At 14 weeks, investigators planned a visit."})
    assert not allowed(wording, n, {**methods, "text": "Participants were 14 weeks old."})


def test_duration_does_not_substitute_for_visit_or_the_reverse():
    q = "In the 20-week trial, did strength improve by week 9?"
    p = passage("At week 9 strength improved.", title="A 20-week trial of stretching")
    assert allowed(q, p)
    assert not allowed(q, {**p, "text": "At week 20 strength improved."})
    assert not allowed(q, {**p, "title": "A 9-week study of stretching"})


def test_explicit_and_implicit_baseline_ranges_are_distinct():
    q = "Did accuracy change by week 16 in the study?"
    assert allowed(q, passage("At week 16 accuracy improved by 12 points, with a net change of 4 from week 0 to week 16."))
    assert not allowed(q, passage("At week 16 accuracy improved by 12 points, with a net change of 4 from week 5 to week 12."))
    assert not allowed(q, passage("Accuracy was 81% over weeks 0 to 16."))


@pytest.mark.parametrize("amount", [
    "The median duration was 4 days", "The mean length of stay was 4 days",
    "The difference was −4·0 days", "Staff reported a 4-day decrease in missed work",
])
def test_duration_of_an_outcome_is_not_a_measurement_visit(amount):
    assert not visits(amount)
    assert visits("At week 7, " + amount) == visits("week 7")


def test_follow_up_and_shared_units():
    assert set(visits("week 1 and 3 months")) == set(visits("week 1, month 3"))
    assert set(visits("week 1 and week 5")) == set(visits("1 week, 5 weeks"))
    assert set(visits("weeks 1 and 5")) == set(visits("1 week, 5 weeks"))
    assert visits("time to recovery was 15 days at week 8") == visits("week 8")
    assert set(visits("At 4 weeks of treatment, recovery had improved.")) == set(visits("week 4"))
    assert visits("What was the 6-week reduction in fatigue?") == visits("6-week")
    assert not visits("Participants received 4 weeks of treatment.")


def test_independently_dated_clauses_remain_verbatim_and_locally_bound():
    a = "At week 7, strength rose by 8 points"
    b = "at week 13, strength fell by 2 points."
    text = a + "; " + b
    assert evidence_spans(text) == [a, b]
    assert exact_quote(a, text) and exact_quote(b, text)
    assert not exact_quote("strength fell by 2 points.", text)
    p = passage(text)
    scope = StudyScope("What was the change in strength at week 13?", lambda _: [p])
    assert scope.results(p) == [b]
    for sentence, expected in [(a, False), (b, True), (text, False)]:
        assert scope.allows(dict(statement=sentence, citations=[p])) is expected


@pytest.mark.parametrize("text", [
    "In adults at week 7, strength rose by 8 points; at week 13, it fell by 2 points.",
    "At week 7, strength improved (p=0.03; 95% CI 1–3).",
    "At week 7, strength rose in the younger subgroup; at week 13, strength fell in the older subgroup.",
    "At week 7, strength rose; differences at week 13 were not significant.",
    "At week 7, accuracy improved; at week 13, fatigue was worse.",
])
def test_mixed_visits_cannot_rescue_missing_context(text):
    assert evidence_spans(text) == [text]
    assert not allowed("How did strength change at week 13?", passage(text))


def test_specific_paper_lookup_uses_unranked_results_without_opening_another_study(monkeypatch):
    q = "For PMID 742, did recall improve after 6 weeks?"
    wanted = passage("At six weeks recall improved.", pid="742", part=3)
    other = passage("At six weeks recall was unchanged.", pid="101")
    class Index:
        index = {"records_sha256": "fixture"}
        def __init__(self, root): pass
        def search_multi(self, *_args, **_kwargs): return [other]
        def get_paper_passages(self, pid):
            assert pid == "742"
            return [passage("Methods are described below.", pid=pid, heading="Methods"), wanted]

    def select(payload, *_a, **_kw):
        choices = [s["text"] for p in payload["passages"] for s in p["sentences"]]
        assert choices == [wanted["text"]]
        return json.dumps({"findings": [{"question_part": "recall", "sentence_id": 1}]})

    monkeypatch.setattr(workflow, "PassageSearch", Index)
    monkeypatch.setattr(report, "_ollama_json", select)
    monkeypatch.setattr(plain_language, "_ollama_json", lambda *_a, **_kw: json.dumps({
        "decision": "answers", "answered_gaps": [],
    }))
    r = workflow.run_workflow(q, plain=True, evidence_first=True, get_checker=lambda: CitationVerifier.__new__(CitationVerifier))
    answer, = r["statements"]
    assert answer["quote_for_question"] == q
    assert answer["citations"][0]["passage_id"] == wanted["passage_id"]


@pytest.mark.parametrize("label", ["6 h", "6\u2009h", "6-h", "6h", "6 hr"])
def test_abbreviated_hour_matches_only_same_visit_and_preserves_quote(label):
    q = "What was the change at six hours?"
    text = f"At {label}, the mean difference was 2.3."
    assert allowed(q, passage(text))
    assert not allowed("What was the change at three hours?", passage(text))
    assert exact_quote(text, text)


def test_hour_abbreviation_leaves_non_times_and_other_units_alone():
    for text in ["The HR was 2.7.", "A 6-H pencil was tested.", "There were 6 healthy volunteers.",
                 "The marker was 4 hCG units.", "The total was 4 mg/h.", "The interval was 6 Hz."]:
        assert not visits(text)
    assert visits("at 1.5 h").keys() == visits("at 90 minutes").keys()
    assert visits("day 6").keys() != visits("6 h").keys()
