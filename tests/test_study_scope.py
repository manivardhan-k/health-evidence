"""Contrast cases use arbitrary identifiers and visits, without benchmark fixtures."""
import json
import random
import string

import pytest

from evidence_agent import plain_language, report, workflow
from evidence_agent.study_scope import StudyScope, evidence_spans, visits
from evidence_agent.verifier import CitationVerifier


def paper(title, text, pmid="89765432", heading="Results"):
    return {"pmid": pmid, "title": title, "text": text, "heading": heading,
            "passage_id": f"{pmid}:001", "pubmed_url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"}


def finding(p, wording=None):
    return {"statement": wording or p["text"], "citations": [p]}


def check(question, p, wording=None, siblings=()):
    return StudyScope(question, lambda _: list(siblings)).allows(finding(p, wording))


def test_generated_name_and_visit_swaps_do_not_depend_on_values_or_case_order():
    rng = random.Random(992)
    for _ in range(24):
        name = "".join(rng.choices(string.ascii_uppercase, k=7))
        visit, other = rng.sample(range(2, 80), 2)
        q = f"In the {name} trial, what was the sleep score at {visit} weeks?"
        text = f"Sleep scores fell by 3 points at week {visit}."
        good = paper(f"{name}: a randomized trial", text)
        assert check(q, good)
        assert not check(q, paper(f"{name}-2 trial", text))
        assert not check(q, paper(f"Trial of {name[::-1]}", text))
        assert not check(q, {**good, "text": f"Sleep scores fell by 3 points at week {other}."})
        assert not check(q, {**good, "text": "Sleep scores fell by 3 points."})
        assert check(q, good)


def test_request_order_is_irrelevant_when_a_trial_or_visit_changes():
    """Use unique labels, equivalent units, missing information and near misses."""
    rng = random.Random(283153)
    examples = []
    for i in range(100):
        label = "".join(rng.choices(string.ascii_uppercase, k=6)) + "-" + str(rng.randint(1, 99))
        week = rng.randint(3, 96)
        result = f"At {7 * week} days, the mean score was {rng.randrange(100)}."
        p = paper(label + " trial", result, pmid=str(50000000 + i))
        prompt = "In the {} trial, what was the mean score at week {}?"
        q = prompt.format(label, week)
        examples.extend([
            (q, p, True),
            (prompt.format(label, week + 1), p, False),
            (prompt.format(label + "0", week), p, False),
            (q, {**p, "title": label + "0 trial"}, False),
            (q, {**p, "text": "The mean score was 40."}, False),
            (q, {**p, "title": "A randomized trial"}, False),
        ])

    for _ in range(2):
        for q, p, expected in examples:
            scope = StudyScope(q, lambda _, passage=p: [passage])
            assert (scope.accepts_passage(p) and scope.allows(finding(p))) is expected
        rng.shuffle(examples)


@pytest.mark.parametrize("q,source,ok", [
    ("at month 9", "after nine months", True),
    ("at 24 months", "at two years", True),
    ("at 21 days", "at week 3", True),
    ("at 4 weeks", "at month 1", False),
    ("at 6 weeks", "at week 16", False),
    ("at 3 years", "at month 3", False),
    ("at 10 wks", "at week 10", True),
    ("at 6 months", "at 6 yrs.", False),
    ("after 18 months", "after 1.5 years", True),
    ("at visit 2", "at visit 3", False),
    ("at week 2", "at week 12", False),
    ("at weeks 3 to 8", "during weeks 3 through 8", True),
    ("at weeks 3 to 8", "during weeks 5 through 8", False),
    ("from week 3 to week 8", "at week 8", False),
    ("at 6 months", "in the 6-month treatment group", False),
    ("at week 7", "after a 7-week course", False),
    ("at year 4", "in 4-year-old participants", False),
])
def test_visits_and_windows(q, source, ok):
    p = paper("Randomized exercise study", f"Pain scores improved {source}.")
    assert check(f"What was the pain score {q}?", p) is ok


def test_coordinated_and_heterogeneous_time_points():
    assert set(visits("3- and 6-month changes")) == set(visits("month 3 and month 6"))
    assert set(visits("week 4 and day 7")) == set(visits("4 weeks, 7 days"))
    assert not visits("Children aged 10 years in a six-month trial received a 7-day course.")


@pytest.mark.parametrize("amount", [
    "Time off work fell by 2 days",
    "Time off work changed by 2 days",
    "The mean difference was −2 days",
    "The average change was +2 days",
    "The estimated reduction was 2 days",
    "Participants reported a decrease of 2 days",
])
def test_outcome_amount_cannot_prove_or_disqualify_a_visit(amount):
    prompt = "In the trial, what was the change in time off work at {} days?"
    p = paper("Work hours trial", amount + " at day 35.")
    assert check(prompt.format(35), p)
    assert not check(prompt.format(2), p)
    assert not check(prompt.format(2), {**p, "text": amount + "."})


def test_deadline_remains_a_visit_when_change_is_in_another_unit():
    assert visits("Scores were lower by day 35.") == visits("day 35")
    assert visits("By 35 days, scores fell by 2 points.") == visits("35 days")
    assert visits("Scores fell at weeks 2 and 5.") == visits("week 2, week 5")


def test_study_duration_and_measurement_time_play_different_roles():
    q = "In a 30-week randomized rehabilitation trial, how many adults enrolled?"
    assert not visits(q)
    assert visits("In a 30-week rehabilitation trial, what was pain at week 8?") == visits("week 8")
    assert visits("What was the 30-week change in the rehabilitation trial?") == visits("30-week")
    assert visits("What was the 30-week change in pain?") == visits("30-week")


def test_paraphrase_must_identify_the_visit_when_the_question_asks_for_two():
    p = paper("Recovery trial", "At 7 and 9 weeks recovery was 46% and 52%, respectively.")
    q = "What was recovery at weeks 7 and 9?"
    assert check(q, p)
    assert not check(q, p, "Recovery reached 52%.")
    assert not check(q, p, "Recovery reached 52% at week 5.")


def test_identifier_in_same_paper_methods_can_ground_results_but_a_prior_study_cannot():
    q = "In the SKYLINE-5 trial, did pain improve at week 3?"
    result = paper("Study of pain", "At week 3 pain improved.")
    methods = {**result, "text": "We enrolled participants in the SKYLINE 5 trial.", "heading": "Methods"}
    assert check(q, result, siblings=[methods])
    assert not check(q, result, siblings=[{**methods, "pmid": "123"}])
    assert not check(q, result, siblings=[{**methods, "heading": "Background"}])
    assert not check(q, result, siblings=[{**methods, "text": "The earlier SKYLINE-5 trial found no benefit."}])
    assert not check(q, result, siblings=[{**methods, "text": "SKYLINE-51 trial."}])
    assert not check(q, result, siblings=[{**methods, "text": "The SKYLINE trial."}])


def test_registry_and_pmid_both_must_match():
    p = paper("Longitudinal study", "At one year, recurrence was 4%.")
    registry = {**p, "heading": "Trial registration", "text": "ClinicalTrials.gov NCT90123456."}
    q = f"Trial NCT90123456 (PMID: {p['pmid']}), what was recurrence after 12 months?"
    assert check(q, p, siblings=[registry])
    assert not check(q.replace(p["pmid"], "56789"), p, siblings=[registry])
    assert not check(q, p, siblings=[{**registry, "text": "Trial registration NCT90123457."}])
    assert not check(q, p, siblings=[{**registry, "heading": "Background"}])


def test_wrong_study_in_quote_even_when_both_studies_appear_in_title():
    q = "What did the SANDSTONE trial find at 10 months?"
    p = paper("SANDSTONE and QUARTZ trials", "The QUARTZ trial reported fewer falls at month 10.")
    assert not check(q, p)
    assert check(q, {**p, "text": "The SANDSTONE trial reported fewer falls at month 10."})


def test_trial_number_belongs_to_the_result():
    p = paper("Two trials of exercise", "In trial 2, pain fell at 3 months.")
    assert check("In trial 2, did pain fall at 3 months?", p)
    assert not check("In trial 1, did pain fall at 3 months?", p)
    assert not check("In trial 1, did pain fall at 3 months?", p, "In trial 1, pain fell at 3 months.")


def test_plans_other_sentences_and_other_visits_do_not_substitute_for_a_result():
    q = "What was the 9-month response in the trial?"
    for text in (
        "Response will be measured at month 9.",
        "Response at 9 months was the planned endpoint.",
        "At 9 months, the primary outcome will be response.",
        "At month 9, weight fell. At month 2, response was 71%.",
        "At 2 months the response was 71%, and at 9 months the weight changed.",
    ):
        p = paper("Response at month 9", text)
        assert not check(q, p, text.split(". ")[-1])
    assert not check(q, paper("Follow-up study", "At month 9 we assessed response.", heading="Methods"))
    assert not check(q, paper("Nine months", "Response was 71%."), "At month 9 response was 71%.")


def test_only_a_contiguous_time_bound_quote_can_include_context():
    p = paper("Pain trial", "At month 4, pain fell. At that visit, fatigue also improved.")
    assert evidence_spans(p["text"]) == [p["text"]]
    assert check("Did fatigue improve after four months?", p)
    assert not check("Did fatigue improve after four months?", p, "At that visit, fatigue also improved.")
    verifier = CitationVerifier.__new__(CitationVerifier)
    for text, accepted in [(p["text"], True), (p["text"].replace("month 4", "month 8"), False),
                           ("pain fell. At that visit, fatigue also improved.", False)]:
        checked = verifier.verify({"status": "draft", "statements": [{**finding(p, text), "verbatim": True}]})
        assert bool(checked["statements"]) is accepted


class Index:
    index = {"records_sha256": "fixture"}

    def __init__(self, papers):
        self.papers = papers

    def search_multi(self, *_args, **_kwargs):
        return self.papers

    def get_paper_passages(self, pmid):
        return [p for p in self.papers if p["pmid"] == pmid]


@pytest.fixture
def lookup(monkeypatch):
    def run(q, papers, *, first=True):
        monkeypatch.setattr(workflow, "PassageSearch", lambda path: Index(papers))
        return workflow.run_workflow(q, plain=True, evidence_first=first,
                                     get_checker=lambda: CitationVerifier.__new__(CitationVerifier))
    return run


@pytest.mark.parametrize("first", [True, False])
@pytest.mark.parametrize("title,text,reason", [
    ("GLACIER trial", "Recovery was 58% at week 9.", "study_unconfirmed"),
    ("LAGOON trial", "Recovery was 58% at week 4.", "time_unconfirmed"),
    ("LAGOON trial", "Recovery was 58%.", "time_unconfirmed"),
])
def test_wrong_results_never_reach_a_writer_or_recovery(lookup, monkeypatch, first, title, text, reason):
    def never(*a, **kw):
        pytest.fail("A writer or fallback was called with ineligible evidence")
    monkeypatch.setattr(workflow, "_ollama_draft", never)
    monkeypatch.setattr(report, "_ollama_json", never)
    monkeypatch.setattr(plain_language, "_ollama_json", never)
    result = lookup("In the LAGOON trial, what was recovery at week 9?", [paper(title, text)], first=first)
    assert not result["statements"]
    assert result["status"] == "insufficient_evidence"
    assert reason in result["workflow"]["study_scope"]["rejected_passages"]


def test_select_only_correct_visit_preserve_adjacent_context_and_mark_missing_part(lookup, monkeypatch):
    correct = "At week 7 response reached 43%. At this visit the change was significant."
    q = "Did response change in the CITRUS trial at weeks 7 and 13?"
    bad = paper("ORCHARD trial", "At week 13 response reached 90%.", pmid="29384051")
    good = paper("CITRUS trial", "At week 2 response was 5%. " + correct)

    def choose(payload, *a, **kw):
        passages = payload["passages"]
        assert len(passages) == 1 and passages[0]["sentences"] == [{"id": 1, "text": correct}]
        return json.dumps({"findings": [{"question_part": "week 7", "sentence_id": 1}]})

    monkeypatch.setattr(report, "_ollama_json", choose)
    monkeypatch.setattr(plain_language, "_ollama_json", lambda *a, **k: json.dumps({
        "decision": "answers", "answered_gaps": [],
    }))
    result = lookup(q, [bad, good])
    item, = result["statements"]
    assert item["quote_for_question"] == q and item["statement"] == correct
    assert item["citations"][0]["pmid"] == good["pmid"]
    assert result["partial"] and result["unanswered_parts"] == ["week 13"]
