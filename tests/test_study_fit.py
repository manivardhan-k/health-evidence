"""General evidence checks on constructed studies unrelated to the benchmark."""
import json
import pytest

from evidence_agent import conversation, plain_language, workflow
from evidence_agent.retrieval import SENTENCE_BREAK
from evidence_agent.study_scope import StudyScope, exact_quote, visits


def item(text, heading="Results"):
    return {"text": text, "heading": heading, "title": "A randomized trial of rest",
            "passage_id": "271:001", "pmid": "271"}


@pytest.mark.parametrize("separator", [" ", "\u00a0", "\u2009", "\u202f"])
def test_preserve_comparisons_and_nonbreaking_visits(separator):
    sentence = f"At 19{separator}weeks, rest time was similar (4 vs. 5 min)."
    assert SENTENCE_BREAK.split(sentence + " Adherence changed.") == [sentence, "Adherence changed."]
    assert exact_quote(sentence, sentence)
    assert not exact_quote(sentence.split(" 5")[0], sentence)
    assert set(visits(sentence)).issuperset(visits("week 19"))


def test_task_duration_and_observation_time_are_not_interchangeable():
    assert set(visits("At week 9, a 3-minute dexterity test was given.")) == set(visits("week 9"))
    assert set(visits("Performance after 3 minutes.")) == set(visits("3 minutes"))


def test_setting_supports_identity_but_not_a_result():
    study = item("The OSPREY cohort was followed for 7 years.", "Setting")
    result = item("After 7 years the outcome was uncommon.")
    scope = StudyScope("In the OSPREY cohort what happened after seven years?", lambda _: [study, result])
    assert scope.accepts_passage(result)
    assert not scope.accepts_passage(study)


def test_observed_followup_requires_no_conflicting_design():
    q = "Did grip improve in the 45-week study?"
    p = item("At 45-week follow-up, grip improved.")
    assert StudyScope(q, lambda _: [p]).accepts_passage(p)
    assert not StudyScope(q, lambda _: [p, item("It was a 16-week trial.", "Methods")]).accepts_passage(p)


@pytest.mark.parametrize("specifier", ["among novices alone", "specifically in novices", "for novices only"])
def test_restricted_group_result_needs_its_own_group_label(specifier):
    scope = StudyScope(f"Was speed higher {specifier} in the trial?", lambda _: [])
    assert scope.subgroup == {"novice"}
    assert scope.accepts_passage(item("Speed was higher among novices."))
    assert not scope.accepts_passage(item("Overall speed was higher."))
    assert "subgroup_unconfirmed" in scope.rejected


def test_singular_lookup_never_merges_two_reports():
    def part(p, label):
        return {"passage_ids": [p], "question_parts": [label], "statement": label}
    passages = [{"pmid": "5", "passage_id": "5:1"}, {"pmid": "6", "passage_id": "6:1"},
                {"pmid": "5", "passage_id": "5:2"}]
    a, b, c = part("5:1", "mobility"), part("6:1", "fatigue"), part("5:2", "function")
    r = workflow._single_report({"statements": [b, a, c]}, passages)
    assert r["partial"] and r["statements"] == [a, c] and r["unanswered_parts"] == ["fatigue"]


@pytest.mark.parametrize(("decision", "status"), [
    ("different_scope", "different_scope"), ("unclear", "unclear"), ("invalid", "unavailable"),
])
def test_evidence_review_requires_an_explicit_positive_decision(monkeypatch, decision, status):
    p = item("The average score was 30.")
    report = {"statements": [{"statement": p["text"], "citations": [p], "verbatim": True}]}
    verdict = dict(decision=decision, answered_gaps=[])
    monkeypatch.setattr(plain_language, "_ollama_json", lambda *a, **k: json.dumps(verdict))
    checked = plain_language.review_answer_quotes(report, "What was the final score?", "fake", evidence_first=True)
    assert not checked["statements"][0].get("quote_for_question")
    assert checked["workflow"]["quote_reviews"][0]["decision"] == status


def test_locally_resolved_pronouns_in_second_clause():
    q = "In the swimming study, how many children enrolled and where were they tested?"
    assert conversation.resolve_question(q, []) == q
    assert conversation.resolve_question("In that study, what did they report?", []) is None
    assert conversation.resolve_question("In the trial, how did they do?", []) is None


@pytest.mark.parametrize("gap", [" ", "\u00a0", "\u2009"])
def test_typeset_comparison_keeps_both_groups_and_next_sentence_separate(gap):
    comparison = f"Accuracy was similar (8 vs{gap}. 9 correct)."
    following = "Timing was similar."
    assert SENTENCE_BREAK.split(comparison + " " + following) == [comparison, following]
