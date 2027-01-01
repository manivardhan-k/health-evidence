"""Constructed questions vary one report, population, treatment arm or measurement at a time."""
import random

import pytest

from evidence_agent.conversation import resolve_question
from evidence_agent.study_scope import StudyScope, visits


def passage(title, text, heading="Results"):
    return dict(pmid="76", passage_id="76:1", title=title, text=text, heading=heading)


def accepts(question, title, statement="The average score increased.", *, context=""):
    p = passage(title, statement)
    s = StudyScope(question, lambda _: [p, passage(title, context, "Methods")])
    return s.accepts_passage(p) and s.allows({"statement": statement, "citations": [p]})


@pytest.mark.parametrize("question", [
    "In the pottery trial, at roughly what speed did accuracy plateau?",
    "In the drawing trial, what was the difference and did it favor practice?",
    "In the drawing study, how many errors occurred among novices and among those who had trained?",
    "In the drawing study, how many of those assigned to practice completed the course?",
    "In the music trial, how many finished the study and what was the average score?",
])
def test_locally_resolved_nominals(question):
    for history in ([], [{"question": "How was memory measured?"}]):
        assert resolve_question(question, history) == question


@pytest.mark.parametrize("question", [
    "In the trial, at approximately what speed did accuracy plateau?",
    "In the drawing study, how many of those finished?",
    "In older adults, did it favor practice?",
    "In that study, how many were assigned to practice?",
    "In the drawing study, what did it show?",
])
def test_ambiguous_reference_still_needs_history(question):
    assert resolve_question(question, []) is None


@pytest.mark.parametrize("label, title", [
    ("origami", "Origami-based interventions for children"),
    ("pencil", "The effect of different pencils on speed"),
    ("telescope", "The effect of using telescopes"),
])
def test_descriptive_label_matches_inflections_but_not_different_words(label, title):
    q = f"In the {label} trial, what happened?"
    assert accepts(q, title)
    assert not accepts(q, "Exercise in adults")
    assert not accepts(q, f"{label}ology research")


def test_descriptive_abbreviation_must_be_defined_locally():
    q = "In the virtual LCT trial, what happened?"
    assert accepts(q, "Virtual learning capacity training", context="Participants used vLCT.")
    assert not accepts(q, "Virtual learning capacity training", context="Participants used pLCT.")
    assert not accepts(q, "Visual learning capacity training", context="Participants used vLCT.")


def test_inflected_verbs_in_review_descriptions():
    for noun, source in [("surveys informing policy", "Surveys to inform policy"),
                         ("puzzles with searches", "Puzzles searched"),
                         ("children completing puzzles", "Children completed puzzles")]:
        q = f"In the review of {noun}, how many articles were included?"
        assert accepts(q, source)
        assert not accepts(q, "A general review about games")


def test_follow_up_and_measurement_period_are_different():
    q = "At the 11-month follow-up, how many achieved 14-day point prevalence abstinence?"
    assert set(visits(q)) == set(visits("month 11"))
    assert accepts(q, "A trial", "At 11 months, 19 participants achieved 14-day point prevalence abstinence.")
    assert not accepts(q, "A trial", "At 8 months, 19 participants achieved 14-day point prevalence abstinence.")


def test_course_can_be_declared_as_weeks_of_intervention():
    q = "In the 12-week drawing study, what was the score?"
    assert accepts(q, "Drawing", context="There were 2 weeks of run-in and 12 weeks of intervention.")
    assert not accepts(q, "Drawing", context="There were 12 weeks of run-in and 2 weeks of intervention.")
    assert visits("After 12 weeks of intervention the score increased.")


def test_explicit_dose_requires_result_evidence_not_merely_a_method_or_another_arm():
    rng = random.Random(89245)
    for dose in rng.sample(range(5, 300), 12):
        q = f"In the trial, did performance improve on the {dose} mg dose?"
        context = f"We compared {dose} mg, {dose + 3} mg and placebo."
        for label in (f"{dose} mg", f"{dose}‑mg", f"{dose * 1000} µg", f"{dose} milligrams"):
            assert accepts(q, "A comparison", f"Scores improved with {label} versus placebo.", context=context)
        for label in ("placebo", f"{dose+3} mg", f"1{dose} mg", f"{dose} mg/dL", f"{dose} mg/kg"):
            assert not accepts(q, "A comparison", f"Scores improved with {label}.", context=context)


def test_dose_guard_does_not_confuse_lab_values_and_doses():
    assert accepts("In the trial, did levels exceed 23 mg/dL?", "A trial", "The levels never exceeded the cutoff.")
    q = "In the trial, what improved on 3 mg?"
    p = passage("A trial", "The protocol included 3 mg. Scores improved at 23 mg.")
    s = StudyScope(q, lambda _: [p])
    assert not s.allows({"statement": "Scores improved at 3 mg.", "citations": [p]})


def test_one_result_can_answer_each_requested_arm_independently():
    q = "In the trial, what happened to scores at 3 mg and 7 mg?"
    assert accepts(q, "Dose trial", "Scores improved with 3 mg.")
    assert accepts(q, "Dose trial", "Scores improved with 7 mg.")
    assert not accepts(q, "Dose trial", "Scores improved with 17 mg.")


def test_dose_in_design_identifies_trial_for_overall_counts():
    q = "In the trial comparing 3 mg and 9 mg, how many people completed the study?"
    result = "In total, 57 people completed the study."
    assert accepts(q, "Two groups", result, context="Patients received 3 mg or 9 mg.")
    assert not accepts(q, "Two groups", result, context="Patients received 3 mg or 19 mg.")
    assert not accepts(q.replace("completed", "on 9 mg completed"), "Two groups", result,
                       context="Patients received 3 mg or 9 mg.")


def test_a_starting_cohort_is_not_a_second_measurement():
    q = "In the trial, how many participants completed eight months?"
    source = "Of the 115 participants completing 5 months, 98 patients completed 8 months."
    assert accepts(q, "Longitudinal trial", source)
    assert not accepts(q, "Longitudinal trial", source.replace("8 months", "9 months"))
    assert not accepts(q, "Longitudinal trial", source.replace("5 months", "8 months").replace("completed 8", "completed 9"))
    assert not accepts(q, "Longitudinal trial", "At month 5, 98 finished and 96 were assigned at month 8.")


def test_alphanumeric_study_descriptors_require_a_local_match():
    rng = random.Random(53065)
    for number in rng.sample(range(100, 999), 12):
        q = f"In the study of oral LP{number}, how many people finished?"
        assert accepts(q, f"Results from oral LP{number}")
        assert not accepts(q, f"Results from oral LP{number + 1}")
        assert not accepts(q, f"Results from oral LP{number}0")


def test_single_dose_is_neither_a_range_nor_a_normalized_quantity():
    q = "In the trial, did scores fall on 8 mg?"
    for label in ("4-8 mg", "4 to 8 mg", "4 – 8 mg", "8 mg per kg", "8 mg / dL", "8 mg per milliliter"):
        assert not accepts(q, "A trial", f"Scores were lower with {label}.")
    assert accepts(q, "A trial", "Scores fell on 8 mg per day.")
    assert accepts(q, "A trial", "Scores improved with 8 and 12 mg.")


def test_in_text_allocation_does_not_ground_different_arm_findings():
    q = "In the trial, did scores improve with 4 mg?"
    for design in ("We gave 4 mg and 8 mg.", "Patients were randomized to 4 mg and 8 mg."):
        p = passage("A trial", f"{design} Scores rose on 8 mg.")
        s = StudyScope(q, lambda _: [p])
        assert not s.allows({"statement": "Scores rose on 4 mg.", "citations": [p]})
    assert accepts(q, "A trial", "Patients randomized to 4 mg improved by 12 points.")
