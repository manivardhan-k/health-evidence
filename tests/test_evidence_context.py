"""Study identity and result context with fabricated labels and independent visits."""

import random
import string

import pytest

from evidence_agent.study_scope import StudyScope, evidence_spans, exact_quote, visits


def accepted(question, title, text, *, heading="Results", methods="", background=""):
    p = dict(text=text, title=title, pmid="9", passage_id="9:3", heading=heading)
    data = [dict(p, text=background, heading="Background", passage_id="9:1"),
            dict(p, text=methods, heading="Methods", passage_id="9:2"), p]
    s = StudyScope(question, lambda _: data)
    return s.accepts_passage(p) and s.allows({"statement": text, "citations": [p]})


def test_generated_pooled_series_needs_both_trials_and_pooling():
    rng = random.Random(7089)
    for _ in range(12):
        code = ''.join(rng.choices(string.ascii_uppercase, k=6))
        i, j, k = rng.sample(range(2, 45), 3)
        q = f"In the pooled {code}-{i} and {code}-{j} analysis, did reading speed improve?"
        result = "The reading rate increased by 4 units."
        for series in (f"{code}-{j} and {code}-{i}", f"{code}-{i}/-{j}", f"{code} {i} and {j}"):
            title = f"A pooled analysis of the {series} studies"
            assert accepted(q, title, result)
            assert not accepted(q, title, f"In the {code}-{j} trial, scores increased.")
        assert not accepted(q, f"A pooled analysis of {code}-{i}/-{k}", result)
        assert not accepted(q, f"Independent results of {code}-{i} and {code}-{j}", result)
        assert not accepted(q, "Literacy studies", result, background=f"A pooled analysis of {code}-{i}/-{j}.")
        assert not accepted(q, "Literacy studies", result, methods=f"An earlier pooled analysis of {code}-{i}/-{j}.")


def test_pooled_analysis_in_methods_can_identify_the_report():
    q = "For the combined analysis of the DUNE and FIELD trials, did scores increase?"
    text = "In the pooled sample, scores increased."
    assert accepted(q, "Educational outcomes", text, methods="We pooled data from DUNE and FIELD trials.")
    assert not accepted(q, "Educational outcomes", text, methods="We pooled data from DUNE and LAKE trials.")


@pytest.mark.parametrize("name", ["Northern Rivers Consortium", "West Field Biobank", "Central Schools Registry"])
def test_entity_names_are_not_single_geographic_terms(name):
    q = f"In the {name} analysis, how many people took part?"
    text = "There were 456 participants."
    assert accepted(q, f"Findings from {name}", text)
    assert accepted(q, "Literacy", text, methods=f"We analyzed data from the {name}.")
    assert not accepted(q, "A reading program", text, background=f"Previous work used the {name}.")
    assert not accepted(q, name.replace(name.split()[1], "Island"), text)


def test_consortium_pooled_analysis_is_not_a_component_study():
    q = "In the Eastland Cohort Consortium pooled analysis, how many students enrolled?"
    text = "Seven students enrolled."
    assert accepted(q, "Pooled analysis from the Eastland Cohort Consortium", text)
    assert not accepted(q, "An Eastland cohort study", text)
    assert not accepted(q, "Eastland Cohort Consortium", text)
    assert not accepted(q, "Pooled study in Eastland", text)


def test_frequency_and_observation_horizon_have_distinct_roles():
    q = "What was three-year risk with 45 minutes per week of training?"
    assert set(visits(q)) == set(visits("3 years"))
    assert not visits("Practice averaged 30-45 min/week.")
    assert visits("At 45 minutes the test ended.")
    assert visits("At 2 hours, accuracy improved.")
    text = "During a median follow-up of 3.9 years, the 3-year risk was 8% for <25 min and 5% for ≥45 min."
    assert accepted(q, "A training study", text, heading="Methods and Results")
    assert not accepted(q, "A training study", text, heading="Methods")
    assert not accepted(q, "A training study", text.replace("3-year", "4-year"), heading="Methods and Results")
    assert not accepted(q, "A training study", "The primary endpoint was 3-year risk.", heading="Methods and Results")


def test_follow_up_in_description_does_not_require_repeating_a_visit():
    q = "In the drawing study with 13 years of follow-up, did practice improve accuracy?"
    title = "Drawing practice with 13 years of follow-up"
    assert accepted(q, title, "Practice improved accuracy.")
    assert not accepted(q, title.replace("13", "11"), "Practice improved accuracy.")
    assert visits("Did accuracy rise at 13 years of follow-up?")
    assert visits("What happened after 13 years of follow-up?")
    assert not accepted("What happened after 13 years of follow-up?", title, "Accuracy rose.")


def test_onset_aside_cannot_supply_either_a_second_estimate_or_a_different_endpoint():
    q = "How did the error rate change over 9 weeks?"
    text = "Errors fell by 31% over 9 weeks, with benefits from week 2 sustained through training."
    assert accepted(q, "A study", text)
    assert not accepted("How much did errors fall at week 2?", "A study", text)
    assert not accepted(q, "A study", "Errors fell by 31% at week 2 and 11% at week 9.")
    assert not accepted(q, "A study", "Errors fell over 9 weeks, with benefits from week 2 of 15%.")


def test_interval_interpretation_stays_with_its_own_timed_estimate():
    result = "At week 11, the ratio was 1.08 (95% CI 0.8 to 1.4)."
    implication = "Because the upper limit of the confidence interval exceeded 1.3, non-inferiority was not established."
    passage = result + " " + implication
    assert evidence_spans(passage) == [passage]
    assert exact_quote(passage, passage)
    assert not exact_quote(implication.replace('not ', ''), passage)
    for other in ("At week 21, equivalence was demonstrated.", "The placebo group had fewer events.",
                  "The upper limit of the CI excluded equivalence in a subgroup.",
                  "The lower bound of the CI favored superiority in the BRONZE trial.",
                  "The margin was met at week 18.", "However, the effect reversed in the second year."):
        assert evidence_spans(result + ' ' + other) == [result, other]
    unrelated = "At month 4, 60 children entered the study."
    assert evidence_spans(unrelated + ' ' + implication) == [unrelated, implication]


def test_named_trial_subgroup_analysis_is_not_a_pool_of_named_trials():
    q = "In the FIR trial, did error rates differ at week 9 in the combined primary analysis?"
    assert accepted(q, "The FIR trial", "In both classes combined, error rates were similar at week 9.")


def test_follow_up_window_attached_to_a_count_is_a_measurement():
    for word in ("over", "during", "after", "by"):
        q = f"How many objects broke {word} 6 years?"
        assert accepted(q, "A trial", f"We identified 16 events {word} 6 years of follow-up.")
        assert not accepted(q, "A trial", f"We identified 16 events {word} 8 years of follow-up.")


def test_pooled_result_cannot_use_a_paper_that_specifically_declines_pooling():
    text = "The two groups scored 73 and 25."
    q = "What was the pooled analysis of WREN and COVE trials?"
    assert not accepted(q, "WREN and COVE trials", text, methods="The trials were not pooled.")
