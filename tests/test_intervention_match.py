"""Synthetic studies. Swap only one attribute at a time."""
import random
import string

import pytest

from evidence_agent.study_scope import StudyScope, visits


def eligible(question, title, result, background=""):
    row = dict(pmid="17", passage_id="17:2", heading="Results", title=title, text=result)
    intro = dict(row, heading="Introduction", text=background, passage_id="17:1")
    scope = StudyScope(question, lambda _: [intro, row])
    return scope.accepts_passage(row) and scope.allows({"statement": result, "citations": [row]})


@pytest.mark.parametrize("action", ["adding {} to", "of adding {} to", "pairing {} with", "combining {} with"])
def test_both_components_of_an_added_intervention_are_grounded(action):
    rng = random.Random(436)
    for _ in range(5):
        name = "".join(rng.choices(string.ascii_lowercase, k=7))
        q = f"In the reading support trial {action.format(name)} tutoring, which group improved?"
        t = f"Reading support with {name} plus tutoring"
        result = "Both groups improved."
        assert eligible(q, t, result)
        assert not eligible(q, t.replace(name, "something"), result, background=t)
        assert not eligible(q, t.replace("tutoring", "writing"), result)


def test_short_distinguishing_words_are_kept_in_a_product_name():
    q = "In the vision training trial adding Tracing Fox to optical training, which group improved?"
    result = "Both groups improved."
    assert eligible(q, "Vision training with Tracing Fox and optical training", result)
    assert not eligible(q, "Vision training with Tracing Dog and optical training", result)
    assert not eligible(q.lower(), "Vision training with Tracing Dog and optical training", result)


@pytest.mark.parametrize("suffix", [" follow-up report", " durability analysis", " Trial", ""])
def test_sister_trials_sharing_a_prefix_and_duration_do_not_match(suffix):
    q = f"In the PLUME-X NORTH{suffix}, what happened after seven months?"
    text = "At seven months participation was higher."
    assert eligible(q, "PLUME-X NORTH", text)
    assert not eligible(q, "PLUME-X SOUTH", text, background="PLUME-X NORTH had similar results.")
    assert not eligible(q, "PLUME-X NORTH-2", text)


def test_acronym_followed_by_an_edition():
    q = "In KITE MONITOR Core, what was the change?"
    assert eligible(q, "A reading intervention (KITE MONITOR Core)", "Accuracy increased.")
    assert not eligible(q, "A reading intervention (KITE MONITOR Extension)", "Accuracy increased.")


@pytest.mark.parametrize("interval", ["3 weeks", "four months", "7 days"])
def test_first_period_is_an_observation_window_not_an_endpoint_or_total_follow_up(interval):
    q = f"How many events occurred in the first {interval} of follow-up?"
    assert eligible(q, "Events", f"Two events occurred during the first {interval}.")
    assert not eligible(q, "Events", f"Two events occurred after {interval}.")
    assert not eligible(q, f"Events over {interval} of follow-up", "Two events occurred.")


def test_measurement_period_with_two_modalities_preserves_the_visit():
    q = "How did 18-hour and clinic systolic blood pressure change after 9 weeks?"
    assert visits(q) == visits("9 weeks")
    assert not visits("12-hour and home diastolic blood pressure")
    assert visits("Did 12-hour and 36-hour survival differ?")
    assert visits("Was pressure reduced after 18 hours?")
    assert visits("Did 18-hour pain scores differ?")
