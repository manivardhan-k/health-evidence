"""Dynamic contrasts for local paper identity, age bands and measurement periods."""

from string import ascii_uppercase
import random

import pytest

from evidence_agent.conversation import resolve_question
from evidence_agent.study_scope import StudyScope, visits


def supported(q, title, result="The group improved.", *, background=""):
    paper = dict(pmid="17", title=title, text=result, heading="Results", passage_id="17:02")
    intro = dict(paper, text=background, passage_id="17:01", heading="Background")
    s = StudyScope(q, lambda _: [paper, intro])
    return s.accepts_passage(paper) and s.allows({"statement": result, "citations": [paper]})


def test_numbered_project_titles_and_sister_reports():
    rng = random.Random(3381)
    for suffix in ["II", "III", "IV", "VI", "12"]:
        name = "".join(rng.choices(ascii_uppercase, k=2)) + "io" + rng.choice(ascii_uppercase)
        q = f"In {name} {suffix}, how many participants finished?"
        assert supported(q, f"Enrollment in {name}-{suffix}")
        assert not supported(q, f"Enrollment in {name}")
        assert not supported(q, f"Enrollment in {name} VII", background=f"Elsewhere, {name} {suffix} found a benefit.")
        assert not supported(q, "A similar trial")


def test_different_designators_do_not_confuse_identically_named_trials():
    assert supported("In the MAPLE IV trial, did reading improve?", "MAPLE-IV reading in schools")
    assert not supported("In the MAPLE IV trial, did reading improve?", "MAPLE-II reading in schools")
    assert supported("In the MAPLE trial, did reading improve?", "Results of MAPLE")
    assert not supported("In the MAPLE trial, did reading improve?", "Results of MAPLE III")


def test_comparison_requires_both_interventions_in_one_report():
    q = "In the comparison of spoken and written feedback in musicians, how many people were in each arm?"
    assert supported(q, "Spoken vs written feedback among musicians")
    assert not supported(q, "Spoken feedback among musicians")
    assert not supported(q, "Written feedback in musicians", background="Prior work examined spoken feedback.")
    assert not supported(q, "Written and spoken feedback in writers")


@pytest.mark.parametrize("q", [
    "Among trained pianists, what percentage of those aged 18 to 25 and those over 25 qualified?",
    "In the writing trial, did those under 50 make fewer errors than those aged 50 or older?",
])
def test_numeric_age_bands_resolve_locally(q):
    assert resolve_question(q, []) == q
    assert resolve_question("In the writing trial, how many of those finished?", []) is None


def test_end_of_treatment_is_an_observation_but_not_an_assignment():
    for weeks in (3, 8, 13, 22):
        q = f"How well did participants perform after {weeks} weeks?"
        assert supported(q, "A trial", f"Following a {weeks}-week training period, accuracy increased.")
        assert not supported(q, "A trial", f"Following a {weeks+1}-week training period, accuracy increased.")
        assert not supported(q, "A trial", f"Participants began a {weeks}-week training period.")
        assert not supported(q, "A trial", f"Two weeks after a {weeks}-week training period, accuracy increased.")


def test_measurement_counts_are_not_follow_up_visits():
    q = "Did 12-hour error counts improve at week six?"
    assert visits(q) == visits("week six")
    assert supported(q, "A trial", "At week six the number of errors per 12 hours decreased.")
    assert not supported(q, "A trial", "At week three the number of errors per 12 hours decreased.")
    assert visits("The error count fell after 12 hours.")
    assert visits("Was 12-hour survival different?")


def test_source_sentences_joined_without_a_space_still_have_exact_boundaries():
    from evidence_agent.study_scope import evidence_spans, exact_quote

    first = "Reading speed improved (difference 1.15, 95% CI 0.2 to 2.1)."
    second = "Errors were unchanged (p = 0.80)."
    assert evidence_spans(first + second) == [first, second]
    assert exact_quote(first, first + second)
    assert exact_quote(second, first + second)
    assert not exact_quote(first.split(",")[0], first + second)
    assert evidence_spans(first + "lowercase") == [first + "lowercase"]


def test_parallel_outcomes_keep_whole_estimates_including_uncertainty():
    from evidence_agent.study_scope import focused_result, exact_quote

    lead = "At day 7, both groups differed in accuracy (MD 0.8, 95% CI 0.1 to 1.5)"
    tail = ", latency (MD 0.7, 95% CI 0 to 1.4), and speed (MD 0.5, 95% CI 0 to 1)."
    text = lead + tail
    q = "What was the difference in accuracy at day 7?"
    assert focused_result(text, q) == lead
    assert not exact_quote(lead, text)
    assert exact_quote(lead, text, question=q)
    assert not exact_quote(lead.split(", 95%")[0], text, question=q)
    for other in ("Were accuracy and latency different?", "What about speed?", "Which outcomes differed?"):
        assert focused_result(text, other) == text
        assert not exact_quote(lead, text, question=other)
    for remainder in (tail[:-1] + " before adjustment.", tail.replace("latency", "placebo"),
                      tail + " The effect was preliminary.", ", but the difference did not persist.",
                      " and only at baseline.", ", except in novices (p = 0.01)."):
        assert focused_result(lead + remainder, q) == lead + remainder


def test_excerpt_is_checked_with_parent_and_unrelated_outcomes_stay_in_sources(monkeypatch):
    from evidence_agent import plain_language
    from evidence_agent.verifier import CitationVerifier

    q = "What was the difference in accuracy?"
    lead = "The intervention increased scores for accuracy (MD 3, 95% CI 1 to 5)"
    sentence = lead + " and fluency (MD 2, 95% CI 1 to 3)."
    cite = dict(text=sentence, pmid="24", passage_id="24:1", title="Training in schools")
    item = dict(statement=sentence, verbatim=True, citations=[cite])
    draft = dict(claim=q, status="draft", statements=[item], workflow={})

    def review(payload, *args, **kwargs):
        assert payload["passage"] == sentence
        assert payload["quote"] == lead
        return '{"decision":"answers","answered_gaps":[]}'

    monkeypatch.setattr(plain_language, "_ollama_json", review)
    out = plain_language.review_answer_quotes(draft, q, "local", evidence_first=True)
    finding, = out["statements"]
    assert finding["statement"] == lead and finding["selected_sentence"] == sentence
    assert finding["citations"][0]["text"] == sentence
    checker = object.__new__(CitationVerifier)
    assert checker._check_statements([finding])[0] == [finding]
    assert not checker._check_statements([{**finding, "statement": lead[:-1]}])[0]
