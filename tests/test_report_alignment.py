"""Synthetic contrasts for distinguishing a matching article from an incidental match."""
import pytest

from evidence_agent.study_scope import StudyScope, visits


def accepts(q, title, body):
    p = {"pmid": "17", "passage_id": "17:1", "heading": "Results", "title": title, "text": body}
    return StudyScope(q, lambda _: [p]).accepts_passage(p)


@pytest.mark.parametrize("label", ["DASH-A", "WILLOW-Ct 4", "OTTER-7"])
def test_named_study_without_design_noun(label):
    for q in [f"In {label}, what was the score?", f"How many enrolled in {label} and how many finished?"]:
        assert accepts(q, label + " randomized comparison", "Scores increased.")
        assert not accepts(q, "Different randomized comparison", "Scores increased.")


def test_outcome_is_not_a_study_name_just_because_a_comma_follows():
    q = "In the PELICAN trial, how did precision change?"
    assert accepts(q, "PELICAN trial", "The probability of MRE, measured twice, fell.")
    assert not accepts(q, "PELICAN trial", "In FALCON, precision improved.")


def test_arms_of_any_length_are_part_of_the_requested_comparison():
    for other in ["XL", "GYT", "CANE"]:
        q = f"In the trial comparing STEM and {other} equipment, did errors decline?"
        assert accepts(q, f"STEM and {other} equipment", "Errors decreased.")
        assert not accepts(q, "STEM and TOPAZ equipment", "Errors decreased.")


def test_study_description_after_a_count_question_still_applies():
    q = "How many adults completed the trial of keyboard practice and rhythm games?"
    assert accepts(q, "Keyboard practice and rhythm games", "Eight adults completed practice.")
    assert not accepts(q, "Rhythm games and singing", "Eight adults completed practice.")


def test_trailing_predicate_in_a_count_question_is_not_an_article_keyword():
    q = "How many people in the study of rhythm games were evaluated in each arm?"
    assert accepts(q, "Rhythm games", "Each group contributed 35 adults.")
    assert not accepts(q, "History of dance", "Each group contributed 35 adults.")


@pytest.mark.parametrize("quantity", ["percentage", "number", "fraction"])
def test_aggregate_cannot_answer_a_subgroup_count(quantity):
    q = f"In FERN, what {quantity} of beginners alone finished the program?"
    assert not accepts(q, "FERN", "Of all 100 participants, 40 completed the program.")
    assert accepts(q, "FERN", "Of 60 beginners, 20 completed the program.")


def test_study_label_after_the_population_still_applies():
    q = "For the university students in ORBIT, what was the score at month 3?"
    assert accepts(q, "ORBIT", "Performance improved at month 3.")
    assert not accepts(q, "A different project", "Performance improved at month 3.")


def test_time_match_cannot_substitute_for_the_described_study():
    q = "In the pencil drawing intervention trial in older volunteers, what was the score at 33 weeks?"
    assert accepts(q, "Pencil drawing intervention", "Scores rose at week 33.")
    assert not accepts(q, "Exercise intervention in older volunteers", "Scores rose at week 33.")


def test_search_dates_do_not_require_the_same_connecting_verb():
    q = "In the review of geometry instruction covering March 2012 to May 2014, how many reports were included?"
    assert accepts(q, "Geometry instruction", "We included 15 reports from March 2012 to May 2014.")


def test_visit_modifying_a_contrast_is_not_a_course_of_treatment():
    assert set(visits("the week 9 treatment difference")) == set(visits("after 9 weeks"))
    assert not visits("the 9-week treatment regimen")


def test_hyphenated_program_in_a_report_title():
    q = "In the seven-week drawing study, which program was better?"
    assert accepts(q, "Seven-Week Drawing Programs in Art Classes", "Neither was superior.")
    assert not accepts(q, "Six-Week Drawing Programs in Art Classes", "Neither was superior.")
