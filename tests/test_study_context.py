"""Constructed contrasts for reading questions and their study context."""
import pytest

from evidence_agent.conversation import resolve_question
from evidence_agent.study_scope import StudyScope, visits
from evidence_agent.workflow import _is_study_lookup


def passage(text, title="A randomized study", heading="Results"):
    return {"title": title, "text": text, "heading": heading, "pmid": "19", "passage_id": "19:2"}


@pytest.mark.parametrize("body", [
    "by how much did dexterity change?",
    "what was the average difference in dexterity and was it reliable?",
    "what was the change in scores and is it significant?",
])
def test_standalone_measurement_question(body):
    q = f"In the drawing experiment, {body}"
    assert resolve_question(q, []) == q


@pytest.mark.parametrize("q", [
    "In the study, by how much did walking improve?",
    "In that cohort, was it reliable?",
    "In the music experiment, did it help?",
    "In older adults, what did they measure and was it helpful?",
])
def test_unbound_references_need_context(q):
    assert resolve_question(q, []) is None


def test_one_overview_can_include_many_reviews():
    assert _is_study_lookup("How many systematic reviews were in the umbrella review of exercise?")
    assert _is_study_lookup("How many trials were in the overview of reading strategies?")
    assert not _is_study_lookup("Across different reviews, did reading improve?")


def test_effect_estimate_is_not_hours_and_accept_true_time():
    assert not visits("Recovery was faster (HR 2.74, 95% CI 1.12 to 4.8).")
    assert visits("The HR 1.1 was measured at hour 8.") == visits("hour 8")
    assert set(visits("At 8 hr the values agreed.")) == set(visits("hour 8"))


@pytest.mark.parametrize("prefix", ["every 5 days", "once every five days", "every-5-day"])
def test_frequency_is_neither_result_visit_nor_study_duration(prefix):
    scope = StudyScope(f"In the trial with dosing {prefix}, what was the score at day 31?", lambda _: [])
    assert set(scope.times) == set(visits("day 31"))
    assert not scope.durations
    assert scope.accepts_passage(passage(f"The group treated {prefix} improved at day 31."))
    assert not scope.accepts_passage(passage(f"The group treated {prefix} improved."))


def test_time_threshold_is_not_a_visit():
    assert not visits("Was variability over 45 minutes associated with missed classes?")
    assert not visits("Participants with duration above 4 hours had a higher score.")
    assert visits("Did scores improve over 45 minutes?")
    assert visits("Did the variability change at 45 minutes?")


@pytest.mark.parametrize("title", [
    "Effects of a 24-week, randomized, double-blind trial of pottery",
    "A 24-week pottery training program for beginners",
])
def test_duration_applies_to_design_with_modifiers(title):
    p = passage("At week 7, scores rose.", title)
    scope = StudyScope("In the 24-week pottery study, what happened at week 7?", lambda _: [p])
    assert scope.accepts_passage(p)
    assert not StudyScope("In the 12-week pottery study, what happened at week 7?", lambda _: [p]).accepts_passage(p)


def test_observed_followup_can_identify_the_cohort_without_being_the_outcome_time():
    p = passage("We enrolled 420 people followed for 14 years. More reading predicted better recall.")
    scope = StudyScope("What was associated with better recall in the 14-year study?", lambda _: [p])
    assert scope.accepts_passage(p)
    for other in ["We plan to follow the group for 14 years.", "An earlier group was followed for 14 years.",
                  "This group was followed for 4 years.", "We followed a 14-year-old reader."]:
        p = passage(other)
        assert not StudyScope(scope.question, lambda _: [p]).accepts_passage(p)


def chunks():
    return [
        passage("The groups differed (42% vs ."),
        {**passage("19%, p < 0.01)."), "passage_id": "19:3"},
    ]


def test_original_text_recovers_result_across_vector_boundary():
    from evidence_agent.study_reader import study_windows, intact_result
    p, q = chunks()
    raw = p["text"] + " " + q["text"]
    result, = study_windows([p, q], raw)
    assert result["text"] == raw and result["source_passage_ids"] == ["19:2", "19:3"]
    assert not intact_result(p["text"]) and not intact_result(q["text"])
    assert intact_result(raw)
    assert p["text"] != raw and "source_passage_ids" not in p


@pytest.mark.parametrize("changed", [
    {"heading": "Methods"}, {"pmid": "34"}, {"passage_id": "19:5"},
])
def test_source_coordinates_cannot_be_guessed(changed):
    from evidence_agent.study_reader import study_windows
    p, q = chunks()
    raw = p["text"] + " " + q["text"]
    parts = [p, {**q, **changed}]
    assert study_windows(parts, raw) == parts
    assert study_windows([p, q], raw.replace("19%", "21%")) == [p, q]
    assert study_windows([p, q], raw.replace(". ", ".\n")) == [p, q]


def test_preserve_original_sentence_boundaries():
    from evidence_agent.study_reader import study_windows
    p, q = chunks()
    p["text"] = "Recall improved."
    q["text"] = "Speed was unchanged."
    assert study_windows([p, q], p["text"] + " " + q["text"]) == [p, q]


def test_specific_report_wins_over_one_high_scoring_passage():
    from evidence_agent.study_reader import select_windows
    context = passage("We compared handwriting with drawing.", "Motor learning in adults", "Methods")
    result = {**passage("Recall improved.", context["title"]), "passage_id": "19:3"}
    distractor = {**passage("Recall increased.", "Memory exercises"), "pmid": "8", "passage_id": "8:1"}
    question = "In the handwriting versus drawing study, did recall improve?"
    assert select_windows(question, [distractor, context], {"8": [distractor], "19": [context, result]}, 1) == [result]


def test_repeated_study_descriptor_needs_same_article_support():
    q = "In the trial of mirrored feedback, did mirrored feedback improve accuracy?"
    other = passage("Accuracy improved with feedback.")
    cue = passage("One group received mirrored feedback.", heading="Methods")
    assert StudyScope(q, lambda _: [cue]).accepts_passage(other)
    for invalid in [{**cue, "pmid": "101"}, {**cue, "heading": "Introduction"}, other]:
        assert not StudyScope(q, lambda _: [invalid]).accepts_passage(other)


def test_arm_alone_is_not_a_subgroup_in_a_head_to_head_comparison():
    q = "In the study, how much weight was gained with diet alone versus combined therapy?"
    assert not StudyScope(q, lambda _: []).subgroup
    assert StudyScope("In the trial, how did the runners alone perform?", lambda _: []).subgroup


def test_adjacent_groups_can_bind_a_demonstrative():
    q = "In the swimming trial, how did endurance change for people who stayed and for those who left?"
    assert resolve_question(q, []) == q
    assert resolve_question("In the swimming trial, what did those people do?", []) is None


def test_explicit_registered_name_can_occur_after_the_findings():
    p = passage("The estimate was 3. (Funded externally. SWAN ClinicalTrials.gov number, NCT87654321.)")
    assert StudyScope("What did the SWAN trial find?", lambda _: [p]).paper(p)
    assert not StudyScope("What did the WREN trial find?", lambda _: [p]).paper(p)


def test_design_phrase_in_a_title_and_history_after_a_duration():
    q = "In the 28-week study, how many people enrolled?"
    scope = lambda p: StudyScope(q, lambda _: [p]).paper(p)
    assert scope(passage("Thirty enrolled.", "Feasibility of 28-week pottery training"))
    assert scope(passage("Thirty enrolled.", "A 28-week, blinded, multicenter phase 2 randomized trial"))
    assert scope(passage("Thirty people were followed for 28 weeks, without a previous history of injury."))
    assert not scope(passage("A previous trial followed people for 28 weeks."))


def test_extra_close_in_an_original_complete_sentence_does_not_suppress_it():
    from evidence_agent.study_reader import intact_result
    assert intact_result("Scores rose (n=27) from 8 to 11 (P < .03)).")
    assert not intact_result("6 to 9) in those tested.")


def test_registration_footer_is_separate_from_prior_history_in_conclusion():
    p = passage("All had surgery a year earlier. (Funding provided. SWAN registry NCT87654321.)",
                heading="Conclusion")
    assert StudyScope("Did symptoms improve in the SWAN trial?", lambda _: [p]).paper(p)
    bad = passage("All improved. (See the previous SWAN trial NCT87654321.)", heading="Conclusion")
    assert not StudyScope("Did symptoms improve in the SWAN trial?", lambda _: [bad]).paper(bad)


@pytest.mark.parametrize("label", ["Étude-Soleil", "Peña-Luz", "NORD-SØR"])
def test_international_labels_cannot_be_replaced_by_similar_cohort(label):
    scope = StudyScope(f"In the {label} cohort, did speed change?", lambda _: [])
    assert scope.accepts_passage(passage("Speed changed.", f"The {label} cohort"))
    assert not scope.accepts_passage({**passage("Speed changed.", "Other cohort"), "pmid": "20"})


@pytest.mark.parametrize("phrase", ["142-person trial", "142-participant study", "trial of 142 adults"])
def test_enrollment_descriptor_must_match_the_study(phrase):
    q = f"In the {phrase}, did walking speed change?"
    outcome = passage("Speed changed by 142 cm/min.")
    def accepts(method):
        p = passage(method, heading="Methods")
        scope = StudyScope(q, lambda _: [p])
        return scope.accepts_passage(outcome)
    assert accepts("We randomized 142 volunteers.")
    assert not accepts("We randomized 43 volunteers. They were followed for 142 days.")
    assert not accepts("We randomized 3142 volunteers.")


def test_counting_time_periods_is_not_the_measurement_time():
    q = "How did the two days compare for heart rate at three weeks?"
    assert set(visits(q)) == set(visits("three weeks"))
    assert not StudyScope(q, lambda _: []).accepts_passage(
        passage("Scores were similar after 5 hours between the two days."))
    assert set(visits("The score after two days was normal.")) == set(visits("day 2"))


@pytest.mark.parametrize("unit", ["days", "weeks", "months"])
def test_between_marks_an_interval_in_either_word_order(unit):
    interval = set(visits(f"between {unit} 3 and 8"))
    assert interval == set(visits(f"between 3 and 8 {unit}"))
    assert interval == set(visits(f"3–8 {unit}"))
    assert len(interval) == 1
    assert interval.isdisjoint(visits(f"at 3 and 8 {unit}"))
    assert not StudyScope(f"What was the score at 8 {unit}?", lambda _: []).accepts_passage(
        passage(f"Scores increased between {unit} 3 and 8."))


@pytest.mark.parametrize("detail, title", [
    ("embossed paper in drawing", "Tracing with paper in drawing"),
    ("metal polishing speed with hand tools", "Metal polishing speed with power tools"),
    ("an exercise program using weighted vests", "An exercise program using bodyweight"),
])
def test_related_study_missing_key_subject_does_not_qualify(detail, title):
    q = f"In the study of {detail}, how much did precision change?"
    def accepts(name):
        return StudyScope(q, lambda _: []).paper(passage("Precision improved by 15%.", name))
    assert accepts(detail)
    assert not accepts(title)


def test_full_requested_endpoints_are_kept_during_review(monkeypatch):
    from evidence_agent import plain_language
    question = "What were the changes in reading speed and error rate?"
    full = "Speed rose (3 words per minute) and ER fell (4 points)."
    row = {"statement": full, "verbatim": True, "citations": [passage(full)]}
    def review(payload, *args, **kwargs):
        assert payload["quote"] == full
        return '{"decision":"answers","answered_gaps":[]}'
    monkeypatch.setattr(plain_language, "_ollama_json", review)
    result = plain_language.review_answer_quotes({"statements": [row]}, question, "local", evidence_first=True)
    assert result["statements"][0]["statement"] == full


def test_ground_both_arms_without_requiring_identical_action_wording():
    q = "In the trial of combining coaching with stretching, was recovery quicker?"
    assert StudyScope(q, lambda _: []).paper(passage("Recovery improved.", "Coaching plus stretching"))
    assert not StudyScope(q, lambda _: []).paper(passage("Recovery improved.", "Stretching alone"))
    q = "In the study of running drills versus puzzles, did recall increase?"
    assert not StudyScope(q, lambda _: []).paper(passage("Recall rose.", "Writing drills versus puzzles"))


def test_abbreviation_in_background_needs_local_definition_and_use_in_this_study():
    q = "In the study of guided imagery, was recall better?"
    definition = passage("Guided imagery (GI) has been suggested.", heading="Background")
    result = passage("Recall was better in the GI group.")
    assert StudyScope(q, lambda _: [definition]).paper(result)
    assert not StudyScope(q, lambda _: [definition]).paper(passage("Recall improved in controls."))
    assert not StudyScope(q, lambda _: [{**definition, "pmid": "80"}]).paper(result)
    wrong = passage("A prior study of guided imagery compared group interviews (GI).", heading="Background")
    assert not StudyScope(q, lambda _: [wrong]).paper(result)
