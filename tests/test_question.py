from evidence_agent.question import analyze_question


def test_single_topic_with_incidental_and_is_not_multipart():
    analysis = analyze_question(
        "In the research on sleep disorders and later depression, did having trouble falling asleep predict future depression?"
    )
    assert analysis.is_question is True
    assert analysis.intent == "association"
    assert analysis.is_multipart is False
    assert "trouble falling asleep" in analysis.clinical_expansions
    assert any("sleep onset latency" in q for q in analysis.search_queries)


def test_compound_exercise_intervention_is_not_split():
    analysis = analyze_question(
        "Did the review of combined aerobic and strength exercise for children with overweight find a change in high-sensitivity C-reactive protein?"
    )
    assert analysis.is_multipart is False
    assert "high-sensitivity c-reactive protein" in analysis.clinical_expansions
    assert "children" in (analysis.population or "").lower()


def test_two_outcome_question_splits_into_sub_questions():
    analysis = analyze_question(
        "After coronary bypass surgery, did evolocumab lower LDL cholesterol and reduce disease in the vein grafts over two years?"
    )
    assert analysis.is_multipart is True
    assert len(analysis.sub_questions) == 2
    assert "vein grafts" in analysis.clinical_expansions
    assert len(analysis.search_queries) >= 3


def test_two_eligibility_conditions_remain_one_population():
    question = "Did pressure fall in people whose blood pressure and lipid levels were both normal?"
    analysis = analyze_question(question)
    assert analysis.sub_questions == [question]
    assert analysis.population == "people whose blood pressure and lipid levels were both normal"


def test_distinct_outcomes_still_split_before_a_relative_population_clause():
    analysis = analyze_question(
        "Did exercise lower pain and improve strength in people whose weight and blood pressure were stable?"
    )
    assert analysis.is_multipart
    assert "lower pain" in analysis.sub_questions[0]
    assert "improve strength" in analysis.sub_questions[1]


def test_bidirectional_link_question_splits_both_directions():
    analysis = analyze_question(
        "Did the review find a link between asthma and type 2 diabetes in both directions?"
    )
    assert analysis.is_multipart is True
    assert analysis.intent == "association"
    assert len(analysis.sub_questions) == 2
    assert "asthma" in analysis.sub_questions[0].lower()
    assert "type 2 diabetes" in analysis.sub_questions[1].lower()


def test_comparison_between_groups_splits_cleanly():
    analysis = analyze_question(
        "In the review of chronic insomnia without other conditions, did melatonin affect how quickly children and adults fell asleep in the same way?"
    )
    assert analysis.is_multipart is True
    assert analysis.intent == "comparison"
    assert len(analysis.sub_questions) == 2
    assert "how quickly" in analysis.clinical_expansions
