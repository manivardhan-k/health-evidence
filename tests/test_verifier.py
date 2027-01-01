from evidence_agent.verifier import CitationVerifier
from evidence_agent.measurements import bind_outcomes


def test_reuses_only_identical_model_inputs_within_one_question(monkeypatch):
    first, second = "Adults were enrolled.", "Scores increased."
    claim = "Scores improved."
    seen = []

    def predict(pairs):
        seen.extend(pairs)
        return [[0.96, 0.01, 0.03] if text == second and statement == claim else [0.01, 0.01, 0.98]
                for text, statement in pairs]

    for _ in range(2):
        seen.clear()
        checker = CitationVerifier.__new__(CitationVerifier)
        checker.window_scores = {}
        monkeypatch.setattr(checker, "predict_probabilities", predict)
        pair = (f"{first} {second}", claim)
        verdicts = checker.score_pairs([pair, pair], use_windows=True)
        assert [v["label"] for v in verdicts] == ["SUPPORTED", "SUPPORTED"]
        assert len(seen) == 3
        repeated, edit, new_source = checker.score_pairs([
            (second, claim), (second, "Scores declined."), ("Only age was recorded.", claim),
        ], use_windows=True)
        assert len(seen) == len(set(seen)) == 5
        assert repeated["label"] == "SUPPORTED"
        assert edit["label"] == new_source["label"] == "INSUFFICIENT"


def test_verifier_checks_each_measurement_and_keeps_the_original_citation(monkeypatch):
    checker = CitationVerifier.__new__(CitationVerifier)
    source = "Caffeine reduced total sleep time by 45 min, with an increase in sleep onset latency of 9 min."
    citation = {"pmid": "1", "text": source}
    claims = [
        "Caffeine reduced sleep duration by 0.75 hours.",
        "Caffeine increased time to fall asleep by 9 minutes.",
        "Caffeine may have reduced total sleep time by 9 minutes.",
        "Caffeine increased sleep onset latency by 45 minutes.",
        "People taking caffeine fell asleep faster.",
        "Caffeine increased total sleep time by 45 minutes.",
        "Caffeine reduced total sleep time by 45 minutes and increased sleep onset latency by 45 minutes.",
    ]
    statements = [{"statement": claim, "citations": [citation]} for claim in claims]

    def predict(pairs):
        assert pairs == [
            ("Caffeine reduced total sleep time by 45 min.", "Caffeine reduced total sleep time by 0.75 hours."),
            ("Caffeine increased sleep onset latency by 9 min.", "Caffeine increased sleep onset latency by 9 minutes."),
        ]
        return [[0.99, 0.005, 0.005]] * len(pairs)

    monkeypatch.setattr(checker, "predict_probabilities", predict)
    report = checker.verify({"status": "draft", "statements": statements})

    assert report["statements"] == statements[:2]
    rejected = report["verification"]["verdicts"][2:]
    assert all(row["citations"][0]["reason"] == "outcome_measurement_mismatch" for row in rejected)


def test_same_endpoint_in_two_arms_stays_with_the_named_group():
    source = ("Training reduced resting heart rate by 5 bpm and systolic blood pressure by 9 mmHg. "
              "Placebo reduced systolic blood pressure by 5 mmHg.")
    for group, amount in [("Training", 9), ("Placebo", 5)]:
        correct = f"{group} reduced systolic blood pressure by {amount} mmHg."
        assert bind_outcomes(source, correct) == (correct, correct, None)
    for wrong in ["Training reduced systolic blood pressure by 5 mmHg.",
                  "Placebo reduced systolic blood pressure by 9 mmHg.",
                  "Systolic blood pressure was reduced by 5 mmHg."]:
        assert bind_outcomes(source, wrong)[2] == "ambiguous_outcome_measurement"


def test_sleep_changes_in_everyday_wording_stay_with_their_endpoint():
    source = "Caffeine reduced total sleep time by 45 min, with an increase in sleep onset latency of 9 min."
    for claim in [
        "Caffeine users slept 9 minutes less.",
        "Adults got 9 minutes less sleep after caffeine.",
        "It took 45 minutes longer to fall asleep after caffeine.",
        "People taking caffeine took less time to fall asleep.",
    ]:
        assert bind_outcomes(source, claim)[2] == "outcome_measurement_mismatch"
    for claim, endpoint in [
        ("Caffeine users slept 45 minutes less.", "total sleep time"),
        ("It took 9 minutes longer to fall asleep after caffeine.", "sleep onset latency"),
    ]:
        premise, hypothesis, mismatch = bind_outcomes(source, claim)
        assert mismatch is None and endpoint in premise and endpoint in hypothesis


def test_unparsed_qualifiers_stay_in_the_premise_for_the_model():
    claim = "Training reduced systolic blood pressure by 9 mmHg."
    for source in [
        "Training did not consistently reduce resting heart rate by 5 bpm or systolic blood pressure by 9 mmHg.",
        "Training reduced resting heart rate by 5 bpm and systolic blood pressure by 9 mmHg only in older participants.",
        "Training reduced resting heart rate by 5 bpm.",
    ]:
        assert bind_outcomes(source, claim) == (source, claim, None)


def test_percentage_check_distinguishes_decimal_commas_from_whole_numbers(monkeypatch):
    checker = CitationVerifier.__new__(CitationVerifier)
    monkeypatch.setattr(checker, "predict_probabilities", lambda pairs: [[0.95, 0.02, 0.03]] * len(pairs))
    source = "The rate was 1,6%."
    claims = ["The rate was 16%.", "The rate was 1.6 percent.", "The rate was 16 per cent."]
    results = checker.score_pairs([(source, claim) for claim in claims], use_windows=True)
    assert [row["label"] for row in results] == ["INSUFFICIENT", "SUPPORTED", "INSUFFICIENT"]


def test_a_supported_second_sentence_cannot_verify_an_unsupported_first_sentence(monkeypatch):
    checker = CitationVerifier.__new__(CitationVerifier)
    unsupported = "The treatment prevented falls."
    supported = "Participants reported less pain."
    def scores(pairs):
        return [[0.02, 0.01, 0.97] if claim == unsupported else [0.96, 0.02, 0.02] for _, claim in pairs]
    monkeypatch.setattr(checker, "predict_probabilities", scores)
    citation = {"pmid": "15", "title": "Pain during recovery", "text": supported}
    combined = {"statement": f"{unsupported} {supported}", "citations": [citation]}
    valid = {"statement": supported, "citations": [citation]}
    checked = checker.verify({"status": "draft", "statements": [combined, valid]})
    assert checked["statements"] == [valid]
    assert checked["verification"]["verdicts"][0]["citations"][0]["unsupported_sentence"] == unsupported


def test_risk_effect_cannot_move_from_a_nearby_endpoint_in_an_uncertain_review(monkeypatch):
    checker = CitationVerifier.__new__(CitationVerifier)
    claim = "The intervention may reduce the risk of falls."
    def scores(pairs):
        return [[0.98, 0.01, 0.01] if "decreased" in text else [0.02, 0.01, 0.97] for text, _ in pairs]
    monkeypatch.setattr(checker, "predict_probabilities", scores)
    uncertainty = "Evidence on falls is very uncertain."
    texts = [uncertainty + " Pain decreased.", uncertainty + " The observed rate of falls decreased."]
    checks = checker.score_pairs([(text, claim) for text in texts], use_windows=True)
    assert [result["label"] for result in checks] == ["INSUFFICIENT", "SUPPORTED"]


def test_verifier_keeps_the_supported_claim_and_citation(monkeypatch):
    checker = CitationVerifier.__new__(CitationVerifier)
    citation = {"passage_id": "1:001", "text": "Participants were followed for twelve weeks."}
    other_citation = {"passage_id": "1:002", "text": "The trial took place in a clinic."}
    supported = {"statement": "Follow-up lasted twelve weeks.", "citations": [citation, other_citation]}
    unsupported = {"statement": "Follow-up lasted a year.", "citations": [citation]}
    draft = {"status": "draft", "statements": [supported, unsupported]}

    def scores(pairs):
        return [
            [0.98, 0.01, 0.01] if "twelve" in source and "twelve" in claim else [0.03, 0.02, 0.95]
            for source, claim in pairs
        ]

    monkeypatch.setattr(checker, "predict_probabilities", scores)
    result = checker.verify(draft)

    assert result["statements"] == [{**supported, "citations": [citation]}]
    assert result["verification"]["statements_withheld"] == 1
    assert result["verification"]["verdicts"][0]["citations"] == [
        {"passage_id": "1:001", "label": "SUPPORTED", "score": 0.98},
        {"passage_id": "1:002", "label": "INSUFFICIENT", "score": 0.95},
    ]
    assert draft["statements"] == [supported, unsupported]


def test_verifier_handles_a_draft_with_no_supported_claim(monkeypatch):
    checker = CitationVerifier.__new__(CitationVerifier)
    monkeypatch.setattr(checker, "predict_probabilities", lambda pairs: [[0.01, 0.97, 0.02]] * len(pairs))
    draft = {"status": "draft", "statements": [
        {"statement": "Follow-up lasted a year.", "citations": [{"text": "Follow-up lasted one month."}]},
    ]}

    result = checker.verify(draft)

    assert result["status"] == "insufficient_evidence"
    assert result["statements"] == []
    assert result["verification"]["verdicts"][0]["citations"][0]["label"] == "CONTRADICTED"


def test_verifier_expands_terms_without_changing_the_excerpt(monkeypatch):
    checker = CitationVerifier.__new__(CitationVerifier)
    citation = {"text": "Walking probably reduces SBP."}
    draft = {"status": "draft", "statements": [
        {"statement": "Walking probably lowers systolic blood pressure (the top number).", "citations": [citation]},
    ]}

    def scores(pairs):
        assert pairs == [
            ("Walking probably reduces systolic blood pressure.", "Walking probably lowers systolic blood pressure."),
        ]
        return [[0.95, 0.03, 0.02]]

    monkeypatch.setattr(checker, "predict_probabilities", scores)
    result = checker.verify(draft)

    assert result["statements"][0]["citations"] == [citation]


def test_verifier_rejects_ungrounded_percentage(monkeypatch):
    checker = CitationVerifier.__new__(CitationVerifier)
    citation = {"passage_id": "1:001", "text": "The trial enrolled 40 athletes and measured sprint speed."}
    draft = {"status": "draft", "statements": [
        {"statement": "Sprint speed improved by 40%.", "citations": [citation]},
    ]}
    monkeypatch.setattr(checker, "predict_probabilities", lambda pairs: [[0.92, 0.04, 0.04]] * len(pairs))

    result = checker.verify(draft)

    assert result["status"] == "insufficient_evidence"
    assert result["statements"] == []
    assert result["verification"]["verdicts"][0]["citations"][0]["label"] == "CONTRADICTED"


def test_verifier_keeps_a_percent_estimate_tied_to_its_exposure_amount(monkeypatch):
    checker = CitationVerifier.__new__(CitationVerifier)
    citation = {
        "passage_id": "1:001",
        "text": "A 12% lower risk was found for every additional dietary fiber intake of 10 g/d.",
    }
    claims = [
        "Every additional 10 grams of fiber per day was associated with a 12% lower risk.",
        "Fiber intake was associated with a 12% lower risk.",
        "Every additional 10 grams of fiber was associated with a 12% lower risk.",
        "Higher fiber intake was associated with lower risk.",
    ]
    statements = [{"statement": claim, "citations": [citation]} for claim in claims]
    monkeypatch.setattr(checker, "predict_probabilities", lambda pairs: [[0.95, 0.02, 0.03]] * len(pairs))

    result = checker.verify({"status": "draft", "statements": statements})

    assert result["statements"] == [statements[0], statements[3]]
    checks = result["verification"]["verdicts"]
    assert all(checks[i]["citations"][0]["reason"] == "percentage_basis_missing" for i in (1, 2))


def test_verifier_prioritizes_sentence_level_contradiction(monkeypatch):
    checker = CitationVerifier.__new__(CitationVerifier)
    citation = {
        "passage_id": "1:001",
        "text": "The review evaluated adults with diabetes. There was no significant difference in HbA1c between resistance and aerobic exercise.",
    }
    draft = {"status": "draft", "statements": [
        {"statement": "Resistance exercise lowered HbA1c more than aerobic exercise.", "citations": [citation]},
    ]}

    def scores(pairs):
        out = []
        for premise, _ in pairs:
            if "no significant difference" in premise and "evaluated" not in premise:
                out.append([0.02, 0.95, 0.03])
            else:
                out.append([0.55, 0.25, 0.20])
        return out

    monkeypatch.setattr(checker, "predict_probabilities", scores)
    result = checker.verify(draft)

    assert result["status"] == "insufficient_evidence"
    assert result["verification"]["verdicts"][0]["citations"][0]["label"] == "CONTRADICTED"


def test_verifier_accepts_same_paper_combined_context(monkeypatch):
    checker = CitationVerifier.__new__(CitationVerifier)
    pop = {"passage_id": "2:001", "pmid": "2", "title": "Exercise in breast cancer lymphedema", "text": "We studied adults at risk for or living with breast cancer-related lymphedema."}
    res = {"passage_id": "2:003", "pmid": "2", "title": "Exercise in breast cancer lymphedema", "text": "Exercise improved upper-limb strength and reduced upper-limb disability."}
    draft = {"status": "draft", "statements": [
        {"statement": "Exercise improved arm strength in adults at risk for or living with breast cancer-related lymphedema.", "citations": [pop, res]},
    ]}

    def scores(pairs):
        return [
            [0.94, 0.02, 0.04] if ("lymphedema" in premise and "upper-limb strength" in premise) else [0.15, 0.05, 0.80]
            for premise, _ in pairs
        ]

    monkeypatch.setattr(checker, "predict_probabilities", scores)
    result = checker.verify(draft)

    assert result["status"] == "draft"
    assert len(result["statements"]) == 1
    assert len(result["statements"][0]["citations"]) == 2


def test_limitations_must_match_a_complete_cited_sentence(monkeypatch):
    checker = CitationVerifier.__new__(CitationVerifier)
    source = {
        "passage_id": "1:001",
        "pmid": "1",
        "text": "In this randomized trial, participants walked farther after 12 weeks. Long-term effects remain unknown.",
    }
    finding = {"statement": "Participants walked farther.", "citations": [source]}
    supported = {"statement": "Long-term effects remain unknown.", "citations": [{
        "passage_id": "1:002", "pmid": "1", "text": "Long-term effects remain unknown.",
    }]}
    unsupported = {"statement": "The study was observational.", "citations": [source]}
    other_study = {"statement": "The analysis was underpowered.", "citations": [{
        "passage_id": "2:001", "pmid": "2", "text": "The analysis was underpowered.",
    }]}

    def scores(pairs):
        assert all(h == finding["statement"] for _, h in pairs)
        return [[0.95, 0.01, 0.04]] * len(pairs)

    monkeypatch.setattr(checker, "predict_probabilities", scores)

    result = checker.verify({
        "status": "draft", "statements": [finding],
        "limitations": [unsupported, supported, other_study, "The study excluded all older adults."],
    })

    assert result["statements"] == [finding]
    assert result["limitations"] == [{**supported, "verbatim": True}]
    assert result["verification"]["statements_checked"] == 1
    assert [item["kept"] for item in result["verification"]["limitation_verdicts"]] == [False, True, False]


def test_exact_caffeine_quote_is_verified_against_the_indexed_sentence(monkeypatch):
    checker = CitationVerifier.__new__(CitationVerifier)
    quote = (
        "Caffeine consumption reduced total sleep time by 45\xa0min and sleep efficiency by 7%, "
        "with an increase in sleep onset latency of 9\xa0min and wake after sleep onset of 12\xa0min."
    )
    source = {
        "passage_id": "36870101:001",
        "text": f"The consumption of caffeine in response to insufficient sleep may impair the onset and maintenance of subsequent sleep. {quote}",
    }
    exact = {"statement": quote, "citations": [source], "verbatim": True}
    altered = {**exact, "statement": quote.replace("45", "54")}

    def unexpected_inference(_):
        raise AssertionError("Verbatim evidence is checked directly against the excerpt")

    monkeypatch.setattr(checker, "predict_probabilities", unexpected_inference)
    result = checker.verify({"status": "draft", "statements": [exact, altered]})

    assert result["statements"] == [exact]
    verdicts = result["verification"]["verdicts"]
    assert verdicts[0]["citations"][0]["reason"] == "verbatim_match"
    assert verdicts[1]["kept"] is False



def test_subgroup_significance_cannot_stand_in_for_a_direct_comparison(monkeypatch):
    verifier = CitationVerifier.__new__(CitationVerifier)
    subgroup = "Subgroup analyses found fewer symptoms with drug A, but not with drug B."
    direct = "Drug A reduced symptoms more than drug B."
    unrelated = "Drug A reduced symptoms more than drug C."

    def predict(pairs):
        assert pairs == [(direct, direct)]
        return [[0.99, 0.005, 0.005]]

    monkeypatch.setattr(verifier, "predict_probabilities", predict)
    missing, supported = verifier.score_pairs(
        [(f"{subgroup} {unrelated}", direct), (f"{subgroup} {direct}", direct)], use_windows=True,
    )
    assert missing["reason"] == "subgroup_comparison_missing"
    assert supported["label"] == "SUPPORTED"


def test_single_agent_claim_requires_evidence_for_the_single_agent():
    from evidence_agent.verifier import _combination_only
    claim = "The review judged whether vitamin D alone prevented preterm birth."
    combo = "Vitamin D + calcium versus calcium produced uncertain evidence."
    assert _combination_only(combo, claim)
    assert not _combination_only(combo + " Vitamin D alone versus placebo was also studied.", claim)
    assert not _combination_only(combo, "The combination produced uncertain evidence.")


def test_point_estimates_stay_with_their_statistic_and_population(monkeypatch):
    verifier = CitationVerifier.__new__(CitationVerifier)
    monkeypatch.setattr(verifier, "predict_probabilities", lambda pairs: [[.99, .005, .005] for _ in pairs])
    measures = "Stroke risk was higher compared with low baseline variability [SD (RR=1.20), CV (RR=1.12)]."
    groups = "Readmission estimates were women (HR=1.24) and men (HR=1.07)."
    cases = [
        (measures, "The relative risks were 1.20 for low variability and 1.12 for high variability.", False),
        (measures, "Using standard deviation the relative risk was 1.12.", False),
        (measures, "Using standard deviation, the hazard ratio was 1.20.", False),
        (measures, "The relative risk was 1.2 for standard deviation and 1.12 for coefficient of variation.", True),
        (measures, "Using SD, RR was 1.20.", True),
        (groups, "Readmission HR was 1.24 for men and 1.07 for women.", False),
        (groups, "Readmission HR was 1.24 for women and 1.07 for men.", True),
    ]
    for premise, claim, valid in cases:
        verdict, = verifier.score_pairs([(premise, claim)], use_windows=True)
        assert (verdict["label"] == "SUPPORTED") == valid, claim
        if not valid:
            assert verdict["reason"] == "estimate_label_mismatch"


def test_adjustment_must_be_reported_for_the_cited_analysis(monkeypatch):
    verifier = CitationVerifier.__new__(CitationVerifier)
    from evidence_agent.adjustments import adjustment_terms
    assert adjustment_terms("Was blood pressure variability linked with stroke after accounting for average pressure?") == {"mean blood pressure"}
    claim = "The stroke association persisted after accounting for average blood pressure."
    adjusted = "Stroke risk was elevated after adjustment for mean BP."
    other = "The unadjusted odds of hospitalization doubled."

    def score(pairs):
        assert pairs == [(adjusted.replace("BP", "blood pressure"), claim)]
        return [[.99, .005, .005]]

    monkeypatch.setattr(verifier, "predict_probabilities", score)
    valid, wrong, negated = verifier.score_pairs([
        (other + " " + adjusted, claim), ("Stroke risk increased after adjustment for age and sex.", claim),
        ("The hazard ratio was not adjusted for mean blood pressure.", claim),
    ], use_windows=True)
    assert valid["label"] == "SUPPORTED"
    assert wrong["reason"] == negated["reason"] == "adjustment_missing"
    from evidence_agent.adjustments import supports_adjustment
    assert supports_adjustment("In studies that did control for weight or BMI there was an increased odds of OA.",
                               adjustment_terms("The association persisted after controlling for body weight or BMI."))


def test_methods_can_complete_an_observed_finding_with_traceable_source_ids(monkeypatch):
    from evidence_agent.study_scope import study_setup

    population = {"pmid": "17", "passage_id": "17:001", "heading": "METHODS",
                  "text": "We recruited 42 adults with arthritis. Physical function was recorded."}
    result = {"pmid": "17", "passage_id": "17:002", "heading": "RESULTS",
              "title": "An aquatic exercise trial", "text": "Aquatic exercise improved mobility."}
    claim = "Aquatic exercise improved mobility in adults with arthritis."
    setup = study_setup(claim, [population, result])
    assert [c["text"] for c in setup] == ["We recruited 42 adults with arthritis."]
    citation = {**result, "study_context": setup}
    checker = CitationVerifier.__new__(CitationVerifier)
    calls = []

    def score(pairs):
        calls.extend(pairs)
        return [[.95, .02, .03] if "arthritis" in s else [.08, .04, .88] for s, _ in pairs]

    monkeypatch.setattr(checker, "predict_probabilities", score)
    checked = checker.verify({"statements": [{"statement": claim, "citations": [citation]}]})
    assert [result, setup[0]] == checked["statements"][0]["citations"]
    assert all(result["text"] in p for p, _ in calls if "arthritis" in p)
    entry = checked["verification"]["verdicts"][0]["citations"][0]
    assert entry["label"] == "INSUFFICIENT" and entry["context_passage_id"] == "17:001"
    assert entry["context_support"] == .95


def test_methods_cannot_supply_another_study_result_visit_subgroup_or_number(monkeypatch):
    checker = CitationVerifier.__new__(CitationVerifier)
    setup = {"pmid": "81", "passage_id": "81:001", "heading": "METHODS",
             "text": "We enrolled 15 athletes for assessments at week 4 and week 8."}
    observed = "Balance improved at week 4."
    result = {"pmid": "81", "passage_id": "81:002", "heading": "RESULTS",
              "text": observed, "study_context": [setup]}

    def score(pairs):
        # A context-only shortcut would accept all of these.
        return [[.99, .005, .005] if "enrolled" in p else [.08, .04, .88] for p, _ in pairs]

    monkeypatch.setattr(checker, "predict_probabilities", score)
    for claim, citation in [
        ("Balance improved in athletes.", {**result, "pmid": "82"}),
        ("Balance improved in athletes at week 8.", result),
        ("Balance improved only in athletes.", result),
        ("Balance improved by 15 points in athletes.", result),
        ("Balance improved in athletes.", {**result, "heading": "METHODS", "text": "Balance was assessed."}),
        ("Balance improved in athletes compared with group B.",
         {**result, "text": "No significant difference in balance was found among the three groups."}),
    ]:
        output = checker.verify({"statements": [{"statement": claim, "citations": [citation]}]})
        assert not output["statements"], claim

    def contradict(pairs):
        return [[.99, .005, .005] if "enrolled" in p else [.02, .96, .02] for p, _ in pairs]

    monkeypatch.setattr(checker, "predict_probabilities", contradict)
    assert not checker.verify({"statements": [
        {"statement": "Balance improved in athletes.", "citations": [result]},
    ]})["statements"]


def test_setup_accepts_compound_method_headings_but_never_prior_or_observed_results():
    from evidence_agent.study_scope import study_setup

    design = {"pmid": "14", "passage_id": "14:002", "heading": "SUBJECTS AND METHODS",
              "text": "We enrolled 200 adults into a crossover trial."}
    excluded = [
        {**design, "text": "A previous study enrolled 30 adults."},
        {**design, "text": "Pain improved in the 25 adults who completed the trial."},
        {**design, "heading": "DISCUSSION"},
    ]
    assert study_setup("Did pain improve in adults?", [design, *excluded]) == [design]
