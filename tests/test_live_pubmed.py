import json
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from evidence_agent import ingest, live_pubmed
from evidence_agent.question import nonhuman_study_population
from evidence_agent.report import ReportError


def test_search_plan_compiles_quoted_concepts_with_boolean_precedence(monkeypatch):
    monkeypatch.setattr(live_pubmed, "_ollama_json", lambda *args, **kwargs: json.dumps({
        "topic": ["Added sugars", "added sugars", "sugar-sweetened beverages"],
        "outcome": ["coronary heart disease", "cardiovascular disease"],
    }))

    query = live_pubmed.plan_query("Is sugar bad for the heart?")

    assert query == (
        '("added sugars"[tiab] OR "sugar-sweetened beverages"[tiab]) AND '
        '(coronary heart disease[all] OR cardiovascular disease[all] OR '
        '("coronary"[tiab] AND "heart"[tiab] AND "disease"[tiab]) OR '
        '("cardiovascular"[tiab] AND "disease"[tiab]))'
    )


def test_search_plan_rejects_a_boolean_expression_as_an_exposure(monkeypatch):
    monkeypatch.setattr(live_pubmed, "_ollama_json", lambda *args, **kwargs: json.dumps({
        "topic": ["walking OR adults"], "outcome": ["blood pressure"],
    }))

    with pytest.raises(ReportError, match="Boolean expression"):
        live_pubmed.plan_query("Can walking help lower blood pressure?")


@pytest.mark.parametrize("invented", ["usual care", "night shifts", "insomnia"])
def test_setting_or_invented_control_is_not_an_alternative(monkeypatch, invented):
    monkeypatch.setattr(live_pubmed, "_ollama_json", lambda *a, **kw: json.dumps({
        "topic": ["light therapy"], "comparator": [invented], "outcome": ["insomnia"], "context": ["night shifts"],
    }))
    plan = live_pubmed.plan_search("Can light therapy ease insomnia during night shifts?")
    assert plan.comparator == []
    assert "night shifts[all]" in plan.compile()


def test_context_can_relax_after_empty_results_without_losing_a_comparator(monkeypatch):
    plan = live_pubmed.PubMedQuery(topic=["running"], comparator=["rowing"], outcome=["sleep"],
                                  context=["shiftwork"])
    monkeypatch.setattr(live_pubmed, "plan_search", lambda *_: plan)
    calls = []

    def fetch(query, budget):
        calls.append(query)
        return {"selected_pmids": [] if "shiftwork" in query else ["5"], "query": query}, False

    monkeypatch.setattr(live_pubmed, "fetch_snapshot", fetch)
    monkeypatch.setattr(live_pubmed, "report_from_snapshot",
                        lambda _, snap, *a, **kw: {"statements": ["matched"], "live_pubmed": snap})
    result = live_pubmed.run_live_workflow("Is running better than rowing for sleep during shiftwork?")
    assert len(calls) == 2
    assert all(all(term in q for term in ("running", "rowing", "sleep")) for q in calls)
    assert result["live_pubmed"]["empty_queries"] == calls[:1]


def test_named_search_ranks_an_original_report_even_when_only_the_byline_identifies_it(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    plan = live_pubmed.PubMedQuery(topic=["exercise"], outcome=["endurance"])
    monkeypatch.setattr(live_pubmed, "plan_search", lambda *_: plan)
    trial = {"publication_types": ["Randomized Controlled Trial"],
             "abstract": "Endurance was the primary endpoint."}
    papers = [
        dict(trial, pmid="61", title="Dawn of a new era"),
        dict(trial, pmid="62", title="Training in DAWN-2"),
        dict(trial, pmid="63", title="Secondary analysis of the DAWN trial"),
        dict(trial, pmid="64", title="Exercise capacity", collective_authors=["DAWN Study Team"]),
    ]
    monkeypatch.setattr(live_pubmed, "fetch_snapshot", lambda query, limit: ({
        "selected_pmids": [r["pmid"] for r in papers], "records": papers, "requested_limit": limit,
        "query": query, "search_result_count": len(papers), "fetched_at": 0,
    }, False))
    indexed = []
    monkeypatch.setattr(live_pubmed, "build_index",
                        lambda f, _: indexed.extend(json.loads(line)["pmid"] for line in f.read_text().splitlines()))
    monkeypatch.setattr(live_pubmed, "run_workflow", lambda q, **kw: {"preferred": kw["preferred_pmid"]})
    result = live_pubmed.run_live_workflow("In the DAWN training trial, did exercise improve endurance?")
    meta = result["live_pubmed"]
    assert '"dawn"[tw]' in meta["query"] and "randomized controlled trial[pt]" in meta["query"]
    assert indexed == ["63", "64"] and meta["excluded_other_studies"] == 2
    assert result["preferred"] == meta["preferred_report"] == "64"
    assert live_pubmed._primary_report("What did the DAWN secondary analysis find?", papers) is None


def test_search_plan_ignores_placeholder_comparators_and_malformed_aliases(monkeypatch):
    monkeypatch.setattr(live_pubmed, "_ollama_json", lambda *args, **kwargs: json.dumps({
        "topic": ["walking"], "comparator": ["None"],
        "outcome": ["blood pressure", "blood: pressure", "hypertension"],
    }))
    plan = live_pubmed.plan_search("Does walking lower blood pressure?")

    assert plan.comparator == []
    assert plan.outcome == ["blood pressure", "hypertension"]


@pytest.mark.parametrize("question", [
    "Is olive oil better than avocado oil?",
    "Which is healthier, yogurt or kefir?",
    "Does cycling outdoors help more than cycling indoors?",
    "Would music work better than quiet?",
])
def test_unscoped_comparison_clarifies_without_searching(monkeypatch, question):
    def unexpected_call(*args, **kwargs):
        pytest.fail("An unspecified comparison should ask for an outcome before searching")

    monkeypatch.setattr(live_pubmed, "plan_search", unexpected_call)
    monkeypatch.setattr(live_pubmed, "fetch_snapshot", unexpected_call)

    result = live_pubmed.run_live_workflow(question)

    assert result["status"] == "clarification_needed"
    assert result["statements"] == []
    assert "outcome" in result["reason"]


def test_different_conditions_of_one_activity_get_one_direct_search(monkeypatch):
    question = "Does cycling outdoors help more than cycling indoors for mood?"
    plan = live_pubmed.PubMedQuery(topic=["cycling"], comparator=["Cycling"], outcome=["mood"])
    calls = []
    monkeypatch.setattr(live_pubmed, "plan_search", lambda *_: plan)

    def fetch(query, limit):
        calls.append((query, limit))
        return {"selected_pmids": ["3"], "query": query}, False

    def report(focus, snapshot, budget, **options):
        assert focus == question
        assert "direct comparison" in options["evidence_instructions"]
        return {"statements": [], "live_pubmed": snapshot}

    monkeypatch.setattr(live_pubmed, "fetch_snapshot", fetch)
    monkeypatch.setattr(live_pubmed, "report_from_snapshot", report)
    result = live_pubmed.run_live_workflow(question, 30)
    assert calls == [(live_pubmed.PubMedQuery(topic=["cycling"], outcome=["mood"]).compile(), 30)]
    assert "comparison_reports" not in result


@pytest.mark.parametrize("alternative", [
    {"topic": ["daylight"], "outcome": ["alertness"], "comparator": ["unrelated"]},
    {"topic": ["invalid AND term"]}, {"topic": []}, {"topic": ["sunshine"]},
])
def test_empty_single_topic_gets_at_most_one_new_valid_search(monkeypatch, alternative):
    question = "Can sunshine affect alertness in adults?"
    initial = live_pubmed.PubMedQuery(topic=["sunshine"])
    retries, calls = [], []
    monkeypatch.setattr(live_pubmed, "plan_search", lambda *_: initial)

    def terms(payload, *args, **kwargs):
        retries.append(payload)
        return json.dumps(alternative)

    def fetch(query, limit):
        calls.append(query)
        assert limit == 15
        return {"selected_pmids": [], "query": query}, False

    monkeypatch.setattr(live_pubmed, "_ollama_json", terms)
    monkeypatch.setattr(live_pubmed, "fetch_snapshot", fetch)
    monkeypatch.setattr(live_pubmed, "report_from_snapshot", lambda focus, snap, *a, **kw: {
        "claim": focus, "statements": [], "live_pubmed": snap,
    })
    report = live_pubmed.run_live_workflow(question, 15)
    assert retries == [{"question": question, "unsuccessful_topic": initial.topic}]
    assert report["claim"] == question
    expected = [initial.compile() + " AND " + live_pubmed.ADULT_SEARCH, initial.compile()]
    if alternative["topic"] == ["daylight"]:
        rewritten = live_pubmed.PubMedQuery(topic=["daylight"], outcome=["alertness"])
        expected.append(rewritten.compile() + " AND " + live_pubmed.ADULT_SEARCH)
    assert calls == expected
    assert report["live_pubmed"]["empty_queries"] == calls[:-1]


@pytest.mark.parametrize("outcome", [[], ["harmfulness"], ["health risks", "overall safety"]])
def test_daily_use_comparison_without_a_specific_harm_skips_pubmed(monkeypatch, outcome):
    plan = live_pubmed.PubMedQuery(topic=["tea consumption"], comparator=["coffee consumption"], outcome=outcome)
    monkeypatch.setattr(live_pubmed, "plan_search", lambda *_: plan)

    def unexpected_call(*args, **kwargs):
        pytest.fail("General harmfulness does not justify a PubMed search or a comparative conclusion")

    monkeypatch.setattr(live_pubmed, "fetch_snapshot", unexpected_call)
    monkeypatch.setattr(live_pubmed, "verified_guidance", unexpected_call)

    result = live_pubmed.run_live_workflow("Which is more harmful if I drink it daily, tea or coffee?",
                                          include_guidance=True)

    assert result["status"] == "clarification_needed"
    assert result["statements"] == []
    assert "sleep or blood pressure" in result["reason"]


def test_comparison_searches_both_treatments_then_separate_evidence_within_the_limit(monkeypatch):
    plan = live_pubmed.PubMedQuery(
        topic=["cycling", "bicycling"], comparator=["walking"],
        outcome=["systolic blood pressure", "SBP"],
    )
    monkeypatch.setattr(live_pubmed, "plan_search", lambda *_: plan)
    calls = []

    def fetch(query, limit):
        calls.append((query, limit))
        selected = [str(n) for n in range(limit)] if len(calls) > 1 else ["1", "2"]
        return {"selected_pmids": selected}, False

    def report(question, snapshot, budget, **options):
        if len(calls) > 1:
            assert "adults" in question
            assert ("cycling" in question) != ("walking" in question)
        return {"claim": question, "statements": [], "status": "insufficient_evidence", "live_pubmed": snapshot}

    monkeypatch.setattr(live_pubmed, "fetch_snapshot", fetch)
    monkeypatch.setattr(live_pubmed, "report_from_snapshot", report)

    guidance = [{"statement": "Verified public guidance", "citations": []}]

    def lookup(question, terms, outcomes, model, *, comparator_terms):
        assert "cycling" in question and "walking" in question
        assert terms == ["cycling", "bicycling"]
        assert comparator_terms == ["walking"]
        assert outcomes == ["systolic blood pressure", "SBP"]
        return guidance

    monkeypatch.setattr(live_pubmed, "verified_guidance", lookup)
    result = live_pubmed.run_live_workflow(
        "Does cycling lower systolic blood pressure more than walking in adults?", 12, include_guidance=True,
    )

    cycling = '("cycling"[tiab] OR "bicycling"[tiab])'
    walking = '("walking"[tiab])'
    outcomes = '(systolic blood pressure[all] OR sbp[all] OR ("systolic"[tiab] AND "blood"[tiab] AND "pressure"[tiab]))'
    adult = 'AND (adult[mh] OR "adult"[tiab] OR "adults"[tiab])'
    assert calls == [
        (f"{cycling} AND {walking} AND {outcomes} {adult}", 4),
        (f"{cycling} AND {outcomes} {adult}", 5),
        (f"{walking} AND {outcomes} {adult}", 5),
    ]
    assert result["status"] == "indirect_comparison"
    assert result["statements"] == []
    assert result["guidance"] == guidance
    assert [report["option"] for report in result["comparison_reports"]] == ["cycling", "walking"]


@pytest.mark.parametrize(("review", "fallback"), [
    ("current", False), ("other", True), ("unreviewed", True), ("prose", False), ("animal", True),
])
def test_guidance_only_fills_a_missing_main_answer(monkeypatch, review, fallback):
    monkeypatch.setattr(live_pubmed, "_broader_queries", lambda *_, **kw: [])
    question = "Does walking improve balance in adults?"
    plan = live_pubmed.PubMedQuery(topic=["walking"], outcome=["balance"])
    evidence = "Walking improved balance." if review != "animal" else "The study tested balance in mice."
    item = {"statement": evidence, "citations": [{"text": evidence}], "verbatim": review != "prose"}
    if review != "unreviewed":
        item["quote_for_question"] = "How did sleep change?" if review == "other" else question
    calls = []
    monkeypatch.setattr(live_pubmed, "plan_search", lambda *_: plan)
    monkeypatch.setattr(live_pubmed, "fetch_snapshot", lambda *_: ({"selected_pmids": ["8"]}, True))
    monkeypatch.setattr(live_pubmed, "report_from_snapshot", lambda *a, **kw: {
        "claim": question, "statements": [item],
    })
    monkeypatch.setattr(live_pubmed, "verified_guidance", lambda *a, **kw: calls.append(a) or [])
    live_pubmed.run_live_workflow(question, 12, include_guidance=True, evidence_only=False)
    assert len(calls) == int(fallback)


def test_optional_guidance_is_available_when_pubmed_fails(monkeypatch):
    plan = live_pubmed.PubMedQuery(topic=["cycling"], outcome=["blood pressure"])
    monkeypatch.setattr(live_pubmed, "plan_search", lambda *_: plan)

    def unavailable(*_args):
        raise ingest.PubMedError("PubMed request failed or timed out.")

    monkeypatch.setattr(live_pubmed, "fetch_snapshot", unavailable)
    monkeypatch.setattr(live_pubmed, "verified_guidance", lambda *_, **__: [{"statement": "Verified public guidance"}])
    question = "Does cycling lower blood pressure?"

    report = live_pubmed.run_live_workflow(question, include_guidance=True)

    assert report["pubmed_error"] == "PubMed request failed or timed out."
    assert report["guidance"]
    with pytest.raises(ingest.PubMedError):
        live_pubmed.run_live_workflow(question)


def test_indirect_answer_checks_the_visible_findings_in_each_section(monkeypatch):
    monkeypatch.setattr(live_pubmed, "_broader_queries", lambda *_, **kw: [])
    plan = live_pubmed.PubMedQuery(topic=["cycling"], comparator=["walking"], outcome=["endurance"])
    monkeypatch.setattr(live_pubmed, "plan_search", lambda *_: plan)
    monkeypatch.setattr(live_pubmed, "fetch_snapshot", lambda *_: ({"selected_pmids": ["42"]}, True))
    monkeypatch.setattr(live_pubmed, "verified_guidance", lambda *a, **kw: pytest.fail("Duplicate fallback"))

    def section(focus, snapshot, budget, **options):
        text = "Walking improved endurance."
        quote = {"statement": text, "verbatim": True, "quote_for_question": focus, "citations": [{"text": text}]}
        items = [quote] if options["option_terms"] == ["walking"] else []
        return {"claim": focus, "statements": items, "live_pubmed": snapshot}

    monkeypatch.setattr(live_pubmed, "report_from_snapshot", section)
    report = live_pubmed.run_live_workflow(
        "Is cycling better than walking for endurance in adults?", 30, include_guidance=True, evidence_only=False,
    )
    assert report["status"] == "indirect_comparison"
    assert len(report["comparison_reports"][1]["statements"]) == 1


@pytest.mark.parametrize(("question", "topic", "comparator", "required"), [
    ("In the four-week trial of walking, how did pain change compared with the control group?",
     "walking", "control group", ['"walking"[tiab]', '"control group"[tiab]', '"4 weeks"[tiab]', '"four weeks"[tiab]']),
    ("In the review of exercise trials, did pain improve in the placebo and exercise arms?",
     "placebo", "exercise trials", ['"exercise"[tiab]', '"placebo"[tiab]', "review[pt]"]),
    ("In the FIELD study, did swimming reduce pain more than walking?",
     "swimming", "walking", ['"field"[tiab]', '"swimming"[tiab]', '"walking"[tiab]']),
])
def test_study_comparison_never_substitutes_an_unrelated_arm(monkeypatch, question, topic, comparator, required):
    plan = live_pubmed.PubMedQuery(topic=[topic], comparator=[comparator], outcome=["pain"])
    monkeypatch.setattr(live_pubmed, "plan_search", lambda *_: plan)
    calls = []

    def fetch(query, limit):
        calls.append(query)
        assert limit == 30 and all(term in query for term in required)
        return {"selected_pmids": ["1"], "query": query}, False

    def report(focus, snapshot, budget, **options):
        assert focus == question
        return {"claim": focus, "status": "insufficient_evidence", "statements": [], "live_pubmed": snapshot}

    monkeypatch.setattr(live_pubmed, "fetch_snapshot", fetch)
    monkeypatch.setattr(live_pubmed, "report_from_snapshot", report)
    monkeypatch.setattr(live_pubmed, "verified_guidance", lambda *a, **kw: pytest.fail("Replaced study with guidance"))
    result = live_pubmed.run_live_workflow(question, 30, include_guidance=True)
    assert len(calls) == 1
    assert result["status"] == "insufficient_evidence" and "comparison_reports" not in result


@pytest.mark.parametrize(("prefix", "evidence_only", "allow_quote_review"), [
    ("In the HARBOR trial, ", False, True),
    ("In the HARBOR trial, ", True, False),
    ("", False, False),
])
def test_only_reviewed_trial_quotes_can_use_arm_names_from_context(
    monkeypatch, prefix, evidence_only, allow_quote_review,
):
    monkeypatch.setattr(live_pubmed, "_broader_queries", lambda *_, **kw: [])
    query = live_pubmed.PubMedQuery(topic=["swimming"], comparator=["walking"], outcome=["pain"])
    monkeypatch.setattr(live_pubmed, "plan_search", lambda *_: query)
    monkeypatch.setattr(live_pubmed, "fetch_snapshot", lambda *_: ({"selected_pmids": ["65"]}, True))
    sentence = "Pain improved more in group A than group B."
    item = {"statement": sentence, "citations": [{"pmid": "65", "text": sentence}]}

    def report(question, snapshot, budget, **options):
        accept = options["finding_filter"]
        assert not accept(item)
        assert bool(accept({**item, "verbatim": True})) is allow_quote_review
        return {"statements": [item], "live_pubmed": snapshot}

    monkeypatch.setattr(live_pubmed, "report_from_snapshot", report)
    live_pubmed.run_live_workflow(
        prefix + "did swimming reduce pain more than walking?", 30, evidence_only=evidence_only,
    )


def test_adjusted_analysis_search_keeps_exposure_and_requested_covariate(monkeypatch):
    plan = live_pubmed.PubMedQuery(topic=["systolic pressure variation"], outcome=["stroke"])
    monkeypatch.setattr(live_pubmed, "plan_search", lambda *_: plan)
    calls = []

    def fetch(query, limit):
        calls.append(query)
        return {"selected_pmids": [] if len(calls) == 1 else ["1"], "query": query}, False

    monkeypatch.setattr(live_pubmed, "fetch_snapshot", fetch)
    monkeypatch.setattr(live_pubmed, "report_from_snapshot",
                        lambda _, snap, *a, **kw: {"statements": [], "live_pubmed": snap})
    result = live_pubmed.run_live_workflow(
        "Is systolic blood pressure variation linked to stroke after adjustment for average pressure?"
    )
    assert all(term in calls[0] for term in ['"systolic"[tiab]', '"variability"[tiab]', '"mean blood pressure"[tiab]', 'stroke[all]'])
    assert calls[1] == plan.compile()
    assert result["live_pubmed"]["empty_queries"] == calls[:1]


def test_empty_phrase_search_retries_once_with_all_concepts_and_the_age_group(monkeypatch):
    plan = live_pubmed.PubMedQuery(
        topic=["stretching after exercise"], comparator=["foam rolling"], outcome=["soreness"],
    )
    monkeypatch.setattr(live_pubmed, "plan_search", lambda *_: plan)
    calls = []

    def fetch(query, budget):
        calls.append((query, budget))
        return {"selected_pmids": [] if len(calls) == 1 else ["1"], "query": query}, False

    monkeypatch.setattr(live_pubmed, "fetch_snapshot", fetch)
    monkeypatch.setattr(live_pubmed, "report_from_snapshot",
                        lambda _, snap, *a, **kw: {"statements": ["matched"], "live_pubmed": snap})
    report = live_pubmed.run_live_workflow(
        "Is stretching after exercise better than foam rolling for soreness in adults?", 30,
    )
    assert len(calls) == 2 and calls[0][1] == calls[1][1] == 10
    assert calls[0][0] == plan.compile() + " AND " + live_pubmed.ADULT_SEARCH
    retry = calls[1][0]
    assert all(term in retry for term in [
        '"stretching"[tiab]', '"following exercise"[tiab]', '"foam rolling"[tiab]',
        '("foam"[tiab] AND "rolling"[tiab])', 'soreness[all]', live_pubmed.ADULT_SEARCH,
    ])
    assert report["live_pubmed"]["empty_queries"] == [calls[0][0]]


@pytest.mark.parametrize("topic", ["walking", "caffeine before bed"])
def test_unmatched_search_stops_after_distinct_formulations_and_keeps_the_trace(monkeypatch, topic):
    # Exercise deterministic variants with no extra suggestion from a running Ollama.
    monkeypatch.setattr(live_pubmed, "_retry_terms", lambda *_: "")
    plan = live_pubmed.PubMedQuery(topic=[topic], outcome=["sleep duration"])
    monkeypatch.setattr(live_pubmed, "plan_search", lambda *_: plan)
    calls = []

    def fetch(query, budget):
        assert budget == 100
        calls.append(query)
        return {"selected_pmids": [], "query": query}, False

    monkeypatch.setattr(live_pubmed, "fetch_snapshot", fetch)
    monkeypatch.setattr(live_pubmed, "report_from_snapshot",
                        lambda _, snap, *a, **kw: {"statements": [], "live_pubmed": snap})
    report = live_pubmed.run_live_workflow(f"Does {topic} affect sleep duration in adults?")

    expected = [plan.compile() + " AND " + live_pubmed.ADULT_SEARCH]
    if topic == "caffeine before bed":
        relaxed = plan.compile(relax_phrases=True)
        assert '"caffeine"[tiab] AND (' in relaxed and '"bedtime"[tiab]' in relaxed
        expected.append(relaxed + " AND " + live_pubmed.ADULT_SEARCH)
    expected.append(plan.compile())
    assert calls == expected
    assert report["live_pubmed"]["empty_queries"] == expected[:-1]
    assert report["live_pubmed"]["query"] == expected[-1]


@pytest.mark.parametrize(("finding", "expected"), [
    ("Walking lowered blood pressure vs. cycling in older adults.", True),
    ("Walking and cycling each lowered blood pressure more than stretching.", False),
    ("Walking lowered blood pressure compared with control, while cycling had no effect compared with control.", False),
])
def test_comparison_scope_requires_a_comparison_between_the_named_options(finding, expected):
    plan = live_pubmed.PubMedQuery(topic=["cycling"], comparator=["walking"], outcome=["blood pressure"])
    item = {"statement": finding, "citations": [{"pmid": "1", "text": finding}]}

    assert live_pubmed._compares_both(item, plan) is expected


@pytest.mark.parametrize(("statement", "expected"), [
    ("People enjoyed cycling more than walking.", False),
    ("People enjoyed cycling more than walking. Blood pressure was measured.", False),
    ("Cycling lowered SBP more than walking.", True),
])
def test_head_to_head_finding_has_to_compare_the_requested_outcome(statement, expected):
    plan = live_pubmed.PubMedQuery(topic=["cycling"], comparator=["walking"], outcome=["blood pressure", "SBP"])
    citation = {"pmid": "15", "title": "Cycling, walking and blood pressure", "text": statement}
    assert live_pubmed._compares_both({"statement": statement, "citations": [citation]}, plan) is expected


def test_larger_snapshot_reuses_records_and_serves_smaller_prefix(monkeypatch, tmp_path):
    calls = []
    records = [{"pmid": str(i), "abstract": f"Article {i}"} for i in range(1, 5)]

    class Client:
        session = nullcontext()

        def __init__(self, *_):
            pass

        def search(self, query, limit):
            calls.append(("search", query, limit))
            return [r["pmid"] for r in records[:limit]], len(records), b""

        def fetch(self, pmids):
            calls.append(("fetch", pmids))
            return json.dumps([r for r in records if r["pmid"] in pmids]).encode()

    monkeypatch.setattr(live_pubmed, "PubMedClient", Client)
    monkeypatch.setattr(live_pubmed, "parse_pubmed_xml", json.loads)
    small, cached_small = live_pubmed.fetch_snapshot("exercise AND sleep", 2, cache_dir=tmp_path)
    large, cached_large = live_pubmed.fetch_snapshot("exercise AND sleep", 4, cache_dir=tmp_path)
    again, cached_again = live_pubmed.fetch_snapshot("exercise AND sleep", 2, cache_dir=tmp_path)

    assert calls == [
        ("search", "exercise AND sleep", 2), ("fetch", ["1", "2"]),
        ("search", "exercise AND sleep", 4), ("fetch", ["3", "4"]),
    ]
    assert not cached_small and not cached_large and cached_again
    assert small["selected_pmids"] == large["selected_pmids"][:2]
    assert again["records"] == records

    # A fresh cache written by the old parser has already lost its MeSH fields.
    topic_path, = (tmp_path / "topics").glob("*.json")
    old = json.loads(topic_path.read_bytes())
    old.pop("record_version")
    topic_path.write_text(json.dumps(old))
    _, cached = live_pubmed.fetch_snapshot("exercise AND sleep", 2, cache_dir=tmp_path)
    assert not cached and calls[-2:] == [("search", "exercise AND sleep", 2), ("fetch", ["1", "2"])]


def test_overlapping_searches_reuse_only_this_turns_downloads(monkeypatch, tmp_path):
    downloads = []

    class Client:
        session = nullcontext()

        def __init__(self, *_):
            pass

        def search(self, query, limit):
            return query.split(), len(query.split()), b""

        def fetch(self, pmids):
            downloads.append(pmids)
            return json.dumps([{"pmid": pid} for pid in pmids if pid != "missing"]).encode()

    monkeypatch.setattr(live_pubmed, "PubMedClient", Client)
    monkeypatch.setattr(live_pubmed, "parse_pubmed_xml", json.loads)
    fresh = {}

    def search(query, records):
        result, _ = live_pubmed.fetch_snapshot(query, 10, cache_dir=tmp_path, fresh_records=records)
        assert result["selected_pmids"] == query.split()
        assert [r["pmid"] for r in result["records"]] == [pid for pid in query.split() if pid != "missing"]

    search("1 2 missing", fresh)
    search("2 missing 3 1", fresh)
    search("3 2", fresh)
    assert downloads == [["1", "2", "missing"], ["missing", "3"]]
    other_turn = {}
    search("3 2", other_turn)
    assert not other_turn
    search("2 3", other_turn)
    assert downloads[-1] == ["2", "3"]


def test_live_evidence_first_survives_direct_and_separate_searches(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    plan = live_pubmed.PubMedQuery(topic=["rowing"], comparator=["jogging"], outcome=["sleep"])
    monkeypatch.setattr(live_pubmed, "plan_search", lambda *_: plan)
    monkeypatch.setattr(live_pubmed, "fetch_snapshot", lambda query, limit: ({
        "query": query, "requested_limit": limit, "search_result_count": 1, "fetched_at": 0,
        "selected_pmids": ["1"], "records": [{"pmid": "1", "title": "Sleep", "abstract": "Sleep improved."}],
    }, False))
    monkeypatch.setattr(live_pubmed, "build_index", lambda *_: None)
    monkeypatch.setattr(live_pubmed, "verified_guidance", lambda *a, **kw: pytest.fail("generated guidance"))
    calls = []

    def run(question, **kw):
        calls.append(kw)
        return {"claim": question, "status": "insufficient_evidence", "statements": []}

    monkeypatch.setattr(live_pubmed, "run_workflow", run)
    result = live_pubmed.run_live_workflow("Is rowing better than jogging for sleep in adults?",
                                          evidence_first=True, include_guidance=True)
    assert result["status"] == "indirect_comparison"
    assert len(calls) == 3
    assert all(c["plain"] and c["fetch_pmc"] and c["evidence_first"] and not c["evidence_only"] for c in calls)
    assert all(callable(c["finding_filter"]) for c in calls)


def test_report_builds_and_reuses_the_index_for_its_requested_prefix(monkeypatch, tmp_path):
    snapshot = {
        "selected_pmids": ["3", "1", "2"], "requested_limit": 3,
        "records": [{"pmid": "1", "abstract": ""}, {"pmid": "3", "abstract": "A result."},
                    {"pmid": "2", "abstract": "A different result."}],
        "search_result_count": 7, "fetched_at": 0, "query": "query",
    }
    builds = []

    def build(records_path, index_dir):
        builds.append([json.loads(line)["pmid"] for line in records_path.read_bytes().splitlines()])
        (index_dir / "index.json").write_text("{}")

    monkeypatch.setattr(live_pubmed, "build_index", build)
    monkeypatch.setattr(live_pubmed, "run_workflow", lambda claim, **_: {"claim": claim, "status": "draft"})
    first = live_pubmed.report_from_snapshot("question", snapshot, 2, cache_dir=tmp_path)["live_pubmed"]
    second = live_pubmed.report_from_snapshot("question", snapshot, 2, cache_dir=tmp_path)["live_pubmed"]

    assert builds == [["3", "1"]]
    assert first["selected_pmids"] == ["3", "1"] and first["indexed_papers"] == 1
    assert not first["index_cache_hit"] and second["index_cache_hit"]


def test_live_snapshot_excludes_retracted_abstracts(monkeypatch, tmp_path):
    snapshot = {
        "selected_pmids": ["1"], "requested_limit": 1,
        "records": [{"pmid": "1", "abstract": "A result.", "publication_types": ["Retracted Publication"]}],
        "search_result_count": 1, "fetched_at": 0, "query": "query",
    }

    def unexpected_index(*args, **kwargs):
        pytest.fail("A retracted paper should not be indexed")

    monkeypatch.setattr(live_pubmed, "build_index", unexpected_index)
    result = live_pubmed.report_from_snapshot("question", snapshot, 1, cache_dir=tmp_path)

    assert result["status"] == "insufficient_evidence"
    assert result["live_pubmed"]["indexed_papers"] == 0
    assert result["live_pubmed"]["excluded_retracted_papers"] == 1


def test_animal_only_snapshot_explains_the_gap_and_keeps_the_original_source(monkeypatch, tmp_path):
    source = {
        "pmid": "42", "title": "A comparison in a rat model",
        "abstract": "Twenty rats received one of two oils.", "pubmed_url": "https://pubmed.ncbi.nlm.nih.gov/42/",
    }
    snapshot = {
        "selected_pmids": ["42"], "requested_limit": 1, "records": [source],
        "search_result_count": 1, "fetched_at": 0, "query": "query",
    }
    monkeypatch.setattr(live_pubmed, "build_index", lambda *args: pytest.fail("Animal-only paper was indexed"))
    report = live_pubmed.report_from_snapshot(
        "Which oil works better for heart health?", snapshot, 1, cache_dir=tmp_path, human_question=True,
    )

    assert report["status"] == "insufficient_evidence"
    assert report["nonhuman_population"] == "rats"
    assert report["statements"] == []
    assert report["background_sources"][0]["text"] == source["abstract"]


def test_lab_and_animal_evidence_do_not_count_as_a_study_in_people():
    context = "Effects have been demonstrated in animal studies, but not in humans."
    assert nonhuman_study_population("Review of an oil", context) == "animals"
    assert nonhuman_study_population("An in vitro study", "A result from cultured cells.") == "lab models"
    assert nonhuman_study_population("Blood pressure in U.S. adults", context) is None


def test_side_finding_can_use_population_from_the_full_paper(monkeypatch, tmp_path):
    result = "Cycling was associated with lower blood pressure."
    record = {
        "pmid": "1", "title": "Effects of cycling",
        "abstract": f"METHODS: The review included 12,400 participants.\nRESULTS: {result}",
    }
    snapshot = {
        "selected_pmids": ["1"], "requested_limit": 1, "records": [record],
        "search_result_count": 1, "fetched_at": 0, "query": "cycling",
    }
    monkeypatch.setattr(live_pubmed, "build_index", lambda *_: None)

    def run(question, *, finding_filter, **_):
        item = {"statement": result, "citations": [{"pmid": "1", "text": result}]}
        assert finding_filter(item)
        return {"claim": question, "status": "draft", "statements": [item]}

    monkeypatch.setattr(live_pubmed, "run_workflow", run)
    output = live_pubmed.report_from_snapshot(
        "What did studies of cycling report for blood pressure?", snapshot, 1,
        cache_dir=tmp_path, human_question=True, option_terms=["cycling"],
    )

    assert output["statements"][0]["statement"] == result


@pytest.mark.parametrize("human_result", [
    "Swimming lowered blood pressure in adults.",
    "Swimming lowered blood pressure among individuals in parallel RCTs.",
])
def test_mixed_experiment_cannot_use_animal_results_to_answer_about_people(monkeypatch, tmp_path, human_result):
    animal_result = "Swimming lowered blood pressure in the rats."
    record = {
        "pmid": "1", "title": "Swimming and blood pressure",
        "abstract": f"The study enrolled 12 participants and tested 10 rats. {animal_result} {human_result}",
    }
    snapshot = {
        "selected_pmids": ["1"], "requested_limit": 1, "records": [record],
        "search_result_count": 1, "fetched_at": 0, "query": "swimming",
    }
    monkeypatch.setattr(live_pubmed, "build_index", lambda *_: None)

    def run(question, *, finding_filter, **_):
        animal = {"statement": animal_result, "citations": [{"pmid": "1", "text": animal_result}]}
        human = {"statement": human_result, "citations": [{"pmid": "1", "text": human_result}]}
        assert not finding_filter(animal)
        assert finding_filter(human)
        mixed = {"pmid": "1", "text": animal_result + " " + human_result}
        assert not finding_filter({**animal, "citations": [mixed]})
        assert finding_filter({**human, "citations": [mixed]})
        return {"claim": question, "status": "draft", "statements": [human]}

    monkeypatch.setattr(live_pubmed, "run_workflow", run)
    live_pubmed.report_from_snapshot(
        "Does swimming lower blood pressure in adults?", snapshot, 1,
        cache_dir=tmp_path, human_question=True,
    )


def test_pubmed_clients_share_pacing_and_respect_retry_after(monkeypatch, tmp_path):
    now = 100.0
    calls = []
    statuses = iter([429, 200, 200])

    def sleep(seconds):
        nonlocal now
        now += seconds

    def request(*_, **__):
        calls.append(now)
        status = next(statuses)
        return SimpleNamespace(
            status_code=status, ok=status == 200, content=b"ok", headers={"Retry-After": "4"},
        )

    monkeypatch.setattr(ingest, "REQUEST_CLOCK", tmp_path / "pacing")
    monkeypatch.setattr(ingest, "time", SimpleNamespace(time=lambda: now, sleep=sleep))
    first = ingest.PubMedClient("test@example.invalid")
    with first.session:
        monkeypatch.setattr(first.session, "get", request)
        assert first._request("esearch", {}) == b"ok"
    second = ingest.PubMedClient("test@example.invalid")
    with second.session:
        monkeypatch.setattr(second.session, "post", request)
        assert second._request("efetch", {}, post=True) == b"ok"

    assert calls == [100, 104, 105]


def test_comparative_prevalence_retains_population_and_endpoint():
    from evidence_agent.question import prevalence_finding, prevalence_question
    q = "Is irritable bowel syndrome more common in women with endometriosis?"
    plan = live_pubmed.plan_search(q)
    assert (plan.topic, plan.outcome, plan.comparator) == (["endometriosis"], ["irritable bowel syndrome"], [])
    scope = prevalence_question(q)
    citation = {"text": "Irritable bowel syndrome (IBS) was studied in women with endometriosis."}
    for statement, expected in [
        ("IBS was more common in women with endometriosis.", True),
        ("IBS was more common in women with chronic pelvic pain.", False),
        ("Endometriosis was more common in women with IBS.", False),
        ("IBS was more common in men with endometriosis.", False),
    ]:
        assert prevalence_finding({"statement": statement, "citations": [citation]}, scope) == expected
    assert prevalence_question("Is cycling better than walking for blood pressure?") is None



def test_pool_keeps_original_papers_and_alternates_unique_additions():
    def snapshot(name, ids):
        return dict(query=name, selected_pmids=ids, fetched_at=1, search_result_count=500,
                    records=[dict(pmid=i, origin=name) for i in ids])

    first = snapshot("original", ["a", "b"])
    extra = [snapshot("broader", ["b", "d", "e"]), snapshot("shorter", ["c", "f"])]
    result = live_pubmed._pool_snapshots(first, extra, 5)
    assert result["selected_pmids"] == ["a", "b", "c", "d", "f"]
    assert [r["pmid"] for r in result["records"]] == result["selected_pmids"]
    assert result["records"][1]["origin"] == "original"
    assert result["search_result_count"] == 6
    assert len(result["searches"]) == 3
    assert first["selected_pmids"] == ["a", "b"]
    assert live_pubmed._pool_snapshots(snapshot("empty", []), extra, 2)["selected_pmids"] == ["b", "c"]


@pytest.mark.parametrize("empty", [True, False])
def test_live_summary_pools_once_with_age_and_recovers_from_partial_search_failure(monkeypatch, empty):
    monkeypatch.setattr(live_pubmed, "_retry_terms", lambda *_: "")
    question = "Can dance improve mobility in adults?"
    plan = live_pubmed.PubMedQuery(topic=["dance"], outcome=["mobility"])
    monkeypatch.setattr(live_pubmed, "plan_search", lambda *_: plan)
    monkeypatch.setattr(live_pubmed, "_broader_queries", lambda *_, **kw: [
        plan.compile(), "alternate", "missing", "alternate", "short",
    ])
    calls = []

    def fetch(term, budget):
        assert budget == 3 and term.endswith(live_pubmed.ADULT_SEARCH)
        calls.append(term)
        if term.startswith("missing"):
            raise live_pubmed.PubMedError("unavailable")
        ids = (["b", "d"] if term.startswith("alternate") else ["c", "e"] if term.startswith("short")
               else [] if empty else ["a"])
        return dict(selected_pmids=ids, records=[{"pmid": i} for i in ids], query=term,
                    search_result_count=len(ids), fetched_at=1), not term.startswith("short")

    def report(focus, snap, budget, **kw):
        assert focus == question and budget == 3
        assert not kw["cache_hit"]
        assert snap["selected_pmids"] == (["b", "c", "d"] if empty else ["a", "b", "c"])
        return {"live_pubmed": snap, "statements": []}

    monkeypatch.setattr(live_pubmed, "fetch_snapshot", fetch)
    monkeypatch.setattr(live_pubmed, "report_from_snapshot", report)
    result = live_pubmed.run_live_workflow(question, 3, evidence_only=False)
    assert len(calls) == len(set(calls)) == 4
    assert [s["cache_hit"] for s in result["live_pubmed"]["searches"]] == [True, True, False]
    assert result["live_pubmed"]["failed_queries"] == [calls[2]]


def test_full_or_named_live_search_does_not_rewrite(monkeypatch):
    plan = live_pubmed.PubMedQuery(topic=["music"], outcome=["memory"])
    monkeypatch.setattr(live_pubmed, "plan_search", lambda *_: plan)
    monkeypatch.setattr(live_pubmed, "_broader_queries", lambda *_, **kw: pytest.fail("unexpected rewrite"))
    monkeypatch.setattr(live_pubmed, "fetch_snapshot", lambda *_: ({"selected_pmids": ["1"]}, True))
    monkeypatch.setattr(live_pubmed, "report_from_snapshot", lambda *a, **k: {"statements": []})
    live_pubmed.run_live_workflow("Does music improve memory?", 1, evidence_only=False)
    live_pubmed.run_live_workflow("In the FINCH trial, did music improve memory?", 8, evidence_only=False)


def test_shorter_searches_preserve_query_validation(monkeypatch):
    plan = live_pubmed.PubMedQuery(topic=["music"], comparator=["reading"], outcome=["memory"])
    answers = iter(['{"topic": ["melody"], "outcome": ["retention"]}', '{"topic": ["A OR B"]}'])
    monkeypatch.setattr(live_pubmed, "_ollama_json", lambda *a, **kw: next(answers))
    terms = live_pubmed._broader_queries("Is music better than reading for memory?", plan, None, rephrase=True)
    assert len(terms) == 2 and "reading" not in terms[0] and "melody" in terms[1]
    assert plan.comparator == ["reading"]


@pytest.mark.parametrize("retry_ids", [["p", "q"], ["p", "q", "r"]])
def test_successful_empty_search_retry_precedes_other_lists(monkeypatch, retry_ids):
    plan = live_pubmed.PubMedQuery(topic=["juggling"], outcome=["attention"])
    monkeypatch.setattr(live_pubmed, "plan_search", lambda *_: plan)
    rephrases = []

    def retry(*_):
        rephrases.append(True)
        return "renamed"

    def fetch(query, budget):
        ids = [] if query == plan.compile() else retry_ids if query == "renamed" else ["s", "t"]
        return dict(selected_pmids=ids, records=[{"pmid": pid} for pid in ids], query=query,
                    search_result_count=len(ids), fetched_at=10), True

    def compact(*_):
        assert len(retry_ids) < 3
        return live_pubmed.PubMedQuery(topic=["coordination"], outcome=["concentration"])

    monkeypatch.setattr(live_pubmed, "_retry_terms", retry)
    monkeypatch.setattr(live_pubmed, "_query_terms", compact)
    monkeypatch.setattr(live_pubmed, "fetch_snapshot", fetch)
    monkeypatch.setattr(live_pubmed, "report_from_snapshot",
                        lambda q, s, *a, **kw: {"statements": [], "live_pubmed": s})
    result = live_pubmed.run_live_workflow("Does juggling affect attention?", 3, evidence_only=False)
    assert result["live_pubmed"]["selected_pmids"] == [*retry_ids, "s"][:3]
    assert result["live_pubmed"]["empty_queries"] == [plan.compile()]
    assert rephrases == [True]


@pytest.mark.parametrize("outcome", ["direct", "unverified", "offline"])
def test_everyday_comparison_keeps_conclusion_above_guidance(monkeypatch, outcome):
    plan = live_pubmed.PubMedQuery(topic=["cycling"], comparator=["swimming"], outcome=["endurance"])
    question = "Is cycling better than swimming for endurance?"
    monkeypatch.setattr(live_pubmed, "plan_search", lambda *_: plan)
    monkeypatch.setattr(live_pubmed, "_focused_queries", lambda *_: ([], ""))
    monkeypatch.setattr(live_pubmed, "verified_guidance", lambda *_a, **_kw: [{"statement": "Background."}])

    def fetch(query, limit, **_):
        if outcome == "offline":
            raise live_pubmed.PubMedError("Offline")
        return {"query": query, "selected_pmids": ["1"]}, True

    def report(*args, **kwargs):
        assert kwargs["everyday_model"]
        statements = [{"statement": "Direct finding.", "citations": []}] if outcome == "direct" else []
        return {"claim": question, "status": "draft" if statements else "insufficient_evidence",
                "statements": statements, "live_pubmed": {"indexed_papers": 1}}

    monkeypatch.setattr(live_pubmed, "fetch_snapshot", fetch)
    monkeypatch.setattr(live_pubmed, "report_from_snapshot", report)
    result = live_pubmed.run_live_workflow(question, 1, everyday=True, include_guidance=True, evidence_only=False)
    if outcome == "direct":
        assert result["status"] == "draft" and not result.get("guidance")
    elif outcome == "offline":
        assert result["pubmed_error"] and "PubMed" in result["reason"]
    else:
        assert result["status"] == "indirect_comparison" and result["guidance"]
        assert "endurance" in result["reason"] and "couldn’t verify" in result["reason"]
