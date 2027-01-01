import hashlib
import json

import pytest

from evidence_agent import workflow
from evidence_agent.adjustments import adjusted_endpoint
from evidence_agent.live_pubmed import PubMedQuery, _compares_both
from evidence_agent.report import EXCERPT_REWRITE_INSTRUCTIONS, ReportError
from evidence_agent.verifier import CitationVerifier
from evidence_agent.workflow import _add_publication_types, build_workflow


@pytest.mark.parametrize(("question", "on_topic", "off_topic"), [
    ("Was systolic variability associated with stroke risk even after accounting for average pressure?",
     "Stroke risk rose after adjusting for average blood pressure.", "The adjusted model found higher cardiovascular risk."),
    ("Was insomnia linked to the risk of heart attack after adjustment for age?",
     "The adjusted rate of myocardial infarction was higher.", "Older participants slept for fewer hours."),
    ("Was the exposure associated with death independently of weight?",
     "Mortality was higher independently of weight.", "Greater weight predicted injury."),
])
def test_adjusted_association_keeps_the_requested_outcome(question, on_topic, off_topic):
    endpoint = adjusted_endpoint(question)
    assert endpoint.search(on_topic)
    assert not endpoint.search(off_topic)


def test_multiple_requested_outcomes_keep_separate_scope():
    assert adjusted_endpoint("Was it linked to stroke and diabetes after adjusting for age?") is None


def passage(pmid, number, text):
    return {
        "passage_id": f"{pmid}:{number:03d}", "pmid": str(pmid), "title": f"Study {pmid}",
        "heading": "RESULTS", "text": text, "pubmed_url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
    }


def checker_with_scores(score):
    model = CitationVerifier.__new__(CitationVerifier)
    model.predict_probabilities = lambda pairs: [score(premise, statement) for premise, statement in pairs]
    return model


def statement(text, citation):
    return {"statement": text, "passage_ids": [citation["passage_id"]]}


def test_workflow_withholds_claim_about_different_population():
    children = passage(101, 1, "The study enrolled children aged 8 to 12. Their test scores improved.")
    candidate = statement("The treatment improved test scores for older adults.", children)
    checker = checker_with_scores(lambda *_: [0.02, 0.07, 0.91])
    graph = build_workflow(
        lambda *_: [children],
        lambda *_: {"answerable": True, "statements": [candidate]},
        lambda: checker,
        top_k=6, extra_search=False,
    )

    report = graph.invoke({"claim": "Did the treatment improve test scores in older adults?"})["report"]

    assert report["status"] == "insufficient_evidence"
    assert report["statements"] == []
    assert report["workflow"]["steps"] == ["retrieve", "draft", "verify", "render"]
    attempt = report["workflow"]["attempts"][0]
    assert attempt["draft"]["statements"][0]["citations"] == [children]
    assert attempt["verification"]["verdicts"][0]["citations"][0]["label"] == "INSUFFICIENT"


def test_refuting_input_claim_can_support_the_drafted_sentence():
    claim = "The intervention reduced pain in adults."
    result = "The study found no difference in pain between the groups."
    evidence = passage(201, 1, result)
    hits = [evidence, passage(202, 1, "Adults were enrolled."), passage(203, 1, "Participants were assessed.")]

    def scores(premise, hypothesis):
        if premise == result:
            return [0.01, 0.97, 0.02] if hypothesis == claim else [0.97, 0.01, 0.02]
        return [0.03, 0.03, 0.94]

    checker = checker_with_scores(scores)
    graph = build_workflow(
        lambda *_: hits,
        lambda *_: {"answerable": True, "statements": [statement(result, evidence)]},
        lambda: checker,
        top_k=6, extra_search=True,
    )

    report = graph.invoke({"claim": claim})["report"]

    assert report["workflow"]["search_rounds"] == 1
    assert report["workflow"]["searches"][0]["input_claim_verdicts"][0]["label"] == "CONTRADICTED"
    assert report["verification"]["verdicts"][0]["citations"][0]["label"] == "SUPPORTED"
    assert report["statements"] == [{"statement": result, "citations": [evidence]}]


def test_extra_search_reserves_space_and_deduplicates_passages():
    first = [passage(301, n, f"Initial excerpt {n}.") for n in range(1, 9)]
    new = [passage(302, 1, "The groups had similar scores."), passage(303, 1, "There was no change.")]
    searches = []
    draft_context = []

    def search(query, count):
        searches.append((query, count))
        return first if len(searches) == 1 else [first[0], new[0], new[0], new[1]]

    def draft(_, passages):
        draft_context.extend(passages)
        return {"answerable": False, "statements": []}

    checker = checker_with_scores(lambda *_: [0.02, 0.02, 0.96])
    graph = build_workflow(search, draft, lambda: checker, top_k=10, extra_search=True)
    claim = "The intervention improves test scores."

    report = graph.invoke({"claim": claim})["report"]

    assert searches == [(claim, 8), ("The intervention improves test scores no difference no significant effect", 8)]
    assert draft_context == first[:6] + new
    assert report["workflow"]["searches"][1]["reasons"] == [
        "fewer_than_three_papers", "no_contradicting_evidence_found",
    ]
    assert report["workflow"]["search_rounds"] == 2


def test_extra_search_skips_redraft_when_context_stays_the_same():
    hits = [passage(i, 1, "The groups were followed for six months.") for i in range(401, 404)]
    checker = checker_with_scores(lambda *_: [0.02, 0.05, 0.93])
    graph = build_workflow(
        lambda *_: hits,
        lambda *_: {"answerable": True, "statements": [statement("The groups improved.", hits[0])]},
        lambda: checker,
        top_k=6, extra_search=True,
    )

    report = graph.invoke({"claim": "Did the groups improve"})["report"]

    assert report["status"] == "insufficient_evidence"
    assert report["workflow"]["steps"] == ["retrieve", "draft", "verify", "retrieve_more", "render"]
    assert report["workflow"]["searches"][1]["reasons"] == ["draft_statements_withheld"]
    assert len(report["workflow"]["attempts"]) == 1


def test_plain_answer_recovery_uses_new_papers_after_an_empty_first_attempt():
    first = [passage(411, n, "The review considered several treatments.") for n in range(1, 4)]
    outcome = "The study found that cycling lowered blood pressure."
    second = passage(412, 1, outcome)
    searches = []

    def search(query, count):
        searches.append((query, count))
        return first if len(searches) == 1 else [first[0], second]

    def draft(_, context):
        if second not in context:
            return {"answerable": False, "statements": []}
        return {"answerable": True, "statements": [statement(outcome, second)]}

    checker = checker_with_scores(lambda *_: [0.99, 0.001, 0.009])
    graph = build_workflow(search, draft, lambda: checker, top_k=3, extra_search=False, recover_answers=True)
    question = "Does cycling lower blood pressure?"

    report = graph.invoke({"claim": question})["report"]

    assert searches == [(question, 3), ("Does cycling lower blood pressure study results", 6)]
    assert report["workflow"]["searches"][-1]["added_passage_ids"] == ["412:001"]
    assert report["statements"][0]["statement"] == outcome


def test_extra_search_retains_the_original_supported_answer_if_retry_fails():
    hits = [passage(i, 1, "All participants completed follow-up.") for i in range(501, 504)]
    added = passage(504, 1, "The trial registered two different outcomes.")
    drafts = [
        {
            "answerable": True,
            "statements": [
                statement("All participants completed follow-up.", hits[0]),
                statement("The authors reported improved performance.", hits[1]),
            ],
        },
        {"answerable": True, "statements": [statement("The study demonstrated improvement.", added)]},
    ]
    checker = checker_with_scores(
        lambda source, claim: [0.96, 0.02, 0.02] if source == claim else [0.01, 0.08, 0.91],
    )
    graph = build_workflow(
        lambda query, _: [added] if query.endswith("no significant effect") else hits,
        lambda *_: drafts.pop(0),
        lambda: checker,
        top_k=6, extra_search=True,
    )

    report = graph.invoke({"claim": "What outcomes did the study report?"})["report"]

    assert [item["retained_statements"] for item in report["workflow"]["attempts"]] == [1, 0]
    assert report["workflow"]["final_attempt"] == 1
    assert report["statements"][0]["citations"] == [hits[0]]


def test_withheld_qualifier_can_fall_back_to_a_verbatim_result():
    evidence = passage(710, 1, "Very elderly adults increased muscle size through resistance training.")
    question = "Can older adults build muscle by lifting weights?"
    draft = {"answerable": True, "statements": [statement("Adults aged 75 and older built muscle.", evidence)]}

    def select(claim, excerpts):
        assert claim == question and excerpts == [evidence]
        return {"answerable": True, "statements": [statement(evidence["text"], evidence)]}

    checker = checker_with_scores(
        lambda source, claim: [0.97, 0.02, 0.01] if source == claim else [0.02, 0.01, 0.97],
    )
    graph = build_workflow(lambda *_: [evidence], lambda *_: draft, lambda: checker,
                           top_k=6, extra_search=False, select_evidence=select)
    result = graph.invoke({"claim": question})["report"]

    assert result["statements"] == [{"statement": evidence["text"], "citations": [evidence], "verbatim": True}]
    assert result["workflow"]["search_rounds"] == 1
    assert result["workflow"]["steps"] == ["retrieve", "draft", "verify", "select_evidence", "verify", "render"]
    assert [step["kind"] for step in result["workflow"]["attempts"]] == ["draft", "excerpt"]
    assert result["workflow"]["attempts"][0]["verification"]["statements_withheld"] == 1


def test_comparison_scope_check_rejects_a_supported_single_option_finding():
    plan = PubMedQuery(topic=["cycling"], comparator=["walking"], outcome=["blood pressure"])
    first = passage(720, 1, "Cycling reduced blood pressure.")
    direct = passage(721, 1, "Cycling and walking led to similar reductions in blood pressure.")
    checker = checker_with_scores(lambda *_: [0.99, 0.001, 0.009])
    graph = build_workflow(
        lambda *_: [first, direct],
        lambda *_: {"answerable": True, "statements": [statement(first["text"], first)]},
        lambda: checker, top_k=6, extra_search=False,
        select_evidence=lambda *_: {"answerable": True, "statements": [statement(direct["text"], direct)]},
        finding_filter=lambda item: _compares_both(item, plan),
    )

    result = graph.invoke({"claim": "Does cycling lower blood pressure more than walking?"})["report"]

    attempts = result["workflow"]["attempts"]
    assert attempts[0]["verification"]["verdicts"][0]["kept"] is True
    assert attempts[0]["scope_withheld"] == 1
    assert result["statements"][0]["statement"] == direct["text"]


@pytest.mark.parametrize("decision", ["answers", "different_scope", "unclear", "unavailable"])
def test_live_fallback_reviews_an_intact_quote_once_with_its_own_paper(monkeypatch, decision):
    monkeypatch.delenv("EVIDENCE_REVIEW_MODEL", raising=False)
    question = "Did cycling improve balance in people with knee pain?"
    quote = "In the cycling group, balance improved at week four, but not at week eight."
    hit = passage(712, 1, quote)
    paper = {"abstract": "We enrolled adults with knee pain. " + quote, "collective_authors": ["Trial team"]}
    scoped, reviewed = [], []

    class Search:
        index = {"records_sha256": "fixture"}

        def __init__(self, _):
            pass

        def search_multi(self, *args, **kwargs):
            return [hit]

    def draft(*args, **kwargs):
        assert kwargs["instructions"] != EXCERPT_REWRITE_INSTRUCTIONS
        return {"answerable": False, "statements": []}

    def review(payload, model, *args, **kwargs):
        assert model == workflow.DEFAULT_EVIDENCE_REVIEWER
        reviewed.append(payload)
        if decision == "unavailable":
            raise ReportError("review failed")
        return json.dumps({"decision": decision, "answered_gaps": []})

    def select(payload, *args, **kwargs):
        return json.dumps({"findings": [{"question_part": question, "sentence_id": 1}]})

    monkeypatch.setattr(workflow, "PassageSearch", Search)
    monkeypatch.setattr(workflow, "_ollama_draft", draft)
    monkeypatch.setattr(workflow, "_saved_records", lambda _: {"712": paper, "711": {"abstract": "Unrelated."}})
    monkeypatch.setattr("evidence_agent.report._ollama_json", select)
    monkeypatch.setattr("evidence_agent.plain_language._ollama_json", review)
    checker = checker_with_scores(lambda *_: pytest.fail("A direct quote should not become a paraphrase"))
    result = workflow.run_workflow(
        question, plain=True, fetch_pmc=True, get_checker=lambda: checker,
        finding_filter=lambda item: scoped.append(item["statement"]) is None,
    )
    assert scoped == [quote]
    assert result["workflow"]["review_model"] == workflow.DEFAULT_EVIDENCE_REVIEWER
    payload, = reviewed
    assert payload["quote"] == quote and payload["question"] == question
    assert payload["abstract"] == paper["abstract"] and payload["authors"] == paper["collective_authors"]
    item, = result["statements"]
    assert item["statement"] == quote and item["verbatim"]
    assert item.get("quote_for_question") == (question if decision == "answers" else None)
    assert result["workflow"]["quote_reviews"][0]["decision"] == decision


@pytest.mark.parametrize("supported", [True, False])
def test_excerpt_rewrite_must_pass_the_same_citation_verification(monkeypatch, supported):
    monkeypatch.setattr("evidence_agent.plain_language._ollama_json", lambda *_a, **_kw: '{"answer":""}')
    quote = "No statistically significant difference in blood pressure was observed."
    evidence = passage(721, 1, f"Blood pressure was the primary outcome. {quote}")
    plain = "The study found no clear difference in blood pressure."
    question = "Did the groups differ in blood pressure?"

    class TestSearch:
        index = {"records_sha256": "fixture"}

        def __init__(self, _):
            pass

        def search_multi(self, *_args, **_options):
            return [evidence]

        def get_paper_passages(self, pmid):
            return [evidence]

        def rank_sentences(self, _, sentences):
            return sentences

    def draft(_question, passages, _model, *, instructions, **_settings):
        if instructions == EXCERPT_REWRITE_INSTRUCTIONS:
            assert quote in passages[0]["text"]
            assert _settings["selected_results"] == [quote]
            return {"answerable": True, "statements": [statement(plain, evidence)]}
        return {"answerable": True, "statements": [statement("The treatment lowered blood pressure.", evidence)]}

    checker = checker_with_scores(
        lambda _source, text: [0.99, 0.001, 0.009] if supported and text == plain else [0.001, 0.001, 0.998],
    )
    monkeypatch.setattr(workflow, "PassageSearch", TestSearch)
    monkeypatch.setattr(workflow, "CitationVerifier", lambda: checker)
    monkeypatch.setattr(workflow, "_ollama_draft", draft)
    monkeypatch.setattr(workflow, "recover_plain_findings", lambda *_, **__: ([], {"checked": []}))
    monkeypatch.setattr(workflow, "_ollama_select_evidence", lambda *_args, **_options: {
        "answerable": True, "statements": [statement(quote, evidence)],
    })

    result = workflow.run_workflow(question, plain=True)

    assert result["statements"][0]["statement"] == (plain if supported else quote)
    assert result["statements"][0]["citations"][0]["text"] == evidence["text"]
    assert result["workflow"].get("rewrote_excerpt", False) is supported


def test_evidence_only_checks_the_words_against_the_cited_excerpt():
    evidence = passage(711, 1, "The groups showed no significant difference at follow-up.")
    wrong = {"answerable": True, "statements": [statement("The treatment significantly improved follow-up.", evidence)]}
    graph = build_workflow(lambda *_: [evidence], lambda *_: wrong, lambda: None,
                           top_k=6, extra_search=False, evidence_only=True)

    with pytest.raises(ReportError, match="absent from its cited excerpt"):
        graph.invoke({"claim": "Did the treatment improve outcomes?"})


def test_evidence_only_caps_context_at_the_benchmark_limit():
    graph = build_workflow(lambda *_: [], lambda *_: None, lambda: None,
                           top_k=10, extra_search=False, evidence_only=True)

    result = graph.invoke({"claim": "What did the studies find?"})["report"]

    assert result["workflow"]["passage_limit"] == 8
    assert result["workflow"]["search_rounds"] == 1


def test_empty_search_skips_drafting_and_verification():
    def unreachable(*args):
        raise AssertionError(f"A writer or verifier was called with no passages: {args}")

    graph = build_workflow(lambda *_: [], unreachable, unreachable, top_k=6, extra_search=True)
    report = graph.invoke({"claim": "This claim has no indexed evidence."})["report"]

    assert report["status"] == "insufficient_evidence"
    assert report["workflow"]["steps"] == ["retrieve", "render"]
    assert report["workflow"]["search_rounds"] == 1


def test_publication_type_comes_from_the_indexed_snapshot(tmp_path):
    hit = passage(601, 1, "The participants did not differ at follow-up.")
    record = {**hit, "abstract": hit["text"], "publication_types": ["Journal Article", "Randomized Controlled Trial"]}
    source = tmp_path / "records.jsonl"
    source.write_text(json.dumps(record) + "\n", encoding="utf-8")
    index = {"records_file": str(source), "records_sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
    report = {"statements": [{"statement": hit["text"], "citations": [hit]}]}

    annotated = _add_publication_types(report, index)

    assert annotated["statements"][0]["citations"] == [{**hit, "publication_types": record["publication_types"],
                                                       "study_type": "Randomized Controlled Trial"}]
    assert "study_type" not in hit
    source.write_text("", encoding="utf-8")
    assert _add_publication_types(report, index) == report


def test_verified_draft_is_not_overwritten_by_incidental_and():
    evidence = passage(801, 1, "Difficulty initiating sleep predicted future depression.")
    question = "In the research on sleep disorders and later depression, did having trouble falling asleep predict future depression?"
    draft = {"answerable": True, "statements": [statement("Having trouble falling asleep was linked with future depression.", evidence)]}

    def unexpected_select(*args):
        raise AssertionError("Should not invoke select_evidence when a single-part question is already verified.")

    checker = checker_with_scores(lambda *_: [0.96, 0.02, 0.02])
    graph = build_workflow(
        lambda *_: [evidence], lambda *_: draft, lambda: checker,
        top_k=6, extra_search=False, select_evidence=unexpected_select,
    )

    result = graph.invoke({"claim": question})["report"]

    assert result["workflow"]["steps"] == ["retrieve", "draft", "verify", "render"]
    assert result["statements"][0]["statement"] == "Having trouble falling asleep was linked with future depression."


@pytest.mark.parametrize("remaining_gaps", [[], ["longer follow-up"]])
def test_partial_draft_merges_recovered_verbatim_excerpt(remaining_gaps):
    graft_result = "Evolocumab did not reduce saphenous vein graft disease at 24 months."
    evidence = passage(901, 1, f"Evolocumab substantially lowered LDL cholesterol. {graft_result}")
    question = "After coronary bypass surgery, did evolocumab lower LDL cholesterol and reduce disease in the vein grafts over two years?"
    draft = {
        "answerable": True,
        "statements": [
            {**statement("Evolocumab lowered LDL cholesterol.", evidence), "question_parts": ["LDL cholesterol"]},
            {**statement("Evolocumab prevented vein graft disease.", evidence), "question_parts": ["graft disease"]},
        ],
        "unanswered_parts": ["Graft disease?", *remaining_gaps],
    }

    def select(*_):
        return {"answerable": True, "statements": [{
            **statement(graft_result, evidence), "question_parts": ["graft disease"],
        }]}

    def scores(premise, hypothesis):
        if "prevented" in hypothesis:
            return [0.02, 0.95, 0.03]
        return [0.96, 0.02, 0.02]

    checker = checker_with_scores(scores)
    graph = build_workflow(
        lambda *_: [evidence], lambda *_: draft, lambda: checker,
        top_k=6, extra_search=False, select_evidence=select,
    )

    result = graph.invoke({"claim": question})["report"]

    assert result["workflow"].get("merged_fallback") is True
    assert len(result["statements"]) == 2
    assert result["statements"][0]["statement"] == "Evolocumab lowered LDL cholesterol."
    assert result["statements"][1]["statement"] == graft_result
    assert result["statements"][1].get("verbatim") is True
    assert result.get("unanswered_parts", []) == remaining_gaps
    assert bool(result.get("partial")) == bool(remaining_gaps)



def test_duplicate_fallback_quotes_cannot_outvote_a_verified_answer():
    def finding(text, pid):
        return {"statement": text, "citations": [{"passage_id": pid}], "question_parts": ["endurance"]}

    retained = {"statements": [finding("Endurance improved.", "5:003")],
                "verification": {"statements_withheld": 1}}
    attempts = [
        {"kind": "draft", "checked": retained},
        {"kind": "excerpt", "checked": {"statements": [
            finding("Endurance was measured.", "1:003"), finding("Results are in Table 2.", "2:003"),
        ]}},
    ]
    assert workflow._select_best_attempt(attempts, evidence_only=False) == (0, retained, False)
    assert workflow._select_best_attempt(attempts, evidence_only=True)[0] == 1


@pytest.mark.parametrize(("multipart", "decision", "whole_question", "omit"), [
    (False, "answers", True, True),
    (True, "answers", True, False),
    (False, "population_unconfirmed", True, False),
    (False, "answers", False, False),
])
def test_reviewed_comparison_preferred_only_to_context_only_paraphrase(
    multipart, decision, whole_question, omit,
):
    question = "How do the two schedules compare?"
    quote = {"verbatim": True, "statement": "Scores were similar in both groups.",
             "quote_for_question": question if whole_question else "What were the scores?"}
    inferred = {"statement": "The morning group did better."}
    direct = {"statement": "Both groups had similar scores."}
    assisted = {"label": "INSUFFICIENT", "combined_paper_support": {"label": "SUPPORTED"}}
    report = {
        "claim": question, "statements": [inferred, direct, quote],
        "workflow": {
            "merged_fallback": True,
            "question_analysis": {"intent": "comparison", "is_multipart": multipart},
            "quote_reviews": [{"statement": quote["statement"], "decision": decision}],
        },
        "verification": {"verdicts": [
            {**inferred, "kept": True, "citations": [assisted]},
            {**direct, "kept": True, "citations": [assisted, {"label": "SUPPORTED"}]},
        ]},
    }
    result = workflow._prefer_reviewed_comparison(report)
    assert result["statements"] == ([direct, quote] if omit else report["statements"])
    assert result["workflow"].get("comparison_paraphrases_omitted", 0) == int(omit)
    assert result["verification"] == report["verification"]
