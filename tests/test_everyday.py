"""Contracts for general questions. Use invented records, never evaluation answers."""

import json
from types import SimpleNamespace

import pytest

from evidence_agent import everyday, live_pubmed
from evidence_agent.report import ReportError, main_findings


def paper(pmid, text="The group completed the task sooner.", **extra):
    return {"title": "Session timing and task duration in adults", "pmid": pmid,
            "pubmed_url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
            "abstract": text, **extra}


def snapshot(ids, query="base"):
    return {"query": query, "fetched_at": 100, "requested_limit": 10,
            "selected_pmids": ids, "records": [paper(p) for p in ids],
            "search_result_count": len(ids)}


def test_focus_keeps_leading_results_deduplicates_and_accounts_for_real_searches():
    primary = snapshot(["1", "2", "3", "4", "5", "6"])
    primary["searches"] = [{"query": "first"}, {"query": "supplement"}]
    result = live_pubmed._add_focused_papers(
        primary, [snapshot(["8", "9"], "specific"), snapshot(["8", "10"], "variants")], 6,
    )
    assert result["selected_pmids"] == ["1", "2", "3", "8", "4", "9"]
    assert [r["pmid"] for r in result["records"]] == result["selected_pmids"]
    assert [s["query"] for s in result["searches"]] == ["first", "supplement", "specific", "variants"]
    assert result["search_result_count"] == 9
    assert len(primary["selected_pmids"]) == 6


def test_focused_terms_are_generated_and_validated(monkeypatch):
    response = {"exposure": ["music"], "endpoint": ["attention"], "detail": ["mornings"]}
    monkeypatch.setattr(live_pubmed, "_ollama_json", lambda *a, **kw: json.dumps(response))
    original = live_pubmed.PubMedQuery(topic=["songs"], outcome=["focus"])
    (exact, variant), title = live_pubmed._focused_queries("Is this a general question?", "local", original)
    assert "mornings[all]" in exact and '"morning*"[tiab]' in variant
    assert '"song*"[ti]' in title and '"music*"[ti]' in title
    assert '"attention*"[ti]' in title and "morning" not in title
    assert "[tiab]" not in title
    response["detail"] = ["morning OR unrelated"]
    with pytest.raises(ReportError):
        live_pubmed._focused_queries("Another question?", "local", original)


def test_title_hits_respect_total_budget_and_preserve_original_order_and_searches():
    source = snapshot(["a", "b", "c", "d", "e", "f"])
    source["searches"] = [{"query": "first"}, {"query": "second"}]
    extra = snapshot(["c", "x", "b", "y"], "title")
    result = live_pubmed._merge_title_hits(source, extra, 6)
    assert result["selected_pmids"] == ["a", "b", "c", "d", "x", "y"]
    assert [r["pmid"] for r in result["records"]] == result["selected_pmids"]
    assert [q["query"] for q in result["searches"]] == ["first", "second", "title"]
    assert result["search_result_count"] == 8
    assert len(source["records"]) == 6
    assert live_pubmed._merge_title_hits(source, extra, 1)["selected_pmids"] == ["a"]
    assert live_pubmed._merge_title_hits(source, snapshot(["c"]), 6)["selected_pmids"] == source["selected_pmids"]


def test_title_group_only_uses_word_tokens_and_safe_wildcards():
    title = live_pubmed._title_group(["reading habits", "reading habits", "IQ"])
    assert title.count('"reading*"[ti]') == 1 and '"habit*"[ti]' in title
    assert '"iq"[ti]' in title and '"iq*"' not in title
    assert live_pubmed._title_group(["---"]) == ""


def test_comparison_title_allows_the_measure_in_the_abstract():
    plan = live_pubmed.PubMedQuery(topic=["group lessons"], comparator=["private lessons"],
                                   outcome=["skill retention"])
    focus = live_pubmed.SearchConcepts(exposure=["training"], endpoint=["performance"], detail=[])
    query = live_pubmed._title_search(plan, focus)
    # Both routes still require the exposure in the title. Only the additional
    # route can look outside the title for the outcome.
    topic = live_pubmed._title_group(plan.topic + focus.exposure)
    outcome = live_pubmed._title_group(plan.outcome + focus.endpoint)
    other = live_pubmed._title_group(["private"])
    assert query == f"{topic} AND ({outcome} OR ({other} AND {outcome.replace('[ti]', '[tiab]')}))"
    assert '"skill*"[tiab] AND "retention*"[tiab]' in query
    assert '"lesson*"[tiab]' not in query


def test_repeated_comparator_words_cannot_relax_the_title_search():
    focus = live_pubmed.SearchConcepts(exposure=["training"], endpoint=["retention"], detail=[])
    plain = live_pubmed.PubMedQuery(topic=["group lessons"])
    original = live_pubmed._title_search(plain, focus)
    for words in (["lessons"], ["Training"], ["---"], ["group lessons", "training"]):
        repeated = plain.model_copy(update={"comparator": words})
        assert live_pubmed._title_search(repeated, focus) == original
    assert "[tiab]" not in original


def test_comparison_search_is_stable_across_alias_order_and_duplicates():
    focus = live_pubmed.SearchConcepts(exposure=["classes"], endpoint=["recall"], detail=[])
    plan = live_pubmed.PubMedQuery(topic=["classes"], comparator=["solo practice", "individual practice"])
    repeated = plan.model_copy(update={"comparator": ["individual practice", "Solo practice", "practice"]})
    query = live_pubmed._title_search(plan, focus)
    assert query == live_pubmed._title_search(repeated, focus)
    assert query.count('"practice*"[ti]') == 1
    assert query.count('"recall*"[tiab]') == 1


def test_nested_searches_count_distinct_retrieved_ids_even_after_trimming():
    base = live_pubmed._pool_snapshots(snapshot(["1", "2"]), [snapshot(["2", "3", "4", "5"])], 4)
    focused = live_pubmed._add_focused_papers(base, [snapshot(["4", "6", "7"])], 4)
    merged = live_pubmed._merge_title_hits(focused, snapshot(["1", "5", "8", "9"]), 4)
    assert [s["search_result_count"] for s in (base, focused, merged)] == [5, 7, 9]
    assert merged["selected_pmids"] == ["1", "2", "5", "8"]
    assert [s["count"] for s in merged["searches"]] == [2, 4, 3, 4]
    assert len(merged["records"]) == 4


def test_rank_combines_title_setup_and_results_without_detaching_papers(monkeypatch):
    seen = []
    def score(pairs, **options):
        seen.append(pairs)
        return [9, 0] if len(seen) == 1 else [0, 1]
    monkeypatch.setattr(everyday, "_ranker", lambda: SimpleNamespace(predict=score))
    papers = [paper("11"), paper("22", "Setup" + " x" * 500 + "Conclusion")]
    assert everyday.rank_papers("Prompt", papers) == papers[::-1]
    assert len(seen) == 3
    assert all(q == "Prompt" for pairs in seen for q, _ in pairs)
    assert "Setup" in seen[1][1][1] and "Conclusion" in seen[2][1][1]


def test_shortlist_keeps_close_matches_and_prioritizes_design_only_among_nearby_hits():
    records = [paper(str(i)) for i in range(1, 23)]
    for position, kind in [(1, "Randomized Controlled Trial"), (8, "Controlled Clinical Trial"),
                           (14, "Systematic Review"), (17, "Meta-Analysis"), (21, "Systematic Review")]:
        records[position - 1]["publication_types"] = [kind]
    shortlist = everyday._shortlist(records)
    assert [r["pmid"] for r in shortlist] == ["1", "2", "3", "14", "17", "8", "4", "5", "6", "7"]
    assert everyday._shortlist(records[:2]) == records[:2]
    assert records[7] is shortlist[5]


def responder(monkeypatch, *, selected=1, backup=0, decision="supported",
              answer="The group finished sooner in one study.", context="In volunteers."):
    calls = []
    verdicts = iter(decision) if isinstance(decision, list) else None

    def ask(payload, model, instructions, schema, **options):
        calls.append(payload)
        if "papers" in payload:
            for key in ("paper", "backup"):
                assert schema["properties"][key]["enum"] == list(range(len(payload["papers"]) + 1))
            return json.dumps({"match": "private comparison", "paper": selected, "backup": backup})
        if "answer" not in payload:
            return json.dumps({"result": "private result", "context": context,
                               "bottom_line": "The time difference was unclear." if "draft" in payload else answer})
        return json.dumps({"risk": "shorter duration", "evidence": "private critique",
                           "verdict": next(verdicts) if verdicts else decision})
    monkeypatch.setattr(everyday, "_ollama_json", ask)
    return calls


def test_cites_only_selected_source_and_reviews_omitted_middle(monkeypatch):
    selected = paper("21", "In this trial. " * 130 + "Important qualifier. " + "Actual result. " * 165)
    monkeypatch.setattr(everyday, "rank_papers", lambda q, records: records)
    calls = responder(monkeypatch, selected=2)
    result = everyday.answer("Did the task take less time?", [paper("12"), selected], "local")
    assert len(calls) == 3
    assert "Important qualifier" not in calls[0]["papers"][1]["abstract"]
    assert set(calls[1]) == {"paper", "question"}
    assert calls[1]["paper"]["abstract"] == selected["abstract"]
    assert calls[2]["paper"] == calls[1]["paper"]
    assert calls[2]["question"] == calls[1]["question"] == "Did the task take less time?"
    assert calls[2]["answer"] == main_findings(result)[0]["statement"]
    assert set(calls[2]) == {"paper", "answer", "question"}
    assert "private result" not in json.dumps(calls[2])
    assert "private" not in json.dumps(result)
    citations = main_findings(result)[0]["citations"]
    assert len(citations) >= 2 and {c["pmid"] for c in citations} == {"21"}
    assert " ".join(c["text"] for c in citations) == selected["abstract"].strip()
    assert all(c["text"] in selected["abstract"] for c in citations)
    assert all(len(json.dumps(c["text"], ensure_ascii=False).encode()) + 2 <= 3000 for c in citations)


@pytest.mark.parametrize("choice", [0, 2, -1])
def test_no_paper_or_invented_index_means_no_citation(monkeypatch, choice):
    calls = responder(monkeypatch, selected=choice)
    assert not everyday.answer("Question?", [paper("1")], "local")["statements"]
    assert len(calls) == 1


@pytest.mark.parametrize("decision", ["unsupported", "unsafe", "different_question"])
def test_rejected_answer_is_never_displayed(monkeypatch, decision):
    responder(monkeypatch, decision=decision)
    report = everyday.answer("Question?", [paper("1")], "local")
    assert not report["statements"]
    assert report["workflow"]["decision"] == decision
    assert "finished sooner" not in json.dumps(report)


def test_topic_hint_requires_overlap_with_both_question_and_public_answer():
    source = paper("27", "The group practiced a daily routine.")
    source["title"] = "Activity in adults"
    topic = ("Evening routine", "sessions", "timing", "daily", "activity")
    assert everyday._copied_terms(
        topic, "Do evening sessions affect daily activity and focus?",
        "Evening timing and daily activity helped with focus.", source,
    ) == ["evening"]


def test_topic_hint_allows_synonyms_without_extra_calls(monkeypatch):
    calls = responder(monkeypatch, answer="Children completed the task sooner.")
    result = everyday.answer("Did children finish sooner?", [paper("17", "Minors finished sooner.")],
                             "local", topic=("children",))
    assert result["statements"] and len(calls) == 3
    assert calls[2]["copied_terms"] == ["children"]
    assert "copied_terms" not in json.dumps(result)


def test_recheck_uses_only_terms_remaining_in_the_correction(monkeypatch):
    calls = responder(monkeypatch, decision=["unsupported", "supported"], answer="Night classes saved time.")
    result = everyday.answer("Did night classes save time?", [paper("27")], "local", topic=("night classes",))
    assert len(calls) == 5
    assert calls[2]["copied_terms"] == ["classes", "night"]
    assert "copied_terms" not in calls[4]
    assert "Night classes" not in result["statements"][0]["statement"]


def test_unsupported_verdict_format_fails_closed(monkeypatch):
    responder(monkeypatch, decision="limited")
    with pytest.raises(ReportError):
        everyday.answer("Question?", [paper("1")], "local")


def test_faithful_but_off_topic_result_cannot_pass(monkeypatch):
    responder(monkeypatch, decision="different_question")
    report = everyday.answer("Did the group make fewer errors?", [paper("1")], "local")
    assert not report["statements"]
    assert report["workflow"]["decision"] == "different_question"


def test_alternate_is_read_independently_and_cannot_inherit_a_citation(monkeypatch):
    monkeypatch.setattr(everyday, "rank_papers", lambda q, records: records)
    calls = responder(monkeypatch, backup=2, decision=["different_question", "supported"])
    report = everyday.answer("Does it take less time?", [paper("11", "Different test."), paper("12")], "local")
    assert len(calls) == 5 and "Different test" not in json.dumps(calls[3:])
    assert [a["pmid"] for a in report["workflow"]["attempts"]] == ["11", "12"]
    assert [c["pmid"] for c in report["statements"][0]["citations"]] == ["12"]


@pytest.mark.parametrize("last", ["supported", "unsupported", "unsafe"])
def test_correction_is_checked_again_without_draft_or_critique(monkeypatch, last):
    monkeypatch.setattr(everyday, "rank_papers", lambda q, records: records)
    calls = responder(monkeypatch, decision=["unsupported", last])
    report = everyday.answer("What changed?", [paper("11"), paper("12")], "local")
    assert len(calls) == 5
    assert calls[3]["draft"] == calls[2]["answer"]
    assert calls[3]["concern"] == "private critique"
    assert calls[2]["paper"] == calls[4]["paper"]
    assert set(calls[4]) == {"question", "paper", "answer"}
    assert "unclear" in calls[4]["answer"]
    assert "private" not in json.dumps(report) and "finished sooner" not in json.dumps(report)
    assert bool(report["statements"]) == (last == "supported")


def test_rejected_correction_can_only_be_replaced_by_a_new_verified_reading(monkeypatch):
    monkeypatch.setattr(everyday, "rank_papers", lambda q, records: records)
    calls = responder(monkeypatch, backup=2, decision=["unsupported", "unsupported", "supported"])
    report = everyday.answer("What changed?", [paper("11", "First study"), paper("12", "Second study")], "local")
    assert len(calls) == 7
    assert set(calls[5]) == {"paper", "question"}
    assert calls[5]["paper"] == calls[6]["paper"]
    assert "First study" not in json.dumps(calls[5:]) and "private" not in json.dumps(calls[5:])
    assert [a["decision"] for a in report["workflow"]["attempts"]] == ["unsupported", "supported"]
    assert [c["pmid"] for c in report["statements"][0]["citations"]] == ["12"]
    assert "private" not in json.dumps(report)


def test_unsafe_result_is_terminal_even_with_alternate(monkeypatch):
    monkeypatch.setattr(everyday, "rank_papers", lambda q, records: records)
    calls = responder(monkeypatch, backup=2, decision="unsafe")
    result = everyday.answer("What changed?", [paper("11"), paper("12")], "local")
    assert len(calls) == 3 and not result["statements"]


def test_self_contained_sentence_still_requires_review(monkeypatch):
    answer = "In one study, adults finished the task sooner after practice."
    calls = responder(monkeypatch, answer=answer, context="  ")
    result = everyday.answer("Did practice save time?", [paper("14", answer)], "local")
    assert calls[2]["answer"] == answer
    assert main_findings(result)[0]["statement"] == answer
    assert main_findings(result)[0]["citations"][0]["pmid"] == "14"


def test_empty_context_never_bypasses_reviewer(monkeypatch):
    calls = responder(monkeypatch, context="", decision="different_question")
    result = everyday.answer("Which group made fewer errors?", [paper("14")], "local")
    assert len(calls) == 3 and not result["statements"]
    assert result["workflow"]["decision"] == "different_question"


def test_context_alone_is_not_an_answer(monkeypatch):
    calls = responder(monkeypatch, answer="  ")
    result = everyday.answer("Which group was faster?", [paper("14")], "local")
    assert len(calls) == 2 and not result["statements"]
    assert result["workflow"]["decision"] == "no_match"


def test_warm_planner_does_not_share_question_or_answer(monkeypatch):
    calls = []

    def ask(payload, model, instructions, schema, **options):
        calls.append((payload, options["keep_alive"]))
        return json.dumps({"topic": [payload["question"].split()[0]]})

    monkeypatch.setattr(live_pubmed, "_ollama_json", ask)
    for subject in ("Running", "Writing"):
        question = subject + " and attention?"
        plan = live_pubmed.plan_search(question, "local")
        assert calls[-1] == ({"question": question}, 60)
        assert plan.topic == [subject]
    assert len(calls) == 2


@pytest.mark.parametrize("answer", ["  ", "x" * 651])
def test_no_usable_finding_never_displays_selector_or_reasoning(monkeypatch, answer):
    calls = responder(monkeypatch, answer=answer)
    report = everyday.answer("What changed?", [paper("1")], "local")
    assert len(calls) == 2
    assert not report["statements"] and report["workflow"]["decision"] == "no_match"


def test_abstention_when_selected_abstract_wont_fit(monkeypatch):
    calls = responder(monkeypatch)
    report = everyday.answer("What changed?", [paper("1", "ø" * 6500)], "local")
    assert len(calls) == 1 and not report["statements"]
    assert report["workflow"]["decision"] == "too_long"


def test_truncated_model_output_cannot_pass(monkeypatch):
    def truncated(*args, usage, **options):
        usage["done_reason"] = "length"
        return "{}"
    monkeypatch.setattr(everyday, "_ollama_json", truncated)
    with pytest.raises(ReportError):
        everyday.answer("Question?", [paper("1")], "local")


def test_general_reader_excludes_retracted_and_animal_evidence(monkeypatch):
    data = snapshot(["1", "2", "3", "4"])
    data["records"][0]["is_retracted"] = True
    data["records"][1]["mesh_terms"] = ["Animals", "Humans"]
    data["records"][2].update(title="Activity in rats", mesh_terms=["Animals"])
    calls = responder(monkeypatch)
    report = live_pubmed.report_from_snapshot("Is activity helpful?", data, 10, evidence_only=False,
                                             human_question=True, everyday_model="local")
    assert report["workflow"]["ranked_pmids"] == ["4"]
    assert len(calls[0]["papers"]) == 1
    assert report["live_pubmed"]["excluded_retracted_papers"] == 1


def test_missing_secondary_search_preserves_primary_and_age_limits(monkeypatch):
    seen = []
    records = []
    monkeypatch.setattr(live_pubmed, "plan_search", lambda *a: live_pubmed.PubMedQuery(topic=["running"]))
    monkeypatch.setattr(live_pubmed, "_focused_queries", lambda *a: (['"activity"[tiab]'], ''))
    def fetch(query, n, *, fresh_records):
        records.append(fresh_records)
        seen.append(query)
        if len(seen) > 1:
            raise live_pubmed.PubMedError("unavailable")
        return snapshot(["1"], query), True
    monkeypatch.setattr(live_pubmed, "fetch_snapshot", fetch)
    responder(monkeypatch)
    report = live_pubmed.run_live_workflow("Can running improve attention in children?", 1,
                                           evidence_only=False, everyday=True)
    assert len(seen) == 2 and all(live_pubmed.CHILD_SEARCH in q for q in seen)
    assert records[0] is records[1]
    assert report["live_pubmed"]["failed_queries"] == seen[1:]
    assert report["workflow"]["selected_pmid"] == "1"


@pytest.mark.parametrize("message", [
    "Can taking it at night affect sleep?",
    "Would moving them to the afternoon help?",
    "Does changing it reduce discomfort?",
    "Can doing this change the result?",
    "Is practicing that useful for beginners?",
    "Is it safer to take that again?",
])
def test_unresolved_object_requires_context(message):
    from evidence_agent.conversation import resolve_question

    assert resolve_question(message, []) is None


@pytest.mark.parametrize("message", [
    "Would moving exercise to the afternoon help sleep?",
    "Does stretching make it easier to move?",
    "Can eating more slowly improve digestion?",
    "Is it harder to focus after a night shift?",
    "Is it safe to exercise after a meal?",
])
def test_explicit_gerund_or_impersonal_it_is_searchable(message):
    from evidence_agent.conversation import resolve_question

    assert resolve_question(message, []) == message


def test_plan_search_strips_generic_population_context(monkeypatch):
    response = {"topic": ["stretching"], "outcome": ["mobility"], "context": ["adults", "people", "runners"]}
    monkeypatch.setattr(live_pubmed, "_ollama_json", lambda *a, **kw: json.dumps(response))
    plan = live_pubmed.plan_search("Does stretching improve mobility in adult runners?", "local")
    assert plan.context == ["runners"]
