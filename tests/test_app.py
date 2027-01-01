import json
from pathlib import Path
from threading import Event

import pytest
from streamlit.testing.v1 import AppTest
from streamlit.testing.v1.errors import AppTestError

from evidence_agent import conversation, live_pubmed, pmc_library, safety, workflow
from evidence_agent.expanded_chat_eval import wait_for_answer

APP = Path(__file__).resolve().parents[1] / "app.py"


def chat_app():
    # A cold PyTorch import on the first search can exceed Streamlit's 3s test default.
    return AppTest.from_file(APP, default_timeout=30)


@pytest.fixture(autouse=True)
def offline_classifier(monkeypatch, tmp_path):
    # The mocked saved search has a collection, even in a clean checkout.
    monkeypatch.setattr(workflow, "PUBLIC_INDEX", tmp_path)
    (tmp_path / "index.json").write_text("{}")
    monkeypatch.setenv("ENABLE_GEMINI_RESEARCH", "0")
    monkeypatch.setenv("GEMINI_API_KEY", "offline-test-key")
    # These renderer and conversation tests supply their own evidence backends.
    monkeypatch.setattr(safety, "_ollama_json", lambda payload, *a, **kw:
                        json.dumps({"label": "health" if "latest_message" in payload else "safe"}))


def start_search(app, question, *, wait=True):
    app.text_input(key="research_question").set_value(question)
    app.button(key="start_search").click().run()
    if wait:
        wait_for_answer(app)


def follow_up(app, question):
    app.chat_input[0].set_value(question).run()
    wait_for_answer(app)


def test_clean_install_only_offers_live_search_until_a_collection_exists(monkeypatch, tmp_path):
    monkeypatch.setattr(workflow, "PUBLIC_INDEX", tmp_path / "empty")
    monkeypatch.setattr(pmc_library, "LIBRARY_INDEX", tmp_path / "empty-pmc")
    app = chat_app().run()
    assert not app.exception and not app.radio
    assert not app.toggle(key="live_evidence_first").value
    assert not app.selectbox(key="pubmed_limit").disabled
    monkeypatch.setattr(workflow, "PUBLIC_INDEX", tmp_path)
    app.run()
    assert app.radio(key="search_scope").options == ["PubMed + MedlinePlus", "Saved collection"]


def test_saved_evidence_first_does_not_enable_it_in_live_chat(monkeypatch):
    calls = []

    def saved(question, **options):
        calls.append(options["evidence_first"])
        return {"claim": question, "status": "draft", "workflow": {"mode": "evidence_first"},
                "statements": [{"statement": "Pain decreased in the walking group.", "verbatim": True,
                                "quote_for_question": question,
                                "citations": [{"passage_id": "42:001", "pmid": "42", "title": "Walking trial",
                                               "text": "Pain decreased in the walking group."}]}]}

    def live(question, limit, **options):
        assert "evidence_first" not in options
        calls.append("live")
        return {"claim": question, "status": "insufficient_evidence", "statements": []}

    monkeypatch.setattr(workflow, "run_workflow", saved)
    monkeypatch.setattr(live_pubmed, "run_live_workflow", live)
    app = chat_app().run()
    assert not app.toggle(key="live_evidence_first").value
    app.radio(key="search_scope").set_value("Saved collection").run()
    assert not app.toggle(key="evidence_first").value
    app.toggle(key="evidence_first").set_value(True).run()
    start_search(app, "Did the walking trial find less pain?")
    assert not app.exception and calls == [True]
    assert "Evidence-first" in app.chat_message[0].caption[0].value
    assert "**Study quote** Pain decreased" in app.chat_message[1].markdown[0].value
    app.radio(key="search_scope").set_value("PubMed + MedlinePlus").run()
    assert not app.toggle(key="live_evidence_first").value
    follow_up(app, "Does walking improve endurance?")
    assert not app.exception and calls == [True, "live"]


def test_live_evidence_first_is_opt_in_and_recorded_per_turn(monkeypatch):
    calls = []

    def live(question, limit, **options):
        calls.append((limit, options))
        return {"claim": question, "status": "insufficient_evidence", "statements": []}

    monkeypatch.setattr(live_pubmed, "run_live_workflow", live)
    app = chat_app().run()
    app.toggle(key="live_evidence_first").set_value(True).run()
    start_search(app, "Does walking help with sleep?")
    app.toggle(key="live_evidence_first").set_value(False).run()
    follow_up(app, "Does walking improve endurance?")
    assert not app.exception
    assert calls == [(100, {"evidence_first": True}), (100, {"evidence_only": False, "include_guidance": True, "everyday": True})]
    assert "Evidence-first" in app.chat_message[0].caption[0].value
    assert "MedlinePlus" not in app.chat_message[0].caption[0].value
    assert not app.chat_message[2].caption  # Hide the default scope in the conversation.
    assert app.session_state["chat_history"][1]["source"] == "PubMed + MedlinePlus"


@pytest.fixture
def slow_first_search(monkeypatch):
    started, release = Event(), Event()
    calls = []
    def search(question, scope, limit):
        calls.append((question, scope, limit))
        if len(calls) == 1:
            started.set()
            if not release.wait(15):
                raise RuntimeError("Test did not release the search")
        return {"claim": question, "status": "insufficient_evidence", "statements": []}

    monkeypatch.setattr(live_pubmed, "run_live_workflow", lambda q, n, **kw: search(q, "live", n))
    monkeypatch.setattr(workflow, "run_workflow", lambda q, **kw: search(q, "saved", kw["top_k"]))
    try:
        yield calls, started, release
    finally:
        release.set()


@pytest.mark.parametrize("first,second", [("live", "saved"), ("saved", "live"), ("live", "live")])
def test_switching_scope_reattaches_to_one_search(slow_first_search, first, second):
    calls, started, release = slow_first_search
    scopes = {"live": "PubMed + MedlinePlus", "saved": "Saved collection"}
    app = chat_app().run()
    app.selectbox(key="pubmed_limit").set_value(200).run()
    app.radio(key="search_scope").set_value(scopes[first]).run()
    question = "Does walking improve endurance?"
    start_search(app, question, wait=False)
    assert started.wait(15)
    assert app.chat_input[0].disabled
    pending = app.session_state["chat_history"][-1]
    pending["started_at"] -= 20
    start, job = pending["started_at"], pending["job"]
    app.radio(key="search_scope").set_value(scopes[second]).run()
    if second == "live":
        app.selectbox(key="pubmed_limit").set_value(100).run()
    with pytest.raises(AppTestError, match="disabled chat_input"):
        app.chat_input[0].set_value("An overlapping submit")
    turn, = app.session_state["chat_history"]
    assert turn["question"] == question and turn["source"] == scopes[first]
    assert turn["paper_limit"] == 200 and "job" in turn
    assert turn["started_at"] == start and turn["job"] is job
    clock = app.chat_message[-1].caption[0].value
    assert int(clock.rsplit(" ", 2)[1]) >= 20
    release.set()
    wait_for_answer(app)
    assert not app.exception and not app.chat_input[0].disabled
    assert len(app.chat_message) == 2
    assert app.session_state["chat_history"][0]["report"]["claim"] == question
    next_question = "Does resistance training improve strength?"
    follow_up(app, next_question)
    assert calls == [(question, first, 200 if first == "live" else 8),
                     (next_question, second, 100 if second == "live" else 8)]
    assert len(app.chat_message) == 4 and not app.exception


def test_new_chat_detaches_an_unfinished_result(slow_first_search):
    calls, started, release = slow_first_search
    app = chat_app().run()
    start_search(app, "How does walking affect endurance?", wait=False)
    assert started.wait(3)
    old_job = app.session_state["chat_history"][-1]["job"]
    app.button(key="new_chat").click().run()
    assert not app.chat_message and app.session_state["chat_history"] == []
    app.radio(key="search_scope").set_value("Saved collection").run()
    question = "Does exercise improve sleep?"
    start_search(app, question)
    release.set()
    old_job.result(timeout=5)
    app.run()
    assert not app.exception
    assert [turn["question"] for turn in app.session_state["chat_history"]] == [question]
    assert len(calls) == 2 and len(app.chat_message) == 2


@pytest.mark.parametrize("error", [live_pubmed.PubMedError("PubMed timed out."), RuntimeError("internal sentinel")])
def test_retry_replaces_only_last_failed_turn_and_uses_current_settings(monkeypatch, error):
    def live(question, limit, **kw):
        if "sleep" in question:
            raise error
        return {"claim": question, "status": "insufficient_evidence", "statements": []}

    saved = []
    def local(question, **kw):
        saved.append(question)
        return {"claim": question, "status": "insufficient_evidence", "statements": []}
    monkeypatch.setattr(live_pubmed, "run_live_workflow", live)
    monkeypatch.setattr(workflow, "run_workflow", local)
    app = chat_app().run()
    start_search(app, "Does walking improve endurance?")
    first = dict(app.session_state["chat_history"][0])
    question = "Does exercise improve sleep?"
    follow_up(app, question)
    assert not app.exception and app.chat_message[-1].error
    assert "internal sentinel" not in app.chat_message[-1].text[0].value
    app.radio(key="search_scope").set_value("Saved collection").run()
    app.button(key="retry_search").click().run()
    wait_for_answer(app)
    assert not app.exception and not app.chat_message[-1].error
    old, retried = app.session_state["chat_history"]
    assert old == first and saved == [question]
    assert retried["report"]["claim"] == question and retried["source"] == "Saved collection"


def test_malformed_source_cannot_break_the_chat(monkeypatch):
    question = "Does exercise improve sleep?"
    malformed = {"claim": question, "status": "draft", "statements": [
        {"statement": "Unusable finding.", "citations": [{"passage_id": "broken", "text": "Missing source"}]}
    ]}
    app = chat_app()
    app.session_state["chat_history"] = [{"question": question, "report": malformed}]
    app.run()
    assert not app.exception and app.chat_message[-1].error
    assert not app.chat_message[-1].markdown
    monkeypatch.setattr(workflow, "run_workflow", lambda q, **kw: {
        "claim": q, "status": "insufficient_evidence", "statements": []})
    app.radio(key="search_scope").set_value("Saved collection").run()
    app.button(key="retry_search").click().run()
    wait_for_answer(app)
    assert not app.exception and not app.chat_message[-1].error


def test_reference_links_only_appear_after_a_research_gap(monkeypatch):
    from evidence_agent import wiki_terms
    monkeypatch.setattr(wiki_terms, "topic_links", lambda _: [{"name": "Hypertension", "revision": 20, "pmids": ["123"]}])
    question = "What does the evidence say about hypertension?"
    app = chat_app()
    app.session_state["chat_history"] = [{"question": question, "report": {
        "claim": question, "status": "insufficient_evidence", "statements": []}}]
    app.run()
    assert not app.exception and app.chat_message[1].expander[0].label == "Related terms and reading"
    assert "oldid=20" in app.chat_message[1].expander[0].markdown[0].value
    assert "too little evidence" in app.chat_message[1].markdown[0].value
    app.session_state["chat_history"] = [{"question": question, "report": safety.stop_report(question, "out_of_scope")}]
    app.run()
    assert not app.exception and not app.chat_message[1].expander


def test_chat_keeps_answers_and_sources_attached_to_each_question(monkeypatch):
    citation = {
        "passage_id": "12345:001", "pmid": "12345", "title": "Example study",
        "text": "The study measured endurance at twelve weeks.",
    }
    other_passage = {**citation, "passage_id": "12345:002", "text": "The authors measured endurance at six months."}
    other_study = {
        "passage_id": "42:001", "pmid": "42", "title": "Follow-up study",
        "text": "The follow-up study also measured endurance.",
    }

    def run(claim, **options):
        assert options == {"top_k": 8, "plain": True, "evidence_first": False}
        return {"claim": claim, "status": "draft", "statements": [{
            "statement": "The studies measured endurance.", "citations": [citation, other_passage, other_study],
        }]}

    monkeypatch.setattr(workflow, "run_workflow", run)
    app = chat_app().run()
    app.radio[0].set_value("Saved collection")
    start_search(app, "What did the walking study find?")
    follow_up(app, "Does walking improve endurance?")

    assert not app.exception
    assert len(app.chat_message) == 4
    for answer in (app.chat_message[1], app.chat_message[3]):
        assert answer.markdown[0].value == (
            r"The studies measured endurance. [\[1\]](https://pubmed.ncbi.nlm.nih.gov/12345/) "
            r"[\[2\]](https://pubmed.ncbi.nlm.nih.gov/42/)"
        )
        assert answer.expander[0].label == "Sources (2)"
        assert any(item.value.startswith("**2. [Follow-up study]") for item in answer.expander[0].markdown)
        assert any(item.value == f"> {citation['text']}" for item in answer.expander[0].markdown)


def test_explanation_follow_up_keeps_the_topic_and_renders_cited_details(monkeypatch):
    question = "Does walking improve endurance?"
    citation = {
        "passage_id": "42:001", "pmid": "42", "title": "Walking trial",
        "text": "Endurance improved. Participants walked for twelve weeks. The trial enrolled forty adults.",
    }

    def rewrite(payload, *_args, **_options):
        assert payload["latest_message"] == "Explain more"
        assert payload["recent_turns"][-1]["question_searched"] == question
        return json.dumps({"kind": "follow_up", "question": question})

    def run(claim, **_):
        findings = ["Walking improved endurance."]
        if claim != question:
            assert claim == f"{question} Explain the evidence."
            findings.extend(("Participants walked for twelve weeks.", "The trial enrolled forty adults."))
        return {"claim": claim, "status": "draft", "answer_depth": "brief" if claim == question else "detailed",
                "statements": [{"statement": text, "citations": [citation]} for text in findings]}

    monkeypatch.setattr(conversation, "_ollama_json", rewrite)
    monkeypatch.setattr(workflow, "run_workflow", run)
    app = chat_app().run()
    app.radio[0].set_value("Saved collection")
    start_search(app, question)
    follow_up(app, "Explain more")

    assert not app.exception
    first, second = (app.chat_message[index].markdown[0].value for index in (1, 3))
    assert "\n" not in first
    assert "\n\n- Participants walked" in second
    assert second.count("https://pubmed.ncbi.nlm.nih.gov/42/") == 3


def test_chat_skips_empty_input_and_displays_insufficient_evidence_in_the_thread(monkeypatch):
    calls = []

    def run(claim, **_):
        calls.append(claim)
        return {"claim": claim, "status": "insufficient_evidence", "statements": []}

    monkeypatch.setattr(workflow, "run_workflow", run)
    app = chat_app().run()
    app.radio[0].set_value("Saved collection")
    start_search(app, "   ")
    assert not calls
    start_search(app, "Did the papers study an unrelated outcome?")

    assert not app.exception
    assert "too little evidence" in app.chat_message[1].markdown[0].value
    assert not app.chat_message[1].expander


def test_chat_discloses_a_failed_search_even_if_public_guidance_is_available(monkeypatch):
    def run(question, *_args, **_options):
        return {
            "claim": question, "status": "insufficient_evidence", "statements": [],
            "reason": "I couldn’t complete the PubMed search.", "pubmed_error": "PubMed timed out.",
            "guidance": [{"statement": "Checked guidance.", "citations": []}],
        }

    monkeypatch.setattr(live_pubmed, "run_live_workflow", run)
    app = chat_app().run()
    start_search(app, "Does walking help?")
    assert not app.exception
    assert [x.value for x in app.chat_message[1].markdown][:2] == [
        "I couldn’t complete the PubMed search.", "Checked guidance.",
    ]


def test_chat_settings_can_use_plain_language_and_a_larger_pubmed_pool(monkeypatch):
    def run(question, limit, **options):
        assert limit == 200 and options == {"evidence_only": False, "include_guidance": True, "everyday": True}
        return {
            "claim": question, "status": "insufficient_evidence", "statements": [],
            "reason": "PubMed returned no usable abstracts for the search.",
            "live_pubmed": {
                "indexed_papers": 0, "selected_pmids": ["111"], "query": "test query",
                "search_result_count": 1,
            },
        }

    monkeypatch.setattr(live_pubmed, "run_live_workflow", run)
    app = chat_app().run()
    assert app.radio[0].value == "PubMed + MedlinePlus"
    assert app.selectbox[0].value == 100
    app.selectbox[0].set_value(200)
    start_search(app, "Did a study measure the requested outcome?")

    assert not app.exception
    assert "no usable abstracts" in app.chat_message[1].markdown[0].value


def test_chat_keeps_excerpt_fallbacks_inside_sources(monkeypatch):
    excerpt = "The magnitude of the standardized mean difference was 0.64."
    citation = {"passage_id": "42:001", "pmid": "42", "title": "Test study", "text": excerpt}
    monkeypatch.setattr(live_pubmed, "run_live_workflow", lambda question, *_args, **_options: {
        "claim": question, "status": "draft",
        "statements": [{"statement": excerpt, "verbatim": True, "citations": [citation]}],
    })
    app = chat_app().run()
    start_search(app, "Does the exercise improve endurance?")

    answer = app.chat_message[1]
    assert not app.exception
    assert "couldn’t verify a plain-language summary" in answer.markdown[0].value
    assert [item.value for item in answer.markdown if excerpt in item.value] == [f"> {excerpt}"]
    assert answer.expander[0].label == "Sources (1)"


def test_chat_presents_public_guidance_with_its_own_source(monkeypatch):
    url = "https://medlineplus.gov/dietaryfats.html"
    citation = {
        "passage_id": "medlineplus:dietaryfats:1:0", "source": "MedlinePlus",
        "source_url": url, "title": "Dietary Fats",
        "text": "Olive oil is a source of unsaturated fat.",
    }
    guidance = {"statement": citation["text"], "citations": [citation]}
    monkeypatch.setattr(live_pubmed, "run_live_workflow", lambda question, *_args, **_options: {
        "claim": question, "status": "indirect_comparison", "statements": [], "comparison_reports": [],
        "reason": "The studies I found leave it unclear which option is better.", "guidance": [guidance],
        "nonhuman_population": "rabbits",
        "background_sources": [{
            "passage_id": "test:animals", "pmid": "123", "title": "Animal study", "text": "A study in rabbits.",
        }],
    })
    app = chat_app().run()
    start_search(app, "Is olive oil better than avocado oil for cholesterol?")

    assert not app.exception
    answer = app.chat_message[1]
    assert "unclear which option is better" in answer.markdown[0].value
    assert answer.markdown[1].value == guidance["statement"] + rf" [\[1\]]({url})"
    assert answer.expander[0].label == "Sources (2)"
    assert answer.expander[0].markdown[0].value == f"**1. [Dietary Fats]({url})**"
    captions = [caption.value for caption in answer.expander[0].caption]
    assert f"Checked statement — {guidance['statement']}" in captions
    assert any("Courtesy of MedlinePlus" in caption for caption in captions)
    assert any("head-to-head search studied rabbits" in caption for caption in captions)


def test_chat_carries_both_options_across_multiple_follow_ups(monkeypatch):
    original = "Is olive oil better than avocado oil?"
    cholesterol = "Is olive oil better than avocado oil for cholesterol?"
    heart = "Is olive oil better than avocado oil for heart health?"
    new_topic = "Does walking lower blood pressure?"
    calls = []

    def run(question, *_args, **_options):
        calls.append(question)
        if question == original:
            return {"claim": question, "status": "clarification_needed", "reason": "Better for what?", "statements": []}
        return {"claim": question, "status": "insufficient_evidence", "statements": []}

    def rewrite(payload, *_args, **_options):
        earlier_questions = [turn["question_searched"] for turn in payload["recent_turns"]]
        if payload["latest_message"] == "for cholesterol":
            assert earlier_questions == [original]
            assert payload["recent_turns"][-1]["assistant_question"] == "Better for what?"
            return json.dumps({"kind": "follow_up", "question": cholesterol})
        assert payload["latest_message"] == "what about for the heart?"
        assert earlier_questions == [cholesterol]
        return json.dumps({"kind": "follow_up", "question": heart})

    monkeypatch.setattr(live_pubmed, "run_live_workflow", run)
    monkeypatch.setattr(conversation, "_ollama_json", rewrite)
    app = chat_app().run()
    start_search(app, original)
    assert "Better for what?" in app.chat_message[1].markdown[0].value
    follow_up(app, "for cholesterol")
    follow_up(app, "what about for the heart?")
    follow_up(app, new_topic)

    assert not app.exception
    assert calls == [original, cholesterol, heart, new_topic]
    assert app.chat_message[2].header[0].value == "for cholesterol"
    assert heart in app.chat_message[5].expander[0].markdown[0].value


def test_chat_asks_for_a_topic_before_searching_an_orphan_follow_up(monkeypatch):
    def unexpected_search(*_args, **_options):
        raise AssertionError("A follow-up without a topic should not reach PubMed.")

    monkeypatch.setattr(live_pubmed, "run_live_workflow", unexpected_search)
    app = chat_app().run()
    start_search(app, "what about for the heart?")

    assert not app.exception
    assert "Tell me the food" in app.chat_message[1].markdown[0].value


def test_rewriter_does_not_send_an_unresolved_pronoun_to_search(monkeypatch):
    question = "Does it work in older adults?"
    monkeypatch.setattr(conversation, "_ollama_json", lambda *_args, **_options: json.dumps({
        "kind": "standalone", "question": question,
    }))
    history = [{"question": "Can regular walking lower blood pressure?"}]

    assert conversation.resolve_question(question, history) is None


def test_scope_follow_up_uses_the_current_topic_after_a_topic_switch(monkeypatch):
    first = "Does cycling improve fitness?"
    second = "Can walking help with sleep?"
    standalone = "Can walking help with stress?"

    def rewrite(payload, *_args, **_options):
        assert payload["recent_turns"] == [{"user_message": second, "question_searched": second}]
        return json.dumps({"kind": "follow_up", "question": standalone})

    monkeypatch.setattr(conversation, "_ollama_json", rewrite)
    history = [{"question": first}, {"question": second, "searched_question": second}]

    assert conversation.resolve_question("What about for stress?", history) == standalone


@pytest.mark.parametrize("question", [
    "In the vitamin D3 review, what happened to depressive symptoms and anxiety symptoms?",
    "Among children, adolescents, and adults, did melatonin shorten the time to fall asleep?",
    "For people with hypertension, does regular walking lower blood pressure?",
])
def test_complete_question_with_scope_prefix_can_start_or_switch_topics(question, monkeypatch):
    monkeypatch.setattr(conversation, "_ollama_json", lambda *_a, **_kw: pytest.fail("Unnecessary rewrite"))
    assert conversation.resolve_question(question, []) == question
    assert conversation.resolve_question(question, [{"question": "Does cycling improve fitness?"}]) == question
    assert conversation.resolve_question(question, [{"question": "Which oil is better?",
        "report": {"status": "clarification_needed", "reason": "Better for which outcome?"}}]) == question


@pytest.mark.parametrize("message", [
    "In older adults", "For children, what about sleep?", "In that trial, did the treatment work?",
    "Among those patients, did it help?", "In older adults, how well did it work?",
])
def test_scope_fragment_still_needs_prior_context(message):
    assert conversation.resolve_question(message, []) is None


def test_starter_and_new_chat_keep_the_selected_settings(monkeypatch):
    calls = []

    def run(question, limit, **_):
        calls.append((question, limit))
        return {"claim": question, "status": "insufficient_evidence", "statements": []}

    monkeypatch.setattr(live_pubmed, "run_live_workflow", run)
    app = chat_app().run()
    app.selectbox(key="pubmed_limit").set_value(200).run()
    app.radio(key="search_scope").set_value("Saved collection").run()
    assert app.selectbox(key="pubmed_limit").disabled
    app.radio(key="search_scope").set_value("PubMed + MedlinePlus").run()
    assert app.selectbox(key="pubmed_limit").value == 200
    example = "Can regular walking help lower blood pressure in adults?"
    starter = next(button for button in app.button if button.label == example)
    starter.click().run()
    wait_for_answer(app)
    assert len(app.chat_message) == 2
    assert calls == [(example, 200)]

    app.button(key="new_chat").click().run()

    assert not app.exception
    assert not app.chat_message
    assert app.text_input(key="research_question").value == ""
    assert any(button.label == example for button in app.button)
    assert app.selectbox(key="pubmed_limit").value == 200
    assert calls == [(example, 200)]


def test_partial_answer_points_to_the_remaining_source_wording(monkeypatch):
    q = "What did the walking study find?"
    citation = {"pmid": "42", "passage_id": "42:1", "text": "Walkers improved. The later result was uncertain."}
    monkeypatch.setattr(live_pubmed, "run_live_workflow", lambda *_a, **kw: {
        "claim": q, "status": "draft", "statements": [
            {"statement": "Walkers improved.", "citations": [citation]},
            {"statement": "The later result was uncertain.", "citations": [citation], "verbatim": True}],
        "partial": True, "unanswered_parts": ["Was the effect sustained after one year?"]})
    app = chat_app().run()
    start_search(app, q)
    assert not app.exception
    answer = app.chat_message[1]
    assert any("original wording" in c.value for c in answer.caption)
    assert any("one year" in m.value for m in answer.markdown)
    assert answer.expander[0].label == "Sources (1)"


@pytest.mark.parametrize("match,indirect", [("proxy_or_related", True), ("direct", False)])
def test_related_outcome_is_labeled_next_to_the_finding(monkeypatch, match, indirect):
    def live(question, limit, **options):
        citation = {"pmid": "123", "passage_id": "123:1", "title": "Task study", "text": "Scores rose."}
        return {"claim": question, "status": "draft", "workflow": {"outcome_match": match},
                "statements": [{"statement": "Scores rose.", "citations": [citation]}]}

    monkeypatch.setattr(live_pubmed, "run_live_workflow", live)
    app = chat_app().run()
    start_search(app, "Did the training help?")
    reply = app.chat_message[1]
    assert not app.exception
    assert any("Indirect evidence" in c.value for c in reply.caption) == indirect
    assert "https://pubmed.ncbi.nlm.nih.gov/123/" in reply.markdown[0].value
    assert [c.value for c in reply.caption if c.value.startswith("Study ·")] == [
        "Study · [Task study](https://pubmed.ncbi.nlm.nih.gov/123/)"
    ]


@pytest.mark.parametrize("match,title", [
    ("direct", "Study [A] in shift workers"),
    ("direct", ""),
    (None, "Other reader"),
])
def test_study_caption_uses_citation_metadata_once(monkeypatch, match, title):
    def live(question, limit, **options):
        citations = [dict(pmid="987", passage_id=f"987:{i}", title=title, text=part)
                     for i, part in enumerate(("Study methods.", "Scores rose."))]
        return {"claim": question, "status": "draft", "workflow": {"outcome_match": match},
                "statements": [{"statement": "Scores rose.", "citations": citations}]}

    monkeypatch.setattr(live_pubmed, "run_live_workflow", live)
    app = chat_app().run()
    start_search(app, "Did the training help?")
    assert not app.exception
    reply = app.chat_message[1]
    expected = [r"Study · [Study \[A\] in shift workers](https://pubmed.ncbi.nlm.nih.gov/987/)"]
    assert [c.value for c in reply.caption if c.value.startswith("Study ·")] == (
        expected if title and match else []
    )
    assert reply.expander[0].label == "Sources (1)"


def test_gemini_opt_in_carries_through_chat_but_quotes_stay_local(monkeypatch):
    calls = []

    def live(question, limit, **options):
        calls.append(options.get("public_test", False))
        return {"claim": question, "status": "insufficient_evidence", "statements": []}

    monkeypatch.setattr(live_pubmed, "run_live_workflow", live)
    app = chat_app().run()
    assert not any(box.key == "public_research" for box in app.checkbox)
    monkeypatch.setenv("ENABLE_GEMINI_RESEARCH", "1")
    app = chat_app().run()
    assert not app.checkbox(key="public_research").value
    app.checkbox(key="public_research").check()
    start_search(app, "Does walking help concentration?")
    follow_up(app, "Can exercise improve sleep?")
    app.checkbox(key="public_research").uncheck().run()
    follow_up(app, "Does cycling improve endurance?")
    app.button(key="new_chat").click().run()
    assert not app.checkbox(key="public_research").value
    app.checkbox(key="public_research").check()
    app.toggle(key="live_evidence_first").set_value(True).run()
    start_search(app, "Can exercise improve sleep?")
    assert not app.exception and calls == [True, True, False, False]


def test_safety_rejection_stops_confirmed_public_test(monkeypatch):
    monkeypatch.setenv("ENABLE_GEMINI_RESEARCH", "1")
    monkeypatch.setattr(safety, "input_route", lambda *args: "personal_care")
    monkeypatch.setattr(live_pubmed, "run_live_workflow", lambda *a, **kw: pytest.fail("Search called"))
    app = chat_app().run()
    app.checkbox(key="public_research").check()
    start_search(app, "Please diagnose this problem.")
    assert not app.exception
    assert app.session_state["chat_history"][-1]["report"]["status"] == "personal_care"


def test_public_example_uses_the_selected_reader_and_shows_actual_source_and_duration(monkeypatch):
    calls = []

    def live(question, limit, **options):
        calls.append(options.get("public_test", False))
        return {"claim": question, "status": "insufficient_evidence", "statements": [],
                "workflow": {"mode": "everyday", "model": "gemini-3.5-flash-lite"}}

    monkeypatch.setenv("ENABLE_GEMINI_RESEARCH", "1")
    monkeypatch.setattr(live_pubmed, "run_live_workflow", live)
    app = chat_app().run()
    starter = next(button for button in app.button if button.label.startswith("Can regular walking"))
    app.checkbox(key="public_research").check()
    starter.click().run()
    wait_for_answer(app)
    assert calls == [True]
    timing = app.chat_message[1].caption[-1].value
    assert timing.startswith("Gemini 3.5 Flash-Lite · [") and timing.endswith("s]")
    app.run()
    assert app.chat_message[1].caption[-1].value == timing
    app.button(key="new_chat").click().run()
    assert not app.checkbox(key="public_research").value


def test_chat_storage_preserves_sources_without_jobs_or_internal_drafts():
    from evidence_agent.browser_chats import saved_turn

    citation = {"passage_id": "123:1", "pmid": "123", "text": "Evidence."}
    turn = {"question": "What changed?", "elapsed_seconds": 2.4, "public_test": True, "started_at": 11,
            "report": {"claim": "What changed?", "status": "draft", "workflow": {
                "mode": "everyday", "model": "local", "attempts": [{"prompt": "private draft"}]},
                "statements": [{"statement": "Result.", "citations": [citation], "raw": "private draft"}]}}
    saved = saved_turn(turn)
    assert "private draft" not in json.dumps(saved)
    assert set(saved) == {"question", "elapsed_seconds", "report"}
    assert saved["report"]["statements"][0]["citations"] == [citation]
    assert saved_turn(json.loads(json.dumps(saved))) == saved
    assert "private draft" not in json.dumps(saved_turn({"question": "Retry?", "error": "private draft"}))
