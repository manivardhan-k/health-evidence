from pathlib import Path
import json
from types import SimpleNamespace

import pytest

from streamlit.testing.v1 import AppTest

from evidence_agent.safety import _display_text
from evidence_agent import plain_language


def test_display_partition_and_reviewed_source_fields():
    human_text = "In older adults, a walking program improved balance."
    animal_text = "A treadmill group had better balance in mice."
    quote = "Balance scores were higher in the walking group."
    human = {"pmid": "41", "passage_id": "41:001", "title": "Adult walking study",
             "text": f"{human_text} {quote}", "study_type": "Randomized trial", "publication_date": "2021"}
    rodent = {"pmid": "42", "passage_id": "42:001", "title": "Mouse study", "text": animal_text}
    mixed = "The study groups showed improved balance."
    items = [{"statement": human_text, "citations": [human]},
             {"statement": quote, "citations": [human], "verbatim": True},
             {"statement": mixed, "citations": [human, rodent]},
             {"statement": animal_text, "citations": [rodent]}]
    reports = [{"claim": "Does walking improve balance in older adults?", "status": "draft", "statements": items},
               {"claim": "Does walking improve balance?", "status": "draft", "statements": [items[-1]]}]
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py")
    app.session_state["chat_history"] = [{"question": r["claim"], "report": r} for r in reports]
    app.run()
    assert not app.exception
    first, implicit = app.chat_message[1], app.chat_message[3]
    main = " ".join(n.value for n in first.children.values() if n.type == "markdown")
    assert human_text in main
    assert all(text not in main for text in (quote, animal_text, mixed))
    assert animal_text not in " ".join(n.value for n in implicit.children.values() if n.type == "markdown")
    sources = " ".join(n.value for n in [*first.expander[0].markdown, *first.expander[0].caption])
    reviewed = list(_display_text(reports[0]))
    for field in (human["title"], human["text"], rodent["title"], animal_text, human["study_type"], mixed):
        assert field in sources and field in reviewed
    # The publication year is visible metadata outside the current list of reviewed fields.
    assert human["publication_date"] in sources
    assert quote in reviewed


@pytest.mark.parametrize("review", ["answers", "different_scope", "unclear", "invalid JSON"])
def test_only_an_exact_quote_reviewed_for_this_question_reaches_main(monkeypatch, review):
    question = "Did walking improve balance in the trial of adults with knee arthritis?"
    text = "Balance improved in the walking group."
    citation = {"passage_id": "51:001", "pmid": "51", "title": "Walking in adults with knee arthritis",
                "text": text}
    report = {"claim": question, "status": "draft", "statements": [
        {"statement": text, "verbatim": True, "citations": [citation]},
        {"statement": "A different result.", "verbatim": True, "citations": [citation]},
    ]}
    seen = []

    def classify(payload, *args, **kwargs):
        seen.append(payload)
        return json.dumps({"decision": review, "answered_gaps": []}) if review != "invalid JSON" else "?"

    monkeypatch.setattr(plain_language, "_ollama_json", classify)
    checked = plain_language.review_answer_quotes(report, question, "local")
    assert len(seen) == 1 and seen[0]["question"] == question and seen[0]["paper_title"] == citation["title"]
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py")
    app.session_state["chat_history"] = [{"question": question, "report": checked}]
    app.run()
    assert not app.exception
    answer = app.chat_message[1]
    main = " ".join(n.value for n in answer.children.values() if n.type == "markdown")
    if review == "answers":
        assert text in main and "Study quote" in main and "https://pubmed.ncbi.nlm.nih.gov/51/" in main
    else:
        assert text not in main
    assert "A different result" not in main
    assert text in _display_text(checked)


def test_live_quote_cannot_borrow_missing_study_context_or_use_an_altered_result(monkeypatch):
    question = "How did balance change?"
    citation = {"passage_id": "11:001", "pmid": "11", "title": "Walking", "text": "Balance improved."}
    items = [{"statement": text, "verbatim": True, "citations": [citation]}
             for text in (citation["text"], "Balance deteriorated.")]
    monkeypatch.setattr(plain_language, "_ollama_json", lambda *a, **kw: pytest.fail("Ineligible quote"))
    checked = plain_language.review_answer_quotes(
        {"statements": items}, question, "local", live_records={"12": {"abstract": citation["text"]}},
    )
    assert checked["statements"] == items
    assert [v["decision"] for v in checked["workflow"]["quote_reviews"]] == ["context_unavailable"]


def test_quote_review_only_resolves_the_gap_it_explicitly_answered(monkeypatch):
    text = "The study found no difference in balance."
    question = "Did walking improve balance and sleep?"
    citation = {"pmid": "51", "passage_id": "51:001", "title": "Walking study in adults", "text": text}
    report = {"claim": question, "status": "draft", "partial": True, "unanswered_parts": ["Balance?", "Sleep?"],
              "statements": [{"verbatim": True, "statement": text, "citations": [citation]}]}
    monkeypatch.setattr(plain_language, "_ollama_json", lambda *_args, **_kwargs:
                        json.dumps({"decision": "answers", "answered_gaps": [1]}))
    result = plain_language.review_answer_quotes(report, question, "local")
    assert result["unanswered_parts"] == ["Sleep?"] and result["partial"]


def test_missing_population_or_multiple_independent_results_stay_in_sources(monkeypatch):
    question = "In older adults with knee arthritis and hypertension, did walking improve balance?"
    unrelated = {"pmid": "52", "title": "Walking in healthy volunteers", "passage_id": "52:001",
                 "text": "Walking improved balance."}
    mixed = {"pmid": "53", "title": "Walking in older adults with knee arthritis and hypertension",
             "passage_id": "53:001", "text": "Balance improved; arm stretching also improved shoulder mobility."}
    report = {"claim": question, "status": "draft",
              "statements": [{"verbatim": True, "statement": c["text"], "citations": [c]} for c in (unrelated, mixed)]}
    monkeypatch.setattr(plain_language, "_ollama_json", lambda *_args, **_kwargs:
                        json.dumps({"decision": "answers", "answered_gaps": []}))
    def score(pairs, *, use_windows):
        premise, hypothesis = pairs[0]
        assert use_windows and "knee arthritis and hypertension" in hypothesis
        return [{"label": "SUPPORTED" if "knee arthritis" in premise else "INSUFFICIENT", "score": 0.99}]

    checked = plain_language.review_answer_quotes(report, question, "local",
                                                  get_checker=lambda: SimpleNamespace(score_pairs=score))
    assert not any(item.get("quote_for_question") for item in checked["statements"])


@pytest.mark.parametrize(("question", "quote", "visible"), [
    ("Did stretching improve balance and sleep?", "Balance, sleep and shoulder mobility improved.", False),
    ("Did walking change fitness and sleep?", "Walking improved activity levels and sleep.", False),
    ("Did walking improve balance and sleep?", "Walking improved balance and sleep.", True),
    ("Did the cohort report more falls?", "The cohort reported more falls (15 at home and 3 at work).", True),
])
def test_an_enumeration_requires_the_named_outcomes_even_if_the_model_approves(monkeypatch, question, quote, visible):
    citation = {"pmid": "61", "passage_id": "61:001", "title": "Adult mobility study", "text": quote}
    report = {"claim": question, "status": "draft",
              "statements": [{"verbatim": True, "statement": quote, "citations": [citation]}]}
    monkeypatch.setattr(plain_language, "_ollama_json", lambda *_args, **_kwargs:
                        json.dumps({"decision": "answers", "answered_gaps": []}))
    item, = plain_language.review_answer_quotes(report, question, "local")["statements"]
    assert bool(item.get("quote_for_question")) is visible
