import pytest

from evidence_agent import conversation
from evidence_agent.question import analyze_question


@pytest.mark.parametrize("question", [
    "Is it safe to freeze it twice?",
    "Is it healthy to eat them every evening?",
    "Is it better to drink it cold?",
])
def test_missing_object_of_an_action_requires_context(question):
    assert conversation.resolve_question(question, []) is None


@pytest.mark.parametrize("question", [
    "Is it safe to freeze soup twice?",
    "Is it healthy to eat lentils every evening?",
    "Is it better to drink water cold?",
])
def test_explicit_object_of_an_action_can_start_a_conversation(question):
    assert conversation.resolve_question(question, []) == question


@pytest.mark.parametrize("outcome", ["balance", "for balance", "What about balance?"])
def test_outcome_reply_preserves_the_comparison_without_rewriting(monkeypatch, outcome):
    initial = "Does exercising at home work better than going to a class?"
    history = [{"question": initial, "report": {
        "status": "clarification_needed", "clarification_field": "outcome", "claim": initial,
    }}]
    monkeypatch.setattr(conversation, "_ollama_json", lambda *a, **kw: pytest.fail("unnecessary rewrite"))
    assert conversation.resolve_question(outcome, history) == initial[:-1] + " for balance?"
    standalone = "Can indoor exercise improve mood?"
    assert conversation.resolve_question(standalone, history) == standalone


@pytest.mark.parametrize("label", ["participants", "people", "patients", "individuals"])
def test_user_restriction_takes_precedence_over_later_trial_population(label):
    q = f"For {label} with hearing loss, in the trial in adults with insomnia, did sleep improve?"
    assert analyze_question(q).population == f"{label} with hearing loss"


@pytest.mark.parametrize("question", [
    "In the year-long mobility trial, about what fraction completed follow-up?",
    "In the campus survey, what were the rates for runners with injuries and those without injuries?",
    "In the mobility cohort, what was the recovery rate for walkers and for those who cycled?",
    "In the study of older adults and balance, did walking reduce falls?",
    "In the trial testing exercise after discharge, how many patients enrolled and how many of them finished?",
    "In the study examining sleep duration, was reaction time measured?",
    "In the cohort review of exercise, was balance better, and was the result for strength conclusive?",
    "In the SHINE-IT trial, what was the average change in sleep time?",
    "In the music trial, did scores change in students playing piano and in those using drums?",
])
def test_named_scope_with_complete_question_can_start_a_new_topic(question, monkeypatch):
    monkeypatch.setattr(conversation, "_ollama_json", lambda *a, **kw: pytest.fail("Unneeded rewrite"))
    assert conversation.resolve_question(question, []) == question
    assert conversation.resolve_question(question, [{"question": "Can music help people sleep?"}]) == question


@pytest.mark.parametrize("question", [
    "In that study, did walking improve balance?", "In the study, what fraction completed follow-up?",
    "In the music class, did those improve?",
    "For older adults, did it help?", "In the same trial, did they improve?", "In those patients, did walking help?",
    "In the trial, how many participants enrolled and how many of them finished?",
    "In the study comparing exercise and rest, how many of them finished?",
    "In the study of it, did mood improve?",
])
def test_unnamed_scope_still_needs_context(question):
    assert conversation.resolve_question(question, []) is None


@pytest.mark.parametrize("question", [
    "In the trial combining spelling with reading, did speed improve?",
    "In the trial adding a second tutor to lessons, how many enrolled?",
    "In the training study, which score improved and by how much did it change?",
])
def test_named_combination_or_local_subject_can_start_a_conversation(question):
    assert conversation.resolve_question(question, []) == question


@pytest.mark.parametrize("question", [
    "In the trial, which score improved and by how much did it change?",
    "In the study combining those treatments, did the symptoms improve?",
    "In children, did it help and by how much did it change?",
])
def test_combination_still_needs_explicit_referents(question):
    assert conversation.resolve_question(question, []) is None
