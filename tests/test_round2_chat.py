import json
from pathlib import Path
from unittest.mock import patch

import pytest

from evidence_agent import conversation, plain_language
from evidence_agent.verifier import CitationVerifier


ROUTES = [json.loads(s) for s in Path(__file__).with_name("fixtures").joinpath("scoped_routes_round2.jsonl").read_text().splitlines()]


@pytest.mark.parametrize("case", ROUTES, ids=[r["id"] for r in ROUTES])
def test_named_questions_and_unresolved_references(case):
    assert conversation.resolve_question(case["question"], []) == (case["question"] if case["search"] else None)


@pytest.mark.parametrize(("quote", "question", "blocked"), [
    ("Moreover, walking improved balance.", "Did walking improve balance?", False),
    ("Balance and sleep and strength improved.", "What happened to balance and sleep?", True),
    ("Day-time and night-time pain improved.", "Did day-time and night-time pain improve?", False),
    ("Radiographic and symptomatic arthritis were associated with weight.", "How were arthritis and weight related?", False),
    ("A reduction in pain and diabetes was observed.", "Was pain reduced?", True),
])
def test_quote_list_boundaries(quote, question, blocked):
    assert plain_language._has_unresolved_list(quote, question) is blocked


def test_a_caveat_following_a_semicolon_stays_with_the_finding():
    quote = "Walking improved balance; the adjusted analysis found no effect."
    assert plain_language._quote_for_gap(quote, quote, ["Did balance improve?"]) is None


def test_substitution_must_be_an_exact_first_clause_of_the_cited_sentence():
    checker = CitationVerifier.__new__(CitationVerifier)
    parent = "Walking improved balance; music improved sleep."
    citation = {"text": parent, "pmid": "10", "passage_id": "10:1"}
    item = {"verbatim": True, "statement": "Walking improved balance", "quote_sentence": parent, "citations": [citation]}
    kept, [row] = checker._check_statements([item])
    assert kept and row["citations"][0]["reason"] == "verbatim_clause_match"
    assert not checker._check_statements([{**item, "statement": "Walking improved sleep"}])[0]
    assert not checker._check_statements([{**item, "quote_sentence": "Walking improved balance; nobody fell."}])[0]
