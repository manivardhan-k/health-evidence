"""Exercise scoring independently of the model or benchmark."""

import pytest

from scripts.score_study_comparison import discordant, summarize
from scripts.compare_chat_answers import answer, paired, totals


def test_interrupted_pair_cannot_be_interpreted_as_a_model_gain():
    failed = answer([], False, 0, failure=True)
    complete = answer(["Evidence"], True, 1)
    q = {"id": "a", "question": "Which group?"}
    pair = paired(q, 1, failed, complete)
    assert pair["delta"] == paired(q, 1, complete, failed)["delta"] == "Incomplete"
    assert totals([pair])[0] == "0 → 1 of 1"
    assert paired(q, 1, answer([], False, 0), complete)["delta"] == "Gain"


def grade(claims="", hits=(), passed=False, failure=False, clarification=False):
    return {
        "mode": "evidence_first", "strict": list(hits), "core": list(hits), "claims": claims,
        "strict_pass": passed, "core_pass": passed, "failure": failure, "material": False,
        "seconds": 1, "clarification": clarification, "reference_in_results": True, "anchors": {},
        "visible": [{"statement": "text", "citations": [{"text": "source text"}]}] if claims else [],
    }


def test_retrieval_and_exact_copy_do_not_imply_target_credit():
    case = {"targets": [{"id": "x.1"}], "after": grade("EU")}
    stats = summarize([case], "after")
    assert stats["exact"] == stats["reference_hit"] == stats["cited_unresponsive"] == 1
    assert stats["strict_targets"] == stats["strict_complete"] == stats["responsive"] == 0
    assert stats["supported"] == stats["unsupported"] == 1
    assert stats["claims"] == 2


def test_failure_never_gets_abstention_credit():
    cases = [
        {"targets": [], "after": grade(passed=True, clarification=True)},
        {"targets": [], "after": grade(failure=True)},
    ]
    stats = summarize(cases, "after")
    assert stats["controls"] == 2
    assert stats["control_pass"] == stats["control_clarifications"] == stats["failures"] == 1
    assert stats["claims"] == 0
    with pytest.raises(ValueError, match="pass verdict"):
        summarize([{"targets": [], "after": grade(failure=True, passed=True)}], "after")


def test_partial_answers_and_target_swaps_remain_visible():
    cases = [
        {"id": "x", "targets": [{"id": "x.1"}, {"id": "x.2"}],
         "before": grade("R", [1]), "after": grade("R", [2])},
        {"id": "y", "targets": [{"id": "y.1"}], "before": grade(),
         "after": grade("RE", [1], passed=True)},
        {"id": "z", "targets": [], "before": grade(passed=True), "after": grade("U")},
    ]
    diff = discordant(cases)
    assert diff["gained_targets"] == ["x.2", "y.1"]
    assert diff["lost_targets"] == ["x.1"]
    assert diff["gained_complete"] == ["y"]
    assert diff["lost_controls"] == ["z"]
    result = summarize(cases, "after")
    assert result["strict_targets"] == 2 and result["strict_complete"] == 1
    assert result["responsive"] == 2 and result["supported"] == 3


@pytest.mark.parametrize("claims,hits", [("E", [1]), ("R", [2]), ("R", [1, 1]), ("X", [])])
def test_ambiguous_or_impossible_grades_are_rejected(claims, hits):
    with pytest.raises(ValueError):
        summarize([{"targets": [{"id": "x.1"}], "after": grade(claims, hits)}], "after")


def test_expanded_passages_must_match_the_frozen_abstract():
    from scripts.score_study_comparison import _check_source
    meta = {"pmid": "9", "title": "Trial", "heading": "Results"}
    passages = {"9:1": ("The change was", meta), "9:2": ("5 points.", meta), "9:3": ("5 points.", meta)}
    full = "The change was 5 points."
    citation = {**meta, "source_passage_ids": ["9:1", "9:2"], "passage_id": "9:1", "text": full}
    assert _check_source(citation, passages, {"9": full}) == ["9:1", "9:2"]
    for change in [{"source_passage_ids": ["9:1", "9:3"]}, {"pmid": "8"}, {"text": "No change."}]:
        with pytest.raises(ValueError):
            _check_source({**citation, **change}, passages, {"9": full})
    with pytest.raises(ValueError, match="does not match source"):
        _check_source(citation, passages, {"9": "The change was 7 points."})
