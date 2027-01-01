import pytest

from evidence_agent.verifier import CitationVerifier


@pytest.fixture
def checker():
    model = CitationVerifier.__new__(CitationVerifier)
    model.predict_probabilities = lambda pairs: [[.99, .005, .005] for _ in pairs]
    return model


def check(model, passage, claim, title="Exercise and balance"):
    citation = {"text": passage, "title": title, "pmid": "1", "passage_id": "1:001"}
    kept, [row] = model._check_statements([{"statement": claim, "citations": [citation]}])
    return bool(kept), row["citations"][0]


def test_other_outcomes_and_the_title_cannot_supply_a_pairwise_result(checker):
    omnibus = "No difference in potassium excretion was found among the three groups."
    sodium = "Urinary sodium excretion was lower with exercise than with usual care."
    claim = "There was no difference in potassium excretion with exercise compared with usual care."
    kept, verdict = check(checker, f"{sodium} {omnibus}", claim, title=claim)
    assert not kept and verdict["reason"] == "scope_mismatch"
    assert "combined_paper_support" not in verdict
    assert check(checker, f"{sodium} {omnibus}", sodium)[0]
    assert check(checker, omnibus, omnibus)[0]
    assert check(checker, f"{claim} {omnibus}", claim)[0]


@pytest.mark.parametrize("source", [
    "Balance did not differ between groups.", "Balance did not differ across the two groups.",
    "Balance did not differ among both arms.",
])
def test_two_groups_with_a_named_comparator_still_reach_the_model(checker, source):
    assert check(checker, source, "Balance was similar with walking compared with usual care.")[0]


def test_scope_warning_does_not_change_support(checker):
    source = "Stress scores decreased from baseline to day 28 with exercise versus placebo."
    kept, verdict = check(checker, source, "Stress scores were lower with exercise than placebo at day 28.")
    assert kept and verdict["scope_warnings"] == ["change_vs_level"]
    assert "scope_warnings" not in check(checker, source, source)[1]


def test_individually_supported_second_citation_survives(checker):
    claim = "There was no difference in balance with exercise compared with usual care."
    citations = [{"text": text, "pmid": str(i), "passage_id": str(i), "title": claim}
                 for i, text in enumerate(["No difference in balance was found among the three groups.", claim])]
    kept, [row] = checker._check_statements([{"statement": claim, "citations": citations}])
    assert row["citations"][0]["reason"] == "scope_mismatch"
    assert kept[0]["citations"] == citations[1:]
