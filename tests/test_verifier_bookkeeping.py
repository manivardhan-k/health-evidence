import pytest

from evidence_agent.verifier import CitationVerifier


def citation(pid, text):
    return {"pmid": pid.split(":")[0], "passage_id": pid, "title": "Balance in adults", "text": text}


def fake_checker(labels):
    checker = CitationVerifier.__new__(CitationVerifier)
    batches = []

    def score(pairs, *, use_windows):
        assert use_windows
        batches.append(list(pairs))
        return [{"label": labels[pair], "score": 0.9} for pair in pairs]

    checker.score_pairs = score
    return checker, batches


@pytest.mark.parametrize("last_label", ["INSUFFICIENT", "CONTRADICTED"])
def test_joint_support_requires_no_individual_contradiction(last_label):
    a = citation("42:001", "Participants were allocated to walking or usual care.")
    b = citation("42:002", "Balance improved in the first group.")
    claim = "Walking improved balance in adults."
    combined = f"{a['title']}. {a['text']} {b['text']}"
    checker, batches = fake_checker({(a["text"], claim): "INSUFFICIENT", (b["text"], claim): last_label,
                                     (combined, claim): "SUPPORTED"})
    kept, [check] = checker._check_statements([{"statement": claim, "citations": [a, b]}])
    if last_label == "CONTRADICTED":
        assert not kept and len(batches) == 1
        assert not any("combined_paper_support" in c for c in check["citations"])
    else:
        assert batches[1] == [(combined, claim)]
        assert kept[0]["citations"] == [a, b]
        assert all(c["label"] == "INSUFFICIENT" and c["combined_paper_support"] == 0.9
                   for c in check["citations"])


def test_mixed_quote_paths_preserve_verdict_order_and_distinguish_exact_wording():
    mouse = citation("51:001", "Exercise improved balance in mice.")
    edited = citation("52:001", "Sleep onset latency improved.")
    walking = citation("53:001", "Walking increased endurance.")
    supported = {"statement": "Endurance increased with walking.", "citations": [walking]}
    wrong = {"statement": "Endurance decreased with walking.", "citations": [walking]}
    exact = {"verbatim": True, "statement": mouse["text"], "citations": [mouse]}
    copy_edit = {"edited_from_quote": edited["text"], "statement": "The time it took to fall asleep improved.",
                 "citations": [edited]}
    checker, batches = fake_checker({(walking["text"], wrong["statement"]): "CONTRADICTED",
                                     (walking["text"], supported["statement"]): "SUPPORTED"})
    # Only the renderer/workflow knows that the question asks about adults.
    report = checker.verify({"claim": "Did walking improve endurance in adults?", "status": "draft",
                             "statements": [wrong, exact, supported, copy_edit]})
    assert batches == [[(walking["text"], wrong["statement"]), (walking["text"], supported["statement"])]]
    assert report["statements"] == [exact, supported, copy_edit]
    verdicts = report["verification"]["verdicts"]
    assert [row["kept"] for row in verdicts] == [False, True, True, True]
    assert verdicts[1]["citations"][0]["reason"] == "verbatim_match"
    assert verdicts[3]["citations"][0]["reason"] == "source_wording_match"


@pytest.mark.parametrize(("claim", "expected"), [
    ("Stretching improved balance compared with walking.", "INSUFFICIENT"),
    ("Stretching improved balance relative to the walking group.", "INSUFFICIENT"),
    ("Stretching improved balance compared with usual care.", "SUPPORTED"),
    ("The study did not compare stretching with walking.", "SUPPORTED"),
])
def test_explicitly_absent_comparator_cannot_supply_support(claim, expected):
    passage = "Stretching improved balance compared with usual care. The trial had no walking group."
    checker = CitationVerifier.__new__(CitationVerifier)
    checker.predict_probabilities = lambda pairs: [[1, 0, 0] for pair in pairs]
    result, = checker.score_pairs([(passage, claim)], use_windows=True)
    assert result["label"] == expected


def test_missing_arm_does_not_match_a_different_longer_comparator_name():
    claim = "The intervention improved balance compared with walking poles."
    checker = CitationVerifier.__new__(CitationVerifier)
    checker.predict_probabilities = lambda pairs: [[1, 0, 0] for pair in pairs]
    verdict, = checker.score_pairs([(f"{claim} The trial had no walking group.", claim)], use_windows=True)
    assert verdict["label"] == "SUPPORTED"
