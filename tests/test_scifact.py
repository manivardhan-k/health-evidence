from evidence_agent.scifact import _make_pairs, _training_groups


def test_complete_rationale_required_for_a_labeled_passage():
    claim = {"id": 1, "claim": "A treatment helped.", "cited_doc_ids": [10, 11], "evidence": {
        "10": [{"label": "SUPPORT", "sentences": [0, 2]}],
    }}
    documents = {
        10: ("Study", ["One.", "Two.", "Three."], [("One. Two.", 5), ("Three.", 3)]),
        11: ("Related study", ["Other result."], [("Other result.", 4)]),
    }

    pairs, omissions = _make_pairs([claim], documents.__getitem__, set())

    assert [(pair["paper_id"], pair["label"]) for pair in pairs] == [(11, "INSUFFICIENT")]
    assert omissions["rationales_without_complete_passage"] == 1

    documents[10] = ("Study", documents[10][1], [("One. Two. Three.", 7)])
    pairs, omissions = _make_pairs([claim], documents.__getitem__, set())

    assert [(pair["paper_id"], pair["label"]) for pair in pairs] == [(10, "SUPPORTED"), (11, "INSUFFICIENT")]
    assert pairs[0]["rationale_sentence_ids"] == [0, 2]
    assert omissions["rationales_without_complete_passage"] == 0


def test_duplicate_claims_and_shared_papers_stay_in_one_group():
    pairs = [
        {"statement": "The treatment helped.", "title": "First study"},
        {"statement": "the treatment helped", "title": "Second study"},
        {"statement": "Another outcome", "title": "Second study."},
        {"statement": "Different claim", "title": "Different study"},
    ]

    first, second, third, other = _training_groups(pairs)

    assert first == second == third
    assert first != other
