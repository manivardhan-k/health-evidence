"""Exercise the input-dependent report choice without a model or real study fixtures."""

import json
from random import Random
from string import ascii_uppercase

import pytest

from evidence_agent import report
from evidence_agent.study_scope import StudyScope


def part(key, title, text="Accuracy improved.", heading="Results"):
    return dict(pmid=key, passage_id=f"{key}:1", title=title, heading=heading, text=text)


@pytest.mark.parametrize("reverse", [False, True])
def test_unique_study_title_is_selected_before_choosing_an_endpoint(reverse):
    q = "In the guided silent reading trial, did accuracy improve at week 4?"
    papers = [part("a", "Guided reading", "At week 4 accuracy improved."),
              part("b", "Guided silent reading for learners", "At week 6 accuracy improved.")]
    if reverse:
        papers.reverse()
    scope = StudyScope(q, lambda _: [])
    scope.match_titles({p["pmid"]: [p] for p in papers})
    assert [p["pmid"] for p in papers if scope.paper(p)] == ["b"]
    assert not any(scope.accepts_passage(p) for p in papers)
    # A later retrieval pass must not silently replace the study.
    later = part("c", "New guided silent reading", "At week 4 accuracy improved.")
    scope.match_titles({"c": [later], "d": []})
    assert not scope.allows({"statement": later["text"], "citations": [later]})
    assert scope.finish({"statements": [], "workflow": {}})["workflow"]["study_scope"]["title_match"] == "b"


@pytest.mark.parametrize("labels", [
    ["Guided silent reading for learners", "Adults and guided silent reading"],
    ["Guided reading at home", "Classroom silent reading"],
])
def test_title_ties_and_partial_matches_do_not_force_a_paper(labels):
    papers = {str(i): [part(str(i), t)] for i, t in enumerate(labels)}
    scope = StudyScope("In the guided silent reading study, was accuracy better?", lambda _: [])
    scope.match_titles(papers)
    assert all(scope.accepts_passage(p) for p, in papers.values())


def test_mixed_label_must_match_a_declaration_in_the_same_paper():
    rng = Random(259)
    for _ in range(5):
        name = "".join(rng.choices(ascii_uppercase, k=6))
        registry = f"ACTRN{rng.randrange(10**13, 10**14)}"
        q = f"In Silver {name}, how many learners finished?"
        result = part("a", "Reading for children", "Ninety learners finished.")
        note = f"(Funded by the school; Silver {name} Registry number, {registry}.)."
        declaration = part("a", result["title"], note, "Conclusions")
        def allowed(**updates):
            return StudyScope(q, lambda _: [{**declaration, **updates}]).accepts_passage(result)
        assert allowed()
        assert not allowed(heading="Background")
        assert not allowed(text=note.replace("Silver", "Golden"))
        assert not allowed(text=note.replace("Silver", "Previous Silver"))
        assert not allowed(pmid="b")
        assert StudyScope(f"In {registry}, was there a difference?", lambda _: [declaration]).paper(result)
        assert not StudyScope(f"In {registry}, was there a difference?", lambda _: []).paper(result)


def test_evidence_selector_separates_joined_source_sentences_without_a_visit(monkeypatch):
    a = "Accuracy increased (p = 0.01)."
    b = "Speed did not change."
    def inspect(payload, *args, **kwargs):
        assert [s["text"] for s in payload["passages"][0]["sentences"]] == [a, b]
        return json.dumps({"findings": [{"question_part": "speed", "sentence_id": 2}]})
    monkeypatch.setattr(report, "_ollama_json", inspect)
    source = part("a", "Guided reading", a + b)
    choice = report._ollama_select_evidence("What happened to speed?", [source], "stub", evidence_first=True)
    assert choice["statements"][0]["statement"] == b
