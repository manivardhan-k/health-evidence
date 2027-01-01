"""Checks for the isolated study editor. No network access."""

import json

import pytest

from scripts import compare_everyday_editor as editor


@pytest.fixture
def sample():
    paper = dict(pmid="11", abstract="Public text.", title="Example", publication_types=["Trial"], notes="private")
    return (dict(question="Does it help?", records=[paper], reference="private"),
            dict(pmid="11", answer="The original.", usage="private"))


@pytest.mark.parametrize("action,text,answer", [
    ("keep", "", "The original."), ("edit", "The\n revision.", "The revision."), ("withhold", "", ""),
])
def test_editor_binds_to_original_source_and_forwards_only_public_fields(monkeypatch, sample, action, text, answer):
    calls = []

    def fake(payload, model, prompt, schema, **kw):
        calls.append((payload, prompt, schema))
        assert "private" not in json.dumps(payload)
        assert "pmid" not in payload["paper"]
        return json.dumps(dict(evidence="Internal notes", action=action, replacement=text))

    monkeypatch.setattr(editor, "_ollama_json", fake)
    monkeypatch.setattr(editor, "gemini_json", fake)
    for model in (editor.LOCAL, editor.HOSTED):
        response = editor.edit(*sample, model)
        assert response["answer"] == answer
        assert response["pmid"] == ("11" if answer else None)
        assert "Internal notes" not in json.dumps(response)
    assert calls[0] == calls[1]


@pytest.mark.parametrize("fields", [
    dict(action="edit", replacement=" "), dict(action="edit", replacement="x"*651),
    dict(action="keep", replacement="A change."), dict(action="withhold", replacement="A claim."),
    dict(action="edit", replacement="An answer.", pmid="22"),
])
def test_invalid_edits_cannot_replace_the_original(monkeypatch, sample, fields):
    monkeypatch.setattr(editor, "_ollama_json", lambda *a, **kw: json.dumps(dict(evidence="Review", **fields)))
    with pytest.raises(ValueError):
        editor.edit(*sample, editor.LOCAL)
