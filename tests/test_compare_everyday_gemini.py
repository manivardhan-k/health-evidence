"""The opt-in experiment must never send a local record or accept a model-generated citation."""

import json
import sys

import pytest

from scripts import compare_everyday_gemini as benchmark


def example():
    return {"question": "Do these two sessions differ?", "target": "private scoring note", "records": [
        {"pmid": "1", "title": "One", "publication_types": [], "abstract": "A", "unused": "not public"},
        {"pmid": "2", "title": "Two", "publication_types": ["Review"], "abstract": "B"},
    ]}


def test_only_synthetic_question_and_whitelisted_source_fields_go_to_provider(monkeypatch):
    def call(data, model, prompt, schema, **kw):
        assert data == {"question": "Do these two sessions differ?", "papers": [
            {"id": 1, "title": "One", "publication_types": [], "abstract": "A"},
            {"id": 2, "title": "Two", "publication_types": ["Review"], "abstract": "B"},
        ]}
        assert schema["properties"]["paper"]["maximum"] == 2
        kw["usage"].update(modelVersion="served", promptTokenCount=20, private="omit")
        return json.dumps({"paper": 2, "check": "notes", "answer": "Result."})

    monkeypatch.setattr(benchmark, "gemini_json", call)
    result = benchmark.run_one(example(), benchmark.MODELS[0])
    assert result["answer"] == "Result." and result["pmid"] == "2"
    assert result["usage"] == {"modelVersion": "served", "promptTokenCount": 20}
    assert "notes" not in json.dumps(result)


@pytest.mark.parametrize("paper,answer", [(0, "Yes"), (-1, "Yes"), (3, "Yes"), ("1", "Yes"), (True, "Yes"), (1, " ")])
def test_cannot_use_an_unbound_answer(paper, answer):
    with pytest.raises(ValueError):
        benchmark.bind(json.dumps(dict(paper=paper, check="", answer=answer)), example())


def test_abstention_remains_uncited():
    result = benchmark.bind('{"paper":0,"check":"gap","answer":""}', example())
    assert result == {"decision": "withheld", "answer": "", "pmid": None}


def test_provider_message_is_not_recorded(monkeypatch):
    def fail(*args, **kwargs):
        raise benchmark.GeminiError("HTTP 429 request failed: private text")

    monkeypatch.setattr(benchmark, "gemini_json", fail)
    result = benchmark.run_one(example(), benchmark.MODELS[0])
    assert result["decision"] == "error" and result["error"] == "429"
    assert "private" not in json.dumps(result)


def test_local_control_matches_public_prompt_and_rejects_truncation(monkeypatch):
    calls = []

    def record(data, model, prompt, schema, **kw):
        calls.append((data, prompt, schema))
        if model == benchmark.LOCAL:
            kw["usage"]["done_reason"] = "length"
        return '{"paper":1,"check":"","answer":"One finding."}'

    monkeypatch.setattr(benchmark, "gemini_json", record)
    monkeypatch.setattr(benchmark, "_ollama_json", record)
    assert benchmark.run_one(example(), benchmark.MODELS[0])["decision"] == "draft"
    assert benchmark.run_one(example(), benchmark.LOCAL)["decision"] == "error"
    assert calls[0] == calls[1]


def test_locked_input_and_resuming_preserve_even_failed_first_attempts(monkeypatch, tmp_path):
    calls = []

    def dummy(item, model):
        calls.append(item["question"])
        return dict(decision="error", error="503", seconds=0, usage={})

    monkeypatch.setattr(benchmark, "DIRECTORY", tmp_path)
    monkeypatch.setattr(benchmark, "run_one", dummy)
    data = json.dumps({str(i): dict(example(), question=str(i)) for i in range(3)}).encode()
    locked = tmp_path / "public.json"
    locked.write_bytes(data)
    args = ["run", benchmark.MODELS[0], "--interval", "0", "--limit", "3",
            "--public-input-sha256", benchmark.digest(data)]
    monkeypatch.setattr(sys, "argv", args)
    benchmark.main()
    assert calls == ["0", "1"]  # Stop on consecutive provider failures.
    benchmark.main()
    assert calls == ["0", "1", "2"]
    locked.write_bytes(data + b" ")
    with pytest.raises(SystemExit, match="digest mismatch"):
        benchmark.main()
    assert calls == ["0", "1", "2"]
