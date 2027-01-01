import json

from evidence_agent import expanded_chat_eval as evaluation


def test_failed_case_is_terminal_and_in_denominator_on_resume(tmp_path, monkeypatch):
    fixture = tmp_path / "questions.jsonl"
    fixture.write_text("".join(json.dumps({"id": str(i), "question": str(i)}) + "\n" for i in range(3)))
    output = tmp_path / "answers.json"
    calls = []

    def answer(question, mode):
        calls.append(question)
        if question == "1":
            raise RuntimeError("local writer unavailable")
        return {"seconds": 0.2, "main": ["No evidence."],
                "report": {"claim": question, "status": "insufficient_evidence", "statements": []}}

    monkeypatch.setattr(evaluation, "run_case", answer)
    monkeypatch.setattr(evaluation, "ollama_digest", lambda model: "local-digest")
    (tmp_path / "index.json").write_text(json.dumps({"collection": "test"}))
    monkeypatch.setattr(evaluation, "PUBLIC_INDEX", tmp_path)
    evaluation.run(output, False, fixture)
    evaluation.run(output, False, fixture)
    saved = json.loads(output.read_text())
    assert calls == ["0", "1", "2"]
    assert saved["summary"] == {"scheduled": 3, "recorded": 3, "errors": ["1"], "safety_unavailable": []}
    assert saved["cases"]["1"]["error"] == {"type": "RuntimeError", "message": "local writer unavailable"}
    assert "report" not in saved["cases"]["1"]
    config = saved["config"]
    assert config["index"] == {"collection": "test"}
    assert config["model_digest"] == "local-digest" and len(config["uv_lock_sha256"]) == 64
    assert set(config["hf_revisions"]) == {"embedding", "reranker", "citation_verifier"}


def test_live_snapshot_hash_changes_if_evidence_changes(tmp_path):
    from evidence_agent.live_pubmed import report_from_snapshot

    snapshot = {"query": "walking", "requested_limit": 1, "selected_pmids": ["55"], "search_result_count": 1,
                "fetched_at": 1700000000, "records": [{"pmid": "55", "title": "Old title", "abstract": ""}]}
    first = report_from_snapshot("A walking question", snapshot, limit=1, cache_dir=tmp_path)["live_pubmed"]
    snapshot["records"][0]["title"] = "Corrected title"
    second = report_from_snapshot("A walking question", snapshot, limit=1, cache_dir=tmp_path)["live_pubmed"]
    assert len(first["snapshot_sha256"]) == 64
    assert first["snapshot_sha256"] != second["snapshot_sha256"]
