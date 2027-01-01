import json
from pathlib import Path

import pytest

from evidence_agent import report

FIXTURE = Path(__file__).parent / "fixtures" / "report.json"


def test_fixture_resolves_the_original_excerpt():
    original = json.loads(FIXTURE.read_text(encoding="utf-8"))

    result = report.report_from_fixture(FIXTURE)

    assert result["status"] == "draft"
    assert result["statements"][0]["citations"] == original["passages"]


def test_fixture_rejects_a_fabricated_citation(tmp_path):
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    fixture["draft"]["statements"][0]["passage_ids"].append("made-up:001")
    path = tmp_path / "bad-report.json"
    path.write_text(json.dumps(fixture), encoding="utf-8")

    with pytest.raises(report.ReportError, match="unknown passage ID"):
        report.report_from_fixture(path)


def test_no_passages_skips_the_writer(monkeypatch, tmp_path):
    class EmptyIndex:
        index = {"records_sha256": "fixture"}

        def __init__(self, path):
            pass

        def search(self, *args, **kwargs):
            return []

    def unexpected_writer(*args, **kwargs):
        pytest.fail("Called the local model even though no passages were retrieved.")

    monkeypatch.setattr(report, "PassageSearch", EmptyIndex)
    monkeypatch.setattr(report, "_ollama_draft", unexpected_writer)

    result = report.generate_report("A research question", index_dir=tmp_path)

    assert result["status"] == "insufficient_evidence"
    assert result["statements"] == []
    assert result["retrieval"]["passages_sent"] == 0


def test_fixture_can_report_insufficient_evidence_with_passages(tmp_path):
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    fixture["claim"] = "Did the example study measure sleep quality?"
    fixture["draft"] = {"answerable": False, "statements": []}
    path = tmp_path / "insufficient.json"
    path.write_text(json.dumps(fixture), encoding="utf-8")

    result = report.report_from_fixture(path)

    assert result["status"] == "insufficient_evidence"
    assert result["statements"] == []
    assert report.format_report_text(result).endswith("give too little evidence to answer this question.")


def test_text_report_numbers_the_matching_source():
    result = report.report_from_fixture(FIXTURE)

    rendered = report.format_report_text(result)

    assert "The example study followed participants for twelve weeks. [1]" in rendered
    assert "[1] Example study\n    https://example.invalid/study" in rendered


def test_plain_report_groups_findings_and_only_displays_supplied_context():
    citation = {
        "passage_id": "33630309:001",
        "pmid": "33630309",
        "title": "Walking for hypertension.",
        "pubmed_url": "https://pubmed.ncbi.nlm.nih.gov/33630309/",
    }
    draft = {"claim": "Can walking help lower blood pressure?", "status": "draft", "statements": [
        {"statement": "Regular walking can help lower the top number.",
         "citations": [citation, {**citation, "passage_id": "33630309:011"}]},
        {"statement": "The evidence for the bottom number is weaker.", "citations": [citation]},
    ]}

    plain = report.format_report_text(draft, plain=True)
    assert "CDC guidance" not in plain and "[2]" not in plain
    note = {"heading": "Background", "text": "More about activity.",
            "source_title": "Background reading", "source_url": "https://example.invalid/background"}
    rendered = report.format_report_text({**draft, "public_context": [note]}, plain=True)

    answer, tip, sources = rendered.split("\n\n")
    assert answer == "Regular walking can help lower the top number. The evidence for the bottom number is weaker. [1]"
    assert tip == "More about activity. [2]"
    assert rendered.count("https://pubmed.ncbi.nlm.nih.gov/33630309/") == 1
    assert "[2] Background reading" in sources


def test_plain_report_uses_the_expanded_index_and_releases_the_writer(monkeypatch):
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))

    class SampleIndex:
        index = {"records_sha256": "fixture"}

        def __init__(self, path):
            assert path == report.PUBLIC_INDEX

        def search(self, *args, **kwargs):
            return fixture["passages"]

    def draft(claim, passages, model, *, instructions, options, keep_alive, answer_depth):
        assert model == report.DEFAULT_MODEL
        assert instructions == report.BRIEF_PLAIN_INSTRUCTIONS
        assert options["num_ctx"] == 4096
        assert answer_depth == "brief"
        assert keep_alive == 0
        return json.dumps(fixture["draft"])

    monkeypatch.setattr(report, "PassageSearch", SampleIndex)
    monkeypatch.setattr(report, "_ollama_draft", draft)

    result = report.generate_report(fixture["claim"], plain=True)

    assert result["writer"]["context_tokens"] == 4096
    assert result["status"] == "draft"


def test_evidence_selector_returns_an_original_sentence_with_its_passage_id(monkeypatch):
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    passage = {
        **fixture["passages"][0],
        "text": "The review examined walking. Walking was associated with lower blood pressure.",
    }

    def select(payload, model, instructions, schema, *, options, keep_alive, usage):
        assert payload["passages"][0]["sentences"][1]["id"] == 2
        assert schema["$defs"]["EvidenceChoice"]["properties"]["sentence_id"]["enum"] == [1, 2, None]
        assert options["num_ctx"] == 4096 and keep_alive == 0
        return json.dumps({"findings": [
            {"question_part": "walking and blood pressure", "sentence_id": 2},
            {"question_part": "effects on medication use", "sentence_id": None},
        ]})

    monkeypatch.setattr(report, "_ollama_json", select)
    result = report._ollama_select_evidence("What did the walking review find?", [passage], report.DEFAULT_MODEL)
    assert result == {
        "answerable": True,
        "unanswered_parts": ["effects on medication use"],
        "statements": [{
            "statement": "Walking was associated with lower blood pressure.",
            "passage_ids": [passage["passage_id"]],
            "question_parts": ["walking and blood pressure"],
        }],
    }
    resolved = report._resolve_draft("What did the walking review find?", [passage], result)
    assert report.format_report_text(resolved, plain=True).startswith("I found evidence for part of the question.")
    assert "partial" not in report.ReportDraft.model_json_schema()["properties"]


def test_draft_schema_limits_citations_to_the_passage_ids_it_received(monkeypatch):
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    passage = fixture["passages"][0]

    def draft(payload, model, instructions, schema, **options):
        allowed = schema["$defs"]["DraftStatement"]["properties"]["passage_ids"]["items"]
        assert allowed == {"enum": [passage["passage_id"]]}
        return json.dumps({"answerable": False, "statements": []})

    monkeypatch.setattr(report, "_ollama_json", draft)
    report._ollama_draft(fixture["claim"], [passage], report.DEFAULT_MODEL)


@pytest.mark.parametrize(("question", "depth", "max_findings", "output_tokens"), [
    ("Does walking lower blood pressure?", "brief", 2, 512),
    ("Briefly explain how metformin works.", "brief", 2, 512),
    ("How does metformin lower blood sugar?", "detailed", 6, 1024),
    ("Did the intervention improve daily steps and reduce blood pressure?", "detailed", 6, 1024),
])
def test_plain_writer_matches_its_output_budget_to_the_question(monkeypatch, question, depth, max_findings, output_tokens):
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))

    def draft(payload, model, instructions, schema, *, options, **_):
        assert payload["answer_depth"] == depth
        assert schema["properties"]["statements"]["maxItems"] == max_findings
        assert options["num_predict"] == output_tokens
        assert options["num_ctx"] == 4096
        return json.dumps({"answerable": False, "statements": []})

    monkeypatch.setattr(report, "_ollama_json", draft)
    report._ollama_draft(
        question, fixture["passages"], report.DEFAULT_MODEL,
        instructions=report.PLAIN_INSTRUCTIONS, options=report.PLAIN_OLLAMA_OPTIONS,
        answer_depth=report._answer_depth(report.analyze_question(question)),
    )


def test_evidence_selector_rejects_an_id_outside_the_retrieved_passages(monkeypatch):
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    response = '{"findings":[{"question_part":"walking","sentence_id":999}]}'
    monkeypatch.setattr(report, "_ollama_json", lambda *args, **kwargs: response)
    with pytest.raises(report.ReportError, match="valid evidence sentences"):
        report._ollama_select_evidence("What did the walking review find?", fixture["passages"], report.DEFAULT_MODEL)


def test_evidence_selector_only_offers_sentences_matching_the_comparison(monkeypatch):
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    finding = "Cycling lowered blood pressure more than walking."
    passage = {**fixture["passages"][0], "text": f"{finding} The effect size was 0.25."}

    def select(payload, model, instructions, schema, **options):
        assert payload["passages"][0]["sentences"] == [{"id": 1, "text": finding}]
        assert schema["$defs"]["EvidenceChoice"]["properties"]["sentence_id"]["enum"] == [1, None]
        return json.dumps({"findings": [{"question_part": "blood pressure", "sentence_id": 1}]})

    monkeypatch.setattr(report, "_ollama_json", select)
    result = report._ollama_select_evidence(
        "Does cycling lower blood pressure more than walking?", [passage], report.DEFAULT_MODEL,
        finding_filter=lambda item: "cycling" in item["statement"].casefold() and "walking" in item["statement"],
    )
    assert result["statements"][0]["statement"] == finding


def test_evidence_only_text_identifies_quotes_as_findings_from_this_search():
    result = report.report_from_fixture(FIXTURE)
    result["statements"][0]["verbatim"] = True

    rendered = report.format_report_text(result, plain=True)

    assert rendered.startswith("Excerpts from the papers I found\n\n")
    assert "“The example study followed participants for twelve weeks.” [1]" in rendered


def test_format_report_text_shows_limitations_unanswered_parts_and_year():
    result = report.report_from_fixture(FIXTURE)
    result["statements"][0]["citations"][0]["study_type"] = "Systematic Review"
    result["statements"][0]["citations"][0]["publication_date"] = "2024-May"
    result["limitations"] = [
        {**result["statements"][0], "verbatim": True},
        "A legacy caveat without a source.",
    ]
    result["unanswered_parts"] = ["long-term effects beyond 12 weeks"]
    result["partial"] = True

    assert "Keep in mind" not in report.format_report_text(result, plain=True)
    result["verification"] = {"limitation_verdicts": [{"kept": True}]}
    rendered = report.format_report_text(result, plain=True)

    assert "I found evidence for part of the question." in rendered
    assert "Not answered by these papers\n- long-term effects beyond 12 weeks" in rendered
    assert "Keep in mind\n- “The example study followed participants for twelve weeks.” [1]" in rendered
    assert "legacy caveat" not in rendered
    assert "[Systematic Review, 2024]" in rendered


def test_draft_resolves_cited_limitations_and_ignores_legacy_or_unknown_sources():
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    passage = fixture["passages"][0]
    draft = {
        **fixture["draft"],
        "limitations": [
            {"statement": "Follow-up lasted twelve weeks.", "passage_ids": [passage["passage_id"]]},
            {"statement": "The trial excluded older adults.", "passage_ids": ["unknown"]},
            "A legacy caveat without a source.",
        ],
    }

    result = report._resolve_draft(fixture["claim"], [passage], draft)

    assert result["limitations"] == [{"statement": "Follow-up lasted twelve weeks.", "citations": [passage]}]



def test_live_setup_is_not_an_independent_result_or_writer_citation(monkeypatch):
    setup = {"pmid": "9", "passage_id": "9:001", "text": "We recruited 70 older cyclists."}
    passage = dict(pmid="9", passage_id="9:002", title="A trial", heading="Results",
                   text="Strength improved at six weeks.", study_context=[setup, {**setup, "pmid": "12", "passage_id": "12:001"}])

    def draft(payload, model, instructions, schema, **options):
        assert payload["passages"][0]["study_setup"] == [setup["text"]]
        assert payload["passages"][0]["text"] == passage["text"]
        assert schema["$defs"]["DraftStatement"]["properties"]["passage_ids"]["items"] == {"enum": ["9:002"]}
        return json.dumps({"answerable": True, "statements": [
            {"statement": "Strength improved in older cyclists.", "passage_ids": ["9:002"]},
        ]})

    monkeypatch.setattr(report, "_ollama_json", draft)
    question = "Did strength improve?"
    raw = report._ollama_draft(question, [passage], report.DEFAULT_MODEL)
    resolved = report._resolve_draft(question, [passage], raw)
    assert resolved["statements"][0]["citations"][0]["study_context"] == [setup]
