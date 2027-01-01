from types import SimpleNamespace

import pytest

from evidence_agent import medlineplus

TOPICS_XML = b"""
<nlmSearchResult>
  <count>2</count>
  <list>
    <document url="https://medlineplus.gov/dietaryfats.html">
      <content name="title">Dietary Fats and Cholesterol</content>
      <content name="FullSummary">&lt;p&gt;These foods provide unsaturated fats.&lt;/p&gt;
        &lt;p&gt;Olive &lt;span class="qt0"&gt;oil&lt;/span&gt; is an example.&lt;/p&gt;</content>
    </document>
    <document url="https://elsewhere.example/page.html">
      <content name="title">Third-party page</content>
      <content name="FullSummary">This should never make it into a MedlinePlus citation.</content>
    </document>
  </list>
</nlmSearchResult>
"""


def test_search_uses_the_official_topic_service_and_caches_the_sanitized_results(monkeypatch, tmp_path):
    calls = []

    def get(url, *, params, timeout):
        calls.append((url, params["db"], params["term"]))
        return SimpleNamespace(status_code=200, content=TOPICS_XML, raise_for_status=lambda: None)

    monkeypatch.setattr(medlineplus.requests, "get", get)
    topics = medlineplus._fetch_topics(["Olive oil"], tmp_path)
    assert medlineplus._fetch_topics(["olive oil"], tmp_path) == topics
    assert calls == [(medlineplus.SEARCH_URL, "healthTopics", '"olive oil"')]
    assert topics == [{
        "source_url": "https://medlineplus.gov/dietaryfats.html", "title": "Dietary Fats and Cholesterol",
        "paragraphs": ["These foods provide unsaturated fats.", "Olive oil is an example."],
    }]


def test_guidance_uses_one_complete_outcome_in_the_actual_excerpt(monkeypatch):
    topic = {"source_url": "https://medlineplus.gov/activity.html", "title": "Activity",
             "paragraphs": ["Walking improved reaction speed.", "Other studies measured sleep quality."]}
    monkeypatch.setattr(medlineplus, "_fetch_topics", lambda *_: [topic])
    monkeypatch.setattr(medlineplus, "_ollama_draft", lambda *a, **kw: pytest.fail("Unrelated passage"))
    # A remote paragraph and one shared word each used to admit the first passage.
    for outcome in ("sleep quality", "reading speed"):
        assert not medlineplus.verified_guidance("What changed?", ["walking"], [outcome])
    hits = medlineplus._relevant_passages([topic], ["walking"], ["response latency", "reaction speed"])
    assert [h["text"] for h in hits] == [topic["paragraphs"][0]]
    assert medlineplus._relevant_passages([topic], ["walking"], ["health benefits"])


def test_guidance_checks_the_cited_source_and_ignores_other_topics(monkeypatch):
    question = "How does olive oil affect my cholesterol?"
    lookup = []
    checked = []
    monkeypatch.setattr(medlineplus, "_fetch_topics", lambda _: medlineplus._parse_topics(TOPICS_XML))

    def draft(question, passages, *_args, **_options):
        lookup.append(question)
        assert len(passages) == 1
        assert passages[0]["text"] == "These foods provide unsaturated fats. Olive oil is an example."
        return {"answerable": True, "statements": [{
            "statement": "Olive oil lowers cholesterol.", "passage_ids": [passages[0]["passage_id"]],
        }]}

    class RejectingVerifier:
        def verify(self, report):
            checked.append(report["statements"][0]["citations"][0])
            return {"statements": []}

    monkeypatch.setattr(medlineplus, "_ollama_draft", draft)
    monkeypatch.setattr(medlineplus, "CitationVerifier", RejectingVerifier)

    assert medlineplus.verified_guidance(question, ["olive oil"], ["cholesterol"]) == []
    assert medlineplus.verified_guidance("Do red socks lower cholesterol?", ["red socks"], ["cholesterol"]) == []
    assert medlineplus.verified_guidance("Does olive oil treat insomnia?", ["olive oil"], ["insomnia"]) == []
    assert len(lookup) == 1 and "olive oil" in lookup[0] and "cholesterol" in lookup[0]
    assert checked[0]["source_url"] == "https://medlineplus.gov/dietaryfats.html"
    assert "pmid" not in checked[0]


@pytest.mark.parametrize("rejected", [
    "Olive oil and canola oil lower cholesterol.",
    "Use two tablespoons of olive oil per day to lower cholesterol.",
    "Olive oil lowers cholesterol by 10 percent.",
])
def test_comparison_guidance_tries_each_option_separately(monkeypatch, rejected):
    question = "Is olive oil better than canola oil for cholesterol?"
    queries = []
    drafts = []
    checks = []
    topics = medlineplus._parse_topics(TOPICS_XML)
    topics[0]["paragraphs"].append("Canola oil is another source of unsaturated fats.")

    def fetch(terms):
        queries.append(terms)
        return topics

    def draft(focus, passages, *_args, **_options):
        drafts.append(focus)
        assert ("olive oil" in focus) != ("canola oil" in focus)
        assert len(passages) == 1
        statement = rejected if "olive oil" in focus else "Canola oil supplies unsaturated fats."
        return {"answerable": True, "statements": [{
            "statement": statement, "passage_ids": [passages[0]["passage_id"]],
        }]}

    class Verifier:
        def verify(self, report):
            checks.extend(report["statements"])
            return report

    monkeypatch.setattr(medlineplus, "_fetch_topics", fetch)
    monkeypatch.setattr(medlineplus, "_ollama_draft", draft)
    monkeypatch.setattr(medlineplus, "CitationVerifier", Verifier)
    result = medlineplus.verified_guidance(
        question, ["olive oil"], ["cholesterol"], comparator_terms=["canola oil"],
    )

    assert queries == [["olive oil", "canola oil"]]
    assert len(drafts) == 2
    assert "olive oil" in drafts[0] and "canola oil" in drafts[1]
    assert result == checks
    assert [item["statement"] for item in result] == ["Canola oil supplies unsaturated fats."]


def test_first_supported_option_does_not_hide_guidance_on_the_second(monkeypatch):
    topics = medlineplus._parse_topics(TOPICS_XML)
    topics[0]["paragraphs"] = ["Olive oil supplies unsaturated fats.", "Canola oil supplies unsaturated fats."]
    monkeypatch.setattr(medlineplus, "_fetch_topics", lambda _: topics)
    def draft(focus, passages, *_args, **_kwargs):
        option = "Olive oil" if "olive oil" in focus else "Canola oil"
        return {"answerable": True, "statements": [
            {"statement": option + " supplies unsaturated fats.", "passage_ids": [passages[0]["passage_id"]]}
        ]}
    monkeypatch.setattr(medlineplus, "_ollama_draft", draft)
    monkeypatch.setattr(medlineplus, "CitationVerifier", lambda: SimpleNamespace(verify=lambda report: report))
    result = medlineplus.verified_guidance("Which oil?", ["olive oil"], ["cholesterol"], comparator_terms=["canola oil"])
    assert [item["statement"] for item in result] == topics[0]["paragraphs"]


@pytest.mark.parametrize("claim,allowed", [
    ("Walking and cycling are examples of aerobic activities.", True),
    ("Walking is better than cycling for fitness.", False),
    ("Walking improves fitness.", False),
])
def test_shared_guidance_must_address_both_options_without_ranking(monkeypatch, claim, allowed):
    topics = medlineplus._parse_topics(TOPICS_XML)
    topics[0]["paragraphs"] = ["Aerobic activities for fitness include walking and cycling."]
    monkeypatch.setattr(medlineplus, "_fetch_topics", lambda _: topics)
    checked = []

    def draft(focus, passages, *args, **kwargs):
        if kwargs["instructions"] != medlineplus.SHARED_GUIDANCE:
            return {"answerable": False, "statements": []}
        return {"answerable": True, "statements": [{"statement": claim,
                                                      "passage_ids": [passages[0]["passage_id"]]}]}

    def verify(report):
        checked.append(report["statements"][0]["statement"])
        return report

    monkeypatch.setattr(medlineplus, "_ollama_draft", draft)
    monkeypatch.setattr(medlineplus, "CitationVerifier", lambda: SimpleNamespace(verify=verify))
    guidance = medlineplus.verified_guidance("Which is better for fitness?", ["walking"], ["fitness"],
                                             comparator_terms=["cycling"])
    assert [s["statement"] for s in guidance] == checked == ([claim] if allowed else [])
