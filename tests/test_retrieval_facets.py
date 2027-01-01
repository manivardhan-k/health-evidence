import pytest

from evidence_agent.retrieval import PassageSearch


@pytest.mark.parametrize(("facet_b_score", "expected_b"), [(3.0, 0), (12.0, 2)])
def test_raw_score_scale_controls_facet_coverage_without_siblings(facet_b_score, expected_b):
    search = PassageSearch.__new__(PassageSearch)
    hits = [{"passage_id": f"{i}:001", "pmid": str(i), "title": "", "heading": "", "text": "A" if i < 6 else "B"}
            for i in range(8)]
    search._vector_search = lambda query, depth: hits
    search._keyword_search = lambda query, depth, method: []

    class Reranker:
        def predict(self, pairs, **kwargs):
            return [(10 if text == "A" else 0) if query == "facet A"
                    else (facet_b_score if text == "B" else 0) for query, text in pairs]

    search.reranker = Reranker()
    result = search.search_multi(["facet A", "facet B"], top_k=4, include_title=False, expand_siblings=False)
    assert sum(hit["text"] == "B" for hit in result) == expected_b


@pytest.mark.parametrize("queries", [["activity"], ["activity", "function"]])
def test_report_results_can_enter_before_cutoff_without_changing_scores(queries):
    def part(pid, heading):
        return dict(passage_id=pid, pmid=pid.split(":")[0], heading=heading, title="", text=pid)

    search = PassageSearch.__new__(PassageSearch)
    search._vector_search = lambda *_: [part("3:001", "Discussion"), part("4:001", "Discussion")]
    search._keyword_search = lambda *_: []
    search.get_paper_passages = lambda pid: [part(pid + ":001", "Methods"), part(pid + ":002", "Findings")]

    class Reranker:
        def predict(self, pairs, **kwargs):
            return [9.0, 6.0, 2.0, 1.0]

    search.reranker = Reranker()
    hits = search.search_multi(queries, top_k=3, expand_siblings=False, preferred_pmid="7")
    assert [(h["passage_id"], h["score"]) for h in hits] == [("7:002", 1.0), ("7:001", 2.0), ("3:001", 9.0)]
