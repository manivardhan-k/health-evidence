import json
from types import SimpleNamespace

import numpy as np
import pytest

from evidence_agent import retrieval


def test_saved_search_excludes_retractions_and_detects_stale_records(tmp_path, monkeypatch):
    model = SimpleNamespace(
        tokenizer=lambda text, **_: {"input_ids": text.split()},
        encode=lambda texts, **_: np.ones((len(texts), 3)),
    )
    monkeypatch.setattr(retrieval, "_load_model", lambda **_: model)
    rows = [
        {"pmid": "1"}, {"pmid": "2", "publication_types": ["Retracted Publication"]},
        {"pmid": "3", "publication_types": ["Retraction of Publication"]},
        {"pmid": "4", "full_text": {"is_retracted": True}}, {"pmid": "5", "is_retracted": True},
    ]
    source = tmp_path / "records.jsonl"
    source.write_text("".join(json.dumps({
        "title": "Trial", "abstract": "Trial result.", "pubmed_url": "https://pubmed.ncbi.nlm.nih.gov/",
        **row,
    }) + "\n" for row in rows))
    directory = tmp_path / "index"
    summary = retrieval.build_index(source, directory)
    assert summary["excluded_retracted_papers"] == 4
    assert summary["indexed_papers"] == 1 and summary["skipped_missing_abstract"] == 0
    # An older index tied to this source also has to enforce the exclusion.
    (directory / "index.json").write_text(json.dumps({**summary, "index_version": 1, "collection": "old-collection"}))
    search = retrieval.PassageSearch(directory)
    assert search.index["index_version"] == retrieval.INDEX_VERSION
    for method in ("vector", "tfidf"):
        assert [hit["pmid"] for hit in search.search("trial", 5, method)] == ["1"]
    assert search.get_paper_passages("2") == []
    source.write_text("")
    with pytest.raises(retrieval.RetrievalError, match="changed after indexing"):
        retrieval.PassageSearch(directory)


def test_scoped_queries_start_with_abstracts_in_an_enriched_index(tmp_path, monkeypatch):
    model = SimpleNamespace(
        tokenizer=lambda text, **_: {"input_ids": text.split()},
        encode=lambda texts, **_: np.ones((len(texts), 3)),
    )
    monkeypatch.setattr(retrieval, "_load_model", lambda **_: model)
    source = tmp_path / "records.jsonl"
    source.write_text(json.dumps({
        "pmid": "1", "title": "Test paper", "abstract": "Abstract result.", "pubmed_url": "test",
        "full_text": {"source": "PMC", "pmcid": "PMC1", "pmc_version": 1, "pmc_url": "test",
                      "xml_url": "test", "xml_md5": "abc", "license": "CC BY",
                      "sections": [{"heading": "Methods", "text": "Details of a unique instrument."}]},
    }) + "\n")
    directory = tmp_path / "index"
    retrieval.build_index(source, directory)
    search = retrieval.PassageSearch(directory)
    search.restrict_to_abstracts()
    assert [row["passage_id"] for row in search.search("instrument", 5)] == ["1:001"]
    assert search.search("instrument", 5, method="tfidf") == []
    assert [row["passage_id"] for row in search.get_paper_passages("1")] == ["1:001"]
