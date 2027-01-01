import hashlib
import json
import re

import pytest

from evidence_agent.pmc import PMCClient, PMCError, ingest_full_text
from evidence_agent.retrieval import _make_full_text_passages, _make_passages, _read_records


JATS = b"""<article xmlns:xlink="http://www.w3.org/1999/xlink">
  <front><article-meta>
    <abstract><p>The abstract is indexed separately.</p></abstract>
    <permissions><license xlink:href="https://creativecommons.org/licenses/by/4.0/"/></permissions>
  </article-meta></front>
  <body>
    <sec><title>Methods</title>
      <p>We measured <italic>LDL</italic> at baseline.</p>
      <sec><title>Follow-up</title>
        <p>Visits occurred yearly.<fig><caption><p>Omit this caption.</p></caption></fig></p>
      </sec>
    </sec>
    <sec><title>Results</title><p>Eight participants completed follow-up.</p></sec>
  </body>
  <back><ref-list><ref>Omit this reference.</ref></ref-list></back>
</article>"""


def _stub_cloud(monkeypatch, *, checksum=None):
    requested = []

    def get(self, key="", *, params=None):
        if not key:
            pmcid = params["prefix"].rstrip(".")
            versions = (1, 2) if pmcid == "PMC101" else (1,)
            prefixes = "".join(
                f"<CommonPrefixes><Prefix>{pmcid}.{version}/</Prefix></CommonPrefixes>"
                for version in versions
            )
            return f'<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">{prefixes}</ListBucketResult>'.encode()
        requested.append(key)
        if key.endswith(".json"):
            version_id = key.split("/")[0]
            pmcid, version = version_id.split(".")
            return json.dumps({
                "pmcid": pmcid,
                "version": int(version),
                "pmid": int(pmcid[3:]),
                "is_pmc_openaccess": pmcid == "PMC101",
                "is_manuscript": version == "2",
                "license_code": "CC BY" if pmcid == "PMC101" else "TDM",
                "xml_url": (
                    f"s3://pmc-oa-opendata/{version_id}/{version_id}.xml"
                    f"?md5={checksum or hashlib.md5(JATS, usedforsecurity=False).hexdigest()}"
                ),
            }).encode()
        return JATS

    monkeypatch.setattr(PMCClient, "_get", get)
    return requested


def _legacy_snapshot(tmp_path):
    records = tmp_path / "records.jsonl"
    records.write_text(
        "".join(json.dumps({
            "pmid": pmid,
            "title": f"Paper {pmid}",
            "abstract": "BACKGROUND: An abstract from PubMed.",
            "pubmed_url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
        }) + "\n" for pmid in ("101", "102")),
        encoding="utf-8",
    )
    (tmp_path / "efetch.xml").write_text(
        """<PubmedArticleSet>
          <PubmedArticle><MedlineCitation><PMID>101</PMID></MedlineCitation>
            <PubmedData><ArticleIdList><ArticleId IdType="pmc">PMC101</ArticleId></ArticleIdList></PubmedData>
          </PubmedArticle>
          <PubmedArticle><MedlineCitation><PMID>102</PMID></MedlineCitation>
            <PubmedData><ArticleIdList><ArticleId IdType="pmc">PMC102</ArticleId></ArticleIdList></PubmedData>
          </PubmedArticle>
        </PubmedArticleSet>""",
        encoding="utf-8",
    )
    return records


def _tokenizer(text, **kwargs):
    offsets = [(0, 0), *(match.span() for match in re.finditer(r"\S+", text)), (0, 0)]
    return {"input_ids": list(range(len(offsets))), "offset_mapping": offsets}


def test_enrich_legacy_snapshot_with_published_cc_body(tmp_path, monkeypatch):
    records = _legacy_snapshot(tmp_path)
    original = records.read_bytes()
    output = tmp_path / "enriched.jsonl"
    manifest = tmp_path / "corpus_manifest.json"
    previous = {"database": "PubMed", "query": "LDL"}
    manifest.write_text(json.dumps({"runs": [previous]}), encoding="utf-8")
    requested = _stub_cloud(monkeypatch)

    run = ingest_full_text(records, output, manifest_path=manifest)

    assert run["status_counts"] == {"downloaded": 1, "no_matching_cc_license": 1}
    assert [key for key in requested if key.endswith(".xml")] == ["PMC101.1/PMC101.1.xml"]
    assert records.read_bytes() == original
    assert json.loads(manifest.read_text(encoding="utf-8"))["runs"] == [previous, run]

    enriched = _read_records(output.read_bytes())
    assert "full_text" not in enriched["102"]
    assert _make_passages(enriched, _tokenizer) == _make_passages(_read_records(original), _tokenizer)
    passages = _make_full_text_passages(enriched, _tokenizer)
    assert [p["heading"] for p in passages] == ["Methods", "Follow-up", "Results"]
    assert [p["text"] for p in passages] == [
        "We measured LDL at baseline.",
        "Visits occurred yearly.",
        "Eight participants completed follow-up.",
    ]
    assert passages[0]["passage_id"] == "101:pmc:1:001"
    assert passages[0]["license_url"] == "https://creativecommons.org/licenses/by/4.0/"
    assert passages[0]["pmc_url"] == "https://pmc.ncbi.nlm.nih.gov/articles/PMC101/"


def test_bad_download_preserves_saved_snapshot(tmp_path, monkeypatch):
    records = _legacy_snapshot(tmp_path)
    output = tmp_path / "enriched.jsonl"
    output.write_bytes(b"previous snapshot")
    manifest = tmp_path / "corpus_manifest.json"
    manifest.write_bytes(b'{"runs":[]}')
    _stub_cloud(monkeypatch, checksum="invalid")

    with pytest.raises(PMCError, match="checksum did not match"):
        ingest_full_text(records, output, manifest_path=manifest)

    assert output.read_bytes() == b"previous snapshot"
    assert manifest.read_bytes() == b'{"runs":[]}'


def test_paper_reader_limits_bodies_to_shortlisted_abstracts(tmp_path):
    from types import SimpleNamespace
    from evidence_agent import paper_details
    def record(pmid):
        return {"pmid": pmid, "title": pmid, "abstract": "Trial.", "pubmed_url": "test",
                "full_text": {"source": "NLM PubMed Central", "pmcid": "PMC"+pmid, "pmc_version": 1,
                              "pmc_url": "test", "xml_url": "test", "xml_md5": "abc", "license": "CC BY",
                              "sections": [{"heading": "Methods", "text": "Methods detail from paper " + pmid}]}}
    source = tmp_path / "papers.jsonl"
    source.write_text("".join(json.dumps(record(str(i)))+"\n" for i in range(1, 5)))
    index = SimpleNamespace(index={"records_file": str(source)}, model=SimpleNamespace(
        tokenizer=lambda text, **kw: {"input_ids": text.split()}),
        reranker=SimpleNamespace(predict=lambda pairs, **kw: [int("Methods" in text) for _, text in pairs]))
    hits = [{"pmid": str(i), "title": str(i), "heading": "", "text": "Trial.", "passage_id": f"{i}:001"}
            for i in (1, 2)]
    result = paper_details.paper_reader(index)("Which method?", hits, 3)
    assert result[0] == hits[0]
    assert {p["passage_id"] for p in result[1:]} == {"1:pmc:1:001", "2:pmc:1:001"}
    assert all(p["license"] == "CC BY" for p in result[1:])
