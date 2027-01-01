import bz2
import json

from evidence_agent import wiki_terms


def test_offline_dump_resolves_redirects_and_keeps_only_pubmed_ids(tmp_path, monkeypatch):
    monkeypatch.setattr(wiki_terms, "TERMS", {"Hypertension": ("high blood pressure",)})
    catalog = tmp_path / "topics.json"
    monkeypatch.setattr(wiki_terms, "CATALOG", catalog)
    dump = tmp_path / "sample.xml.bz2"
    dump.write_bytes(bz2.compress(b'''<mediawiki xmlns="http://www.mediawiki.org/xml/export-0.11/">
      <page><title>Hypertension</title><ns>0</ns><redirect title="Arterial hypertension"/><revision><id>10</id></revision></page>
      <page><title>Arterial hypertension</title><ns>0</ns><revision><id>20</id>
        <text>{{cite journal|pmid=123}} {{cite journal|pmid=123}} {{cite journal|pmid=abc}}</text></revision></page>
      <page><title>Unrelated</title><ns>0</ns><revision><id>30</id><text>{{cite journal|pmid=999}}</text></revision></page>
    </mediawiki>'''))
    wiki_terms.build_catalog(dump)
    assert wiki_terms.topic_links("What is high blood pressure?", catalog) == [
        {"name": "Hypertension", "revision": 20, "pmids": ["123"]}]
    assert wiki_terms.topic_links("Pseudohypertension?", catalog) == []
    assert "Unrelated" not in json.loads(catalog.read_text())
    catalog.write_text("incomplete")
    assert wiki_terms.topic_links("hypertension", catalog) == []
