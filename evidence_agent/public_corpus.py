"""Add PubMed coverage for everyday questions to the mixed-topic corpus."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

from dotenv import load_dotenv

from .bioasq import _write_bytes
from .ingest import PubMedClient, PubMedError, _load_manifest_runs, _locked_manifest, _write_manifest_history, parse_pubmed_xml
from .retrieval import RetrievalError, _read_records
from .topic_benchmark import ABSTRACTS

RECORDS = Path("data/cache/public/records.jsonl")
INDEX = Path("artifacts/retrieval-public")
MANIFEST = RECORDS.with_name("corpus_manifest.json")

# Add directly relevant studies and broader searches around the gaps found in the report audit.
REFERENCE_PMIDS = (
    "33630309", "9092314", "23535174", "35933132", "37363638", "41679168",
    "28776086", "11136953", "32094151",
)
TOPIC_QUERIES = {
    "walking and blood pressure": 'walking[tiab] AND "blood pressure"[tiab] AND (meta-analysis[pt] OR systematic review[pt] OR randomized controlled trial[pt])',
    "calcium from food and kidney stones": '"dietary calcium"[tiab] AND ("kidney stones"[tiab] OR nephrolithiasis[tiab])',
    "sleep timing": '"delayed sleep-wake phase disorder"[tiab] OR "delayed sleep phase syndrome"[tiab]',
    "how metformin works": 'metformin[ti] AND ("glucose production"[tiab] OR gluconeogenesis[tiab]) AND review[pt]',
    "sodium and blood pressure": '(sodium reduction[tiab] OR dietary sodium[tiab]) AND "blood pressure"[tiab] AND (meta-analysis[pt] OR randomized controlled trial[pt])',
    "exercise and sleep": '(exercise[tiab] OR "physical activity"[tiab]) AND "sleep quality"[tiab] AND (meta-analysis[pt] OR systematic review[pt])',
}


def prepare() -> dict:
    baseline = ABSTRACTS.read_bytes()
    records = _read_records(baseline)
    baseline_count = len(records)
    load_dotenv()
    client = PubMedClient(os.getenv("NCBI_EMAIL", ""), os.getenv("NCBI_API_KEY"))
    searches = {}
    with client.session:
        for topic, terms in TOPIC_QUERIES.items():
            query = f"({terms}) AND english[lang] AND hasabstract[text]"
            pmids, total, _ = client.search(query, 10)
            searches[topic] = {"query": query, "search_result_count": total, "selected_pmids": pmids}
        requested = dict.fromkeys([
            *REFERENCE_PMIDS, *(pmid for search in searches.values() for pmid in search["selected_pmids"]),
        ])
        missing = [pmid for pmid in requested if pmid not in records or not records[pmid]["abstract"].strip()]
        added = {record["pmid"]: record for record in parse_pubmed_xml(client.fetch(missing)) if record["abstract"].strip()}
    for pmid in missing:
        if pmid in added:
            records[pmid] = added[pmid]

    raw = "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records.values()).encode()
    run = {
        "database": "PubMed",
        "retrieved_at_utc": datetime.now(UTC).isoformat(),
        "baseline_records_file": str(ABSTRACTS),
        "baseline_records_sha256": hashlib.sha256(baseline).hexdigest(),
        "baseline_record_count": baseline_count,
        "records_file": str(RECORDS),
        "records_sha256": hashlib.sha256(raw).hexdigest(),
        "record_count": len(records),
        "reference_pmids": list(REFERENCE_PMIDS),
        "added_or_updated_pmids": [pmid for pmid in missing if pmid in added],
        "missing_abstract_pmids": [pmid for pmid in missing if pmid not in added],
        "searches": searches,
    }
    with _locked_manifest(MANIFEST):
        runs = _load_manifest_runs(MANIFEST)
        _write_bytes(RECORDS, raw)
        _write_manifest_history(MANIFEST, [*runs, run])
    return {"baseline_records": baseline_count, "records": len(records), "new_or_updated_abstracts": len(added), "manifest": str(MANIFEST)}


if __name__ == "__main__":
    try:
        print(json.dumps(prepare(), indent=2))
    except (PubMedError, RetrievalError, OSError) as exc:
        print(f"Could not extend the PubMed corpus: {exc}", file=sys.stderr)
        raise SystemExit(1) from None
