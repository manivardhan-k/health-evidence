"""Compare abstract and PMC-enriched retrieval on a fixed mixed-topic BioASQ sample."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

from dotenv import load_dotenv

from .bioasq import BIOASQ_MD5, BIOASQ_URL, STUDY_CACHE, _normalized, _pmid, _read_bioasq, _write_bytes, write_json
from .ingest import PubMedClient, PubMedError, _load_manifest_runs, _locked_manifest, _write_manifest_history, parse_pubmed_xml
from .pmc import PMCError, ingest_full_text
from .retrieval import DEFAULT_RECORDS, PassageSearch, RetrievalError, _embedding_text, _read_records

CACHE = Path("data/cache/topic-benchmark")
OUTPUT = Path("artifacts/topic-benchmark")
ABSTRACTS = CACHE / "abstracts.jsonl"
ENRICHED = CACHE / "enriched.jsonl"
MANIFEST = CACHE / "corpus_manifest.json"
ABSTRACT_INDEX = OUTPUT / "abstract-index"
ENRICHED_INDEX = OUTPUT / "enriched-index"
REPORT = OUTPUT / "report.json"
DEPTH = 60

# The four five-question topics are fresh. Blood pressure reuses three prior questions.
QUESTION_IDS = {
    "exercise": (
        "531d2aa5267d7dd053000003", "52e62bae98d0239505000015", "5361677c7d100faa09000008",
        "62532d42e764a53204000022", "5158644cd24251bc0500008e",
    ),
    "sleep": (
        "5720a8da0fd6f91b68000010", "58ede257eda5a57672000010", "5a981dd0fcd1d6a10c00002e",
        "60274a2a1cb411341a0000e2", "58a3160d60087bc10a00000a",
    ),
    "nutrition": (
        "533175add6d3ac6a3400003c", "5311bcc2e3eabad021000005", "572211540fd6f91b68000016",
        "62784f9756bf9aee6f00000a", "530cf57efe2466f70c000006",
    ),
    "diabetes": (
        "51406e6223fec90375000009", "58a22eb460087bc10a000001", "5a6f922fb750ff4455000059",
        "5321b4959b2d7acc7e000007", "58a0c09778275d0c4a000052",
    ),
    "blood pressure": (
        "52ecf2dd98d023950500002e", "52f65f372059c6d71c000027", "61f7cca7882a024a1000002b",
    ),
}
PUBMED_TOPICS = {
    "exercise": "exercise[MeSH Terms] OR physical activity[Title/Abstract] OR resistance training[Title/Abstract]",
    "sleep": "sleep wake disorders[MeSH Terms] OR sleep[Title/Abstract]",
    "nutrition": "diet[MeSH Terms] OR vitamins[MeSH Terms] OR dietary patterns[Title/Abstract]",
    "diabetes": "diabetes mellitus[MeSH Terms] OR type 2 diabetes[Title/Abstract]",
    "blood pressure": "hypertension[MeSH Terms] OR blood pressure[Title/Abstract]",
}


def _questions() -> list[dict]:
    dataset = {q["id"]: q for q in _read_bioasq(STUDY_CACHE)["questions"]}
    questions = []
    for topic, ids in QUESTION_IDS.items():
        for question_id in ids:
            item = dataset[question_id]
            snippets = dict.fromkeys(
                (_pmid(s["document"]), _normalized(s["text"]))
                for s in item.get("snippets", [])
                if s["beginSection"] != "title" and s["endSection"] != "title"
            )
            gold = [(pmid, text) for pmid, text in snippets if pmid and len(text.split()) >= 8]
            if not gold:
                raise RetrievalError(f"No labeled excerpts for BioASQ question {question_id}.")
            questions.append({"id": question_id, "topic": topic, "query": item["body"].strip(), "gold": gold})
    return questions


def prepare() -> dict:
    """Fetch independent search results and the expert-cited articles into an isolated corpus."""
    questions = _questions()
    source_pmids = sorted({pmid for q in questions for pmid, _ in q["gold"]})
    cholesterol_pmids = list(_read_records(DEFAULT_RECORDS.read_bytes()))[:100]

    load_dotenv()
    client = PubMedClient(os.getenv("NCBI_EMAIL", ""), os.getenv("NCBI_API_KEY"))
    searches = {}
    with client.session:
        for topic, terms in PUBMED_TOPICS.items():
            query = f"({terms}) AND (systematic review[pt] OR randomized controlled trial[pt]) AND english[lang]"
            ids, count, _ = client.search(query, 60)
            searches[topic] = {"query": query, "search_result_count": count, "selected_pmids": ids}
        pmids = list(dict.fromkeys([
            *cholesterol_pmids, *(pmid for search in searches.values() for pmid in search["selected_pmids"]),
            *source_pmids,
        ]))
        records = {record["pmid"]: record for record in parse_pubmed_xml(client.fetch(pmids))}

    raw = "".join(json.dumps(records[pmid], ensure_ascii=False) + "\n" for pmid in pmids if pmid in records).encode()
    run = {
        "database": "PubMed",
        "retrieved_at_utc": datetime.now(UTC).isoformat(),
        "records_file": str(ABSTRACTS),
        "records_sha256": hashlib.sha256(raw).hexdigest(),
        "records": len(records),
        "searches": searches,
        "cholesterol_records_requested": len(cholesterol_pmids),
        "expert_cited_records_requested": len(source_pmids),
        "missing_pmids": [pmid for pmid in pmids if pmid not in records],
    }
    with _locked_manifest(MANIFEST):
        runs = _load_manifest_runs(MANIFEST)
        _write_bytes(ABSTRACTS, raw)
        _write_manifest_history(MANIFEST, [*runs, run])
    print(f"Fetched {len(records)} mixed-topic PubMed records. Checking PMC licenses.", flush=True)
    enriched = ingest_full_text(ABSTRACTS, ENRICHED, manifest_path=MANIFEST)
    return {"pubmed_records": len(records), "pmc": enriched["status_counts"], "licenses": enriched["license_counts"]}


def _measure(index_dir: Path, records_path: Path, questions: list[dict]) -> dict:
    search = PassageSearch(index_dir)
    if search.index["records_sha256"] != hashlib.sha256(records_path.read_bytes()).hexdigest():
        raise RetrievalError(f"The index in {index_dir} belongs to a different corpus snapshot.")

    relevant_pmids = {pmid for q in questions for pmid, _ in q["gold"]}
    passages = defaultdict(list)
    rows = search._collection().get(include=["documents", "metadatas"])
    for passage_id, text, meta in zip(rows["ids"], rows["documents"], rows["metadatas"], strict=True):
        if meta["pmid"] in relevant_pmids:
            excerpt = _embedding_text(meta["heading"], text)
            passages[meta["pmid"]].append((passage_id, f" {_normalized(excerpt)} "))

    cases = []
    for question in questions:
        labels = defaultdict(set)
        for label_id, (pmid, excerpt) in enumerate(question["gold"]):
            for passage_id, text in passages[pmid]:
                if f" {excerpt} " in text:
                    labels[passage_id].add(label_id)

        ranked = [
            hit["passage_id"] for hit in search.rank_hybrid_candidates(question["query"], DEPTH, include_title=True)
        ]
        counts = {
            stage: len({label for passage_id in ids for label in labels.get(passage_id, ())})
            for stage, ids in (("indexed", labels), ("shortlist", ranked), ("top5", ranked[:5]), ("top10", ranked[:10]))
        }
        cases.append({
            "id": question["id"], "topic": question["topic"], "query": question["query"],
            "expert_excerpts": len(question["gold"]), "matched_excerpts": counts,
            "matching_passage_ids": sorted(labels), "candidate_count": len(ranked), "top10_ids": ranked[:10],
            "matched_top10_ids": [passage_id for passage_id in ranked[:10] if passage_id in labels],
        })

    def summarize(sample: list[dict]) -> dict:
        total = sum(case["expert_excerpts"] for case in sample)
        counts = {
            stage: {
                "matched_excerpts": sum(case["matched_excerpts"][stage] for case in sample),
                "questions_with_match": sum(case["matched_excerpts"][stage] > 0 for case in sample),
            }
            for stage in ("indexed", "shortlist", "top5", "top10")
        }
        return {"questions": len(sample), "expert_excerpts": total, **counts}

    topics = {topic: summarize([case for case in cases if case["topic"] == topic]) for topic in QUESTION_IDS}
    fresh = summarize([case for case in cases if case["topic"] != "blood pressure"])
    passed = fresh["top10"]["questions_with_match"] >= 16 and all(
        result["top10"]["questions_with_match"] >= 3 for topic, result in topics.items() if topic != "blood pressure"
    )
    return {"index": search.index, "fresh": fresh, "topics": topics, "stage_three_ready": passed, "cases": cases}


def run() -> dict:
    questions = _questions()
    abstracts = _read_records(ABSTRACTS.read_bytes())
    enriched = _read_records(ENRICHED.read_bytes())
    if abstracts.keys() != enriched.keys() or any(
        any(enriched[pmid].get(key) != value for key, value in record.items())
        for pmid, record in abstracts.items()
    ):
        raise RetrievalError("The abstract and enriched records describe different PubMed snapshots. Run prepare again.")
    results = {}
    for name, index_dir, records_path in (
        ("abstracts", ABSTRACT_INDEX, ABSTRACTS),
        ("enriched", ENRICHED_INDEX, ENRICHED),
    ):
        print(f"Scoring {name} on {len(questions)} BioASQ questions.", file=sys.stderr, flush=True)
        results[name] = _measure(index_dir, records_path, questions)
    report = {
        "source": BIOASQ_URL, "source_md5": BIOASQ_MD5,
        "candidate_depth_per_method": DEPTH, "reranker_uses_title": True,
        "readiness": "At least 16 of 20 fresh questions have an expert excerpt in the top ten, with at least 3 of 5 per fresh topic.",
        "metric": "Count each distinct expert excerpt once per question, matching its complete normalized text in a passage heading and text from the same PMID.",
        **results,
    }
    write_json(REPORT, report)
    return {
        name: {
            "fresh": report[name]["fresh"],
            "topics_top10": {topic: stats["top10"]["questions_with_match"] for topic, stats in report[name]["topics"].items()},
            "stage_three_ready": report[name]["stage_three_ready"],
        }
        for name in ("abstracts", "enriched")
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    args = parser.parse_args()
    try:
        result = prepare() if args.action == "prepare" else run()
    except (PubMedError, PMCError, RetrievalError, OSError) as exc:
        print(f"Topic benchmark failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
