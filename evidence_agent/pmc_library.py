"""Build an abstract-first, locally searchable collection of licensed clinical papers."""

import argparse
from collections import Counter
from datetime import UTC, datetime
import hashlib
import json
import os
from pathlib import Path
import re

from dotenv import load_dotenv
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .bioasq import _write_bytes, write_json
from .ingest import PubMedClient, _locked_manifest, is_retracted, parse_pubmed_xml
from .paper_details import ARTICLE_CACHE
from .pmc import DEFAULT_FULL_TEXT_RECORDS, PMC_BUCKET, PMCClient, PMCError
from .retrieval import build_index
from .topic_benchmark import ENRICHED


LIBRARY = Path("data/cache/pmc-library")
LIBRARY_INDEX = Path("artifacts/pmc-library")
LICENSES = {"CC BY", "CC0"}
WORDS_PER_PAGE = 300
TOPICS = re.compile(
    r"\b(?:exercise|training|diet\w*|nutrition\w*|physical activity|walk\w*|sleep|insomnia|melatonin|"
    r"diabet\w*|blood pressure|hypertension|cholesterol|cardiovasc\w*|cardiac|aerobic|endurance|"
    r"cognitive|depression|anxiety|fatigue|fish|sodium|obesity|weight|lipid\w*|vitamin\w*|migraine|"
    r"knee|osteoarthritis|bone|osteoporosis|menopause|iron|arthritis|pain|stroke|muscle|frailty|"
    r"balance|falls?|pulmonary rehabilitation|coffee|caffeine)\b", re.I,
)
QUERY = ("(exercise[ti] OR diet[ti] OR sleep[ti] OR walking[ti] OR hypertension[ti] OR diabetes[ti] OR osteoarthritis[ti]) "
         "AND (randomized controlled trial[pt] OR systematic review[pt]) AND humans[mh] "
         'AND "pubmed pmc"[sb] NOT retracted publication[pt]')


def candidate_records():
    discovery = LIBRARY / f"pubmed-{hashlib.sha256(QUERY.encode()).hexdigest()[:12]}.json"
    if not discovery.is_file():
        load_dotenv()
        client = PubMedClient(os.getenv("NCBI_EMAIL", ""), os.getenv("NCBI_API_KEY"))
        try:
            ids, total, _ = client.search(QUERY, 2400)
            records = parse_pubmed_xml(client.fetch(ids))
        finally:
            client.session.close()
        write_json(discovery, {"query": QUERY, "matches": total, "records": records,
                               "retrieved_at": datetime.now(UTC).isoformat()})
    records = {}
    excluded = set()
    paths = [DEFAULT_FULL_TEXT_RECORDS, ENRICHED, Path("data/cache/public/records.jsonl"),
             *sorted(Path("data/cache/live_pubmed/indexes").glob("*/records.jsonl"))]
    def consider(record):
        pid, pmcid = record["pmid"], record.get("pmcid") or ""
        if is_retracted(record):
            excluded.add(pid)
        elif record.get("abstract") and re.fullmatch(r"PMC[1-9][0-9]*", pmcid) and TOPICS.search(record["title"]):
            if pid not in records or record.get("full_text"):
                records[pid] = record
    for path in paths:
        if path.is_file():
            with path.open() as stream:
                for line in stream:
                    consider(json.loads(line))
    for record in json.loads(discovery.read_bytes())["records"]:
        consider(record)
    return [rec for pid, rec in records.items() if pid not in excluded]


def build_library(pages: int) -> dict:
    if pages < 1:
        raise ValueError("Choose a positive page target.")
    progress_file = LIBRARY / "progress.json"
    progress = json.loads(progress_file.read_bytes()) if progress_file.exists() else {}
    skips = progress.get("skipped", {})
    records, counts, words = [], Counter(), 0
    candidates = candidate_records()
    def save():
        write_json(progress_file, {"articles": len(records), "body_words": words, "target_pages": pages,
                                   "eligible_candidates": len(candidates), "skipped": skips})
    with requests.Session() as session:
        session.mount(PMC_BUCKET, HTTPAdapter(max_retries=Retry(total=2, backoff_factor=1,
                      status_forcelist=(429, 500, 502, 503, 504))))
        client = PMCClient(session)
        for i, rec in enumerate(candidates):
            pid, pmcid = rec["pmid"], rec["pmcid"]
            key = f"{pid}-{pmcid}"
            if key in skips:
                continue
            path = ARTICLE_CACHE / f"{key}.json"
            body = rec.get("full_text") or (json.loads(path.read_bytes()) if path.is_file() else None)
            if not body:
                try:
                    body, status = client.article(pid, pmcid)
                except PMCError:
                    counts["request_errors"] += 1  # Transient failures can be retried on a later run.
                    continue
                if not body:
                    skips[key] = status
                    continue
            if body.get("is_retracted") or body.get("license") not in LICENSES or not body.get("sections"):
                skips[key] = "ineligible"
                continue
            if not path.exists():
                write_json(path, body)
            records.append({k: v for k, v in rec.items() if k != "full_text"})
            words += sum(len(section["text"].split()) for section in body["sections"])
            counts[body["license"]] += 1
            if len(records) % 25 == 0:
                save()
                print(f"{len(records)} articles, {words:,} body words ({i + 1} candidates checked)", flush=True)
            if words >= pages * WORDS_PER_PAGE:
                break
    save()
    if not records:
        raise ValueError("No eligible clinical papers were found.")
    raw = "".join(json.dumps(rec, ensure_ascii=False) + "\n" for rec in records).encode()
    digest = hashlib.sha256(raw).hexdigest()
    snapshot = LIBRARY / f"abstracts-{digest[:16]}.jsonl"
    _write_bytes(snapshot, raw)
    index = build_index(snapshot, LIBRARY_INDEX)
    result = {"articles": len(records), "body_words": words, "words_per_page": WORDS_PER_PAGE,
              "page_equivalents": round(words / WORDS_PER_PAGE, 1), "target_pages": pages,
              "target_reached": words >= pages * WORDS_PER_PAGE, "license_counts": {k: counts[k] for k in sorted(LICENSES)},
              "request_errors": counts["request_errors"], "abstract_passages": index["passages"],
              "abstracts": str(snapshot), "abstracts_sha256": digest, "body_directory": str(ARTICLE_CACHE),
              "completed_at": datetime.now(UTC).isoformat()}
    write_json(LIBRARY_INDEX / "library.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pages", type=int, default=10000)
    with _locked_manifest(LIBRARY / "build"):
        print(json.dumps(build_library(parser.parse_args().pages), indent=2))
