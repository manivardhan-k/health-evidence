"""Prepare a cardiovascular passage retrieval benchmark from expert labels."""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlparse

import requests
from dotenv import load_dotenv

from .ingest import PubMedClient, parse_pubmed_xml
from .retrieval import DEFAULT_RECORDS, RetrievalError, _load_model, _make_passages, _read_records

STUDY_CACHE = Path("data/cache/retrieval-study")
BIOASQ_URL = "https://zenodo.org/records/7655130/files/training11b.json?download=1"
BIOASQ_MD5 = "fc1fe03831b69157c82a746337c00712"
SEED = 73
LIPIDS = re.compile(
    r"\b(?:cholesterol|ldl|low[- ]density lipoprotein|dyslipid\w*|hyperlipid\w*|"
    r"hypercholester\w*|statins?|pcsk9|evolocumab|inclisiran|ezetimibe|bempedoic)\b", re.I,
)
CARDIO = re.compile(
    r"\b(?:atheroscleros\w*|atherosclerotic|cardiovascular|coronary (?:artery|heart) disease|"
    r"myocardial infarction|blood pressure|hypertensi\w*|heart failure|atrial fibrillation|"
    r"cardiomyopathy|isch[ae]+mic stroke|cerebrovascular)\b", re.I,
)


def _write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temporary:
        pending = Path(temporary) / path.name
        pending.write_bytes(data)
        pending.replace(path)


def write_json(path: Path, value: dict) -> None:
    _write_bytes(path, (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))


def _read_bioasq(cache_dir: Path) -> dict:
    path = cache_dir / "bioasq11.json"
    if path.exists():
        raw = path.read_bytes()
    else:
        response = requests.get(BIOASQ_URL, timeout=90)
        response.raise_for_status()
        raw = response.content
    # Match the checksum supplied by the dataset authors on Zenodo.
    if hashlib.md5(raw).hexdigest() != BIOASQ_MD5:
        raise RetrievalError("BioASQ 11b does not match the published checksum.")
    if not path.exists():
        _write_bytes(path, raw)
    return json.loads(raw)


def _pmid(url: str) -> str:
    value = urlparse(url).path.rstrip("/").rsplit("/", 1)[-1]
    return value if value.isdecimal() else ""


def _normalized(text: str) -> str:
    # Match exact word sequences while tolerating whitespace and punctuation differences.
    tokens = re.findall(r"\w+|[<>≥≤]", unicodedata.normalize("NFKC", text).casefold())
    return " ".join(tokens)


def _selected_questions(data: dict) -> list[dict]:
    selected = []
    for item in data["questions"]:
        query = item["body"].strip()
        if not (LIPIDS.search(query) or CARDIO.search(query)):
            continue
        snippets = [
            {"pmid": _pmid(snippet["document"]), "text": snippet["text"]}
            for snippet in item.get("snippets", [])
            if snippet["beginSection"] == snippet["endSection"] == "abstract"
            and _pmid(snippet["document"])
            and len(_normalized(snippet["text"]).split()) >= 8
        ]
        if snippets:
            reference_pmids = {_pmid(url) for url in item.get("documents", [])} - {""}
            reference_pmids.update(s["pmid"] for s in snippets)
            selected.append({
                "id": item["id"], "query": query, "lipid_question": bool(LIPIDS.search(query)),
                "reference_pmids": sorted(reference_pmids), "snippets": snippets,
            })
    return selected


def _assign_splits(questions: list[dict]) -> None:
    """Keep questions with any shared reference PMID together."""
    parents = list(range(len(questions)))

    def group(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    owners = {}
    for index, question in enumerate(questions):
        keys = ["question:" + _normalized(question["query"]), *question["reference_pmids"]]
        for key in keys:
            first = owners.setdefault(key, index)
            parents[group(index)] = group(first)

    components = defaultdict(list)
    for index, question in enumerate(questions):
        components[group(index)].append(question)
    rng = random.Random(SEED)
    for lipid in (True, False):
        groups = [g for g in components.values() if any(q["lipid_question"] for q in g) == lipid]
        rng.shuffle(groups)
        train_end, validation_end = round(len(groups) * 0.6), round(len(groups) * 0.8)
        for index, related in enumerate(groups):
            split = "train" if index < train_end else "validation" if index < validation_end else "test"
            for question in related:
                question["split"] = split


def prepare_study(records_path: Path = DEFAULT_RECORDS, cache_dir: Path = STUDY_CACHE) -> dict:
    cache_dir.mkdir(parents=True, exist_ok=True)
    raw = records_path.read_bytes()
    current = _read_records(raw)
    questions = _selected_questions(_read_bioasq(cache_dir))
    _assign_splits(questions)
    gold_pmids = {snippet["pmid"] for q in questions for snippet in q["snippets"]}
    missing = sorted(pid for pid in gold_pmids if pid not in current or not current[pid]["abstract"].strip())

    # Store the benchmark sources separately from the user's corpus and ingest manifest.
    if missing:
        key = hashlib.sha256(",".join(missing).encode()).hexdigest()[:16]
        efetch_path = cache_dir / f"benchmark-pubmed-{key}.xml"
        if efetch_path.exists():
            xml = efetch_path.read_bytes()
        else:
            load_dotenv()
            client = PubMedClient(os.getenv("NCBI_EMAIL", ""), os.getenv("NCBI_API_KEY"))
            with client.session:
                xml = client.fetch(missing)
            _write_bytes(efetch_path, xml)
        for record in parse_pubmed_xml(xml):
            if record["pmid"] in gold_pmids and record["abstract"].strip():
                current[record["pmid"]] = record

    passages = _make_passages(current, _load_model(local_files_only=True).tokenizer)
    by_pmid = defaultdict(list)
    for passage in passages:
        by_pmid[passage["pmid"]].append((passage["passage_id"], " " + _normalized(passage["text"]) + " "))

    # A passage earns a gold label only when it contains the complete expert snippet.
    for question in questions:
        question["matched_passage_ids"] = sorted({
            passage_id
            for snippet in question["snippets"]
            for passage_id, text in by_pmid[snippet["pmid"]]
            if " " + _normalized(snippet["text"]) + " " in text
        })

    pmids_by_split = {
        split: {pid for q in questions if q["split"] == split for pid in q["reference_pmids"]}
        for split in ("train", "validation", "test")
    }
    split_pmids = list(pmids_by_split.values())
    if any(a & b for i, a in enumerate(split_pmids) for b in split_pmids[i + 1:]):
        raise RetrievalError("BioASQ splits share reference papers.")

    blocked = pmids_by_split["validation"] | pmids_by_split["test"]
    weak_pairs = [
        {"pmid": pid, "query": r["title"], "text": r["abstract"]}
        for pid, r in _read_records(raw).items()
        if pid not in blocked and r["title"].strip() and r["abstract"].strip()
    ]
    summary = {
        "source": BIOASQ_URL, "source_md5": BIOASQ_MD5, "seed": SEED,
        "current_records_sha256": hashlib.sha256(raw).hexdigest(),
        "abstracts": sum(bool(r["abstract"].strip()) for r in current.values()),
        "passages": len(passages), "title_pairs": len(weak_pairs),
        "excluded_holdout_pmids": len(blocked),
        "matched_questions": {
            split: sum(q["split"] == split and bool(q["matched_passage_ids"]) for q in questions)
            for split in pmids_by_split
        },
        "matched_lipid_questions": {
            split: sum(q["split"] == split and q["lipid_question"] and bool(q["matched_passage_ids"]) for q in questions)
            for split in pmids_by_split
        },
        "selected_questions": len(questions),
    }
    write_json(cache_dir / "benchmark.json", {
        "summary": summary, "questions": questions, "passages": passages, "title_pairs": weak_pairs,
    })
    return summary
