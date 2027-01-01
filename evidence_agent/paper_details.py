"""Read licensed body passages only from papers shortlisted by their abstracts."""
import json
import re
from functools import cache
from pathlib import Path

import requests

from .bioasq import write_json
from .ingest import is_retracted
from .pmc import CC_LICENSES, DEFAULT_FULL_TEXT_RECORDS, PMCClient, PMCError
from .retrieval import _make_full_text_passages, reranker_text
from .topic_benchmark import ENRICHED

DETAIL_REQUEST = re.compile(
    r"\b(?:methods?|methodology|protocol|eligibility|inclusion|exclusion|subgroups?|"
    r"risk of bias|risk-of-bias|allocation concealment|supplementary|which tool|how (?:was|were).+measured)\b", re.I,
)
ARTICLE_CACHE = Path("data/cache/pmc/articles")


def _selected_records(path: Path, pmids) -> dict[str, dict]:
    if not path.is_file():
        return {}
    result = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            if record["pmid"] in pmids:
                result[record["pmid"]] = record
    return result


def paper_body_loader(index, *, online=False):
    """Load eligible body passages and report retractions for a tuple of shortlisted PMIDs."""
    @cache
    def bodies(pmids):
        selected = _selected_records(Path(index.index["records_file"]), pmids)
        for path in (DEFAULT_FULL_TEXT_RECORDS, ENRICHED):
            missing = [pid for pid, rec in selected.items() if not rec.get("full_text") and not is_retracted(rec)]
            if missing:
                for pid, rec in _selected_records(path, missing).items():
                    if is_retracted(rec):
                        selected[pid]["is_retracted"] = True
                    elif rec.get("full_text"):
                        selected[pid]["full_text"] = rec["full_text"]
        for pid, rec in selected.items():
            pmcid = rec.get("pmcid") or ""
            if rec.get("full_text") or is_retracted(rec) or not re.fullmatch(r"PMC[1-9][0-9]*", pmcid):
                continue
            path = ARTICLE_CACHE / f"{pid}-{pmcid}.json"
            if path.is_file():
                rec["full_text"] = json.loads(path.read_text())
            elif online:
                try:
                    with requests.Session() as session:
                        body, status = PMCClient(session).article(pid, pmcid)
                    if status == "retracted":
                        rec["is_retracted"] = True
                    if body:
                        write_json(path, body)
                        rec["full_text"] = body
                except PMCError:
                    continue
        eligible = {pid: rec for pid, rec in selected.items() if not is_retracted(rec)
                    and (rec.get("full_text") or {}).get("license") in CC_LICENSES}
        retracted = {pid for pid, rec in selected.items() if is_retracted(rec)}
        passages = _make_full_text_passages(eligible, index.model.tokenizer) if eligible else []
        return passages, retracted

    return bodies


def paper_reader(index, *, online=False):
    bodies = paper_body_loader(index, online=online)

    def expand(question, hits, limit):
        pmids = tuple(dict.fromkeys(hit["pmid"] for hit in hits))[:3]
        body, retracted = bodies(pmids)
        abstracts = [h for h in hits if h["pmid"] not in retracted]
        if not body:
            return abstracts
        candidates = {h["passage_id"]: h for h in [*abstracts, *body]}
        values = list(candidates.values())
        pairs = [(question, reranker_text(h, include_title=True)) for h in values]
        scores = index.reranker.predict(pairs, batch_size=16, show_progress_bar=False)
        ranked = sorted(zip(scores, values, strict=True), key=lambda pair: (-pair[0], pair[1]["passage_id"]))
        # Retain the best abstract as study context alongside the detail passages.
        chosen = {h["passage_id"]: h for h in abstracts[:1]}
        for score, hit in ranked:
            if len(chosen) >= limit:
                break
            chosen.setdefault(hit["passage_id"], {**hit, "score": float(score)})
        return list(chosen.values())
    return expand
