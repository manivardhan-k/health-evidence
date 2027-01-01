"""Download and normalize PubMed search results."""

from __future__ import annotations

import fcntl
import json
import os
import time
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, date, datetime
from email.utils import parsedate_to_datetime
from itertools import batched
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import requests

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
TOOL_NAME = "healthcare_evidence_agent"
DEFAULT_CACHE_DIR = Path("data/cache/pubmed")
DEFAULT_MANIFEST = Path("data/corpus_manifest.json")
REQUEST_INTERVAL_SECONDS = 1.0
FETCH_BATCH_SIZE = 500
REQUEST_CLOCK = DEFAULT_CACHE_DIR.parent / ".ncbi-request"
RETRYABLE_STATUS = {429, 500, 502, 503, 504}
MAX_AUTOMATIC_WAIT = 30
PUBMED_RECORD_VERSION = 3
RETRACTION_TYPES = {"Retracted Publication", "Retraction Notice", "Retraction of Publication"}


class PubMedError(RuntimeError):
    """An error returned while requesting or parsing PubMed data."""


def _retry_delay(header: str, attempt: int) -> float:
    if header:
        try:
            return max(0.0, float(int(header)))
        except ValueError:
            try:
                return max(0.0, parsedate_to_datetime(header).timestamp() - time.time())
            except (ValueError, TypeError, OverflowError, OSError, AttributeError):
                pass
    return float(2 ** (attempt + 1))


def _text(element: ET.Element | None) -> str:
    if element is None:
        return ""
    return "".join(element.itertext()).strip()


def _publication_date(article: ET.Element) -> str | None:
    pub_date = article.find(".//JournalIssue/PubDate")
    if pub_date is None:
        pub_date = article.find(".//PubMedPubDate[@PubStatus='pubmed']")
    if pub_date is None:
        return None

    year = _text(pub_date.find("Year"))
    month = _text(pub_date.find("Month"))
    day = _text(pub_date.find("Day"))
    if year:
        pieces = [year]
        if month:
            pieces.append(month)
        if day:
            pieces.append(day)
        return "-".join(pieces)
    medline_date = _text(pub_date.find("MedlineDate"))
    return medline_date or None


def is_retracted(record: dict) -> bool:
    full_text = record.get("full_text")
    return (
        record.get("is_retracted") is True
        or not RETRACTION_TYPES.isdisjoint(record.get("publication_types") or [])
        or (isinstance(full_text, dict) and full_text.get("is_retracted") is True)
    )


def _parse_article_set(xml_content: bytes) -> ET.Element:
    try:
        root = ET.fromstring(xml_content)
    except ET.ParseError as exc:
        raise PubMedError("PubMed returned XML that could not be parsed.") from exc
    if root.tag != "PubmedArticleSet" or any(child.tag.upper() == "ERROR" for child in root):
        raise PubMedError("PubMed returned an error or an unexpected article response.")
    return root


def parse_pubmed_xml(xml_content: bytes) -> list[dict[str, Any]]:
    """Convert an EFetch PubMed XML response into JSON-friendly records."""
    root = _parse_article_set(xml_content)
    records: list[dict[str, Any]] = []
    for article in root.findall("PubmedArticle"):
        pmid = _text(article.find("MedlineCitation/PMID"))
        if not pmid:
            continue
        doi = _text(article.find("PubmedData/ArticleIdList/ArticleId[@IdType='doi']"))
        if not doi:
            doi = next((_text(node) for node in article.findall("MedlineCitation/Article/ELocationID[@EIdType='doi']")
                        if node.get("ValidYN") != "N" and _text(node)), "")
        pmcid = _text(article.find("PubmedData/ArticleIdList/ArticleId[@IdType='pmc']"))

        abstract_parts: list[str] = []
        for part in article.findall(".//Abstract/AbstractText"):
            value = _text(part)
            if not value:
                continue
            label = part.attrib.get("Label") or part.attrib.get("NlmCategory")
            abstract_parts.append(f"{label}: {value}" if label else value)

        publication_types = [
            _text(item)
            for item in article.findall(".//PublicationTypeList/PublicationType")
            if _text(item)
        ]
        groups = [
            _text(name)
            for name in article.findall("MedlineCitation/Article/AuthorList/Author/CollectiveName")
            if _text(name)
        ]
        mesh_terms = [
            _text(item) for item in article.findall("MedlineCitation/MeshHeadingList/MeshHeading/DescriptorName")
            if _text(item)
        ]
        retraction_link = any(
            link.get("RefType") in {"RetractionIn", "RetractionOf", "RetractedandRepublishedIn"}
            for link in article.findall("MedlineCitation/CommentsCorrectionsList/CommentsCorrections")
        )
        records.append(
            {
                "pmid": pmid,
                "pmcid": pmcid or None,
                "doi": doi or None,
                "title": _text(article.find(".//ArticleTitle")),
                "abstract": "\n".join(abstract_parts),
                "publication_date": _publication_date(article),
                "publication_types": publication_types,
                **({"collective_authors": groups} if groups else {}),
                "mesh_terms": mesh_terms,
                **({"is_retracted": True} if retraction_link else {}),
                "pubmed_url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
            }
        )
    return records


class PubMedClient:
    def __init__(self, email: str, api_key: str | None = None) -> None:
        if not email.strip():
            raise PubMedError(
                "Set NCBI_EMAIL in .env to a contact email before downloading."
            )
        self.email = email.strip()
        self.api_key = api_key.strip() if api_key and api_key.strip() else None
        self.session = requests.Session()

    def _request(self, utility: str, params: dict[str, str], *, post: bool = False) -> bytes:
        request_params = {
            **params,
            "tool": TOOL_NAME,
            "email": self.email,
        }
        if self.api_key:
            request_params["api_key"] = self.api_key

        url = f"{EUTILS}/{utility}.fcgi"
        for attempt in range(3):
            with _locked_manifest(REQUEST_CLOCK):
                try:
                    wait = float(REQUEST_CLOCK.read_text(encoding="ascii")) - time.time()
                except (FileNotFoundError, ValueError):
                    wait = 0
                if wait > MAX_AUTOMATIC_WAIT:
                    raise PubMedError(f"PubMed requested a pause. Try again in about {int(wait) + 1} seconds.")
                if wait > 0:
                    time.sleep(wait)
                try:
                    if post:
                        response = self.session.post(url, data=request_params, timeout=30)
                    else:
                        response = self.session.get(url, params=request_params, timeout=30)
                except requests.RequestException as exc:
                    delay = _retry_delay("", attempt)
                    REQUEST_CLOCK.write_text(str(time.time() + max(delay, REQUEST_INTERVAL_SECONDS)), encoding="ascii")
                    if attempt == 2:
                        # Request URLs can contain the contact email and key.
                        raise PubMedError("PubMed request failed or timed out.") from exc
                    continue

                status = response.status_code
                retryable = status in RETRYABLE_STATUS
                delay = _retry_delay(response.headers.get("Retry-After", ""), attempt) if retryable else 0
                REQUEST_CLOCK.write_text(str(time.time() + max(delay, REQUEST_INTERVAL_SECONDS)), encoding="ascii")
                if response.ok:
                    return response.content
                if not retryable or attempt == 2 or delay > MAX_AUTOMATIC_WAIT:
                    message = f"PubMed request failed (HTTP {status})."
                    if retryable:
                        message += f" Try again in about {int(max(delay, REQUEST_INTERVAL_SECONDS)) + 1} seconds."
                    raise PubMedError(message)

    def search(self, query: str, limit: int) -> tuple[list[str], int, bytes]:
        raw = self._request(
            "esearch",
            {
                "db": "pubmed",
                "term": query,
                "retmax": str(limit),
                "sort": "relevance",
                "retmode": "xml",
            },
        )
        try:
            root = ET.fromstring(raw)
            if root.tag != "eSearchResult" or root.find("ERROR") is not None:
                raise ValueError("unexpected ESearch response")
            count = int(_text(root.find("Count")))
            pmids = [_text(item) for item in root.findall(".//IdList/Id")]
        except (ET.ParseError, ValueError) as exc:
            raise PubMedError("PubMed search response could not be parsed.") from exc
        return pmids, count, raw

    def fetch(self, pmids: list[str]) -> bytes:
        """Fetch groups of PMIDs with POST and return a single XML article set."""
        if not pmids:
            return b"<?xml version='1.0' encoding='UTF-8'?>\n<PubmedArticleSet />\n"

        total_batches = (len(pmids) + FETCH_BATCH_SIZE - 1) // FETCH_BATCH_SIZE
        combined = ET.Element("PubmedArticleSet")
        for number, batch in enumerate(batched(pmids, FETCH_BATCH_SIZE), start=1):
            try:
                raw = self._request(
                    "efetch",
                    {"db": "pubmed", "id": ",".join(batch), "retmode": "xml"},
                    post=True,
                )
                articles = _parse_article_set(raw)
            except PubMedError as exc:
                raise PubMedError(f"EFetch batch {number} of {total_batches} failed. {exc}") from exc

            if total_batches == 1:
                return raw
            combined.extend(articles)
        return ET.tostring(combined, encoding="utf-8", xml_declaration=True)


def _load_manifest_runs(path: Path) -> list[dict[str, Any]]:
    try:
        content = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise PubMedError(f"Cannot read the existing run history in {path}.") from exc

    if isinstance(content, dict):
        runs = content.get("runs")
        if isinstance(runs, list) and all(isinstance(run, dict) for run in runs):
            return runs
        legacy_fields = {"query", "retrieved_at_utc", "selected_pmids"}
        if "runs" not in content and legacy_fields <= content.keys():
            return [content]
    raise PubMedError(f"Unexpected run history format in {path}.")


def _write_manifest_history(path: Path, runs: list[dict[str, Any]]) -> None:
    # Write the complete JSON to a temporary file before replacing the manifest.
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary_path = Path(directory) / path.name
        temporary_path.write_text(
            json.dumps({"runs": runs}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        temporary_path.replace(path)


@contextmanager
def _locked_manifest(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(f".{path.name}.lock")
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def ingest(
    query: str,
    limit: int = 10,
    *,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    manifest_path: Path = DEFAULT_MANIFEST,
) -> dict[str, Any]:
    """Search PubMed, save the latest records, and add the run to the manifest."""
    if not query.strip():
        raise PubMedError("Provide a non-empty PubMed query.")
    if limit < 1 or limit > 10_000:
        raise PubMedError("Limit must be between 1 and 10,000.")

    from dotenv import load_dotenv

    load_dotenv()
    client = PubMedClient(
        email=os.getenv("NCBI_EMAIL", ""),
        api_key=os.getenv("NCBI_API_KEY"),
    )

    with client.session:
        pmids, result_count, search_xml = client.search(query.strip(), limit)
        pmids = list(dict.fromkeys(pmids))
        fetch_xml = client.fetch(pmids)
    records = parse_pubmed_xml(fetch_xml)

    # Keep records in the order returned by ESearch, while removing any duplicate PMID.
    by_pmid = {record["pmid"]: record for record in records}
    ordered_records = [by_pmid[pmid] for pmid in pmids if pmid in by_pmid]
    missing_pmids = [pmid for pmid in pmids if pmid not in by_pmid]
    missing_abstract_pmids = [
        record["pmid"] for record in ordered_records if not record["abstract"]
    ]

    records_path = cache_dir / "records.jsonl"
    run = {
        "query": query.strip(),
        "snapshot_date": date.today().isoformat(),
        "retrieved_at_utc": datetime.now(UTC).isoformat(),
        "database": "PubMed",
        "search_result_count": result_count,
        "requested_limit": limit,
        "selected_pmids": pmids,
        "fetched_record_count": len(ordered_records),
        "missing_record_pmids": missing_pmids,
        "missing_abstract_pmids": missing_abstract_pmids,
        "records_file": str(records_path),
    }

    with _locked_manifest(manifest_path):
        runs = _load_manifest_runs(manifest_path)

        cache_dir.mkdir(parents=True, exist_ok=True)
        (cache_dir / "esearch.xml").write_bytes(search_xml)
        (cache_dir / "efetch.xml").write_bytes(fetch_xml)
        with records_path.open("w", encoding="utf-8", newline="\n") as stream:
            for record in ordered_records:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")

        runs.append(run)
        _write_manifest_history(manifest_path, runs)
    return run
