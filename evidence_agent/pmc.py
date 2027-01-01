"""Enrich the cached PubMed corpus with openly licensed PMC article bodies."""

from __future__ import annotations

import hashlib
import json
import re
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import parse_qs, urlsplit

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .ingest import (
    DEFAULT_MANIFEST, _load_manifest_runs, _locked_manifest, _write_manifest_history,
    parse_pubmed_xml,
)
from .retrieval import DEFAULT_RECORDS, _read_records

PMC_BUCKET = "https://pmc-oa-opendata.s3.amazonaws.com"
DEFAULT_FULL_TEXT_RECORDS = Path("data/cache/pmc/records.jsonl")
CC_LICENSES = {"CC0", "CC BY", "CC BY-SA", "CC BY-ND", "CC BY-NC", "CC BY-NC-SA", "CC BY-NC-ND"}
OMIT_FROM_PROSE = {"fig", "fig-group", "table-wrap", "table-wrap-group", "supplementary-material", "ref-list", "fn-group"}
XLINK_HREF = "{http://www.w3.org/1999/xlink}href"


class PMCError(RuntimeError):
    """A problem loading text from the PMC Cloud Service."""


def _prose(node: ET.Element) -> str:
    # Keep inline formatting text and the tail after an omitted object.
    parts = [node.text or ""]
    for child in node:
        tag = child.tag.rsplit("}", 1)[-1]
        if tag not in OMIT_FROM_PROSE:
            value = _prose(child)
            parts.append(f" {value} " if tag in {"p", "list", "list-item"} else value)
        parts.append(child.tail or "")
    return "".join(parts)


def _body_sections(node: ET.Element, heading: str = "Body") -> Iterator[dict[str, str]]:
    paragraphs = []
    for child in node:
        tag = child.tag.rsplit("}", 1)[-1]
        if tag in {"sec", "boxed-text"}:
            if paragraphs:
                yield {"heading": heading, "text": " ".join(paragraphs)}
                paragraphs = []
            title = child.find("{*}title")
            label = " ".join(_prose(title).split()) if title is not None else ""
            yield from _body_sections(child, label or heading)
        elif tag in {"p", "list"}:
            paragraph = " ".join(_prose(child).split())
            if paragraph:
                paragraphs.append(paragraph)
    if paragraphs:
        yield {"heading": heading, "text": " ".join(paragraphs)}


class PMCClient:
    def __init__(self, session: requests.Session) -> None:
        self.session = session

    def _get(self, key: str = "", *, params: dict[str, str] | None = None) -> bytes | None:
        try:
            response = self.session.get(f"{PMC_BUCKET}/{key}", params=params, timeout=20, allow_redirects=False)
            if key and response.status_code == 404:
                return None
            response.raise_for_status()
        except requests.RequestException as exc:
            raise PMCError(f"PMC Cloud request failed for {key or params['prefix']}.") from exc
        if response.status_code != 200:
            raise PMCError(f"Unexpected HTTP {response.status_code} from PMC Cloud.")
        return response.content

    def _versions(self, pmcid: str) -> Iterator[int]:
        params = {"list-type": "2", "prefix": f"{pmcid}.", "delimiter": "/"}
        while True:
            try:
                result = ET.fromstring(self._get(params=params))
            except ET.ParseError as exc:
                raise PMCError(f"PMC Cloud returned an invalid version list for {pmcid}.") from exc
            if not result.tag.endswith("}ListBucketResult"):
                raise PMCError(f"PMC Cloud returned an unexpected version list for {pmcid}.")
            for prefix in result.findall("{*}CommonPrefixes/{*}Prefix"):
                match = re.fullmatch(rf"{pmcid}\.([1-9][0-9]*)/", prefix.text or "")
                if match:
                    yield int(match[1])
            if result.findtext("{*}IsTruncated") != "true":
                return
            token = result.findtext("{*}NextContinuationToken")
            if not token:
                raise PMCError(f"PMC Cloud returned an incomplete version list for {pmcid}.")
            params["continuation-token"] = token

    def article(self, pmid: str, pmcid: str) -> tuple[dict | None, str]:
        versions = list(self._versions(pmcid))
        if not versions:
            return None, "unavailable_in_pmc_cloud"

        eligible = []
        for version in versions:
            version_id = f"{pmcid}.{version}"
            raw = self._get(f"{version_id}/{version_id}.json")
            if raw is None:
                continue
            try:
                metadata = json.loads(raw)
            except ValueError as exc:
                raise PMCError(f"Invalid PMC metadata for {version_id}.") from exc
            if not isinstance(metadata, dict) or (metadata.get("pmcid"), metadata.get("version")) != (pmcid, version):
                raise PMCError(f"PMC Cloud metadata did not match {version_id}.")
            if metadata.get("pmid") is not None and str(metadata["pmid"]) != pmid:
                continue
            if metadata.get("is_retracted") is True:
                return None, "retracted"
            license_code = metadata.get("license_code")
            if metadata.get("is_pmc_openaccess") is True and isinstance(license_code, str) and license_code in CC_LICENSES:
                eligible.append(metadata)

        if not eligible:
            return None, "no_matching_cc_license"

        # A larger version number alone does not distinguish manuscripts from published versions.
        eligible.sort(key=lambda meta: (meta.get("is_manuscript") is not False, -meta["version"]))
        for metadata in eligible:
            version_id = f"{pmcid}.{metadata['version']}"
            key = f"{version_id}/{version_id}.xml"
            link = urlsplit(metadata.get("xml_url") or "")
            digest = parse_qs(link.query).get("md5", [""])[0]
            if (link.scheme, link.netloc, link.path) != ("s3", "pmc-oa-opendata", f"/{key}"):
                continue
            xml = self._get(key)
            if xml is None:
                continue
            if hashlib.md5(xml, usedforsecurity=False).hexdigest() != digest:
                raise PMCError(f"PMC Cloud XML checksum did not match the metadata for {version_id}.")
            try:
                article = ET.fromstring(xml)
            except ET.ParseError as exc:
                raise PMCError(f"Cannot read PMC JATS XML for {version_id}.") from exc
            body = article.find("{*}body")
            sections = list(_body_sections(body)) if body is not None else []
            if sections:
                result = {
                    "source": "NLM PubMed Central",
                    "pmcid": pmcid,
                    "pmc_version": metadata["version"],
                    "pmc_url": f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/",
                    "license": metadata["license_code"],
                    "xml_url": f"{PMC_BUCKET}/{key}",
                    "xml_md5": digest,
                    "is_retracted": metadata.get("is_retracted") is True,
                    "sections": sections,
                }
                license_element = article.find("{*}front/{*}article-meta/{*}permissions/{*}license")
                if license_element is not None and license_element.get(XLINK_HREF):
                    result["license_url"] = license_element.attrib[XLINK_HREF]
                return result, "downloaded"
        return None, "no_usable_body"


def ingest_full_text(
    records_path: Path = DEFAULT_RECORDS,
    output_path: Path = DEFAULT_FULL_TEXT_RECORDS,
    *,
    limit: int | None = None,
    manifest_path: Path = DEFAULT_MANIFEST,
) -> dict:
    """Write a separate enriched record snapshot and append its import receipt."""
    if limit is not None and limit < 1:
        raise PMCError("Provide a positive full-text limit.")
    xml_path = records_path.with_name("efetch.xml")
    if output_path.resolve() in {p.resolve() for p in (records_path, xml_path, manifest_path)}:
        raise PMCError("Choose a separate output file for the enriched records.")
    try:
        raw = records_path.read_bytes()
    except FileNotFoundError as exc:
        raise PMCError(f"No records at {records_path}. Run ingest first.") from exc
    records = _read_records(raw)
    if not records:
        raise PMCError(f"No PubMed records in {records_path}.")

    known_ids = {}
    if any("pmcid" not in record for record in records.values()):
        if xml_path.exists():
            known_ids = {record["pmid"]: record["pmcid"] for record in parse_pubmed_xml(xml_path.read_bytes())}
        elif all("pmcid" not in record for record in records.values()):
            raise PMCError("This records file predates PMC IDs. Use its cached efetch.xml or rerun ingest.")
    candidates = []
    for pmid, record in records.items():
        pmcid = record.get("pmcid", known_ids.get(pmid))
        record.pop("full_text", None)
        if isinstance(pmcid, str) and re.fullmatch(r"PMC[1-9][0-9]*", pmcid):
            record["pmcid"] = pmcid
            candidates.append((pmid, pmcid))

    counts, licenses = Counter(), Counter()
    downloaded_pmids = []
    selected = candidates[:limit]
    with requests.Session() as session:
        retry = Retry(total=2, backoff_factor=0.5, status_forcelist=(429, 500, 502, 503, 504), raise_on_status=False)
        session.mount(PMC_BUCKET, HTTPAdapter(max_retries=retry))
        client = PMCClient(session)
        for pmid, pmcid in selected:
            full_text, status = client.article(pmid, pmcid)
            counts[status] += 1
            if status == "retracted":
                records[pmid]["is_retracted"] = True
            if full_text is not None:
                records[pmid]["full_text"] = full_text
                licenses[full_text["license"]] += 1
                downloaded_pmids.append(pmid)

    run = {
        "database": "PMC",
        "source": "NLM PubMed Central",
        "retrieved_at_utc": datetime.now(UTC).isoformat(),
        "input_records_file": str(records_path),
        "input_records_sha256": hashlib.sha256(raw).hexdigest(),
        "input_record_count": len(records),
        "records_with_pmcid": len(candidates),
        "selected_pmids": [pmid for pmid, _ in selected],
        "downloaded_pmids": downloaded_pmids,
        "status_counts": dict(counts),
        "license_counts": dict(licenses),
        "records_file": str(output_path),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with _locked_manifest(manifest_path):
        if records_path.read_bytes() != raw:
            raise PMCError("The PubMed records changed during the download. Run ingest-full-text again.")
        runs = _load_manifest_runs(manifest_path)
        with TemporaryDirectory(dir=output_path.parent) as directory:
            output = Path(directory) / output_path.name
            with output.open("w", encoding="utf-8", newline="\n") as stream:
                for record in records.values():
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            output.replace(output_path)
        _write_manifest_history(manifest_path, [*runs, run])
    return run
