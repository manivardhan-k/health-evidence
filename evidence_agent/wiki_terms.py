"""Local medical terminology and bibliography from revision-pinned Wikipedia pages."""

import argparse
import bz2
from collections.abc import Iterable
import json
from pathlib import Path
import re
from urllib.parse import quote
import xml.etree.ElementTree as ET

import requests

from .bioasq import write_json


CATALOG = Path("data/cache/wiki-terms/topics.json")
# Common names and abbreviations for unambiguous topics in the app's clinical collection.
TERMS = {
    "Hypertension": ("high blood pressure",),
    "Hypotension": ("low blood pressure",),
    "Hypercholesterolemia": ("high cholesterol", "high blood cholesterol"),
    "Type 2 diabetes": ("type 2 diabetes mellitus", "T2DM"),
    "Insomnia": ("sleeplessness",), "Sleep apnea": ("sleep apnoea",),
    "Atrial fibrillation": ("atrial fibrillation", "AFib"),
    "Osteoarthritis": ("osteoarthritis",), "Osteoporosis": ("osteoporosis",),
    "Sarcopenia": ("sarcopenia",), "Iron-deficiency anemia": ("iron deficiency anemia", "iron deficiency anaemia"),
    "Migraine": ("migraine",), "Menopause": ("menopause",), "Caffeine": ("caffeine",),
    "Mediterranean diet": ("Mediterranean diet",), "Resistance training": ("strength training",),
}
PMID = re.compile(r"\|\s*pmid\s*=\s*([1-9]\d{0,8})(?=\s*[|}])", re.I)


def read_export(source, wanted: set[str]) -> Iterable[tuple[str, dict]]:
    # Clear consumed pages so an English Wikipedia pages-articles dump can be streamed.
    events = iter(ET.iterparse(source, events=("start", "end")))
    _, root = next(events)
    namespace = root.tag.partition("}")[0]
    if not namespace.startswith("{http://www.mediawiki.org/xml/export-"):
        raise ValueError("Expected a MediaWiki XML export.")
    for event, page in events:
        if event != "end" or page.tag != namespace + "}page":
            continue
        title = page.findtext("{*}title", "")
        revision = page.find("{*}revision")
        if title in wanted and page.findtext("{*}ns") == "0" and revision is not None:
            rev = revision.findtext("{*}id", "")
            redirect = page.find("{*}redirect")
            text = revision.findtext("{*}text") or revision.findtext(".//{*}slot/{*}text", "")
            if rev.isascii() and rev.isdigit():
                yield title, {"revision": int(rev), "redirect": redirect.get("title") if redirect is not None else None,
                              "pmids": list(dict.fromkeys(PMID.findall(text)))}
        root.remove(page)


def build_catalog(dump: Path | None = None):
    topics = {}
    requested = set(TERMS)
    if dump:
        opener = bz2.open if dump.suffix == ".bz2" else open
        with opener(dump, "rb") as stream:
            topics.update(read_export(stream, requested))
        redirects = {t["redirect"] for t in topics.values() if t["redirect"]} - topics.keys()
        if redirects:
            with opener(dump, "rb") as stream:
                topics.update(read_export(stream, redirects))
    else:
        with requests.Session() as session:
            session.headers["User-Agent"] = "HealthEvidenceResearch/0.1 (local educational terminology catalog)"
            pending = sorted(requested)
            while pending:
                title = pending.pop(0)
                url = "https://en.wikipedia.org/wiki/Special:Export/" + quote(title.replace(" ", "_"), safe="")
                with session.get(url, timeout=30, stream=True) as response:
                    response.raise_for_status()
                    response.raw.decode_content = True
                    result = dict(read_export(response.raw, {title}))
                if title not in result:
                    raise ValueError(f"Missing Wikipedia page {title}")
                topics.update(result)
                target = result[title]["redirect"]
                if target and target not in topics and target not in pending:
                    pending.append(target)
    catalog = {}
    for title, aliases in TERMS.items():
        canonical = title
        visited = set()
        while canonical in topics and topics[canonical]["redirect"] and canonical not in visited:
            visited.add(canonical)
            canonical = topics[canonical]["redirect"]
        if canonical not in topics or canonical in visited:
            continue
        entry = topics[canonical]
        catalog[title] = {"title": canonical, "aliases": sorted({title, canonical, *aliases}),
                          "revision": entry["revision"], "pmids": entry["pmids"]}
    if set(catalog) != requested:
        raise ValueError("Missing requested pages: " + ", ".join(sorted(requested - catalog.keys())))
    write_json(CATALOG, catalog)
    return catalog


def topic_links(question: str, path: Path = CATALOG):
    try:
        catalog = json.loads(path.read_bytes())
        if not isinstance(catalog, dict):
            return []
        result = []
        for name in TERMS:
            topic = catalog.get(name, {})
            aliases = [a for a in (name, *TERMS[name]) if re.search(r"(?<!\w)" + re.escape(a) + r"(?!\w)", question, re.I)]
            if aliases and type(topic.get("revision")) is int and topic["revision"] > 0:
                ids = [p for p in topic["pmids"] if isinstance(p, str) and re.fullmatch(r"[1-9]\d{0,8}", p)]
                result.append({"name": name, "revision": topic["revision"], "pmids": ids[:3]})
        return result[:3]
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return []


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dump", type=Path, help="Local enwiki pages-articles XML or XML.bz2 dump")
    catalog = build_catalog(parser.parse_args().dump)
    print(f"{len(catalog)} topics and {len({p for t in catalog.values() for p in t['pmids']})} distinct cited PubMed records.")
