"""Build claim–passage pairs from the labeled SciFact release."""

from __future__ import annotations

import hashlib
import io
import json
import tarfile
from collections import Counter
from pathlib import Path
from statistics import median

import requests

from .bioasq import _normalized, _write_bytes, write_json
from .retrieval import MODEL_NAME, MODEL_REVISION, PASSAGE_TOKENS, _load_model, _split_section
from .verifier import VERDICT_LABELS, VerificationError

DEFAULT_DATA = Path("data/cache/scifact")
ARCHIVE_URL = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
ARCHIVE_SHA256 = "11c621288d41ac144d29b13b0f8503b3820b7d6e8b1f6ff24dff335c196d76be"
DEFAULT_SEED = 73
SPLITS = ("train", "validation", "heldout")
SCIFACT_LABELS = {"SUPPORT": "SUPPORTED", "CONTRADICT": "CONTRADICTED"}
# This SciFact paper also appears in the project's saved public-answer audit.
PUBLIC_AUDIT_PAPERS = {13466622}


def _scifact_rows(data_dir: Path) -> dict[str, list[dict]]:
    path = data_dir / "data.tar.gz"
    if path.exists():
        raw = path.read_bytes()
    else:
        try:
            response = requests.get(ARCHIVE_URL, timeout=(5, 60))
            response.raise_for_status()
            raw = response.content
        except requests.RequestException as exc:
            raise VerificationError("Could not download the official SciFact archive.") from exc
    if hashlib.sha256(raw).hexdigest() != ARCHIVE_SHA256:
        raise VerificationError(f"The SciFact archive does not match the pinned release at {path}.")
    if not path.exists():
        _write_bytes(path, raw)
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as archive:
        # Read the three labeled files directly, without extracting archive paths.
        return {
            key: [json.loads(line) for line in archive.extractfile(f"data/{key}.jsonl") if line.strip()]
            for key in ("corpus", "claims_train", "claims_dev")
        }


def _cited_papers(claim: dict) -> set[int]:
    return set(claim["cited_doc_ids"]) | {int(paper) for paper in claim["evidence"]}


def _paper_chunks(paper: dict, tokenizer) -> tuple[list[str], list[tuple[str, int]]]:
    sentences = [" ".join(sentence.split()) for sentence in paper["abstract"]]
    passages = list(_split_section(" ".join(sentences).strip(), "", tokenizer))
    return sentences, [(passage, len(tokenizer(passage)["input_ids"])) for passage in passages]


def _make_pairs(claims: list[dict], get_chunks, excluded_papers: set[int]) -> tuple[list[dict], dict]:
    pairs = []
    omitted_rationales = 0
    omitted_papers = 0
    for claim in claims:
        for paper_id in sorted(_cited_papers(claim)):
            if paper_id in excluded_papers:
                omitted_papers += 1
                continue
            title, sentences, chunks = get_chunks(paper_id)
            evidence = claim["evidence"].get(str(paper_id), ())
            windows = {}
            for rationale in evidence:
                ids = rationale["sentences"]
                if not ids or any(index < 0 or index >= len(sentences) for index in ids):
                    raise VerificationError(f"Invalid SciFact rationale for claim {claim['id']}.")
                rationale_sentences = [sentences[index] for index in ids]
                matching = [
                    index for index, (text, _) in enumerate(chunks)
                    if all(sentence and sentence in text for sentence in rationale_sentences)
                ]
                if not matching:
                    omitted_rationales += 1
                for index in matching:
                    label = SCIFACT_LABELS[rationale["label"]]
                    previous = windows.setdefault(index, (label, ids))
                    if previous[0] != label:
                        raise VerificationError(f"Conflicting SciFact labels for claim {claim['id']}.")
            if not evidence and chunks:
                # Match the same passage budget and use only cited abstracts without annotated evidence.
                index = max(range(len(chunks)), key=lambda i: chunks[i][1])
                windows[index] = ("INSUFFICIENT", [])

            for index, (label, rationale_ids) in sorted(windows.items()):
                text, tokens = chunks[index]
                pairs.append({
                    "claim_id": claim["id"], "paper_id": paper_id, "title": title,
                    "statement": claim["claim"], "passage": text, "label": label,
                    "passage_index": index, "passage_tokens": tokens, "rationale_sentence_ids": rationale_ids,
                })
    return pairs, {"rationales_without_complete_passage": omitted_rationales, "excluded_claim_paper_pairs": omitted_papers}


def _training_groups(pairs: list[dict]) -> list[int]:
    # Connected pairs share a claim or a paper and stay on the same side of the split.
    parents = list(range(len(pairs)))

    def root(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    owner = {}
    for index, pair in enumerate(pairs):
        for key in (("claim", _normalized(pair["statement"])), ("paper", _normalized(pair["title"]))):
            parents[root(index)] = root(owner.setdefault(key, index))
    return [root(index) for index in range(len(pairs))]


def prepare_scifact(data_dir: Path = DEFAULT_DATA, seed: int = DEFAULT_SEED) -> dict:
    from sklearn.model_selection import StratifiedGroupKFold

    source = _scifact_rows(data_dir)
    corpus = {paper["doc_id"]: paper for paper in source["corpus"]}
    heldout_claims = source["claims_dev"]
    heldout_ids = {claim["id"] for claim in heldout_claims}
    heldout_text = {_normalized(claim["claim"]) for claim in heldout_claims}
    heldout_papers = {paper for claim in heldout_claims for paper in _cited_papers(claim)}
    excluded_titles = {_normalized(corpus[paper]["title"]) for paper in heldout_papers | PUBLIC_AUDIT_PAPERS}
    excluded_papers = {paper_id for paper_id, paper in corpus.items() if _normalized(paper["title"]) in excluded_titles}
    train_claims = [
        claim for claim in source["claims_train"]
        if claim["id"] not in heldout_ids and _normalized(claim["claim"]) not in heldout_text
    ]

    tokenizer = _load_model(local_files_only=True).tokenizer
    paper_chunks = {}

    def chunks(paper_id: int):
        if paper_id not in paper_chunks:
            paper = corpus[paper_id]
            paper_chunks[paper_id] = (paper["title"], *_paper_chunks(paper, tokenizer))
        return paper_chunks[paper_id]

    candidates, train_omitted = _make_pairs(train_claims, chunks, excluded_papers)
    heldout, test_omitted = _make_pairs(heldout_claims, chunks, set())
    fold = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    train_ids, validation_ids = next(fold.split(candidates, [row["label"] for row in candidates], _training_groups(candidates)))
    partitions = {
        "train": [candidates[index] for index in train_ids],
        "validation": [candidates[index] for index in validation_ids],
        "heldout": heldout,
    }

    summaries = {}
    for split, rows in partitions.items():
        raw = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()
        labels = Counter(row["label"] for row in rows)
        if set(labels) != set(VERDICT_LABELS):
            raise VerificationError(f"SciFact {split} does not have all three verifier labels.")
        summaries[split] = {
            "pairs": len(rows), "claims": len({row["claim_id"] for row in rows}),
            "papers": len({row["paper_id"] for row in rows}), "labels": dict(labels),
            "median_passage_tokens": {
                label: median(row["passage_tokens"] for row in rows if row["label"] == label)
                for label in VERDICT_LABELS
            },
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
        _write_bytes(data_dir / f"{split}.jsonl", raw)
    manifest = {
        "dataset": "SciFact", "archive_url": ARCHIVE_URL, "archive_sha256": ARCHIVE_SHA256,
        "seed": seed, "passage_tokens": PASSAGE_TOKENS, "tokenizer": {"model": MODEL_NAME, "revision": MODEL_REVISION},
        "heldout_source": "claims_dev.jsonl",
        "duplicate_heldout_claims_excluded": len(source["claims_train"]) - len(train_claims),
        "public_audit_papers_excluded": sorted(PUBLIC_AUDIT_PAPERS),
        "omissions": {"training_candidates": train_omitted, "heldout": test_omitted},
        "splits": summaries,
    }
    write_json(data_dir / "manifest.json", manifest)
    return manifest


def read_pairs(data_dir: Path, *splits: str) -> tuple[dict, dict[str, list[dict]]]:
    try:
        manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
        by_split = {}
        for split in splits:
            raw = (data_dir / f"{split}.jsonl").read_bytes()
            if hashlib.sha256(raw).hexdigest() != manifest["splits"][split]["sha256"]:
                raise VerificationError(f"SciFact {split} does not match its manifest. Run prepare-scifact again.")
            by_split[split] = [json.loads(line) for line in raw.splitlines() if line.strip()]
        return manifest, by_split
    except (OSError, ValueError, KeyError) as exc:
        raise VerificationError(f"Could not read prepared SciFact data at {data_dir}. Run prepare-scifact first.") from exc
