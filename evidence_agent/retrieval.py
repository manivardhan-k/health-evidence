"""Split cached articles into searchable passages."""

from __future__ import annotations

import fcntl
import hashlib
import json
import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from .ingest import DEFAULT_CACHE_DIR, is_retracted

DEFAULT_RECORDS = DEFAULT_CACHE_DIR / "records.jsonl"
DEFAULT_INDEX = Path("artifacts/retrieval")
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
RERANKER_NAME = "cross-encoder/ms-marco-MiniLM-L6-v2"
RERANKER_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
CANDIDATES_PER_METHOD = 20
SEARCH_METHODS = ("vector", "tfidf", "hybrid")
PASSAGE_TOKENS = 200
INDEX_VERSION = 2
BM25_K1 = 1.5
BM25_B = 0.75

SECTION = re.compile(r"^([A-Z][A-Z0-9 /&(),.'-]{0,78}):\s+(.+)$")
# An abbreviated comparison often precedes a capitalized arm or another
# estimate. Breaking there can make a cited sentence end mid-comparison.
SENTENCE_BREAK = re.compile(r"(?<=[.!?])(?<!\b(?i:vs|no)\.)(?<!\b(?i:vs|no)\s\.)\s+(?=[A-Z0-9])")


class RetrievalError(RuntimeError):
    """An input or index problem that the CLI can report to the user."""


def _embedding_text(heading: str, text: str) -> str:
    return f"{heading}: {text}" if heading else text


def reranker_text(passage: dict, *, include_title: bool) -> str:
    text = _embedding_text(passage["heading"], passage["text"])
    if include_title and passage["title"]:
        return f"{passage['title']}\n{text}"
    return text


def _split_section(text: str, heading: str, tokenizer: Any) -> Iterator[str]:
    """Yield original text slices within the token budget, including heading overhead."""
    prefix_length = len(_embedding_text(heading, ""))
    while text:
        encoded = tokenizer(
            _embedding_text(heading, text), truncation=False,
            return_offsets_mapping=True, verbose=False,
        )
        if len(encoded["input_ids"]) <= PASSAGE_TOKENS:
            yield text
            return

        # Leave room for the closing [SEP]. Offsets refer to the original characters.
        token_end = encoded["offset_mapping"][PASSAGE_TOKENS - 2][1] - prefix_length
        sentence_ends = [
            match.start() for match in SENTENCE_BREAK.finditer(text)
            if match.start() <= token_end
        ]
        end = sentence_ends[-1] if sentence_ends else text.rfind(" ", 0, token_end + 1)
        if end <= 0:
            end = token_end

        # Cutting inside a word can change its tokens, so check the actual slice too.
        while end > 0:
            piece = text[:end].rstrip()
            token_count = len(tokenizer(_embedding_text(heading, piece))["input_ids"])
            if piece and token_count <= PASSAGE_TOKENS:
                break
            end -= 1
        if end <= 0:
            raise RetrievalError("Could not split a section within the passage token budget.")
        yield piece
        text = text[end:].lstrip()


def _make_passages(records: dict[str, dict], tokenizer: Any) -> list[dict]:
    passages = []
    for pmid, record in records.items():
        position = 0
        heading = ""
        for line in record["abstract"].splitlines():
            text = line.strip()
            if not text:
                continue
            section = SECTION.fullmatch(text)
            if section:
                heading, text = section.groups()
            for piece in _split_section(text, heading, tokenizer):
                position += 1
                passages.append({
                    "passage_id": f"{pmid}:{position:03d}",
                    "pmid": pmid,
                    "title": record["title"],
                    "heading": heading,
                    "pubmed_url": record["pubmed_url"],
                    "text": piece,
                })
    return passages


def _make_full_text_passages(records: dict[str, dict], tokenizer: Any) -> list[dict]:
    passages = []
    for pmid, record in records.items():
        article = record.get("full_text")
        if article is None:
            continue
        fields = ("source", "pmcid", "pmc_url", "license", "xml_url", "xml_md5")
        if (
            not isinstance(article, dict)
            or not all(isinstance(article.get(field), str) and article[field] for field in fields)
            or not isinstance(article.get("pmc_version"), int)
            or not isinstance(article.get("sections"), list)
            or not article["sections"]
        ):
            raise RetrievalError(f"Invalid PMC full-text record for PMID {pmid}. Run ingest-full-text again.")

        provenance = {field: article[field] for field in fields}
        version = article["pmc_version"]
        provenance.update(pmc_version=version, is_retracted=article.get("is_retracted") is True)
        if isinstance(article.get("license_url"), str) and article["license_url"]:
            provenance["license_url"] = article["license_url"]

        position = 0
        for section in article["sections"]:
            if (
                not isinstance(section, dict)
                or not isinstance(section.get("heading"), str)
                or not isinstance(section.get("text"), str)
                or not section["text"].strip()
            ):
                raise RetrievalError(f"Invalid PMC section for PMID {pmid}. Run ingest-full-text again.")
            heading = section["heading"]
            for piece in _split_section(section["text"], heading, tokenizer):
                position += 1
                passages.append({
                    "passage_id": f"{pmid}:pmc:{version}:{position:03d}",
                    "pmid": pmid,
                    "title": record["title"],
                    "heading": heading,
                    "pubmed_url": record["pubmed_url"],
                    "text": piece,
                    **provenance,
                })
    return passages


def _read_records(raw: bytes) -> dict[str, dict]:
    records = {}
    for line_number, line in enumerate(raw.splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            fields = ("pmid", "title", "abstract", "pubmed_url")
            if not isinstance(record, dict) or not all(
                isinstance(record.get(field), str) for field in fields
            ) or not record["pmid"]:
                raise ValueError("invalid PubMed record")
        except ValueError as exc:
            raise RetrievalError(f"Invalid PubMed record on JSONL line {line_number}.") from exc
        records.setdefault(record["pmid"], record)
    return records


def _load_model(*, local_files_only: bool = False):
    from sentence_transformers import SentenceTransformer

    try:
        return SentenceTransformer(
            MODEL_NAME, revision=MODEL_REVISION, device="cpu",
            local_files_only=local_files_only,
        )
    except OSError as exc:
        if local_files_only:
            raise RetrievalError("Cannot load the local MiniLM model. Run index to cache it.") from exc
        raise


def reranker_trainable_parameters(model) -> dict:
    last_block = f"bert.encoder.layer.{len(model.bert.encoder.layer) - 1}."
    return {
        name: parameter for name, parameter in model.named_parameters()
        if name.startswith((last_block, "classifier."))
    }


def _apply_reranker_checkpoint(reranker, checkpoint: Path) -> None:
    import torch
    from safetensors import SafetensorError, safe_open

    parameters = reranker_trainable_parameters(reranker.transformers_model)
    try:
        with safe_open(str(checkpoint), framework="pt", device="cpu") as saved:
            metadata = saved.metadata() or {}
            if metadata.get("model") != RERANKER_NAME or metadata.get("revision") != RERANKER_REVISION:
                raise RetrievalError("The checkpoint belongs to a different reranker revision.")
            if set(saved.keys()) != parameters.keys():
                raise RetrievalError("The checkpoint does not contain the expected reranker parameters.")
            weights = {name: saved.get_tensor(name) for name in parameters}
    except (OSError, SafetensorError) as exc:
        raise RetrievalError(f"Cannot read the reranker checkpoint at {checkpoint}.") from exc

    if any(parameters[name].shape != weight.shape for name, weight in weights.items()):
        raise RetrievalError("The checkpoint has unexpected reranker weight shapes.")
    with torch.no_grad():
        for name, weight in weights.items():
            parameters[name].copy_(weight.to(parameters[name].device))


def _load_reranker(*, device: str = "cpu", checkpoint: Path | None = None):
    from sentence_transformers import CrossEncoder

    options = {
        "revision": RERANKER_REVISION,
        "device": device,
        "model_kwargs": {"use_safetensors": True},
        "token": False,
    }
    try:
        reranker = CrossEncoder(RERANKER_NAME, local_files_only=True, **options)
    except OSError:
        reranker = CrossEncoder(RERANKER_NAME, **options)
    if checkpoint is not None:
        _apply_reranker_checkpoint(reranker, checkpoint)
    return reranker


def _chroma_client(index_dir: Path):
    import chromadb
    from chromadb.config import Settings

    return chromadb.PersistentClient(
        path=str((index_dir / "chroma").resolve()),
        settings=Settings(anonymized_telemetry=False),
    )


@contextmanager
def _locked_index(index_dir: Path):
    with (index_dir / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def build_index(records_path: Path = DEFAULT_RECORDS, index_dir: Path = DEFAULT_INDEX) -> dict:
    try:
        raw = records_path.read_bytes()
    except FileNotFoundError as exc:
        raise RetrievalError(f"No records at {records_path}. Run ingest first.") from exc
    records = _read_records(raw)
    eligible = {pmid: record for pmid, record in records.items() if not is_retracted(record)}
    if not any(record["abstract"].strip() or record.get("full_text") for record in eligible.values()):
        raise RetrievalError("The input has no eligible abstracts or PMC article bodies to index.")

    model = _load_model()
    abstracts = _make_passages(eligible, model.tokenizer)
    full_text = _make_full_text_passages(eligible, model.tokenizer)
    passages = abstracts + full_text
    indexed_pmids = {passage["pmid"] for passage in passages}
    source_hash = hashlib.sha256(raw).hexdigest()
    # The same corpus and splitting rules use the same collection and passage IDs.
    index_key = hashlib.sha256(
        f"{source_hash}:{INDEX_VERSION}:{MODEL_REVISION}:{PASSAGE_TOKENS}".encode()
    ).hexdigest()[:32]
    index = {
        "index_version": INDEX_VERSION,
        "collection": f"pubmed-{index_key}",
        "records_file": str(records_path),
        "records_sha256": source_hash,
        "model": MODEL_NAME,
        "model_revision": MODEL_REVISION,
        "max_passage_tokens": PASSAGE_TOKENS,
        "unique_records": len(records),
        "indexed_papers": len(indexed_pmids),
        "excluded_retracted_papers": len(records) - len(eligible),
        "skipped_missing_abstract": len(eligible) - len(indexed_pmids),
        "passages": len(passages),
    }
    if full_text:
        index.update(
            abstract_passages=len(abstracts),
            full_text_passages=len(full_text),
            full_text_papers=len({passage["pmid"] for passage in full_text}),
        )

    index_dir.mkdir(parents=True, exist_ok=True)
    with _locked_index(index_dir):
        client = _chroma_client(index_dir)
        collection = client.get_or_create_collection(
            name=index["collection"], embedding_function=None,
            configuration={"hnsw": {"space": "cosine"}},
        )
        for start in range(0, len(passages), 256):
            batch = passages[start:start + 256]
            texts = [_embedding_text(p["heading"], p["text"]) for p in batch]
            vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
            collection.upsert(
                ids=[p["passage_id"] for p in batch],
                documents=[p["text"] for p in batch],
                metadatas=[{key: value for key, value in p.items() if key not in {"passage_id", "text"}}
                           for p in batch],
                embeddings=vectors.tolist(),
            )
        if collection.count() != len(passages):
            raise RetrievalError("The saved passage count differs from the input. Check the index.")

        with TemporaryDirectory(dir=index_dir) as directory:
            summary = Path(directory) / "index.json"
            summary.write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
            summary.replace(index_dir / "index.json")
    return index


def _apply_bm25_weights(matrix) -> None:
    """Weight the nonzero term counts in a sparse document matrix in place."""
    import numpy as np

    lengths = np.asarray(matrix.sum(axis=1)).ravel()
    document_frequency = matrix.getnnz(axis=0)
    idf = np.log1p((matrix.shape[0] - document_frequency + 0.5) / (document_frequency + 0.5))
    length_penalty = BM25_K1 * (1 - BM25_B + BM25_B * lengths / lengths.mean())
    normalizers = np.repeat(length_penalty, np.diff(matrix.indptr))
    counts = matrix.data
    matrix.data = idf[matrix.indices] * (counts * (BM25_K1 + 1)) / (counts + normalizers)


class PassageSearch:
    """Search one saved corpus with vectors, keywords, or both and a reranker."""

    def __init__(self, index_dir: Path, *, reranker_checkpoint: Path | None = None):
        self.index_dir = index_dir
        try:
            self.index = json.loads((index_dir / "index.json").read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise RetrievalError(f"No index at {index_dir}. Run index first.") from exc
        except (UnicodeError, json.JSONDecodeError) as exc:
            raise RetrievalError(f"Cannot read the index metadata at {index_dir}.") from exc
        if (
            not isinstance(self.index, dict)
            or self.index.get("index_version") not in (1, INDEX_VERSION)
            or self.index.get("model_revision") != MODEL_REVISION
        ):
            raise RetrievalError("The index uses a different model or format. Run index again.")
        records_file = self.index.get("records_file")
        if not isinstance(records_file, str) or not records_file or not self.index.get("records_sha256"):
            raise RetrievalError("The index is missing its corpus metadata. Run index again.")
        records_path = Path(records_file)
        legacy = self.index["index_version"] == 1
        if records_path.is_file():
            raw = records_path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != self.index["records_sha256"]:
                raise RetrievalError(f"The records at {records_path} changed after indexing. Rebuild {index_dir}.")
            if legacy and any(is_retracted(record) for record in _read_records(raw).values()):
                self.index = build_index(records_path, index_dir)
        elif legacy:
            raise RetrievalError(f"The older index needs its original records at {records_path} to check retractions.")
        self.model = None
        self.keyword_indexes = {}
        self.reranker = None
        self.reranker_checkpoint = reranker_checkpoint
        self.abstract_ids: list[str] | None = None

    def _collection(self):
        return _chroma_client(self.index_dir).get_collection(
            name=self.index["collection"], embedding_function=None,
        )

    def restrict_to_abstracts(self) -> None:
        """Select papers by their abstracts even when this index also contains body passages."""
        with _locked_index(self.index_dir):
            ids = self._collection().get(include=[])["ids"]
        self.abstract_ids = [pid for pid in ids if ":pmc:" not in pid]
        self.keyword_indexes.clear()

    def _vector_search(self, query: str, top_k: int) -> list[dict]:
        if self.abstract_ids == []:
            return []
        if self.model is None:
            self.model = _load_model(local_files_only=True)
        vector = self.model.encode([query], normalize_embeddings=True, show_progress_bar=False)
        with _locked_index(self.index_dir):
            matches = self._collection().query(
                ids=self.abstract_ids, query_embeddings=vector.tolist(),
                n_results=min(top_k, len(self.abstract_ids) if self.abstract_ids is not None else self.index["passages"]),
                include=["documents", "metadatas", "distances"],
            )
        return [
            {"passage_id": pid, "text": text, **metadata, "score": 1.0 - distance}
            for pid, text, metadata, distance in zip(
                matches["ids"][0], matches["documents"][0],
                matches["metadatas"][0], matches["distances"][0], strict=True,
            )
        ]

    def _keyword_search(self, query: str, top_k: int, method: str) -> list[dict]:
        from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

        if self.abstract_ids == []:
            return []
        if method not in ("tfidf", "bm25"):
            raise RetrievalError(f"Unknown keyword search method: {method}.")
        if method not in self.keyword_indexes:
            with _locked_index(self.index_dir):
                rows = self._collection().get(ids=self.abstract_ids, include=["documents", "metadatas"])
            passages = [
                {"passage_id": pid, "text": text, **metadata}
                for pid, text, metadata in zip(
                    rows["ids"], rows["documents"], rows["metadatas"], strict=True,
                )
            ]
            # Include title, heading, and text so study names and populations match lexically.
            token_pattern = r"(?u)\b\w+\b"
            vectorizer = (
                CountVectorizer(token_pattern=token_pattern, dtype=float)
                if method == "bm25"
                else TfidfVectorizer(ngram_range=(1, 2), token_pattern=token_pattern)
            )
            matrix = vectorizer.fit_transform([
                reranker_text(p, include_title=True) for p in passages
            ])
            if method == "bm25":
                _apply_bm25_weights(matrix)
            self.keyword_indexes[method] = vectorizer, matrix, passages

        vectorizer, matrix, passages = self.keyword_indexes[method]
        query_terms = vectorizer.transform([query])
        if method == "bm25":
            query_terms.data.fill(1.0)
        scores = (matrix @ query_terms.T).toarray().ravel()
        ranking = sorted(range(len(passages)), key=lambda i: (-scores[i], passages[i]["passage_id"]))
        return [{**passages[i], "score": float(scores[i])} for i in ranking[:top_k] if scores[i] > 0]

    def get_paper_passages(self, pmid: str) -> list[dict]:
        """Fetch all indexed passages belonging to one PubMed ID, in passage order."""
        if not pmid:
            return []
        with _locked_index(self.index_dir):
            rows = self._collection().get(
                where={"pmid": str(pmid)},
                include=["documents", "metadatas"],
            )
        passages = [
            {"passage_id": pid, "text": text, **metadata}
            for pid, text, metadata in zip(
                rows["ids"], rows["documents"], rows["metadatas"], strict=True,
            )
        ]
        if self.abstract_ids is not None:
            passages = [hit for hit in passages if ":pmc:" not in hit["passage_id"]]
        return sorted(passages, key=lambda hit: hit["passage_id"])

    def _expand_top_paper_context(self, selected: list[dict], top_k: int) -> list[dict]:
        """Include a missing intro/conclusion sibling for the top-ranked paper when helpful."""
        if not selected or top_k < 4:
            return selected
        top_pmid = selected[0].get("pmid")
        if not top_pmid:
            return selected
        selected_ids = {hit["passage_id"] for hit in selected}
        siblings = [
            hit for hit in self.get_paper_passages(top_pmid)
            if hit["passage_id"] not in selected_ids and ":pmc:" not in hit["passage_id"]
        ]
        if not siblings:
            return selected

        # Prefer the first passage (usually population/objective) or CONCLUSIONS chunk.
        def priority(hit: dict) -> tuple[int, str]:
            heading = (hit.get("heading") or "").upper()
            if "CONCLUSION" in heading:
                return (0, hit["passage_id"])
            if hit["passage_id"].endswith(":001") or "OBJECTIVE" in heading or "METHOD" in heading:
                return (1, hit["passage_id"])
            return (2, hit["passage_id"])

        best_sibling = sorted(siblings, key=priority)[0]
        if priority(best_sibling)[0] > 1:
            return selected
        sibling_hit = {**best_sibling, "score": selected[0].get("score", 0.0) - 0.01, "sibling_context": True}
        if len(selected) < top_k:
            return [*selected, sibling_hit]
        # Replace the lowest-scoring passage only if it belongs to a different paper.
        for idx in range(len(selected) - 1, 0, -1):
            if selected[idx].get("pmid") != top_pmid:
                updated = list(selected)
                updated[idx] = sibling_hit
                return updated
        return selected

    def rank_hybrid_candidates(
        self, query: str, candidate_k: int = CANDIDATES_PER_METHOD, *, include_title: bool = False,
        keyword_method: str = "tfidf",
    ) -> list[dict]:
        """Combine both candidate lists and score each original passage against the query."""
        query = query.strip()
        if not query or candidate_k < 1:
            raise RetrievalError("Provide a query and a positive candidate count.")

        candidates = {}
        for hit in self._vector_search(query, candidate_k) + self._keyword_search(query, candidate_k, keyword_method):
            candidates.setdefault(hit["passage_id"], hit)
        if not candidates:
            return []

        if self.reranker is None:
            self.reranker = _load_reranker(checkpoint=self.reranker_checkpoint)
        pairs = [
            (query, reranker_text(hit, include_title=include_title))
            for hit in candidates.values()
        ]
        scores = self.reranker.predict(pairs, batch_size=16, show_progress_bar=False)
        ranked = [
            {**hit, "score": float(score)}
            for hit, score in zip(candidates.values(), scores, strict=True)
        ]
        return sorted(ranked, key=lambda hit: (-hit["score"], hit["passage_id"]))

    def rank_sentences(self, query: str, sentences: list[str]) -> list[str]:
        if not sentences:
            return []
        if self.reranker is None:
            self.reranker = _load_reranker(checkpoint=self.reranker_checkpoint)
        scores = self.reranker.predict([(query, s) for s in sentences], batch_size=8, show_progress_bar=False)
        return [s for s, _ in sorted(zip(sentences, scores, strict=True), key=lambda row: -row[1])]

    def search_multi(
        self,
        queries: list[str],
        top_k: int = 5,
        *,
        candidate_k: int = CANDIDATES_PER_METHOD,
        include_title: bool = True,
        expand_siblings: bool = True,
        keyword_method: str = "tfidf",
        preferred_pmid: str | None = None,
    ) -> list[dict]:
        """Retrieve across multiple planned queries, rerank, and optionally enrich top-paper context."""
        cleaned = [q.strip() for q in queries if q and q.strip()]
        if not cleaned or top_k < 1 or candidate_k < 1:
            raise RetrievalError("Provide at least one query and positive top-k and candidate counts.")
        primary = cleaned[0]
        if len(cleaned) == 1 and not preferred_pmid:
            hits = self.rank_hybrid_candidates(
                primary, max(top_k, candidate_k), include_title=include_title, keyword_method=keyword_method,
            )[:top_k]
            return self._expand_top_paper_context(hits, top_k) if expand_siblings else hits

        candidates: dict[str, dict] = {}
        sub_budget = max(top_k, candidate_k // 2)
        for idx, query in enumerate(cleaned):
            depth = max(candidate_k, top_k) if idx == 0 else sub_budget
            for hit in self._vector_search(query, depth) + self._keyword_search(query, depth, keyword_method):
                candidates.setdefault(hit["passage_id"], hit)
        # An article can match by byline alone. Give its actual results a
        # chance even when neither candidate search found the result section.
        if preferred_pmid:
            for hit in self.get_paper_passages(preferred_pmid):
                candidates.setdefault(hit["passage_id"], hit)
        if not candidates:
            return []

        if self.reranker is None:
            self.reranker = _load_reranker(checkpoint=self.reranker_checkpoint)
        candidate_list = list(candidates.values())
        texts = [reranker_text(hit, include_title=include_title) for hit in candidate_list]
        primary_scores = self.reranker.predict(
            [(primary, text) for text in texts], batch_size=16, show_progress_bar=False,
        )
        best_scores = [float(score) for score in primary_scores]

        # Score secondary facet queries against the pool so multi-part questions cover each facet.
        for secondary in cleaned[1:]:
            sec_scores = self.reranker.predict(
                [(secondary, text) for text in texts], batch_size=16, show_progress_bar=False,
            )
            for idx, score in enumerate(sec_scores):
                best_scores[idx] = max(best_scores[idx], float(score))

        ranked = sorted(
            ({**hit, "score": score} for hit, score in zip(candidate_list, best_scores, strict=True)),
            key=lambda hit: (-hit["score"], hit["passage_id"]),
        )
        if preferred_pmid:
            # Keep the semantic order within each tier. Do not change the
            # cross-encoder score or discard competing reports.
            def priority(hit):
                if hit["pmid"] != preferred_pmid:
                    return 2
                return 0 if re.match(r"results?|findings|outcomes?", hit.get("heading", ""), re.I) else 1
            ranked.sort(key=priority)
        ranked = ranked[:top_k]
        return self._expand_top_paper_context(ranked, top_k) if expand_siblings else ranked

    def search(
        self, query: str, top_k: int = 5, method: str = "vector", *,
        candidate_k: int = CANDIDATES_PER_METHOD, include_title: bool = False,
    ) -> list[dict]:
        query = query.strip()
        if not query or top_k < 1:
            raise RetrievalError("Provide a query and a positive top-k value.")
        if method == "tfidf":
            return self._keyword_search(query, top_k, method)
        if method == "vector":
            return self._vector_search(query, top_k)
        if method == "hybrid":
            if candidate_k < 1:
                raise RetrievalError("Provide a positive candidate count.")
            return self.rank_hybrid_candidates(
                query, max(candidate_k, top_k), include_title=include_title,
            )[:top_k]
        raise RetrievalError(f"Unknown search method: {method}.")
