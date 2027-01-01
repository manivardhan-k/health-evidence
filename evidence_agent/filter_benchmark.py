"""Compare candidate retrieval and reranking on the saved BioASQ benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from safetensors.torch import load_file
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .bioasq import STUDY_CACHE, write_json
from .reranker_study import REPORT_DIR, _load_cross_encoder, _rank_cases
from .retrieval import MODEL_NAME, MODEL_REVISION, RetrievalError, _load_model, reranker_text
from .retrieval_study import STUDY_OUTPUT, _device, _encode, _load_encoder, _restore

MEDCPT = "ncbi/MedCPT-Cross-Encoder"
MEDCPT_REVISION = "71caf65d4927987813984f54c284405a13fcca49"
CUTOFFS = (5, 10, 15)
BASELINE = "pubmedbert-tfidf-60"
# Each option changes one part of the baseline, or checks BM25 at a larger depth.
RETRIEVAL = {
    "pubmedbert-tfidf-20": ("pubmedbert", "tfidf", 20),
    BASELINE: ("pubmedbert", "tfidf", 60),
    "pubmedbert-tfidf-100": ("pubmedbert", "tfidf", 100),
    "minilm-tfidf-60": ("minilm", "tfidf", 60),
    "pubmedbert-bm25-60": ("pubmedbert", "bm25", 60),
    "pubmedbert-bm25-100": ("pubmedbert", "bm25", 100),
}


def _bm25(texts: list[str], queries: list[str]) -> np.ndarray:
    vectorizer = CountVectorizer(token_pattern=r"(?u)\b\w+\b")
    terms = vectorizer.fit_transform(texts).astype(np.float64)
    document_lengths = np.asarray(terms.sum(axis=1)).ravel()
    document_frequency = np.bincount(terms.indices, minlength=terms.shape[1])
    idf = np.log1p((len(texts) - document_frequency + 0.5) / (document_frequency + 0.5))
    k1, b = 1.2, 0.75
    length_penalty = k1 * (1 - b + b * document_lengths / document_lengths.mean())
    row_penalty = np.repeat(length_penalty, np.diff(terms.indptr))
    terms.data = idf[terms.indices] * (k1 + 1) * terms.data / (terms.data + row_penalty)
    query_terms = vectorizer.transform(queries)
    query_terms.data[:] = 1
    return (query_terms @ terms.T).toarray()


def _ordered(scores: np.ndarray, *, positive_only: bool = False) -> list[list[int]]:
    return [
        [int(i) for i in np.argsort(-row, kind="stable")[:100] if not positive_only or row[i] > 0]
        for row in scores
    ]


def _fuse(*rankings: list[int]) -> list[int]:
    weights = defaultdict(float)
    for ranking in rankings:
        for position, candidate in enumerate(ranking, 1):
            weights[candidate] += 1 / (60 + position)
    return sorted(weights, key=lambda candidate: (-weights[candidate], candidate))


def _cap_per_paper(ranking: list[int], passages: list[dict]) -> list[int]:
    counts = Counter()
    kept = []
    for candidate in ranking:
        pmid = passages[candidate]["pmid"]
        if counts[pmid] < 2:
            kept.append(candidate)
            counts[pmid] += 1
    return kept


def _metrics(cases, ids, rankings, cutoff: int | None = None) -> dict:
    relevant, retrieved, recall = [], [], []
    lipid = []
    questions_with_match = 0
    for question, ranking in zip(cases, rankings, strict=True):
        gold = set(question["matched_passage_ids"])
        returned = ranking if cutoff is None else ranking[:cutoff]
        hits = len(gold.intersection(ids[i] for i in returned))
        score = hits / len(gold)
        relevant.append(hits)
        retrieved.append(len(returned))
        recall.append(score)
        questions_with_match += bool(hits)
        if question["lipid_question"]:
            lipid.append(score)
    return {
        "recall": mean(recall), "known_match_share": sum(relevant) / sum(retrieved) if sum(retrieved) else 0,
        "average_returned": mean(retrieved), "questions_with_match": questions_with_match,
        "lipid_recall": mean(lipid) if lipid else None,
    }


def _measure(cases, ids, pools, rankings) -> dict:
    return {
        "shortlist": _metrics(cases, ids, pools),
        "final": {str(k): _metrics(cases, ids, rankings, k) for k in CUTOFFS},
        "top15_ids": [[ids[i] for i in ranking[:max(CUTOFFS)]] for ranking in rankings],
    }


def _combine_and_filter(rankings, pools) -> list[list[int]]:
    eligible = [set(pool) for pool in pools]
    return [[i for i in rank if i in allowed] for rank, allowed in zip(rankings, eligible, strict=True)]


def run_benchmark(args) -> dict:
    raw = (args.cache_dir / "benchmark.json").read_bytes()
    benchmark = json.loads(raw)
    prior = json.loads((args.study_dir / "report.json").read_text(encoding="utf-8"))
    trained_report = json.loads((args.reranker_dir / "report.json").read_text(encoding="utf-8"))
    if prior["dataset"] != benchmark["summary"] or trained_report["benchmark_sha256"] != hashlib.sha256(raw).hexdigest():
        raise RetrievalError("Saved models and the benchmark refer to different corpus snapshots.")

    torch.set_num_threads(args.threads)
    device = _device(args.device)
    passages = sorted(benchmark["passages"], key=lambda p: p["passage_id"])
    ids = [p["passage_id"] for p in passages]
    text = [reranker_text(p, include_title=False) for p in passages]
    title_text = [reranker_text(p, include_title=True) for p in passages]
    cases = [q for q in benchmark["questions"] if q["split"] in {"validation", "test"} and q["matched_passage_ids"]]
    splits = {split: [i for i, q in enumerate(cases) if q["split"] == split] for split in ("validation", "test")}
    questions = [q["query"] for q in cases]
    if [cases[i]["id"] for i in splits["test"]] != trained_report["test_question_ids"]:
        raise RetrievalError("The benchmark's test questions differ from the saved comparison.")
    print(f"{len(passages):,} passages, {len(splits['validation'])} validation and {len(splits['test'])} test questions on {device}.", flush=True)

    tfidf = TfidfVectorizer(ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b")
    matrix = tfidf.fit_transform(text)
    keyword = {
        "tfidf": _ordered((tfidf.transform(questions) @ matrix.T).toarray(), positive_only=True),
        "bm25": _ordered(_bm25(text, questions), positive_only=True),
    }

    print("Encoding with the saved PubMedBERT checkpoint.", flush=True)
    encoder, tokenizer = _load_encoder(device)
    _restore(encoder, load_file(str(args.study_dir / Path(prior["checkpoint"]).name)))
    dense = {"pubmedbert": _ordered(_encode(encoder, tokenizer, questions, device) @ _encode(encoder, tokenizer, text, device).T)}
    del encoder, tokenizer
    print("Encoding with the current MiniLM model.", flush=True)
    minilm = _load_model(local_files_only=True).to(device)
    encode_options = {"normalize_embeddings": True, "show_progress_bar": False, "batch_size": 32}
    dense["minilm"] = _ordered(minilm.encode(questions, **encode_options) @ minilm.encode(text, **encode_options).T)
    del minilm

    merged = {}
    for name, (encoder_name, keyword_name, depth) in RETRIEVAL.items():
        merged[name] = [_fuse(semantic[:depth], lexical[:depth]) for semantic, lexical in zip(
            dense[encoder_name], keyword[keyword_name], strict=True,
        )]

    def measure(pools, rankings):
        return {split: _measure(
            [cases[i] for i in indices], ids, [pools[i] for i in indices], [rankings[i] for i in indices],
        ) for split, indices in splits.items()}

    print("Comparing first filters with the same pretrained reranker and paper titles.", flush=True)
    model, tokenizer = _load_cross_encoder(device)
    union = [sorted({candidate for ranking in merged.values() for candidate in ranking[i]}) for i in range(len(cases))]
    merged_reranked = _rank_cases(model, tokenizer, cases, union, title_text, ids, device)
    first_stage = {
        name: measure(pools, _combine_and_filter(merged_reranked, pools)) for name, pools in merged.items()
    }
    for name, results in first_stage.items():
        val = results["validation"]
        print(name, f"validation shortlist {val['shortlist']['recall']:.1%}, top ten {val['final']['10']['recall']:.1%}", flush=True)

    chosen = max(RETRIEVAL, key=lambda name: (
        first_stage[name]["validation"]["final"]["10"]["recall"],
        -first_stage[name]["validation"]["shortlist"]["average_returned"],
    ))
    # Compare the second filter on the reference shortlist and the validation choice.
    second_pools = {name: merged[name] for name in dict.fromkeys((BASELINE, chosen))}
    shared = [sorted({candidate for ranking in second_pools.values() for candidate in ranking[i]}) for i in range(len(cases))]
    print(f"Comparing six reranking options on the reference and validation-selected shortlists ({chosen}).", flush=True)
    no_titles = _rank_cases(model, tokenizer, cases, shared, text, ids, device)
    _restore(model, load_file(str(args.reranker_dir / Path(trained_report["checkpoint"]).name)))
    trained = _rank_cases(model, tokenizer, cases, shared, title_text, ids, device)
    del model, tokenizer

    med_options = {"revision": MEDCPT_REVISION, "local_files_only": True, "token": False, "trust_remote_code": False}
    med_tokenizer = AutoTokenizer.from_pretrained(MEDCPT, **med_options)
    med_model = AutoModelForSequenceClassification.from_pretrained(
        MEDCPT, use_safetensors=False, weights_only=True, **med_options,
    ).to(device)
    med = _rank_cases(med_model, med_tokenizer, cases, shared, title_text, ids, device)
    second_stage = {}
    for name, pools in second_pools.items():
        general = _combine_and_filter(merged_reranked, pools)
        methods = {
            "rank_merge": pools,
            "pretrained_no_title": _combine_and_filter(no_titles, pools),
            "pretrained_title": general,
            "trained_title": _combine_and_filter(trained, pools),
            "medcpt_title": _combine_and_filter(med, pools),
            "pretrained_title_two_per_paper": [_cap_per_paper(r, passages) for r in general],
        }
        second_stage[name] = {method: measure(pools, ranking) for method, ranking in methods.items()}

    selected_method = max(second_stage[chosen], key=lambda name: second_stage[chosen][name]["validation"]["final"]["10"]["recall"])
    report = {
        "benchmark_sha256": hashlib.sha256(raw).hexdigest(), "abstracts": benchmark["summary"]["abstracts"],
        "passages": len(passages), "device": str(device),
        "splits": {split: {"question_ids": [cases[i]["id"] for i in indices],
                           "lipid_questions": sum(cases[i]["lipid_question"] for i in indices)}
                   for split, indices in splits.items()},
        "models": {"minilm": [MODEL_NAME, MODEL_REVISION], "pubmedbert": prior["encoder"],
                   "pubmedbert_checkpoint": prior["checkpoint"], "reranker": trained_report["reranker"],
                   "reranker_checkpoint": trained_report["checkpoint"], "medcpt": [MEDCPT, MEDCPT_REVISION]},
        "options": RETRIEVAL, "baseline": BASELINE, "first_stage": first_stage, "second_stage": second_stage,
        "validation_choice": {"first_filter": chosen, "second_filter": selected_method},
        "metrics": {
            "recall": "Mean per-question share of known BioASQ passage labels recovered.",
            "known_match_share": "Known BioASQ passage matches divided by all returned passages, pooled across questions. Unlabeled passages may still be relevant.",
            "test_note": "Previously used test split. Settings selected only by validation recall at 10, with smaller average shortlist as the first-filter tiebreaker.",
        },
    }
    write_json(args.output, report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=STUDY_CACHE)
    parser.add_argument("--study-dir", type=Path, default=STUDY_OUTPUT)
    parser.add_argument("--reranker-dir", type=Path, default=REPORT_DIR)
    parser.add_argument("--output", type=Path, default=Path("artifacts/filter-benchmark/report.json"))
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("Use at least one CPU thread.")
    report = run_benchmark(args)
    print("Validation selected:", report["validation_choice"])
    print("Saved", args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
