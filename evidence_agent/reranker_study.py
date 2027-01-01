"""Train the local reranker on pairs of BioASQ evidence and competing passages."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from sklearn.feature_extraction.text import TfidfVectorizer
from torch.nn import functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .bioasq import SEED, STUDY_CACHE, _normalized, write_json
from .retrieval import (
    RERANKER_NAME, RERANKER_REVISION, RetrievalError, reranker_text, reranker_trainable_parameters,
)
from .retrieval_study import (
    STUDY_OUTPUT, _candidate_indices, _delta, _dense_rankings, _device, _encode,
    _keyword_rankings, _load_encoder, _mean_recall, _restore,
)

REPORT_DIR = Path("artifacts/reranker-study")
CUTOFFS = (5, 8, 10)


def _load_cross_encoder(device: torch.device):
    options = {"revision": RERANKER_REVISION, "token": False, "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(RERANKER_NAME, **options)
    model = AutoModelForSequenceClassification.from_pretrained(
        RERANKER_NAME, use_safetensors=True, **options,
    )
    model.requires_grad_(False)
    for parameter in reranker_trainable_parameters(model).values():
        parameter.requires_grad_(True)
    return model.to(device), tokenizer


def _logits(model, tokenizer, queries, docs, device):
    batch = tokenizer(
        queries, docs, padding=True, truncation=True, max_length=512, return_tensors="pt",
    ).to(device)
    return model(**batch).logits.squeeze(-1)


def _rank_cases(model, tokenizer, cases, pools, prepared_text, ids, device):
    if device.type == "mps":
        model.set_attn_implementation("sdpa")
    model.eval()
    rankings = []
    with torch.inference_mode():
        for case, pool in zip(cases, pools, strict=True):
            scores = []
            for start in range(0, len(pool), 24):
                batch = pool[start:start + 24]
                scores.extend(_logits(
                    model, tokenizer, [case["query"]] * len(batch),
                    [prepared_text[i] for i in batch], device,
                ).cpu().tolist())
            rankings.append([i for i, _ in sorted(
                zip(pool, scores, strict=True), key=lambda pair: (-pair[1], ids[pair[0]]),
            )])
    return rankings


def _mine_cases(model, tokenizer, cases, pools, passages, texts, held_out, device, negative_k):
    """Pick close, unlabeled competitors while excluding any known reference paper."""
    ids = [p["passage_id"] for p in passages]
    positions = {pid: i for i, pid in enumerate(ids)}
    normalized = [" " + _normalized(p["text"]) + " " for p in passages]
    candidates = []
    for case, pool in zip(cases, pools, strict=True):
        excluded = held_out | set(case["reference_pmids"])
        gold_snippets = [" " + _normalized(s["text"]) + " " for s in case["snippets"]]
        eligible = [
            i for i in pool if passages[i]["pmid"] not in excluded
            and not any(s in normalized[i] for s in gold_snippets)
        ]
        candidates.append(eligible)

    rankings = _rank_cases(model, tokenizer, cases, candidates, texts, ids, device)
    examples = []
    for case, ranked in zip(cases, rankings, strict=True):
        seen_pmids = set()
        negatives = []
        for index in ranked:
            pmid = passages[index]["pmid"]
            if pmid not in seen_pmids:
                seen_pmids.add(pmid)
                negatives.append(index)
                if len(negatives) == negative_k:
                    break
        positives = [positions[pid] for pid in case["matched_passage_ids"]]
        if not negatives:
            continue
        if any(passages[i]["pmid"] in held_out for i in positives + negatives):
            raise RetrievalError("Reranker training includes a held-out paper.")
        examples.append((case, positives, negatives))
    return examples


def _train_epoch(model, tokenizer, examples, texts, optimizer, device, epoch, batch_size):
    if device.type == "mps":
        model.set_attn_implementation("eager")
    model.train()
    pairs = [
        (case["query"], positives[(epoch * len(negatives) + n) % len(positives)], negative)
        for case, positives, negatives in examples
        for n, negative in enumerate(negatives)
    ]
    random.Random(SEED + epoch).shuffle(pairs)
    losses = []
    for start in range(0, len(pairs), batch_size):
        batch = pairs[start:start + batch_size]
        queries = [q for q, _, _ in batch]
        documents = [texts[i] for _, i, _ in batch] + [texts[i] for _, _, i in batch]
        scores = _logits(model, tokenizer, queries + queries, documents, device)
        positive, negative = scores.split(len(batch))
        # Penalize a competing passage for scoring higher than the labeled evidence.
        loss = F.softplus(negative - positive).mean()
        if not torch.isfinite(loss).item():
            raise RetrievalError("Reranker training produced a non-finite loss.")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), max_norm=1.0)
        optimizer.step()
        losses.append((loss.item(), len(batch)))
    return sum(loss * count for loss, count in losses) / len(pairs)


def _recalls(cases, rankings, ids):
    return {
        str(k): _mean_recall(cases, [[ids[i] for i in ranked[:k]] for ranked in rankings])
        for k in CUTOFFS
    }


def _build_pools(benchmark, prior, device):
    encoder, tokenizer = _load_encoder(device)
    _restore(encoder, load_file(prior["checkpoint"]))
    passages = sorted(benchmark["passages"], key=lambda p: p["passage_id"])
    sources = [reranker_text(p, include_title=False) for p in passages]
    print(f"Rebuilding the same shortlist over {len(passages)} passages.", flush=True)
    vectors = _encode(encoder, tokenizer, sources, device)
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b")
    words = vectorizer.fit_transform(sources)
    depth = prior["selected_reranker_settings"]["candidates_per_method"]
    grouped = {
        split: [q for q in benchmark["questions"] if q["split"] == split and q["matched_passage_ids"]]
        for split in ("train", "validation", "test")
    }
    pools = {}
    for split, cases in grouped.items():
        queries = [q["query"] for q in cases]
        dense = _dense_rankings(encoder, tokenizer, vectors, queries, device)
        sparse = _keyword_rankings(vectorizer, words, queries)
        pools[split] = [_candidate_indices(d, s, depth) for d, s in zip(dense, sparse, strict=True)]
    return passages, grouped, pools


def run_study(args) -> dict:
    benchmark = json.loads(args.benchmark.read_text(encoding="utf-8"))
    prior = json.loads(args.retrieval_report.read_text(encoding="utf-8"))
    if benchmark["summary"] != prior["dataset"]:
        raise RetrievalError("The benchmark and prior retrieval report refer to different data.")
    depth = prior["selected_reranker_settings"]["candidates_per_method"]
    if not 1 <= depth <= 60:
        raise RetrievalError("This experiment supports a fixed shortlist depth from 1 to 60 per method.")
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    device = _device(args.device)
    passages, cases, pools = _build_pools(benchmark, prior, device)
    ids = [p["passage_id"] for p in passages]
    title = prior["selected_reranker_settings"]["include_title"]
    texts = [reranker_text(p, include_title=title) for p in passages]
    held_out = {pid for q in benchmark["questions"] if q["split"] != "train" for pid in q["reference_pmids"]}

    model, tokenizer = _load_cross_encoder(device)
    initial = _delta(model)
    examples = _mine_cases(model, tokenizer, cases["train"], pools["train"], passages, texts, held_out, device, args.negatives)
    if not examples:
        raise RetrievalError("No eligible training pairs after filtering reference papers.")
    pair_count = sum(len(negatives) for _, _, negatives in examples)
    print(f"Mined {pair_count} pairs per epoch across {len(examples)} training questions.", flush=True)

    baseline_val = _rank_cases(model, tokenizer, cases["validation"], pools["validation"], texts, ids, device)
    trials = [{"model": "pretrained", "validation": _recalls(cases["validation"], baseline_val, ids)}]
    best_score = (-1.0, -1.0)
    for rate in args.learning_rate:
        _restore(model, initial)
        torch.manual_seed(SEED + 1)
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=rate)
        for epoch in range(args.epochs):
            loss = _train_epoch(model, tokenizer, examples, texts, optimizer, device, epoch, args.batch_size)
            ranking = _rank_cases(model, tokenizer, cases["validation"], pools["validation"], texts, ids, device)
            metrics = _recalls(cases["validation"], ranking, ids)
            trial = {"model": "trained", "learning_rate": rate, "epochs": epoch + 1,
                     "loss": loss, "validation": metrics}
            trials.append(trial)
            print(f"LR {rate:g}, epoch {epoch+1}: loss {loss:.4f}, validation recall@5 {metrics['5']['all_questions']:.1%}", flush=True)
            score = (metrics["5"]["all_questions"], metrics["10"]["all_questions"])
            if score > best_score:
                best_score, selected, trained = score, trial, _delta(model)

    # The earlier retrieval study already reported this test split. Reuse it for a paired
    # comparison only, after selecting the reranker on validation.
    print(f"Selected LR {selected['learning_rate']:g}, epoch {selected['epochs']} using validation. Scoring both on test.", flush=True)
    test = {}
    labeled = cases["test"]
    pool = pools["test"]
    for name, state in (("pretrained", initial), ("trained", trained)):
        _restore(model, state)
        ranking = _rank_cases(model, tokenizer, labeled, pool, texts, ids, device)
        test[name] = {
            "recall_at": _recalls(labeled, ranking, ids),
            "ranked_passage_ids": [[ids[i] for i in row[:max(CUTOFFS)]] for row in ranking],
        }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output_dir / "trained-reranker.safetensors"
    with TemporaryDirectory(dir=args.output_dir) as directory:
        staged = Path(directory) / checkpoint.name
        save_file(trained, str(staged), metadata={"model": RERANKER_NAME, "revision": RERANKER_REVISION})
        staged.replace(checkpoint)
    report = {
        "dataset": benchmark["summary"], "seed": SEED, "device": str(device),
        "benchmark_sha256": hashlib.sha256(args.benchmark.read_bytes()).hexdigest(),
        "first_stage": {"checkpoint": prior["checkpoint"], "candidates_per_method": depth},
        "reranker": {"model": RERANKER_NAME, "revision": RERANKER_REVISION, "include_title": title},
        "training": {
            "questions": len(examples), "pairs_per_epoch": pair_count,
            "provenance": "BioASQ exact snippet positives and high-ranked non-reference candidates",
            "candidate_relevance": "Competing passages are unlabeled, not expert-confirmed negatives.",
            "examples": [{"question_id": q["id"], "positive_ids": [ids[i] for i in positives],
                          "competing_ids": [ids[i] for i in negatives]} for q, positives, negatives in examples],
        },
        "validation_trials": trials, "selected": selected,
        "test_pool_recall": _mean_recall(labeled, [[ids[i] for i in row] for row in pool]),
        "test_mean_candidates": mean(map(len, pool)),
        "test_question_ids": [q["id"] for q in labeled], "test": test, "checkpoint": str(checkpoint),
        "test_note": "Previously evaluated test split, reused for a paired comparison. Reranker selected on validation.",
    }
    write_json(args.output_dir / "report.json", report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=STUDY_CACHE / "benchmark.json")
    parser.add_argument("--retrieval-report", type=Path, default=STUDY_OUTPUT / "report.json")
    parser.add_argument("--output-dir", type=Path, default=REPORT_DIR)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--learning-rate", type=float, nargs="+", default=[1e-5, 4e-5])
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--negatives", type=int, default=4)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.negatives) < 1 or any(
        not np.isfinite(rate) or rate <= 0 for rate in args.learning_rate
    ):
        parser.error("Use positive epoch, batch, and candidate counts and finite positive learning rates.")
    try:
        result = run_study(args)
    except (RetrievalError, OSError) as exc:
        print(f"Reranker study failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"pool": result["test_pool_recall"], "test": {
        name: value["recall_at"] for name, value in result["test"].items()
    }}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
