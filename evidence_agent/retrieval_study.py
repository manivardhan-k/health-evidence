"""Fine-tune a biomedical embedder and measure retrieval on held-out questions."""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import numpy as np
import requests
import torch
from safetensors.torch import save_file
from sklearn.feature_extraction.text import TfidfVectorizer
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

from .bioasq import SEED, STUDY_CACHE, prepare_study, write_json
from .ingest import PubMedError
from .retrieval import (
    RERANKER_NAME, RERANKER_REVISION, RetrievalError, _load_reranker, reranker_text,
)

EMBEDDER = "NeuML/pubmedbert-base-embeddings"
REVISION = "b79526d6ef3645e0df4530322e266f24c829f5ef"
STUDY_OUTPUT = Path("artifacts/retrieval-study")
MAX_INPUT_TOKENS = 256
TOP_K = 5
DEPTHS = (20, 60)
TITLE_LR = 2e-5


@dataclass(frozen=True)
class Pair:
    query: str
    document: str
    pmid: str
    related_pmids: frozenset[str]


def _device(requested: str) -> torch.device:
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if requested == "mps" and not torch.backends.mps.is_available():
        raise RetrievalError("MPS is unavailable. Use --device cpu.")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RetrievalError("CUDA is unavailable. Use --device cpu.")
    return torch.device(requested)


def _load_encoder(device: torch.device):
    options = {"revision": REVISION, "trust_remote_code": False, "token": False}
    tokenizer = AutoTokenizer.from_pretrained(EMBEDDER, **options)
    model = AutoModel.from_pretrained(EMBEDDER, use_safetensors=True, **options)
    model.requires_grad_(False)
    # A small learning experiment can update the last block and reuse the other blocks.
    model.encoder.layer[-1].requires_grad_(True)
    return model.to(device), tokenizer


def _embed_batch(model, tokenizer, texts: list[str], device: torch.device) -> torch.Tensor:
    inputs = tokenizer(
        texts, padding=True, truncation=True, max_length=MAX_INPUT_TOKENS, return_tensors="pt",
    ).to(device)
    tokens = model(**inputs).last_hidden_state  # batch × tokens × hidden size
    mask = inputs["attention_mask"].unsqueeze(-1).to(tokens.dtype)
    pooled = (tokens * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
    return F.normalize(pooled, dim=1)


def _encode(model, tokenizer, texts: list[str], device: torch.device) -> np.ndarray:
    if device.type == "mps":
        model.set_attn_implementation("sdpa")
    model.eval()
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    vectors = np.empty((len(texts), model.config.hidden_size), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(texts), 32):
            batch = order[start:start + 32]
            vectors[batch] = _embed_batch(model, tokenizer, [texts[i] for i in batch], device).cpu().numpy()
    return vectors


def _train_epoch(model, tokenizer, pairs, optimizer, device, batch_size, seed) -> float:
    rng = random.Random(seed)
    ordered = list(pairs)
    rng.shuffle(ordered)
    if device.type == "mps":
        # The fused MPS kernel does not support the dropout used during training.
        model.set_attn_implementation("eager")
    model.train()
    losses = []
    for start in range(0, len(ordered), batch_size):
        batch = ordered[start:start + batch_size]
        count = len(batch)
        if count < 2:
            continue
        representations = _embed_batch(
            model, tokenizer, [p.query for p in batch] + [p.document for p in batch], device,
        )
        # Row i is the query. Column i is its positive passage. Other columns are negatives.
        scores = (representations[:count] @ representations[count:].T) * 20.0
        known_related = torch.tensor([
            [i != j and (b.pmid in a.related_pmids or a.query == b.query or a.document == b.document)
             for j, b in enumerate(batch)] for i, a in enumerate(batch)
        ], device=device, dtype=torch.bool)
        loss = F.cross_entropy(scores.masked_fill(known_related, -1e4), torch.arange(count, device=device))
        if not torch.isfinite(loss).item():
            raise RetrievalError("Contrastive loss became non-finite.")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), max_norm=1.0)
        optimizer.step()
        losses.append(loss.item())
    if not losses:
        raise RetrievalError("Training needs at least two positive pairs.")
    return mean(losses)


def _expert_pairs(cases: list[dict], by_id: dict[str, dict], seed: int) -> list[Pair]:
    rng = random.Random(seed)
    pairs = []
    for case in cases:
        positive = by_id[rng.choice(case["matched_passage_ids"])]
        pairs.append(Pair(
            case["query"], reranker_text(positive, include_title=False), positive["pmid"],
            frozenset(case["reference_pmids"]),
        ))
    return pairs


def _delta(model) -> dict[str, torch.Tensor]:
    return {name: p.detach().cpu().clone() for name, p in model.named_parameters() if p.requires_grad}


def _restore(model, weights: dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name in weights:
                parameter.copy_(weights[name].to(parameter.device))


def _mean_recall(cases: list[dict], rankings: list[list[str]]) -> dict:
    values = []
    lipid = []
    for case, ranked in zip(cases, rankings, strict=True):
        gold = set(case["matched_passage_ids"])
        value = len(gold.intersection(ranked)) / len(gold)
        values.append(value)
        if case["lipid_question"]:
            lipid.append(value)
    return {"all_questions": mean(values), "lipid_questions": mean(lipid) if lipid else None}


def _dense_rankings(model, tokenizer, corpus, queries, device) -> list[list[int]]:
    vectors = _encode(model, tokenizer, queries, device)
    scores = vectors @ corpus.T
    return np.argsort(-scores, axis=1, kind="stable")[:, :max(DEPTHS)].tolist()


def _keyword_rankings(vectorizer, corpus, queries) -> list[list[int]]:
    scores = (vectorizer.transform(queries) @ corpus.T).toarray()
    return [
        [int(i) for i in np.argsort(-row, kind="stable")[:max(DEPTHS)] if row[i] > 0]
        for row in scores
    ]


def _candidate_indices(dense, sparse, depth):
    return sorted(set(dense[:depth]) | set(sparse[:depth]))


def _first_stage(cases, ids, dense, sparse) -> dict:
    return {
        "vector_top5": _mean_recall(cases, [[ids[i] for i in row[:TOP_K]] for row in dense]),
        "hybrid_pool_60": _mean_recall(cases, [
            [ids[i] for i in _candidate_indices(d, s, max(DEPTHS))]
            for d, s in zip(dense, sparse, strict=True)
        ]),
    }


def _run_reranker(reranker, cases, passages, dense, sparse, settings) -> dict:
    ids = [p["passage_id"] for p in passages]
    rankings = {(depth, title): [] for depth, title in settings}
    for case, vector, keyword in zip(cases, dense, sparse, strict=True):
        for title in {title for _, title in settings}:
            relevant_depths = [depth for depth, with_title in settings if title == with_title]
            pool = _candidate_indices(vector, keyword, max(relevant_depths))
            pairs = [(case["query"], reranker_text(passages[i], include_title=title)) for i in pool]
            scores = reranker.predict(pairs, batch_size=24, show_progress_bar=False)
            scored = sorted(zip(pool, scores, strict=True), key=lambda pair: (-float(pair[1]), ids[pair[0]]))
            for depth in relevant_depths:
                candidates = set(_candidate_indices(vector, keyword, depth))
                ranked = [ids[i] for i, _ in scored if i in candidates][:TOP_K]
                rankings[(depth, title)].append(ranked)
    return {
        key: {"recall_at_5": _mean_recall(cases, ranked), "ranked_passage_ids": ranked}
        for key, ranked in rankings.items()
    }


def run_study(args) -> dict:
    benchmark_path = args.cache_dir / "benchmark.json"
    try:
        benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise RetrievalError("Prepare the benchmark before running the study.") from exc
    cases = {
        split: [q for q in benchmark["questions"] if q["split"] == split and q["matched_passage_ids"]]
        for split in ("train", "validation", "test")
    }
    if not all(cases.values()):
        raise RetrievalError("Training, validation, and test all need matched snippets.")

    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    device = _device(args.device)
    passages = sorted(benchmark["passages"], key=lambda p: p["passage_id"])
    ids = [p["passage_id"] for p in passages]
    by_id = {p["passage_id"]: p for p in passages}
    texts = [reranker_text(p, include_title=False) for p in passages]
    weak_pairs = [Pair(p["query"], p["text"], p["pmid"], frozenset({p["pmid"]})) for p in benchmark["title_pairs"]]
    print(f"Training on {device}: {len(weak_pairs)} title pairs and {len(cases['train'])} expert questions.", flush=True)
    encoder, tokenizer = _load_encoder(device)
    initial_weights = _delta(encoder)
    query_val = [q["query"] for q in cases["validation"]]
    tfidf = TfidfVectorizer(ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b")
    tfidf_corpus = tfidf.fit_transform(texts)
    sparse_val = _keyword_rankings(tfidf, tfidf_corpus, query_val)
    models = {}

    def assess(name, weights, learning_rate=None, losses=None):
        corpus = _encode(encoder, tokenizer, texts, device)
        dense = _dense_rankings(encoder, tokenizer, corpus, query_val, device)
        metrics = _first_stage(cases["validation"], ids, dense, sparse_val)
        models[name] = {
            "weights": weights, "corpus": corpus, "dense_val": dense, "validation": metrics,
            "learning_rate": learning_rate, "losses": losses,
        }
        print(name, "validation:", json.dumps(metrics), flush=True)

    assess("pretrained", initial_weights)
    optimizer = torch.optim.AdamW((p for p in encoder.parameters() if p.requires_grad), lr=TITLE_LR)
    title_loss = _train_epoch(encoder, tokenizer, weak_pairs, optimizer, device, args.batch_size, SEED)
    title_weights = _delta(encoder)
    print(f"Title-pair epoch loss: {title_loss:.4f}", flush=True)
    assess("title_pairs", title_weights, TITLE_LR, [title_loss])

    for learning_rate in args.expert_lr:
        _restore(encoder, title_weights)
        torch.manual_seed(SEED + 1)
        optimizer = torch.optim.AdamW((p for p in encoder.parameters() if p.requires_grad), lr=learning_rate)
        losses = []
        for epoch in range(args.expert_epochs):
            pairs = _expert_pairs(cases["train"], by_id, SEED + epoch)
            losses.append(_train_epoch(
                encoder, tokenizer, pairs, optimizer, device, args.batch_size, SEED + epoch + 1,
            ))
        name = f"title_plus_expert_{learning_rate:g}"
        print(name, "expert epoch losses:", losses, flush=True)
        assess(name, _delta(encoder), learning_rate, losses)

    # Choose the tuned encoder using validation only, then compare it with pretrained on test.
    best = max((n for n in models if n != "pretrained"), key=lambda n: (
        models[n]["validation"]["hybrid_pool_60"]["all_questions"],
        models[n]["validation"]["vector_top5"]["all_questions"],
    ))
    print(f"Validation selected the trained variant {best}. Tuning reranker input and candidate depth.", flush=True)
    reranker = _load_reranker(device=str(device))
    settings = [(depth, title) for depth in DEPTHS for title in (False, True)]
    grid = _run_reranker(reranker, cases["validation"], passages, models[best]["dense_val"], sparse_val, settings)
    chosen = max(settings, key=lambda k: (grid[k]["recall_at_5"]["all_questions"], -k[0], k[1]))
    print(f"Validation selected {chosen[0]} candidates per method, title={chosen[1]}. Opening test results.", flush=True)

    query_test = [q["query"] for q in cases["test"]]
    sparse_test = _keyword_rankings(tfidf, tfidf_corpus, query_test)
    test = {}
    for name in ("pretrained", best):
        state = models[name]
        _restore(encoder, state["weights"])
        dense_test = _dense_rankings(encoder, tokenizer, state["corpus"], query_test, device)
        test[name] = _first_stage(cases["test"], ids, dense_test, sparse_test)
        test[name]["reranked"] = _run_reranker(
            reranker, cases["test"], passages, dense_test, sparse_test, [chosen],
        )[chosen]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output_dir / "best-trained-block.safetensors"
    with TemporaryDirectory(dir=args.output_dir) as folder:
        path = Path(folder) / checkpoint.name
        save_file(models[best]["weights"], str(path), metadata={"base": EMBEDDER, "revision": REVISION, "variant": best})
        path.replace(checkpoint)
    report = {
        "dataset": benchmark["summary"], "seed": SEED, "device": str(device),
        "encoder": {"model": EMBEDDER, "revision": REVISION, "trainable_blocks": 1,
                    "max_tokens": MAX_INPUT_TOKENS, "batch_size": args.batch_size},
        "reranker": {"model": RERANKER_NAME, "revision": RERANKER_REVISION},
        "validation_encoders": {
            n: {k: model[k] for k in ("learning_rate", "losses", "validation")}
            for n, model in models.items()
        },
        "validation_reranker_grid": [
            {"candidates_per_method": depth, "include_title": title,
             "recall_at_5": grid[(depth, title)]["recall_at_5"]} for depth, title in settings
        ],
        "selected_trained_variant": best,
        "selected_reranker_settings": {"candidates_per_method": chosen[0], "include_title": chosen[1]},
        "test": test,
        "test_question_ids": [q["id"] for q in cases["test"]],
        "checkpoint": str(checkpoint),
    }
    write_json(args.output_dir / "report.json", report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run"))
    parser.add_argument("--cache-dir", type=Path, default=STUDY_CACHE)
    parser.add_argument("--output-dir", type=Path, default=STUDY_OUTPUT)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--expert-epochs", type=int, default=2)
    parser.add_argument("--expert-lr", type=float, nargs="+", default=[1e-5, 4e-5])
    args = parser.parse_args()
    if args.batch_size < 2 or args.expert_epochs < 1 or any(lr <= 0 or not np.isfinite(lr) for lr in args.expert_lr):
        parser.error("Use a batch size of at least two, positive epochs, and finite positive learning rates.")
    try:
        result = prepare_study(cache_dir=args.cache_dir) if args.command == "prepare" else run_study(args)
    except (PubMedError, RetrievalError, requests.RequestException, OSError) as exc:
        print(f"Study failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
