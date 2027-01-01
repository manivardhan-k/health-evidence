"""Train and compare the Stage 4 passage verifiers."""

from __future__ import annotations

import hashlib
import json
import random
import sys
from collections import Counter
from itertools import batched
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from .bioasq import write_json
from .retrieval import _load_model
from .scifact import DEFAULT_DATA, DEFAULT_SEED, read_pairs
from .verifier import (
    CHECKPOINT_VERSION, DISTILBERT_SHA256, MODEL_NAME, MODEL_REVISION, PAIR_TOKENS, VERDICT_LABELS,
    VERIFIER_BASES, CitationVerifier, TrainedVerifier, VerificationError,
    distilbert_trainable_keys, load_distilbert_base, make_mlp, mlp_features,
)

DEFAULT_CHECKPOINTS = Path("artifacts/models")
DEFAULT_COMPARISON = Path("artifacts/verifier-study/comparison.json")
DEFAULT_THREADS = 2
DEFAULT_EPOCHS = {"mlp": 20, "distilbert": 4}
BATCH_SIZES = {"mlp": 32, "distilbert": 8}
LEARNING_RATES = {"mlp": 0.001, "distilbert": 0.0001}


def checkpoint_path(directory: Path, kind: str) -> Path:
    return directory / f"verifier-{kind}.safetensors"


def _runtime(threads: int) -> None:
    import torch

    if threads < 1:
        raise VerificationError("Use at least one CPU thread.")
    torch.set_num_threads(threads)


def _pairs(rows: list[dict]) -> list[tuple[str, str]]:
    return [(row["passage"], row["statement"]) for row in rows]


def _indices(rows: list[dict]) -> list[int]:
    return [VERDICT_LABELS.index(row["label"]) for row in rows]


def _metrics(expected: list[int], predicted: list[int]) -> dict:
    from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

    labels = list(range(len(VERDICT_LABELS)))
    matrix = confusion_matrix(expected, predicted, labels=labels)
    precision, recall, f1, counts = precision_recall_fscore_support(
        expected, predicted, labels=labels, zero_division=0,
    )
    non_support = int(matrix[1:].sum())
    false_support = int(matrix[1:, 0].sum())
    return {
        "pairs": len(expected),
        "accuracy": float(accuracy_score(expected, predicted)),
        "macro_f1": float(f1.mean()),
        "confusion_matrix": matrix.tolist(),
        "false_support_count": false_support,
        "non_support_count": non_support,
        "false_support_rate": false_support / non_support if non_support else 0.0,
        "labels": {
            name: {"precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i]), "pairs": int(counts[i])}
            for i, name in enumerate(VERDICT_LABELS)
        },
    }


def _save_weights(path: Path, weights: dict, metadata: dict[str, str] | None = None) -> None:
    from safetensors.torch import save_file

    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temporary:
        staged = Path(temporary) / path.name
        save_file(weights, staged, metadata=metadata)
        staged.replace(path)


def _cached_mlp_features(data_dir: Path, pairs: list[tuple[str, str]], manifest: dict, smoke: bool):
    from safetensors.torch import load_file

    feature_version = (
        VERIFIER_BASES["mlp"], manifest["splits"]["train"]["sha256"], manifest["splits"]["validation"]["sha256"],
    )
    key = hashlib.sha256(json.dumps(feature_version).encode()).hexdigest()[:16]
    path = data_dir / f"minilm-features-{key}.safetensors"
    if not smoke and path.is_file():
        return load_file(path)["features"]
    features = mlp_features(_load_model(local_files_only=True), pairs)
    if not smoke:
        _save_weights(path, {"features": features})
    return features


def train_verifier(
    kind: str, data_dir: Path = DEFAULT_DATA, checkpoints_dir: Path = DEFAULT_CHECKPOINTS, *,
    epochs: int | None = None, seed: int = DEFAULT_SEED, threads: int = DEFAULT_THREADS,
    device_name: str = "cpu", smoke: bool = False,
) -> dict:
    import torch
    from torch import nn

    from .retrieval_study import _device

    _runtime(threads)
    if epochs is None:
        epochs = (80 if kind == "mlp" else 24) if smoke else DEFAULT_EPOCHS[kind]
    if epochs < 1:
        raise VerificationError("Use at least one training epoch.")
    device = _device(device_name)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    manifest, splits = read_pairs(data_dir, "train", "validation")
    training = splits["train"]
    if smoke:
        training = [row for label in VERDICT_LABELS for row in [r for r in training if r["label"] == label][:2]]
    rows = training if smoke else training + splits["validation"]
    targets = torch.tensor(_indices(rows), dtype=torch.long)
    pairs = _pairs(rows)
    train_ids = list(range(len(training)))
    validation_ids = train_ids.copy() if smoke else list(range(len(training), len(rows)))
    truncated_pairs = 0
    if kind == "mlp":
        features = _cached_mlp_features(data_dir, pairs, manifest, smoke)
        model = make_mlp(features.shape[1]).to(device)
        save_keys = set(model.state_dict())

        def logits(indices):
            return model(features[list(indices)].to(device))
    else:
        model, tokenizer = load_distilbert_base(download=True)
        model.to(device)
        save_keys = distilbert_trainable_keys(model)
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name in save_keys)
        passages, statements = zip(*pairs, strict=True)
        lengths = tokenizer(list(passages), list(statements), truncation=False, return_length=True, verbose=False)["length"]
        truncated_pairs = sum(length > PAIR_TOKENS for length in lengths)

        def logits(indices):
            selected = [pairs[index] for index in indices]
            evidence, claims = zip(*selected, strict=True)
            inputs = tokenizer(
                list(evidence), list(claims), truncation=True, padding=True, max_length=PAIR_TOKENS,
                return_tensors="pt",
            ).to(device)
            return model(**inputs).logits

    batch_size = BATCH_SIZES[kind]
    counts = torch.bincount(targets[train_ids], minlength=len(VERDICT_LABELS))
    class_weights = (counts.float().mean() / counts.float()).sqrt().to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    rate = LEARNING_RATES[kind] * (4 if smoke else 1)
    optimizer = torch.optim.AdamW(trainable, lr=rate)
    print(
        f"Training {kind} on {device} with {len(training)} pairs and {len(validation_ids)} evaluation pairs"
        f" ({sum(p.numel() for p in trainable):,} trainable parameters).",
        file=sys.stderr, flush=True,
    )
    history = []
    best_quality = (-1.0, 0)
    best_epoch = 0
    best_weights = {}
    for epoch in range(1, epochs + 1):
        model.train()
        if kind == "distilbert":
            model.distilbert.embeddings.eval()
            for layer in model.distilbert.transformer.layer[:-1]:
                layer.eval()
        rng.shuffle(train_ids)
        total_loss = 0.0
        for batch in batched(train_ids, batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(logits(batch), targets[list(batch)].to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
            optimizer.step()
            total_loss += float(loss.detach().item()) * len(batch)

        model.eval()
        with torch.inference_mode():
            predicted = [label for batch in batched(validation_ids, batch_size) for label in logits(batch).argmax(-1).tolist()]
        metrics = _metrics(targets[validation_ids].tolist(), predicted)
        history.append({"epoch": epoch, "training_loss": total_loss / len(train_ids), "evaluation": metrics})
        quality = (metrics["macro_f1"], -metrics["false_support_count"])
        if quality > best_quality:
            best_quality, best_epoch = quality, epoch
            best_weights = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items() if name in save_keys}
        if not smoke or epoch == 1 or metrics["accuracy"] == 1.0 or epoch == epochs:
            print(
                f"{kind} epoch {epoch}/{epochs} loss {history[-1]['training_loss']:.4f}"
                f"  macro-F1 {metrics['macro_f1']:.3f}",
                file=sys.stderr, flush=True,
            )
        if smoke and metrics["accuracy"] == 1.0:
            break

    metadata = {
        "format_version": CHECKPOINT_VERSION, "model": kind, "base": list(VERIFIER_BASES[kind]),
        "base_weights_sha256": DISTILBERT_SHA256 if kind == "distilbert" else None,
        "labels": list(VERDICT_LABELS), "seed": seed, "device": str(device), "threads": threads,
        "batch_size": batch_size, "learning_rate": rate, "trainable_parameters": sum(p.numel() for p in trainable),
        "training_pairs": len(training), "validation_pairs": len(validation_ids),
        "split_hashes": {name: manifest["splits"][name]["sha256"] for name in ("train", "validation")},
        "dataset_sha256": manifest["archive_sha256"], "max_pair_tokens": PAIR_TOKENS if kind == "distilbert" else None,
        "pairs_truncated": truncated_pairs, "best_epoch": best_epoch, "history": history,
    }
    if kind == "mlp":
        metadata["input_features"] = int(features.shape[1])
    summary = {key: value for key, value in metadata.items() if key != "history"}
    best_metrics = history[best_epoch - 1]["evaluation"]
    if smoke:
        return {**summary, "smoke": True, "overfit_accuracy": best_metrics["accuracy"]}
    path = checkpoint_path(checkpoints_dir, kind)
    _save_weights(path, best_weights, {"verifier": json.dumps(metadata)})
    return {**summary, "checkpoint": str(path), "validation": best_metrics}


def _evaluate(verifier, rows: list[dict]) -> dict:
    started = perf_counter()
    probabilities = verifier.predict_probabilities(_pairs(rows))
    elapsed = perf_counter() - started
    expected = _indices(rows)
    predicted = [max(range(len(VERDICT_LABELS)), key=row.__getitem__) for row in probabilities]
    mistakes = [
        {
            "claim_id": row["claim_id"], "paper_id": row["paper_id"], "title": row["title"],
            "statement": row["statement"], "passage": row["passage"],
            "expected": row["label"], "predicted": VERDICT_LABELS[label],
        }
        for row, label in zip(rows, predicted, strict=True) if row["label"] != VERDICT_LABELS[label]
    ]
    # Include every type of error seen before filling the review sample with additional examples.
    by_type = {}
    for error in mistakes:
        by_type.setdefault((error["expected"], error["predicted"]), error)
    sample = list(by_type.values())
    sample.extend(error for error in mistakes if error not in sample and len(sample) < 8)
    return {
        **_metrics(expected, predicted), "evaluation_seconds": elapsed,
        "milliseconds_per_pair": elapsed * 1000 / len(rows), "error_examples": sample,
    }


def compare_verifiers(
    data_dir: Path = DEFAULT_DATA, checkpoints_dir: Path = DEFAULT_CHECKPOINTS, output: Path = DEFAULT_COMPARISON, *,
    threads: int = DEFAULT_THREADS,
) -> dict:
    _runtime(threads)
    manifest, splits = read_pairs(data_dir, "validation", "heldout")
    comparison = {}
    for kind in ("deberta", "mlp", "distilbert"):
        print(f"Scoring {kind} on the validation and held-out pairs.", file=sys.stderr, flush=True)
        if kind == "deberta":
            verifier = CitationVerifier()
            metadata = {"base": [MODEL_NAME, MODEL_REVISION], "mode": "three-way classification on the whole passage"}
        else:
            path = checkpoint_path(checkpoints_dir, kind)
            verifier = TrainedVerifier(path)
            metadata = {**verifier.metadata, "checkpoint": str(path)}
            for split, expected_hash in metadata["split_hashes"].items():
                if manifest["splits"][split]["sha256"] != expected_hash:
                    raise VerificationError(f"The {kind} checkpoint was trained using a different SciFact split.")
        comparison[kind] = {
            "checkpoint": metadata, "validation": _evaluate(verifier, splits["validation"]),
            "heldout": _evaluate(verifier, splits["heldout"]),
        }
        del verifier
    selection = max(comparison, key=lambda key: (
        comparison[key]["validation"]["macro_f1"], -comparison[key]["validation"]["false_support_count"],
    ))
    result = {
        "dataset": manifest, "label_order": list(VERDICT_LABELS),
        "device": "cpu", "threads": threads, "selected_on_validation": selection, "models": comparison,
    }
    write_json(output, result)
    return {
        "report": str(output),
        "selected_on_validation": selection,
        "heldout": {
            kind: {
                key: run["heldout"][key]
                for key in ("macro_f1", "accuracy", "false_support_rate", "milliseconds_per_pair")
            }
            for kind, run in comparison.items()
        },
    }
