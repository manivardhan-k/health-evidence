"""Fine-tune the installed NLI verifier and compare it with the current chat verifier."""

import hashlib
from itertools import batched
import json
from pathlib import Path
import random
import re

import torch

from .bioasq import write_json
from .scifact import DEFAULT_DATA, read_pairs
from .verifier import CitationVerifier, MODEL_REVISION, VERDICT_LABELS
from .verifier_training import _evaluate, _save_weights

OUTPUT = Path("artifacts/clinical-verifier")
CASES = Path("data/clinical_verifier_pairs.jsonl")
SEED = 73


def clinical_rows():
    records = {r["pmid"]: r for r in map(json.loads, Path("data/cache/public/records.jsonl").read_text().splitlines())}
    groups = {"train": [], "validation": [], "test": []}
    used = set()
    for case in map(json.loads, CASES.read_text().splitlines()):
        pid = case["pmid"]
        if pid in used:
            raise ValueError(f"Duplicate clinical study {pid}")
        used.add(pid)
        record = records[pid]
        matches = [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])|\n", record["abstract"]) if case["anchor"] in s]
        if len(matches) != 1:
            raise ValueError(f"Ambiguous or missing source sentence for PMID {pid}")
        for label in VERDICT_LABELS:
            groups[case["split"]].append({"id": f"{pid}-{label}", "title": record["title"],
                "paper_id": pid, "passage": matches[0].strip(), "statement": case[label.lower()], "label": label})
    return groups


def scope_controls():
    rows = []
    for path in ("citation_scope_pairs", "omnibus_scope_pairs"):
        for case in map(json.loads, Path(f"tests/fixtures/{path}.jsonl").read_text().splitlines()):
            for kind in ("valid", "invalid"):
                if kind not in case:
                    continue
                rows.append({"id": f"{path}/{case['id']}/{kind}", "title": case.get("title", ""),
                             "passage": case["passage"], "statement": case[kind], "expected_support": kind == "valid"})
    return rows


def clinical_scores(checker, rows):
    inputs = [(". ".join(filter(None, (r.get("title"), r["passage"]))), r["statement"]) for r in rows]
    decisions = checker.score_pairs(inputs, use_windows=True)
    details = [{"id": r["id"], "expected_support": r.get("expected_support", r.get("label") == "SUPPORTED"),
                "actual": v["label"], "passage": p, "statement": s}
               for r, (p, s), v in zip(rows, inputs, decisions, strict=True)]
    positives = [r for r in details if r["expected_support"]]
    negatives = [r for r in details if not r["expected_support"]]
    return {"supported_kept": sum(r["actual"] == "SUPPORTED" for r in positives), "supported_total": len(positives),
            "false_support": sum(r["actual"] == "SUPPORTED" for r in negatives), "negative_total": len(negatives),
            "rows": details}


def run():
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    rng = random.Random(SEED)
    manifest, sci = read_pairs(DEFAULT_DATA, "train", "validation", "heldout")
    clinical = clinical_rows()
    controls = scope_controls()
    held_titles = {r["title"].casefold() for r in [*clinical["test"], *clinical["validation"], *sci["heldout"],
                                                   *sci["validation"], *controls] if r.get("title")}
    train = [r for r in sci["train"] if r["title"].casefold() not in held_titles]
    for r in clinical["train"]:
        if r["title"].casefold() in held_titles:
            raise ValueError("A clinical training paper overlaps an evaluation paper.")
    # Give each small, app-specific training triplet two appearances per epoch.
    train += clinical["train"] * 2
    checker = CitationVerifier()
    result = {"base_revision": MODEL_REVISION, "seed": SEED, "scifact_splits": manifest["splits"],
              "clinical_fixture_sha256": hashlib.sha256(CASES.read_bytes()).hexdigest(),
              "training_pairs_with_repetition": len(train), "clinical_train": len(clinical["train"]),
              "clinical_validation": len(clinical["validation"]), "epoch_selection": "validation only",
              "learning_rate": 1e-5, "epochs": [], "models": {}}
    def evaluate():
        return {"scifact_heldout": _evaluate(checker, sci["heldout"]), "clinical_test": clinical_scores(checker, clinical["test"]),
                "scope_controls": clinical_scores(checker, controls)}
    result["models"]["installed"] = evaluate()
    write_json(OUTPUT / "baseline.json", result)
    model = checker.model
    last = f"deberta.encoder.layer.{len(model.deberta.encoder.layer) - 1}."
    selected = {n for n, _ in model.named_parameters() if n.startswith((last, "pooler.", "classifier."))}
    for name, p in model.named_parameters():
        p.requires_grad_(name in selected)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=result["learning_rate"])
    result["trainable_parameters"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    label_index = dict(zip(VERDICT_LABELS, checker.label_indices, strict=True))
    best, best_epoch = None, None
    delta = OUTPUT / "candidate.safetensors"
    for epoch in (1, 2):
        model.eval()
        model.deberta.encoder.layer[-1].train()
        model.pooler.train()
        model.classifier.train()
        rng.shuffle(train)
        for batch in batched(train, 6):
            inputs = checker.tokenizer([r["passage"] for r in batch], [r["statement"] for r in batch],
                                       truncation="only_first", max_length=256, padding=True, return_tensors="pt")
            targets = torch.tensor([label_index[r["label"]] for r in batch])
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(**inputs).logits, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            optimizer.step()
        model.eval()
        val = _evaluate(checker, sci["validation"])
        medical = clinical_scores(checker, clinical["validation"])
        # Prefer a lower false-support count on the clinical validation set, then stronger SciFact performance.
        quality = (-medical["false_support"], val["macro_f1"], medical["supported_kept"])
        result["epochs"].append({"epoch": epoch, "scifact_validation": val, "clinical_validation": medical})
        if best is None or quality > best:
            best, best_epoch = quality, epoch
            _save_weights(delta, {n: v.cpu() for n, v in model.state_dict().items() if n in selected},
                          {"base_revision": MODEL_REVISION, "epoch": str(epoch)})
        print(f"Epoch {epoch}: validation macro-F1 {val['macro_f1']:.3f}; clinical false supports {medical['false_support']}/{medical['negative_total']}", flush=True)
        write_json(OUTPUT / "training.json", {"best_epoch": best_epoch, "epochs": result["epochs"]})
    from safetensors.torch import load_file
    model.load_state_dict(load_file(delta), strict=False)
    model.eval()
    result["selected_epoch"] = best_epoch
    result["models"]["candidate"] = evaluate()
    write_json(OUTPUT / "comparison.json", result)
    for name, scores in result["models"].items():
        print(name, {s: {k: v for k, v in scores[s].items() if k != "rows"}
                     for s in ("clinical_test", "scope_controls")}, flush=True)


if __name__ == "__main__":
    run()
