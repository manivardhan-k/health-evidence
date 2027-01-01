"""Choose a support threshold on validation pairs, then replay held-out passages and chat drafts."""

import hashlib
from itertools import batched
import json
from pathlib import Path
import re
from unittest.mock import patch

from safetensors.torch import load_file
import torch

from evidence_agent import verifier
from evidence_agent.bioasq import write_json
from evidence_agent.clinical_verifier_study import CASES, OUTPUT, clinical_rows, scope_controls
from evidence_agent.pmc_library import LIBRARY_INDEX
from evidence_agent.scifact import DEFAULT_DATA, read_pairs
from scripts.replay_clinical_verifier import score_writer_drafts


NEW_CASES = Path("data/clinical_verifier_new_papers.jsonl")
GRID = [p / 100 for p in range(50, 100)] + [0.995, 0.999, 1.0]


def new_paper_rows(trained_titles):
    library = json.loads((LIBRARY_INDEX / "library.json").read_bytes())
    records = {r["pmid"]: r for r in map(json.loads, Path(library["abstracts"]).read_text().splitlines())}
    used = {r["pmid"] for r in map(json.loads, CASES.read_text().splitlines())}
    rows = []
    for case in map(json.loads, NEW_CASES.read_text().splitlines()):
        record = records[case["pmid"]]
        if case["pmid"] in used or record["title"].casefold().strip() in trained_titles:
            raise ValueError(f"Evaluation paper reused: {case['pmid']}")
        used.add(case["pmid"])
        sentence, = (s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])|\n", record["abstract"]) if case["anchor"] in s)
        for i, claim in enumerate([case["supported"], *case["unsupported"]]):
            rows.append({"id": f"{case['pmid']}/{i}", "title": record["title"], "passage": sentence,
                         "statement": claim, "expected_support": i == 0})
    return rows


def scored_pairs(checker, rows, *, whole=False, include_title=False):
    result = []
    for group in batched(rows, 24):
        pairs = [(". ".join(filter(None, [r.get("title"), r["passage"]])) if include_title else r["passage"],
                  r["statement"]) for r in group]
        if whole:
            # Preserve the original whole-passage, three-class SciFact comparison.
            scores = [p[0] if p[0] == max(p) else None for p in checker.predict_probabilities(pairs)]
        else:
            verdicts = checker.score_pairs(pairs, use_windows=True)
            scores = [v["score"] if v["label"] == "SUPPORTED" else None for v in verdicts]
        for row, score in zip(group, scores, strict=True):
            pair_id = row.get("id") or f"{row['claim_id']}/{row['paper_id']}/{row['passage_index']}"
            result.append({"id": pair_id, "expected_support": row.get("expected_support", row.get("label") == "SUPPORTED"),
                           "support_score": score})
    return result


def score_sets(checker, sci, clinical, *, controls=None, fresh=None):
    groups = {"scifact_whole": scored_pairs(checker, sci, whole=True),
              "scifact_windows": scored_pairs(checker, sci),
              "clinical": scored_pairs(checker, clinical, include_title=True)}
    if controls is not None:
        groups["scope_controls"] = scored_pairs(checker, controls, include_title=True)
    if fresh is not None:
        groups["new_papers"] = scored_pairs(checker, fresh, include_title=True)
    return groups


def compare(installed, candidate, threshold):
    totals = {"true_kept": 0, "true_total": 0, "false_kept": 0, "false_total": 0,
              "new_false": [], "recovered_true": [], "lost_true": []}
    for old, new in zip(installed, candidate, strict=True):
        if (old["id"], old["expected_support"]) != (new["id"], new["expected_support"]):
            raise ValueError("Pair ordering changed")
        was = old["support_score"] is not None
        kept = new["support_score"] is not None and new["support_score"] >= threshold
        if new["expected_support"]:
            totals["true_total"] += 1
            totals["true_kept"] += int(kept)
            if was != kept:
                totals["recovered_true" if kept else "lost_true"].append(new["id"])
        else:
            totals["false_total"] += 1
            totals["false_kept"] += int(kept)
            if kept and not was:
                totals["new_false"].append(new["id"])
    return totals


def run():
    torch.set_num_threads(2)
    _, splits = read_pairs(DEFAULT_DATA, "train", "validation", "heldout")
    clinical = clinical_rows()
    fresh = new_paper_rows({r["title"].casefold().strip() for r in splits["train"]})
    base = verifier.CitationVerifier()
    tuned = verifier.CitationVerifier()
    checkpoint = OUTPUT / "candidate.safetensors"
    weights = load_file(checkpoint)
    last = f"deberta.encoder.layer.{len(tuned.model.deberta.encoder.layer) - 1}."
    expected_keys = {n for n, _ in tuned.model.named_parameters() if n.startswith((last, "pooler.", "classifier."))}
    if set(weights) != expected_keys:
        raise ValueError("The saved candidate does not match the expected last layer and classifier.")
    tuned.model.load_state_dict(weights, strict=False)
    installed = score_sets(base, splits["validation"], clinical["validation"])
    candidate = score_sets(tuned, splits["validation"], clinical["validation"])
    sweep = []
    for threshold in GRID:
        metrics = {name: compare(old, candidate[name], threshold) for name, old in installed.items()}
        sweep.append({"threshold": threshold, "metrics": metrics})
    eligible = [r for r in sweep if all(not m["new_false"] for m in r["metrics"].values())]
    if not eligible:
        raise ValueError("No tested threshold avoids new false approvals on validation.")
    cutoff = eligible[0]["threshold"]
    result = {"rule": "Lowest prespecified threshold with zero newly accepted negatives on every validation set",
              "threshold": cutoff, "sweep": sweep, "candidate_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
              "new_cases_sha256": hashlib.sha256(NEW_CASES.read_bytes()).hexdigest(),
              "validation": {"installed": {k: compare(v, v, 0) for k, v in installed.items()}, "selected": eligible[0]}}
    write_json(OUTPUT / "calibration-validation.json", result)
    print(f"Selected {cutoff} on validation before scoring the evaluation sets.", flush=True)
    controls = scope_controls()
    installed = score_sets(base, splits["heldout"], clinical["test"], controls=controls, fresh=fresh)
    candidate = score_sets(tuned, splits["heldout"], clinical["test"], controls=controls, fresh=fresh)
    result = {k: result[k] for k in ("rule", "threshold", "candidate_sha256", "new_cases_sha256")}
    result["evaluation"] = {}
    for name, old in installed.items():
        comparisons = {"installed": compare(old, old, 0), "tuned": compare(old, candidate[name], 0),
                       "calibrated": compare(old, candidate[name], cutoff)}
        result["evaluation"][name] = comparisons
        print(name, [(m, r["true_kept"], r["false_kept"]) for m, r in comparisons.items()], flush=True)
    # This isolated process runs the identical per-citation, per-sentence and same-paper checks as chat.
    with patch.object(verifier, "SUPPORT_THRESHOLD", cutoff):
        result["writer_drafts"] = score_writer_drafts(tuned)
    write_json(OUTPUT / "calibration-results.json", result)
    for arm, scores in result["writer_drafts"].items():
        print(arm, scores["covered"], "/", scores["expected"], "ungraded", scores["ungraded"], flush=True)


if __name__ == "__main__":
    run()
