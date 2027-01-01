"""Replay both sides of a labeled citation pair using the installed production verifier."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from evidence_agent.verifier import CitationVerifier, MODEL_NAME, MODEL_REVISION
from evidence_agent.verifier_training import DEFAULT_THREADS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=Path("tests/fixtures/citation_scope_pairs.jsonl"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    cases = [json.loads(line) for line in args.fixture.read_text().splitlines()]
    if args.output.exists():
        parser.error("Choose a fresh output path.")
    torch.set_num_threads(DEFAULT_THREADS)
    checker = CitationVerifier()
    rows = []
    for case in cases:
        premise = ". ".join(filter(None, (case.get("title"), case["passage"])))
        valid, invalid = checker.score_pairs([(premise, case[k]) for k in ("valid", "invalid")], use_windows=True)
        rows.append({"id": case["id"], "valid": valid, "invalid": invalid})
    counts = {k: sum(row[k]["label"] == "SUPPORTED" for row in rows) for k in ("valid", "invalid")}
    result = {"model": MODEL_NAME, "revision": MODEL_REVISION, "pairs_per_class": len(rows),
              "fixture_sha256": hashlib.sha256(args.fixture.read_bytes()).hexdigest(),
              "accepted": counts, "cases": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as out:
        json.dump(result, out, indent=2)
        out.write("\n")
    print(f"Accepted {counts['valid']}/{len(rows)} valid and {counts['invalid']}/{len(rows)} invalid claims.")


if __name__ == "__main__":
    main()
