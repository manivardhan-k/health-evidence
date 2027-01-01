"""Blind and score the paired Qwen3 writer study before and after citation checking."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

from evidence_agent import report
from evidence_agent.bioasq import write_json
from scripts.qwen3_writer_study import ROOT, read

GRADES = Path("audits/qwen3-writer-grades.json")
ROUND2_GRADES = Path("audits/qwen3-writer-round2-grades.json")
ROUND2_ROOT = Path("artifacts/qwen3-writer-round2")
# Some frozen targets bundle two facts. Supported main statements can jointly satisfy them.
COMPOUND_TARGETS = {
    "H01": {1: {"1direction", "1certainty"}},
    "H15": {1: {"12010", "12015"}},
}


def build_packet(folder, *, round2=False, partial=False):
    evidence = {}
    answers = []
    root = ROUND2_ROOT if round2 else ROOT
    arms = ("base", "pilot", "round2") if round2 else ("base", "tuned")
    if round2:
        case_ids = sorted(read(root / "test-freeze.json")["cases"])
        cases = [root / "contexts" / f"{cid}.json" for cid in case_ids]
    else:
        cases = sorted((root / "contexts").glob("E*.json"))
    for case in cases:
        if partial and not all((folder / "checked" / arm / case.name).is_file() for arm in arms):
            continue
        ctx = read(case)
        targets = [f["statement"] for f in ctx["findings"]]
        evidence[case.stem] = {"question": ctx["question"], "targets": targets, "claims": {},
                               "excerpts": {p["passage_id"]: p for p in ctx["passages"]}}
        for arm in arms:
            row = read(folder / arm / case.name)
            verified = read(folder / "checked" / arm / case.name)
            try:
                draft = report._resolve_draft(ctx["question"], ctx["passages"], row["raw"])
            except report.ReportError as e:
                draft = {"schema_error": str(e), "statements": []}
            for stage, data in (("draft", draft), ("checked", verified)):
                keys = []
                for field in ("statements", "limitations"):
                    for item in data.get(field, []):
                        claim = {"text": item["statement"], "refs": sorted(c["passage_id"] for c in item["citations"])}
                        raw = json.dumps([case.stem, claim], sort_keys=True).encode()
                        key = hashlib.sha256(raw).hexdigest()[:12]
                        evidence[case.stem]["claims"][key] = claim
                        keys.append({"key": key, "field": field})
                answers.append({"arm": arm, "stage": stage, "case": case.stem, "claims": keys,
                                "schema_valid": "schema_error" not in data,
                                "abstained": data.get("status") == "insufficient_evidence",
                                "seconds": row["seconds"], "usage": row.get("usage", {})})
    for row in evidence.values():
        row["claims"] = dict(sorted(row["claims"].items()))
    write_json(folder / ("blind-in-progress.json" if partial else "blind-packet.json"), evidence)
    return evidence, answers


def score(folder, *, round2=False):
    evidence, answers = build_packet(folder, round2=round2)
    grades = read(ROUND2_GRADES if round2 else GRADES)
    keys = set().union(*(set(case["claims"]) for case in evidence.values()))
    if keys != set(grades):
        raise ValueError("Every distinct statement and citation combination needs a grade.")
    summary = {}
    for arm in dict.fromkeys(a["arm"] for a in answers):
        summary[arm] = {}
        for stage in ("draft", "checked"):
            rows = []
            for a in (x for x in answers if x["stage"] == stage and x["arm"] == arm):
                targets = evidence[a["case"]]["targets"]
                covered = set()
                limitations_cover = set()
                main_facets = set()
                limitation_facets = set()
                limitations = 0
                errors = extras = supported = statements = 0
                for entry in a["claims"]:
                    grade = grades[entry["key"]]
                    if any(i < 1 or i > len(targets) for i in grade["targets"]):
                        raise ValueError("Unexpected target index")
                    errors += int(not grade["supported"])
                    if entry["field"] == "limitations":
                        limitations += 1
                        if grade["supported"] and grade["responsive"]:
                            limitations_cover.update(grade["targets"])
                            limitation_facets.update(grade.get("facets", []))
                    if entry["field"] == "statements":
                        statements += 1
                        supported += int(grade["supported"])
                        extras += int(not grade["responsive"])
                        if grade["supported"] and grade["responsive"]:
                            covered.update(grade["targets"])
                            main_facets.update(grade.get("facets", []))
                for target, required in COMPOUND_TARGETS.get(a["case"], {}).items():
                    if required <= main_facets:
                        covered.add(target)
                    elif required <= main_facets | limitation_facets:
                        limitations_cover.add(target)
                rows.append({"case": a["case"], "covered": len(covered), "expected": len(targets),
                             "complete": int(bool(targets) and len(covered) == len(targets)),
                             "correct_abstention": int(not targets and a["abstained"]),
                             "material_errors": errors, "supported_statements": supported,
                             "limitations": limitations,
                             "limitations_only": len(limitations_cover - covered),
                             "statements": statements, "off_topic_statements": extras,
                             "stopped_at_token_limit": int(a["usage"].get("done_reason") == "length"),
                             "output_tokens": a["usage"].get("eval_count", 0),
                             "input_tokens": a["usage"].get("prompt_eval_count", 0),
                             "valid": int(a["schema_valid"]), "seconds": a["seconds"]})
            total = {k: sum(r[k] for r in rows) for k in rows[0] if k not in {"case","seconds"}}
            summary[arm][stage] = {**total, "median_writer_seconds": median(r["seconds"] for r in rows), "cases": rows}
    write_json(folder / "results.json", summary)
    if round2:
        write_json(folder / "paired-coverage.json", paired_coverage(summary))
    for arm in summary:
        print(arm, {s:{k:v for k,v in vals.items() if k!="cases"} for s,vals in summary[arm].items()})


def paired_coverage(summary):
    """Resample answerable questions together across writers, preserving multipart answers."""
    import numpy as np

    comparisons = {}
    for stage in ("draft", "checked"):
        new = [r for r in summary["round2"][stage]["cases"] if r["expected"]]
        expected = np.array([r["expected"] for r in new])
        draws = np.random.default_rng(42173).integers(len(new), size=(20000, len(new)))
        comparisons[stage] = {}
        for arm in ("base", "pilot"):
            other = {r["case"]: r for r in summary[arm][stage]["cases"]}
            delta = np.array([r["covered"] - other[r["case"]]["covered"] for r in new])
            samples = 100 * delta[draws].sum(axis=1) / expected[draws].sum(axis=1)
            comparisons[stage][arm] = {
                "more_questions": int((delta > 0).sum()),
                "fewer_questions": int((delta < 0).sum()),
                "tied_questions": int((delta == 0).sum()),
                "delta_percentage_points": round(float(100 * delta.sum() / expected.sum()), 2),
                "paired_95_percentile_interval": np.quantile(samples, [0.025, 0.975]).round(2).tolist(),
            }
    return comparisons


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("packet","score"))
    parser.add_argument("--folder", default="ollama", choices=("ollama","llama","mlx"))
    parser.add_argument("--round2", action="store_true")
    parser.add_argument("--partial", action="store_true", help="Prepare blinded packets for completed pairs or triples.")
    args = parser.parse_args()
    folder = (ROUND2_ROOT if args.round2 else ROOT) / args.folder
    if args.action == "packet":
        build_packet(folder, round2=args.round2, partial=args.partial)
    else:
        if args.partial:
            parser.error("Only complete paired datasets can be scored.")
        score(folder, round2=args.round2)
