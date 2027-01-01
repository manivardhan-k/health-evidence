"""Compare the installed and tuned citation checkers on identical, already-graded writer drafts."""

import json

import torch
from safetensors.torch import load_file

from evidence_agent.bioasq import write_json
from evidence_agent.clinical_verifier_study import OUTPUT
from evidence_agent.verifier import CitationVerifier
from scripts.score_writer_context import KEY, ROOT, arms, key


def score_writer_drafts(checker):
    grades = json.loads(KEY.read_bytes())["grades"]
    grades.update(json.loads(KEY.with_name("clinical-verifier-replay-grades.json").read_bytes()))
    writers = {}
    for writer in ("qwen8", "gemini8"):
        rows = []
        for path in sorted((ROOT / "contexts").glob("*.json")):
            case = json.loads(path.read_bytes())["case"]
            report = checker.verify(arms(path.stem)[writer]["draft"])
            covered, errors, ungraded = set(), 0, []
            for item in report["statements"]:
                grade = grades.get(key(path.stem, item))
                if grade is None:
                    ungraded.append(item)
                    continue
                errors += int(grade["material_error"])
                covered.update(grade["findings"])
            rows.append({"case": path.stem, "findings": sorted(covered), "expected": len(case["expected"]),
                         "material_errors": errors, "ungraded": ungraded})
        writers[writer] = {"covered": sum(len(r["findings"]) for r in rows), "expected": sum(r["expected"] for r in rows),
                           "material_errors": sum(r["material_errors"] for r in rows),
                           "ungraded": sum(len(r["ungraded"]) for r in rows), "cases": rows}
    return writers


def run():
    checker = CitationVerifier()
    torch.set_num_threads(2)
    results = {}
    for model in ("installed", "candidate"):
        if model == "candidate":
            checker.model.load_state_dict(load_file(OUTPUT / "candidate.safetensors"), strict=False)
        results[model] = score_writer_drafts(checker)
        for writer, scores in results[model].items():
            print(model, writer, {k: v for k, v in scores.items() if k != "cases"}, flush=True)
    write_json(OUTPUT / "writer-draft-replay.json", results)


if __name__ == "__main__":
    run()
