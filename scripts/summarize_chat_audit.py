"""Recompute archived chat coverage and claim-level report grades from their individual rows."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def expanded(group, answers_path):
    assert hashlib.sha256(answers_path.read_bytes()).hexdigest() == group["answers_sha256"]
    rows = group["cases"]
    answers = json.loads(answers_path.read_text())["cases"]
    assert rows.keys() == answers.keys()
    answerable = [r for r in rows.values() if r.get("findings")]
    controls = [r for r in rows.values() if "control_pass" in r]
    locations = Counter(f["where"] for r in answerable for f in r["findings"])
    cited_main = sum(any("](https://" in line for line in r["main"]) for r in answerable)
    return {"questions": len(rows), "answerable": len(answerable), "controls": len(controls),
            "controls_passed": sum(r["control_pass"] for r in controls), "target_locations": dict(locations),
            "expected_findings": locations.total(), "answerable_with_cited_main": cited_main,
            "answerable_without_cited_main": len(answerable) - cited_main,
            "answerable_statuses": dict(Counter(r["status"] for r in answerable)),
            "complete_in_main": sum(all(f["where"] == "main" for f in r["findings"]) for r in answerable),
            "always_abstain": {"covered_expected": 0, "cited_main": 0, "displayed_claims": 0,
                               "supported_fraction": None, "answerable_without_cited_main": len(answerable)}}


def historical(cases, mode):
    rows = [c["modes"][mode] for c in cases.values()]
    finding_labels = Counter(f["label"] for r in rows for f in r["findings"])
    answerable = [c["modes"][mode] for c in cases.values() if c["expected"]]
    return {"reports": len(rows), "answerable": len(answerable),
            "answering_reports": sum(bool(r["findings"]) for r in rows),
            "answerable_abstentions": sum(not r["findings"] for r in answerable),
            "reports_with_unsupported": sum(any(f["label"] == "unsupported" for f in r["findings"]) for r in rows),
            "displayed_claims": finding_labels.total(), "claim_labels": dict(finding_labels)}


def stages(row):
    if "error" in row:
        return {"error": row["error"]}
    report = row["report"]
    sections = []
    for part in [report, *report.get("comparison_reports", [])]:
        workflow = part.get("workflow")
        if not workflow:
            continue
        searches = workflow.get("searches", [])
        attempts = workflow.get("attempts", [])
        sections.append({
            "claim": part["claim"],
            "distinct_logged_search_hits": len({p for s in searches for p in s["passage_ids"]}),
            "distinct_excerpts_sent": len({p for a in attempts for p in a["passage_ids"]}),
            "attempts": [{"kind": a["kind"], "excerpts": len(a["passage_ids"]),
                          "draft_statements": len(a["draft"]["statements"]),
                          "verification_kept": sum(v["kept"] for v in (a.get("verification") or {}).get("verdicts", [])),
                          "retained_after_scope": a["retained_statements"]} for a in attempts],
            "final_statements": len(part["statements"]),
            "final_verbatim": sum(bool(s.get("verbatim")) for s in part["statements"]),
            "quote_scope_decisions": dict(Counter(r["decision"] for r in workflow.get("quote_reviews", []))),
        })
    return {"status": report["status"], "cited_main": any("](https://" in line for line in row["main"]),
            "recorded_workflow_sections": sections}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("artifacts/runs"))
    parser.add_argument("--answers", type=Path, help="Summarize every recorded workflow in one rendered-chat archive.")
    args = parser.parse_args()
    if args.answers:
        rows = json.loads(args.answers.read_text())["cases"]
        print(json.dumps({case: stages(row) for case, row in rows.items()}, indent=2))
        return
    grades = json.loads((args.runs / "expanded-chat-grades.json").read_text())
    study = json.loads((args.runs / "stage6-final-audit.json").read_text())
    print(json.dumps({"expanded_saved": expanded(grades["saved"], args.runs / "expanded-chat-answers.json"),
                      "expanded_live": expanded(grades["live"], args.runs / "expanded-live-answers.json"),
                      "historical": {mode: historical(study["cases"], mode) for mode in study["metrics"]}},
                     indent=2))


if __name__ == "__main__":
    main()
