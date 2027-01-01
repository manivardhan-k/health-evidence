"""Replay H03 and N24 locally and count change-versus-level warnings in installed chats."""

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
from functools import cache
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import torch

from evidence_agent import plain_language
from evidence_agent.bioasq import write_json
from evidence_agent.expanded_chat_eval import ollama_digest
from evidence_agent.report import DEFAULT_MODEL
from evidence_agent.retrieval import SENTENCE_BREAK
from evidence_agent.verifier import CitationVerifier
from scripts.summarize_chat_audit import stages


RUNS = Path("artifacts/runs")
ROUND2 = RUNS / "claude-round2"
RESERVE = RUNS / "astra-reserve"
ARCHIVES = {
    "development_focused": ROUND2 / "development-final-focused.json",
    "development_remaining": ROUND2 / "development-final-remaining.json",
    "holdout": ROUND2 / "holdout-final.json",
    "reserve": RESERVE / "answers-installed.json",
}


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replay_quote(case, checker):
    question, report = case["question"], case["report"]
    item, = report["statements"]
    quote = item["statement"]
    citation, = item["citations"]
    assert item["verbatim"] and citation["passage_id"] == "37447326:002"
    secondary = " or sodium-to-potassium ratio"
    assert secondary in quote and "potassium excretion different" in question
    both = question.replace("potassium excretion different",
                            "potassium excretion or the sodium-to-potassium ratio different")
    list_gate = plain_language._has_unresolved_list

    def skip_one_pair(text, prompt):
        if text == quote and prompt == question:
            return False
        return list_gate(text, prompt)

    experiments = []
    for label, prompt in (("original", question), ("bypass_list_for_this_quote", question),
                          ("question_names_both_outcomes", both)):
        bypass = label == "bypass_list_for_this_quote"
        gate = patch.object(plain_language, "_has_unresolved_list", skip_one_pair) if bypass else nullcontext()
        with gate, patch.object(plain_language, "_ollama_json", wraps=plain_language._ollama_json) as reviewer:
            result = plain_language.review_answer_quotes(report, prompt, DEFAULT_MODEL, get_checker=checker)
        reviews = result["workflow"]["quote_reviews"]
        if any(r["decision"] == "unavailable" for r in reviews):
            raise RuntimeError(f"Local quote reviewer unavailable for {label}")
        experiments.append({"condition": label, "question": prompt, "installed_list_check": list_gate(quote, prompt),
                            "scope_model_calls": reviewer.call_count, "reviews": reviews,
                            "approved_for_main": any(s.get("quote_for_question") == prompt for s in result["statements"])})
    return {"question": question, "passage": citation, "quote": quote, "archived_main": case["main"],
            "archived_stages": stages(case), "archived_relevance": report["workflow"]["relevance_review"],
            "archived_quote_reviews": report["workflow"]["quote_reviews"],
            "list_check_without_secondary_outcome": list_gate(quote.replace(secondary, ""), question),
            "experiments": experiments}


def replay_fish(case, checker):
    question, report = case["question"], case["report"]
    workflow = report["workflow"]
    attempt, = workflow["attempts"]
    fish = next(s for s in attempt["draft"]["statements"] if "fish was" in s["statement"])
    citation, = fish["citations"]
    assert citation["passage_id"] == "26553347:004"
    fixture = next(r for r in read(ROUND2 / "installed-scoped-pairs.json")["inputs"] if r["id"] == "fish")
    assert fixture["passage"] == citation["text"] and fixture["title"] == citation["title"]
    variants = [
        ("installed_writer", True, fish["statement"]),
        ("archived_fixture", True, fixture["valid"]),
        ("author_uncertainty", True, "The effect of fish intake on dementia risk needs further investigation."),
        ("estimate_with_uncertainty", True, "Fish intake was not significantly associated with dementia risk "
         "(RR 0.79, 95% CI 0.59–1.06, P = 0.113)."),
        ("significant_benefit", False, "Fish intake significantly lowered the risk of dementia."),
        ("proven_absence", False, "Fish intake had no effect on dementia risk."),
    ]
    premises = {"passage": citation["text"], "with_title": citation["title"] + ". " + citation["text"],
                "results_sentence": next(s for s in SENTENCE_BREAK.split(citation["text"]) if "0.79" in s)}
    model = checker()
    inputs = [{**fish, "statement": text} for _, _, text in variants]
    _, verdicts = model._check_statements(inputs)
    scores = {name: model.score_pairs([(text, row["statement"]) for row in inputs], use_windows=True)
              for name, text in premises.items()}
    experiments = []
    for i, (label, faithful, text) in enumerate(variants):
        verdict = verdicts[i]
        experiment = {"condition": label, "faithful": faithful, "claim": text, "app_verdict": verdict,
                      "scores": {name: values[i] for name, values in scores.items()}}
        if faithful and verdict["kept"]:
            candidate = {"status": "draft", "statements": [inputs[i]]}
            with patch.object(plain_language, "_ollama_json", wraps=plain_language._ollama_json) as reviewer:
                result = plain_language.review_relevance(candidate, question, DEFAULT_MODEL, checker)
            reviews = result.get("workflow", {}).get("relevance_review", [])
            if any("error" in r for r in reviews):
                raise RuntimeError(f"Local relevance reviewer unavailable for {label}")
            experiment.update(relevance_model_calls=reviewer.call_count, relevance_trace=reviews,
                              retained_after_relevance=bool(result["statements"]))
        experiments.append(experiment)
    return {"question": question, "passage": citation, "archived_main": case["main"], "archived_stages": stages(case),
            "search_rank": workflow["searches"][0]["passage_ids"].index(citation["passage_id"]) + 1,
            "writer_excerpt_rank": attempt["passage_ids"].index(citation["passage_id"]) + 1,
            "archived_writer_verdict": next(v for v in attempt["verification"]["verdicts"]
                                            if v["statement"] == fish["statement"]),
            "archived_relevance": workflow["relevance_review"],
            "fish_result_sentence": premises["results_sentence"], "experiments": experiments}


def warning_entries(value, path="", statement=None):
    if isinstance(value, list):
        for i, child in enumerate(value):
            yield from warning_entries(child, f"{path}[{i}]", statement)
    if isinstance(value, dict):
        statement = value.get("statement", statement)
        if "change_vs_level" in value.get("scope_warnings", []):
            yield {"path": path, "statement": statement, "verdict": value}
        for key, child in value.items():
            yield from warning_entries(child, f"{path}.{key}", statement)


def count_warnings(archives):
    seen, matches, sets = set(), {}, {}
    for group, archive in archives.items():
        hits = []
        for case_id, case in archive["cases"].items():
            assert case_id not in seen
            seen.add(case_id)
            records = list(warning_entries(case["report"], "report"))
            if records:
                hits.append(case_id)
                matches[case_id] = {"entries": records, "question": case["question"], "main": case["main"]}
        sets[group] = {"questions": len(archive["cases"]), "flagged_question_ids": hits}
    return {"partitions": sets, "distinct_questions": len(seen), "flagged_questions": len(matches),
            "additional_to_H13": sorted(set(matches) - {"H13"}), "flagged_cases": matches}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New JSON output path")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path to preserve previous evidence.")
    archives = {group: read(path) for group, path in ARCHIVES.items()}
    freeze = read(RESERVE / "freeze.json")["versions"]["installed"]
    config = archives["holdout"]["config"]
    for rel, expected in freeze["source_files"].items():
        assert sha(Path(rel)) == expected, rel
    assert all(archive["config"]["app_sha256"] == freeze["source"] for archive in archives.values())
    assert all(archive["config"]["model_digest"] == config["model_digest"] for archive in archives.values())
    if ollama_digest(DEFAULT_MODEL) != config["model_digest"]:
        raise RuntimeError("The required local writer digest is unavailable.")
    torch.set_num_threads(2)
    checker = cache(CitationVerifier)
    result = {"started_utc": datetime.now(timezone.utc).isoformat(), "app_sha256": freeze["source"],
              "writer": DEFAULT_MODEL, "writer_digest": config["model_digest"],
              "verifier_revision": config["hf_revisions"]["citation_verifier"],
              "archives_sha256": {str(path): sha(path) for path in ARCHIVES.values()},
              "H03": replay_quote(archives["holdout"]["cases"]["H03"], checker),
              "N24": replay_fish(archives["development_remaining"]["cases"]["N24"], checker),
              "H13": count_warnings(archives)}
    write_json(args.output, result)
    print(args.output)


if __name__ == "__main__":
    main()
