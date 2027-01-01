"""Compare drafting from all first-stage passages versus the top eight."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import requests
import torch

from . import report
from .bioasq import write_json
from .question import analyze_question
from .report_eval import _ollama_models
from .retrieval import PassageSearch
from .verifier import CitationVerifier
from .workflow import EXTRA_SEARCH_LIMIT, REPORT_KEYWORD_METHOD

OUTPUT = Path("artifacts/runs/all-vs-focused-passages.json")
CASE_IDS = {"01", "04", "07", "11", "13", "14", "19", "22"}
CONTEXT_TOKENS = 32768


def prepare() -> dict:
    raw = Path("data/benchmark.jsonl").read_bytes()
    index = PassageSearch(report.PUBLIC_INDEX)
    cases = {}
    for case in map(json.loads, raw.splitlines()):
        if case["id"] not in CASE_IDS:
            continue
        analysis = analyze_question(case["question"])
        candidates = {}

        def capture(search):
            def search_and_record(*args):
                hits = search(*args)
                for hit in hits:
                    candidates.setdefault(hit["passage_id"], hit)
                return hits
            return search_and_record

        start = perf_counter()
        with (patch.object(index, "_vector_search", capture(index._vector_search)),
              patch.object(index, "_keyword_search", capture(index._keyword_search))):
            focused = index.search_multi(
                analysis.search_queries, EXTRA_SEARCH_LIMIT, candidate_k=report.REPORT_CANDIDATE_K,
                expand_siblings=False, keyword_method=REPORT_KEYWORD_METHOD,
            )
        chosen = {hit["passage_id"]: hit for hit in focused}
        assert chosen.keys() <= candidates.keys()
        case.update(focused_ids=list(chosen), full=list({**chosen, **{i: p for i, p in candidates.items() if i not in chosen}}.values()),
                    queries=analysis.search_queries, answer_depth=report._answer_depth(analysis),
                    retrieval_seconds=perf_counter()-start)
        cases[case["id"]] = case
    return {"benchmark_sha256": hashlib.sha256(raw).hexdigest(), "corpus": index.index,
            "options": {**report.PLAIN_OLLAMA_OPTIONS, "num_ctx": CONTEXT_TOKENS},
            "instructions": {d: report._plain_instructions(d) for d in ("brief", "detailed")},
            "design": "Identical leading selected passages and identical JSON schema in both arms. The full arm appends every remaining deduplicated first-stage candidate in retrieval order. Same-paper expansion and answer recovery are outside this comparison.",
            "cases": cases, "runs": {}}


def send(user_input, model, instructions, schema, *, options, keep_alive, usage):
    # Use the same grammar for both arms. Measure the accuracy of passage IDs
    # afterward, against the passages sent on that specific request.
    schema["$defs"]["DraftStatement"]["properties"]["passage_ids"]["items"] = {"type": "string"}
    user_text = json.dumps(user_input, ensure_ascii=False)
    payload = {"model": model, "stream": False, "think": False, "truncate": False, "shift": False,
               "keep_alive": keep_alive,
               "format": schema, "options": {"temperature": 0, **options},
               "messages": [{"role": "system", "content": instructions}, {"role": "user", "content": user_text}]}
    usage.update(
        input_bytes=len(user_text.encode("utf-8")),
        input_sha256=hashlib.sha256(user_text.encode("utf-8")).hexdigest(),
        context_limit=options["num_ctx"],
        output_limit=options["num_predict"],
    )
    with requests.Session() as session:
        session.trust_env = False
        response = session.post(report.OLLAMA_CHAT, json=payload, timeout=(5, 600))
        if not response.ok:
            raise report.ReportError(f"Ollama HTTP {response.status_code}: {response.text[:240]}")
    result = response.json()
    for field in ("load_duration", "prompt_eval_count", "prompt_eval_duration", "eval_count", "eval_duration",
                  "done_reason", "total_duration"):
        usage[field] = result.get(field)
    prompt_tokens = result.get("prompt_eval_count", 0)
    if not 0 < prompt_tokens <= options["num_ctx"] - options["num_predict"]:
        raise report.ReportError("The run lacks verified space for the complete prompt and configured output.")
    if not result.get("done") or result.get("done_reason") == "length":
        raise report.ReportError("Ollama did not complete the structured output.")
    return result["message"]["content"]


def run() -> None:
    torch.set_num_threads(3)
    study = json.loads(OUTPUT.read_text()) if OUTPUT.exists() else prepare()
    writer = next(x for x in _ollama_models("tags") if x["name"] == report.DEFAULT_MODEL)
    digest = writer["digest"]
    assert study.get("model_digest", digest) == digest
    study.update(model=writer["name"], model_digest=digest)
    write_json(OUTPUT, study)
    checker = CitationVerifier()
    with patch.object(report, "_ollama_json", send):
        for i, (key, case) in enumerate(study["cases"].items()):
            rows = study["runs"].setdefault(key, {})
            for arm in (("focused", "all") if i % 2 == 0 else ("all", "focused")):
                if arm in rows and not rows[arm].get("error"):
                    continue
                passages = case["full"]
                if arm == "focused":
                    passages = passages[:len(case["focused_ids"])]
                row = {"passage_count": len(passages), "usage": {}}
                start = perf_counter()
                try:
                    row["raw"] = report._ollama_draft(
                        case["question"], passages, writer["name"], instructions=study["instructions"][case["answer_depth"]],
                        options=study["options"], keep_alive=0, usage=row["usage"], answer_depth=case["answer_depth"],
                    )
                    row["draft_seconds"] = perf_counter() - start
                    parsed = report.ReportDraft.model_validate_json(row["raw"])
                    ids = {p["passage_id"] for p in passages}
                    row["invalid_ids"] = sorted({pid for item in parsed.statements for pid in item.passage_ids if pid not in ids})
                    if not row["invalid_ids"]:
                        draft = report._resolve_draft(case["question"], passages, row["raw"])
                        row.update(draft=draft, checked=checker.verify(draft))
                except (requests.RequestException, ValueError, report.ReportError) as exc:
                    row["error"] = str(exc)
                row["elapsed_seconds"] = perf_counter() - start
                rows[arm] = row
                write_json(OUTPUT, study)
                print(key, arm, row["passage_count"], row["usage"].get("prompt_eval_count"), row.get("error", ""), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true", help="Freeze paired inputs without calling the writer.")
    if parser.parse_args().prepare:
        torch.set_num_threads(3)
        if OUTPUT.exists():
            parser.error(f"{OUTPUT} already exists")
        write_json(OUTPUT, prepare())
    else:
        run()
