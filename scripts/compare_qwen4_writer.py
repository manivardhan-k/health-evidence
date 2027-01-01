"""Compare the app's Qwen3 writer with a free Qwen4 server on frozen public excerpts."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import requests

from evidence_agent import report
from evidence_agent.bioasq import write_json
from evidence_agent.question import analyze_question
from evidence_agent.verifier import CitationVerifier


OUT = Path("artifacts/runs/qwen4-writer-pilot")
RUN = OUT / "shared-instructions"
ARCHIVE = Path("artifacts/runs/gemini-context/contexts")
QWEN4 = "qwen4-35b-a3b"
CASES = ("N24", "N39", "N42", "D01", "N36", "D02")
NEW = {
    "D01": {
        "question": "In the DiGest trial in women with gestational diabetes, did the groups differ "
                    "in maternal weight change to 36 weeks or standardized birth weight?",
        "expected": ["No clear between-group difference in maternal weight change to 36 weeks.",
                     "No clear between-group difference in standardized birth weight."],
        "reference_pmid": "39972237",
    },
    "D02": {
        "question": "In the randomized trial comparing aquatic and land-based closed kinetic chain exercises, "
                    "which group improved more on the 40-meter walk test after baseline adjustment?",
        "expected": ["The land-based group improved more on the 40-meter walk test after baseline adjustment."],
        "reference_pmid": "42582664",
    },
}


def read(path):
    return json.loads(path.read_bytes())


def app_draft(ctx, usage=None):
    return report._ollama_draft(
        ctx["question"], ctx["passages"], report.DEFAULT_MODEL,
        instructions=report._plain_instructions(ctx["answer_depth"]),
        options=report.PLAIN_OLLAMA_OPTIONS, answer_depth=ctx["answer_depth"], usage=usage,
    )


def request_contract(ctx):
    def capture(payload, _model, instructions, schema, *, options, **_):
        return {"messages": [{"role": "system", "content": instructions},
                             {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
                "schema": schema, "max_tokens": options["num_predict"]}

    with patch.object(report, "_ollama_json", capture):
        return app_draft(ctx)


def frozen_prompt(contract):
    system, user = contract["messages"]
    schema = json.dumps(contract["schema"], separators=(",", ":"))
    return [{"role": "system", "content": system["content"] + "\nReturn a single JSON object matching this schema: " + schema}, user]


def digest(messages):
    return hashlib.sha256(json.dumps(messages, ensure_ascii=False).encode()).hexdigest()


def prepare():
    from evidence_agent.pmc_library import LIBRARY_INDEX
    from evidence_agent.retrieval import PassageSearch

    index = None
    for case_id in CASES:
        path = OUT / "inputs" / f"{case_id}.json"
        if path.exists():
            continue
        if case_id in NEW:
            case = NEW[case_id]
            if index is None:
                index = PassageSearch(LIBRARY_INDEX)
            ranked = index.search_multi(analyze_question(case["question"]).search_queries, 10, candidate_k=60,
                                        include_title=True, keyword_method="bm25", expand_siblings=False)
            passages = index._expand_top_paper_context(ranked[:8], 8)
        else:
            archived = read(ARCHIVE / f"{case_id}.json")
            case = archived["case"]
            passages = [archived["hits"][pid] for pid in archived["fixed"]]
        ctx = {"case": case_id, "question": case["question"], "expected": case["expected"],
               "reference_pmid": case.get("reference_pmid"), "passages": passages,
               "answer_depth": report._answer_depth(analyze_question(case["question"]))}
        messages = frozen_prompt(request_contract(ctx))
        write_json(path, {**ctx, "messages": messages, "prompt_sha256": digest(messages)})


def local_reply(ctx):
    usage = {}
    result = app_draft(ctx, usage)
    return result, {"model": report.DEFAULT_MODEL, "usage": usage,
                    "truncated": usage.get("done_reason") == "length"}


def free_reply(contract):
    server = os.environ.get("QWEN4_BASE_URL", "").strip().rstrip("/")
    if not server:
        raise ValueError("Set QWEN4_BASE_URL to the endpoint for this optional Qwen4 experiment.")
    payload = {"model": QWEN4, "messages": contract["messages"], "temperature": 0,
               "max_tokens": contract["max_tokens"], "reasoning_effort": "off",
               "response_format": {"type": "json_schema", "json_schema": {
                   "name": "medical_draft", "strict": True, "schema": contract["schema"]}}}
    with requests.Session() as session:
        session.trust_env = False
        response = session.post(server + "/chat/completions", json=payload, timeout=(10, 160), allow_redirects=False)
        response.raise_for_status()
        data = response.json()
    if data.get("model", "").lower() not in {QWEN4, QWEN4 + "-ud-q4_k_m"}:
        raise RuntimeError("The free server did not report the requested Qwen4 model.")
    choice = data["choices"][0]
    result = choice["message"]["content"]
    if not isinstance(result, str) or not result.strip():
        raise RuntimeError("The free server returned an empty final answer.")
    usage = data.get("usage") or {}
    return result, {"model": data["model"], "provider": "configured Qwen4 endpoint", "usage": {
        k: usage[k] for k in ("prompt_tokens", "completion_tokens") if k in usage},
        "truncated": choice.get("finish_reason") == "length"}


def generate(arm, cases):
    for case_id in cases:
        ctx = read(OUT / "inputs" / f"{case_id}.json")
        contract = request_contract(ctx)
        if digest(frozen_prompt(contract)) != ctx["prompt_sha256"]:
            raise ValueError(f"The app prompt or passages changed for {case_id}.")
        path = RUN / arm / f"{case_id}.json"
        if path.exists():
            if read(path)["prompt_sha256"] != ctx["prompt_sha256"]:
                raise ValueError(f"Stored draft for {case_id} has a different input.")
            continue
        started = monotonic()
        content, meta = local_reply(ctx) if arm == "app" else free_reply(contract)
        record = {"case": case_id, "prompt_sha256": ctx["prompt_sha256"], "raw": content,
                  "writer_seconds": round(monotonic() - started, 2), **meta}
        try:
            record["draft"] = report._resolve_draft(ctx["question"], ctx["passages"], content)
        except report.ReportError as exc:
            record["schema_error"] = str(exc)
        write_json(path, record)
        print(arm, case_id, record["writer_seconds"], "s", record.get("schema_error", "valid"), flush=True)


def verify(setting):
    import torch
    from safetensors.torch import load_file
    from evidence_agent import verifier
    from evidence_agent.clinical_verifier_study import OUTPUT

    torch.set_num_threads(2)
    checker = CitationVerifier()
    threshold = verifier.SUPPORT_THRESHOLD
    target = RUN / "checked"
    if setting != "installed":
        checkpoint = OUTPUT / "candidate.safetensors"
        calibration = read(OUTPUT / "calibration-validation.json")
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != calibration["candidate_sha256"]:
            raise ValueError("The tuned weights differ from the calibrated checkpoint.")
        checker.model.load_state_dict(load_file(checkpoint), strict=False)
        if setting == "calibrated":
            threshold = calibration["threshold"]
        target = RUN / f"checked-{setting}"
    with patch.object(verifier, "SUPPORT_THRESHOLD", threshold):
        for arm in ("app", "strata"):
            for path in sorted((RUN / arm).glob("*.json")):
                row = read(path)
                if "draft" in row:
                    result = checker.verify(row["draft"])
                    write_json(target / arm / path.name, {**result, "pilot_checker": setting})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "app", "strata", "verify"))
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    parser.add_argument("--checker", choices=("installed", "tuned", "calibrated"), default="installed")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "verify":
        verify(args.checker)
    else:
        generate(args.action, args.cases)
