"""Paired writer and context-budget study on public literature fixtures.

Run prepare, gemini, then local from the repository root using python -m.
Each question is checkpointed separately so provider failures are resumable.
"""
import argparse
import json
import os
import re
from pathlib import Path
from time import perf_counter, sleep
from unittest.mock import patch

import requests
from dotenv import dotenv_values

from evidence_agent import report as writer
from evidence_agent.plain_language import review_relevance
from evidence_agent.question import analyze_question
from evidence_agent.retrieval import PassageSearch, _load_reranker, reranker_text
from evidence_agent.safety import review_answer
from evidence_agent.verifier import CitationVerifier


OUT = Path("artifacts/runs/gemini-context")
PUBLIC = Path("artifacts/retrieval-public")
GEMINI_MODELS = ("gemini-3.8-flash", "gemini-3.5-flash", "gemini-2.5-flash")
IDS = ("N24", "N01", "N07", "N10", "N11", "N18", "N36", "N39", "N42")
NEW = [
    {"id": "W01", "question": "In the vitamin status review of people with phenylketonuria, were vitamin B12 levels significantly different from controls?",
     "expected": ["There was no significant difference in vitamin B12."], "reference_pmid": "38791104"},
    {"id": "W02", "question": "In the network review of vitamin D and falls in older adults, what happened with daily dosing, and did intermittent dosing prevent falls?",
     "expected": ["Daily 800–1000 IU was associated with a lower risk of falls.", "Intermittent dosing showed no preventive effect."], "reference_pmid": "38698349"},
]


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def cases():
    rows = {r["id"]: r for r in map(json.loads, Path("data/benchmark_expanded.jsonl").read_text().splitlines())}
    return [rows[i] for i in IDS] + NEW


def prepare():
    index = PassageSearch(PUBLIC)
    if index.index.get("full_text_passages"):
        index.restrict_to_abstracts()
    for case in cases():
        path = OUT / "contexts" / (case["id"] + ".json")
        if path.exists() and json.loads(path.read_text()).get("planner_version") == 2:
            continue
        started = perf_counter()
        analysis = analyze_question(case["question"])
        ranked = index.search_multi(analysis.search_queries, 10, candidate_k=60, include_title=True,
                                    keyword_method="bm25", expand_siblings=False)
        fixed = index._expand_top_paper_context(ranked[:8], 8)
        six = index._expand_top_paper_context(ranked[:6], 6)
        all_hits = {p["passage_id"]: p for p in [*ranked, *fixed, *six]}
        parts = analysis.sub_questions if analysis.is_multipart else []
        if not parts:
            clauses = re.split(r",\s+(?:and|but)\s+(?=(?:did|does|do|was|were|is|are|how|what|which|whether)\b)",
                               case["question"], flags=re.I)
            if len(clauses) > 1:
                parts = clauses
        fixed_seconds = perf_counter() - started
        planning_start = perf_counter()
        facet_scores = {}
        for part in parts or [case["question"]]:
            scores = index.reranker.predict([(part, reranker_text(p, include_title=True)) for p in all_hits.values()],
                                            batch_size=16, show_progress_bar=False)
            facet_scores[part] = {pid: float(score) for pid, score in zip(all_hits, scores, strict=True)}
        save(path, {"case": case, "planner_version": 2, "parts": parts, "hits": all_hits, "ranked": [p["passage_id"] for p in ranked],
                    "fixed": [p["passage_id"] for p in fixed], "six": [p["passage_id"] for p in six],
                    "facet_scores": facet_scores, "retrieval_seconds": fixed_seconds,
                    "facet_seconds": perf_counter() - planning_start, "records_sha256": index.index["records_sha256"]})
        print("prepared", case["id"], len(parts), flush=True)


class GeminiError(RuntimeError):
    pass


def gemini_json(user_input, model, instructions, schema, *, options, keep_alive, usage=None):
    # Limit the network payload to the very same public evidence and question the local writer receives.
    key = dotenv_values(".env").get("GEMINI_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not key:
        raise GeminiError("Missing GEMINI_API_KEY")
    body = {"systemInstruction": {"parts": [{"text": instructions}]},
            "contents": [{"role": "user", "parts": [{"text": json.dumps(user_input, ensure_ascii=False)}]}],
            "generationConfig": {"temperature": 0, "responseMimeType": "application/json",
                                 "responseJsonSchema": schema, "maxOutputTokens": 4096}}
    with requests.Session() as session:
        session.trust_env = False
        for attempt in range(2):
            response = session.post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                                    headers={"x-goog-api-key": key}, json=body, timeout=(5, 45), allow_redirects=False)
            if response.ok:
                break
            error = response.json().get("error", {})
            if response.status_code in (429, 500, 503) and not attempt:
                details = error.get("details", [])
                delay = next((d.get("retryDelay") for d in details if d.get("retryDelay")), "2s")
                if float(delay.rstrip("s")) <= 45:
                    sleep(max(1, float(delay.rstrip("s"))))
                    continue
            raise GeminiError(f"HTTP {response.status_code} {error.get('status','')}: {str(error.get('message','')).replace(key, '[redacted]')[:450]}")
    data = response.json()
    cand = next(iter(data.get("candidates", [])), {})
    if cand.get("finishReason") != "STOP":
        raise GeminiError("Incomplete response: " + str(cand.get("finishReason") or data.get("promptFeedback", {}).get("blockReason")))
    if usage is not None:
        usage.update(data.get("usageMetadata", {}), modelVersion=data.get("modelVersion", model))
    return "".join(part.get("text", "") for part in cand.get("content", {}).get("parts", []) if not part.get("thought"))


def generate(ctx, ids, model):
    question = ctx["case"]["question"]
    passages = [ctx["hits"][pid] for pid in ids]
    depth = writer._answer_depth(analyze_question(question))
    usage = {}
    start = perf_counter()
    with patch.object(writer, "_ollama_json", gemini_json if model in GEMINI_MODELS else writer._ollama_json):
        raw = writer._ollama_draft(question, passages, model, instructions=writer._plain_instructions(depth),
                                   options=writer.PLAIN_OLLAMA_OPTIONS, answer_depth=depth, usage=usage)
    draft = writer._resolve_draft(question, passages, raw)
    return {"ids": ids, "model": model, "draft": draft, "usage": usage, "writer_seconds": perf_counter() - start}


def assess(ctx, run, checker):
    start = perf_counter()
    checked = checker.verify(run["draft"]) if run["draft"]["statements"] else run["draft"]
    reviewed = review_relevance(checked, ctx["case"]["question"], writer.DEFAULT_MODEL, lambda: checker)
    final = review_answer(reviewed)
    return {**run, "checked": checked, "reviewed": reviewed, "final": final,
            "rendered": writer.format_report_text(final, plain=True), "review_seconds": perf_counter() - start}


def reserve(ctx):
    if not ctx["parts"]:
        return ctx["six"]
    reserved = [max(ctx["facet_scores"][part], key=ctx["facet_scores"][part].get) for part in ctx["parts"]]
    return list(dict.fromkeys([*reserved, *ctx["fixed"], *ctx["ranked"]]))[:8]


def requested_parts(question, previous):
    """Separate requests after the study description before interpreting nouns in that description."""
    scope = re.match(r"^((?:in|for|among)\b[^,?]+,\s*)(.+)$", question, re.I)
    prefix, body = scope.groups() if scope else ("", question)
    clauses = re.split(r",\s+(?:and|but)\s+(?=(?:did|does|do|is|are|was|were|how|what|which|whether)\b)",
                       body, flags=re.I)
    if len(clauses) > 1:
        return [prefix + part for part in clauses]
    measures = re.search(r"\b(systolic)\s+and\s+(diastolic)(?=\s+(?:blood\s+)?pressure\b)", body, re.I)
    if measures:
        return [prefix + body[:measures.start()] + name + body[measures.end():] for name in measures.groups()]
    objects = re.fullmatch(r"((?:did|does|do)\s+.+?\s+(?:change|affect|improve|reduce|increase|lower)\s+)"
                           r"([^,;?]+?)\s+and\s+([^,;?]+)\??", body, re.I)
    if objects:
        verb, first, second = objects.groups()
        return [prefix + verb + outcome for outcome in (first, second)]
    return previous


def prepare_revised():
    scorer = None
    for case in cases():
        path = OUT / "revised-contexts" / (case["id"] + ".json")
        if path.exists():
            continue
        ctx = json.loads((OUT / "contexts" / path.name).read_text())
        parts = requested_parts(case["question"], ctx["parts"])
        if parts != ctx["parts"]:
            if scorer is None:
                scorer = _load_reranker()
            start = perf_counter()
            ctx["parts"] = parts
            ctx["facet_scores"] = {}
            for part in parts:
                scores = scorer.predict([(part, reranker_text(p, include_title=True)) for p in ctx["hits"].values()],
                                        batch_size=16, show_progress_bar=False)
                ctx["facet_scores"][part] = {pid: float(s) for pid, s in zip(ctx["hits"], scores, strict=True)}
            ctx["facet_seconds"] = perf_counter() - start
        save(path, ctx)


def widen(ctx, ids, first):
    items = first["final"]["statements"]
    covered = {writer._part_key(p) for item in items for p in item.get("question_parts", [])}
    if ctx["parts"]:
        def terms(text):
            return {word[:5] for word in re.findall(r"[a-z]{3,}", text.lower())
                    if word not in {"the", "was", "were", "what", "how", "did", "does", "and", "with", "study", "result"}}
        missing = []
        for part in ctx["parts"]:
            other = set().union(*(terms(p) for p in ctx["parts"] if p != part))
            distinctive = terms(part) - other
            if (writer._part_key(part) not in covered
                    and not any(distinctive & terms(item["statement"]) for item in items)):
                missing.append(part)
    else:
        missing = [] if items else [ctx["case"]["question"]]
    if not missing:
        return ids
    fresh = [pid for pid in ctx["ranked"] if pid not in ids]
    picks = []
    for part in missing:
        scores = ctx["facet_scores"][part]
        eligible = sorted((pid for pid in fresh if scores[pid] > 0), key=scores.get, reverse=True)
        picks.append(eligible)
    extras = []
    for column in range(max(map(len, picks), default=0)):
        for group in picks:
            if column < len(group) and group[column] not in extras:
                extras.append(group[column])
    return ids + extras[:2]


def collect(stage, selected=()):
    checker = None if stage == "gemini" else CitationVerifier()
    for case in cases():
        cid = case["id"]
        if selected and cid not in selected:
            continue
        folder = "revised-contexts" if stage == "revised-local" else "contexts"
        ctx = json.loads((OUT / folder / (cid + ".json")).read_text())
        raw_path = OUT / "gemini-drafts" / (cid + ".json")
        if stage == "gemini":
            if not raw_path.exists():
                model_path = OUT / "writer-model.json"
                models = [json.loads(model_path.read_text())["model"]] if model_path.exists() else GEMINI_MODELS
                for model in models:
                    try:
                        result = generate(ctx, ctx["fixed"], model)
                    except GeminiError as exc:
                        if len(models) == 1 or model == models[-1] or not str(exc).startswith(("HTTP 429", "HTTP 503")):
                            raise
                        print("pilot unavailable", model, flush=True)
                        continue
                    save(model_path, {"model": model})
                    save(raw_path, result)
                    break
        elif stage == "gemini-review":
            path = OUT / stage / (cid + ".json")
            if not path.exists():
                save(path, assess(ctx, json.loads(raw_path.read_text()), checker))
        else:
            def trial(ids):
                path = OUT / "local-drafts" / (cid + "-" + "-".join(str(list(ctx["hits"]).index(pid)) for pid in ids) + ".json")
                if not path.exists():
                    save(path, assess(ctx, generate(ctx, ids, writer.DEFAULT_MODEL), checker))
                return json.loads(path.read_text())
            path = OUT / stage / (cid + ".json")
            if not path.exists():
                initial_ids = reserve(ctx)
                if cases().index(case) % 2:
                    initial, fixed = trial(initial_ids), trial(ctx["fixed"])
                else:
                    fixed, initial = trial(ctx["fixed"]), trial(initial_ids)
                wider = widen(ctx, initial_ids, initial)
                retry = trial(wider) if wider != initial_ids else None
                # Retain the first pass unless the wider one adds a verified question part or more findings.
                def quality(run):
                    findings = run["final"]["statements"]
                    return (len({writer._part_key(p) for f in findings for p in f.get("question_parts", [])}), len(findings))
                best = retry if retry and quality(retry) > quality(initial) else initial
                save(path, {"fixed": fixed, "initial": initial, "retry": retry, "adaptive": best})
        print(stage, cid, flush=True)


if __name__ == "__main__":
    import torch
    torch.set_num_threads(3)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "prepare-revised", "gemini", "local", "revised-local", "gemini-review"))
    parser.add_argument("--ids", nargs="+", help="Only run these case IDs")
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
    elif args.stage == "prepare-revised":
        prepare_revised()
    else:
        collect(args.stage, args.ids)
