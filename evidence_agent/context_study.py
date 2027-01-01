"""Paired excerpt-budget and encoder study on frozen, locally cached health questions."""
import argparse
import json
from functools import cache
from unittest.mock import patch
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from safetensors.torch import load_file

from . import workflow
from .bioasq import write_json
from .filter_benchmark import _bm25, _fuse, _metrics, _ordered
from .plain_language import explain_selected_findings, review_relevance
from .reranker_study import _load_cross_encoder, _rank_cases
from .question import analyze_question
from .report import DEFAULT_MODEL, PLAIN_OLLAMA_OPTIONS, _answer_depth, _ollama_draft, _plain_instructions, _resolve_draft
from .retrieval import PassageSearch, _embedding_text, _load_model, reranker_text
from .retrieval_study import STUDY_OUTPUT, _encode, _load_encoder, _restore
from .safety import review_answer
from .verifier import CitationVerifier

# Include multi-outcome, numeric, null, comparative and no-evidence questions.
CASES = {"01", "04", "07", "11", "13", "14", "19", "22"}
DEPTHS = (6, 8, 10, 12, 15)
OUTPUT = Path("artifacts/runs/paired-context-study.json")


def _encoder(name):
    if name == "minilm":
        model = _load_model(local_files_only=True)
        return lambda texts: model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    cpu = torch.device("cpu")
    model, tokenizer = _load_encoder(cpu)
    _restore(model, load_file(str(STUDY_OUTPUT / "best-trained-block.safetensors")))
    return lambda texts: _encode(model, tokenizer, texts, cpu)


def _questions():
    rows = map(json.loads, Path("data/benchmark.jsonl").read_text().splitlines())
    return [q for q in rows if q["id"] in CASES]


def run():
    torch.set_num_threads(4)
    questions = _questions()
    index = PassageSearch(Path("artifacts/retrieval-public"))
    rows = index._collection().get(include=["metadatas", "documents"])
    corpus = sorted(({"passage_id": pid, "text": doc, **meta} for pid, doc, meta in
                     zip(rows["ids"], rows["documents"], rows["metadatas"], strict=True)), key=lambda p: p["passage_id"])
    texts = [_embedding_text(p["heading"], p["text"]) for p in corpus]
    checker = CitationVerifier()
    results = {"records_sha256": index.index["records_sha256"], "cutoffs": DEPTHS, "questions": questions,
               "design": "Same exact dense cosine search, BM25 over title and text, title-aware reranker, writer prompt and verifier. First draft only. Each selected context uses the app's sibling expansion.", "encoders": {}}
    writer_cache = {}
    for name in ("minilm", "pubmedbert"):
        start = perf_counter()
        encode = _encoder(name)
        vectors = encode(texts)
        trials = results["encoders"][name] = {"encode_seconds": perf_counter()-start, "cases": {}}

        def dense(query, k):
            scores = vectors @ encode([query])[0]
            return [{**corpus[i], "score": float(scores[i])} for i in np.argsort(-scores, kind="stable")[:k]]

        index._vector_search = dense
        for q in questions:
            start = perf_counter()
            ranked = index.search_multi(analyze_question(q["question"]).search_queries, max(DEPTHS),
                                        candidate_k=60, include_title=True, expand_siblings=False, keyword_method="bm25")
            result = trials["cases"][q["id"]] = {"retrieval_seconds": perf_counter()-start, "depths": {}}
            for k in DEPTHS:
                hits = index._expand_top_paper_context(ranked[:k], k)
                ids = [hit["passage_id"] for hit in hits]
                key = (q["id"], tuple(ids))
                if key not in writer_cache:
                    usage = {}
                    depth = _answer_depth(analyze_question(q["question"]))
                    raw = _ollama_draft(q["question"], hits, DEFAULT_MODEL, instructions=_plain_instructions(depth),
                                        options={**PLAIN_OLLAMA_OPTIONS, "num_ctx": 8192}, usage=usage,
                                        answer_depth=depth)
                    draft = _resolve_draft(q["question"], hits, raw)
                    checked = checker.verify(draft)
                    writer_cache[key] = {"statements": checked["statements"], "usage": usage}
                result["depths"][k] = {"passage_ids": ids, **writer_cache[key]}
                write_json(OUTPUT, results)
            print(name, q["id"], flush=True)


def elbow():
    import hashlib

    raw = Path("data/cache/retrieval-study/benchmark.json").read_bytes()
    benchmark = json.loads(raw)
    passages = sorted(benchmark["passages"], key=lambda hit: hit["passage_id"])
    ids = [hit["passage_id"] for hit in passages]
    texts = [reranker_text(hit, include_title=False) for hit in passages]
    titles = [reranker_text(hit, include_title=True) for hit in passages]
    cases = [q for q in benchmark["questions"] if q["split"] in ("validation", "test") and q["matched_passage_ids"]]
    queries = [q["query"] for q in cases]
    keyword = _ordered(_bm25(texts, queries), positive_only=True)
    cpu = torch.device("cpu")
    ranker, tokenizer = _load_cross_encoder(cpu)
    results = {"source_sha256": hashlib.sha256(raw).hexdigest(), "cutoffs": "3..20 inclusive",
               "selection": "Maximum distance above normalized chord on validation. Fixed title-aware reranker and 60 candidates per method.",
               "encoders": {}}
    for name in ("minilm", "pubmedbert"):
        encode = _encoder(name)
        semantic = _ordered(encode(queries) @ encode(texts).T)
        pools = [_fuse(v[:60], w[:60]) for v, w in zip(semantic, keyword, strict=True)]
        ranks = _rank_cases(ranker, tokenizer, cases, pools, titles, ids, cpu)
        split_rows = results["encoders"][name] = {}
        for split in ("validation", "test"):
            subset = [i for i, q in enumerate(cases) if q["split"] == split]
            qs, rr = [cases[i] for i in subset], [ranks[i] for i in subset]
            curve = {k: _metrics(qs, ids, rr, k)["recall"] for k in range(3, 21)}
            gain = curve[20] - curve[3]
            knee = max(curve, key=lambda k: (curve[k] - curve[3]) / gain - (k - 3) / 17) if gain else 3
            split_rows[split] = {"questions": len(qs), "recall": curve, "elbow": knee}
    write_json(Path("artifacts/runs/excerpt-elbow.json"), results)


def chat(*, confirmation=False):
    index = PassageSearch(Path("artifacts/retrieval-public"))
    get_checker = cache(CitationVerifier)
    results = {"encoder": "MiniLM", "keyword": "BM25", "records_sha256": index.index["records_sha256"],
               "context_tokens": PLAIN_OLLAMA_OPTIONS["num_ctx"], "cases": {}}
    with patch.object(workflow, "PassageSearch", lambda _: index):
        questions = _questions()
        budgets = (6, 8, 15)
        filename = "chat-excerpt-budgets.json"
        if confirmation:
            rows = map(json.loads, Path("data/benchmark.jsonl").read_text().splitlines())
            questions = [q for q in rows if q["id"] not in CASES]
            budgets = (6, 8)
            filename = "chat-excerpt-confirmation.json"
        for q in questions:
            row = results["cases"][q["id"]] = {"question": q["question"], "expected": q["expected"], "depths": {}}
            for k in budgets:
                with patch.object(workflow, "EXTRA_SEARCH_LIMIT", k):
                    start = perf_counter()
                    report = workflow.run_workflow(q["question"], plain=True, top_k=k, get_checker=get_checker)
                row["depths"][k] = {"report": report, "seconds": perf_counter() - start}
                write_json(Path("artifacts/runs") / filename, results)


def presentation():
    """Replay only the answer-presentation steps on the fixed eight-excerpt reports."""
    root = Path("artifacts/runs")
    reports = {}
    for filename in ("chat-excerpt-budgets.json", "chat-excerpt-confirmation.json"):
        for case_id, case in json.loads((root / filename).read_text())["cases"].items():
            reports[case_id] = case["depths"]["8"]["report"]
    # Use the same corrected baseline as the published excerpt-budget audit.
    correction = json.loads((root / "excerpt-answer-audit.json").read_text())["post_fix"]
    reports[correction["changed_case"]] = json.loads((root / correction["evidence"]).read_text())["8"]
    get_checker = cache(CitationVerifier)
    results = {}
    for case_id, original in sorted(reports.items()):
        question = original["claim"]
        result = explain_selected_findings(original, question, DEFAULT_MODEL, get_checker)
        if result is not original:
            result = review_relevance(result, question, DEFAULT_MODEL, get_checker)
        shown = review_answer(result)
        results[case_id] = {
            "question": question, "before": original["statements"], "after": shown["statements"],
            "traces": result["workflow"].get("excerpt_explanations", []), "status": shown["status"],
        }
    write_json(root / "v1-plain-replay.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("draft", "elbow", "chat", "confirm", "presentation"), nargs="?", default="draft")
    args = parser.parse_args()
    torch.set_num_threads(4)
    {"draft": run, "elbow": elbow, "chat": chat, "confirm": lambda: chat(confirmation=True),
     "presentation": presentation}[args.study]()
