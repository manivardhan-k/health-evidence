"""Confirm selected cutoff effects in checked writing and replay matched first drafts through Streamlit."""
import argparse
import json
from unittest.mock import patch

from evidence_agent import workflow
from evidence_agent.expanded_chat_eval import run_case
from evidence_agent.question import analyze_question
from evidence_agent import report as writer
from evidence_agent.verifier import CitationVerifier
from scripts.compare_writer_context import OUT, assess, cases, generate, save


def read(path):
    return json.loads(path.read_text())


def paper_answers():
    checker = CitationVerifier()
    # The rank-nine crossover, a rank-four miss, a direct methods control and the fictional trial.
    for cid in ("D15", "D13", "D08", "D11"):
        doc = read(OUT / "paper-depth" / (cid + ".json"))
        cache = {}
        for cap in (("3", "10") if cid != "D08" else ("0", "3")):
            path = OUT / "paper-answers" / f"{cid}-{cap}.json"
            hits = doc["arms"][cap]["selected"]
            ids = tuple(p["passage_id"] for p in hits)
            if path.exists():
                cache[ids] = read(path)
                continue
            ctx = {"case": {"question": doc["question"]}, "hits": {p["passage_id"]: p for p in hits}}
            if ids not in cache:
                cache[ids] = assess(ctx, generate(ctx, list(ids), writer.DEFAULT_MODEL), checker)
            save(path, cache[ids])
            print("paper", cid, cap, flush=True)


def reconstruct(draft):
    def entry(item):
        return {"statement": item["statement"], "passage_ids": [c["passage_id"] for c in item["citations"]],
                "question_parts": item.get("question_parts", [])}
    return {"answerable": bool(draft["statements"]), "statements": [entry(i) for i in draft["statements"]],
            "limitations": [entry(i) for i in draft.get("limitations", [])],
            "unanswered_parts": draft.get("unanswered_parts", []), "partial": draft.get("partial", False)}


def chat_answers(*, adaptive=False):
    original = workflow._ollama_draft
    original_search = workflow.PassageSearch.search_multi
    order = dict.fromkeys(["N24", "N36", "N39", *(c["id"] for c in cases())])
    for position, cid in enumerate(order):
        ctx = read(OUT / ("revised-contexts" if adaptive else "contexts") / (cid + ".json"))
        question = ctx["case"]["question"]
        names = ("qwen8", "gemini8") if position < 3 or position % 2 == 0 else ("gemini8", "qwen8")
        for name in (("adaptive",) if adaptive else names):
            path = OUT / "chat" / f"{cid}-{name}.json"
            if path.exists():
                continue
            if adaptive:
                stored = read(OUT / "revised-local" / (cid + ".json"))["adaptive"]
                if stored["ids"] == ctx["fixed"]:
                    same = read(OUT / "chat" / f"{cid}-qwen8.json")
                    if stored["draft"] != read(OUT / "local" / (cid + ".json"))["fixed"]["draft"]:
                        raise ValueError("The two eight-excerpt drafts differ")
                    save(path, {**same, "writer": name, "identical_replay": f"{cid}-qwen8"})
                    continue
            else:
                stored = (read(OUT / "local" / (cid + ".json"))["fixed"] if name == "qwen8"
                          else read(OUT / "gemini-drafts" / (cid + ".json")))
            budget = len(stored["ids"])
            count = 0
            initial_search = False
            def search(index, queries, count, **kw):
                nonlocal initial_search
                if adaptive and not initial_search and list(queries) == analyze_question(question).search_queries:
                    initial_search = True
                    ranked = original_search(index, queries, 10, **{**kw, "expand_siblings": False})
                    if [hit["passage_id"] for hit in ranked] != ctx["ranked"] or count != budget:
                        raise ValueError(f"Abstract ranking or workflow budget changed for {cid}")
                    return [ctx["hits"][pid] for pid in stored["ids"]]
                return original_search(index, queries, count, **kw)
            def first_draft(claim, passages, model, **options):
                nonlocal count
                count += 1
                if count > 1:
                    return original(claim, passages, model, **options)
                depth = writer._answer_depth(analyze_question(claim))
                fields = ("passage_id", "title", "heading", "text")
                supplied = [[p[k] for k in fields] for p in passages]
                frozen = [[ctx["hits"][pid][k] for k in fields] for pid in stored["ids"]]
                if (claim != question or options["answer_depth"] != depth or
                        options["instructions"] != writer._plain_instructions(depth) or supplied != frozen
                        or options["options"] != writer.PLAIN_OLLAMA_OPTIONS):
                    raise ValueError(f"First prompt differs from the frozen pair for {cid}")
                return reconstruct(stored["draft"])
            with (patch.object(workflow, "_ollama_draft", first_draft),
                  patch.object(workflow, "EXTRA_SEARCH_LIMIT", budget),
                  patch.object(workflow.PassageSearch, "search_multi", search)):
                answer = run_case(question, "Saved collection")
            save(path, {"writer": name, "first_draft_replayed": bool(count), "draft_invocations": count, **answer})
            print("chat", cid, name, count, flush=True)


if __name__ == "__main__":
    import torch
    torch.set_num_threads(3)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("paper", "chat", "adaptive-chat"))
    stage = parser.parse_args().stage
    if stage == "paper":
        paper_answers()
    else:
        chat_answers(adaptive=stage == "adaptive-chat")
