"""Compare retrieval methods against hand-labeled development questions."""

import json
from pathlib import Path
from statistics import mean

from .retrieval import (
    CANDIDATES_PER_METHOD, RERANKER_NAME, RERANKER_REVISION, SEARCH_METHODS,
    PassageSearch, RetrievalError,
)

DEFAULT_QUESTIONS = Path("data/retrieval_dev.json")


def evaluate_retrieval(index_dir: Path, questions_path: Path, top_k: int) -> dict:
    if top_k < 1:
        raise RetrievalError("Provide a positive top-k value.")
    try:
        development = json.loads(questions_path.read_text(encoding="utf-8"))
        snapshot = development["records_sha256"]
        questions = development["questions"]
        if not isinstance(questions, list) or not questions:
            raise ValueError("expected a nonempty questions list")
    except (KeyError, TypeError, ValueError) as exc:
        raise RetrievalError(f"Invalid development questions file: {questions_path}.") from exc

    index = PassageSearch(index_dir)
    if snapshot != index.index["records_sha256"]:
        raise RetrievalError("These passage labels belong to a different corpus snapshot.")

    cases = []
    recalls = {method: [] for method in SEARCH_METHODS}
    candidate_recalls = []
    candidate_k = max(CANDIDATES_PER_METHOD, top_k)
    for case in questions:
        if (
            not isinstance(case, dict)
            or not isinstance(case.get("query"), str)
            or not case["query"].strip()
            or not isinstance(case.get("expected_passage_ids"), list)
            or not all(isinstance(pid, str) for pid in case["expected_passage_ids"])
        ):
            raise RetrievalError(f"Invalid development question number {len(cases) + 1}.")
        query = case["query"]
        expected = set(case["expected_passage_ids"])
        methods = {}
        for method in recalls:
            if method == "hybrid":
                candidates = index.rank_hybrid_candidates(query, candidate_k)
                hits = candidates[:top_k]
            else:
                hits = index.search(query, top_k, method)
            ranked = [hit["passage_id"] for hit in hits]
            missing = expected.difference(ranked)
            recall = 1 - len(missing) / len(expected) if expected else None
            if recall is not None:
                recalls[method].append(recall)
            methods[method] = {
                "ranked_passage_ids": ranked,
                "missed_expected_passage_ids": sorted(missing),
                "recall": recall,
            }
            if method == "hybrid":
                candidate_ids = {hit["passage_id"] for hit in candidates}
                candidate_recall = len(expected & candidate_ids) / len(expected) if expected else None
                if candidate_recall is not None:
                    candidate_recalls.append(candidate_recall)
                methods[method]["candidate_count"] = len(candidate_ids)
                methods[method]["candidate_recall"] = candidate_recall
        cases.append({"query": query, "expected_passage_ids": sorted(expected), "methods": methods})

    return {
        "records_sha256": snapshot,
        "top_k": top_k,
        "questions_with_labels": len(recalls["vector"]),
        "questions_without_evidence": len(cases) - len(recalls["vector"]),
        "mean_recall": {method: mean(values) if values else None for method, values in recalls.items()},
        "hybrid": {
            "candidates_per_method": candidate_k,
            "reranker": RERANKER_NAME,
            "reranker_revision": RERANKER_REVISION,
            "mean_candidate_recall": mean(candidate_recalls) if candidate_recalls else None,
        },
        "questions": cases,
    }
