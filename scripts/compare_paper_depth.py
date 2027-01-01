"""Sweep nested paper cutoffs with the deployed paper reader's corpus, scorer and top-eight rule."""
import json
import re
from pathlib import Path
from time import perf_counter

import torch

from evidence_agent.paper_details import paper_body_loader
from evidence_agent.question import analyze_question
from evidence_agent.retrieval import PassageSearch, reranker_text
from scripts.compare_writer_context import OUT, PUBLIC, save


# Freeze references before seeing retrieval scores. A hit needs BOTH the right PMID and detail.
NEW = [
    ("Which database supplied participants for the Korean cohort on the J-shaped relationship between LDL cholesterol and cardiovascular events?",
     "37225014", r"NHIS|National Health Insurance Service"),
    ("Which scale did the vitamin status review in phenylketonuria use for bias in nonrandomized studies?",
     "38791104", r"Newcastle.{0,2}Ottawa"),
    ("Which checklist did the review of health literacy in type 2 diabetes use for analytical cross-sectional studies?",
     "40986970", r"Joanna Briggs Institute checklist for analytical cross.sectional studies"),
    ("Which software did the meta-analysis of hibiscus and blood pressure use for statistical analysis?",
     "34927694", r"Review Manager|RevMan"),
    ("In the review of systolic blood pressure trajectories after ischemic stroke, what scale was most often used to assess stroke outcomes?",
     "35894755", r"modified Rankin"),
    ("In the network meta-analysis of vitamin D, calcium and falls, which tool assessed bias in the randomized trials?",
     "38698349", r"RoB\s*2|risk of bias tool for randomized trials"),
]
METHODS = [r"RoB.{0,2}2|risk.of.bias.{0,20}2\.0", r"PEDro", r"Newcastle.{0,2}Ottawa", r"RoB.{0,2}2|risk.of.bias.{0,20}2\.0"]
PARAPHRASES = [
    ("The review on a tart red herbal tea and heart health pooled clinical trials. Which statistics package did the authors use?",
     "34927694", r"Review Manager|RevMan"),
    ("In the pooled studies of gym-based rehabilitation for older adults losing muscle, how did reviewers rate trial quality?",
     "36497565", r"PEDro"),
    ("For people with a hereditary disorder who restrict phenylalanine, how did the vitamin review grade the observational studies?",
     "38791104", r"Newcastle.{0,2}Ottawa"),
    ("In the analysis of changes in the top blood pressure number after a blocked blood vessel in the brain, which disability scale was used most often?",
     "35894755", r"modified Rankin"),
]


def run():
    prior = json.loads(Path("artifacts/runs/scoped-paper-eight.json").read_text())["pmc"]
    old = [(q, v["expected_pmid"], p) for (q, v), p in zip(prior.items(), METHODS)]
    cases = old + NEW + [(next(q for q in prior if "Deltacrest" in q), "", "")] + PARAPHRASES
    index = PassageSearch(PUBLIC)
    load = paper_body_loader(index)
    for n, (question, target, pattern) in enumerate(cases, 1):
        path = OUT / "paper-depth" / f"D{n:02d}.json"
        if path.exists():
            continue
        start = perf_counter()
        analysis = analyze_question(question)
        # Keep the app's first eight, including its sibling-context rule. Extend by the full
        # primary-query shortlist. All wider arms see exactly the same nested paper order.
        base = index.search_multi(analysis.search_queries, 8, candidate_k=60, include_title=True, keyword_method="bm25")
        ranked = index.rank_hybrid_candidates(analysis.search_queries[0], 60, include_title=True, keyword_method="bm25")
        papers = list(dict.fromkeys(p["pmid"] for p in [*base, *ranked]))
        retrieval_seconds = perf_counter() - start
        start = perf_counter()
        body, retracted = load(tuple(papers))
        load_seconds = perf_counter() - start
        base = [p for p in base if p["pmid"] not in retracted]
        scores = {}
        cumulative_seconds = 0.
        rows = {}
        for label, cap in [("0", 0), ("1", 1), ("3", 3), ("5", 5), ("10", 10), ("all", len(papers))]:
            pmids = set(papers[:cap])
            eligible = [p for p in body if p["pmid"] in pmids]
            if eligible:
                candidates = {p["passage_id"]: p for p in [*base, *eligible]}
                fresh = [p for pid, p in candidates.items() if pid not in scores]
                start = perf_counter()
                if fresh:
                    values = index.reranker.predict([(question, reranker_text(p, include_title=True)) for p in fresh],
                                                    batch_size=16, show_progress_bar=False)
                    scores.update({p["passage_id"]: float(s) for p, s in zip(fresh, values, strict=True)})
                cumulative_seconds += perf_counter() - start
                order = sorted(candidates, key=lambda pid: (-scores[pid], pid))
                ids = list(dict.fromkeys([base[0]["passage_id"], *order]))[:8]
                selected = [candidates[pid] for pid in ids]
            else:
                selected = base[:8]
            matches = [p["passage_id"] for p in selected if p["pmid"] == target and re.search(pattern, p["text"], re.I)]
            rows[label] = {"papers_considered": len(pmids), "bodies_available": len({p["pmid"] for p in eligible}),
                           "body_passages_scored": len(eligible), "cumulative_scoring_seconds": cumulative_seconds,
                           "matched": matches, "selected": selected}
        save(path, {"question": question, "pmid": target, "detail_pattern": pattern, "frozen_paper_order": papers,
                    "records_sha256": index.index["records_sha256"], "abstract_retrieval_seconds": retrieval_seconds,
                    "body_union_load_seconds": load_seconds, "arms": rows})
        print(path.stem, [k for k, v in rows.items() if v["matched"]], len(body), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(3)
    run()
