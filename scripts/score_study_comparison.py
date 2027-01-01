"""Score a sealed pair of saved-chat runs, keeping main answers separate from Sources.

Run with python -m scripts.score_study_comparison RUN_DIRECTORY OUTPUT.json.
All grading is external. This script validates the sealed labels and adds up the
reviewer's judgments. Reference anchors are a retrieval diagnostic only.
"""

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import median


def _require(condition, description):
    if not condition:
        raise ValueError(description)


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _normal(text):
    return "".join(ch for ch in text.casefold() if ch.isalnum())


def _source_index(root, freeze):
    """Check the stored passage bodies, not just the recorded index manifest."""
    from evidence_agent.retrieval import _chroma_client

    index = root / "index"
    name = _read(index / "index.json")["collection"]
    collection = _chroma_client(index).get_collection(name=name, embedding_function=None)
    rows = collection.get(include=["documents", "metadatas"])
    passages = dict(zip(rows["ids"], zip(rows["documents"], rows["metadatas"], strict=True), strict=True))
    snapshot = [(k, *passages[k]) for k in sorted(passages)]
    digest = hashlib.sha256(json.dumps(snapshot, sort_keys=True).encode()).hexdigest()
    _require(digest == freeze["index"], "Index content changed after freeze")
    records = (json.loads(line) for line in (root / "records.jsonl").read_text().splitlines())
    return passages, {r["pmid"]: r["abstract"] for r in records}


def _check_source(citation, passages, abstracts):
    """An expanded citation must be an exact run of neighboring chunks of one abstract."""
    first = citation["passage_id"]
    ids = citation.get("source_passage_ids", [first])
    _require(bool(ids) and ids[0] == first, "Wrong passage anchor")
    parts = []
    previous = None
    for pid in ids:
        _require(pid in passages, f"Missing source {pid}")
        body, meta = passages[pid]
        _require(all(meta[k] == citation[k] for k in ("pmid", "title")), f"Wrong paper for {pid}")
        if previous is not None:
            prev, heading = previous
            _require(meta.get("heading") == heading and
                     int(pid.rsplit(":", 1)[1]) == int(prev.rsplit(":", 1)[1]) + 1,
                     f"Nonadjacent sources at {pid}")
        previous = pid, meta.get("heading")
        parts.append(body)
    _require(" ".join(parts) == citation["text"] and citation["text"] in abstracts[citation["pmid"]],
             f"Cited text does not match source at {first}")
    return ids


def _diagnostic(row, reference, anchors):
    flow = row.get("report", {}).get("workflow", {})
    searches = flow.get("searches", [])
    initial = set(searches[0]["passage_ids"]) if searches else set()
    retrieved = {pid for search in searches for pid in search["passage_ids"]}
    offered = [
        _normal(sentence["text"]) for call in row.get("offered", []) for passage in call
        if passage.get("title") == reference["title"] for sentence in passage.get("sentences", [])
    ]
    selected = [
        _normal(item["statement"]) for attempt in flow.get("attempts", [])
        for item in attempt.get("draft", {}).get("statements", [])
        if any(c["pmid"] == reference["pmid"] for c in item.get("citations", []))
    ]
    evidence = {}
    for target in reference["targets"]:
        text = _normal(target["anchor"])
        ids = set(anchors[target["id"]])
        evidence[target["id"]] = {
            "first": bool(ids & initial),
            "retrieved": bool(ids & retrieved),
            "offered": any(text in s for s in offered),
            "selected": any(text in s for s in selected),
        }
    return {
        "mode": flow.get("mode"),
        "reference_in_results": any(i.split(":")[0] == reference["pmid"] for i in retrieved),
        "anchors": evidence,
        "quote_decisions": [r.get("decision") for r in flow.get("quote_reviews", [])],
        "constraints": {k: v for k, v in flow.get("study_scope", {}).items() if k != "rejected_passages"},
    }


def _validate(grade, n):
    claims = grade["claims"]
    _require(set(claims) <= set("REU") and bool(claims) == bool(grade["visible"]), "Invalid claim labels")
    for scale in ("strict", "core"):
        ids = grade[scale]
        _require(len(ids) == len(set(ids)) and set(ids) <= set(range(1, n + 1)), "Invalid target ids")
        _require(not ids or "R" in claims, "Targets require a responsive displayed claim")
        passed = len(ids) == n if n else not claims
        passed = passed and not (grade["failure"] or grade["material"])
        _require(passed == grade[scale + "_pass"], "Inconsistent pass verdict")
    _require(set(grade["strict"]) <= set(grade["core"]), "Core grade omitted a strict target")


def summarize(cases, side):
    totals = Counter()
    for question in cases:
        grade = question[side]
        n = len(question["targets"])
        _validate(grade, n)
        claims = grade["claims"]
        totals["runs"] += 1
        totals["answerable"] += bool(n)
        totals["targets"] += n
        totals["controls"] += not n
        totals["failures"] += grade["failure"]
        totals["clarified"] += grade["clarification"]
        totals["control_clarifications"] += not n and grade["clarification"]
        totals["uncited_answerable"] += bool(n and not claims)
        totals["cited_unresponsive"] += bool(n and claims and "R" not in claims)
        totals["control_pass"] += not n and grade["strict_pass"]
        totals["material"] += grade["material"]
        totals["claims"] += len(claims)
        totals["responsive"] += claims.count("R")
        totals["extra"] += claims.count("E")
        totals["unsupported"] += claims.count("U")
        totals["supported"] += claims.count("R") + claims.count("E")
        totals["evidence_first"] += grade["mode"] == "evidence_first"
        totals["reference_hit"] += bool(n and grade["reference_in_results"])
        for target in grade["anchors"].values():
            for step, matched in target.items():
                totals["anchor_" + step] += matched
        for scale in ("strict", "core"):
            totals[scale + "_targets"] += len(grade[scale])
            totals[scale + "_complete"] += bool(n and grade[scale + "_pass"])
        for item in grade["visible"]:
            totals["statements"] += 1
            totals["exact"] += any(item["statement"] in c["text"] for c in item["citations"])
    totals["median_seconds"] = round(median(r[side]["seconds"] for r in cases), 2)
    return dict(totals)


def discordant(cases):
    changed = {k: [] for k in (
        "gained_complete", "lost_complete", "gained_controls", "lost_controls",
        "gained_targets", "lost_targets", "new_material", "resolved_material",
    )}
    for r in cases:
        a, b = r["before"], r["after"]
        if a["strict_pass"] != b["strict_pass"]:
            group = "complete" if r["targets"] else "controls"
            changed[("gained_" if b["strict_pass"] else "lost_") + group].append(r["id"])
        if a["material"] != b["material"]:
            changed["new_material" if b["material"] else "resolved_material"].append(r["id"])
        for key, x, y in [("gained_targets", b, a), ("lost_targets", a, b)]:
            for i in sorted(set(x["strict"]) - set(y["strict"])):
                changed[key].append(r["targets"][i - 1]["id"])
    return changed


def score(root):
    sealed = _read(root / "sealed.json")
    freeze = _read(root / "freeze.json")
    for mapping in (sealed["hashes"], freeze["inputs"]):
        for name, expected in mapping.items():
            _require(_sha(root / name) == expected, f"Drift detected in {name}")
    masked = _read(root / "blind.json")
    refs = _read(root / "targets.json")
    questions = [json.loads(line) for line in (root / "inputs.jsonl").read_text().splitlines()]
    by_id = {q["id"]: q["question"] for q in questions}
    _require(by_id == {r["id"]: r["question"] for r in refs}, "Questions changed")
    _require(len(by_id) == len(questions) == len(refs) == freeze["questions"], "Incomplete question set")
    anchors = _read(root / "anchors.json")
    sources = _source_index(root, freeze)
    sides = {"before": "baseline", "after": "candidate"}
    labels = _read(root / "labels.json")
    runs = {}
    fingerprints = {}
    for stage in sides.values():
        path = root / f"run-{stage}.json"
        runs[stage] = _read(path)
        fingerprints[stage] = _sha(path)
        issued = _read(root / f"issued-{stage}.json")
        _require(runs[stage].keys() == issued.keys() == by_id.keys(), "Missing response or start record")
        for when in issued.values():
            _require(datetime.fromisoformat(freeze["utc"]) <= datetime.fromisoformat(when)
                     <= datetime.fromisoformat(sealed["utc"]), "Attempt outside review window")
    cases = []
    for ref in refs:
        case = dict(ref)
        key = ref["id"]
        _require(sorted(labels[key]) == sorted(sides.values()), "Invalid A/B pair")
        for side, stage in sides.items():
            row = runs[stage][key]
            tag = key + "AB"[labels[key].index(stage)]
            answer = masked[tag]
            _require(row["main"] == answer["main"], f"{key} rendered text mismatch")
            rep = row.get("report", {})
            _require(not rep or rep["claim"] == ref["question"], f"{key} question mismatch")
            if rep.get("retrieval"):
                _require(rep["retrieval"]["records_sha256"] == freeze["inputs"]["records.jsonl"],
                         "Collection changed")
            displayed = [s for s in rep.get("statements", [])
                         if not s.get("verbatim") or s.get("quote_for_question") == ref["question"]]
            _require(len(displayed) == len(answer["visible"]), f"{key} displayed count mismatch")
            for visible, item in zip(answer["visible"], displayed, strict=True):
                refs_in_run = [{field: c[field] for field in ("text", "title", "passage_id", "pmid")}
                               for c in item["citations"]]
                _require(item["statement"] == visible["statement"] and refs_in_run == visible["citations"],
                         f"{key} source or visibility mismatch")
                for citation, recorded in zip(visible["citations"], item["citations"], strict=True):
                    ids = _check_source(recorded, *sources)
                    if len(ids) > 1:
                        citation["source_passage_ids"] = ids
                    if item.get("verbatim"):
                        _require(item["statement"] in citation["text"], f"{key} quote absent from source")
            case[side] = {**answer, **sealed["grades"][tag], **_diagnostic(row, ref, anchors),
                          "seconds": row["seconds"], "masked_as": tag}
        cases.append(case)
    return {
        "freeze": freeze, "graded_at": sealed["utc"], "sealed_sha256": _sha(root / "sealed.json"),
        "runs_sha256": fingerprints, "screen": _read(root / "screened.json"),
        "legend": {"R": "supported and responsive", "E": "supported extra", "U": "unsupported"},
        "summary": {side: summarize(cases, side) for side in sides},
        "discordant": discordant(cases), "cases": cases,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    comparison = score(args.directory)
    args.output.write_text(json.dumps(comparison, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: comparison[k] for k in ("summary", "discordant")}, indent=2))
