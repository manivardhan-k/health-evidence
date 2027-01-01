"""Apply source-checked grades to saved paired outputs; fail on any ungraded statement."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median


ROOT = Path("artifacts/runs/gemini-context")
KEY = Path("audits/gemini-context-grades.json")
STAGES = ("draft", "checked", "reviewed", "final")


def read(path):
    return json.loads(path.read_text())


def key(cid, item):
    ids = sorted(c["passage_id"] for c in item["citations"])
    raw = json.dumps([cid, item["statement"], ids], ensure_ascii=False)
    return sha256(raw.encode()).hexdigest()[:12]


def arms(cid):
    local = ROOT / "local" / (cid + ".json")
    gemini = ROOT / "gemini-review" / (cid + ".json")
    raw = ROOT / "gemini-drafts" / (cid + ".json")
    revised = ROOT / "revised-local" / (cid + ".json")
    results = {}
    if local.exists():
        paired = read(local)
        results["qwen8"] = paired["fixed"]
        results["adaptive"] = paired["adaptive"]
    if gemini.exists() or raw.exists():
        results["gemini8"] = read(gemini if gemini.exists() else raw)
    if revised.exists():
        results["revised"] = read(revised)["adaptive"]
    return results


def packet():
    entries = {}
    for path in sorted((ROOT / "contexts").glob("*.json")):
        cid = path.stem
        for run in arms(cid).values():
            for stage in STAGES:
                for item in run.get(stage, {}).get("statements", []):
                    entries[key(cid, item)] = {"id": cid, **item}
        for path in (ROOT / "chat").glob(cid + "-*.json"):
            for item in visible_chat(read(path)):
                entries[key(cid, item)] = {"id": cid, **item}
    return dict(sorted(entries.items(), key=lambda row: (row[1]["id"], row[0])))


def visible_chat(replay):
    main = "\n".join(replay["main"])
    report = replay["report"]
    sections = report.get("comparison_reports") or [report]
    for section in sections:
        for item in section["statements"]:
            escaped = re.sub(r"([\\`*_\[\]<>$#])", r"\\\1", " ".join(item["statement"].split()))
            if escaped in main:
                yield item


def score():
    grades = read(KEY)["grades"]
    claims = packet()
    if set(claims) != set(grades):
        raise ValueError(f"Unmatched grades: {sorted(set(claims) ^ set(grades))}")
    summary = {}
    case_scores = {}
    contexts = sorted((ROOT / "contexts").glob("*.json"))
    for path in contexts:
        ctx = read(path)
        cid = path.stem
        case_scores[cid] = {}
        target_count = len(ctx["case"]["expected"])
        for arm, run in arms(cid).items():
            if arm not in summary:
                summary[arm] = {"stages": {s: Counter() for s in STAGES}, "seconds": [], "writer_seconds": [],
                                "writer_input_tokens": [], "writer_output_tokens": [], "writer_thinking_tokens": [],
                                "excerpt_counts": [], "retry_count": 0}
            bucket = summary[arm]
            case_scores[cid][arm] = {}
            for stage in STAGES:
                covered = set()
                counts = Counter()
                for item in run[stage]["statements"]:
                    grade = grades[key(cid, item)]
                    ids = {c["passage_id"] for c in item["citations"]}
                    support = set(grade["links"])
                    parts = set(grade["findings"])
                    assert support <= ids and parts <= set(range(1, target_count + 1))
                    counts["statements"] += 1
                    counts["material_errors"] += grade["material_error"]
                    counts["supporting_links"] += len(support)
                    counts["links"] += len(ids)
                    covered.update(parts)
                counts.update(covered=len(covered), expected=target_count,
                              complete_answerable=int(target_count > 0 and len(covered) == target_count),
                              correct_abstention=int(not target_count and not run[stage]["statements"]))
                bucket["stages"][stage].update(counts)
                case_scores[cid][arm][stage] = {"findings": sorted(covered), **counts}
            attempts = [run]
            planning_seconds = 0.
            if arm in ("adaptive", "revised"):
                folder = "local" if arm == "adaptive" else "revised-local"
                plans = "contexts" if arm == "adaptive" else "revised-contexts"
                planning_seconds = read(ROOT / plans / path.name)["facet_seconds"]
                pair = read(ROOT / folder / path.name)
                attempts = [pair["initial"]] + ([pair["retry"]] if pair["retry"] else [])
                bucket["retry_count"] += int(bool(pair["retry"]))
            elapsed = sum(a["writer_seconds"] + a["review_seconds"] for a in attempts)
            elapsed += ctx["retrieval_seconds"] + planning_seconds
            bucket["seconds"].append(elapsed)
            bucket["writer_seconds"].append(sum(a["writer_seconds"] for a in attempts))
            bucket["excerpt_counts"].append([len(a["ids"]) for a in attempts])
            for label, api_key, local_key in [("writer_input_tokens", "promptTokenCount", "prompt_eval_count"),
                                               ("writer_output_tokens", "candidatesTokenCount", "eval_count"),
                                               ("writer_thinking_tokens", "thoughtsTokenCount", "")]:
                bucket[label].append(sum(a["usage"].get(api_key, a["usage"].get(local_key, 0)) for a in attempts))
    for bucket in summary.values():
        for label in ("seconds", "writer_seconds", "writer_input_tokens", "writer_output_tokens", "writer_thinking_tokens"):
            bucket["median_" + label] = median(bucket[label])
    if any(len(bucket["seconds"]) != len(contexts) for bucket in summary.values()) or set(summary) != {
        "qwen8", "adaptive", "revised", "gemini8"
    }:
        raise ValueError("A paired arm is missing")
    chat = {}
    for path in sorted((ROOT / "chat").glob("*.json")):
        cid, arm = path.stem.split("-")
        replay = read(path)
        targets = read(ROOT / "contexts" / (cid + ".json"))["case"]["expected"]
        visible = list(visible_chat(replay))
        plain, quoted = set(), set()
        links = errors = directly_supporting = 0
        for item in visible:
            grade = grades[key(cid, item)]
            (quoted if item.get("verbatim") else plain).update(grade["findings"])
            links += len(item["citations"])
            errors += grade["material_error"]
            directly_supporting += len(grade["links"])
        chat.setdefault(arm, {})[cid] = {
            "plain": sorted(plain), "quoted_only": sorted(quoted - plain), "expected": len(targets),
            "visible_statements": len(visible), "material_errors": errors, "result_links": directly_supporting,
            "links": links, "status": replay["report"]["status"], "replayed": replay["first_draft_replayed"],
        }
    if any(set(chat.get(a, {})) != set(case_scores) for a in ("qwen8", "gemini8", "adaptive")):
        raise ValueError("A full-chat pair is missing")
    depths = {}
    papers = [read(p) for p in sorted((ROOT / "paper-depth").glob("D*.json"))]
    for cap in ("0", "1", "3", "5", "10", "all"):
        rows = [p["arms"][cap] for p in papers]
        depths[cap] = {
            "direct_hits": sum(bool(p["matched"]) for p in rows[:10]),
            "paraphrase_hits": sum(bool(p["matched"]) for p in rows[11:]),
            "median_body_chunks": median(p["body_passages_scored"] for p in rows),
            "median_reranking_seconds": median(p["cumulative_scoring_seconds"] for p in rows),
        }
    if len(papers) != 15 or papers[10]["pmid"]:
        raise ValueError("Missing paper question or misplaced negative control")
    return {"summary": summary, "cases": case_scores, "chat": chat, "paper_depth": depths}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("packet", "score"))
    args = parser.parse_args()
    output = packet() if args.command == "packet" else score()
    (ROOT / (args.command + ".json")).write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n")
