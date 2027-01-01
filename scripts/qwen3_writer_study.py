"""Freeze study-disjoint prompts and compare Qwen3 writer outputs with the app's checker."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
import subprocess
from time import monotonic
from urllib.request import Request, urlopen

from evidence_agent import report
from evidence_agent.bioasq import write_json
from evidence_agent.pmc_library import LIBRARY_INDEX
from evidence_agent.question import analyze_question
from evidence_agent.retrieval import PassageSearch
from scripts.compare_qwen4_writer import request_contract


ROOT = Path("artifacts/qwen3-writer-lora")
CASES = Path("data/qwen3_writer_study.jsonl")
SEED = 3079
TUNED_TAG = "health-evidence-qwen3-writer:pilot1"


def read(path):
    return json.loads(path.read_bytes())


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def local_ollama(endpoint, data=None):
    payload = None if data is None else json.dumps(data).encode()
    req = Request("http://127.0.0.1:11434/api/" + endpoint, data=payload,
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=30) as response:
        return json.load(response)


def install(root=ROOT, tag=TUNED_TAG):
    receipt = read(root / "merge.json")
    base = local_ollama("show", {"model": report.DEFAULT_MODEL})
    source_line = "FROM "
    lines = base["modelfile"].splitlines()
    positions = [i for i, line in enumerate(lines) if line.startswith(source_line)]
    if len(positions) != 1 or receipt["base_sha256"] not in lines[positions[0]]:
        raise ValueError("Installed base model differs from the model used in the merge.")
    lines[positions[0]] = "FROM ./writer-merged.gguf"
    recipe = root / "Modelfile"
    recipe.write_text("\n".join(lines) + "\n")
    tags = {m["name"]: m["digest"] for m in local_ollama("tags")["models"]}
    if tag not in tags:
        build = subprocess.run(["ollama", "create", tag, "-f", str(recipe)], capture_output=True)
        if build.returncode:
            raise RuntimeError(build.stderr.decode(errors="replace")[-1000:])
    tuned = local_ollama("show", {"model": tag})
    if not any(line.startswith(source_line) and receipt["merged_sha256"] in line
               for line in tuned["modelfile"].splitlines()):
        raise ValueError("Local tag does not reference the individually checked merged weights.")
    # Ollama enumerates parameters in map order. Compare all entries and values.
    if sorted(tuned["parameters"].splitlines()) != sorted(base["parameters"].splitlines()):
        raise ValueError("The two local models disagree on generation parameters.")
    for field in ("template", "capabilities"):
        if tuned.get(field) != base.get(field):
            raise ValueError(f"The two local models disagree on {field}.")
    tags = {m["name"]: m["digest"] for m in local_ollama("tags")["models"]}
    write_json(root / "ollama-models.json", {m: tags[m] for m in (report.DEFAULT_MODEL, tag)})
    print(f"Installed {tag} with the baseline template and generation parameters.", flush=True)


def context(case, papers, pool, limit):
    rng = random.Random(f"{SEED}-{case['id']}")
    study = papers[case["pmid"]]
    required = {pid for finding in case["findings"] for pid in finding["passage_ids"]}
    selected = {p["passage_id"]: p for p in study if p["passage_id"] in required}
    if set(selected) != required:
        raise ValueError(f"Missing reference passage for {case['id']}")
    words = set(re.findall(r"[a-z]{4,}", case["question"].lower()))
    def relevance(p):
        text = p["title"].lower() + " " + p["text"].lower()
        return -sum(w in text for w in words), p["passage_id"]
    for p in sorted(study, key=relevance):
        if len(selected) >= limit // 2:
            break
        selected[p["passage_id"]] = p
    others = [p for pid in sorted(pool - {case["pmid"]}) for p in papers[pid]]
    for p in sorted(others, key=relevance):
        if len(selected) >= limit:
            break
        selected[p["passage_id"]] = p
    passages = list(selected.values())
    rng.shuffle(passages)
    return passages


def prepare():
    cases = [json.loads(line) for line in CASES.read_text().splitlines()]
    index = PassageSearch(LIBRARY_INDEX)
    if len({c["id"] for c in cases}) != len(cases):
        raise ValueError("Repeated case ID")
    groups = defaultdict(set)
    for c in cases:
        groups[c["id"][0]].add(c["pmid"])
    if sum(map(len, groups.values())) != len(set.union(*groups.values())):
        raise ValueError("A paper crossed dataset splits")
    papers = {pid: index.get_paper_passages(pid) for pid in set.union(*groups.values())}
    manifest = {"labels_sha256": file_hash(CASES), "library_sha256": file_hash(LIBRARY_INDEX / "index.json"),
                "seed": SEED, "paper_counts": {k: len(v) for k,v in groups.items()}, "cases": {}}
    exports = defaultdict(list)
    for c in cases:
        group = c["id"][0]
        passages = context(c, papers, groups[group], 8 if group == "E" else 4)
        analysis = analyze_question(c["question"])
        ctx = {**c, "passages": passages, "answer_depth": report._answer_depth(analysis)}
        contract = request_contract(ctx)
        target = {"answerable": bool(c["findings"]), "statements": [], "limitations": [], "unanswered_parts": []}
        for i, finding in enumerate(c["findings"]):
            part = analysis.sub_questions[i] if len(c["findings"]) == len(analysis.sub_questions) else c["question"]
            target["statements"].append({**finding, "question_parts": [part]})
        report._resolve_draft(c["question"], passages, target)
        path = ROOT / "contexts" / f"{c['id']}.json"
        write_json(path, {**ctx, "contract": contract})
        manifest["cases"][c["id"]] = file_hash(path)
        if group in {"T", "V"}:
            exports[group].append({"messages": contract["messages"], "answer": json.dumps(target, ensure_ascii=False)})
    for key, name in [("T","train"),("V","validation")]:
        path = ROOT / f"{name}.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in exports[key]))
        manifest[f"{name}_sha256"] = file_hash(path)
    write_json(ROOT / "freeze.json", manifest)


def evaluate():
    manifest = read(ROOT / "freeze.json")
    models = read(ROOT / "ollama-models.json")
    local = {m["name"]: m["digest"] for m in local_ollama("tags")["models"]}
    if any(local.get(model) != digest for model, digest in models.items()):
        raise ValueError("A registered model has changed.")
    for i, case_id in enumerate(k for k in manifest["cases"] if k.startswith("E")):
        path = ROOT / "contexts" / f"{case_id}.json"
        if file_hash(path) != manifest["cases"][case_id]:
            raise ValueError(f"Frozen input changed for {case_id}")
        ctx = read(path)
        if request_contract(ctx) != ctx["contract"]:
            raise ValueError(f"The writer prompt changed for {case_id}")
        arms = [("base", report.DEFAULT_MODEL), ("tuned", TUNED_TAG)]
        for name, model in (arms if i % 2 == 0 else reversed(arms)):
            out = ROOT / "ollama" / name / path.name
            if out.exists():
                old = read(out)
                if old["input_sha256"] != manifest["cases"][case_id] or old.get("model_digest") != models[model]:
                    raise ValueError(f"Stale output {out}")
                continue
            started = monotonic()
            usage = {}
            raw = report._ollama_draft(ctx["question"], ctx["passages"], model,
                                     instructions=report._plain_instructions(ctx["answer_depth"]),
                                     options=report.PLAIN_OLLAMA_OPTIONS, answer_depth=ctx["answer_depth"], usage=usage)
            row = {"model": model, "model_digest": models[model], "input_sha256": manifest["cases"][case_id], "usage": usage,
                   "seconds": round(monotonic()-started, 2), "raw": raw}
            try:
                row["draft"] = report._resolve_draft(ctx["question"], ctx["passages"], raw)
            except report.ReportError as e:
                row["schema_error"] = str(e)
            write_json(out, row)
            print(case_id, name, row.get("schema_error", "valid"), flush=True)


def verify(folder):
    import torch
    from evidence_agent.verifier import CitationVerifier
    torch.set_num_threads(2)
    checker = CitationVerifier()
    for arm in ("base","tuned"):
        for path in sorted((ROOT / folder / arm).glob("E*.json")):
            row = read(path)
            ctx = read(ROOT / "contexts" / path.name)
            try:
                draft = report._resolve_draft(ctx["question"], ctx["passages"], row["raw"])
            except report.ReportError as e:
                write_json(ROOT / folder / "checked" / arm / path.name, {"schema_error": str(e), "statements": []})
            else:
                write_json(ROOT / folder / "checked" / arm / path.name, checker.verify(draft))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare","install","evaluate","verify"])
    parser.add_argument("--folder", choices=["ollama","mlx","llama"], default="ollama")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "install":
        install()
    elif args.action == "evaluate":
        evaluate()
    else:
        verify(args.folder)
