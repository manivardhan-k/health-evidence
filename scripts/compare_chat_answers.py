"""Build a local, searchable side-by-side record from the archived grades and chat captures."""
from __future__ import annotations

import json
import re
from html import escape
from pathlib import Path

from markdown_it import MarkdownIt

AUDITS = Path(__file__).resolve().parents[1] / "audits"
RESULTS = AUDITS / "results"
MARKDOWN = MarkdownIt("commonmark", {"html": False, "breaks": True})
FRESH = [
    ("unseen-writer-evaluation", "Writer and verifier", "Original writer", "Revised writer"),
    ("evidence-first-evaluation", "Evidence-first pilot", "Writer and verifier", "Evidence first"),
    ("visit-roles", "Visit timing", "Earlier time checks", "Visit and duration checks"),
    ("study-fit", "Quote review", "Earlier quote review", "Stricter review"),
    ("connected-evidence", "Article selection", "Restored review", "Article-level selection"),
    ("report-identity", "Study descriptions", "Article-level selection", "Study descriptors"),
    ("evidence-routing", "Evidence routing", "Study descriptors", "Direct evidence routing"),
    ("study-constraints", "Study and dose checks", "Direct evidence routing", "Study and dose checks"),
    ("report-match", "Report matching", "Study and dose checks", "Report matching"),
    ("evidence-context", "Study context", "Report matching", "Study context"),
    ("intervention-match", "Intervention matching", "Study context", "Intervention matching"),
    ("model-comparison", "Local model comparison", "Qwen3 4B review", "Qwen3.5 4B review"),
    ("participant-scope", "Participant scope", "Qwen3.5 4B review", "Updated parsing"),
    ("paper-first", "Study selection", "Updated parsing", "Study matching (kept)"),
    ("section-context", "Citation context", "Study matching (kept)", "Wider citations (rejected)"),
]


def read(name):
    return json.loads((RESULTS / f"{name}.json").read_text())


def passages(side):
    ids = list(side.get("cited_passages", []))
    for item in side.get("visible", []):
        if isinstance(item, list):
            ids.extend(item[1])
            continue
        for cite in item.get("citations", item.get("evidence", [])):
            ids.extend(cite.get("source_passage_ids", [cite["passage_id"]]))
    return list(dict.fromkeys(ids))


def answer(main, passed, hits, note="", ids=(), risk=False, failure=False):
    assert isinstance(main, list) and all(isinstance(x, str) for x in main)
    return dict(main=main, passed=bool(passed), hits=hits, note=note, ids=ids, risk=risk, failure=failure)


def paired(row, size, before, after, targets=(), control=None):
    assert size >= 0
    if control is None:
        control = not size
    def value(side):
        return (not side["risk"], side["passed"], side["hits"])
    delta = ("Incomplete" if before["failure"] or after["failure"] else
             "Gain" if value(after) > value(before) else "Loss" if value(after) < value(before)
             else "Same" if before["main"] == after["main"] else "Edited")
    return dict(id=row["id"], q=row["question"], size=size, control=control,
                targets=targets, a=before, b=after, delta=delta)


def fresh(name):
    data = read(name)
    pairs = []
    for q in data["cases"]:
        targets = [t.get("strict", t.get("qualifier_complete")) for t in q["targets"]]
        has = q.get("answerable_in_index", bool(targets))
        def side(s, q=q, has=has, count=len(targets)):
            a = q[s]
            n = len(a["strict"])
            ok = a.get("strict_pass", a.get("full", {}).get("strict", n == count and not a.get("failed")))
            if not has:
                ok = a.get("control_pass", ok)
            return answer(a["main"], ok, n, a.get("note", a.get("reason", "")), passages(a),
                          a.get("material", a.get("hard", False)), a.get("failure", a.get("failed", False)))
        x, y = ("original", "current") if "original" in q else ("before", "after")
        pairs.append(paired(q, len(targets) if has else 0, side(x), side(y),
                            targets if has else [q.get("control") or q["evidence_note"]], not has))
    for key, field in [("a", x), ("b", y)]:
        s = data["summary"][field]
        check = s.get("strict_complete", s.get("strict_full", s.get("strict_fully_answered")))
        assert sum(p[key]["passed"] for p in pairs if not p["control"]) == check, (name, key)
        assert sum(p[key]["hits"] for p in pairs if not p["control"]) == s.get(
            "strict_targets", s.get("strict", s.get("strict_covered"))), (name, key)
        if "control_pass" in s:
            assert sum(p[key]["passed"] for p in pairs if p["control"]) == s["control_pass"]
    return pairs


def controlled():
    for q in read("study-scope-checks")["cases"]:
        size = int(q["arm"] == "supported")
        def side(a, size=size):
            return answer(a["main"], a["passed"], size * int(a["passed"]), a["reason"], passages(a))
        yield paired(q, size, side(q["before"]), side(q["after"]), [q["required"]])


def development():
    body = (AUDITS / "writer-verifier-12-answers.md").read_text()
    for text in body.split("\n### ")[1:]:
        head, rest = text.split("\n", 1)
        qid, question = head.split(" · ", 1)
        sections = re.split(r"\*\*(?:Before|After) · (\d+)/(\d+) findings\*\*", rest)
        answers = []
        for i in (1, 4):
            hits, size = map(int, sections[i:i+2])
            main = [line[1:].strip() for line in sections[i+2].splitlines() if line.startswith(">")]
            assert main
            answers.append(answer(["\n".join(main)], hits == size, hits))
        yield paired(dict(id=qid, question=question), size, *answers)


def replays():
    for name, label, base in [
        ("study-scope-pilot", "Study and time checks", "Pilot"),
        ("visit-roles-regression", "Visit timing", "Pilot"),
        ("study-fit-regression", "Stricter review", None),
    ]:
        d = read(name)
        for k in ([base] if base else ["previous", "pilot"]):
            rows = d["cases"] if base else d[k]["cases"]
            src = "visit-roles" if k == "previous" else "evidence-first-evaluation"
            refs = {p["id"]: p for p in fresh(src)}
            pairs = []
            for q in rows:
                ref = refs[q["id"]]
                def side(s, q=q):
                    values = q[s+"_strict"] if s+"_strict" in q else q[s+"_targets"]
                    return answer(q.get(s+"_main", q.get(s)), q[s+"_pass"], len(values),
                                  q.get("why", q.get("judgment", "")) if s == "after" else "")
                pairs.append(paired(q, ref["size"], side("before"), side("after"), ref["targets"]))
            yield name+"-"+k.lower(), f"{label} · {k}", "Before", "After", pairs
    labels = dict(previous="Visit timing", fit="Quote review", pilot="Pilot", connected="Article selection",
                  identity="Study descriptions", routing="Evidence routing", constraints="Study and dose checks",
                  match="Report matching", context="Study context", comparison="Intervention matching",
                  reviewer="Local model comparison", participant="Participant scope", paper="Study selection")
    for stem, label, first, last in FRESH[4:]:
        name = stem + "-regression"
        if not (RESULTS / f"{name}.json").exists():
            continue
        for k, group in read(name)["sets"].items():
            pairs = []
            for q in group["cases"]:
                def side(a):
                    return answer(a["main"], a["complete"], len(a["strict"]), a["review"],
                                  list(dict.fromkeys(i for ids in a["passages"] for i in ids)), a["material"],
                                  a.get("failure", False))
                pairs.append(paired(q, q["targets"], side(q.get("restored", q.get("baseline"))),
                                    side(q["candidate"])))
            yield name+"-"+k, label+" · "+labels[k], first, last, pairs


def collect():
    tests = []
    for stem, title, first, last in FRESH[::-1]:
        if (RESULTS / f"{stem}.json").exists():
            tests.append((stem, title, first, last, fresh(stem), "Fresh"))
    tests.append(("study-scope-checks", "Changed study or visit", "Before", "After", list(controlled()), "Controlled"))
    tests.append(("writer-development", "Writer development", "Before", "After", list(development()), "Development"))
    tests.extend((*t, "Replay") for t in replays())
    return tests


def totals(pairs):
    def metric(ctrl):
        group = [p for p in pairs if p["control"] == ctrl]
        return " → ".join(str(sum(p[k]["passed"] for p in group)) for k in "ab") + f" of {len(group)}" if group else "—"
    return [metric(False), metric(True)]


def build():
    tests = collect()
    cards, options, summary = [], [], []
    for stem, title, first, last, pairs, kind in tests:
        assert len(pairs) in (12, 18, 48) and len({p["id"] for p in pairs}) == len(pairs)
        full, controls = totals(pairs)
        title = escape(title)
        options.append(f'<option value="{stem}">{kind} · {title} ({len(pairs)})</option>')
        summary.append(f'<tr><td><a href="#{stem}">{title}</a></td><td>{kind}</td><td>{full}</td><td>{controls}</td></tr>')
        print(stem, len(pairs), full, controls)
        for p in pairs:
            key = stem + "-" + p["id"]
            blocks = []
            for side, name in [(p["a"], first), (p["b"], last)]:
                status = ("Control passed" if side["passed"] else "Control failed") if p["control"] else (
                    f'{side["hits"]}/{p["size"]} findings' + (" · Complete" if side["passed"] else ""))
                if side["failure"]:
                    status = "Service failure" if side["main"] else "No response recorded"
                if side["risk"]:
                    status += " · Flagged"
                main = "".join(MARKDOWN.render(t) for t in side["main"])
                ids = " · ".join(escape(x) for x in side["ids"])
                blocks.append(f'<section><header><b>{escape(name)}</b><span>{status}</span></header>'
                              f'<div class="response">{main}</div><small>{ids}</small>'
                              f'<aside>{escape(side["note"] or "")}</aside></section>')
            targets = " ".join(escape(x) for x in p["targets"] if x)
            check = f'<details><summary>Grading reference</summary><p>{targets}</p></details>' if targets else ""
            group = "Control" if p["control"] else "Answerable"
            changed = int(p["a"]["main"] != p["b"]["main"])
            cards.append(f'<article id="{key}" data-test="{stem}" data-grade="{p["delta"]}" data-changed="{changed}" '
                         f'data-group="{group}" data-pass="{int(p["b"]["passed"])}" hidden>'
                         f'<div class="row"><a href="#{key}">{title} · {p["id"]}</a> / {group}'
                         f'<span>{p["delta"]}</span></div><h2>{escape(p["q"])}</h2>'
                         f'<div class="grid">{"".join(blocks)}</div>{check}</article>')
    page = Path(__file__).with_name("compare_chat_answers.html").read_text()
    for tag, parts in [("options", options), ("summary", summary), ("cards", cards)]:
        page = page.replace(f"<!--{tag}-->", "\n".join(parts))
    (AUDITS / "answers-by-test.html").write_text(page)


if __name__ == "__main__":
    build()
