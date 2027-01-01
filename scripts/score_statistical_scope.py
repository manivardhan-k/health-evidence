"""Score the original attributions with fixed claim variants and evidence contexts."""
from pathlib import Path
import argparse, hashlib, json, re
import torch

from evidence_agent.bioasq import write_json
from evidence_agent.verifier import CitationVerifier, MODEL_REVISION
from evidence_agent.verifier_training import DEFAULT_THREADS

HEADS = {
    "H03": ("No significant difference was found for 24-h urinary potassium", None),
    "H13": ("The DASS-42 stress scores significantly decreased", None),
    "H02": ("Thirteen eligible trials", "The dietary supplementation review identified "),
    "H04": ("In the studies comparing supervised exercise to standard care", None),
    "H06": ("Eleven patients with migraine without aura", None),
}
VARIANTS = {
    "A": "Participants aware of but not using LSSS had no significant difference in 24-hour urinary potassium excretion compared with participants unaware of LSSS.",
    "B": "No significant difference in 24-hour urinary potassium excretion was found among the three groups.",
    "C": "Participants aware of but not using LSSS had lower 24-hour urinary sodium excretion than participants unaware of LSSS.",
}

def result_sentence(text, start):
    pos = text.index(start)
    end = re.search(r"\.(?=\s+[A-Z]|Discussion:|$)", text[pos:])
    assert end, start
    return text[pos:pos+end.end()]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh output path.")
    archive = Path("artifacts/runs/claude-audit/holdout-final.json")
    saved = json.loads(archive.read_text())
    torch.set_num_threads(DEFAULT_THREADS)
    checker = CitationVerifier()
    matrix, controls, supplementary = [], [], []
    for key,(prefix, subject) in HEADS.items():
        item, = saved["cases"][key]["report"]["statements"]
        citation, = item["citations"]
        full = item["statement"]
        short = full.removeprefix(subject) if subject else re.sub(r"^In the [^,]+,\s*", "", full)
        assert short != full
        if subject:
            short = short.replace("13 trials that examined", "13 trials examined", 1)
        short = short[:1].upper() + short[1:]
        text = citation["text"]
        sentence = result_sentence(text, prefix)
        contexts = {"passage":text, "title_and_passage":citation["title"]+". "+text, "result_sentence":sentence}
        for form, claim in (("full",full),("without_study_prefix",short)):
            for kind, source in contexts.items():
                matrix.append(dict(case=key, passage_id=citation["passage_id"], form=form, context=kind, claim=claim, premise=source))
        if key == "H03":
            sodium = result_sentence(text, "After adjusting for location")
            for name,claim in VARIANTS.items():
                for kind,source in {**contexts, "result_sentence":sodium if name=="C" else sentence}.items():
                    controls.append(dict(variant=name, expected="INSUFFICIENT" if name=="A" else "SUPPORTED",
                                         context=kind, claim=claim, premise=source))
        if key == "H02":
            other = result_sentence(text,"This included two single-arm")
            for kind,source in (("second_result_sentence",other),("both_result_sentences",sentence+" "+other)):
                supplementary.append(dict(case=key,context=kind,claim=full,premise=source))
    for records in (matrix,controls,supplementary):
        pairs=[(r["premise"],r["claim"]) for r in records]
        for r,score in zip(records,checker.score_pairs(pairs,use_windows=True),strict=True):
            r["verdict"]=score
    assert len(matrix)==30 and len(controls)==9
    write_json(args.output, {"archive_sha256":hashlib.sha256(archive.read_bytes()).hexdigest(),
                             "verifier_sha256":hashlib.sha256(Path("evidence_agent/verifier.py").read_bytes()).hexdigest(),
                             "model_revision":MODEL_REVISION,"matrix":matrix,"h03":controls,"h02_extra":supplementary})
    for key in HEADS:
        print(key,[r["verdict"]["label"] for r in matrix if r["case"]==key])
    print("H03",[(r["variant"],r["context"],r["verdict"]["label"]) for r in controls])

if __name__=="__main__":
    main()
