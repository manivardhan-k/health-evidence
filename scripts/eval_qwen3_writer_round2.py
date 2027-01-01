"""Run three installed writers and the unchanged checker on the frozen second holdout."""
import argparse
import itertools
from time import monotonic
import torch
from evidence_agent import report
from evidence_agent.bioasq import write_json
from evidence_agent.verifier import CitationVerifier
from scripts.qwen3_writer_study import read, file_hash, local_ollama, install, TUNED_TAG
from scripts.prepare_qwen3_writer_round2 import ROOT, request_contract

TAG='health-evidence-qwen3-writer:round2'
MODELS={'base':report.DEFAULT_MODEL,'pilot':TUNED_TAG,'round2':TAG}


def evaluate():
    install(ROOT,TAG)
    manifest=read(ROOT/'test-freeze.json'); tags={m['name']:m['digest'] for m in local_ollama('tags')['models']}
    expected=read(ROOT/'ollama-models.json') | read(ROOT.parent/'qwen3-writer-lora'/'ollama-models.json')
    if any(tags[m]!=expected[m] for m in MODELS.values()):raise ValueError('Model digest changed')
    orders=list(itertools.permutations(MODELS)); torch.set_num_threads(2); checker=CitationVerifier()
    for i,(cid,sha) in enumerate(sorted(manifest['cases'].items())):
        path=ROOT/'contexts'/f'{cid}.json';ctx=read(path)
        if file_hash(path)!=sha or ctx['contract']!=request_contract(ctx):raise ValueError(f'Changed input {cid}')
        for arm in orders[i%len(orders)]:
            model=MODELS[arm]; out=ROOT/'ollama'/arm/path.name
            if out.exists():
                row=read(out)
                if (row['input_sha256'],row['model_digest'])!=(sha,tags[model]):raise ValueError('Stale model output')
            else:
                usage={}; started=monotonic();raw=report._ollama_draft(ctx['question'],ctx['passages'],model,instructions=report._plain_instructions(ctx['answer_depth']),options=report.PLAIN_OLLAMA_OPTIONS,answer_depth=ctx['answer_depth'],usage=usage)
                row={'model':model,'model_digest':tags[model],'input_sha256':sha,'raw':raw,'usage':usage,'seconds':round(monotonic()-started,2)};write_json(out,row)
            checked=ROOT/'ollama'/'checked'/arm/path.name
            try:draft=report._resolve_draft(ctx['question'],ctx['passages'],row['raw'])
            except report.ReportError as e:result={'schema_error':str(e),'statements':[]}
            else:result=checker.verify(draft)
            write_json(checked,result);print(cid,arm,flush=True)


def workflow_check():
    from evidence_agent.conversation import answer_turn
    from evidence_agent.pmc_library import LIBRARY_INDEX
    from evidence_agent.workflow import EXTRA_SEARCH_LIMIT, run_workflow

    # One group comparison, one multipart comparison, a numerical result, and a protocol.
    selected = ("H04", "H08", "H14", "H29")
    arms = tuple(MODELS)
    tags = {row["name"]: row["digest"] for row in local_ollama("tags")["models"]}
    expected = read(ROOT / "ollama-models.json") | read(ROOT.parent / "qwen3-writer-lora" / "ollama-models.json")
    torch.set_num_threads(2)
    for i, case in enumerate(selected):
        question = read(ROOT / "contexts" / f"{case}.json")["question"]
        for arm in arms[i % len(arms):] + arms[:i % len(arms)]:
            model = MODELS[arm]
            if tags[model] != expected[model]:
                raise ValueError("Local model differs from the paired test.")
            out = ROOT / "workflow" / arm / f"{case}.json"
            if out.exists():
                saved = read(out)
                if saved["question"] != question or saved["model_digest"] != tags[model]:
                    raise ValueError(f"Stale workflow result for {arm} and {case}")
                continue
            started = monotonic()
            turn = answer_turn(question, [], lambda q: run_workflow(q, index_dir=LIBRARY_INDEX,
                               top_k=EXTRA_SEARCH_LIMIT, plain=True, model=model))
            checked = turn["report"]
            write_json(out, {"question": question, "model": model, "model_digest": tags[model],
                             "seconds": round(monotonic() - started, 2), "turn": turn,
                             "text": report.format_report_text(checked, plain=True)})
            print(case, arm, checked["status"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workflow", action="store_true")
    if cli.parse_args().workflow:
        workflow_check()
    else:
        evaluate()
