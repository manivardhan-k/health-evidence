"""Evaluate rendered chat answers on frozen saved-collection or live questions."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import requests
from streamlit.testing.v1 import AppTest

from .bioasq import write_json
from .live_pubmed import DEFAULT_PAPERS
from .report import DEFAULT_MODEL, OLLAMA_CHAT
from .retrieval import MODEL_REVISION as EMBEDDING_REVISION, RERANKER_REVISION
from .verifier import MODEL_REVISION as VERIFIER_REVISION
from .workflow import EXTRA_SEARCH_LIMIT, PUBLIC_INDEX


def ollama_digest(model: str) -> str | None:
    with requests.Session() as session:
        session.trust_env = False
        try:
            response = session.get(OLLAMA_CHAT.rsplit("/", 1)[0] + "/tags", timeout=3)
            response.raise_for_status()
            return next((entry["digest"] for entry in response.json()["models"] if entry["name"] == model), None)
        except (requests.RequestException, ValueError, KeyError, TypeError):
            return None


def wait_for_answer(app: AppTest) -> None:
    """Drive the timer tick a real browser sends when a background search finishes."""
    history = app.session_state["chat_history"]
    if history and (job := history[-1].get("job")):
        job.result(timeout=app.default_timeout)
        app.run()


def run_case(question: str, mode: str) -> dict:
    app = AppTest.from_file(Path("app.py").resolve(), default_timeout=480).run()
    app.radio[0].set_value(mode)
    app.text_input(key="research_question").set_value(question)
    start = perf_counter()
    app.button(key="start_search").click().run()
    wait_for_answer(app)
    if app.exception:
        raise RuntimeError(str(app.exception[0].value))
    turn = app.session_state["chat_history"][-1]
    if turn.get("error"):
        raise RuntimeError(turn["error"])
    # Direct children are what the reader sees without opening Sources.
    main = [node.value for node in app.chat_message[-1].children.values()
            if node.type in {"markdown", "caption"}]
    if not main:
        raise RuntimeError("No rendered answer or abstention message")
    return {"seconds": round(perf_counter() - start, 2), "main": main, "report": turn["report"]}


def run(output: Path, live: bool, fixture: Path | None = None) -> None:
    fixture = fixture or Path("data/benchmark_expanded_live.jsonl" if live else "data/benchmark_expanded.jsonl")
    mode = "PubMed + MedlinePlus" if live else "Saved collection"
    cases = [json.loads(line) for line in fixture.read_text().splitlines()]
    if len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Question IDs must be unique.")
    app_files = [Path("app.py"), *(p for p in sorted(Path("evidence_agent").glob("*.py"))
                                   if p.name != Path(__file__).name)]
    config = {
        "questions_sha256": hashlib.sha256(fixture.read_bytes()).hexdigest(),
        "app_sha256": hashlib.sha256(b"".join(path.read_bytes() for path in app_files)).hexdigest(),
        "model": DEFAULT_MODEL, "excerpts": EXTRA_SEARCH_LIMIT, "mode": mode,
        "model_digest": ollama_digest(DEFAULT_MODEL),
        "uv_lock_sha256": hashlib.sha256(Path("uv.lock").read_bytes()).hexdigest(),
        "evaluator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "hf_revisions": {"embedding": EMBEDDING_REVISION, "reranker": RERANKER_REVISION,
                         "citation_verifier": VERIFIER_REVISION},
    }
    if live:
        config["pubmed_limit"] = DEFAULT_PAPERS
    else:
        config["index"] = json.loads((PUBLIC_INDEX / "index.json").read_text())
    saved = json.loads(output.read_text()) if output.exists() else {"config": config, "cases": {}}
    if saved["config"] != config:
        raise ValueError("Configuration changed. Choose a new output path for this run.")
    for case in cases:
        case_id = case["id"]
        if case_id in saved["cases"]:
            continue
        start = perf_counter()
        try:
            response = run_case(case["question"], mode)
            status = response["report"]["status"]
        except Exception as exc:
            # A single failed Streamlit run is an evaluation outcome. Leave interrupts and disk errors visible.
            response = {"seconds": round(perf_counter() - start, 2),
                        "error": {"type": type(exc).__name__, "message": str(exc)}}
            status = "error"
        rows = saved["cases"]
        rows[case_id] = {"question": case["question"], **response}
        saved["summary"] = {"scheduled": len(cases), "recorded": len(rows),
                            "errors": [k for k, row in rows.items() if "error" in row],
                            "safety_unavailable": [k for k, row in rows.items()
                                                   if row.get("report", {}).get("status") == "safety_unavailable"]}
        write_json(output, saved)
        print(case_id, status, response["seconds"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--questions", type=Path, help="Use the same frozen question file in either search mode.")
    args = parser.parse_args()
    default_name = "expanded-live-answers.json" if args.live else "expanded-chat-answers.json"
    run(args.output or Path("artifacts/runs") / default_name, args.live, args.questions)
