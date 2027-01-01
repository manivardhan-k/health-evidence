"""Prepare a local checkout and run Health Evidence with `uv run --locked start.py`."""

import os
import subprocess
import sys
from pathlib import Path

from dotenv import load_dotenv, set_key

from evidence_agent.citation_review import DEFAULT_EVIDENCE_REVIEWER
from evidence_agent.live_pubmed import DEFAULT_EVERYDAY_MODEL
from evidence_agent.report import DEFAULT_MODEL, OLLAMA_CHAT
from evidence_agent.verifier import DEFAULT_CHECKPOINT, MODEL_NAME, MODEL_REVISION

CHECKER_FILES = (
    "config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
    "spm.model", "special_tokens_map.json",
)


def configure_contact() -> None:
    load_dotenv(".env")
    if os.getenv("NCBI_EMAIL", "").strip():
        return
    if not sys.stdin.isatty():
        raise SystemExit("Set NCBI_EMAIL in .env before starting Health Evidence.")
    email = input("Contact email for PubMed requests (saved in .env): ").strip()
    if email.count("@") != 1 or not all(email.split("@")) or any(c.isspace() for c in email):
        raise SystemExit("Enter a contact email or set NCBI_EMAIL in .env.")
    set_key(".env", "NCBI_EMAIL", email)
    os.environ["NCBI_EMAIL"] = email


def prepare_models() -> None:
    # Pull into the same local Ollama instance used by the chat.
    env = dict(os.environ, OLLAMA_HOST=OLLAMA_CHAT.removesuffix("/api/chat"))
    try:
        listing = subprocess.run(["ollama", "list"], env=env, capture_output=True, text=True)
    except FileNotFoundError:
        raise SystemExit("Install Ollama from https://ollama.com and put ollama on your PATH.") from None
    if listing.returncode:
        raise SystemExit("Open Ollama or run 'ollama serve' in another terminal, then try again.")
    installed = {row.split()[0] for row in listing.stdout.splitlines() if row.strip()}
    reader = os.getenv("EVERYDAY_MODEL", "").strip() or DEFAULT_EVERYDAY_MODEL
    for model in dict.fromkeys([DEFAULT_MODEL, DEFAULT_EVIDENCE_REVIEWER, reader]):
        if model not in installed:
            subprocess.run(["ollama", "pull", model], env=env, check=True)
    if not all((DEFAULT_CHECKPOINT / name).is_file() for name in CHECKER_FILES):
        subprocess.run(["hf", "download", MODEL_NAME, *CHECKER_FILES, "--revision", MODEL_REVISION,
                        "--local-dir", str(DEFAULT_CHECKPOINT)], check=True)


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    configure_contact()
    try:
        prepare_models()
    except subprocess.CalledProcessError as exc:
        raise SystemExit("Model download failed. Check the error above and rerun this command.") from exc
    os.execl(sys.executable, sys.executable, "-m", "streamlit", "run", "app.py", "--server.address", "127.0.0.1")
