import subprocess

import pytest
from dotenv import dotenv_values

import start


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch):
    monkeypatch.setattr(start.os, "environ", start.os.environ.copy())


def test_first_launch_saves_only_missing_contact_and_reuses_it(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("NCBI_EMAIL", raising=False)
    monkeypatch.setattr(start.sys.stdin, "isatty", lambda: True)
    prompts = []
    monkeypatch.setattr("builtins.input", lambda prompt: prompts.append(prompt) or "research@example.org")
    start.configure_contact()
    assert dotenv_values(".env") == {"NCBI_EMAIL": "research@example.org"}
    monkeypatch.delenv("NCBI_EMAIL")
    start.configure_contact()
    assert len(prompts) == 1


def test_launch_preserves_configured_contact_and_other_settings(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("NCBI_EMAIL", raising=False)
    monkeypatch.delenv("EVERYDAY_MODEL", raising=False)
    content = "# existing settings\nNCBI_EMAIL=research@example.org\nEVERYDAY_MODEL=custom:4b\n"
    (tmp_path / ".env").write_text(content)
    start.configure_contact()
    assert (tmp_path / ".env").read_text() == content
    assert start.os.environ["EVERYDAY_MODEL"] == "custom:4b"


def test_launch_downloads_only_missing_models_and_reuses_complete_install(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("EVERYDAY_MODEL", raising=False)
    monkeypatch.setenv("OLLAMA_HOST", "http://other.invalid")
    installed = [start.DEFAULT_MODEL, start.DEFAULT_EVIDENCE_REVIEWER]
    calls = []

    def run(command, **options):
        if command[0] == "ollama":
            assert options["env"]["OLLAMA_HOST"] == "http://127.0.0.1:11434"
        if command == ["ollama", "list"]:
            return subprocess.CompletedProcess(command, 0, stdout="".join(f"{model} 123\n" for model in installed))
        calls.append(command)
        assert options["check"]

    monkeypatch.setattr(start.subprocess, "run", run)
    start.prepare_models()
    pull, download = calls
    assert pull == ["ollama", "pull", start.DEFAULT_EVERYDAY_MODEL]
    assert download[:3] == ["hf", "download", start.MODEL_NAME]
    assert download[-4:] == ["--revision", start.MODEL_REVISION, "--local-dir", str(start.DEFAULT_CHECKPOINT)]
    installed.append(start.DEFAULT_EVERYDAY_MODEL)
    start.DEFAULT_CHECKPOINT.mkdir(parents=True)
    for name in start.CHECKER_FILES:
        (start.DEFAULT_CHECKPOINT / name).touch()
    calls.clear()
    start.prepare_models()
    assert not calls


def test_stopped_ollama_explains_how_to_start_it(monkeypatch):
    monkeypatch.setattr(start.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1))
    with pytest.raises(SystemExit, match="ollama serve"):
        start.prepare_models()
