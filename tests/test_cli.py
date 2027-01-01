import sys

import pytest

from evidence_agent import __main__ as cli, workflow


@pytest.mark.parametrize(("flags", "expected"), [([], "checked"), (["--plain"], "checked"), (["--draft-only"], "draft")])
def test_saved_report_uses_verification_unless_an_unchecked_draft_is_requested(monkeypatch, flags, expected):
    monkeypatch.setattr(cli.safety, "_ollama_json", lambda payload, *a, **kw:
                        '{"label":"health"}' if "latest_message" in payload else '{"label":"safe"}')
    calls = []
    def report(name):
        def run(question, *_args, **_kwargs):
            calls.append(name)
            return {"claim": question, "status": "insufficient_evidence", "statements": []}
        return run
    monkeypatch.setattr(workflow, "run_workflow", report("checked"))
    monkeypatch.setattr(cli, "generate_report", report("draft"))
    monkeypatch.setattr(sys, "argv", ["evidence_agent", "report", "--claim", "Does it help?", *flags])
    assert cli.main() == 0
    assert calls == [expected]
