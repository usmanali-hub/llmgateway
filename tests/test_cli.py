import json

from llmgateway.cli import main


def test_cli_providers(capsys):
    assert main(["providers"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert [r["name"] for r in rows] == ["mock-mini", "mock-standard", "mock-premium"]


def test_cli_complete_returns_record_json(capsys):
    assert main(["complete", "explain gravity simply", "--quality-floor", "0.8"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["provider"] == "mock-standard"
    assert data["success"] is True
    assert data["cost_usd"] > 0


def test_cli_complete_budget_rejection_exit_code(capsys):
    assert main(["complete", "explain gravity simply", "--budget", "0.000001"]) == 1
    data = json.loads(capsys.readouterr().out)
    assert "budget" in data["error"]
    assert data["record"]["success"] is False
