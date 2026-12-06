"""Exercise paid-run rejection paths without constructing an API client."""
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/run_agent_experiment.py"


def invoke(tmp_path, *extra):
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--model", "unused-test-model",
         "--output", str(tmp_path / "report.json"), *extra],
        cwd=tmp_path, capture_output=True, text=True, timeout=15,
    )


def test_paid_entrypoint_requires_explicit_opt_in(tmp_path):
    result = invoke(tmp_path)
    assert result.returncode == 2
    assert "require --allow-paid-api" in result.stderr
    assert not (tmp_path / "report.json").exists()


def test_paid_entrypoint_rejects_existing_output_before_api(tmp_path):
    output = tmp_path / "report.json"
    output.write_text("preserve", encoding="utf-8")
    result = invoke(tmp_path, "--allow-paid-api")
    assert result.returncode == 2
    assert "Output exists" in result.stderr
    assert output.read_text(encoding="utf-8") == "preserve"


def test_paid_entrypoint_rejects_changed_dataset_before_api(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "agent_cases_v0.1.jsonl").write_text("changed", encoding="utf-8")
    result = invoke(tmp_path, "--allow-paid-api")
    assert result.returncode == 2
    assert "Dataset SHA-256 mismatch" in result.stderr
    assert not (tmp_path / "report.json").exists()
