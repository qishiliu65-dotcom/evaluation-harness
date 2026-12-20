import json

import pytest

from eval_harness.claims.experiment import DATASET, _MockExtractor, main, run_experiment
from eval_harness.reproducibility import compute_file_sha256


def test_offline_report_scores_the_four_cases_in_order():
    report = run_experiment()
    assert report["mode"] == "offline_mock"
    assert report["dataset_sha256"] == compute_file_sha256(str(DATASET))
    rows = report["case_results"]
    assert [row["case_id"] for row in rows] == [f"claim-{i:03}" for i in range(1, 5)]
    assert [row["actual_status"] for row in rows] == [
        "NEED_DOCUMENTS", "READY", "MANUAL_REVIEW", "MANUAL_REVIEW"
    ]
    assert report["summary"]["task_success"] == {"numerator": 4, "denominator": 4, "rate": 1}
    assert rows[3]["actual"]["issues"][0]["evidence"][0]["raw_text"] == "费用合计 6□0 元"


def test_changing_only_the_label_changes_score_not_review(tmp_path, capsys):
    original = run_experiment()
    lines = DATASET.read_text(encoding="utf-8").splitlines()
    case = json.loads(lines[2])
    case["expected"]["issues"][0]["difference"] = "99.00"
    lines[2] = json.dumps(case, ensure_ascii=False)
    dataset = tmp_path / "wrong_label.jsonl"
    dataset.write_text("\n".join(lines), encoding="utf-8")
    output = tmp_path / "reports" / "review.json"
    main(["--dataset", str(dataset), "--output", str(output)])
    changed = json.loads(output.read_text(encoding="utf-8"))
    assert changed["dataset_sha256"] != original["dataset_sha256"]
    row = changed["case_results"][2]
    assert row["actual"] == original["case_results"][2]["actual"]
    assert row["errors"] == ["difference"]
    assert "FAIL claim-003  difference" in capsys.readouterr().out
    assert changed["summary"]["task_success"]["rate"] == 3 / 4


def test_timeout_keeps_failed_case_and_continues(monkeypatch):
    generate = _MockExtractor.generate
    attempts = 0

    def first_document_times_out(self, prompt):
        nonlocal attempts
        attempts += 1
        if attempts <= 2:
            raise TimeoutError
        return generate(self, prompt)

    monkeypatch.setattr(_MockExtractor, "generate", first_document_times_out)
    report = run_experiment()
    first, *rest = report["case_results"]
    assert "infrastructure_failure" in first["errors"]
    assert all(row["task_success"] for row in rest)
    assert report["summary"]["infrastructure_failures"] == 1
    assert report["summary"]["task_success"] == {"numerator": 3, "denominator": 4, "rate": 0.75}


def test_report_is_repeatable_and_preserves_existing_results(tmp_path):
    output = tmp_path / "report.json"
    args = ["--output", str(output)]
    main(args)
    main(args)
    assert json.loads(output.read_text(encoding="utf-8")) == run_experiment()
    output.write_text("previous run", encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 2
    assert output.read_text(encoding="utf-8") == "previous run"


@pytest.mark.parametrize("bad_line", ["{", "{}", "duplicate"])
def test_dataset_error_identifies_line(tmp_path, bad_line):
    first = DATASET.read_text(encoding="utf-8").splitlines()[0]
    second = first if bad_line == "duplicate" else bad_line
    dataset = tmp_path / "broken.jsonl"
    dataset.write_text(f"{first}\n\n{second}", encoding="utf-8")
    with pytest.raises(ValueError, match="broken.jsonl:3"):
        run_experiment(dataset)


def test_no_empty_experiments(tmp_path):
    dataset = tmp_path / "empty.jsonl"
    dataset.write_text(" \n", encoding="utf-8")
    with pytest.raises(ValueError, match="Empty claim dataset"):
        run_experiment(dataset)
