import json
from copy import deepcopy
from unittest.mock import MagicMock, call, patch

import pytest

from eval_harness.agent_errors import AgentAPIError
from eval_harness.agent_experiment import (
    load_agent_cases,
    run_agent_experiment,
    save_agent_experiment,
)


@pytest.fixture
def cases():
    return [
        {
            "case_id": "agent-001",
            "input": "Use add_numbers with a=12 and b=7.",
            "category": "single_tool",
            "expected_tool_calls": [
                {
                    "tool_name": "add_numbers",
                    "arguments": {"a": 12, "b": 7},
                }
            ],
            "expected_answer": "19",
        },
        {
            "case_id": "agent-002",
            "input": "Use add_numbers with a=3 and b=5.",
            "category": "single_tool",
            "expected_tool_calls": [
                {
                    "tool_name": "add_numbers",
                    "arguments": {"a": 3, "b": 5},
                }
            ],
            "expected_answer": "8",
        },
    ]


def make_agent_report(user_input, a, b, call_id):
    return {
        "user_input": user_input,
        "final_answer": str(a + b),
        "tool_calls": [
            {
                "tool_call_id": call_id,
                "tool_name": "add_numbers",
                "raw_arguments": f'{{"a": {a}, "b": {b}}}',
                "arguments": {"a": a, "b": b},
                "execution_result": {
                    "tool_name": "add_numbers",
                    "success": True,
                    "result": float(a + b),
                    "error": None,
                },
            }
        ],
    }


def test_agent_experiment_all_correct(cases):
    llm = MagicMock()

    agent_reports = [
        make_agent_report(
            cases[0]["input"], 12, 7, "call_001"
        ),
        make_agent_report(
            cases[1]["input"], 3, 5, "call_002"
        ),
    ]

    with patch(
        "eval_harness.agent_experiment.run_agent",
        side_effect=agent_reports,
    ) as mock_run_agent:
        report = run_agent_experiment(cases=cases, llm=llm)

    assert mock_run_agent.call_count == 2

    assert report["summary"] == {
        "case_count": 2,
        "completed_count": 2,
        "failed_count": 0,
        "completion_rate": 1.0,
        "tool_selection_accuracy": 1.0,
        "argument_accuracy": 1.0,
        "api_failure_scoring": "zero_for_both_metrics",
        "answer_evaluation": {
            "status": "not_evaluated",
        },
    }

    results = report["case_results"]

    assert len(results) == 2
    assert [result["case_id"] for result in results] == [
        "agent-001",
        "agent-002",
    ]

    for case, result, agent_report in zip(
        cases, results, agent_reports
    ):
        assert result["category"] == case["category"]
        assert result["status"] == "completed"
        assert result["tool_selection_accuracy"] == 1.0
        assert result["argument_accuracy"] == 1.0
        assert result["final_answer"] == agent_report["final_answer"]
        assert result["tool_calls"] == agent_report["tool_calls"]
        assert result["error"] is None


def test_agent_experiment_partial_accuracy(cases):
    llm = MagicMock()

    agent_reports = [
        make_agent_report(
            cases[0]["input"], 12, 7, "call_001"
        ),
        make_agent_report(
            cases[1]["input"], 3, 6, "call_002"
        ),
    ]

    with patch(
        "eval_harness.agent_experiment.run_agent",
        side_effect=agent_reports,
    ) as mock_run_agent:
        report = run_agent_experiment(cases=cases, llm=llm)

    assert mock_run_agent.call_count == 2

    summary = report["summary"]

    assert summary["case_count"] == 2
    assert summary["completed_count"] == 2
    assert summary["failed_count"] == 0
    assert summary["completion_rate"] == 1.0
    assert summary["tool_selection_accuracy"] == 1.0
    assert summary["argument_accuracy"] == pytest.approx(0.5)

    results = report["case_results"]

    assert len(results) == 2

    assert results[0]["tool_selection_accuracy"] == 1.0
    assert results[0]["argument_accuracy"] == 1.0

    assert results[1]["status"] == "completed"
    assert results[1]["tool_selection_accuracy"] == 1.0
    assert results[1]["argument_accuracy"] == 0.0
    assert results[1]["tool_calls"] == agent_reports[1]["tool_calls"]
    assert results[1]["error"] is None


def test_agent_experiment_api_failure(cases):
    llm = MagicMock()

    api_error = AgentAPIError(stage="final_response")

    successful_report = make_agent_report(
        cases[1]["input"], 3, 5, "call_002"
    )

    with patch(
        "eval_harness.agent_experiment.run_agent",
        side_effect=[api_error, successful_report],
    ) as mock_run_agent:
        report = run_agent_experiment(cases=cases, llm=llm)

    assert mock_run_agent.call_args_list == [
        call(user_input=cases[0]["input"], llm=llm),
        call(user_input=cases[1]["input"], llm=llm),
    ]

    summary = report["summary"]

    assert summary["case_count"] == 2
    assert summary["completed_count"] == 1
    assert summary["failed_count"] == 1
    assert summary["completion_rate"] == pytest.approx(0.5)
    assert summary["tool_selection_accuracy"] == pytest.approx(0.5)
    assert summary["argument_accuracy"] == pytest.approx(0.5)

    results = report["case_results"]

    assert len(results) == 2

    assert results[0] == {
        "case_id": "agent-001",
        "category": "single_tool",
        "status": "failed",
        "tool_selection_accuracy": 0.0,
        "argument_accuracy": 0.0,
        "final_answer": None,
        "tool_calls": None,
        "error": {
            "type": "AgentAPIError",
            "stage": "final_response",
        },
    }

    assert results[1]["case_id"] == "agent-002"
    assert results[1]["status"] == "completed"
    assert results[1]["tool_selection_accuracy"] == 1.0
    assert results[1]["argument_accuracy"] == 1.0
    assert results[1]["final_answer"] == "8"
    assert results[1]["tool_calls"] == successful_report["tool_calls"]
    assert results[1]["error"] is None


def test_agent_experiment_empty_cases():
    llm = MagicMock()

    with patch(
        "eval_harness.agent_experiment.run_agent"
    ) as mock_run_agent:
        with pytest.raises(
            ValueError,
            match="Agent cases must not be empty",
        ):
            run_agent_experiment(cases=[], llm=llm)

        mock_run_agent.assert_not_called()


def test_agent_experiment_no_gold_leakage(cases):
    llm = MagicMock()

    agent_reports = [
        make_agent_report(
            cases[0]["input"], 12, 7, "call_001"
        ),
        make_agent_report(
            cases[1]["input"], 3, 5, "call_002"
        ),
    ]

    with patch(
        "eval_harness.agent_experiment.run_agent",
        side_effect=agent_reports,
    ) as mock_run_agent:
        run_agent_experiment(cases=cases, llm=llm)

    assert mock_run_agent.call_args_list == [
        call(user_input=cases[0]["input"], llm=llm),
        call(user_input=cases[1]["input"], llm=llm),
    ]


def test_save_agent_experiment_valid(tmp_path):
    report = {
        "metadata": {
            "dataset_version": "test_dataset",
            "model": "mock",
            "case_count": 1,
        },
        "summary": {
            "case_count": 1,
            "completed_count": 1,
            "failed_count": 0,
            "completion_rate": 1.0,
            "tool_selection_accuracy": 1.0,
            "argument_accuracy": 1.0,
            "api_failure_scoring": "zero_for_both_metrics",
            "answer_evaluation": {
                "status": "not_evaluated",
            },
        },
        "case_results": [
            {
                "case_id": "agent-test-001",
                "category": "no_tool",
                "status": "completed",
                "tool_selection_accuracy": 1.0,
                "argument_accuracy": 1.0,
                "final_answer": "你好！",
                "tool_calls": [],
                "error": None,
            }
        ],
    }

    original_report = deepcopy(report)
    output_path = tmp_path / "nested" / "results" / "report.json"

    save_agent_experiment(
        report=report,
        output_path=str(output_path),
    )

    assert output_path.is_file()

    saved_text = output_path.read_text(encoding="utf-8")
    loaded_report = json.loads(saved_text)

    assert loaded_report == original_report
    assert report == original_report
    assert "你好！" in saved_text
    assert '\n  "metadata": {' in saved_text


def test_save_agent_experiment_existing_file(tmp_path):
    output_path = tmp_path / "existing_report.json"

    original_content = '{"experiment": "original"}\n'
    output_path.write_text(
        original_content,
        encoding="utf-8",
    )
    original_bytes = output_path.read_bytes()

    new_report = {
        "experiment": "replacement",
    }

    with pytest.raises(FileExistsError):
        save_agent_experiment(
            report=new_report,
            output_path=str(output_path),
        )

    assert output_path.read_bytes() == original_bytes


def test_save_agent_experiment_invalid_json(tmp_path):
    output_path = tmp_path / "invalid_report.json"

    report = {
        "summary": {
            "case_count": 1,
        },
        "case_results": [],
        "unsupported_value": {"A", "B"},
    }

    original_report = deepcopy(report)

    with pytest.raises(TypeError):
        save_agent_experiment(
            report=report,
            output_path=str(output_path),
        )

    assert not output_path.exists()
    assert report == original_report

def test_load_agent_cases_valid(tmp_path, cases):
    path = tmp_path / "agent_cases.jsonl"

    path.write_text(
        "\n".join(
            json.dumps(case, ensure_ascii=False)
            for case in cases
        ) + "\n",
        encoding="utf-8",
    )

    loaded = load_agent_cases(str(path))

    assert len(loaded) == 2
    assert [case["case_id"] for case in loaded] == [
        "agent-001",
        "agent-002",
    ]
    assert loaded == cases


def test_load_agent_cases_duplicate_id(tmp_path, cases):
    path = tmp_path / "duplicate_cases.jsonl"

    cases[1]["case_id"] = cases[0]["case_id"]

    path.write_text(
        "\n".join(
            json.dumps(case, ensure_ascii=False)
            for case in cases
        ) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Duplicate case_id"):
        load_agent_cases(str(path))


def test_load_agent_cases_missing_field(tmp_path, cases):
    path = tmp_path / "missing_field.jsonl"

    case = cases[0].copy()
    del case["expected_tool_calls"]

    path.write_text(
        json.dumps(case, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Missing fields") as exc_info:
        load_agent_cases(str(path))

    assert "expected_tool_calls" in str(exc_info.value)