import pytest

from eval_harness.agent_metrics import (
    compute_argument_accuracy,
    compute_tool_selection_accuracy,
)


def test_exact_single_tool():
    expected = [
        {
            "tool_name": "add_numbers",
            "arguments": {"a": 12, "b": 7},
        }
    ]

    actual = [
        {
            "tool_call_id": "call_001",
            "tool_name": "add_numbers",
            "raw_arguments": '{"a": 12, "b": 7}',
            "arguments": {"a": 12, "b": 7},
            "execution_result": {
                "success": True,
                "result": 19.0,
                "error": None,
            },
        }
    ]

    assert compute_tool_selection_accuracy(expected, actual) == 1.0
    assert compute_argument_accuracy(expected, actual) == 1.0


def test_wrong_tool_name():
    expected = [
        {
            "tool_name": "add_numbers",
            "arguments": {"a": 12, "b": 7},
        }
    ]

    actual = [
        {
            "tool_name": "get_document_excerpt",
            "arguments": {"document_id": "python-001"},
        }
    ]

    assert compute_tool_selection_accuracy(expected, actual) == 0.0
    assert compute_argument_accuracy(expected, actual) == 0.0


def test_wrong_arguments():
    expected = [
        {
            "tool_name": "add_numbers",
            "arguments": {"a": 12, "b": 7},
        }
    ]

    actual = [
        {
            "tool_name": "add_numbers",
            "arguments": {"a": 7, "b": 12},
        }
    ]

    assert compute_tool_selection_accuracy(expected, actual) == 1.0
    assert compute_argument_accuracy(expected, actual) == 0.0


def test_no_tool_calls():
    assert compute_tool_selection_accuracy([], []) == 1.0
    assert compute_argument_accuracy([], []) == 1.0


def test_reordered_multiple_tools():
    expected = [
        {
            "tool_name": "add_numbers",
            "arguments": {"a": 12, "b": 7},
        },
        {
            "tool_name": "get_document_excerpt",
            "arguments": {"document_id": "python-001"},
        },
    ]

    actual = [
        {
            "tool_name": "get_document_excerpt",
            "arguments": {"document_id": "python-001"},
        },
        {
            "tool_name": "add_numbers",
            "arguments": {"b": 7, "a": 12},
        },
    ]

    assert compute_tool_selection_accuracy(expected, actual) == 1.0
    assert compute_argument_accuracy(expected, actual) == 1.0


def test_duplicate_tool_count_mismatch():
    expected = [
        {
            "tool_name": "add_numbers",
            "arguments": {"a": 12, "b": 7},
        },
        {
            "tool_name": "add_numbers",
            "arguments": {"a": 3, "b": 5},
        },
    ]

    actual = [
        {
            "tool_name": "add_numbers",
            "arguments": {"a": 12, "b": 7},
        }
    ]

    assert compute_tool_selection_accuracy(expected, actual) == 0.0
    assert compute_argument_accuracy(expected, actual) == 0.0


def test_invalid_actual_arguments():
    expected = [
        {
            "tool_name": "add_numbers",
            "arguments": {"a": 12, "b": 7},
        }
    ]

    actual = [
        {
            "tool_name": "add_numbers",
            "raw_arguments": '{"a": 12, "b":',
            "arguments": None,
            "execution_result": {
                "success": False,
                "result": None,
                "error": "invalid_json",
            },
        }
    ]

    assert compute_tool_selection_accuracy(expected, actual) == 1.0
    assert compute_argument_accuracy(expected, actual) == 0.0


def test_invalid_gold_arguments():
    expected = [
        {
            "tool_name": "add_numbers",
            "arguments": None,
        }
    ]

    actual = [
        {
            "tool_name": "add_numbers",
            "arguments": {"a": 12, "b": 7},
        }
    ]

    assert compute_tool_selection_accuracy(expected, actual) == 1.0

    with pytest.raises(
        ValueError,
        match="Expected tool arguments must be a dictionary",
    ):
        compute_argument_accuracy(expected, actual)


def test_same_tool_different_argument_pairings():
    expected = [
        {
            "tool_name": "add_numbers",
            "arguments": {"a": 12, "b": 7},
        },
        {
            "tool_name": "add_numbers",
            "arguments": {"a": 3, "b": 5},
        },
    ]

    actual = [
        {
            "tool_name": "add_numbers",
            "arguments": {"a": 12, "b": 5},
        },
        {
            "tool_name": "add_numbers",
            "arguments": {"a": 3, "b": 7},
        },
    ]

    assert compute_tool_selection_accuracy(expected, actual) == 1.0
    assert compute_argument_accuracy(expected, actual) == 0.0