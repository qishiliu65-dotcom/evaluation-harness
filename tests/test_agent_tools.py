import pytest

from eval_harness.agent_tools import (
    add_numbers,
    get_document_excerpt,
    execute_tool,
)

def test_add_numbers_valid():
    assert add_numbers(12, 7) == 19.0
    assert add_numbers(1.5, 2.5) == 4.0
    assert add_numbers(-3, 5) == 2.0

def test_add_numbers_invalid():
    # pytest.raises(TypeError) 表示：这段代码必须抛出 TypeError，测试才通过
    with pytest.raises(TypeError):
        add_numbers(True, 2)

    with pytest.raises(TypeError):
        add_numbers("12", 7)

    with pytest.raises(ValueError):
        add_numbers(float("nan"), 2)

    # 继续补充 Infinity 和溢出

def test_execute_tool_success():
    result = execute_tool(
        "add_numbers",
        {"a": 12, "b": 7},
    )

    assert result["success"] is True
    assert result["result"] == 19.0
    assert result["error"] is None

def test_execute_tool_failure():
    result = execute_tool(
        "unknown_tool",
        {},
    )

    assert result["success"] is False
    assert result["error"] == "unknown_tool"

def test_get_document_excerpt_valid():
    text = get_document_excerpt("network-001")

    assert isinstance(text, str)
    assert "TCP provides reliable" in text

def test_get_document_excerpt_invalid():
    with pytest.raises(ValueError):
        get_document_excerpt("unknown-001")

    with pytest.raises(ValueError):
        get_document_excerpt("../secret.txt")

    with pytest.raises(TypeError):
        get_document_excerpt(123)