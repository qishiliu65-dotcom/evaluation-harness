import json
import pytest

from eval_harness.agent_tools import execute_tool
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from eval_harness.agent_pipeline import run_agent
from eval_harness.agent_schemas import AGENT_TOOLS


def test_run_agent_single_tool_call():
    """验证工具选择、执行、结果回填及最终答案返回。"""

    user_input = "Use add_numbers to add 12 and 7."

    # 1. 模拟模型提出的工具调用。
    # SimpleNamespace 允许通过 .属性名 读取数据。
    tool_call = SimpleNamespace(
        id="call_test_001",
        function=SimpleNamespace(
            name="add_numbers",
            arguments='{"a": 12, "b": 7}',
        ),
    )

    # 2. 定义第一次 assistant 消息转换成字典后的内容。
    assistant_message_dict = {
        "role": "assistant",
        "tool_calls": [
            {
                "id": "call_test_001",
                "type": "function",
                "function": {
                    "name": "add_numbers",
                    "arguments": '{"a": 12, "b": 7}',
                },
            }
        ],
    }

    # 3. 模拟第一次模型消息。
    # 显式设置属性，避免 MagicMock 自动生成的属性干扰判断。
    first_message = MagicMock()
    first_message.content = None
    first_message.tool_calls = [tool_call]

    # run_agent 调用 model_dump() 时，返回上面定义的字典。
    first_message.model_dump.return_value = assistant_message_dict

    # 模拟 response.choices[0].message 的嵌套结构。
    first_response = SimpleNamespace(
        choices=[
            SimpleNamespace(message=first_message),
        ],
    )

    # 4. 模拟第二次模型响应：不再调用工具，直接给出答案。
    final_message = SimpleNamespace(
        content="12 + 7 = 19",
        tool_calls=None,
    )

    final_response = SimpleNamespace(
        choices=[
            SimpleNamespace(message=final_message),
        ],
    )

    # 5. 创建假的模型对象，模拟客户端调用链。
    # 不实例化真实 LLMSystem，因此不需要 API key。
    llm = MagicMock()
    llm.model = "test-model"

    mock_create = llm.client.chat.completions.create

    # 第一次 create() 返回工具调用；
    # 第二次 create() 返回最终答案。
    mock_create.side_effect = [
        first_response,
        final_response,
    ]

    # 6. 执行真实的 Agent 流程。
    # API 是假的，但参数解析和 execute_tool() 使用真实实现。
    report = run_agent(
        user_input=user_input,
        llm=llm,
    )

    # 7. 检查最终返回内容。
    assert report["user_input"] == user_input
    assert report["final_answer"] == "12 + 7 = 19"

    # 8. 检查工具调用记录。
    assert len(report["tool_calls"]) == 1

    record = report["tool_calls"][0]

    assert record["tool_call_id"] == "call_test_001"
    assert record["tool_name"] == "add_numbers"
    assert record["raw_arguments"] == '{"a": 12, "b": 7}'
    assert record["arguments"] == {"a": 12, "b": 7}

    # 本地加法工具应该实际计算出 19.0。
    execution_result = record["execution_result"]

    assert execution_result["success"] is True
    assert execution_result["result"] == 19.0
    assert execution_result["error"] is None

    # 9. 正常工具调用路径应恰好请求模型两次。
    assert mock_create.call_count == 2

    # 10. 检查第一次请求发送了问题和工具说明。
    # call_args_list 按顺序保存每次调用的参数。
    first_request = mock_create.call_args_list[0].kwargs

    assert first_request["model"] == "test-model"
    assert first_request["messages"] == [
        {
            "role": "user",
            "content": user_input,
        }
    ]
    assert first_request["tools"] == AGENT_TOOLS
    assert first_request["tool_choice"] == "auto"

    # 11. 检查原始 assistant 消息被转换为字典。
    first_message.model_dump.assert_called_once_with(
        exclude_none=True,
    )

    # 12. 检查第二次请求。
    second_request = mock_create.call_args_list[1].kwargs

    assert second_request["model"] == "test-model"

    # 当前单轮设计：第二次请求不再提供工具说明。
    assert "tools" not in second_request

    messages = second_request["messages"]

    # 应当依次包含：用户问题、assistant 调用、工具结果。
    assert len(messages) == 3

    assert messages[0] == {
        "role": "user",
        "content": user_input,
    }

    assert messages[1] == assistant_message_dict

    # 13. 检查工具结果消息与原调用 ID 正确关联。
    tool_message = messages[2]

    assert tool_message["role"] == "tool"
    assert tool_message["tool_call_id"] == "call_test_001"

    # 工具消息正文应是 JSON 字符串。
    assert isinstance(tool_message["content"], str)

    # 解析后检查回填内容，而不依赖 JSON 字符串的空格或键顺序。
    returned_tool_result = json.loads(tool_message["content"])

    assert returned_tool_result == execution_result
    assert returned_tool_result["success"] is True
    assert returned_tool_result["result"] == 19.0

def test_run_agent_no_tool_calls():
    """没有工具调用时，直接返回文本，只请求一次模型。"""

    user_input = "Say hello."

    # 1. 模拟模型直接回答。
    # 明确设置 tool_calls=None，表示没有提出工具调用。
    message = SimpleNamespace(
        content="Hello!",
        tool_calls=None,
    )

    # 2. 模拟 response.choices[0].message 的结构。
    response = SimpleNamespace(
        choices=[
            SimpleNamespace(message=message),
        ],
    )

    # 3. 创建假模型客户端，不连接真实 API。
    llm = MagicMock()
    llm.model = "test-model"

    mock_create = llm.client.chat.completions.create
    mock_create.return_value = response

    # 4. 临时替换 agent_pipeline 中使用的 execute_tool。
    # 目的是检查：没有工具调用时，程序是否错误地执行了工具。
    #
    # 要 patch 使用它的位置 agent_pipeline.execute_tool，
    # 而不是只 patch 原始定义所在的 agent_tools.execute_tool。
    with patch(
        "eval_harness.agent_pipeline.execute_tool"
    ) as mock_execute_tool:
        report = run_agent(
            user_input=user_input,
            llm=llm,
        )

        # 5. 不应调用任何工具。
        mock_execute_tool.assert_not_called()

    # 6. 返回原始问题、模型答案和空工具记录。
    assert report == {
        "user_input": user_input,
        "final_answer": "Hello!",
        "tool_calls": [],
    }

    # 7. 应当只有第一次请求，没有第二次请求。
    mock_create.assert_called_once_with(
        model="test-model",
        messages=[
            {
                "role": "user",
                "content": user_input,
            }
        ],
        tools=AGENT_TOOLS,
        tool_choice="auto",
    )


def make_tool_response(tool_calls):
    """构造包含工具调用的第一次模型响应。"""

    # 模拟消息对象，供 run_agent 读取属性。
    message = MagicMock()
    message.content = None
    message.tool_calls = tool_calls

    # 模拟 model_dump()，保留每个调用的 ID、名称和原始参数。
    message.model_dump.return_value = {
        "role": "assistant",
        "tool_calls": [
            {
                "id": tool_call.id,
                "type": "function",
                "function": {
                    "name": tool_call.function.name,
                    "arguments": tool_call.function.arguments,
                },
            }
            for tool_call in tool_calls
        ],
    }

    return SimpleNamespace(
        choices=[SimpleNamespace(message=message)],
    )


def make_mock_llm(first_response, final_content):
    """构造假客户端，依次返回工具调用响应和最终文本响应。"""

    final_response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=final_content,
                    tool_calls=None,
                )
            )
        ],
    )

    llm = MagicMock()
    llm.model = "test-model"

    # 第一次调用返回 first_response，第二次返回 final_response。
    llm.client.chat.completions.create.side_effect = [
        first_response,
        final_response,
    ]

    return llm


def test_run_agent_multiple_tool_calls():
    """两个调用都执行，并分别回填结果；模型请求仍为两次。"""

    user_input = "Use add_numbers to calculate 12 + 7 and 3 + 5."

    # 1. 准备两个具有不同 ID、不同参数的调用。
    tool_call_1 = SimpleNamespace(
        id="call_001",
        function=SimpleNamespace(
            name="add_numbers",
            arguments='{"a": 12, "b": 7}',
        ),
    )

    tool_call_2 = SimpleNamespace(
        id="call_002",
        function=SimpleNamespace(
            name="add_numbers",
            arguments='{"a": 3, "b": 5}',
        ),
    )

    first_response = make_tool_response(
        [tool_call_1, tool_call_2]
    )

    llm = make_mock_llm(
        first_response,
        final_content="The results are 19 and 8.",
    )

    # 2. wraps 保留真实工具执行，同时记录调用次数及参数。
    with patch(
        "eval_harness.agent_pipeline.execute_tool",
        wraps=execute_tool,
    ) as execute_spy:
        report = run_agent(user_input, llm)

        assert execute_spy.call_count == 2

        # 检查两个调用分别使用了正确参数，且执行顺序没有改变。
        assert execute_spy.call_args_list[0].args == (
            "add_numbers",
            {"a": 12, "b": 7},
        )
        assert execute_spy.call_args_list[1].args == (
            "add_numbers",
            {"a": 3, "b": 5},
        )

    # 3. 检查最终答案及完整记录。
    assert report["user_input"] == user_input
    assert report["final_answer"] == "The results are 19 and 8."

    records = report["tool_calls"]

    assert len(records) == 2
    assert [record["tool_call_id"] for record in records] == [
        "call_001",
        "call_002",
    ]

    expected_results = [19.0, 8.0]

    for record, expected in zip(records, expected_results):
        assert record["tool_name"] == "add_numbers"
        assert record["execution_result"]["success"] is True
        assert record["execution_result"]["result"] == expected
        assert record["execution_result"]["error"] is None

    # 4. 两个工具调用属于同一轮，不能增加模型请求次数。
    mock_create = llm.client.chat.completions.create
    assert mock_create.call_count == 2

    second_request = mock_create.call_args_list[1].kwargs
    assert "tools" not in second_request

    messages = second_request["messages"]

    # 用户消息 + assistant 工具调用消息 + 两条工具结果。
    assert len(messages) == 4
    assert messages[0] == {
        "role": "user",
        "content": user_input,
    }

    # 确认 assistant 消息保留了两次原始调用。
    assert messages[1] == (
        first_response.choices[0].message.model_dump.return_value
    )

    # 5. 检查两条工具结果分别关联正确 ID。
    tool_messages = messages[2:]
    assert len(tool_messages) == 2

    for tool_message, record in zip(tool_messages, records):
        assert tool_message["role"] == "tool"
        assert tool_message["tool_call_id"] == record["tool_call_id"]
        assert json.loads(tool_message["content"]) == (
            record["execution_result"]
        )


def test_run_agent_invalid_json():
    """JSON 格式错误时不执行工具，但保留并回传失败结果。"""

    user_input = "Use add_numbers."
    raw_arguments = '{"a": 12, "b":'

    tool_call = SimpleNamespace(
        id="call_invalid_json",
        function=SimpleNamespace(
            name="add_numbers",
            arguments=raw_arguments,
        ),
    )

    first_response = make_tool_response([tool_call])
    llm = make_mock_llm(
        first_response,
        final_content="The tool arguments were invalid.",
    )

    # 1. JSON 解析失败，应在进入工具执行器之前被拒绝。
    with patch(
        "eval_harness.agent_pipeline.execute_tool"
    ) as mock_execute_tool:
        report = run_agent(user_input, llm)

        mock_execute_tool.assert_not_called()

    # 2. 即使参数错误，也应保留一条调用记录。
    assert len(report["tool_calls"]) == 1
    record = report["tool_calls"][0]

    assert record["tool_call_id"] == "call_invalid_json"
    assert record["tool_name"] == "add_numbers"
    assert record["raw_arguments"] == raw_arguments
    assert record["arguments"] is None

    expected_failure = {
        "tool_name": "add_numbers",
        "success": False,
        "result": None,
        "error": "invalid_arguments",
    }

    assert record["execution_result"] == expected_failure

    # 3. 流程继续到第二次请求，并返回预设的模型文本。
    assert report["final_answer"] == (
        "The tool arguments were invalid."
    )

    mock_create = llm.client.chat.completions.create
    assert mock_create.call_count == 2

    # 4. 确认失败结果实际放入第二次请求。
    messages = mock_create.call_args_list[1].kwargs["messages"]
    assert len(messages) == 3

    tool_message = messages[2]

    assert tool_message["role"] == "tool"
    assert tool_message["tool_call_id"] == "call_invalid_json"
    assert json.loads(tool_message["content"]) == expected_failure


def test_run_agent_invalid_arguments():
    """JSON 合法但数值参数错误，由真实执行器返回失败记录。"""

    user_input = "Use add_numbers."
    raw_arguments = '{"a": "hello", "b": 7}'

    tool_call = SimpleNamespace(
        id="call_invalid_arguments",
        function=SimpleNamespace(
            name="add_numbers",
            arguments=raw_arguments,
        ),
    )

    first_response = make_tool_response([tool_call])
    llm = make_mock_llm(
        first_response,
        final_content="The addition failed because a was not a number.",
    )

    # 1. 这里应真正进入 execute_tool。
    # wraps 只增加调用记录，不替代真实参数校验。
    with patch(
        "eval_harness.agent_pipeline.execute_tool",
        wraps=execute_tool,
    ) as execute_spy:
        report = run_agent(user_input, llm)

        execute_spy.assert_called_once_with(
            "add_numbers",
            {"a": "hello", "b": 7},
        )

    # 2. JSON 解析成功，所以保留解析后的字典。
    assert len(report["tool_calls"]) == 1
    record = report["tool_calls"][0]

    assert record["tool_call_id"] == "call_invalid_arguments"
    assert record["raw_arguments"] == raw_arguments
    assert record["arguments"] == {"a": "hello", "b": 7}

    execution_result = record["execution_result"]

    assert execution_result["tool_name"] == "add_numbers"
    assert execution_result["success"] is False
    assert execution_result["result"] is None
    assert execution_result["error"] == "invalid_arguments"

    # 3. 工具失败以结构化结果返回，不应直接中断 Agent。
    assert report["final_answer"] == (
        "The addition failed because a was not a number."
    )

    mock_create = llm.client.chat.completions.create
    assert mock_create.call_count == 2

    # 4. 检查真实执行器返回的失败信息被原样回填。
    messages = mock_create.call_args_list[1].kwargs["messages"]
    assert len(messages) == 3

    tool_message = messages[2]

    assert tool_message["role"] == "tool"
    assert tool_message["tool_call_id"] == "call_invalid_arguments"
    assert json.loads(tool_message["content"]) == execution_result


def test_run_agent_empty_final_answer():
    """工具已执行，但第二次响应只有空白文本时应明确报错。"""

    user_input = "Use add_numbers to add 12 and 7."

    tool_call = SimpleNamespace(
        id="call_empty_final",
        function=SimpleNamespace(
            name="add_numbers",
            arguments='{"a": 12, "b": 7}',
        ),
    )

    # 第一轮明确包含工具调用，确保测试不是走直接回答分支。
    first_response = make_tool_response([tool_call])

    # 第二次响应只有空白。
    llm = make_mock_llm(
        first_response,
        final_content="   \n  ",
    )

    # 1. 验证空白最终回答触发指定异常。
    with pytest.raises(
        ValueError,
        match="Agent returned no final answer",
    ):
        run_agent(user_input, llm)

    # 2. 两次请求都已发生，说明异常来自第二次响应的处理。
    mock_create = llm.client.chat.completions.create
    assert mock_create.call_count == 2

    # 3. 同时确认第二次请求已经包含成功的工具执行结果。
    messages = mock_create.call_args_list[1].kwargs["messages"]
    assert len(messages) == 3

    tool_message = messages[2]

    assert tool_message["role"] == "tool"
    assert tool_message["tool_call_id"] == "call_empty_final"

    execution_result = json.loads(tool_message["content"])

    assert execution_result["success"] is True
    assert execution_result["result"] == 19.0