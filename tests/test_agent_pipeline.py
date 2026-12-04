import json
import pytest
import httpx

from eval_harness.agent_tools import execute_tool
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from eval_harness.agent_pipeline import run_agent
from eval_harness.agent_schemas import AGENT_TOOLS
from openai import APIConnectionError
from eval_harness.agent_errors import AgentAPIError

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
        "error": "invalid_json",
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


def test_run_agent_empty_first_choices():
    """第一次响应没有候选消息时，明确报错，不执行工具。"""

    # 1. 模拟第一轮 API 返回空 choices。
    response = SimpleNamespace(choices=[])

    # 2. 创建假的模型客户端。
    llm = MagicMock()
    llm.model = "test-model"

    mock_create = llm.client.chat.completions.create
    mock_create.return_value = response

    # 3. 替换 Agent 使用的工具执行器，检查是否发生错误调用。
    with patch(
        "eval_harness.agent_pipeline.execute_tool"
    ) as mock_execute_tool:

        # 必须抛出明确的 ValueError，
        # 不能直接访问 choices[0] 导致 IndexError。
        with pytest.raises(
            ValueError,
            match="no response choices",
        ):
            run_agent(
                user_input="Say hello.",
                llm=llm,
            )

        # 这个断言放在 pytest.raises 外面，
        # 才能在预期异常被捕获后继续执行。
        mock_execute_tool.assert_not_called()

    # 第一次响应已经无效，不应该继续请求模型。
    mock_create.assert_called_once()


def test_run_agent_empty_final_choices():
    """工具执行成功，但第二次响应没有候选消息时，应明确报错。"""

    user_input = "Use add_numbers to add 12 and 7."

    # 1. 第一轮模型正常提出工具调用。
    tool_call = SimpleNamespace(
        id="call_empty_final_choices",
        function=SimpleNamespace(
            name="add_numbers",
            arguments='{"a": 12, "b": 7}',
        ),
    )

    # 复用已有辅助函数，生成第一轮响应。
    first_response = make_tool_response([tool_call])

    # 2. 第二轮响应故意不包含任何候选消息。
    final_response = SimpleNamespace(choices=[])

    # 3. 按顺序设置两次模型请求的返回结果。
    llm = MagicMock()
    llm.model = "test-model"

    mock_create = llm.client.chat.completions.create
    mock_create.side_effect = [
        first_response,
        final_response,
    ]

    # 4. wraps 保留真实工具执行，同时记录调用情况。
    # 因此本地 add_numbers 会实际计算，但不会请求网络。
    with patch(
        "eval_harness.agent_pipeline.execute_tool",
        wraps=execute_tool,
    ) as mock_execute_tool:

        with pytest.raises(
            ValueError,
            match="no final response choices",
        ):
            run_agent(
                user_input=user_input,
                llm=llm,
            )

        # 第一轮工具必须执行一次，且参数正确。
        mock_execute_tool.assert_called_once_with(
            "add_numbers",
            {"a": 12, "b": 7},
        )

    # 5. 确认程序确实到达第二次模型请求。
    assert mock_create.call_count == 2

    second_request = mock_create.call_args_list[1].kwargs

    assert second_request["model"] == "test-model"
    assert "tools" not in second_request

    messages = second_request["messages"]

    # 用户消息 + assistant 工具调用消息 + 一条工具结果。
    assert len(messages) == 3

    # 6. 提取回填给模型的工具消息。
    tool_messages = [
        message
        for message in messages
        if message["role"] == "tool"
    ]

    assert len(tool_messages) == 1

    tool_message = tool_messages[0]

    # 工具结果必须关联到原始调用。
    assert tool_message["tool_call_id"] == "call_empty_final_choices"

    # 7. 检查实际回填的结果，证明工具执行成功。
    tool_result = json.loads(tool_message["content"])

    assert tool_result["tool_name"] == "add_numbers"
    assert tool_result["success"] is True
    assert tool_result["result"] == 19.0
    assert tool_result["error"] is None


def test_run_agent_unexpected_second_tool_call():
    """最终响应请求额外工具时，应报错且不执行新工具。"""

    user_input = "Use add_numbers to add 12 and 7."

    # 1. 第一轮工具调用：允许执行。
    first_tool_call = SimpleNamespace(
        id="call_first",
        function=SimpleNamespace(
            name="add_numbers",
            arguments='{"a": 12, "b": 7}',
        ),
    )

    first_response = make_tool_response([first_tool_call])

    # 2. 第二轮意外提出新的工具调用：不允许执行。
    # 使用不同参数，方便确认执行器只处理了第一轮调用。
    unexpected_tool_call = SimpleNamespace(
        id="call_unexpected",
        function=SimpleNamespace(
            name="add_numbers",
            arguments='{"a": 1, "b": 2}',
        ),
    )

    final_message = SimpleNamespace(
        content=None,
        tool_calls=[unexpected_tool_call],
    )

    final_response = SimpleNamespace(
        choices=[
            SimpleNamespace(message=final_message),
        ],
    )

    # 3. 模拟两次模型响应。
    llm = MagicMock()
    llm.model = "test-model"

    mock_create = llm.client.chat.completions.create
    mock_create.side_effect = [
        first_response,
        final_response,
    ]

    # 4. 监控真实工具执行，检查第二轮工具是否被错误执行。
    with patch(
        "eval_harness.agent_pipeline.execute_tool",
        wraps=execute_tool,
    ) as mock_execute_tool:

        with pytest.raises(
            ValueError,
            match="requested additional tools",
        ):
            run_agent(
                user_input=user_input,
                llm=llm,
            )

        # 只允许执行第一轮的 12 + 7。
        # 如果第二轮的 1 + 2 也被执行，这个断言会失败。
        mock_execute_tool.assert_called_once_with(
            "add_numbers",
            {"a": 12, "b": 7},
        )

    # 5. 不应该继续发起第三次模型请求。
    assert mock_create.call_count == 2

    second_request = mock_create.call_args_list[1].kwargs
    assert "tools" not in second_request

    # 6. 确认第一轮工具已经成功执行并回填。
    tool_messages = [
        message
        for message in second_request["messages"]
        if message["role"] == "tool"
    ]

    assert len(tool_messages) == 1
    assert tool_messages[0]["tool_call_id"] == "call_first"

    tool_result = json.loads(tool_messages[0]["content"])

    assert tool_result["success"] is True
    assert tool_result["result"] == 19.0
    assert tool_result["error"] is None


def test_run_agent_unknown_tool():
    """未知工具被拒绝，失败结果仍回填模型，并返回最终回答。"""

    user_input = "Use delete_database."

    # 1. 模拟模型请求一个未注册的工具。
    # 这里只提供工具名称，不定义或执行任何删除操作。
    tool_call = SimpleNamespace(
        id="call_unknown",
        function=SimpleNamespace(
            name="delete_database",
            arguments="{}",
        ),
    )

    first_response = make_tool_response([tool_call])

    final_answer = "The requested tool is not available."
    llm = make_mock_llm(
        first_response,
        final_content=final_answer,
    )

    # 2. 使用真实执行器进行白名单检查。
    # wraps 保留真实行为，同时记录调用参数和次数。
    with patch(
        "eval_harness.agent_pipeline.execute_tool",
        wraps=execute_tool,
    ) as execute_spy:
        report = run_agent(user_input, llm)

        execute_spy.assert_called_once_with(
            "delete_database",
            {},
        )

    # 3. Agent 应保留问题，并返回 Mock 模型提供的最终回答。
    assert report["user_input"] == user_input
    assert report["final_answer"] == final_answer
    assert len(report["tool_calls"]) == 1

    # 4. 原始工具名称、调用 ID 和参数应保留。
    record = report["tool_calls"][0]

    assert record["tool_call_id"] == "call_unknown"
    assert record["tool_name"] == "delete_database"
    assert record["raw_arguments"] == "{}"
    assert record["arguments"] == {}

    # 5. 执行器应拒绝未知工具，返回 unknown_tool。
    execution_result = record["execution_result"]

    assert execution_result["tool_name"] == "delete_database"
    assert execution_result["success"] is False
    assert execution_result["result"] is None
    assert execution_result["error"] == "unknown_tool"

    # 6. 即使工具执行失败，仍回填失败结果，取得最终回答。
    mock_create = llm.client.chat.completions.create
    assert mock_create.call_count == 2

    second_request = mock_create.call_args_list[1].kwargs
    assert "tools" not in second_request

    messages = second_request["messages"]

    # 用户消息 + assistant 工具调用消息 + 工具结果。
    assert len(messages) == 3
    assert messages[1] == (
        first_response.choices[0].message.model_dump.return_value
    )

    # 7. 失败结果必须与原始工具调用 ID 对应。
    tool_message = messages[2]

    assert tool_message["role"] == "tool"
    assert tool_message["tool_call_id"] == "call_unknown"

    # 解析回填的 JSON，验证失败信息完整保留。
    assert json.loads(tool_message["content"]) == execution_result


def test_run_agent_first_api_error():
    """第一次 API 失败时，标记 tool_selection，不执行工具。"""

    # 1. 构造请求对象，只用于创建异常，不会发送网络请求。
    request = httpx.Request(
        "POST",
        "https://example.com/v1/chat/completions",
    )

    original_error = APIConnectionError(
        request=request,
    )

    # 2. 创建假客户端。
    llm = MagicMock()
    llm.model = "test-model"

    mock_create = llm.client.chat.completions.create

    # side_effect 设置为异常对象：
    # 调用 create() 时抛出异常，而不是返回响应。
    mock_create.side_effect = original_error

    # 3. 第一轮请求失败时，不应该执行工具。
    with patch(
        "eval_harness.agent_pipeline.execute_tool"
    ) as mock_execute_tool:

        # as exc_info 保存捕获到的异常，方便检查其属性。
        with pytest.raises(AgentAPIError) as exc_info:
            run_agent(
                user_input="Use add_numbers to add 12 and 7.",
                llm=llm,
            )

        mock_execute_tool.assert_not_called()

    # 4. 检查包装后的异常。
    error = exc_info.value

    assert error.stage == "tool_selection"
    assert str(error) == (
        "Agent API request failed at stage: tool_selection"
    )

    # 必须保留原始异常对象，证明异常链没有丢失。
    assert error.__cause__ is original_error

    # 5. Agent 没有再次调用 create()。
    mock_create.assert_called_once()


def test_run_agent_final_api_error():
    """工具执行成功后 API 失败，标记 final_response，不重复执行工具。"""

    user_input = "Use add_numbers to add 12 and 7."

    # 1. 第一轮正常返回工具调用。
    tool_call = SimpleNamespace(
        id="call_final_api_error",
        function=SimpleNamespace(
            name="add_numbers",
            arguments='{"a": 12, "b": 7}',
        ),
    )

    first_response = make_tool_response([tool_call])

    # 2. 准备第二次请求要抛出的 SDK 异常。
    request = httpx.Request(
        "POST",
        "https://example.com/v1/chat/completions",
    )

    original_error = APIConnectionError(
        request=request,
    )

    # 3. 第一次调用返回正常响应，第二次调用抛出异常。
    llm = MagicMock()
    llm.model = "test-model"

    mock_create = llm.client.chat.completions.create
    mock_create.side_effect = [
        first_response,
        original_error,
    ]

    # 4. 监控真实工具执行。
    # wraps 保留 execute_tool 的真实行为，同时记录调用。
    with patch(
        "eval_harness.agent_pipeline.execute_tool",
        wraps=execute_tool,
    ) as execute_spy:

        with pytest.raises(AgentAPIError) as exc_info:
            run_agent(
                user_input=user_input,
                llm=llm,
            )

        # 工具只执行一次。
        # 第二次 API 失败后，不应重新执行已经完成的加法。
        execute_spy.assert_called_once_with(
            "add_numbers",
            {"a": 12, "b": 7},
        )

    # 5. 检查错误阶段和原始异常链。
    error = exc_info.value

    assert error.stage == "final_response"
    assert str(error) == (
        "Agent API request failed at stage: final_response"
    )
    assert error.__cause__ is original_error

    # 6. Agent 只调用了两次 create()，没有发起第三次请求。
    assert mock_create.call_count == 2

    # Mock 即使抛出异常，也会保留本次调用参数。
    second_request = mock_create.call_args_list[1].kwargs

    assert second_request["model"] == "test-model"
    assert "tools" not in second_request

    messages = second_request["messages"]

    # 用户消息 + assistant 工具调用消息 + 工具结果。
    assert len(messages) == 3

    # 7. 检查第二次请求携带了成功的工具结果。
    tool_message = messages[2]

    assert tool_message["role"] == "tool"
    assert tool_message["tool_call_id"] == "call_final_api_error"

    execution_result = json.loads(tool_message["content"])

    assert execution_result["tool_name"] == "add_numbers"
    assert execution_result["success"] is True
    assert execution_result["result"] == 19.0
    assert execution_result["error"] is None