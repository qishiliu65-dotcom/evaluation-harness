import json

from openai import APIError

from .agent_errors import AgentAPIError
from .agent_schemas import AGENT_TOOLS
from .agent_tools import execute_tool
from .systems import LLMSystem


def request_tool_calls(user_input: str, llm: LLMSystem):
    """第一次请求：让模型选择工具，或者直接回答。"""

    return llm.client.chat.completions.create(
        model=llm.model,
        messages=[
            {
                "role": "user",
                "content": user_input,
            }
        ],
        tools=AGENT_TOOLS,
        tool_choice="auto",
    )


def run_agent(user_input: str, llm: LLMSystem) -> dict:
    """
    运行单轮 Tool-calling Agent。

    1. 请求模型选择工具或直接回答。
    2. 解析参数，区分 JSON 语法错误和参数错误。
    3. 执行本轮工具调用，并保存记录。
    4. 将全部工具结果回传模型。
    5. 获取最终回答，返回答案和工具记录。

    两处模型请求失败时，分别记录：
    - tool_selection：第一次请求失败。
    - final_response：第二次请求失败。

    本函数不实现自动重试，也不执行第二轮工具调用。
    """

    # 1. 发起第一次模型请求。
    # 只捕获 SDK API 异常，不把普通代码错误包装成 API 失败。
    try:
        response = request_tool_calls(user_input, llm)
    except APIError as exc:
        # from exc 保留原始异常，可通过 __cause__ 读取。
        raise AgentAPIError(
            stage="tool_selection",
        ) from exc

    # API 返回了响应，但没有候选消息。
    # 这是响应内容检查，放在 try/except 外面。
    if not response.choices:
        raise ValueError("Agent returned no response choices")

    message = response.choices[0].message

    # 2. 模型没有提出工具调用时，直接返回文本。
    if not message.tool_calls:
        final_answer = message.content

        # 拒绝 None、空字符串和纯空白回答。
        if final_answer is None or not final_answer.strip():
            raise ValueError("Agent returned no final answer")

        return {
            "user_input": user_input,
            "final_answer": final_answer,
            "tool_calls": [],
        }

    # 3. 依次处理第一轮模型提出的全部工具调用。
    tool_records: list[dict] = []

    for call in message.tool_calls:
        # 读取工具名称和原始 JSON 参数字符串。
        tool_name = call.function.name
        raw_arguments = call.function.arguments

        # 区分“JSON 解析失败”和“解析成功但结果不是字典”。
        try:
            arguments = json.loads(raw_arguments)
            json_error = False
        except json.JSONDecodeError:
            arguments = None
            json_error = True

        # JSON 语法错误：不进入工具执行器。
        if json_error:
            execution_result = {
                "tool_name": tool_name,
                "success": False,
                "result": None,
                "error": "invalid_json",
            }

        # JSON 解析成功且是字典：
        # 由执行器检查工具名、必填参数、参数类型和取值。
        # 未知工具由执行器返回 unknown_tool。
        elif isinstance(arguments, dict):
            execution_result = execute_tool(
                tool_name,
                arguments,
            )

        # null、数组、数字等可以是合法 JSON，
        # 但不符合工具参数必须为字典的要求。
        else:
            execution_result = {
                "tool_name": tool_name,
                "success": False,
                "result": None,
                "error": "invalid_arguments",
            }

        # 成功和失败都记录，保留原始参数便于分析。
        tool_records.append({
            "tool_call_id": call.id,
            "tool_name": tool_name,
            "raw_arguments": raw_arguments,
            "arguments": arguments,
            "execution_result": execution_result,
        })

    # 4. 恢复对话上下文。
    # 保留用户问题，以及模型第一次提出工具调用的原始消息。
    messages = [
        {
            "role": "user",
            "content": user_input,
        },
        message.model_dump(exclude_none=True),
    ]

    # 5. 为每个工具调用追加对应的执行结果。
    # 这里只整理消息，不会再次执行工具。
    for record in tool_records:
        messages.append({
            "role": "tool",
            "tool_call_id": record["tool_call_id"],
            "content": json.dumps(
                record["execution_result"],
                ensure_ascii=False,
            ),
        })

    # 6. 全部工具结果准备好后，发起第二次模型请求。
    # 不传 tools，本轮只获取最终回答。
    try:
        final_response = llm.client.chat.completions.create(
            model=llm.model,
            messages=messages,
        )
    except APIError as exc:
        # 工具已经处理完成。
        # 这里只包装异常，不重新请求，也不重新执行工具。
        raise AgentAPIError(
            stage="final_response",
        ) from exc

    # 7. 检查第二次响应。
    if not final_response.choices:
        raise ValueError("Agent returned no final response choices")

    final_message = final_response.choices[0].message

    # 当前实现不支持继续执行第二轮工具调用。
    if final_message.tool_calls:
        raise ValueError(
            "Agent requested additional tools in the final response"
        )

    final_answer = final_message.content

    # 最终回答必须包含非空白文本。
    if final_answer is None or not final_answer.strip():
        raise ValueError("Agent returned no final answer")

    # 8. 正常完成后返回答案及工具执行记录。
    return {
        "user_input": user_input,
        "final_answer": final_answer,
        "tool_calls": tool_records,
    }