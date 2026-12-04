import json

from .agent_tools import execute_tool
from .agent_schemas import AGENT_TOOLS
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
    2. 解析参数并执行本轮全部工具调用。
    3. 保存工具调用和执行记录。
    4. 将全部工具结果回传模型。
    5. 获取最终回答并返回完整记录。

    不进行多轮工具调用，也不在这里实现重试。
    """

    # 1. 发起第一次模型请求。
    response = request_tool_calls(user_input, llm)

    if not response.choices:
        raise ValueError("Agent returned no response choices")

    message = response.choices[0].message

    # 2. 没有工具调用时，直接返回模型文本。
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

    # 3. 有工具调用的情况，准备记录列表
    # 创建一个空列表，每个元素将是一条调用记录字典。
    tool_records: list[dict] = []

    for call in message.tool_calls:
        # 读取当前工具调用的函数名称，例如 "add_numbers"。
        tool_name = call.function.name

        # 读取模型生成的原始参数，它是 JSON 字符串，例如 '{"a": 12, "b": 7}'。
        # 后续需要用 json.loads() 将其解析为 Python 字典，才能交给工具执行器。
        raw_arguments = call.function.arguments

        # 将模型返回的 JSON 字符串解析为 Python 数据。
        try:
            arguments = json.loads(raw_arguments)
        except json.JSONDecodeError:
            arguments = None

        # 如果解析后的参数是字典，就交给工具执行器；如果不是字典，就记录参数错误，不执行工具。
        if isinstance(arguments, dict):
            execution_result = execute_tool(
                tool_name,
                arguments,
            )
        else:
            execution_result = {
                "tool_name": tool_name,
                "success": False,
                "result": None,
                "error": "invalid_arguments",
            }

        # 成功和失败都保留记录，便于后续评测。
        tool_records.append({
            "tool_call_id": call.id,
            "tool_name": tool_name,
            "raw_arguments": raw_arguments,
            "arguments": arguments,
            "execution_result": execution_result,
        })

    # 4. 建立第二次请求的消息列表发给模型，恢复对话上下文：
    # 用户原始问题 + 模型第一次提出的全部工具调用。
    messages = [
        {
            "role": "user",
            "content": user_input,
        },
        # 这里的message是模型第一次回复的消息，对应前面的代码message = response.choices[0].message，其中包含它提出的工具调用。
        message.model_dump(exclude_none=True),
    ]

    # 5. 为每个调用追加对应的工具结果。
    # 即使执行失败，也要回传失败信息。
    for record in tool_records:
        messages.append({
            "role": "tool",
            "tool_call_id": record["tool_call_id"],
            # json.dumps() 把执行结果转为字符串；ensure_ascii=False 表示如果结果里有中文，直接保留中文，不转换成 \u... 形式。
            "content": json.dumps(
                record["execution_result"],
                ensure_ascii=False,
            ),
        })

    # 6. 全部结果加入 messages 后，只发送一次第二轮请求。
    # 本次不提供 tools，不开启新的工具调用轮次。
    final_response = llm.client.chat.completions.create(
        model=llm.model,
        messages=messages,
    )

    if not final_response.choices:
        raise ValueError("Agent returned no final response choices")

    # 取出第二次的模型消息
    final_message = final_response.choices[0].message

    # 若服务意外返回新的工具调用，明确拒绝，
    # 不把尚未完成的流程当作最终回答。
    if final_message.tool_calls:
        raise ValueError(
            "Agent requested additional tools in the final response"
        )

    final_answer = final_message.content

    # 7. 最终回答必须包含非空白文本。
    if final_answer is None or not final_answer.strip():
        raise ValueError("Agent returned no final answer")

    # 8. 返回答案和工具执行记录。
    return {
        "user_input": user_input,
        "final_answer": final_answer,
        "tool_calls": tool_records,
    }