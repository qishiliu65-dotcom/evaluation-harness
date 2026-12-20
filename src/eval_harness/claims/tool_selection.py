"""单轮选择，最多执行一个查询。预审分流仍由业务规则负责。"""

import json

from openai import APIError

from ..agent_errors import AgentAPIError
from ..systems import LLMSystem
from .tool_schemas import CLAIM_TOOLS
from .tools import ClaimTools


PROMPT = (
    "你只负责为模拟理赔审核员选择查询工具，每次最多调用一个。"
    "查材料要求用 search_rules，核对当前申请的原文用 get_field_evidence。"
    "发票费用总额是 invoice.total_amount，个人支付是 invoice.personal_payment，"
    "费用明细合计是 expense_details.total_amount。"
    "无需查询或无法确定唯一字段时只回复 NO_TOOL。不要猜测金额或决定预审结果。"
)


def select_and_execute(question: str, llm: LLMSystem, tools: ClaimTools) -> dict:
    if not question.strip():
        raise ValueError("question must not be blank")
    try:
        client = llm.client.with_options(max_retries=0, timeout=30.0)
        response = client.chat.completions.create(
            model=llm.model,
            messages=[
                {"role": "system", "content": PROMPT},
                {"role": "user", "content": question},
            ],
            tools=CLAIM_TOOLS,
            tool_choice="auto",
        )
    except (APIError, TimeoutError, ConnectionError) as exc:
        raise AgentAPIError(stage="tool_selection") from exc

    if not response.choices:
        return {"status": "selection_failed", "error": "empty_response"}
    choice = response.choices[0]
    if choice.finish_reason not in ("stop", "tool_calls"):
        return {"status": "selection_failed", "error": "incomplete_response"}

    message = choice.message
    calls = message.tool_calls or []
    if not calls:
        if choice.finish_reason == "stop" and (message.content or "").strip() == "NO_TOOL":
            return {"status": "no_tool"}
        return {"status": "selection_failed", "error": "invalid_selection"}
    # 先检查整批调用，避免执行第一项后才发现超出限制。
    if len(calls) > 1:
        return {"status": "selection_failed", "error": "multiple_tool_calls"}

    call = calls[0]
    if call.type != "function" or not call.id:
        return {"status": "selection_failed", "error": "invalid_tool_call"}
    try:
        arguments = json.loads(call.function.arguments)
    except (json.JSONDecodeError, TypeError):
        return {"status": "selection_failed", "error": "invalid_json"}

    return {
        "status": "tool_call",
        "tool_call": call.model_dump(exclude_none=True),
        "execution_result": tools.execute_tool(call.function.name, arguments),
    }
