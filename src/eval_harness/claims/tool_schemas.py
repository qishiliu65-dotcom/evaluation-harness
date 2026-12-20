"""审核员辅助查询的工具声明与参数校验。无需查询时不发起工具调用。"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .models import NonBlankText


class _ToolArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class SearchRulesArgs(_ToolArgs):
    query: NonBlankText = Field(description="要检索的中文条款问题或关键词")


class GetFieldEvidenceArgs(_ToolArgs):
    # 完整字段名同时限制材料类型与字段的组合。申请由调用方绑定。
    field_path: Literal[
        "visit_record.visit_id",
        "visit_record.visit_type",
        "invoice.visit_id",
        "invoice.total_amount",
        "invoice.insurance_payment",
        "invoice.personal_payment",
        "expense_details.visit_id",
        "expense_details.total_amount",
    ] = Field(description="要核对的材料字段。发票费用总额和个人支付是不同字段。")


TOOL_ARGUMENTS = {
    "search_rules": SearchRulesArgs,
    "get_field_evidence": GetFieldEvidenceArgs,
}


def _tool(name: str, description: str) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": TOOL_ARGUMENTS[name].model_json_schema(),
        },
    }


CLAIM_TOOLS = [
    _tool("search_rules", "检索模拟条款，辅助解释材料要求，不决定预审结果。"),
    _tool("get_field_evidence", "查询当前申请中一个已核验字段的原文、文档编号和行号。"),
]
