"""离线演示同一次提交的材料预审与审核员查询。"""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from openai.types.chat import ChatCompletionMessage

from .experiment import _MockExtractor
from .extraction import SourceDocument
from .retrieval_experiment import RULES
from .rule_retrieval import RuleRetriever
from .text_pipeline import review_with_tools
from .tool_answer import run_claim_query


DATASET = Path("data/claims/review_dev_v0.2.jsonl")
FIELDS = {
    "发票总额是多少？": "invoice.total_amount",
    "费用明细合计是多少？": "expense_details.total_amount",
    "个人支付是多少？": "invoice.personal_payment",
}
RULE_QUESTION = "门诊缺少费用明细怎么办？"


def _mock_chat(*, messages, tools=None, **_):
    """模拟工具选择和条款编号选择，金额和引用均取自实际工具结果。"""
    if tools:
        question = messages[1]["content"]
        if question == RULE_QUESTION:
            name, args = "search_rules", {"query": question}
        else:
            name, args = "get_field_evidence", {"field_path": FIELDS[question]}
        message = ChatCompletionMessage(role="assistant", tool_calls=[{
            "id": "demo_call", "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
        }])
    else:
        result = json.loads(messages[-1]["content"])
        message = ChatCompletionMessage(role="assistant", content=result[0]["rule_id"])
    reason = "tool_calls" if tools else "stop"
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason=reason)])


def main(argv: list[str] | None = None) -> None:
    # 只读取演示输入，不把评测标签提供给预审或问答模块。
    lines = DATASET.read_text(encoding="utf-8").splitlines()
    rows = (json.loads(line) for line in lines if line.strip())
    inputs = {row["case_id"]: row["input"] for row in rows}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case", nargs="+", metavar="ID", choices=inputs, default=["claim-003"],
        help="按顺序演示指定案例，如 claim-001 claim-002。默认为 claim-003。",
    )
    parser.add_argument(
        "--question", nargs="+", metavar="TEXT", choices=[*FIELDS, RULE_QUESTION],
        default=["发票总额是多少？", "费用明细合计是多少？"],
        help="可选问题为 %(choices)s",
    )
    args = parser.parse_args(argv)

    retriever = RuleRetriever(json.loads(RULES.read_text(encoding="utf-8")), "bigram")
    print("模拟门诊材料预审 | 离线 Mock | 预设提问")
    for case_id in args.case:
        data = inputs[case_id]
        docs = [SourceDocument.model_validate(d) for d in data["documents"]]
        result, tools = review_with_tools(
            data["application_id"], docs, _MockExtractor(docs), retriever
        )
        print(f"\n{case_id}  申请 {result.application_id}  {result.status.value}")
        for issue in result.issues:
            print(f"[{issue.rule_id} / {issue.code.value}] {issue.description}")
        print(f"下一步  {result.message}")
        chat = Mock(model="offline")
        chat.client.with_options.return_value.chat.completions.create.side_effect = _mock_chat
        for question in args.question:
            reply = run_claim_query(question, chat, tools)
            print(f"\n审核员  {question}")
            print(f"助手    {reply['answer']}")
            if reply["error"]:
                print(f"原因    {reply['error']}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    main()
