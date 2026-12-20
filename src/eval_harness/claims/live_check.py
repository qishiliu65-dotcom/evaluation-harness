"""单次付费验证。仅运行 M-017 的金额冲突案例和两次证据查询。"""

import argparse
import json
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from openai import DefaultHttpxClient

from ..agent_errors import AgentAPIError
from ..systems import LLMSystem
from .demo import DATASET, RULES
from .extraction import SourceDocument
from .metrics import score_case
from .rule_retrieval import RuleRetriever
from .text_pipeline import review_with_tools
from .tool_answer import run_claim_query


MAX_REQUESTS = 10
DATA_SHA256 = "ee0ad768134f7b7b4dfe95241719142455f6e159f2c5baa0d67a180743201885"
QUESTIONS = [
    ("发票总额是多少？", "invoice.total_amount", "B"),
    ("费用明细合计是多少？", "expense_details.total_amount", "C"),
]


class _Meter:
    """在发送前计数，超时和重试也占预算。只保留统计信息。"""

    def __init__(self):
        self.calls = []

    def before_send(self, request):
        if len(self.calls) >= MAX_REQUESTS:
            raise RuntimeError("Request limit reached")
        body = json.loads(request.content)
        stage = "extraction"
        if body.get("tools"):
            stage = "tool_selection"
        elif body["messages"][-1]["role"] == "tool":
            stage = "final_response"
        self.calls.append({"stage": stage, "http_status": None, "usage": None})

    def after_response(self, response):
        call = self.calls[-1]
        call["http_status"] = response.status_code
        if response.is_success:
            response.read()
            usage = response.json().get("usage")
            if usage:
                call["usage"] = {k: usage.get(k) for k in (
                    "prompt_tokens", "completion_tokens", "total_tokens"
                )}


def _check_queries(llm, tools, expected):
    answers = []
    for question, path, doc_id in QUESTIONS:
        before = len(tools.records)
        try:
            reply = run_claim_query(question, llm, tools)
        except AgentAPIError as exc:
            reply = {"status": "api_error", "error": exc.stage}
        call = tools.records[-1] if len(tools.records) > before else {}
        selected = call.get("tool_name") == "get_field_evidence" and call.get("field_path") == path
        evidence = reply.get("evidence") or {}
        target = next(item for item in expected if item["document_id"] == doc_id)
        passed = (
            selected and reply["status"] == "answered" and evidence.get("field_path") == path
            and all(evidence.get(key) == value for key, value in target.items())
        )
        answers.append({
            "question": question, "expected_field": path, "tool_correct": selected, "passed": passed,
            "tool_record": call, "reply": reply,
        })
    return answers


def run_check(model: str) -> dict:
    """运行一次真实请求验证，超时及缺少用量记录时不估算总 Token 数。"""
    content = DATASET.read_bytes()
    if sha256(content).hexdigest() != DATA_SHA256:
        raise ValueError("Unexpected dataset version")
    rows = (json.loads(line) for line in content.decode("utf-8").splitlines())
    case = next(row for row in rows if row["case_id"] == "claim-003")
    data = case["input"]
    docs = [SourceDocument.model_validate(doc) for doc in data["documents"]]
    retriever = RuleRetriever(json.loads(RULES.read_text(encoding="utf-8")), "bigram")
    meter = _Meter()
    hooks = {"request": [meter.before_send], "response": [meter.after_response]}
    llm = LLMSystem(model)
    with llm.client as original, DefaultHttpxClient(event_hooks=hooks, follow_redirects=False) as http:
        llm.client = original.with_options(http_client=http, max_retries=0)
        started = perf_counter()
        review, tools = review_with_tools(data["application_id"], docs, llm, retriever)
        score = score_case(case, review)
        answers = _check_queries(llm, tools, case["expected"]["issues"][0]["evidence"])
        elapsed = perf_counter() - started

    tokens = [(c["usage"] or {}).get("total_tokens") for c in meter.calls]
    return {
        "model": model, "dataset_sha256": DATA_SHA256, "case_id": case["case_id"],
        "review": review.model_dump(mode="json"), "score": score, "queries": answers,
        "passed": score["task_success"] and all(q["passed"] for q in answers),
        "elapsed_seconds": round(elapsed, 3), "request_count": len(meter.calls),
        "total_tokens": sum(tokens) if tokens and None not in tokens else None,
        "requests": meter.calls,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-paid-api", action="store_true", required=True,
                        help=f"允许本次调用，正常 5 次，含重试最多 {MAX_REQUESTS} 次")
    parser.add_argument("--model", default="qwen3.8-max", help="默认沿用仓库历史模型 %(default)s")
    parser.add_argument("--output", type=Path, help="新报告路径，默认保存在 results/claims")
    args = parser.parse_args(argv)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output = args.output or Path(f"results/claims/live_{stamp}.json")
    if output.exists():
        parser.error("Output already exists")
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        report = run_check(args.model)
    except ValueError as exc:
        parser.error(str(exc))
    with output.open("x", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2, allow_nan=False)
    queries = report["queries"]
    print(f"Review: {report['score']['task_success']} | Queries: {sum(q['passed'] for q in queries)}/{len(queries)}")
    print(f"Requests: {report['request_count']} | Tokens: {report['total_tokens']} | "
          f"Seconds: {report['elapsed_seconds']}")
    print(f"Report: {output}")


if __name__ == "__main__":
    main()
