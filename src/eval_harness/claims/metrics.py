"""模拟预审的独立评分。只读取人工标签、输入材料和实际输出，不调用预审规则。"""

import re
from collections import Counter
from decimal import Decimal

from .models import ReviewResult, ReviewStatus


def _reference(item: dict) -> tuple:
    if "submitted_documents" in item:
        return ("submission", *sorted(item["submitted_documents"]))
    if "line_number" in item:
        return ("line", item["document_id"], item["line_number"], item["raw_text"])
    # 字段快照和处理失败记录都不能替代原文。
    return ("unverified",)


def _evidence_error(documents: list[dict], expected: list[dict], actual: list[dict]) -> str | None:
    sources = {
        ("line", doc["document_id"], number, line)
        for doc in documents
        for number, line in enumerate(doc["text"].splitlines(), start=1)
    }
    sources.add(("submission", *sorted({doc["document_type"] for doc in documents})))

    def signatures(issues):
        # 证据绑定到对应问题，忽略顺序，保留重复次数。
        return Counter(
            (i["rule_id"], i["code"], tuple(sorted(map(_reference, i["evidence"]))))
            for i in issues
        )

    def located(signatures):
        return bool(signatures) and all(
            refs and sources.issuperset(refs) for _, _, refs in signatures
        )

    gold, observed = signatures(expected), signatures(actual)
    if not located(gold):
        raise ValueError("Expected evidence cannot be located in the input")
    if not located(observed):
        return "evidence_not_found"
    if observed != gold:
        return "evidence_mismatch"
    return None


def _differences(issues: list[dict]) -> list[Decimal]:
    # 当前 ReviewIssue 只在描述中输出差额。限定“相差…元”，避免把其他金额当作差额。
    return sorted(
        Decimal(value)
        for issue in issues if issue["code"] == "AMOUNT_MISMATCH"
        for value in re.findall(r"相差\s*([0-9]+(?:\.[0-9]+)?)\s*元", issue["description"])
    )


def score_case(case: dict, actual: ReviewResult | None) -> dict:
    """按案例评分。仅当基础设施故障导致没有任何返回时传入 None。"""
    data, gold = case["input"], case["expected"]
    expected_status = ReviewStatus(gold["status"]).value
    expected = gold["issues"]
    issues = actual.model_dump(mode="json")["issues"] if actual else []
    status = actual.status.value if actual else None
    errors = []
    if actual is None or any(
        ref.get("reason") in {"timeout", "connection_error", "api_error"}
        for issue in issues for ref in issue["evidence"]
    ):
        errors.append("infrastructure_failure")
    if actual and actual.application_id != data["application_id"]:
        errors.append("application_id")
    if status != expected_status:
        errors.append("status")
    if actual and sorted(actual.missing_documents) != sorted(gold["missing_documents"]):
        errors.append("missing_documents")

    def issue_counts(items):
        return Counter((i["rule_id"], i["code"]) for i in items)

    if issue_counts(issues) != issue_counts(expected):
        errors.append("issues")
    differences = sorted(
        Decimal(i["difference"]) for i in expected if i["code"] == "AMOUNT_MISMATCH"
    )
    if _differences(issues) != differences:
        errors.append("difference")

    evidence_passed = None
    if expected:
        error = _evidence_error(data["documents"], expected, issues)
        if error:
            errors.append(error)
        evidence_passed = error is None and "application_id" not in errors

    return {
        "case_id": case["case_id"],
        "expected_status": expected_status,
        "actual_status": status,
        "task_success": not errors,
        "evidence_passed": evidence_passed,
        "errors": errors,
    }


def _rate(numerator: int, denominator: int) -> dict:
    return {
        "numerator": numerator,
        "denominator": denominator,
        "rate": numerator / denominator if denominator else None,
    }


def summarize_scores(scores: list[dict]) -> dict:
    """分母按标准答案确定。无适用案例时比率为 None。"""
    ready = ReviewStatus.READY.value
    blocked = [s for s in scores if s["expected_status"] != ready]
    evidence = [s for s in scores if s["evidence_passed"] is not None]
    return {
        "task_success": _rate(sum(s["task_success"] for s in scores), len(scores)),
        "false_ready": _rate(sum(s["actual_status"] == ready for s in blocked), len(blocked)),
        "evidence_verification": _rate(sum(s["evidence_passed"] for s in evidence), len(evidence)),
        "false_block_count": sum(
            s["expected_status"] == ready and s["actual_status"] not in (ready, None)
            for s in scores
        ),
        "infrastructure_failures": sum("infrastructure_failure" in s["errors"] for s in scores),
    }
