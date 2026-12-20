import json
from pathlib import Path

import pytest

from eval_harness.claims.metrics import score_case, summarize_scores
from eval_harness.claims.models import ReviewResult


@pytest.fixture
def cases():
    path = Path("data/claims/review_dev_v0.1.jsonl")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def review(status, issues=(), missing=()):
    return ReviewResult(
        application_id="M-017", status=status, issues=list(issues),
        missing_documents=list(missing), message="模拟预审结果",
    )


@pytest.fixture
def results():
    # 独立构造待评分输出，不从标准答案复制。故意调换清单和引用的顺序。
    missing = review("NEED_DOCUMENTS", [{
        "code": "MISSING_DOCUMENT", "rule_id": "R1", "description": "请补交费用明细",
        "evidence": [{"submitted_documents": ["invoice", "visit_record"]}],
    }], ["expense_details"])
    mismatch = review("MANUAL_REVIEW", [{
        "code": "AMOUNT_MISMATCH", "rule_id": "R2", "description": "两笔金额相差 60 元。",
        "evidence": [
            {"document_id": "C", "line_number": 2, "raw_text": "费用合计 620.00 元"},
            {"document_id": "B", "line_number": 2, "raw_text": "费用总额 680.00 元"},
        ],
    }])
    unreadable = review("MANUAL_REVIEW", [{
        "code": "UNREADABLE_AMOUNT", "rule_id": "R3", "description": "明细金额无法辨认",
        "evidence": [{"document_id": "C", "line_number": 2, "raw_text": "费用合计 6□0 元"}],
    }])
    return [missing, review("READY"), mismatch, unreadable]


def test_all_four_correct_and_ready_has_no_evidence_requirement(cases, results):
    scores = [score_case(c, r) for c, r in zip(cases, results, strict=True)]
    assert all(not s["errors"] for s in scores)
    assert scores[1]["evidence_passed"] is None
    assert summarize_scores(scores) == {
        "task_success": {"numerator": 4, "denominator": 4, "rate": 1},
        "false_ready": {"numerator": 0, "denominator": 3, "rate": 0},
        "evidence_verification": {"numerator": 3, "denominator": 3, "rate": 1},
        "false_block_count": 0, "infrastructure_failures": 0,
    }


def test_always_manual_cannot_win_by_avoiding_false_ready(cases, results):
    scores = [score_case(case, results[2]) for case in cases]
    summary = summarize_scores(scores)
    assert summary["false_ready"]["rate"] == 0
    assert summary["false_block_count"] == 1
    assert summary["task_success"]["rate"] == 1 / 4
    assert "status" not in scores[3]["errors"] and "issues" in scores[3]["errors"]


def test_false_ready_uses_only_non_ready_gold_cases(cases, results):
    results[3] = review("READY")
    summary = summarize_scores([score_case(c, r) for c, r in zip(cases, results, strict=True)])
    assert summary["false_ready"]["rate"] == 1 / 3
    assert summary["task_success"]["rate"] == 3 / 4
    assert summary["evidence_verification"]["rate"] == 2 / 3


@pytest.mark.parametrize(("line", "text", "reason"), [
    (4, "个人支付 620.00 元", "evidence_mismatch"),
    (2, "费用总额 620.00 元", "evidence_not_found"),
    (10, "费用总额 680.00 元", "evidence_not_found"),
])
def test_wrong_field_vs_unlocatable_quote(cases, results, line, text, reason):
    invoice = results[2].issues[0].evidence[1]
    invoice.line_number, invoice.raw_text = line, text
    score = score_case(cases[2], results[2])
    assert score["errors"] == [reason]
    assert not score["task_success"] and not score["evidence_passed"]


def test_missing_document_uses_the_real_submission_list(cases, results):
    results[0].issues[0].evidence[0].submitted_documents = ["invoice"]
    assert score_case(cases[0], results[0])["errors"] == ["evidence_not_found"]


def test_correct_quotes_but_wrong_difference(cases, results):
    results[2].issues[0].description = "相差 160.00 元。"
    score = score_case(cases[2], results[2])
    assert score["errors"] == ["difference"] and not score["task_success"]
    assert score["evidence_passed"]


def test_rule_id_and_repeated_evidence_matter(cases, results):
    issue = results[3].issues[0]
    issue.rule_id = "R2"
    assert "issues" in score_case(cases[3], results[3])["errors"]
    issue.rule_id = "R3"
    issue.evidence *= 2
    assert score_case(cases[3], results[3])["errors"] == ["evidence_mismatch"]


def test_incorrect_application_and_missing_list(cases, results):
    results[0].application_id = "M-018"
    results[0].missing_documents = ["invoice"]
    score = score_case(cases[0], results[0])
    assert score["errors"] == ["application_id", "missing_documents"]
    assert not score["evidence_passed"]


def test_invalid_label_is_a_dataset_error(cases, results):
    cases[2]["expected"]["issues"][0]["evidence"][0]["line_number"] = 99
    with pytest.raises(ValueError, match="Expected evidence"):
        score_case(cases[2], results[2])


def test_infrastructure_failure_with_or_without_a_result_stays_in_denominator(cases):
    timeout = review("MANUAL_REVIEW", [{
        "code": "EXTRACTION_FAILED", "rule_id": "EXTRACTION", "description": "抽取超时",
        "evidence": [{"document_id": "C", "document_type": "expense_details", "reason": "timeout"}],
    }])
    scores = [score_case(cases[1], None), score_case(cases[3], timeout)]
    summary = summarize_scores(scores)
    assert summary["infrastructure_failures"] == 2
    assert summary["task_success"] == {"numerator": 0, "denominator": 2, "rate": 0}
    assert summary["false_block_count"] == 0
    assert summary["evidence_verification"]["rate"] == 0


def test_zero_denominators_are_not_zero_rates(cases, results):
    summary = summarize_scores([score_case(cases[1], results[1])])
    assert summary["false_ready"]["rate"] is None
    assert summary["evidence_verification"]["rate"] is None
    assert summarize_scores([])["task_success"]["rate"] is None
