import pytest
from pydantic import ValidationError

from eval_harness.claims.models import (
    Evidence,
    IssueCode,
    ReviewIssue,
    ReviewResult,
    ReviewStatus,
    SubmissionEvidence,
)


def missing_issue(submitted):
    return ReviewIssue(
        code=IssueCode.MISSING_DOCUMENT,
        rule_id="R1",
        description="门诊材料不齐全",
        evidence=[SubmissionEvidence(submitted_documents=submitted)],
    )


def mismatch_issue():
    return ReviewIssue(
        code=IssueCode.AMOUNT_MISMATCH,
        rule_id="R2",
        description="发票费用总额与费用明细合计相差60.00元",
        evidence=[
            Evidence(document_id="B", line_number=2, raw_text="费用总额 680.00 元"),
            Evidence(document_id="C", line_number=2, raw_text="费用合计 620.00 元"),
        ],
    )


def test_ready_has_independent_empty_lists():
    data = dict(application_id="M-017", status="READY", message="可进入下一审核环节")
    first = ReviewResult(**data)
    second = ReviewResult(**data)
    assert first.status == ReviewStatus.READY
    assert first.issues == first.missing_documents == []
    assert first.issues is not second.issues
    assert first.missing_documents is not second.missing_documents


@pytest.mark.parametrize(
    ("submitted", "missing"),
    [
        (["visit_record", "invoice"], ["expense_details"]),
        ([], ["visit_record", "invoice", "expense_details"]),
    ],
)
def test_missing_documents_use_submission_list(submitted, missing):
    result = ReviewResult(
        application_id="M-017",
        status=ReviewStatus.NEED_DOCUMENTS,
        missing_documents=missing,
        issues=[missing_issue(submitted)],
        message="请补交缺少的材料",
    )
    payload = result.model_dump(mode="json")
    assert payload["issues"][0]["evidence"] == [{"submitted_documents": submitted}]
    assert ReviewResult.model_validate_json(result.model_dump_json()) == result


def test_manual_review_preserves_both_sources_in_json():
    result = ReviewResult(
        application_id="M-017",
        status=ReviewStatus.MANUAL_REVIEW,
        issues=[mismatch_issue()],
        message="请人工核对发票与费用明细",
    )
    payload = result.model_dump(mode="json")
    assert payload["issues"][0]["evidence"] == [
        {"document_id": "B", "line_number": 2, "raw_text": "费用总额 680.00 元"},
        {"document_id": "C", "line_number": 2, "raw_text": "费用合计 620.00 元"},
    ]
    assert ReviewResult.model_validate_json(result.model_dump_json()) == result


def test_unreadable_amount_keeps_exact_text():
    result = ReviewResult(
        application_id="M-017",
        status="MANUAL_REVIEW",
        issues=[
            {
                "code": "UNREADABLE_AMOUNT",
                "rule_id": "R3",
                "description": "费用合计无法辨认",
                "evidence": [
                    {"document_id": "C", "line_number": 2, "raw_text": " 费用合计 6□0 元 "}
                ],
            }
        ],
        message="请人工辨认明细金额",
    )
    assert result.missing_documents == []
    assert result.issues[0].evidence[0].raw_text == " 费用合计 6□0 元 "


@pytest.mark.parametrize(
    ("status", "missing", "issues", "error"),
    [
        ("READY", ["invoice"], [], "READY"),
        ("READY", [], [mismatch_issue()], "READY"),
        ("NEED_DOCUMENTS", [], [], "NEED_DOCUMENTS"),
        ("MANUAL_REVIEW", [], [], "MANUAL_REVIEW"),
        ("NEED_DOCUMENTS", ["invoice"], [], "must agree"),
        ("MANUAL_REVIEW", [], [missing_issue([])], "must agree"),
        ("NEED_DOCUMENTS", ["invoice"], [missing_issue(["invoice"])], "both submitted"),
    ],
)
def test_rejects_contradictory_result(status, missing, issues, error):
    with pytest.raises(ValidationError, match=error):
        ReviewResult(
            application_id="M-017",
            status=status,
            missing_documents=missing,
            issues=issues,
            message="待处理",
        )


@pytest.mark.parametrize("line", [0, -1, 1.5, True, "2"])
def test_line_number_must_be_positive_integer(line):
    with pytest.raises(ValidationError):
        Evidence(document_id="B", line_number=line, raw_text="费用总额 680.00 元")


@pytest.mark.parametrize(
    ("code", "evidence"),
    [
        ("MISSING_DOCUMENT", mismatch_issue().evidence),
        ("AMOUNT_MISMATCH", [SubmissionEvidence(submitted_documents=[])]),
        ("UNREADABLE_AMOUNT", []),
        ("UNKNOWN_CODE", mismatch_issue().evidence),
    ],
)
def test_rejects_invalid_issue_or_evidence(code, evidence):
    with pytest.raises(ValidationError):
        ReviewIssue(code=code, rule_id="R1", description="待核对", evidence=evidence)


@pytest.mark.parametrize("field", ["document_id", "raw_text"])
def test_cannot_use_blank_evidence(field):
    data = {"document_id": "C", "line_number": 2, "raw_text": "费用合计 620.00 元"}
    data[field] = "  "
    with pytest.raises(ValidationError):
        Evidence.model_validate(data)


@pytest.mark.parametrize("field", ["status", "application_id", "message", "typo"])
def test_rejects_unknown_status_blank_fields_and_extra_keys(field):
    data = {"application_id": "M-017", "status": "READY", "message": "可进入下一环节"}
    data[field] = "APPROVED" if field == "status" else " "
    with pytest.raises(ValidationError):
        ReviewResult.model_validate(data)
