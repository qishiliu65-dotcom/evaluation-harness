import pytest

from eval_harness.claims.models import (
    ClaimApplication,
    ExpenseDetails,
    Invoice,
    IssueCode,
    ReviewResult,
    ReviewStatus,
    VisitRecord,
)
from eval_harness.claims.pipeline import review_claim


@pytest.fixture
def claim():
    return ClaimApplication(
        application_id="M-017",
        visit_record=VisitRecord(visit_id="M-017", visit_type="outpatient"),
        invoice=Invoice(
            visit_id="M-017",
            total_amount="680.00",
            insurance_payment="60.00",
            personal_payment="620.00",
        ),
        expense_details=ExpenseDetails(visit_id="M-017", total_amount="680.00"),
    )


def test_m017_resubmission_rechecks_the_same_application(claim):
    claim.expense_details = None
    first = review_claim(claim)
    assert first.status == ReviewStatus.NEED_DOCUMENTS
    assert first.missing_documents == ["expense_details"]
    assert first.message == "请补交费用明细。"
    assert [issue.code for issue in first.issues] == [IssueCode.MISSING_DOCUMENT]
    assert first.issues[0].rule_id == "R1"
    assert first.issues[0].evidence[0].submitted_documents == ["visit_record", "invoice"]

    claim.expense_details = ExpenseDetails(visit_id="M-017", total_amount="680.00")
    second = review_claim(claim)
    assert first.application_id == second.application_id == "M-017"
    assert second.status == ReviewStatus.READY
    assert second.issues == second.missing_documents == []
    assert first.missing_documents == ["expense_details"]


def test_m017_personal_payment_does_not_replace_invoice_total(claim):
    claim.expense_details.total_amount = "620.00"
    result = review_claim(claim)
    assert result.status == ReviewStatus.MANUAL_REVIEW
    issue, = result.issues
    assert issue.code == IssueCode.AMOUNT_MISMATCH
    assert issue.rule_id == "R2"
    assert "60.00 元" in issue.description
    assert [(e.document_id, e.field_name, e.raw_text) for e in issue.evidence] == [
        ("B", "total_amount", "680.00"),
        ("C", "total_amount", "620.00"),
    ]
    assert ReviewResult.model_validate_json(result.model_dump_json()) == result


@pytest.mark.parametrize(
    ("raw", "code"),
    [
        (" 6□0 元 ", IssueCode.UNREADABLE_AMOUNT),
        (None, IssueCode.MISSING_AMOUNT),
        ("abc", IssueCode.INVALID_AMOUNT),
    ],
)
def test_submitted_details_with_unusable_amount(claim, raw, code):
    claim.expense_details.total_amount = raw
    result = review_claim(claim)
    assert result.status == ReviewStatus.MANUAL_REVIEW
    assert result.missing_documents == []
    issue, = result.issues
    assert (issue.code, issue.rule_id) == (code, "R3")
    assert issue.evidence[0].document_id == "C"
    assert issue.evidence[0].raw_text == raw


def test_manual_review_keeps_missing_document_and_rechecks_after_resubmission(claim):
    claim.invoice.total_amount = "6□0 元"
    claim.expense_details = None
    result = review_claim(claim)
    assert result.status == ReviewStatus.MANUAL_REVIEW
    assert result.missing_documents == ["expense_details"]
    assert "补交费用明细" in result.message
    assert [issue.code for issue in result.issues] == [
        IssueCode.MISSING_DOCUMENT, IssueCode.UNREADABLE_AMOUNT
    ]
    assert result.issues[1].evidence[0].raw_text == "6□0 元"

    claim.expense_details = ExpenseDetails(visit_id="M-017", total_amount="680")
    after = review_claim(claim)
    assert after.status == ReviewStatus.MANUAL_REVIEW
    assert after.missing_documents == []
    assert [issue.code for issue in after.issues] == [IssueCode.UNREADABLE_AMOUNT]

    claim.invoice.total_amount = "680.00"
    final = review_claim(claim)
    assert final.application_id == after.application_id == result.application_id
    assert final.status == ReviewStatus.READY
    assert final.issues == []


def test_missing_record_does_not_hide_invoice_and_details_mismatch(claim):
    claim.visit_record = None
    claim.expense_details.total_amount = "620"
    result = review_claim(claim)
    assert result.status == ReviewStatus.MANUAL_REVIEW
    assert result.missing_documents == ["visit_record"]
    assert [item.code for item in result.issues] == [
        IssueCode.MISSING_DOCUMENT, IssueCode.AMOUNT_MISMATCH
    ]


def test_empty_application_only_reports_missing_documents():
    result = review_claim(ClaimApplication(application_id="M-017"))
    assert result.status == ReviewStatus.NEED_DOCUMENTS
    assert result.missing_documents == ["visit_record", "invoice", "expense_details"]
    assert [issue.code for issue in result.issues] == [IssueCode.MISSING_DOCUMENT]
    assert result.issues[0].evidence[0].submitted_documents == []


@pytest.mark.parametrize("name", ["visit_record", "invoice", "expense_details"])
def test_any_missing_document_blocks_ready(claim, name):
    setattr(claim, name, None)
    result = review_claim(claim)
    assert result.status == ReviewStatus.NEED_DOCUMENTS
    assert result.missing_documents == [name]


def test_different_visits_must_not_be_compared(claim):
    claim.expense_details.visit_id = "M-018"
    claim.expense_details.total_amount = "620.00"
    result = review_claim(claim)
    assert result.status == ReviewStatus.MANUAL_REVIEW
    issue, = result.issues
    assert (issue.rule_id, issue.code) == ("R4", IssueCode.VISIT_ID_MISMATCH)
    assert [(e.document_id, e.raw_text) for e in issue.evidence] == [
        ("A", "M-017"), ("B", "M-017"), ("C", "M-018")
    ]


def test_visit_and_amount_errors_can_coexist(claim):
    claim.visit_record.visit_id = "M-018"
    claim.invoice.total_amount = "6□0"
    claim.expense_details.total_amount = "abc"
    result = review_claim(claim)
    assert result.status == ReviewStatus.MANUAL_REVIEW
    assert [item.code for item in result.issues] == [
        IssueCode.VISIT_ID_MISMATCH, IssueCode.UNREADABLE_AMOUNT, IssueCode.INVALID_AMOUNT
    ]


def test_blank_visit_id_blocks_ready(claim):
    claim.invoice.visit_id = " "
    result = review_claim(claim)
    assert result.status == ReviewStatus.MANUAL_REVIEW
    assert result.issues[0].code == IssueCode.MISSING_VISIT_ID
    assert result.issues[0].evidence[0].document_id == "B"


def test_application_id_is_independent_of_visit_ids(claim):
    claim.application_id = "APP-123"
    claim.visit_record.visit_type = "门诊"
    before = claim.model_dump()
    result = review_claim(claim)
    assert result.application_id == "APP-123"
    assert result.status == ReviewStatus.READY
    assert claim.model_dump() == before


def test_out_of_scope_visit_cannot_pass_outpatient_review(claim):
    claim.visit_record.visit_type = "住院"
    result = review_claim(claim)
    assert result.status == ReviewStatus.MANUAL_REVIEW
    assert result.issues[0].code == IssueCode.UNSUPPORTED_VISIT_TYPE
