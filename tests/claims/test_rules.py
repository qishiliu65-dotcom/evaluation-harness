from decimal import Decimal

import pytest
from pydantic import ValidationError

from eval_harness.claims.amounts import parse_amount
from eval_harness.claims.models import AmountIssue, IssueCode
from eval_harness.claims.rules import check_amounts, check_missing_documents


@pytest.mark.parametrize(
    ("submitted", "expected"),
    [
        pytest.param(
            ["visit_record", "invoice", "expense_details"], [], id="complete"
        ),
        pytest.param(
            ["visit_record", "invoice"], ["expense_details"], id="missing-details"
        ),
        pytest.param(
            ["invoice"], ["visit_record", "expense_details"], id="missing-two"
        ),
        pytest.param(
            [], ["visit_record", "invoice", "expense_details"], id="empty"
        ),
        pytest.param(
            ["expense_details", "invoice", "visit_record"], [], id="reordered"
        ),
        pytest.param(
            ["visit_record", "invoice", "invoice"],
            ["expense_details"],
            id="duplicate",
        ),
        pytest.param(
            ["visit_record", "invoice", "prescription"],
            ["expense_details"],
            id="extra",
        ),
    ],
)
def test_check_missing_documents(submitted, expected):
    assert check_missing_documents(submitted) == expected


@pytest.mark.parametrize(
    ("invoice", "details"),
    [("680.00", "680.00"), ("680 元", "680.00"), ("0.00", "0.00")],
)
def test_equal_totals_have_no_amount_issues(invoice, details):
    assert check_amounts(parse_amount(invoice), parse_amount(details)) == []


@pytest.mark.parametrize(
    ("invoice", "details", "expected"),
    [
        ("680.00", "620.00", "60.00"),
        ("620.00", "680.00", "60.00"),
        ("0", "0.01", "0.01"),
        ("10000000000000000000000000000.00", "0.01", "9999999999999999999999999999.99"),
    ],
)
def test_mismatch_has_both_fields_and_exact_difference(invoice, details, expected):
    issues = check_amounts(parse_amount(invoice), parse_amount(details))
    assert len(issues) == 1
    assert issues[0].code == IssueCode.AMOUNT_MISMATCH
    assert issues[0].fields == ("invoice.total_amount", "expense_details.total_amount")
    assert issues[0].difference == Decimal(expected)


@pytest.mark.parametrize(
    ("raw", "code"),
    [
        ("6□0 元", IssueCode.UNREADABLE_AMOUNT),
        (None, IssueCode.MISSING_AMOUNT),
        ("abc", IssueCode.INVALID_AMOUNT),
    ],
)
@pytest.mark.parametrize(
    "field", ["invoice.total_amount", "expense_details.total_amount"]
)
def test_unusable_amount_identifies_the_field_and_skips_math(raw, code, field):
    valid = parse_amount("680.00")
    invalid = parse_amount(raw)
    if field == "invoice.total_amount":
        issues = check_amounts(invalid, valid)
    else:
        issues = check_amounts(valid, invalid)
    assert len(issues) == 1
    assert issues[0].code == code
    assert issues[0].fields == (field,)
    assert issues[0].difference is None


@pytest.mark.parametrize(
    ("invoice", "details", "invoice_code", "details_code"),
    [
        ("6□0", "abc", IssueCode.UNREADABLE_AMOUNT, IssueCode.INVALID_AMOUNT),
        (None, None, IssueCode.MISSING_AMOUNT, IssueCode.MISSING_AMOUNT),
    ],
)
def test_both_field_errors_are_preserved(invoice, details, invoice_code, details_code):
    issues = check_amounts(parse_amount(invoice), parse_amount(details))
    assert [(item.code, item.fields, item.difference) for item in issues] == [
        (invoice_code, ("invoice.total_amount",), None),
        (details_code, ("expense_details.total_amount",), None),
    ]


@pytest.mark.parametrize(
    ("code", "fields", "difference"),
    [
        (IssueCode.MISSING_DOCUMENT, ("invoice.total_amount",), None),
        (IssueCode.INVALID_AMOUNT, ("invoice.total_amount",), Decimal("1")),
        (IssueCode.AMOUNT_MISMATCH, ("invoice.total_amount",) * 2, Decimal("60")),
        (
            IssueCode.AMOUNT_MISMATCH,
            ("invoice.total_amount", "expense_details.total_amount"),
            None,
        ),
        (
            IssueCode.AMOUNT_MISMATCH,
            ("invoice.total_amount", "expense_details.total_amount"),
            Decimal("0"),
        ),
        (IssueCode.MISSING_AMOUNT, ("invoice.personal_payment",), None),
    ],
)
def test_amount_issue_rejects_inconsistent_data(code, fields, difference):
    with pytest.raises(ValidationError):
        AmountIssue(code=code, fields=fields, difference=difference)
