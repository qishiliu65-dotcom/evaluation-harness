import pytest
from pydantic import ValidationError

from eval_harness.claims.models import (
    ClaimApplication,
    ExpenseDetails,
    Invoice,
    VisitRecord,
)
from eval_harness.claims.rules import check_missing_documents


def test_application_without_documents():
    application = ClaimApplication(application_id="M-017")
    assert application.submitted_documents() == []


def test_missing_details_then_resubmission():
    application = ClaimApplication(
        application_id="M-017",
        visit_record=VisitRecord(visit_id="M-017", visit_type="outpatient"),
        invoice=Invoice(
            visit_id="M-017",
            total_amount="680.00",
            insurance_payment="60.00",
            personal_payment="620.00",
        ),
    )
    assert application.expense_details is None
    assert application.submitted_documents() == ["visit_record", "invoice"]
    missing = check_missing_documents(application.submitted_documents())
    assert missing == ["expense_details"]

    application.expense_details = ExpenseDetails(
        visit_id="M-017", total_amount="680.00"
    )
    assert application.application_id == "M-017"
    assert check_missing_documents(application.submitted_documents()) == []


def test_invalid_resubmission_does_not_add_document():
    application = ClaimApplication(application_id="M-017")
    with pytest.raises(ValidationError):
        application.expense_details = "680.00"
    assert application.submitted_documents() == []


@pytest.mark.parametrize("amount", [None, "6□0 元", "0.00", "620.00"])
def test_submitted_details_preserve_raw_amount(amount):
    application = ClaimApplication.model_validate(
        {
            "application_id": "M-017",
            "expense_details": {"visit_id": "M-017", "total_amount": amount},
        }
    )
    assert isinstance(application.expense_details, ExpenseDetails)
    assert application.expense_details.total_amount == amount
    assert application.submitted_documents() == ["expense_details"]


def test_invoice_without_amount_is_still_submitted():
    application = ClaimApplication(
        application_id="M-017", invoice=Invoice(visit_id="M-017")
    )
    assert application.invoice.total_amount is None
    assert application.submitted_documents() == ["invoice"]


@pytest.mark.parametrize(
    ("data", "location"),
    [
        ({}, ("application_id",)),
        ({"application_id": "M-017", "inovice": {}}, ("inovice",)),
        ({"application_id": "M-017", "invoice": {}}, ("invoice", "visit_id")),
        (
            {
                "application_id": "M-017",
                "invoice": {"visit_id": "M-017", "total_amount": 680},
            },
            ("invoice", "total_amount"),
        ),
    ],
)
def test_invalid_application_reports_field(data, location):
    with pytest.raises(ValidationError) as error:
        ClaimApplication.model_validate(data)
    assert error.value.errors()[0]["loc"] == location
