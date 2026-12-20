from decimal import Decimal

import pytest
from pydantic import ValidationError

from eval_harness.claims.amounts import parse_amount
from eval_harness.claims.models import AmountField, AmountStatus, ExpenseDetails, Invoice


@pytest.mark.parametrize(
    ("raw_text", "expected"),
    [
        ("680.00", Decimal("680.00")),
        ("680", Decimal("680")),
        ("680.5", Decimal("680.5")),
        ("680元", Decimal("680")),
        ("680.00 元", Decimal("680.00")),
        (" 680.00 ", Decimal("680.00")),
        ("0.00", Decimal("0.00")),
        ("0.10", Decimal("0.10")),
    ],
)
def test_valid_amount_preserves_text_and_precision(raw_text, expected):
    amount = parse_amount(raw_text)
    assert amount.raw_text == raw_text
    assert amount.status == AmountStatus.VALID
    assert isinstance(amount.value, Decimal)
    assert amount.value.as_tuple() == expected.as_tuple()


@pytest.mark.parametrize(
    ("raw_text", "expected_status"),
    [
        (None, AmountStatus.MISSING),
        ("", AmountStatus.MISSING),
        ("   ", AmountStatus.MISSING),
        ("6□0 元", AmountStatus.UNREADABLE),
        ("abc", AmountStatus.INVALID),
        ("-100", AmountStatus.INVALID),
        ("680.123", AmountStatus.INVALID),
        ("680.000", AmountStatus.INVALID),
        ("NaN", AmountStatus.INVALID),
        ("Infinity", AmountStatus.INVALID),
        ("1e3", AmountStatus.INVALID),
        ("1,000.00", AmountStatus.INVALID),
        ("陆佰捌拾元", AmountStatus.INVALID),
        ("680元元", AmountStatus.INVALID),
        ("680 620", AmountStatus.INVALID),
    ],
)
def test_unusable_amount_has_no_numeric_value(raw_text, expected_status):
    amount = parse_amount(raw_text)
    assert amount.raw_text == raw_text
    assert amount.status == expected_status
    assert amount.value is None


@pytest.mark.parametrize("wrong_type", [680, 0.1, False])
def test_non_text_is_an_input_error(wrong_type):
    with pytest.raises(TypeError):
        parse_amount(wrong_type)


@pytest.mark.parametrize(
    ("status", "value"),
    [
        (AmountStatus.VALID, None),
        (AmountStatus.VALID, 680.0),
        (AmountStatus.VALID, Decimal("NaN")),
        (AmountStatus.VALID, Decimal("Infinity")),
        (AmountStatus.VALID, Decimal("-1")),
        (AmountStatus.VALID, Decimal("0.001")),
        (AmountStatus.MISSING, Decimal("0")),
        (AmountStatus.UNREADABLE, Decimal("680")),
        (AmountStatus.INVALID, Decimal("680")),
    ],
)
def test_rejects_inconsistent_amount(status, value):
    with pytest.raises(ValidationError):
        AmountField(raw_text="680", value=value, status=status)


def test_cannot_overwrite_parsed_value():
    amount = parse_amount("6□0 元")
    with pytest.raises(ValidationError):
        amount.value = Decimal("680.00")
    assert amount.value is None


def test_m017_invoice_does_not_fill_in_unreadable_details():
    invoice = Invoice(visit_id="M-017", total_amount="680.00 元")
    details = ExpenseDetails(visit_id="M-017", total_amount="6□0 元")
    assert parse_amount(invoice.total_amount).value == Decimal("680.00")
    assert parse_amount(details.total_amount).status == AmountStatus.UNREADABLE
    assert details.total_amount == "6□0 元"
