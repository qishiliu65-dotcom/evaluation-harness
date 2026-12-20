import json
from unittest.mock import Mock

import pytest

from eval_harness.claims.amounts import parse_amount
from eval_harness.claims.evidence import (
    EvidenceError,
    extract_verified_document,
    verify_evidence,
)
from eval_harness.claims.errors import ExtractionError
from eval_harness.claims.extraction import ExtractedDocument, SourceDocument
from eval_harness.claims.models import AmountStatus
from eval_harness.systems import MockSystem, SystemUnderTest


def field(value, number, raw):
    return {"value": value, "line_number": number, "raw_text": raw}


@pytest.fixture
def invoice():
    return SourceDocument(
        document_id="B",
        document_type="invoice",
        text="就诊号 M-017\n费用总额 680.00 元\n医保支付 60.00 元\n个人支付 620.00 元",
    )


@pytest.fixture
def invoice_fields():
    return {
        "visit_id": field("M-017", 1, "就诊号 M-017"),
        "total_amount": field("680.00 元", 2, "费用总额 680.00 元"),
        "insurance_payment": field("60.00 元", 3, "医保支付 60.00 元"),
        "personal_payment": field("620.00 元", 4, "个人支付 620.00 元"),
    }


def test_verified_invoice_keeps_all_fields(invoice, invoice_fields):
    result = extract_verified_document(invoice, MockSystem(json.dumps(invoice_fields)))
    assert result.document_id == "B"
    assert result.fields.model_dump() == invoice_fields


def test_visit_record_accepts_colons_and_preserves_spaces():
    source = SourceDocument(
        document_id="A", document_type="visit_record",
        text="就诊编号：M-017\n 就诊类型 : 门诊  ",
    )
    fields = {
        "visit_id": field("M-017", 1, "就诊编号：M-017"),
        "visit_type": field("门诊", 2, " 就诊类型 : 门诊  "),
    }
    result = verify_evidence(source, ExtractedDocument.from_source(source, fields))
    assert result.fields.visit_type.raw_text == " 就诊类型 : 门诊  "


def test_unreadable_value_can_be_faithful_but_not_calculable():
    source = SourceDocument(
        document_id="C", document_type="expense_details",
        text="就诊号 M-017\r\n\r\n 费用合计 6□0 元 ",
    )
    fields = {
        "visit_id": field("M-017", 1, "就诊号 M-017"),
        "total_amount": field("6□0 元", 3, " 费用合计 6□0 元 "),
    }
    result = extract_verified_document(source, MockSystem(json.dumps(fields)))
    assert result.fields.total_amount.line_number == 3
    assert parse_amount(result.fields.total_amount.value).status == AmountStatus.UNREADABLE


def test_guessing_an_obscured_digit_fails_after_schema_validation():
    source = SourceDocument(
        document_id="C", document_type="expense_details",
        text="就诊号 M-017\n费用合计 6□0 元",
    )
    fields = {
        "visit_id": field("M-017", 1, "就诊号 M-017"),
        "total_amount": field("680 元", 2, "费用合计 6□0 元"),
    }
    candidate = ExtractedDocument.from_source(source, fields)
    with pytest.raises(EvidenceError) as error:
        verify_evidence(source, candidate)
    assert error.value.code == "value_mismatch"
    assert error.value.document_id == "C"
    assert error.value.field_name == "total_amount"
    assert error.value.line_number == 2
    assert "6□0" not in str(error.value)


@pytest.mark.parametrize(
    ("replacement", "code"),
    [
        (field("680.00 元", 5, "费用总额 680.00 元"), "line_out_of_range"),
        (field("680.00 元", 1, "费用总额 680.00 元"), "raw_text_mismatch"),
        (field("680.00 元", 2, "费用总额 680.00 元 "), "raw_text_mismatch"),
        (field("620.00 元", 4, "个人支付 620.00 元"), "field_not_supported"),
        (field("60.00 元", 3, "医保支付 60.00 元"), "field_not_supported"),
        (field("80.00 元", 2, "费用总额 680.00 元"), "value_mismatch"),
        (field("680.00", 2, "费用总额 680.00 元"), "value_mismatch"),
        (None, "field_omitted"),
    ],
)
def test_rejects_bad_invoice_citations(invoice, invoice_fields, replacement, code):
    invoice_fields["total_amount"] = replacement
    candidate = ExtractedDocument.from_source(invoice, invoice_fields)
    with pytest.raises(EvidenceError) as error:
        verify_evidence(invoice, candidate)
    assert error.value.code == code
    assert error.value.field_name == "total_amount"


def test_rejects_wrong_label_even_when_amounts_are_equal(invoice, invoice_fields):
    source = invoice.model_copy(update={"text": invoice.text.replace("620", "680")})
    invoice_fields["total_amount"] = field("680.00 元", 4, "个人支付 680.00 元")
    invoice_fields["personal_payment"] = field("680.00 元", 4, "个人支付 680.00 元")
    llm = Mock(spec=SystemUnderTest)
    llm.generate.return_value = json.dumps(invoice_fields)
    with pytest.raises(EvidenceError) as error:
        extract_verified_document(source, llm)
    assert error.value.code == "field_not_supported"
    llm.generate.assert_called_once()


@pytest.mark.parametrize(
    ("change", "code"),
    [
        ({"document_id": "B-2"}, "document_id_mismatch"),
        ({"document_type": "expense_details"}, "document_type_mismatch"),
    ],
)
def test_source_identity_checked_before_citations(invoice, invoice_fields, change, code):
    candidate = ExtractedDocument.from_source(invoice, invoice_fields)
    with pytest.raises(EvidenceError) as error:
        verify_evidence(invoice.model_copy(update=change), candidate)
    assert error.value.code == code


@pytest.mark.parametrize("line", ["费用合计：", "费用合计 ：", "费用合计 :  ", "费用合计", ""])
def test_missing_field_with_no_source_value_stays_null(line):
    source = SourceDocument(
        document_id="C", document_type="expense_details", text=f"就诊号 M-017\n{line}"
    )
    fields = {"visit_id": field("M-017", 1, "就诊号 M-017"), "total_amount": None}
    result = extract_verified_document(source, MockSystem(json.dumps(fields)))
    assert result.fields.total_amount is None


def test_no_supported_fields_cannot_pass():
    source = SourceDocument(document_id="C", document_type="expense_details", text="空白模板")
    with pytest.raises(EvidenceError) as error:
        extract_verified_document(source, MockSystem('{"visit_id":null,"total_amount":null}'))
    assert error.value.code == "no_evidence"


def test_conflicting_totals_cannot_be_resolved_by_picking_one(invoice, invoice_fields):
    source = invoice.model_copy(update={"text": invoice.text + "\n费用总额 620.00 元"})
    with pytest.raises(EvidenceError) as error:
        extract_verified_document(source, MockSystem(json.dumps(invoice_fields)))
    assert error.value.code == "conflicting_values"


def test_extraction_failure_is_not_relabelled_as_an_evidence_failure(invoice):
    with pytest.raises(ExtractionError) as error:
        extract_verified_document(invoice, MockSystem("bad json"))
    assert error.value.code == "invalid_json"
