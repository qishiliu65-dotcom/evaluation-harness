"""M-017 文本端到端测试。模型回答和预期业务结论分别手写。"""

import json
from unittest.mock import Mock

import pytest

from eval_harness.claims.extraction import SourceDocument
from eval_harness.claims.models import (
    Evidence,
    FieldEvidence,
    IssueCode,
    ProcessingEvidence,
    ReviewResult,
    ReviewStatus,
)
from eval_harness.claims.text_pipeline import review_claim_texts
from eval_harness.systems import SystemUnderTest


RECORD = SourceDocument(
    document_id="A", document_type="visit_record", text="就诊号 M-017\n就诊类型 门诊"
)
INVOICE = SourceDocument(
    document_id="B",
    document_type="invoice",
    text="就诊号 M-017\n费用总额 680.00 元\n医保支付 60.00 元\n个人支付 620.00 元",
)


def field(value, line, text):
    return {"value": value, "line_number": line, "raw_text": text}


VISIT_ID = field("M-017", 1, "就诊号 M-017")
RECORD_REPLY = json.dumps({
    "visit_id": VISIT_ID,
    "visit_type": field("门诊", 2, "就诊类型 门诊"),
})
INVOICE_REPLY = json.dumps({
    "visit_id": VISIT_ID,
    "total_amount": field("680.00 元", 2, "费用总额 680.00 元"),
    "insurance_payment": field("60.00 元", 3, "医保支付 60.00 元"),
    "personal_payment": field("620.00 元", 4, "个人支付 620.00 元"),
})


def details(amount="680.00 元"):
    return SourceDocument(
        document_id="C", document_type="expense_details",
        text=f"就诊号 M-017\n费用合计 {amount}",
    )


def details_reply(amount="680.00 元"):
    return json.dumps({
        "visit_id": VISIT_ID,
        "total_amount": field(amount, 2, f"费用合计 {amount}"),
    })


def model(*responses):
    llm = Mock(spec=SystemUnderTest)
    llm.generate.side_effect = responses
    return llm


def test_missing_then_ready_with_same_application_id():
    documents = [RECORD, INVOICE]
    llm = model(RECORD_REPLY, INVOICE_REPLY, RECORD_REPLY, INVOICE_REPLY, details_reply())
    first = review_claim_texts("M-017", documents, llm)
    assert first.status == ReviewStatus.NEED_DOCUMENTS
    assert first.missing_documents == ["expense_details"]
    assert first.message == "请补交费用明细。"
    issue, = first.issues
    assert (issue.code, issue.rule_id) == (IssueCode.MISSING_DOCUMENT, "R1")
    assert issue.evidence[0].submitted_documents == ["visit_record", "invoice"]

    second = review_claim_texts("M-017", documents + [details()], llm)
    assert first.application_id == second.application_id == "M-017"
    assert second.status == ReviewStatus.READY
    assert second.issues == second.missing_documents == []
    assert first.missing_documents == ["expense_details"]
    assert llm.generate.call_count == 5


def test_620_is_not_the_invoice_total_and_keeps_real_source_locations():
    invoice = INVOICE.model_copy(update={"document_id": "invoice-27"})
    detail = SourceDocument(
        document_id="detail-8", document_type="expense_details",
        text="就诊号 M-017\r\n\r\n 费用合计：620.00 元 ",
    )
    reply = json.dumps({
        "visit_id": VISIT_ID,
        "total_amount": field("620.00 元", 3, " 费用合计：620.00 元 "),
    })
    result = review_claim_texts(
        "app-1", [detail, RECORD, invoice], model(reply, RECORD_REPLY, INVOICE_REPLY)
    )
    assert result.status == ReviewStatus.MANUAL_REVIEW
    assert result.application_id == "app-1"
    issue, = result.issues
    assert (issue.code, issue.rule_id) == (IssueCode.AMOUNT_MISMATCH, "R2")
    assert "60.00 元" in issue.description
    assert [(e.document_id, e.line_number, e.raw_text) for e in issue.evidence] == [
        ("invoice-27", 2, "费用总额 680.00 元"),
        ("detail-8", 3, " 费用合计：620.00 元 "),
    ]
    assert ReviewResult.model_validate_json(result.model_dump_json()) == result


def test_faithfully_extracted_unclear_amount_reaches_r3():
    result = review_claim_texts(
        "M-017", [RECORD, INVOICE, details("6□0 元")],
        model(RECORD_REPLY, INVOICE_REPLY, details_reply("6□0 元")),
    )
    assert result.status == ReviewStatus.MANUAL_REVIEW
    assert not result.missing_documents
    issue, = result.issues
    assert (issue.code, issue.rule_id) == (IssueCode.UNREADABLE_AMOUNT, "R3")
    assert issue.evidence == [
        Evidence(document_id="C", line_number=2, raw_text="费用合计 6□0 元")
    ]


def test_guess_cannot_turn_unreadable_amount_into_ready():
    guessed = json.dumps({
        "visit_id": VISIT_ID,
        "total_amount": field("680.00 元", 2, "费用合计 6□0 元"),
    })
    result = review_claim_texts(
        "M-017", [RECORD, INVOICE, details("6□0 元")],
        model(RECORD_REPLY, INVOICE_REPLY, guessed),
    )
    assert result.status == ReviewStatus.MANUAL_REVIEW
    assert result.missing_documents == []
    issue, = result.issues
    assert issue.code == IssueCode.EVIDENCE_FAILED
    assert issue.evidence == [ProcessingEvidence(
        document_id="C", document_type="expense_details",
        field_name="total_amount", reported_line=2, reason="value_mismatch",
    )]
    assert ReviewResult.model_validate_json(result.model_dump_json()) == result


@pytest.mark.parametrize(
    ("responses", "reason"),
    [
        (["bad JSON"], "invalid_json"),
        (["{}"], "invalid_schema"),
        ([""], "empty_response"),
        ([TimeoutError(), TimeoutError()], "timeout"),
    ],
)
def test_failed_invoice_is_submitted_but_cannot_support_ready(responses, reason):
    llm = model(RECORD_REPLY, *responses, details_reply())
    result = review_claim_texts("M-017", [RECORD, INVOICE, details()], llm)
    assert llm.generate.call_count == 2 + len(responses)
    assert result.status == ReviewStatus.MANUAL_REVIEW
    assert result.missing_documents == []
    issue, = result.issues
    assert issue.code == IssueCode.EXTRACTION_FAILED
    assert issue.evidence[0].reason == reason
    assert issue.evidence[0].attempts == len(responses)
    assert issue.evidence[0].document_id == "B"


def test_failure_preserves_real_missing_list_and_other_verified_problems():
    result = review_claim_texts(
        "M-017", [INVOICE, details("6□0 元")], model("bad JSON", details_reply("6□0 元"))
    )
    assert result.status == ReviewStatus.MANUAL_REVIEW
    assert result.missing_documents == ["visit_record"]
    assert "补交就诊记录" in result.message
    assert result.issues[0].evidence[0].submitted_documents == ["invoice", "expense_details"]
    assert [issue.code for issue in result.issues] == [
        IssueCode.MISSING_DOCUMENT, IssueCode.EXTRACTION_FAILED, IssueCode.UNREADABLE_AMOUNT
    ]


@pytest.mark.parametrize(
    ("missing_key", "expected"),
    [("visit_id", IssueCode.MISSING_VISIT_ID), ("total_amount", IssueCode.MISSING_AMOUNT)],
)
def test_null_field_without_a_source_line_never_gets_a_made_up_quote(missing_key, expected):
    if missing_key == "visit_id":
        text = "费用合计 680.00 元"
        data = {"visit_id": None, "total_amount": field("680.00 元", 1, text)}
    else:
        text = "就诊号 M-017"
        data = {"visit_id": VISIT_ID, "total_amount": None}
    doc = SourceDocument(document_id="bill-5", document_type="expense_details", text=text)
    result = review_claim_texts(
        "M-017", [RECORD, INVOICE, doc], model(RECORD_REPLY, INVOICE_REPLY, json.dumps(data))
    )
    assert result.status == ReviewStatus.MANUAL_REVIEW
    issue, = result.issues
    assert issue.code == expected
    assert issue.evidence == [
        FieldEvidence(document_id="bill-5", field_name=missing_key, raw_text=None)
    ]


def test_other_visit_does_not_trigger_cross_visit_amount_comparison():
    doc = details("620.00 元").model_copy(
        update={"text": "就诊号 M-018\n费用合计 620.00 元"}
    )
    reply = details_reply("620.00 元").replace("M-017", "M-018")
    result = review_claim_texts(
        "M-017", [RECORD, INVOICE, doc], model(RECORD_REPLY, INVOICE_REPLY, reply)
    )
    assert result.status == ReviewStatus.MANUAL_REVIEW
    issue, = result.issues
    assert issue.code == IssueCode.VISIT_ID_MISMATCH
    assert issue.evidence[-1].raw_text == "就诊号 M-018"


@pytest.mark.parametrize(
    ("documents", "replies", "reason"),
    [
        ([RECORD, INVOICE, details(), details("620 元").model_copy(update={"document_id": "D"})],
         [RECORD_REPLY, INVOICE_REPLY], "duplicate_type"),
        ([RECORD, INVOICE, details().model_copy(update={"document_id": "B"})],
         [RECORD_REPLY], "duplicate_id"),
    ],
)
def test_conflicting_submissions_are_not_overwritten(documents, replies, reason):
    llm = model(*replies)
    result = review_claim_texts("M-017", documents, llm)
    assert result.status == ReviewStatus.MANUAL_REVIEW
    assert result.missing_documents == []
    assert [issue.code for issue in result.issues] == [IssueCode.DUPLICATE_DOCUMENT] * 2
    assert all(issue.evidence[0].reason == reason for issue in result.issues)
    assert llm.generate.call_count == len(replies)


def test_no_documents_needs_no_model_call():
    llm = model()
    result = review_claim_texts("M-017", [], llm)
    assert result.status == ReviewStatus.NEED_DOCUMENTS
    assert result.missing_documents == ["visit_record", "invoice", "expense_details"]
    llm.generate.assert_not_called()


def test_unexpected_programming_error_is_not_swallowed():
    with pytest.raises(RuntimeError, match="unexpected bug"):
        review_claim_texts("M-017", [RECORD], model(RuntimeError("unexpected bug")))
