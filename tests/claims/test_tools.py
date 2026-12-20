import json

import pytest

from eval_harness.claims.extraction import ExtractedDocument, SourceDocument
from eval_harness.claims.retrieval_experiment import RULES
from eval_harness.claims.rule_retrieval import RuleRetriever
from eval_harness.claims.tools import ClaimTools


INVOICE = SourceDocument(
    document_id="invoice-27", document_type="invoice",
    text="就诊号 M-017\n费用总额 680.00 元\n个人支付 620.00 元",
)
TOTAL = {"field_path": "invoice.total_amount"}


@pytest.fixture(scope="module")
def retriever():
    return RuleRetriever(json.loads(RULES.read_text(encoding="utf-8")), "bigram")


@pytest.fixture
def invoice():
    return ExtractedDocument.from_source(INVOICE, {
        "visit_id": {"value": "M-017", "line_number": 1, "raw_text": "就诊号 M-017"},
        "total_amount": {
            "value": "680.00 元", "line_number": 2, "raw_text": "费用总额 680.00 元",
        },
        "insurance_payment": None,
        "personal_payment": {
            "value": "620.00 元", "line_number": 3, "raw_text": "个人支付 620.00 元",
        },
    })


@pytest.fixture
def tools(retriever, invoice):
    return ClaimTools("M-017", [INVOICE], {"invoice": invoice}, retriever)


def test_search_rules_returns_only_positive_hits(tools):
    reply = tools.execute_tool("search_rules", {"query": "门诊缺少费用明细怎么办？"})
    assert reply["success"] and reply["error"] is None
    hit, = reply["result"]
    assert hit["rule_id"] == "ZH-R4"
    assert hit["text"] == "门诊申请需提供费用明细。"
    assert hit["score"] > 0


def test_no_hit_is_a_completed_search(tools):
    reply = tools.execute_tool("search_rules", {"query": "天气如何？"})
    assert reply["success"] and reply["result"] == []
    assert tools.records[0]["rule_ids"] == []


def test_read_only_the_requested_field_and_keep_real_location(tools):
    reply = tools.execute_tool("get_field_evidence", TOTAL)
    assert reply["success"] and reply["error"] is None
    assert reply["result"] == {
        "document_id": "invoice-27", "field_path": "invoice.total_amount",
        "value": "680.00 元", "line_number": 2, "raw_text": "费用总额 680.00 元",
    }
    personal = tools.execute_tool("get_field_evidence", {"field_path": "invoice.personal_payment"})
    assert personal["result"]["value"] == "620.00 元"


@pytest.mark.parametrize(("name", "arguments", "error"), [
    ("approve_claim", {}, "unknown_tool"),
    ("search_rules", {"query": " "}, "invalid_arguments"),
    ("get_field_evidence", [], "invalid_arguments"),
    ("get_field_evidence", {**TOTAL, "application_id": "M-018"}, "invalid_arguments"),
    ("get_field_evidence", {**TOTAL, "value": "620.00 元"}, "invalid_arguments"),
    ("get_field_evidence", {"field_path": "invoice.insurance_payment"}, "field_missing"),
    ("get_field_evidence", {"field_path": "expense_details.total_amount"}, "document_missing"),
])
def test_failed_calls_record_reason_and_return_no_data(tools, name, arguments, error):
    reply = tools.execute_tool(name, arguments)
    assert not reply["success"] and reply["result"] is None
    assert reply["error"] == error
    record, = tools.records
    assert record["error"] == error and not record["success"]


def test_submitted_but_not_extracted_is_not_missing(retriever):
    tools = ClaimTools("M-017", [INVOICE], {}, retriever)
    assert tools.execute_tool("get_field_evidence", TOTAL)["error"] == "extraction_unavailable"


@pytest.mark.parametrize("change", [{"document_id": "B2"}, {"document_type": "visit_record"}])
def test_duplicate_type_or_id_cannot_silently_select_first(retriever, invoice, change):
    docs = [INVOICE, INVOICE.model_copy(update=change)]
    tools = ClaimTools("M-017", docs, {"invoice": invoice}, retriever)
    assert tools.execute_tool("get_field_evidence", TOTAL)["error"] == "duplicate_document"


def test_schema_valid_extraction_cannot_override_the_source(retriever, invoice):
    invoice.fields.total_amount.value = "620.00 元"
    tools = ClaimTools("M-017", [INVOICE], {"invoice": invoice}, retriever)
    reply = tools.execute_tool("get_field_evidence", TOTAL)
    assert reply["error"] == "value_mismatch" and reply["result"] is None
    assert "620" not in json.dumps(reply)


def test_unreadable_amount_is_quoted_without_guessing(retriever, invoice):
    source = INVOICE.model_copy(update={"text": INVOICE.text.replace("680.00", "6□0")})
    invoice.fields.total_amount.value = "6□0 元"
    invoice.fields.total_amount.raw_text = "费用总额 6□0 元"
    tools = ClaimTools("M-017", [source], {"invoice": invoice}, retriever)
    reply = tools.execute_tool("get_field_evidence", TOTAL)
    assert reply["result"]["raw_text"] == "费用总额 6□0 元"


def test_each_submission_has_its_own_data_and_summary_log(tools, retriever):
    other = ClaimTools("M-018", [], {}, retriever)
    tools.execute_tool("get_field_evidence", TOTAL)
    tools.execute_tool("search_rules", {"query": "门诊"})
    tools.execute_tool("get_field_evidence", {})
    assert [item["success"] for item in tools.records] == [True, True, False]
    assert tools.records[0]["field_path"] == "invoice.total_amount"
    assert tools.records[1]["rule_ids"] == ["ZH-R4"]
    assert all(item["application_id"] == "M-017" for item in tools.records)
    log = json.dumps(tools.records, ensure_ascii=False)
    assert "680" not in log and "门诊" not in log
    assert other.records == []
    assert other.execute_tool("get_field_evidence", TOTAL)["error"] == "document_missing"
