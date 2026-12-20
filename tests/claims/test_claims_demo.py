import json
from unittest.mock import Mock, patch

import pytest

from eval_harness.claims.demo import RULE_QUESTION, main
from eval_harness.claims.experiment import _MockExtractor
from eval_harness.claims.extraction import SourceDocument
from eval_harness.claims.retrieval_experiment import RULES
from eval_harness.claims.rule_retrieval import RuleRetriever
from eval_harness.claims.text_pipeline import review_with_tools


def test_demo_queries_do_not_repeat_extraction(capsys):
    with patch.object(_MockExtractor, "generate", autospec=True, side_effect=_MockExtractor.generate) as generate:
        main([])
    assert generate.call_count == 3
    text = capsys.readouterr().out
    assert "MANUAL_REVIEW" in text and "相差 60.00 元" in text
    assert "材料 B 第 2 行原文为「费用总额 680.00 元」" in text
    assert "材料 C 第 2 行原文为「费用合计 620.00 元」" in text


def test_resubmission_rechecks_current_documents(capsys):
    main(["--case", "claim-001", "claim-002", "--question", "费用明细合计是多少？"])
    before, after = capsys.readouterr().out.split("claim-002")
    assert "M-017  NEED_DOCUMENTS" in before and "document_missing" in before
    assert "M-017  READY" in after and "费用合计 680.00 元" in after


def test_custom_questions_use_real_source_locations_and_retrieval(capsys):
    main(["--case", "claim-008", "--question", "个人支付是多少？", RULE_QUESTION])
    text = capsys.readouterr().out
    assert "材料 invoice-8 第 4 行原文为「个人支付 620.00 元」" in text
    assert "ZH-R4" in text and "门诊申请需提供费用明细。" in text


@pytest.fixture
def retriever():
    return RuleRetriever(json.loads(RULES.read_text(encoding="utf-8")), "bigram")


def invoice(amount):
    return SourceDocument(
        document_id="B", document_type="invoice", text=f"就诊号 M-017\n费用总额 {amount} 元"
    )


@pytest.mark.parametrize("next_id", ["M-017", "another-application"])
def test_submissions_do_not_share_amounts_or_logs(retriever, next_id):
    docs = [invoice("680")]
    _, first = review_with_tools("M-017", docs, _MockExtractor(docs), retriever)
    docs[0] = invoice("700")
    _, second = review_with_tools(next_id, docs, _MockExtractor(docs), retriever)
    args = {"field_path": "invoice.total_amount"}
    assert first.execute_tool("get_field_evidence", args)["result"]["value"] == "680 元"
    assert second.records == []
    assert second.execute_tool("get_field_evidence", args)["result"]["value"] == "700 元"
    assert len(first.records) == 1 and second.records[0]["application_id"] == next_id


def test_rejected_extraction_is_not_queryable(retriever):
    docs = [invoice("6□0")]
    llm = Mock()
    llm.generate.return_value = json.dumps({
        "visit_id": {"value": "M-017", "line_number": 1, "raw_text": "就诊号 M-017"},
        "total_amount": {"value": "680 元", "line_number": 2, "raw_text": "费用总额 6□0 元"},
        "insurance_payment": None, "personal_payment": None,
    })
    review, tools = review_with_tools("M-017", docs, llm, retriever)
    assert any(issue.code == "EVIDENCE_FAILED" for issue in review.issues)
    reply = tools.execute_tool("get_field_evidence", {"field_path": "invoice.total_amount"})
    assert reply["error"] == "extraction_unavailable" and reply["result"] is None
    llm.generate.assert_called_once()
