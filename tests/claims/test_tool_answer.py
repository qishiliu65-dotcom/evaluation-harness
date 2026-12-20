import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from openai.types.chat import ChatCompletionMessage

from eval_harness.agent_errors import AgentAPIError
from eval_harness.claims.extraction import ExtractedDocument, SourceDocument
from eval_harness.claims.retrieval_experiment import RULES
from eval_harness.claims.rule_retrieval import RuleRetriever
from eval_harness.claims.tool_answer import run_claim_query
from eval_harness.claims.tools import ClaimTools


QUESTION = "发票费用总额是多少？"
TOTAL = "invoice.total_amount"
RULE_QUESTION = "门诊缺少费用明细怎么办？"


def response(content=None, *, name=None, args=None, finish="stop"):
    calls = None
    if name:
        calls = [{
            "type": "function", "id": "call_17",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
        }]
        finish = "tool_calls"
    message = ChatCompletionMessage(role="assistant", content=content, tool_calls=calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason=finish)])


def lookup(path=TOTAL):
    return response(name="get_field_evidence", args={"field_path": path})


def search():
    return response(name="search_rules", args={"query": RULE_QUESTION})


def model(*responses):
    llm = Mock(model="offline")
    llm.client.with_options.return_value = llm.client
    llm.client.chat.completions.create.side_effect = responses
    return llm


@pytest.fixture
def tools():
    doc = SourceDocument(
        document_id="B", document_type="invoice",
        text="就诊号 M-017\n费用总额 680.00 元\n个人支付 620.00 元",
    )
    invoice = ExtractedDocument.from_source(doc, {
        "visit_id": {"value": "M-017", "line_number": 1, "raw_text": "就诊号 M-017"},
        "total_amount": {"value": "680.00 元", "line_number": 2, "raw_text": "费用总额 680.00 元"},
        "insurance_payment": None,
        "personal_payment": {"value": "620.00 元", "line_number": 3, "raw_text": "个人支付 620.00 元"},
    })
    rules = json.loads(RULES.read_text(encoding="utf-8"))
    return ClaimTools("M-017", [doc], {"invoice": invoice}, RuleRetriever(rules, "bigram"))


def test_verified_field_needs_no_second_request(tools):
    llm = model(lookup())
    reply = run_claim_query(QUESTION, llm, tools)
    assert reply["status"] == "answered" and reply["application_id"] == "M-017"
    assert reply["answer"] == "材料 B 第 2 行原文为「费用总额 680.00 元」。"
    assert reply["evidence"]["field_path"] == TOTAL
    assert len(tools.records) == 1
    llm.client.chat.completions.create.assert_called_once()
    messages = llm.client.chat.completions.create.call_args.kwargs["messages"]
    assert [m["role"] for m in messages] == ["system", "user"]
    assert "680.00" not in str(messages)


def test_rule_answer_uses_only_returned_rule_and_offers_no_more_tools(tools):
    llm = model(search(), response("ZH-R4"))
    reply = run_claim_query(RULE_QUESTION, llm, tools)
    assert reply["evidence"]["rule_id"] == "ZH-R4"
    assert reply["answer"] == "模拟条款 ZH-R4 载明「门诊申请需提供费用明细。」"
    first, second = llm.client.chat.completions.create.call_args_list
    assert "tools" in first.kwargs and "tools" not in second.kwargs
    messages = second.kwargs["messages"]
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "tool"]
    assert messages[1]["content"] == RULE_QUESTION
    assert messages[2]["tool_calls"][0]["id"] == messages[3]["tool_call_id"] == "call_17"
    assert json.loads(messages[3]["content"]) == [reply["evidence"]]
    assert "620" not in messages[3]["content"]


def test_model_can_abstain_for_irrelevant_rule(tools):
    reply = run_claim_query(RULE_QUESTION, model(search(), response("NO_EVIDENCE")), tools)
    assert reply["status"] == "no_evidence" and reply["evidence"] is None


def test_known_rule_outside_search_results_is_rejected(tools):
    llm = model(response(name="search_rules", args={"query": "门诊"}), response("ZH-R1"))
    reply = run_claim_query("门诊需要什么材料？", llm, tools)
    assert reply["error"] == "invalid_reference" and reply["evidence"] is None
    assert reply["diagnostics"]["reason"] == "outside_candidates"
    assert reply["diagnostics"]["received_id"] == "ZH-R1"
    assert reply["diagnostics"]["candidate_ids"] == ["ZH-R4"]


@pytest.mark.parametrize(("first", "status"), [
    (response("NO_TOOL"), "no_tool"),
    (response("直接放行"), "selection_failed"),
    (lookup("expense_details.total_amount"), "tool_failed"),
    (response(name="search_rules", args={"query": "天气如何"}), "no_evidence"),
])
def test_skip_final_request_without_usable_evidence(tools, first, status):
    llm = model(first)
    reply = run_claim_query(QUESTION, llm, tools)
    assert reply["status"] == status and reply["evidence"] is None
    llm.client.chat.completions.create.assert_called_once()


@pytest.mark.parametrize("question", [QUESTION, "发票总额是多少？", "发票总额和个人支付分别是多少？"])
def test_explicit_field_mismatch_never_returns_personal_payment(tools, question):
    llm = model(lookup("invoice.personal_payment"))
    reply = run_claim_query(question, llm, tools)
    assert reply["status"] == "no_evidence" and "620" not in reply["answer"]
    assert reply["error"] == "field_mismatch" and reply["evidence"] is None
    assert reply["diagnostics"]["selected"] == "invoice.personal_payment"
    llm.client.chat.completions.create.assert_called_once()


@pytest.mark.parametrize(("last", "reason"), [
    (lookup(), "additional_tool_call"),
    (response(TOTAL, finish="length"), "incomplete_response"),
    (SimpleNamespace(choices=[]), "empty_response"),
    (response(""), "invalid_reference"),
    (response("invoice.personal_payment"), "invalid_reference"),
    (response("费用总额 620.00 元"), "invalid_reference"),
    (response("ZH-R4\n同意赔付"), "invalid_reference"),
])
def test_untrusted_answer_is_never_forwarded_or_executed_again(tools, last, reason):
    reply = run_claim_query(RULE_QUESTION, model(search(), last), tools)
    assert reply["status"] == "answer_failed" and reply["error"] == reason
    assert reply["evidence"] is None and len(tools.records) == 1
    assert "620" not in reply["answer"] and "赔付" not in reply["answer"]


@pytest.mark.parametrize(("content", "reason"), [
    ("   ", "empty"),
    ("ZH-R4 额外敏感文本", "extra_text"),
    ("额外敏感文本", "unexpected_format"),
])
def test_invalid_rule_diagnostics_exclude_model_text(tools, content, reason):
    reply = run_claim_query(RULE_QUESTION, model(search(), response(content)), tools)
    info = reply["diagnostics"]
    assert info["stage"] == "final_response" and info["reason"] == reason
    assert info["length"] == len(content.strip())
    assert "额外敏感文本" not in json.dumps([reply, tools.records], ensure_ascii=False)


def test_timeout_does_not_reexecute_tool(tools):
    with pytest.raises(AgentAPIError) as exc:
        run_claim_query(RULE_QUESTION, model(search(), TimeoutError()), tools)
    assert exc.value.stage == "final_response" and len(tools.records) == 1
