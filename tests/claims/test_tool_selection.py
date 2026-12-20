import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from openai.types.chat import ChatCompletionMessage

from eval_harness.agent_errors import AgentAPIError
from eval_harness.claims.extraction import ExtractedDocument, SourceDocument
from eval_harness.claims.retrieval_experiment import RULES
from eval_harness.claims.rule_retrieval import RuleRetriever
from eval_harness.claims.tool_schemas import CLAIM_TOOLS
from eval_harness.claims.tool_selection import select_and_execute
from eval_harness.claims.tools import ClaimTools


def call(name, arguments):
    return {"type": "function", "id": "call_1", "function": {"name": name, "arguments": arguments}}


def mock_llm(*calls, content=None, finish=None):
    message = ChatCompletionMessage(role="assistant", content=content, tool_calls=list(calls))
    reason = finish or ("tool_calls" if calls else "stop")
    llm = Mock(model="offline")
    llm.client.with_options.return_value = llm.client
    llm.client.chat.completions.create.return_value.choices = [
        SimpleNamespace(message=message, finish_reason=reason)
    ]
    return llm


@pytest.fixture
def tools():
    doc = SourceDocument(document_id="B", document_type="invoice", text="费用总额 680.00 元")
    invoice = ExtractedDocument.from_source(doc, {
        "visit_id": None, "insurance_payment": None, "personal_payment": None,
        "total_amount": {"value": "680.00 元", "line_number": 1, "raw_text": doc.text},
    })
    rules = json.loads(RULES.read_text(encoding="utf-8"))
    return ClaimTools("M-017", [doc], {"invoice": invoice}, RuleRetriever(rules, "bigram"))


def test_selection_runs_real_retrieval_once(tools):
    question = "门诊缺少费用明细怎么办？"
    request = call("search_rules", json.dumps({"query": question}))
    llm = mock_llm(request)
    reply = select_and_execute(question, llm, tools)
    create = llm.client.chat.completions.create
    create.assert_called_once()
    params = create.call_args.kwargs
    assert params["tools"] == CLAIM_TOOLS and params["tool_choice"] == "auto"
    assert params["messages"][1] == {"role": "user", "content": question}
    assert reply["status"] == "tool_call" and reply["tool_call"] == request
    assert reply["execution_result"]["result"][0]["rule_id"] == "ZH-R4"
    assert len(tools.records) == 1


def test_selected_field_uses_real_verification(tools):
    llm = mock_llm(call("get_field_evidence", '{"field_path":"invoice.total_amount"}'))
    reply = select_and_execute("发票总额是多少？", llm, tools)
    assert reply["execution_result"]["result"]["raw_text"] == "费用总额 680.00 元"


def test_explicit_no_tool_does_nothing(tools):
    assert select_and_execute("你好", mock_llm(content="NO_TOOL"), tools) == {"status": "no_tool"}
    assert tools.records == []


@pytest.mark.parametrize(("calls", "content", "finish", "error"), [
    ([], None, "stop", "invalid_selection"),
    ([], "可以放行", "stop", "invalid_selection"),
    ([{**call("search_rules", "{}"), "id": ""}], None, "tool_calls", "invalid_tool_call"),
    ([call("search_rules", "{")], None, "tool_calls", "invalid_json"),
    ([call("search_rules", '{"query":"门诊"}')] * 2, None, "tool_calls", "multiple_tool_calls"),
    ([call("search_rules", '{"query":"门诊"}')], None, "length", "incomplete_response"),
])
def test_bad_selection_executes_nothing(tools, calls, content, finish, error):
    llm = mock_llm(*calls, content=content, finish=finish)
    reply = select_and_execute("查门诊条款", llm, tools)
    assert reply == {"status": "selection_failed", "error": error}
    assert tools.records == []


@pytest.mark.parametrize(("request_name", "arguments", "error"), [
    ("approve_claim", "{}", "unknown_tool"),
    ("search_rules", "[]", "invalid_arguments"),
    ("get_field_evidence", '{"field_path":"invoice.total_amount","application_id":"M-018"}',
     "invalid_arguments"),
])
def test_valid_json_still_requires_executor_checks(tools, request_name, arguments, error):
    reply = select_and_execute("查发票", mock_llm(call(request_name, arguments)), tools)
    assert reply["execution_result"]["error"] == error
    assert len(tools.records) == 1 and not tools.records[0]["success"]


def test_empty_response_is_not_a_no_tool_decision(tools):
    llm = mock_llm()
    llm.client.chat.completions.create.return_value.choices = []
    reply = select_and_execute("查发票", llm, tools)
    assert reply == {"status": "selection_failed", "error": "empty_response"}
    assert tools.records == []


def test_timeout_is_attributed_to_selection(tools):
    llm = mock_llm()
    llm.client.chat.completions.create.side_effect = TimeoutError
    with pytest.raises(AgentAPIError) as exc:
        select_and_execute("查发票", llm, tools)
    assert exc.value.stage == "tool_selection"
    assert tools.records == []
