import json
from unittest.mock import Mock

import httpx
import pytest

from eval_harness.claims import live_check
from eval_harness.claims.demo import DATASET, _mock_chat
from eval_harness.claims.experiment import _MockExtractor
from eval_harness.claims.extraction import SourceDocument


@pytest.fixture
def offline(monkeypatch):
    """真实 SDK 走内存传输。既不读真实密钥，也不连接远端。"""
    monkeypatch.setenv("DASHSCOPE_API_KEY", "offline-test-key")
    monkeypatch.setenv("DASHSCOPE_BASE_URL", "https://example.invalid/v1")
    case = json.loads(DATASET.read_text(encoding="utf-8").splitlines()[2])
    extractor = _MockExtractor([SourceDocument(**doc) for doc in case["input"]["documents"]])
    requests = []

    def install(*, timeouts=False, wrong_field=False, no_usage=False, fail_query=False):
        def respond(request):
            body = json.loads(request.content)
            requests.append(body)
            messages = body["messages"]
            if len(messages) == 1:
                if timeouts and requests.count(body) == 1:
                    raise httpx.ReadTimeout("offline", request=request)
                content = extractor.generate(messages[0]["content"])
                message = {"role": "assistant", "content": content}
                finish = "stop"
            else:
                if fail_query and len(requests) == 4:
                    return httpx.Response(500, json={"error": "offline"})
                if wrong_field and messages[1]["content"] == "费用明细合计是多少？":
                    messages[1]["content"] = "个人支付是多少？"
                choice = _mock_chat(**body).choices[0]
                message = choice.message.model_dump(exclude_none=True)
                finish = choice.finish_reason
            result = {"choices": [{"message": message, "finish_reason": finish, "index": 0}]}
            if not no_usage:
                result["usage"] = {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}
            return httpx.Response(200, json=result)

        monkeypatch.setattr(live_check, "DefaultHttpxClient", lambda **kwargs: httpx.Client(
            transport=httpx.MockTransport(respond), **kwargs
        ))
        return requests
    return install


def test_paid_check_requires_opt_in_and_new_file(monkeypatch, tmp_path):
    client = Mock()
    monkeypatch.setattr(live_check, "LLMSystem", client)
    with pytest.raises(SystemExit):
        live_check.main([])
    output = tmp_path / "old.json"
    output.write_text("old", encoding="utf-8")
    with pytest.raises(SystemExit):
        live_check.main(["--allow-paid-api", "--output", str(output)])
    client.assert_not_called()
    assert output.read_text(encoding="utf-8") == "old"


def test_report_uses_sdk_usage_and_never_sends_gold(offline, tmp_path):
    requests = offline()
    path = tmp_path / "report.json"
    live_check.main(["--allow-paid-api", "--model", "mock", "--output", str(path)])
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["passed"] and report["score"]["task_success"]
    assert report["request_count"] == len(requests) == 5
    assert report["total_tokens"] == 60 and report["elapsed_seconds"] >= 0
    assert [r["stage"] for r in report["requests"]] == ["extraction"] * 3 + ["tool_selection"] * 2
    assert "620" not in json.dumps(requests[3:])
    assert report["queries"][1]["reply"]["answer"] == "材料 C 第 2 行原文为「费用合计 620.00 元」。"
    assert "offline-test-key" not in json.dumps(report)
    assert "AMOUNT_MISMATCH" not in json.dumps(requests)
    assert "claim-003" not in json.dumps(requests)


def test_each_document_times_out_once(offline):
    requests = offline(timeouts=True)
    report = live_check.run_check("mock")
    assert report["passed"]
    assert report["request_count"] == len(requests) == 8
    assert report["total_tokens"] is None


def test_budget_stops_eleventh_attempt_before_send():
    meter = live_check._Meter()
    request = httpx.Request("POST", "https://example.invalid", json={"messages": [{"role": "user"}]})
    for _ in range(10):
        meter.before_send(request)
    with pytest.raises(RuntimeError, match="limit"):
        meter.before_send(request)


def test_same_amount_from_wrong_field_is_not_a_pass(offline):
    offline(wrong_field=True)
    report = live_check.run_check("mock")
    first, second = report["queries"]
    assert first["passed"] and not report["passed"]
    assert second["reply"]["evidence"] is None
    assert second["reply"]["error"] == "field_mismatch"
    assert second["reply"]["diagnostics"]["selected"] == "invoice.personal_payment"
    assert second["expected_field"] == "expense_details.total_amount"
    assert not second["tool_correct"] and not second["passed"]


def test_missing_usage_is_unknown(offline):
    offline(no_usage=True)
    report = live_check.run_check("mock")
    assert report["total_tokens"] is None
    assert all(r["usage"] is None for r in report["requests"])


def test_api_failure_keeps_stage_and_does_not_replay_query(offline):
    requests = offline(fail_query=True)
    report = live_check.run_check("mock")
    assert not report["passed"] and len(requests) == 5
    assert report["queries"][0]["reply"]["error"] == "tool_selection"
    assert report["requests"][3]["http_status"] == 500
    assert report["queries"][1]["passed"]
    assert report["total_tokens"] is None
