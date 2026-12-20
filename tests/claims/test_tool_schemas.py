import json

import pytest
from pydantic import ValidationError

from eval_harness.claims.extraction import FIELD_MODELS
from eval_harness.claims.tool_schemas import (
    CLAIM_TOOLS,
    TOOL_ARGUMENTS,
    GetFieldEvidenceArgs,
    SearchRulesArgs,
)


def test_claim_tools_publish_only_the_two_lookup_schemas():
    tools = json.loads(json.dumps(CLAIM_TOOLS))
    assert len(tools) == 2
    assert {tool["function"]["name"] for tool in tools} == set(TOOL_ARGUMENTS) == {
        "search_rules", "get_field_evidence"
    }
    for tool in tools:
        assert tool["type"] == "function"
        function = tool["function"]
        schema = function["parameters"]
        assert schema == TOOL_ARGUMENTS[function["name"]].model_json_schema()
        assert schema["additionalProperties"] is False
        assert schema["required"] == list(schema["properties"])


def test_search_rules_accepts_chinese_question():
    query = "门诊缺少费用明细怎么办？"
    assert SearchRulesArgs(query=query).query == query


def test_evidence_paths_match_current_extraction_fields():
    paths = GetFieldEvidenceArgs.model_json_schema()["properties"]["field_path"]["enum"]
    assert set(paths) == {
        f"{kind}.{field}"
        for kind, model in FIELD_MODELS.items()
        for field in model.model_fields
    }
    for path in paths:
        assert GetFieldEvidenceArgs(field_path=path).field_path == path


@pytest.mark.parametrize("query", ["", " \t\n", None, 680, ["门诊"]])
def test_search_rules_rejects_invalid_text(query):
    with pytest.raises(ValidationError):
        SearchRulesArgs(query=query)


@pytest.mark.parametrize("path", [
    "total_amount", "visit_record.total_amount", "expense_details.personal_payment",
    "invoice.unknown", "../invoice", None,
])
def test_evidence_rejects_ambiguous_or_unknown_paths(path):
    with pytest.raises(ValidationError):
        GetFieldEvidenceArgs(field_path=path)


@pytest.mark.parametrize(("name", "arguments"), [
    ("search_rules", {}),
    ("search_rules", {"query": "门诊", "status": "READY"}),
    ("get_field_evidence", {}),
    ("get_field_evidence", {"field_path": "invoice.total_amount", "application_id": "M-018"}),
    ("get_field_evidence", {"field_path": "invoice.total_amount", "value": "680.00"}),
])
def test_tool_rejects_missing_or_extra_arguments(name, arguments):
    with pytest.raises(ValidationError):
        TOOL_ARGUMENTS[name].model_validate(arguments)
