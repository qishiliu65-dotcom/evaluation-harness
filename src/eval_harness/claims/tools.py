"""每次提交使用独立的查询工具和内存记录，不改变预审结果。"""

from collections import Counter

from pydantic import ValidationError

from .evidence import EvidenceError, verify_evidence
from .extraction import ExtractedDocument, SourceDocument
from .rule_retrieval import RuleRetriever
from .tool_schemas import TOOL_ARGUMENTS, GetFieldEvidenceArgs, SearchRulesArgs


class _Unavailable(Exception):
    """材料或字段不可用。只携带固定的原因代码。"""


class ClaimTools:
    def __init__(
        self,
        application_id: str,
        documents: list[SourceDocument],
        extracted: dict[str, ExtractedDocument],
        retriever: RuleRetriever,
    ):
        if not application_id.strip():
            raise ValueError("application_id must not be blank")
        self.application_id = application_id
        self._documents = tuple(documents)
        self._ids = Counter(doc.document_id for doc in documents)
        self._extracted = {kind: doc.model_copy(deep=True) for kind, doc in extracted.items()}
        self._retriever = retriever
        self.records: list[dict] = []

    def search_rules(self, args: SearchRulesArgs) -> list[dict]:
        """只返回正分候选。空列表表示检索完成但没有命中。"""
        return [
            {"rule_id": hit.chunk.id, "text": hit.chunk.text, "score": hit.score}
            for hit in self._retriever.retrieve(args.query)
        ]

    def get_field_evidence(self, args: GetFieldEvidenceArgs) -> dict:
        kind, name = args.field_path.split(".")
        matches = [doc for doc in self._documents if doc.document_type == kind]
        if not matches:
            raise _Unavailable("document_missing")
        if len(matches) > 1 or self._ids[matches[0].document_id] > 1:
            raise _Unavailable("duplicate_document")
        if kind not in self._extracted:
            raise _Unavailable("extraction_unavailable")

        # 抽取结果与已核验结果共用一个类型，读取前必须和本次原文核对。
        verified = verify_evidence(matches[0], self._extracted[kind])
        field = getattr(verified.fields, name)
        if field is None:
            raise _Unavailable("field_missing")
        return {
            "field_path": args.field_path,
            "document_id": verified.document_id,
            **field.model_dump(),
        }

    def execute_tool(self, tool_name: str, arguments: object) -> dict:
        """只调度已声明的工具。参数由上层从 JSON 解析为 Python 对象。"""
        if not isinstance(tool_name, str) or tool_name not in TOOL_ARGUMENTS:
            return self._record(None, error="unknown_tool")
        try:
            args = TOOL_ARGUMENTS[tool_name].model_validate(arguments)
        except ValidationError:
            return self._record(tool_name, error="invalid_arguments")

        if isinstance(args, SearchRulesArgs):
            hits = self.search_rules(args)
            return self._record(tool_name, result=hits, rule_ids=[h["rule_id"] for h in hits])
        if isinstance(args, GetFieldEvidenceArgs):
            try:
                evidence = self.get_field_evidence(args)
            except _Unavailable as exc:
                return self._record(tool_name, error=str(exc), field_path=args.field_path)
            except EvidenceError as exc:
                return self._record(tool_name, error=exc.code, field_path=args.field_path)
            return self._record(tool_name, result=evidence, field_path=args.field_path)
        return self._record(tool_name, error="unknown_tool")

    def _record(self, tool_name: str | None, *, result=None, error=None, **summary) -> dict:
        """只留摘要，避免在记录中复制材料原文或自由输入的查询文本。"""
        record = {
            "application_id": self.application_id,
            "tool_name": tool_name,
            "success": error is None,
            "error": error,
        }
        self.records.append({**record, **summary})
        return {**record, "result": result}
