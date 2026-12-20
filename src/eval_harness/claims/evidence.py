"""核对单份模拟材料的抽取证据。只支持一行一个带标签的字段。"""

import re

from ..systems import SystemUnderTest
from .extraction import ExtractedDocument, SourceDocument, extract_document


# 同名的 total_amount 在发票和明细上有不同的原文标签。
FIELD_LABELS = {
    "visit_record": {"visit_type": ("就诊类型",)},
    "invoice": {
        "total_amount": ("费用总额", "发票费用总额"),
        "insurance_payment": ("医保支付",),
        "personal_payment": ("个人支付",),
    },
    "expense_details": {"total_amount": ("费用合计", "费用明细合计")},
}


class EvidenceError(Exception):
    """报告失败位置和原因，不在异常摘要中附带材料原文。"""

    def __init__(
        self,
        document_id: str,
        code: str,
        field_name: str | None = None,
        line_number: int | None = None,
    ):
        self.document_id = document_id
        self.code = code
        self.field_name = field_name
        self.line_number = line_number
        super().__init__(
            f"Evidence failed: document={document_id}, field={field_name}, "
            f"line={line_number}, code={code}"
        )


def _index_fields(document_type: str, lines: list[str]) -> dict[str, dict[int, str]]:
    """按字段名和行号索引完整值。分隔符可以是空白或中英文冒号。"""
    labels = {"visit_id": ("就诊号", "就诊编号"), **FIELD_LABELS[document_type]}
    index: dict[str, dict[int, str]] = {name: {} for name in labels}
    for number, line in enumerate(lines, start=1):
        # 先分离标签，再判空，避免把空字段的冒号当成值。
        parts = re.split(r"\s*[:：]\s*|\s+", line.strip(), maxsplit=1)
        if len(parts) != 2 or not parts[1]:
            continue
        label, value = parts
        for name, aliases in labels.items():
            if label in aliases:
                index[name][number] = value
    return index


def verify_evidence(
    document: SourceDocument, extracted: ExtractedDocument
) -> ExtractedDocument:
    """全部引用通过后返回抽取结果。核验的是原文支持性，金额合法性另由 R3 检查。"""
    doc_id = document.document_id
    if extracted.document_id != doc_id:
        raise EvidenceError(doc_id, "document_id_mismatch")
    if extracted.document_type != document.document_type:
        raise EvidenceError(doc_id, "document_type_mismatch")

    lines = document.text.splitlines()
    index = _index_fields(document.document_type, lines)
    verified_count = 0
    for name, field in extracted.fields:
        candidates = index[name]
        if field is None:
            # 原文有这个字段时，模型不能通过返回 null 跳过核验。
            if candidates:
                raise EvidenceError(doc_id, "field_omitted", name, min(candidates))
            continue

        number = field.line_number
        if not 1 <= number <= len(lines):
            raise EvidenceError(doc_id, "line_out_of_range", name, number)
        if lines[number - 1] != field.raw_text:
            raise EvidenceError(doc_id, "raw_text_mismatch", name, number)
        if number not in candidates:
            raise EvidenceError(doc_id, "field_not_supported", name, number)
        if candidates[number] != field.value:
            raise EvidenceError(doc_id, "value_mismatch", name, number)
        if len(set(candidates.values())) > 1:
            raise EvidenceError(doc_id, "conflicting_values", name, number)
        verified_count += 1

    if not verified_count:
        raise EvidenceError(doc_id, "no_evidence")
    return extracted


def extract_verified_document(
    document: SourceDocument, llm: SystemUnderTest
) -> ExtractedDocument:
    """单次抽取后立即核验。任何失败都中断返回，不自动改写模型的值。"""
    extracted = extract_document(document, llm)
    return verify_evidence(document, extracted)
