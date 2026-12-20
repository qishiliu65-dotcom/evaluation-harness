"""从虚构中文材料到预审结果。每次调用使用本次提交的完整材料清单。"""

from collections import Counter

from ..systems import SystemUnderTest
from .errors import ExtractionError
from .evidence import EvidenceError, extract_verified_document
from .extraction import ExtractedDocument, SourceDocument
from .models import (
    ClaimApplication,
    Evidence,
    FieldEvidence,
    IssueCode,
    ProcessingEvidence,
    ReviewIssue,
    ReviewResult,
)
from .pipeline import DOCUMENT_NAMES, review_claim
from .rule_retrieval import RuleRetriever
from .tools import ClaimTools


# 手工预审使用 A/B/C 标识材料位置，文本输入的真实文档编号可以不同。
SLOTS = {"visit_record": "A", "invoice": "B", "expense_details": "C"}


def _to_application(
    application_id: str, verified: dict[str, ExtractedDocument]
) -> ClaimApplication:
    data = {}
    for kind, document in verified.items():
        values = {}
        for name, field in document.fields:
            if field is not None:
                values[name] = field.value
            elif name in {"visit_id", "visit_type"}:
                # 现有 R4 和范围检查使用空字符串表示缺失的必填文本。
                values[name] = ""
            else:
                values[name] = None
        data[kind] = values
    return ClaimApplication(application_id=application_id, **data)


def _attach_sources(result: ReviewResult, verified: dict[str, ExtractedDocument]) -> None:
    """将手工规则的字段快照替换为已核验的原文。缺失字段不虚构行号。"""
    sources = {SLOTS[kind]: doc for kind, doc in verified.items()}
    for issue in result.issues:
        for i, item in enumerate(issue.evidence):
            if not isinstance(item, FieldEvidence):
                continue
            doc = sources[item.document_id]
            field = getattr(doc.fields, item.field_name)
            if field is None:
                issue.evidence[i] = FieldEvidence(
                    document_id=doc.document_id, field_name=item.field_name, raw_text=None
                )
            else:
                issue.evidence[i] = Evidence(
                    document_id=doc.document_id,
                    line_number=field.line_number,
                    raw_text=field.raw_text,
                )


def _failure(
    doc: SourceDocument, code: IssueCode, reason: str, **location
) -> ReviewIssue:
    rule, action = {
        IssueCode.EXTRACTION_FAILED: ("EXTRACTION", "抽取失败"),
        IssueCode.EVIDENCE_FAILED: ("EVIDENCE", "原文证据核验失败"),
        IssueCode.DUPLICATE_DOCUMENT: ("SUBMISSION", "材料编号或类型重复"),
    }[code]
    record = ProcessingEvidence(
        document_id=doc.document_id, document_type=doc.document_type,
        reason=reason, **location,
    )
    return ReviewIssue(
        code=code,
        rule_id=rule,
        description=f"{DOCUMENT_NAMES[doc.document_type]}{action}，请人工核对。",
        evidence=[record],
    )


def _review_with_evidence(
    application_id: str, documents: list[SourceDocument], llm: SystemUnderTest
) -> tuple[ReviewResult, dict[str, ExtractedDocument]]:
    """逐份抽取、核验，再交给已有规则统一分流。单份失败不丢弃其他问题。"""
    if not application_id.strip():
        raise ValueError("application_id must not be blank")

    ids = Counter(doc.document_id for doc in documents)
    kinds = Counter(doc.document_type for doc in documents)
    verified = {}
    failures = []
    for doc in documents:
        # 当前申请模型每种材料只有一个位置，重复时不能擅自选第一份或最后一份。
        if ids[doc.document_id] > 1 or kinds[doc.document_type] > 1:
            reason = "duplicate_id" if ids[doc.document_id] > 1 else "duplicate_type"
            failures.append(_failure(doc, IssueCode.DUPLICATE_DOCUMENT, reason))
            continue
        try:
            verified[doc.document_type] = extract_verified_document(doc, llm)
        except ExtractionError as exc:
            failures.append(
                _failure(doc, IssueCode.EXTRACTION_FAILED, exc.code, attempts=exc.attempts)
            )
        except EvidenceError as exc:
            failures.append(
                _failure(
                    doc, IssueCode.EVIDENCE_FAILED, exc.code,
                    field_name=exc.field_name, reported_line=exc.line_number,
                )
            )

    application = _to_application(application_id, verified)
    result = review_claim(application, processing_issues=failures)
    _attach_sources(result, verified)
    return result, verified


def review_claim_texts(
    application_id: str, documents: list[SourceDocument], llm: SystemUnderTest
) -> ReviewResult:
    """保留批量评测使用的入口，无需创建查询工具。"""
    result, _ = _review_with_evidence(application_id, documents, llm)
    return result


def review_with_tools(
    application_id: str, documents: list[SourceDocument], llm: SystemUnderTest,
    retriever: RuleRetriever,
) -> tuple[ReviewResult, ClaimTools]:
    """每次提交只抽取一次，后续查询复用该次提交中核验通过的材料。"""
    submitted = list(documents)
    result, verified = _review_with_evidence(application_id, submitted, llm)
    return result, ClaimTools(application_id, submitted, verified, retriever)
