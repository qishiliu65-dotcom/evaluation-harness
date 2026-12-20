from decimal import Decimal
from enum import Enum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class AmountStatus(str, Enum):
    VALID = "VALID"
    MISSING = "MISSING"
    UNREADABLE = "UNREADABLE"
    INVALID = "INVALID"


class AmountField(BaseModel):
    """金额解析结果。原文、状态和值作为一个整体保存。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    raw_text: str | None
    value: Decimal | None = Field(strict=True, ge=0, decimal_places=2)
    status: AmountStatus

    @model_validator(mode="after")
    def check_status_and_value(self) -> "AmountField":
        if self.status == AmountStatus.VALID:
            if self.value is None:
                raise ValueError("VALID requires a numeric value")
        elif self.value is not None:
            raise ValueError("Only VALID amounts can have a numeric value")
        return self


class ClaimInput(BaseModel):
    """拒绝未知字段，避免拼写错误被当作材料或字段缺失。"""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class VisitRecord(ClaimInput):
    visit_id: str
    visit_type: str


class Invoice(ClaimInput):
    visit_id: str
    total_amount: str | None = None
    insurance_payment: str | None = None
    personal_payment: str | None = None


class ExpenseDetails(ClaimInput):
    visit_id: str
    total_amount: str | None = None


class ClaimApplication(ClaimInput):
    application_id: str
    visit_record: VisitRecord | None = None
    invoice: Invoice | None = None
    expense_details: ExpenseDetails | None = None

    def submitted_documents(self) -> list[str]:
        """只检查材料是否存在，金额能否辨认由后续规则判断。"""
        documents = []
        if self.visit_record is not None:
            documents.append("visit_record")
        if self.invoice is not None:
            documents.append("invoice")
        if self.expense_details is not None:
            documents.append("expense_details")
        return documents


class ReviewStatus(str, Enum):
    READY = "READY"
    NEED_DOCUMENTS = "NEED_DOCUMENTS"
    MANUAL_REVIEW = "MANUAL_REVIEW"


class IssueCode(str, Enum):
    MISSING_DOCUMENT = "MISSING_DOCUMENT"
    AMOUNT_MISMATCH = "AMOUNT_MISMATCH"
    UNREADABLE_AMOUNT = "UNREADABLE_AMOUNT"
    MISSING_AMOUNT = "MISSING_AMOUNT"
    INVALID_AMOUNT = "INVALID_AMOUNT"
    MISSING_VISIT_ID = "MISSING_VISIT_ID"
    VISIT_ID_MISMATCH = "VISIT_ID_MISMATCH"
    UNSUPPORTED_VISIT_TYPE = "UNSUPPORTED_VISIT_TYPE"
    EXTRACTION_FAILED = "EXTRACTION_FAILED"
    EVIDENCE_FAILED = "EVIDENCE_FAILED"
    DUPLICATE_DOCUMENT = "DUPLICATE_DOCUMENT"


class AmountIssue(BaseModel):
    """字段异常指向一处，金额冲突同时指向发票和费用明细。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    code: IssueCode
    fields: tuple[Literal["invoice.total_amount", "expense_details.total_amount"], ...]
    difference: Decimal | None = Field(
        default=None, strict=True, gt=0, decimal_places=2
    )

    @model_validator(mode="after")
    def check_issue(self) -> "AmountIssue":
        if self.code not in {
            IssueCode.AMOUNT_MISMATCH, IssueCode.MISSING_AMOUNT,
            IssueCode.UNREADABLE_AMOUNT, IssueCode.INVALID_AMOUNT,
        }:
            raise ValueError("Expected an amount issue")
        if self.code == IssueCode.AMOUNT_MISMATCH:
            has_both_fields = len(self.fields) == 2 and len(set(self.fields)) == 2
            if not has_both_fields or self.difference is None:
                raise ValueError("A mismatch requires both fields and a difference")
        elif len(self.fields) != 1 or self.difference is not None:
            raise ValueError("A field error requires one field and no difference")
        return self


# 至少包含一个非空白字符。原文首尾的空格也属于证据，不能删除。
NonBlankText = Annotated[str, Field(pattern=r"\S")]


class Evidence(BaseModel):
    """一处可回查的材料原文，行号从 1 开始。"""

    model_config = ConfigDict(extra="forbid")

    document_id: NonBlankText
    line_number: int = Field(strict=True, ge=1)
    raw_text: NonBlankText


class FieldEvidence(BaseModel):
    """手工结构化输入的字段快照，没有原文行号。"""

    model_config = ConfigDict(extra="forbid")

    document_id: NonBlankText
    field_name: Literal["visit_id", "visit_type", "total_amount"]
    raw_text: str | None


class SubmissionEvidence(BaseModel):
    """缺件时引用实际提交清单，空清单表示一份材料也没交。"""

    model_config = ConfigDict(extra="forbid")

    submitted_documents: list[NonBlankText]


class ProcessingEvidence(BaseModel):
    """处理失败的定位信息。模型声称的行号并非已核验的原文证据。"""

    model_config = ConfigDict(extra="forbid")

    document_id: NonBlankText
    document_type: Literal["visit_record", "invoice", "expense_details"]
    reason: NonBlankText
    attempts: int | None = Field(default=None, ge=1)
    field_name: NonBlankText | None = None
    reported_line: int | None = None


class ReviewIssue(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: IssueCode
    rule_id: NonBlankText
    description: NonBlankText
    evidence: list[Evidence | FieldEvidence | SubmissionEvidence | ProcessingEvidence] = Field(
        min_length=1
    )

    @model_validator(mode="after")
    def check_evidence_type(self) -> "ReviewIssue":
        if self.code == IssueCode.MISSING_DOCUMENT:
            if not all(isinstance(item, SubmissionEvidence) for item in self.evidence):
                raise ValueError("Missing documents require a submission list")
        elif self.code in {
            IssueCode.EXTRACTION_FAILED, IssueCode.EVIDENCE_FAILED, IssueCode.DUPLICATE_DOCUMENT
        }:
            if not all(isinstance(item, ProcessingEvidence) for item in self.evidence):
                raise ValueError("Processing failures require a failure record")
        elif not all(isinstance(item, (Evidence, FieldEvidence)) for item in self.evidence):
            raise ValueError("Expected document excerpts or input fields")
        return self


class ReviewResult(BaseModel):
    """校验预审结果内部是否一致。必检项的执行由业务流程负责。"""

    model_config = ConfigDict(extra="forbid")

    application_id: NonBlankText
    status: ReviewStatus
    missing_documents: list[NonBlankText] = Field(default_factory=list)
    issues: list[ReviewIssue] = Field(default_factory=list)
    message: NonBlankText

    @model_validator(mode="after")
    def check_consistency(self) -> "ReviewResult":
        if self.status == ReviewStatus.READY and (self.missing_documents or self.issues):
            raise ValueError("READY cannot contain missing documents or issues")
        if self.status == ReviewStatus.NEED_DOCUMENTS and not self.missing_documents:
            raise ValueError("NEED_DOCUMENTS requires missing documents")
        if self.status == ReviewStatus.MANUAL_REVIEW and not self.issues:
            raise ValueError("MANUAL_REVIEW requires a reason")

        submissions = [
            item
            for issue in self.issues
            for item in issue.evidence
            if isinstance(item, SubmissionEvidence)
        ]
        if bool(self.missing_documents) != bool(submissions):
            raise ValueError("Missing documents and missing-document issues must agree")
        for submission in submissions:
            if set(self.missing_documents).intersection(submission.submitted_documents):
                raise ValueError("A document cannot be both submitted and missing")
        return self
