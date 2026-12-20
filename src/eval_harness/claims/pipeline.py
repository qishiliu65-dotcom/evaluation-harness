"""模拟门诊预审。只使用本次申请的结构化字段，每次调用都重新检查。"""

from .amounts import parse_amount
from .models import (
    AmountStatus,
    ClaimApplication,
    FieldEvidence,
    IssueCode,
    ProcessingEvidence,
    ReviewIssue,
    ReviewResult,
    ReviewStatus,
    SubmissionEvidence,
)
from .rules import AMOUNT_ERRORS, check_amounts, check_missing_documents


DOCUMENT_NAMES = {
    "visit_record": "就诊记录",
    "invoice": "发票",
    "expense_details": "费用明细",
}
AMOUNT_LABELS = {
    "invoice.total_amount": "发票费用总额",
    "expense_details.total_amount": "明细费用合计",
}
AMOUNT_REASONS = {
    IssueCode.MISSING_AMOUNT: "缺失",
    IssueCode.UNREADABLE_AMOUNT: "无法辨认",
    IssueCode.INVALID_AMOUNT: "格式或数值无效",
}


def _check_visits(application: ClaimApplication) -> list[ReviewIssue]:
    """R4 只比较各材料上的就诊号，申请编号不参与比较。"""
    issues = []
    record = application.visit_record
    documents = {"A": record, "B": application.invoice, "C": application.expense_details}
    blank, known = [], []
    for key, doc in documents.items():
        if doc is None:
            continue
        item = FieldEvidence(document_id=key, field_name="visit_id", raw_text=doc.visit_id)
        if doc.visit_id.strip():
            known.append(item)
        else:
            blank.append(item)
    if blank:
        issues.append(
            ReviewIssue(
                code=IssueCode.MISSING_VISIT_ID,
                rule_id="R4",
                description="已提交材料的就诊号为空，请核实。",
                evidence=blank,
            )
        )
    if len({item.raw_text for item in known}) > 1:
        issues.append(
            ReviewIssue(
                code=IssueCode.VISIT_ID_MISMATCH,
                rule_id="R4",
                description="各材料的就诊号不一致，请核实材料归属。",
                evidence=known,
            )
        )
    if record is not None and record.visit_type not in {"outpatient", "门诊"}:
        visit_type = FieldEvidence(
            document_id="A", field_name="visit_type", raw_text=record.visit_type
        )
        issues.append(
            ReviewIssue(
                code=IssueCode.UNSUPPORTED_VISIT_TYPE,
                rule_id="SCOPE",
                description="无法确认属于门诊申请，请核实就诊类型。",
                evidence=[visit_type],
            )
        )
    return issues


def _check_totals(application: ClaimApplication) -> list[ReviewIssue]:
    invoice = application.invoice
    details = application.expense_details
    amounts = {}
    evidence = {}
    issues = []
    # R3 检查所有已交材料。没有交文件时只报 R1，不能再报字段缺失。
    for field, doc_id, doc in (
        ("invoice.total_amount", "B", invoice),
        ("expense_details.total_amount", "C", details),
    ):
        if doc is None:
            continue
        amount = parse_amount(doc.total_amount)
        amounts[field] = amount
        evidence[field] = FieldEvidence(
            document_id=doc_id, field_name="total_amount", raw_text=doc.total_amount
        )
        if amount.status != AmountStatus.VALID:
            code = AMOUNT_ERRORS[amount.status]
            issues.append(
                ReviewIssue(
                    code=code,
                    rule_id="R3",
                    description=AMOUNT_LABELS[field] + AMOUNT_REASONS[code],
                    evidence=[evidence[field]],
                )
            )

    # R2 只比较能确认属于同次就诊的发票和明细。
    if issues or invoice is None or details is None:
        return issues
    if not invoice.visit_id.strip() or invoice.visit_id != details.visit_id:
        return issues

    mismatches = check_amounts(
        amounts["invoice.total_amount"], amounts["expense_details.total_amount"]
    )
    for mismatch in mismatches:
        issues.append(
            ReviewIssue(
                code=mismatch.code,
                rule_id="R2",
                description=f"发票费用总额与明细费用合计相差 {mismatch.difference:.2f} 元。",
                evidence=[evidence[field] for field in mismatch.fields],
            )
        )
    return issues


def review_claim(
    application: ClaimApplication, *, processing_issues: list[ReviewIssue] | None = None
) -> ReviewResult:
    """先收集全部问题，再按人工复核、补件、进入下一环节的顺序分流。"""
    # 已收但处理失败的材料也计入 R1，不能用它们执行金额或就诊号核对。
    received = set(application.submitted_documents())
    for issue in processing_issues or []:
        for item in issue.evidence:
            if not isinstance(item, ProcessingEvidence):
                raise ValueError("Expected processing failures only")
            received.add(item.document_type)
    submitted = [name for name in DOCUMENT_NAMES if name in received]
    missing = check_missing_documents(submitted)
    issues = []
    reminder = ""
    if missing:
        names = "、".join(DOCUMENT_NAMES[name] for name in missing)
        reminder = f"请补交{names}。"
        issues.append(
            ReviewIssue(
                code=IssueCode.MISSING_DOCUMENT,
                rule_id="R1",
                description=f"缺少{names}。",
                evidence=[SubmissionEvidence(submitted_documents=submitted)],
            )
        )

    issues.extend(processing_issues or [])
    issues.extend(_check_visits(application))
    issues.extend(_check_totals(application))

    if any(issue.code != IssueCode.MISSING_DOCUMENT for issue in issues):
        status = ReviewStatus.MANUAL_REVIEW
        message = "请人工复核所列问题。" + reminder
    elif missing:
        status = ReviewStatus.NEED_DOCUMENTS
        message = reminder
    else:
        status = ReviewStatus.READY
        message = "材料齐全，就诊号和金额核对一致，可进入下一审核环节。"

    return ReviewResult(
        application_id=application.application_id,
        status=status,
        missing_documents=missing,
        issues=issues,
        message=message,
    )
