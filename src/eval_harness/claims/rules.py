from decimal import localcontext

from .models import AmountField, AmountIssue, AmountStatus, IssueCode


REQUIRED_DOCUMENTS = ("visit_record", "invoice", "expense_details")

AMOUNT_ERRORS = {
    AmountStatus.MISSING: IssueCode.MISSING_AMOUNT,
    AmountStatus.UNREADABLE: IssueCode.UNREADABLE_AMOUNT,
    AmountStatus.INVALID: IssueCode.INVALID_AMOUNT,
}


def check_missing_documents(submitted_documents: list[str]) -> list[str]:
    """R1：按门诊必需材料清单的顺序返回缺少的材料。"""
    submitted = set(submitted_documents)
    return [doc for doc in REQUIRED_DOCUMENTS if doc not in submitted]


def check_amounts(
    invoice_total: AmountField,
    details_total: AmountField,
) -> list[AmountIssue]:
    """核对同一次就诊的两份已提交材料。先收集字段异常，再比较金额。"""
    issues = []
    for field, amount in (
        ("invoice.total_amount", invoice_total),
        ("expense_details.total_amount", details_total),
    ):
        if amount.status != AmountStatus.VALID:
            code = AMOUNT_ERRORS[amount.status]
            issues.append(AmountIssue(code=code, fields=(field,)))

    if issues:
        return issues

    invoice = invoice_total.value
    details = details_total.value
    if invoice is None or details is None:
        raise ValueError("VALID amounts must have numeric values")
    if invoice == details:
        return []

    # 两个非负金额最多有两位小数，局部精度需容纳全部整数位和两位小数。
    with localcontext() as ctx:
        ctx.prec = max(ctx.prec, invoice.adjusted() + 3, details.adjusted() + 3)
        difference = abs(invoice - details)

    return [
        AmountIssue(
            code=IssueCode.AMOUNT_MISMATCH,
            fields=("invoice.total_amount", "expense_details.total_amount"),
            difference=difference,
        )
    ]
