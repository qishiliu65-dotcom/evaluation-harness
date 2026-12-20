import re
from decimal import Decimal

from .models import AmountField, AmountStatus


def parse_amount(raw_text: str | None) -> AmountField:
    """解析单个金额字段，保留原文，不推测模糊数字或舍入多余小数。"""
    if raw_text is not None and not isinstance(raw_text, str):
        raise TypeError("raw_text must be a string or None")

    text = raw_text.strip() if raw_text is not None else ""
    if not text:
        return AmountField(raw_text=raw_text, value=None, status=AmountStatus.MISSING)
    if "□" in text:
        return AmountField(raw_text=raw_text, value=None, status=AmountStatus.UNREADABLE)

    match = re.fullmatch(r"([0-9]+(?:\.[0-9]{1,2})?)(?:[ \t]*元)?", text)
    if match is None:
        return AmountField(raw_text=raw_text, value=None, status=AmountStatus.INVALID)

    return AmountField(
        raw_text=raw_text,
        value=Decimal(match.group(1)),
        status=AmountStatus.VALID,
    )
