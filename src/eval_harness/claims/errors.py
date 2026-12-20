"""单份材料抽取失败时，向上层报告可追踪的原因。"""


class ExtractionError(Exception):
    """异常摘要只记录材料编号、错误代码和尝试次数，原异常由 __cause__ 保留。"""

    def __init__(self, document_id: str, code: str, attempts: int):
        self.document_id = document_id
        self.code = code
        self.attempts = attempts
        super().__init__(
            f"Extraction failed: document={document_id}, code={code}, attempts={attempts}"
        )
