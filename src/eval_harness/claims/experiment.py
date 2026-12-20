"""从仓库根目录执行 python -m eval_harness.claims.experiment，离线评测材料预审。"""

import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path

from .extraction import FIELD_MODELS, SourceDocument, build_extraction_prompt
from .metrics import score_case, summarize_scores
from .text_pipeline import review_claim_texts


DATASET = Path("data/claims/review_dev_v0.1.jsonl")


class _MockExtractor:
    """只识别模拟材料中以空白分隔的标签和值，不读取案例编号或标准答案。"""

    def __init__(self, documents: list[SourceDocument]):
        self.documents = {build_extraction_prompt(doc): doc for doc in documents}

    def generate(self, input_text: str) -> str:
        doc = self.documents[input_text]
        names = {
            "就诊号": "visit_id", "就诊类型": "visit_type",
            "费用总额": "total_amount", "费用合计": "total_amount",
            "医保支付": "insurance_payment", "个人支付": "personal_payment",
        }
        fields = dict.fromkeys(FIELD_MODELS[doc.document_type].model_fields)
        for number, raw in enumerate(doc.text.splitlines(), start=1):
            parts = raw.split(maxsplit=1)
            if len(parts) == 2 and names.get(parts[0]) in fields:
                fields[names[parts[0]]] = {
                    "value": parts[1].strip(), "line_number": number, "raw_text": raw,
                }
        return json.dumps(fields, ensure_ascii=False)


def run_experiment(dataset: Path = DATASET) -> dict:
    # 对实际解析的同一份字节计算指纹，避免运行中重新读取已变化的文件。
    content = dataset.read_bytes()
    results = []
    seen = set()
    for line_no, line in enumerate(content.decode("utf-8-sig").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            case = json.loads(line)
            case_id = case["case_id"]
            if not isinstance(case_id, str) or not case_id.strip() or case_id in seen:
                raise ValueError("Invalid or duplicate case_id")
            seen.add(case_id)
            data = case["input"]
            if not isinstance(data["application_id"], str) or not isinstance(data["documents"], list):
                raise ValueError("Expected a string application_id and a list of documents")
            docs = [SourceDocument.model_validate(doc) for doc in data["documents"]]
            actual = review_claim_texts(data["application_id"], docs, _MockExtractor(docs))
            score = score_case(case, actual)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{dataset}:{line_no} - {exc}") from exc

        results.append({
            **score, "expected": case["expected"], "actual": actual.model_dump(mode="json"),
        })

    if not results:
        raise ValueError("Empty claim dataset")
    return {
        "experiment": "M6.9.3 review_claim_texts",
        "mode": "offline_mock",
        "dataset": dataset.as_posix(),
        "dataset_sha256": sha256(content).hexdigest(),
        "summary": summarize_scores(results),
        "case_results": results,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--output", type=Path, help="指定新的 JSON 报告路径")
    args = parser.parse_args(argv)
    report = run_experiment(args.dataset)
    output = args.output or Path("results/claims") / f"{args.dataset.stem}_mock.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    try:
        with output.open("x", encoding="utf-8") as file:
            file.write(text)
    except FileExistsError:
        if output.read_text(encoding="utf-8") != text:
            parser.error(f"{output} 已有不同内容，请用 --output 指定新路径")

    print(f"离线 Mock 预审 | {len(report['case_results'])} 个案例")
    for name, value in report["summary"].items():
        if isinstance(value, dict):
            rate = f"{value['rate']:.1%}" if value["rate"] is not None else "N/A"
            print(f"{name}  {value['numerator']}/{value['denominator']}  {rate}")
        else:
            print(f"{name}  {value}")
    for row in report["case_results"]:
        if not row["task_success"]:
            print(f"FAIL {row['case_id']}  {', '.join(row['errors'])}")
    print(f"报告  {output}")


if __name__ == "__main__":
    # Windows 管道下 Python 可能默认使用 GBK，和 UTF-8 终端不一致。
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    main()
