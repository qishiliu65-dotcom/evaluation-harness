import json
from pathlib import Path

from .agent_errors import AgentAPIError
from .agent_metrics import (
    compute_tool_selection_accuracy,
    compute_argument_accuracy,
)
from .agent_pipeline import run_agent
from .systems import LLMSystem


def run_agent_experiment(cases: list[dict], llm: LLMSystem) -> dict:
    """
    批量运行 Agent，计算工具选择和参数严格匹配指标。

    API 失败的 Case 保留记录，两个指标均记为 0。
    所有 Case 都计入汇总分母。
    其他异常继续向外抛出，不隐藏潜在代码或数据问题。

    当前不评估最终答案质量，也不保存 JSON 文件。
    """

    # 1. 拒绝空数据集，避免后面计算平均值时除以零。
    if not cases:
        raise ValueError("Agent cases must not be empty")

    # 2. 保存每道题的评测记录。
    case_results: list[dict] = []

    # 3. 按数据集顺序逐题处理。
    for case in cases:
        case_id = case["case_id"]
        user_input = case["input"]
        category = case["category"]
        expected_tool_calls = case["expected_tool_calls"]

        # 4. 只将用户问题传给 Agent，不传入 Gold。
        try:
            report = run_agent(
                user_input=user_input,
                llm=llm,
            )

        # 5. API 请求失败时，记录失败阶段。
        except AgentAPIError as exc:
            case_result = {
                "case_id": case_id,
                "category": category,
                "status": "failed",
                "tool_selection_accuracy": 0.0,
                "argument_accuracy": 0.0,
                "final_answer": None,
                "tool_calls": None,
                "error": {
                    "type": type(exc).__name__,
                    "stage": exc.stage,
                },
            }

        # 6. Agent 正常返回后，计算指标。
        else:
            actual_tool_calls = report["tool_calls"]

            selection_score = compute_tool_selection_accuracy(
                expected_tool_calls=expected_tool_calls,
                actual_tool_calls=actual_tool_calls,
            )

            argument_score = compute_argument_accuracy(
                expected_tool_calls=expected_tool_calls,
                actual_tool_calls=actual_tool_calls,
            )

            # 7. 保存正常返回的 Case 及其评测结果。
            case_result = {
                "case_id": case_id,
                "category": category,
                "status": "completed",
                "tool_selection_accuracy": selection_score,
                "argument_accuracy": argument_score,
                "final_answer": report["final_answer"],
                "tool_calls": actual_tool_calls,
                "error": None,
            }

        # 8. 无论正常返回还是 API 失败，都保留这道题。
        case_results.append(case_result)

    # 9. 汇总分母使用全部题目数量。
    case_count = len(cases)

    # 10. 计算工具选择准确率。
    mean_selection_accuracy = sum(
        result["tool_selection_accuracy"]
        for result in case_results
    ) / case_count

    # 11. 计算整条 Case 的参数严格匹配准确率。
    mean_argument_accuracy = sum(
        result["argument_accuracy"]
        for result in case_results
    ) / case_count

    # 12. 统计正常返回的 Case 数量。
    completed_count = sum(
        1
        for result in case_results
        if result["status"] == "completed"
    )

    # 13. 统计 API 失败数量和运行完成率。
    failed_count = case_count - completed_count
    completion_rate = completed_count / case_count

    # 14. 构造实验汇总，并说明评分约定。
    summary = {
        "case_count": case_count,
        "completed_count": completed_count,
        "failed_count": failed_count,
        "completion_rate": completion_rate,
        "tool_selection_accuracy": mean_selection_accuracy,
        "argument_accuracy": mean_argument_accuracy,
        "api_failure_scoring": "zero_for_both_metrics",
        "answer_evaluation": {
            "status": "not_evaluated",
        },
    }

    # 15. 返回汇总信息和完整的逐题结果。
    return {
        "summary": summary,
        "case_results": case_results,
    }

def load_agent_cases(path: str) -> list[dict]:
    """加载 Agent JSONL 数据集，检查基本结构并保留原始顺序。"""

    # 每条 Case 必须包含这些字段。
    required_fields = {
        "case_id",
        "input",
        "expected_tool_calls",
        "expected_answer",
        "category",
    }

    # 保存检查通过的题目，保留文件中的顺序。
    cases: list[dict] = []

    # 保存已经出现过的编号，用于检查重复。
    seen_ids: set[str] = set()

    with open(path, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            # 空行或只有空白字符的行不作为题目处理。
            if not line.strip():
                continue

            # 1. 将当前行的 JSON 文本解析为 Python 数据。
            try:
                case = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at line {line_number}"
                ) from exc

            # 2. 每行必须是 JSON 对象，解析后对应 Python 字典。
            if not isinstance(case, dict):
                raise ValueError(
                    f"Case at line {line_number} must be a JSON object"
                )

            # 3. 集合差集：找出当前 Case 缺少的字段。
            missing_fields = required_fields - set(case)

            if missing_fields:
                raise ValueError(
                    f"Missing fields at line {line_number}: "
                    f"{sorted(missing_fields)}"
                )

            # 4. 编号必须是非空白字符串。
            case_id = case["case_id"]

            if not isinstance(case_id, str) or not case_id.strip():
                raise ValueError(
                    f"case_id at line {line_number} "
                    "must be a non-empty string"
                )

            # 5. 编号不能重复。
            if case_id in seen_ids:
                raise ValueError(
                    f"Duplicate case_id at line {line_number}: "
                    f"{case_id}"
                )

            # 6. 检查通过后，登记编号并保存题目。
            seen_ids.add(case_id)
            cases.append(case)

    # 文件为空或全部是空白行时，拒绝加载。
    if not cases:
        raise ValueError("Agent cases must not be empty")

    return cases


def save_agent_experiment(report: dict, output_path: str) -> None:
    """将报告保存为 JSON，拒绝覆盖已有文件，不修改原报告。"""

    # 先完成序列化。
    # 不支持的对象会抛出 TypeError；
    # NaN、Infinity 等非标准 JSON 数值会抛出 ValueError。
    content = json.dumps(
        report,
        ensure_ascii=False,
        indent=2,
        allow_nan=False,
    )

    # 将字符串路径转换为 Path 对象。
    path = Path(output_path)

    # 如果父目录不存在，自动创建。
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # "x" 表示独占创建。
    # 如果目标文件已经存在，会抛出 FileExistsError。
    with path.open("x", encoding="utf-8") as file:
        file.write(content)