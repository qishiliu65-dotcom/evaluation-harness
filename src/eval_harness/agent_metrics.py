import json
from collections import Counter


def compute_tool_selection_accuracy(
    expected_tool_calls: list[dict],
    actual_tool_calls: list[dict],
) -> float:
    """
    计算单条 Case 的工具选择正确性。

    规则：
    1. 只比较工具名称及调用次数。
    2. 不考虑调用顺序。
    3. 双方都没有工具调用时，返回 1.0。
    4. 不比较参数、调用 ID、执行结果或最终回答。

    返回：
        1.0：工具名称及调用次数完全匹配。
        0.0：不匹配。

    前提：
        每条调用记录都包含字符串类型的 tool_name。
    """

    # Counter 记录每种工具出现的次数。
    #
    # 例如两次加法调用会得到：
    # Counter({"add_numbers": 2})
    #
    # 与 set 不同，Counter 不会丢失重复调用次数。
    expected_counts = Counter(
        call["tool_name"]
        for call in expected_tool_calls
    )

    actual_counts = Counter(
        call["tool_name"]
        for call in actual_tool_calls
    )

    # Counter 比较不依赖原始列表顺序。
    if expected_counts == actual_counts:
        return 1.0

    return 0.0


def compute_argument_accuracy(
    expected_tool_calls: list[dict],
    actual_tool_calls: list[dict],
) -> float:
    """
    计算单条 Case 的严格参数匹配结果。

    规则：
    1. 工具选择必须完全正确，否则返回 0.0。
    2. 比较完整的“工具名称 + 参数”多重集合。
    3. 不考虑工具调用顺序，也不考虑参数字典的键顺序。
    4. 保留重复调用次数。
    5. 实际参数必须是可序列化为标准 JSON 的字典。
    6. 双方都没有调用工具时，返回 1.0。

    参数规范化：
        使用排序后的紧凑 JSON 字符串。
        不进行字符串转数字、参数交换或数值类型转换。
        因此本版本中 12 与 12.0 会被视为不同表示。

    返回：
        1.0：所有工具及参数严格匹配。
        0.0：工具选择错误，或任意实际参数不匹配、不合法。

    异常：
        ValueError：Gold 参数不是字典。
        TypeError / ValueError：Gold 参数不能序列化为标准 JSON。

    注意：
        Gold 无效属于评测数据问题，不应算成模型参数错误。
    """

    # 1. 检查 Gold 参数，并构造规范化的匹配项。
    expected_items: list[tuple[str, str]] = []

    for call in expected_tool_calls:
        arguments = call["arguments"]

        # Gold 应事先人工校验。
        # 如果 Gold 本身不合法，明确报错，避免生成错误评测结论。
        if not isinstance(arguments, dict):
            raise ValueError(
                "Expected tool arguments must be a dictionary"
            )

        arguments_json = json.dumps(
            arguments,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )

        # 工具名称与其参数必须绑定比较。
        expected_items.append(
            (call["tool_name"], arguments_json)
        )

    # 2. 工具名称或调用次数不匹配时，参数指标直接为 0。
    selection_accuracy = compute_tool_selection_accuracy(
        expected_tool_calls,
        actual_tool_calls,
    )

    if selection_accuracy == 0.0:
        return 0.0

    # 3. 构造实际调用的规范化匹配项。
    actual_items: list[tuple[str, str]] = []

    for call in actual_tool_calls:
        # JSON 解析失败时，run_agent 保存的 arguments 是 None。
        # 使用 get()，也将实际记录缺少参数字段视为参数不正确。
        arguments = call.get("arguments")

        if not isinstance(arguments, dict):
            return 0.0

        # 只捕获参数序列化错误。
        # 非 JSON 数据、NaN、Infinity 等不能作为合法匹配项。
        try:
            arguments_json = json.dumps(
                arguments,
                sort_keys=True,
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            )
        except (TypeError, ValueError):
            return 0.0

        actual_items.append(
            (call["tool_name"], arguments_json)
        )

    # 4. 比较完整调用的多重集合。
    #
    # 不受调用顺序影响，但每个匹配项出现的次数必须相同。
    # 两边都是空列表时，两个 Counter 相等，返回 1.0。
    if Counter(expected_items) == Counter(actual_items):
        return 1.0

    return 0.0