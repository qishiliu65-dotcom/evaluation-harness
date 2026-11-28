import math
from .ingestion import load_text_document


def add_numbers(a: float, b: float) -> float:
    # 依次取出参数 a 和 b，同时拿到它们的“名称”和“实际值”。
    for name, value in (("a", a), ("b", b)):
            # isinstance() 用来检查类型, 如果符合指定类型，返回 True；否则返回 False。
            if isinstance(value, bool):
                raise TypeError(f"{name} must not be a boolean")
            if not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be a number")
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
            
    result = float(a + b)
    if not math.isfinite(result):
        raise ValueError("result must be finite")

    return result

from .ingestion import load_text_document


# 白名单：只允许使用这四个 Document ID 访问对应文件。 dict是一个字典 dict[键的类型, 值的类型]
DOCUMENT_PATHS: dict[str, str] = {
    "python-001": "data/rag_docs/python-001.txt",
    "network-001": "data/rag_docs/network-001.txt",
    "database-001": "data/rag_docs/database-001.txt",
    "redis-001": "data/rag_docs/redis-001.txt",
}


def get_document_excerpt(document_id: str) -> str:
    """根据白名单中的 Document ID，读取并返回完整正文。"""

    # 1. 检查参数类型，不接受数字、列表或 None。
    if not isinstance(document_id, str):
        raise TypeError("document_id must be a string")

    # 2. 检查 ID 是否属于允许访问的文档。
    # 未知 ID、任意文件路径和包含 ../ 的输入都会被拒绝。f 表示这是一个 格式化字符串, 允许在字符串中使用{变量名}
    if document_id not in DOCUMENT_PATHS:
        raise ValueError(f"Unknown document_id: {document_id}")

    # 3. 从固定白名单中取得路径，不使用输入拼接文件路径。
    path = DOCUMENT_PATHS[document_id]

    # 4. 复用已有函数读取文件，得到 Document 对象。
    document = load_text_document(path, document_id)

    # 5. 返回正文字符串，而不是路径或 Document 对象。
    return document.text


def execute_tool(tool_name: str, arguments: dict) -> dict:
    allowed_tools = {
        "add_numbers",
        "get_document_excerpt",
    }

    if tool_name not in allowed_tools:
        return {
            "tool_name": tool_name,
            "success": False,
            "result": None,
            "error": "unknown_tool",
        }

    if not isinstance(arguments, dict):
        return {
            "tool_name": tool_name,
            "success": False,
            "result": None,
            "error": "invalid_arguments",
        }

    # 3. 定义每个工具需要的参数名称
    required_arguments = {
        "add_numbers": {"a", "b"},
        "get_document_excerpt": {"document_id"},
    }

    # 4. 检查实际参数名称是否与要求完全一致
    # .keys() 是 Python 字典的方法，用于获取字典中的所有键（Key）
    # 如果传入
    # arguments = {
    #   "a": 12,
    #   "b": 7,
    #  }。d
    # 可得到 dict_keys(["a", "b"])
    # set() 可以把这些键转换成集合 得到{"a", "b"}
    actual_keys = set(arguments.keys())
    expected_keys = required_arguments[tool_name]

    if actual_keys != expected_keys:
        return {
            "tool_name": tool_name,
            "success": False,
            "result": None,
            "error": "invalid_arguments",
        }

    # 5. 根据工具名称执行对应函数
    try:
        if tool_name == "add_numbers":
            result = add_numbers(
                a=arguments["a"],
                b=arguments["b"],
            )

        elif tool_name == "get_document_excerpt":
            result = get_document_excerpt(
                document_id=arguments["document_id"],
            )

    except (TypeError, ValueError):
        return {
            "tool_name": tool_name,
            "success": False,
            "result": None,
            "error": "invalid_arguments",
        }

    # 6. 如果执行成功，返回统一结果
    return {
        "tool_name": tool_name,
        "success": True,
        "result": result,
        "error": None,
    }