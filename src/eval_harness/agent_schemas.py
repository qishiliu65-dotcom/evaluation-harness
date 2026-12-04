ADD_NUMBERS_TOOL = {
    "type": "function",
    "function": {
        "name": "add_numbers",
        "description": "Add two numbers together.",
        "parameters": {
            "type": "object",
            "properties": {
                "a": {
                    "type": "number",
                    "description": "The first number.",
                },
                "b": {
                    "type": "number",
                    "description": "The second number.",
                },
            },
            "required": ["a", "b"],
            "additionalProperties": False,
        },
    },
}

GET_DOCUMENT_EXCERPT_TOOL = {
    "type": "function",
    "function": {
        "name": "get_document_excerpt",
        "description": "Retrieve the full text of a known reference document.",
        "parameters": {
            "type": "object",
            "properties": {
                "document_id": {
                    "type": "string",
                    "description": "The ID of the document to retrieve.",
                    "enum": [
                        "python-001",
                        "network-001",
                        "database-001",
                        "redis-001",
                    ],
                },
            },
            "required": ["document_id"],
            "additionalProperties": False,
        },
    },
}

AGENT_TOOLS = [
    ADD_NUMBERS_TOOL,
    GET_DOCUMENT_EXCERPT_TOOL,
]