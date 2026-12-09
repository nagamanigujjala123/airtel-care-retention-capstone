import json

CONTRACT = {
    "reasoning": {"type": "str", "nullable": False, "desc": "string (one sentence)"},
    "customer_name": {"type": "str", "nullable": True, "desc": "string or null"},
    "product": {"type": "str", "nullable": True, "desc": "string or null"},
    "issue_type": {
        "type": "str",
        "nullable": False,
        "allowed": ["billing", "technical", "cancellation", "other"],
        "desc": "one of billing, technical, cancellation, other",
    },
    "urgency": {
        "type": "str",
        "nullable": False,
        "allowed": ["urgent", "normal", "low"],
        "desc": "one of urgent, normal, low",
    },
    "refund_requested": {"type": "bool", "nullable": False, "desc": "boolean"},
    "amount_inr": {
        "type": "number",
        "nullable": True,
        "desc": "number or null (a boolean is not a number)",
    },
}


def clean_for_prompt(text: str) -> str:
    return " ".join(text.replace("!", "").split())


def build_prompt(text: str, feedback: str = "") -> str:
    schema_doc = {k: v["desc"] for k, v in CONTRACT.items()}
    lines = [
        "Write only valid JSON following this contract:",
        json.dumps(schema_doc),
    ]
    if feedback:
        lines.append(feedback)
    lines.append(f"MESSAGE: {text}")
    return "\n".join(lines)


def parse(raw: str) -> dict:
    obj = json.loads(raw)
    if not isinstance(obj, dict):
        raise ValueError("JSON root must be an object")
    return obj


def check(result: dict) -> list[str]:
    problems = []
    for key, spec in CONTRACT.items():
        if key not in result:
            problems.append(f"missing key '{key}'")
            continue

        val = result[key]
        if val is None:
            if not spec["nullable"]:
                problems.append(f"key '{key}' cannot be null")
            continue

        expected_type = spec["type"]
        if expected_type == "str":
            if not isinstance(val, str):
                problems.append(f"key '{key}' must be str")
                continue
        elif expected_type == "bool":
            if not isinstance(val, bool):
                problems.append(f"key '{key}' must be bool")
                continue
        elif expected_type == "number":
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                problems.append(f"key '{key}' must be number")
                continue

        if "allowed" in spec and val not in spec["allowed"]:
            problems.append(f"key '{key}' value '{val}' not in {spec['allowed']}")

    return problems
