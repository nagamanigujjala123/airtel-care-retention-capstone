"""Part A: schema validation. Reports violations; never normalises."""
SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}
MISSING = {"", "NA", "null", "None"}


def is_missing(v):
    return v is None or str(v).strip() in MISSING


def safe_float(v):
    try:
        return float(str(v).strip())
    except (TypeError, ValueError):
        return None


def safe_int(v):
    f = safe_float(v)
    if f is None or f != int(f):
        return None
    return int(f)


def validate_record(record, schema):
    problems = []
    for field, rule in schema.items():
        v = record.get(field)
        if is_missing(v):
            if rule.get("required"):
                problems.append((field, "required"))
            continue
        if rule["type"] == "int":
            x = safe_int(v)
        elif rule["type"] == "float":
            x = safe_float(v)
        else:
            x = str(v)
        if x is None:
            problems.append((field, "type"))
            continue
        if "min" in rule and x < rule["min"]:
            problems.append((field, "min"))
        if "max" in rule and x > rule["max"]:
            problems.append((field, "max"))
        if "allowed" in rule and x not in rule["allowed"]:
            problems.append((field, "allowed"))
    return problems