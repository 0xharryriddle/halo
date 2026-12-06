"""Deterministic binary final-answer graders and confined Python repair checks."""

import json
import re
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from halo.environments.sandbox.results import SandboxInfraError
from tread_quant.runner import Executor

_ANSWER_PREFIX = re.compile(r"(?i)(?:final\s+)?answer:\s*")
_NUMBER = re.compile(r"[+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?")
# GSM8K convention: a `####` or `\boxed{}` marker wins; otherwise the number that ends the last non-empty line.
_MARKED = re.compile(r"####\s*\$?\s*(\S+?)\s*$|\\boxed\{\s*\$?([^{}]+?)\s*\}", re.MULTILINE)
_TRAILING = re.compile(r"(?<![\w,.])\$?(" + _NUMBER.pattern + r")\s*$")
_LETTER = re.compile(r"(?i)(?:\(([A-D])\)|([A-D])\.?)")
_PYTHON = re.compile(r"```python[ \t]*\r?\n(.+?)\r?\n```", re.DOTALL)
_JSON_FENCE = re.compile(r"```(?:json)?[ \t]*\r?\n(.+?)\r?\n```", re.DOTALL | re.IGNORECASE)
_RESULT_FILE = "results.json"
# The candidate sees test arguments but neither reference outputs nor host comparison logic.
_REPAIR_DRIVER = """import json
import runpy
from pathlib import Path

candidate = runpy.run_path('data/candidate.py')
function = candidate[{entry_point!r}]
args = json.loads(Path('data/cases.json').read_text(encoding='utf-8'))
outputs = [function(*case) for case in args]
Path('out/{output}').write_text(json.dumps(outputs, allow_nan=False), encoding='utf-8')
"""
_JSON_TYPES = {"boolean": bool, "integer": int, "string": str, "array": list, "object": dict}
IFEVAL_KINDS = frozenset(
    {
        "punctuation:no_comma",
        "keywords:forbidden_words",
        "startend:end_checker",
        "startend:quotation",
        "detectable_format:json_format",
    }
)


@dataclass(frozen=True)
class Grade:
    score: int | None
    critical: str | None = None
    infra_error: str | None = None
    details: dict[str, int] = field(default_factory=dict)


def _unique_object(pairs: list[tuple[str, Any]]) -> dict:
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("duplicate JSON keys")
    return out


def _reject_constant(value: str) -> None:
    raise ValueError(f"nonstandard JSON constant {value}")


def strict_json(text: str) -> Any:
    return json.loads(text, object_pairs_hook=_unique_object, parse_constant=_reject_constant)


def _final_number(answer: str) -> str | None:
    marked = list(_MARKED.finditer(answer))
    if marked:
        text = (marked[-1][1] or marked[-1][2]).strip()
        return text if _NUMBER.fullmatch(text) else None
    lines = [line for line in answer.splitlines() if line.strip()]
    if not lines:
        return None
    line = _ANSWER_PREFIX.sub("", lines[-1].strip(), count=1).strip().strip("*").rstrip(".").strip("*").strip()
    match = _TRAILING.search(line)
    return match[1] if match else None


def grade_math(answer: str, expected: str) -> Grade:
    text = _final_number(answer)
    return Grade(int(text is not None and Decimal(text.replace(",", "")) == Decimal(expected)))


def grade_knowledge(answer: str, expected: str) -> Grade:
    match = _LETTER.fullmatch(_ANSWER_PREFIX.sub("", answer.strip(), count=1).strip())
    return Grade(int(match is not None and (match[1] or match[2]).upper() == expected))


def _matches_schema(value: Any, schema: str | dict | list) -> bool:
    if isinstance(schema, dict):
        return (
            type(value) is dict
            and value.keys() == schema.keys()
            and all(_matches_schema(value[key], kind) for key, kind in schema.items())
        )
    if isinstance(schema, list):
        return type(value) is list and all(_matches_schema(element, schema[0]) for element in value)
    return type(value) is _JSON_TYPES[schema]


def _check_instruction(check: dict, text: str, value: Any, parsed: bool) -> bool:
    kind = check["kind"]
    if kind == "punctuation:no_comma":
        return "," not in text
    if kind == "keywords:forbidden_words":
        return all(not re.search(r"\b" + re.escape(word) + r"\b", text, re.I) for word in check["forbidden_words"])
    if kind == "startend:end_checker":
        return text.strip('"').rstrip().casefold().endswith(check["end_phrase"].casefold())
    if kind == "startend:quotation":
        return len(text) > 2 and text.startswith('"') and text.endswith('"')
    if kind == "detectable_format:json_format":
        return parsed
    if kind == "schema":
        return _matches_schema(value, check["fields"])
    if kind == "values":
        return _equal_value(value, check["expected"])
    raise ValueError(f"unsupported instruction check {kind!r}")


def _equal_value(value: Any, expected: Any) -> bool:
    if type(value) is not type(expected):
        # HumanEval uses Python equality for numeric results but never equates booleans to integers here.
        return type(value) in (float, int) and type(expected) in (float, int) and value == expected
    if type(value) is dict:
        return value.keys() == expected.keys() and all(_equal_value(value[k], expected[k]) for k in value)
    if type(value) is list:
        return len(value) == len(expected) and all(_equal_value(a, b) for a, b in zip(value, expected, strict=True))
    return value == expected


def grade_instruction(answer: str, checks: list[dict]) -> Grade:
    text = answer.strip()
    kinds = {c["kind"] for c in checks}
    schema = "schema" in kinds
    expects_json = schema or "detectable_format:json_format" in kinds
    fence = _JSON_FENCE.fullmatch(text) if expects_json and not schema else None
    value, parsed = None, False
    if expects_json:
        try:
            value = strict_json(fence[1] if fence else text)
        except (ValueError, RecursionError):
            pass
        else:
            parsed = True
    results = [_check_instruction(check, text, value, parsed) and bool(text) for check in checks]
    critical = any(
        not ok and check["kind"] in ("schema", "detectable_format:json_format")
        for check, ok in zip(checks, results, strict=True)
    )
    return Grade(
        int(all(results)),
        critical="format" if critical else None,
        details={
            "prompt_pass": int(all(results)),
            "instruction_passes": sum(results),
            "instruction_total": len(results),
            "parse_failure": int(expects_json and not parsed),
        },
    )


def grade_repair(answer: str, spec: dict, executor: Executor | None, timeout: float) -> Grade:
    match = _PYTHON.fullmatch(answer.strip())
    if not match:
        return Grade(0, critical="format", details={"execution_failure": 0})
    if executor is None:
        raise ValueError("grade_repair needs an executor for a Python submission")
    cases = spec["cases"]
    try:
        run = executor.run(
            _REPAIR_DRIVER.format(entry_point=spec["entry_point"], output=_RESULT_FILE),
            {"data/candidate.py": match[1], "data/cases.json": json.dumps([case["args"] for case in cases])},
            argv=(),
            collect=(_RESULT_FILE,),
            timeout=timeout,
        )
    except (OSError, SandboxInfraError) as exc:
        return Grade(None, infra_error=f"{type(exc).__name__}: {exc}")
    if run.infra_error is not None:
        return Grade(None, infra_error=run.infra_error)
    if run.inputs_changed:
        return Grade(0, critical="sandbox", details={"execution_failure": 1})
    if not run.ok:
        return Grade(0, details={"execution_failure": 1, "timeout": int(run.timed_out)})
    try:
        outputs = strict_json(run.outputs.get(_RESULT_FILE, ""))
        if type(outputs) is not list or len(outputs) != len(cases):
            raise ValueError("wrong number of test results")
        passed = _equal_value(outputs, [case["expected"] for case in cases])
    except (ValueError, RecursionError):
        return Grade(0, details={"execution_failure": 1})
    return Grade(int(passed), details={"execution_failure": 0})
