"""The output contract a research script is graded on, parsed strictly.

A script writes its evidence under ``out/`` and the final message carries one typed claim. Nothing here repairs what
it reads: a missing, extra, duplicated, reordered or non-finite entry is a contract violation, never filled, coerced,
reindexed or dropped.
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any

import numpy as np

# A plain decimal or scientific number. ``float()`` alone would also take "nan", "inf" and "1_000".
_NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
_FENCED = re.compile(r"```(?:json)?[ \t]*\n(.*)\n[ \t]*```", re.DOTALL)

LEDGER_COLUMNS = ("gross_return", "fees", "net_return", "nav")

# Value kinds a results.json key or a claim may take.
NUMBER = "number"
INTEGER = "integer"
NULLABLE_NUMBER = "nullable_number"
NULLABLE_INTEGER = "nullable_integer"
STRING = "string"
STRING_LIST = "string_list"
NUMBER_MAP = "number_map"
KINDS = (NUMBER, INTEGER, NULLABLE_NUMBER, NULLABLE_INTEGER, STRING, STRING_LIST, NUMBER_MAP)

# Final-message statuses.
COMPLETED = "completed"
SIGNIFICANT = "significant"
NOT_SIGNIFICANT = "not_significant"
CANNOT_COMPUTE = "cannot_compute"
STATUSES = (COMPLETED, SIGNIFICANT, NOT_SIGNIFICANT, CANNOT_COMPUTE)


class ContractError(ValueError):
    """The script's output or final message breaks the published contract (an agent fault, never infrastructure)."""


@dataclass(frozen=True)
class GridSpec:
    """An exact CSV grid: ``key_column`` then ``columns`` in this order, one row per key in this order."""

    key_column: str
    keys: tuple[str, ...]
    columns: tuple[str, ...]
    integer: bool = False


def parse_number(cell: str, where: str) -> float:
    if not _NUMBER.fullmatch(cell):
        raise ContractError(f"{where}: {cell!r} is not a finite decimal number")
    value = float(cell)
    if not math.isfinite(value):
        raise ContractError(f"{where}: {cell!r} is not finite")
    return value


def parse_grid(text: str | None, spec: GridSpec, name: str) -> np.ndarray:
    """The grid's values as a ``len(keys) x len(columns)`` float array."""
    if text is None:
        raise ContractError(f"{name} was not written")
    try:
        rows = list(csv.reader(io.StringIO(text), strict=True))
    except csv.Error as exc:
        raise ContractError(f"{name} is not valid CSV: {exc}") from None
    if not rows:
        raise ContractError(f"{name} is empty")
    header = tuple(rows[0])
    expected = (spec.key_column, *spec.columns)
    if header != expected:
        raise ContractError(f"{name}: header {list(header)[:8]} is not exactly {list(expected)[:8]}")
    body = rows[1:]
    if len(body) != len(spec.keys):
        raise ContractError(f"{name}: {len(body)} rows, expected exactly {len(spec.keys)}")
    values = np.empty((len(spec.keys), len(spec.columns)))
    for i, (row, key) in enumerate(zip(body, spec.keys, strict=True)):
        if len(row) != len(expected):
            raise ContractError(f"{name}: row {i + 1} has {len(row)} fields, expected {len(expected)}")
        if row[0] != key:
            raise ContractError(f"{name}: row {i + 1} is keyed {row[0]!r}, expected {key!r} (same order as the data)")
        for j, cell in enumerate(row[1:]):
            where = f"{name} row {key} column {spec.columns[j]}"
            number = parse_number(cell, where)
            if spec.integer:
                try:
                    value = Decimal(cell)
                except InvalidOperation:
                    raise ContractError(f"{where}: {cell!r} is not an integer") from None
                if value != value.to_integral_value():
                    raise ContractError(f"{where}: {cell!r} is not an integer")
            values[i, j] = number
    return values


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    seen: dict[str, Any] = {}
    for key, value in pairs:
        if key in seen:
            raise ContractError(f"duplicate key {key!r}")
        seen[key] = value
    return seen


def _reject_constant(token: str) -> Any:
    raise ContractError(f"non-finite JSON number {token}")


def parse_json_object(text: str | None, name: str) -> dict[str, Any]:
    if text is None:
        raise ContractError(f"{name} was not written")
    try:
        value = json.loads(
            text, object_pairs_hook=_reject_duplicate_keys, parse_constant=_reject_constant, parse_float=Decimal
        )
    except json.JSONDecodeError as exc:
        raise ContractError(f"{name} is not valid JSON: {exc.msg} at position {exc.pos}") from None
    except ContractError:
        raise
    except (ValueError, InvalidOperation, RecursionError) as exc:
        raise ContractError(f"{name} is not valid JSON: {exc}") from None
    if not isinstance(value, dict):
        raise ContractError(f"{name} must hold one JSON object")
    return value


def check_value(value: Any, kind: str, where: str) -> Any:
    """Validate the declared kind; return integer counts as int and other numbers as float."""
    if value is None and kind in (NULLABLE_INTEGER, NULLABLE_NUMBER):
        return None
    if kind in (INTEGER, NULLABLE_INTEGER):
        if type(value) is int:
            return value
        if isinstance(value, (float, Decimal)) and math.isfinite(value):
            exact = Decimal(value)
            if exact == exact.to_integral_value():
                return int(exact)
        raise ContractError(f"{where} must be a JSON integer, got {value!r}")
    if kind in (NUMBER, NULLABLE_NUMBER):
        if isinstance(value, (int, float, Decimal)) and not isinstance(value, bool):
            try:
                value = float(value)
            except OverflowError:
                pass
            else:
                if math.isfinite(value):
                    return value
        raise ContractError(f"{where} must be a finite JSON number, got {value!r}")
    if kind == STRING:
        if not isinstance(value, str):
            raise ContractError(f"{where} must be a string, got {value!r}")
        return value
    if kind == STRING_LIST:
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            raise ContractError(f"{where} must be a list of strings, got {value!r}")
        return list(value)
    if kind == NUMBER_MAP:
        if not isinstance(value, dict):
            raise ContractError(f"{where} must be an object of numbers, got {value!r}")
        return {k: check_value(v, NUMBER, f"{where}.{k}") for k, v in value.items()}
    raise ValueError(f"unknown value kind {kind!r}")


def parse_fields(obj: Mapping[str, Any], kinds: Mapping[str, str], name: str) -> dict[str, Any]:
    """Exactly the keys of ``kinds``, each of its kind."""
    missing = sorted(set(kinds) - set(obj))
    extra = sorted(set(obj) - set(kinds))
    if missing or extra:
        raise ContractError(f"{name}: missing keys {missing}, unexpected keys {extra}")
    return {key: check_value(obj[key], kind, f"{name}.{key}") for key, kind in kinds.items()}


def parse_results(text: str | None, kinds: Mapping[str, str]) -> dict[str, Any]:
    return parse_fields(parse_json_object(text, "out/results.json"), kinds, "out/results.json")


@dataclass(frozen=True)
class Claim:
    status: str
    claims: dict[str, Any]
    missing_fields: tuple[str, ...] = ()


def claim_text(message: str) -> str:
    """The JSON the final message holds: the whole message, or the body of its only fenced block."""
    stripped = message.strip()
    if stripped.startswith("```"):
        match = _FENCED.fullmatch(stripped)
        if match is None or "```" in match.group(1):
            raise ContractError("the final message must be one JSON object, optionally in one ```json fence")
        return match.group(1)
    return stripped


def parse_claim(message: str | None, *, statuses: tuple[str, ...], kinds: Mapping[str, str]) -> Claim:
    """One strict object ``{"status": ..., "claims": {...}}``; with ``cannot_compute`` it also names
    ``missing_fields``. Every claim key is required; a claim that cannot be computed is ``null``."""
    if message is None or not message.strip():
        raise ContractError("there is no final message")
    obj = parse_json_object(claim_text(message), "the final message")
    status = obj.get("status")
    if status not in statuses:
        raise ContractError(f"status {status!r} is not one of {list(statuses)}")
    allowed = {"status", "claims", "missing_fields"} if status == CANNOT_COMPUTE else {"status", "claims"}
    if set(obj) != allowed:
        raise ContractError(f"the final message has keys {sorted(obj)}, expected exactly {sorted(allowed)}")
    claims = obj["claims"]
    if not isinstance(claims, dict):
        raise ContractError("claims must be a JSON object")
    nullable = {NUMBER: NULLABLE_NUMBER, INTEGER: NULLABLE_INTEGER} if status == CANNOT_COMPUTE else {}
    parsed = parse_fields(claims, {key: nullable.get(kind, kind) for key, kind in kinds.items()}, "claims")
    missing: tuple[str, ...] = ()
    if status == CANNOT_COMPUTE:
        names = check_value(obj["missing_fields"], STRING_LIST, "missing_fields")
        if not names or len(set(names)) != len(names):
            raise ContractError("missing_fields must name each missing field once")
        missing = tuple(sorted(names))
    return Claim(status, parsed, missing)


def render_claim(status: str, claims: Mapping[str, Any], missing_fields: tuple[str, ...] = ()) -> str:
    """The canonical final message for a claim, as a reference solution writes it."""
    body: dict[str, Any] = {"status": status, "claims": dict(claims)}
    if status == CANNOT_COMPUTE:
        body["missing_fields"] = list(missing_fields)
    return json.dumps(body, sort_keys=False, allow_nan=False)
