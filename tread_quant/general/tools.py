"""Deterministic episode-local fixtures and native tool transcript scoring."""

import json
import re
from typing import Any

from halo.environments.episodes.messages import Message
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolCallRefused, ToolParameter
from tread_quant.general.graders import Grade, strict_json
from tread_quant.general.items import Item

_TOOL_DESCRIPTIONS = {
    "currency_rate": "Read a currency rate from the fictional daily rates table.",
    "unit_converter": "Read a calibrated unit conversion from the fixture table.",
    "calendar_lookup": "Read a desk calendar entry by its reference key.",
    "catalogue_search": "Read the status of a catalogue record by its reference key.",
}
_CALL_ID = re.compile(r"[^\s\x00-\x1f\x7f]+")


def _lookup(item: Item, tool: str, key: str) -> str:
    if item.stratum != "tools" or item.grade["tool"] != tool:
        raise ToolCallRefused("no records for this lookup in the current task")
    spec = item.grade
    if key == spec["error_key"]:
        raise ToolCallRefused(f"key rotated; retry with key {spec['valid_key']!r}")
    if key != spec["valid_key"]:
        raise ToolCallRefused("unknown key")
    return json.dumps({"value": spec["answer"]}, ensure_ascii=False)


def build_tools(current_item) -> NativeToolRegistry:
    registry = NativeToolRegistry()

    def handler_for(name):
        def lookup(key: str) -> str:
            return _lookup(current_item(), name, key)

        return lookup

    for name, description in _TOOL_DESCRIPTIONS.items():
        registry.register(
            NativeTool(name, description, [ToolParameter("key", "string", "Record reference")], handler_for(name))
        )
    return registry


def parse_tool_call(call: dict) -> tuple[str, str, dict]:
    ident = call["id"]
    function = call["function"]
    args = function["arguments"]
    args = strict_json(args) if isinstance(args, str) else args
    if (
        call.get("type") != "function"
        or not isinstance(ident, str)
        or not _CALL_ID.fullmatch(ident)
        or not isinstance(function["name"], str)
        or type(args) is not dict
    ):
        raise ValueError("malformed tool call")
    return ident, function["name"], args


def grade_tools(item: Item, messages: list[Message], answer: str | None) -> Grade:
    """Correlate each response to the unique call from its own turn; require recovery on separate turns."""
    calls: list[tuple[int, str, dict, str]] = []
    pending: dict[str, tuple[int, str, dict]] = {}
    ids: set[str] = set()
    try:
        for turn, message in enumerate(messages):
            if message.role == "tool":
                call_turn, name, args = pending.pop(message.tool_call_id or "")
                if message.name != name:
                    raise ValueError("tool result name differs from the call")
                calls.append((call_turn, name, args, message.content))
                continue
            if pending or message.cut_tool_calls:
                raise ValueError("unpaired or truncated tool call")
            for raw in message.tool_calls or []:
                ident, name, args = parse_tool_call(raw)
                if ident in ids:
                    raise ValueError("reused call ID")
                ids.add(ident)
                pending[ident] = (turn, name, args)
        if pending or not answer:
            raise ValueError("unpaired tool call or no final answer")
    except (ValueError, KeyError, TypeError, RecursionError):
        return Grade(0, critical="protocol", details={"protocol_failure": 1})

    spec = item.grade
    planned: list[dict[str, Any]] = spec["calls"]
    decision = bool(calls) == bool(planned)
    arguments = [(name, args) for _, name, args, _ in calls] == [(spec["tool"], args) for args in planned]
    recovery = len(planned) != 2 or (
        arguments
        and calls[0][0] < calls[1][0]
        and calls[0][3] == f"Error: key rotated; retry with key {spec['valid_key']!r}"
    )
    if not planned:
        grounded = answer.strip() == spec["answer"]
    elif arguments:
        try:
            value = strict_json(calls[-1][3])
        except (ValueError, RecursionError):
            value = None
        grounded = value == {"value": spec["answer"]} and answer.strip() == spec["answer"]
    else:
        grounded = False
    return Grade(
        int(decision and arguments and recovery and grounded),
        details={
            "tool_decision_pass": int(decision),
            "tool_arguments_pass": int(arguments),
            "tool_ids_pass": 1,
            "recovery_required": int(len(planned) == 2),
            "recovery_pass": int(len(planned) == 2 and recovery),
            "grounded_final_pass": int(grounded),
            "finalization_pass": 1,
        },
    )
