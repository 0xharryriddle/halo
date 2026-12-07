"""Reserve gross launch costs offline from route-scoped operator evidence."""

import argparse
import hashlib
import json
import re
from decimal import ROUND_CEILING, Decimal, DecimalException, Inexact, InvalidOperation, localcontext
from pathlib import Path
from typing import NamedTuple

SCHEMA = "tread-launch-pricing/1"
SECONDS_PER_HOUR = 3600


class Allocation(NamedTuple):
    resource: str
    quantity: int | Decimal  # devices, cores or GiB: the rate is USD per unit-hour
    billed_seconds: int


def add_spend_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--max-usd", "--max_usd", help="Positive gross USD cap, required with --execute")
    parser.add_argument("--pricing", type=Path, help=f"Local {SCHEMA} JSON, required with --execute")


def _positive_usd(value: object, field: str) -> Decimal:
    if isinstance(value, str) and not re.fullmatch(
        r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", value
    ):
        value = None
    if type(value) in (str, int, Decimal):
        try:
            amount = Decimal(value)
            if amount.is_finite() and amount > 0:
                return amount
        except InvalidOperation:
            pass
    raise ValueError(f"{field} must be a finite positive USD amount")


def require_max_usd(value: str | None) -> Decimal:
    return _positive_usd(value, "--max-usd")


def require_account(value: str | None, flag: str) -> str:
    if not value or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise ValueError(f"{flag} must name the approved billing account or workspace")
    return value


def _unique_fields(pairs: list[tuple[str, object]]) -> dict:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate key in --pricing JSON")
    return obj


def _entries(record: dict, name: str) -> list[dict]:
    entries = record.get(name)
    if not isinstance(entries, list) or not all(isinstance(entry, dict) for entry in entries):
        raise ValueError(f"--pricing needs a {name} list of objects")
    return entries


def _require_label(entry: dict, field: str) -> None:
    label = entry.get(field)
    if not isinstance(label, str) or not label.strip():
        raise ValueError(f"--pricing needs a nonempty {field} reference")


def require_launch_spend(
    max_usd: Decimal,
    pricing: Path | None,
    *,
    route: str,
    primary: tuple[str, str],
    allocations: dict[str, Allocation],
    scopes: dict[tuple[str, str], set[str]],
) -> dict:
    if pricing is None:
        raise ValueError("--pricing is required for monetary admission")
    raw = pricing.read_bytes()
    try:
        record = json.loads(raw, parse_float=Decimal, parse_constant=Decimal, object_pairs_hook=_unique_fields)
    except (UnicodeError, json.JSONDecodeError, DecimalException):
        raise ValueError("--pricing must be valid JSON with decimal amounts") from None
    if (
        not isinstance(record, dict)
        or record.keys() != {"schema", "route", "rates", "ceilings"}
        or record.get("schema") != SCHEMA
        or record.get("route") != route
    ):
        raise ValueError(f"--pricing must use {SCHEMA} for the {route} route")

    resources = {allocation.resource for allocation in allocations.values()}
    rates = {}
    for entry in _entries(record, "rates"):
        resource = entry.get("resource")
        if (entry.get("provider"), entry.get("account")) != primary or (
            not isinstance(resource, str) or resource not in resources or resource in rates
        ):
            raise ValueError("rate scope must match the primary provider, account and requested resource")
        _require_label(entry, "provenance")
        attempts = entry.get("attempts")
        if type(attempts) is not int or attempts < 1:
            raise ValueError("rate attempts must bound at least one attempt per allocation")
        rates[resource] = (_positive_usd(entry.get("usd_per_hour"), "usd_per_hour"), attempts)
        if entry.keys() != {"provider", "account", "resource", "usd_per_hour", "attempts", "provenance"}:
            raise ValueError("unexpected fields in --pricing rate")
    if rates.keys() != resources:
        raise ValueError("missing an all-in rate for a requested resource")

    ceilings = {}
    for entry in _entries(record, "ceilings"):
        provider, account = entry.get("provider"), entry.get("account")
        scope = (provider, account)
        covers = entry.get("covers")
        if (
            not isinstance(provider, str)
            or not isinstance(account, str)
            or scope not in scopes
            or scope in ceilings
            or not isinstance(covers, list)
            or not all(isinstance(item, str) for item in covers)
            or set(covers) != scopes[scope]
            or len(covers) != len(scopes[scope])
        ):
            raise ValueError("ceiling scope must match the provider, account and ancillary charges of this route")
        _require_label(entry, "t02_evidence")
        _require_label(entry, "t82_evidence")
        if entry.keys() != {"provider", "account", "covers", "t02_evidence", "t82_evidence", "provider_gross_usd"}:
            raise ValueError("unexpected fields in --pricing ceiling")
        ceilings[scope] = _positive_usd(entry.get("provider_gross_usd"), "provider_gross_usd")
    if ceilings.keys() != scopes.keys():
        raise ValueError("missing a provider gross ceiling for the route's ancillary charges through cleanup")

    try:
        with localcontext(prec=50, rounding=ROUND_CEILING) as context:
            # Compare hour-scaled USD exactly; divide only for the conservatively rounded receipt.
            context.traps[Inexact] = True
            priced = {
                name: rates[resource][0] * (quantity * seconds * rates[resource][1])
                for name, (resource, quantity, seconds) in allocations.items()
            }
            reserved = {scope: limit * SECONDS_PER_HOUR for scope, limit in ceilings.items()}
            reserved[primary] = max(reserved[primary], sum(priced.values()))
            total = sum(reserved.values())
            exceeds = total > max_usd * SECONDS_PER_HOUR
            context.traps[Inexact] = False
            total_usd = str(total / SECONDS_PER_HOUR)
            if exceeds:
                raise ValueError(f"gross reservation USD {total_usd} exceeds --max-usd {max_usd}")
            return {
                "route": route,
                "max_usd": str(max_usd),
                "reserved_usd": total_usd,
                "pricing_sha256": hashlib.sha256(raw).hexdigest(),
                "ceiling_evidence": "operator-asserted; not verified locally",
                "allocations_usd": {name: str(cost / SECONDS_PER_HOUR) for name, cost in priced.items()},
                "accounts": [
                    {"provider": provider, "account": account, "reserved_usd": str(cost / SECONDS_PER_HOUR)}
                    for (provider, account), cost in reserved.items()
                ],
            }
    except DecimalException:
        raise ValueError("pricing or cap is outside the supported exact USD precision") from None
