"""Preregistered lineage and coverage rules for the verifier-filtered SFT refresh."""

from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ruamel.yaml import YAML, YAMLError

from tread_quant.families import FAMILIES
from tread_quant.items import TRAIN

REFRESH_PREREGISTRATION = Path(__file__).with_name("configs") / "refresh-preregistration.yaml"


@dataclass(frozen=True)
class RefreshPreregistration:
    version: int
    lineage_definition: str
    max_kept_per_lineage: int
    max_attempts_per_item: int
    floors: dict[str, dict[str, int]]


def _require_keys(value: Any, expected: Iterable[str], field: str) -> dict:
    expected = set(expected)
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be a mapping")
    missing, unknown = sorted(expected - value.keys()), sorted(value.keys() - expected, key=str)
    if missing or unknown:
        raise ValueError(f"{field}: missing keys {missing}; unknown keys {unknown}")
    return value


def _require_positive_int(value: Any, field: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{field} must be a positive integer")
    return value


def load_refresh_preregistration(path: Path = REFRESH_PREREGISTRATION) -> RefreshPreregistration:
    """Load version 1 or refuse malformed, unsupported, or incomplete preregistration."""
    try:
        raw = YAML(typ="safe").load(path)
    except YAMLError as exc:
        raise ValueError("invalid refresh preregistration YAML") from exc
    _require_keys(raw, RefreshPreregistration.__dataclass_fields__, "refresh preregistration")
    if _require_positive_int(raw["version"], "version") != 1:
        raise ValueError("unsupported refresh preregistration version")
    if _require_positive_int(raw["max_kept_per_lineage"], "max_kept_per_lineage") != 1:
        raise ValueError("max_kept_per_lineage must be 1")
    _require_positive_int(raw["max_attempts_per_item"], "max_attempts_per_item")
    if not isinstance(raw["lineage_definition"], str) or not raw["lineage_definition"].strip():
        raise ValueError("lineage_definition must be a nonempty string")
    families = {name: family.variants for name, family in FAMILIES.items() if not family.protected}
    floors = _require_keys(raw["floors"], families, "floor families")
    for family, variants in families.items():
        for variant, floor in _require_keys(floors[family], variants, f"floor variants for {family}").items():
            _require_positive_int(floor, f"floor for {family}/{variant}")
    return RefreshPreregistration(**raw)


def connected_lineages(records: Iterable[dict]) -> dict[str, str]:
    """Map records to connected components by world and exact content."""
    parents: dict[str, str] = {}
    first_item: dict[tuple, str] = {}

    def root(item_id: str) -> str:
        while item_id != parents[item_id]:
            parents[item_id] = parents[parents[item_id]]
            item_id = parents[item_id]
        return item_id

    for record in records:
        item_id = record["item_id"]
        parents[item_id] = item_id
        keys = (
            ("world", record["family"], record["split"], int(record["seed"])),
            ("public", record["public_sha256"]),
            *(("file", digest) for digest in record.get("files_sha256", {}).values()),
        )
        for key in keys:
            left, right = sorted((root(item_id), root(first_item.setdefault(key, item_id))))
            parents[right] = left
    return {item_id: root(item_id) for item_id in parents}


def build_lineages(records: Iterable[dict], preregistration: RefreshPreregistration) -> dict[str, str]:
    """Map eligible train items to their lineages and require every preregistered family."""
    eligible = []
    covered = set()
    for record in records:
        family = record["family"]
        if record["split"] != TRAIN or family not in preregistration.floors:
            continue
        if record["variant"] not in preregistration.floors[family]:
            raise ValueError(f"unexpected train variant for {family}: {record['variant']!r}")
        covered.add(family)
        eligible.append(record)
    if missing := preregistration.floors.keys() - covered:
        raise ValueError(f"refresh preregistration has no eligible train items for {', '.join(sorted(missing))}")
    return connected_lineages(eligible)


def select_refresh_rows(
    rows: list[dict[str, Any]], lineages: dict[str, str], floors: dict[str, dict[str, int]]
) -> list[dict[str, Any]]:
    """Keep one row per represented lineage, preferring assignments that fill coverage floors."""
    by_lineage: dict[str, dict[tuple[str, str], dict]] = defaultdict(dict)
    candidates: dict[tuple[str, str], list[str]] = defaultdict(list)
    for row in sorted(rows, key=lambda r: (r["item_id"], r["solution_sha256"], r["trace_sha256"])):
        group = row["family"], row["variant"]
        lineage = lineages[row["item_id"]]
        if group not in by_lineage[lineage]:
            by_lineage[lineage][group] = row
            candidates[group].append(lineage)

    # Augment the assignment rather than let the first sibling seen starve a variant.
    assignments: dict[str, tuple[str, str]] = {}

    def claim(group: tuple[str, str], visited: set[str]) -> bool:
        for lineage in candidates[group]:
            if lineage in visited:
                continue
            visited.add(lineage)
            owner = assignments.get(lineage)
            if owner is None or claim(owner, visited):
                assignments[lineage] = group
                return True
        return False

    for family, variants in sorted(floors.items()):
        for variant, floor in sorted(variants.items()):
            for _ in range(floor):
                if not claim((family, variant), set()):
                    break
    return [
        choices[assignments[lineage]] if lineage in assignments else next(iter(choices.values()))
        for lineage, choices in by_lineage.items()
    ]


def apply_refresh_gate(
    rows: list[dict[str, Any]],
    report: dict[str, Any],
    preregistration: RefreshPreregistration,
    lineages: dict[str, str],
    over_cap: dict[str, int],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Apply lineage and coverage gates to already verified, attempt-bounded rows."""
    selected = select_refresh_rows(rows, lineages, preregistration.floors)
    if len(selected) != len(rows):
        report["drops"]["connected lineage cap reached"] = len(rows) - len(selected)
    counts = Counter((row["family"], row["variant"]) for row in selected)
    coverage = {
        family: {variant: {"count": counts[family, variant], "floor": floor} for variant, floor in variants.items()}
        for family, variants in preregistration.floors.items()
    }
    shortfalls = [
        {"family": family, "variant": variant, **cell}
        for family, variants in coverage.items()
        for variant, cell in variants.items()
        if cell["count"] < cell["floor"]
    ]
    verdict = "skip" if over_cap or shortfalls else "refresh"
    return selected if verdict == "refresh" else [], {
        **report,
        "preregistration_version": preregistration.version,
        "lineage_definition": preregistration.lineage_definition,
        "max_kept_per_lineage": preregistration.max_kept_per_lineage,
        "max_attempts_per_item": preregistration.max_attempts_per_item,
        "attempt_cap_violations": over_cap,
        "rows_kept_before_lineage_bound": len(rows),
        "rows_kept_after_lineage_bound": len(selected),
        "rows_kept": len(selected) if verdict == "refresh" else 0,
        "items_covered": len(selected),
        **{f"by_{key}": dict(Counter(row[key] for row in selected)) for key in ("family", "variant", "source")},
        "unique_positives": coverage,
        "shortfalls": shortfalls,
        "verdict": verdict,
    }
