"""Frozen generated-token caps and the development-only budget decision."""

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from ruamel.yaml import YAML, YAMLError

BUDGET_PREREGISTRATION = Path(__file__).with_name("configs") / "budget-preregistration.yaml"
TRACK_FAMILIES = {"ft-gpt-oss": "gpt-oss", "ft-hf": "qwen"}


@dataclass(frozen=True)
class EpisodeBudget:
    max_turns: int
    rollout_max_tokens: int
    rollout_max_episode_tokens: int


@dataclass(frozen=True)
class RaiseRule:
    split: str
    max_raises: int
    exhaustion_threshold_percent: int
    episode_budget_multiplier: float
    serving_window: int


@dataclass(frozen=True)
class BudgetPreregistration:
    families: dict[str, EpisodeBudget]
    raise_rule: RaiseRule
    version: int = 1


# Version 2 (amendment 3) applied the one dev raise together with the serving window that the raise needs.
_SERVING_WINDOW = {1: 12_288, 2: 20_480}


def _require_fields(value, keys, field: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{field}: expected a mapping")
    unknown, missing = value.keys() - keys, keys - value.keys()
    if unknown or missing:
        raise ValueError(f"{field}: unknown keys {sorted(unknown, key=str)}, missing keys {sorted(missing)}")
    return value


def _require_int(value, field: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{field}: expected a positive integer")
    return value


def load_budget_preregistration(path: Path = BUDGET_PREREGISTRATION) -> BudgetPreregistration:
    """Load version 1 or the once-raised version 2, rejecting duplicate, missing, unknown or malformed fields."""
    try:
        raw = YAML(typ="safe").load(path)
    except YAMLError as exc:
        raise ValueError("invalid budget preregistration YAML") from exc
    _require_fields(raw, {"version", "families", "raise_rule"}, "budget preregistration")
    version = _require_int(raw["version"], "version")
    if version not in _SERVING_WINDOW:
        raise ValueError("unsupported budget preregistration version")
    fields = EpisodeBudget.__dataclass_fields__.keys()
    families = {
        family: EpisodeBudget(
            **{field: _require_int(v, field) for field, v in _require_fields(data, fields, family).items()}
        )
        for family, data in _require_fields(raw["families"], set(TRACK_FAMILIES.values()), "families").items()
    }
    rule = RaiseRule(**_require_fields(raw["raise_rule"], RaiseRule.__dataclass_fields__.keys(), "raise_rule"))
    if (
        rule.split != "dev"
        or _require_int(rule.max_raises, "max_raises") != 1
        or _require_int(rule.exhaustion_threshold_percent, "exhaustion_threshold_percent") != 10
        or type(rule.episode_budget_multiplier) is not float
        or rule.episode_budget_multiplier != 1.5
        or _require_int(rule.serving_window, "serving_window") != _SERVING_WINDOW[version]
    ):
        raise ValueError("raise_rule must retain the preregistered dev-only thresholds")
    for family, budget in families.items():
        # Version 1 must leave room for its one raise; version 2 has consumed it.
        episode = Fraction(budget.rollout_max_episode_tokens)
        if version == 1:
            episode *= Fraction(str(rule.episode_budget_multiplier))
        if not (
            episode.denominator == 1
            and budget.rollout_max_tokens <= budget.rollout_max_episode_tokens
            and episode <= min(rule.serving_window, budget.max_turns * budget.rollout_max_tokens)
        ):
            raise ValueError(f"{family}: inconsistent turn, episode or serving budgets")
    return BudgetPreregistration(families, rule, version)
