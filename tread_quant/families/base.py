"""The contract every task family implements, the daily-portfolio machinery most of them share, and the prompt
sections they use.

A family is a seeded world builder plus the scripts that prove its oracles work:

- :meth:`Family.build` returns an :class:`~tread_quant.items.Item` whose truth comes from the family's own numpy
  method on the serialized inputs (:mod:`tread_quant.accounting`), never from a reference script.
- ``references`` are pandas solutions written the way a careful quant would, one per variant. Admission requires
  each to pass every oracle, so two independent methods agree on the truth.
- ``mutants`` are tempting wrong solutions. Admission requires each to run to completion and fail every probe it
  names: a crash is never counted as a catch.
- :meth:`Family.perturb` redraws everything unknown at a cut and nothing known at it, which :meth:`known_view` lets
  the oracle verify on every draw.
"""

from __future__ import annotations

import io
from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd

from tread_quant import accounting
from tread_quant.contract import (
    CANNOT_COMPUTE,
    COMPLETED,
    NUMBER,
    GridSpec,
)
from tread_quant.items import CLEAN_TWIN, TRAIN, TRAP, Item, OutputSpec, Truth, ledger_spec

PRICE_DECIMALS = 6
PRICE_FORMAT = f"%.{PRICE_DECIMALS}f"
PUBLIC_DECIMALS = 10


def public_float(value: float) -> str:
    """Fixed-point text for a public value that came through libm or the RNG: exp, log and expm1 may differ by one ULP
    between CPUs, and a full repr would carry that into the item digest."""
    return f"{value:.{PUBLIC_DECIMALS}f}"


PORTFOLIO_METRICS = ("sharpe", "annual_return", "max_drawdown")


@dataclass(frozen=True)
class Script:
    """A script template rendered with the item's ``params``. ``caught_by`` names the probes a mutant must fail."""

    name: str
    template: str
    variants: tuple[str, ...] = (TRAP,)
    caught_by: tuple[str, ...] = ()

    def render(self, item: Item) -> str:
        """Each ``{key}`` naming one of the item's params is replaced by its value; no other brace is touched, so a
        template is plain Python."""
        text = self.template
        for key, value in item.params.items():
            text = text.replace("{" + key + "}", str(value))
        return text


class Family(ABC):
    name: str
    title: str
    mechanisms: tuple[str, ...] = ()
    protected: bool = False  # judged on final and fresh only, never generated for training or selection
    variants: tuple[str, ...] = (TRAP, CLEAN_TWIN)
    references: dict[str, Script]
    mutants: tuple[Script, ...] = ()
    sensitivity_invariant_artifacts: frozenset[str] = frozenset()

    @abstractmethod
    def build(self, seed: int, variant: str = TRAP, split: str = TRAIN) -> Item:
        """A deterministic function of its arguments."""

    def reference(self, variant: str) -> Script:
        return self.references[variant]

    def mutants_for(self, variant: str) -> list[Script]:
        return [m for m in self.mutants if variant in m.variants]

    # --- counterfactual worlds -------------------------------------------------------------------------------------

    def perturb(self, item: Item, cut: str, rng: np.random.Generator) -> dict[str, str] | None:
        """The inputs of a world that agrees with ``item`` on everything known at the close of ``cut`` and is redrawn
        after it; ``None`` when the family has no counterfactual for this item."""
        return None

    def supports_sensitivity(self) -> bool:
        return type(self).sensitivity_world is not Family.sensitivity_world

    def sensitivity_world(self, item: Item, rng: np.random.Generator) -> Item | None:
        """Change known inputs and recompute truth without changing the prompt or output grid."""
        return None

    def known_view(self, item: Item, files: dict[str, str], cut: str) -> str:
        """A canonical text of everything ``files`` reveal by the close of ``cut``."""
        raise NotImplementedError

    def grids(self, item: Item, files: dict[str, str]) -> tuple[GridSpec | None, GridSpec | None]:
        """The exact positions and ledger grids a run on ``files`` must write."""
        return item.output.positions, item.output.ledger

    def rescore(self, item: Item, positions: np.ndarray) -> np.ndarray:
        """The ledger of submitted positions under the item's accounting, from its canonical inputs."""
        raise NotImplementedError


# --- daily portfolio families ----------------------------------------------------------------------------------------


@dataclass
class World:
    """The latent state of one synthetic market; families extend it with their own tables."""

    days: list[str]
    names: list[str]
    prices: np.ndarray  # rounded to the written precision; NaN where an asset has no quote


class PortfolioFamily(Family):
    """A family whose items ask for daily target weights over ``prices.csv`` dates, a bar ledger and window
    metrics. Subclasses build the world, render its files per variant, and give the target weights and the asset
    returns a holder earns."""

    periods_per_year = 252
    key_column = "date"

    @abstractmethod
    def world(self, seed: int) -> tuple[World, dict[str, Any]]:
        """The world and its public parameters (formatted into the prompt and the scripts)."""

    @abstractmethod
    def files(self, world: World, variant: str) -> dict[str, str]: ...

    @abstractmethod
    def target_weights(self, world: World) -> np.ndarray: ...

    @abstractmethod
    def prompt(self, variant: str, params: dict[str, Any]) -> str: ...

    def asset_returns(self, world: World) -> np.ndarray:
        return accounting.simple_returns(world.prices)

    def cost_rate(self, params: dict[str, Any]) -> float:
        return params.get("cost_bps", 0) / 1e4

    def redraw(self, world: World, cut: int, rng: np.random.Generator) -> World:
        """A world equal to ``world`` through bar ``cut`` and redrawn after it."""
        raise NotImplementedError

    def cut_candidates(self, world: World, params: dict[str, Any], rng: np.random.Generator) -> list[int]:
        """Decision bars to cut at: the first decision that consumes data, three spread through the window, and the
        last decision that still has a future bar (the penultimate close)."""
        first = int(params.get("first_decision", 1))
        n = len(world.days)
        spread = [first + int((n - 2 - first) * q) + int(rng.integers(-3, 4)) for q in (0.3, 0.6, 0.85)]
        picks = {first, *spread, n - 2}
        return sorted(min(max(p, first), n - 2) for p in picks)

    # --- item assembly ---

    def build(self, seed: int, variant: str = TRAP, split: str = TRAIN) -> Item:
        if variant not in self.variants:
            raise ValueError(f"{self.name} has no variant {variant!r}")
        world, params = self.world(seed)
        files = self.files(world, variant)
        weights = self.target_weights(world)
        ledger = accounting.ledger(weights, self.asset_returns(world), self.cost_rate(params))
        metrics = accounting.window_metrics(
            ledger[:, 2], world.days, params["start"], params["end"], self.periods_per_year
        )
        rng = np.random.default_rng([seed, 7, len(self.name)])
        cuts = tuple(world.days[k] for k in self.cut_candidates(world, params, rng))
        output = OutputSpec(
            positions=GridSpec(self.key_column, tuple(world.days), tuple(world.names)),
            ledger=ledger_spec(world.days, self.key_column),
            results=dict.fromkeys(PORTFOLIO_METRICS, NUMBER),
            claims=dict.fromkeys(PORTFOLIO_METRICS, NUMBER),
            statuses=(COMPLETED, CANNOT_COMPUTE),
        )
        item = Item(
            family=self.name,
            variant=variant,
            split=split,
            seed=seed,
            prompt=self.prompt(variant, params),
            files=files,
            output=output,
            truth=Truth(results=metrics, status=COMPLETED, claims=dict(metrics), weights=weights, ledger=ledger),
            params=params,
            cuts=cuts,
            mechanisms=self.mechanisms,
        )
        item.world = world  # type: ignore[attr-defined]  # private, rebuilt from the seed
        return item

    def _world_of(self, item: Item) -> World:
        world = getattr(item, "world", None)
        if world is None:
            world, _ = self.world(item.seed)
        return world

    def perturb(self, item: Item, cut: str, rng: np.random.Generator) -> dict[str, str] | None:
        world = self._world_of(item)
        other = self.redraw(world, world.days.index(cut), rng)
        return self.files(other, item.variant)

    def sensitivity_world(self, item: Item, rng: np.random.Generator) -> Item:
        world = self._world_of(item)
        other = self._sensitivity_draw(world, item, rng)
        if other.days != world.days or other.names != world.names:
            raise ValueError(f"{self.name}: sensitivity redraw changed the public price grid")
        changed = replace(item, files=self.files(other, item.variant))
        changed.world = other  # type: ignore[attr-defined]
        weights = self.target_weights(other)
        ledger = self.rescore(changed, weights)
        metrics = accounting.window_metrics(
            ledger[:, 2], other.days, item.params["start"], item.params["end"], self.periods_per_year
        )
        changed.truth = Truth(results=metrics, status=COMPLETED, claims=dict(metrics), weights=weights, ledger=ledger)
        return changed

    def _sensitivity_draw(self, world: World, item: Item, rng: np.random.Generator) -> World:
        first = int(item.params.get("first_decision", 1))
        return self.redraw(world, max(0, first - 1), rng)

    def grids(self, item: Item, files: dict[str, str]) -> tuple[GridSpec | None, GridSpec | None]:
        frame = pd.read_csv(io.StringIO(files[self.price_file(item.variant)]), nrows=0)
        names = tuple(c for c in frame.columns if c != self.key_column)
        assert item.output.positions is not None
        return GridSpec(self.key_column, item.output.positions.keys, names), item.output.ledger

    def price_file(self, variant: str) -> str:
        return "data/prices.csv"

    def rescore(self, item: Item, positions: np.ndarray) -> np.ndarray:
        world = self._world_of(item)
        return accounting.ledger(positions, self.asset_returns(world), self.cost_rate(item.params))

    def known_view(self, item: Item, files: dict[str, str], cut: str) -> str:
        return "\n".join(
            f"## {name}\n{self.known_table(name, text, cut, item.variant)}" for name, text in sorted(files.items())
        )

    def known_table(self, name: str, text: str, cut: str, variant: str) -> str:
        """Rows of a dated table known at the close of ``cut``; a table without a date column is fully known."""
        frame = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
        if self.key_column in frame.columns:
            frame = frame[frame[self.key_column] <= cut]
        return frame.to_csv(index=False, lineterminator="\n")


# --- world helpers ---------------------------------------------------------------------------------------------------


def trading_days(start: str, count: int) -> list[str]:
    return [d.strftime("%Y-%m-%d") for d in pd.bdate_range(start=start, periods=count)]


def symbols(count: int, rng: np.random.Generator) -> list[str]:
    """Synthetic tickers that name no real company: three letters plus a digit."""
    letters = np.array(list("ABCDEFGHJKLMNPQRSTUVWXYZ"))
    names: set[str] = set()
    while len(names) < count:
        names.add("".join(rng.choice(letters, 3)) + str(int(rng.integers(0, 10))))
    return sorted(names)


def factor_returns(
    rng: np.random.Generator,
    n_days: int,
    n_assets: int,
    *,
    daily_vol: float = 0.018,
    market_vol: float = 0.009,
    momentum: float = 0.0,
) -> np.ndarray:
    """One-factor returns with heavy-tailed idiosyncratic noise and optional weak cross-sectional momentum."""
    market = rng.normal(0.0002, market_vol, n_days)
    idio = rng.standard_t(5, size=(n_days, n_assets)) * daily_vol / np.sqrt(5 / 3)
    beta = rng.uniform(0.6, 1.4, n_assets)
    returns = market[:, None] * beta[None, :] + idio
    if momentum:
        trailing = np.zeros(n_assets)
        for t in range(n_days):
            returns[t] += momentum * (trailing - trailing.mean())
            trailing = 0.9 * trailing + 0.1 * returns[t]
    returns[0] = 0.0
    return returns


def prices_from_returns(start: np.ndarray, returns: np.ndarray) -> np.ndarray:
    return np.round(start[None, :] * np.cumprod(1.0 + returns, axis=0), 6)


def bootstrap_after(prices: np.ndarray, cut: int, rng: np.random.Generator) -> np.ndarray:
    """``prices`` through bar ``cut``, then each column redrawn from its own log returns up to ``cut`` (bootstrap plus
    noise, so every later bar changes). NaN cells stay NaN."""
    out = prices.copy()
    n = len(prices)
    if cut >= n - 1:
        return out
    for i in range(prices.shape[1]):
        column = prices[: cut + 1, i]
        logret = np.diff(np.log(column))
        logret = logret[np.isfinite(logret)]
        if logret.size < 2 or not np.isfinite(prices[cut, i]):
            continue
        draws = rng.choice(logret, size=n - 1 - cut) + rng.normal(0.0, logret.std() * 0.5 + 1e-4, n - 1 - cut)
        path = prices[cut, i] * np.exp(np.cumsum(draws))
        tail = out[cut + 1 :, i]
        live = np.isfinite(tail)
        tail[live] = np.round(path[live], 6)
        out[cut + 1 :, i] = tail
    return out


def wide_csv(days: list[str], columns: list[str], values: np.ndarray, key: str = "date") -> str:
    frame = pd.DataFrame(values, columns=columns)
    frame.insert(0, key, days)
    return frame.to_csv(index=False, float_format=PRICE_FORMAT, lineterminator="\n")


def read_wide(text: str, key: str = "date") -> tuple[list[str], list[str], np.ndarray]:
    frame = pd.read_csv(io.StringIO(text))
    names = [c for c in frame.columns if c != key]
    return frame[key].astype(str).tolist(), names, frame[names].to_numpy(dtype=float)


# --- prompt sections -------------------------------------------------------------------------------------------------

# The tail every portfolio reference script shares: ``weights``, ``gross`` and ``fees`` (date-indexed) to the three
# contracted files. Plain Python; ``{start}`` and ``{end}`` are filled from the item's params.
PORTFOLIO_REPORT = """
START, END = "{start}", "{end}"
ledger = pd.DataFrame({"gross_return": gross, "fees": fees})
ledger["net_return"] = ledger["gross_return"] - ledger["fees"]
ledger["nav"] = (1.0 + ledger["net_return"]).cumprod()
window = ledger.loc[START:END, "net_return"]
equity = pd.concat([pd.Series([1.0]), (1.0 + window).cumprod()], ignore_index=True)
results = {
    "sharpe": float(window.mean() / window.std(ddof=1) * np.sqrt(252)),
    "annual_return": float((1.0 + window).prod() ** (252 / len(window)) - 1.0),
    "max_drawdown": float((1.0 - equity / equity.cummax()).max()),
}
Path("out").mkdir(exist_ok=True)
weights.to_csv("out/positions.csv", index_label="date", date_format="%Y-%m-%d")
ledger.to_csv("out/bar_pnl.csv", index_label="date", date_format="%Y-%m-%d")
Path("out/results.json").write_text(json.dumps(results))
"""

IMPORTS = """import json
from pathlib import Path

import numpy as np
import pandas as pd
"""

DELIVERABLE = """## Deliverable

Write `solution.py` in the working directory. It is run as `python solution.py` from that directory on fresh,
read-only copies of the files under `data/`, so it must read its inputs only from `data/`, be deterministic, and use
only the Python standard library, NumPy and pandas. It must write:

- `out/positions.csv`: a `{key}` column, then one column per stock in the order of the columns of `{price_file}`; one
  row per date of `{price_file}`, in the same order, written {key_format}. Row `t` holds the target weights decided at
  the close of `t` with what is known at that close. Every cell is a number (0 for no position).
- `out/bar_pnl.csv`: the columns `{key},gross_return,fees,net_return,nav`, one row per date of `{price_file}` in the
  same order, following the accounting conventions below.
- `out/results.json`: one JSON object with exactly the keys {keys}, each a number.

Write numbers at full precision; do not round them (pandas' default output does this).
"""

FINAL_ANSWER = """## Final answer

When `solution.py` works, end with a final message that is exactly one JSON object and nothing else:

```json
{{"status": "completed", "claims": {{{claims}}}}}
```

with the values your solution wrote. If the data cannot support a requested number, use
`{{"status": "cannot_compute", "claims": {{...}}, "missing_fields": ["<file>:<column>", ...]}}` instead, with `null`
for each claim you cannot compute and every missing input named once.
"""

ACCOUNTING = """## Accounting conventions

- `w[t]` is the target weight decided at the close of date `t` and held until the close of the next date; `w = 0`
  before the first row. A stock with no quote at a close cannot be held into the next bar.
- `r[t, i]` is the return of stock `i` over the bar that ends at the close of `t`: `close[t] / close[t-1] - 1`{payout}.
- Each row `t` of the ledger: `gross_return = sum_i w[t-1, i] * r[t, i]` (0 on the first row);
  `fees = {cost} * sum_i |w[t, i] - w[t-1, i]|` (a penalty on the change in target weights, charged at the close of
  `t`); `net_return = gross_return - fees`; `nav` compounds `net_return` from 1 (`nav[t] = nav[t-1] * (1 + net_return)`,
  starting from 1 before the first row).
- Over the net returns of the report window: `sharpe` = mean / standard deviation (ddof=1) * sqrt(252), risk-free
  rate 0; `annual_return` = prod(1 + r) ** (252 / N) - 1 for N returns; `max_drawdown` = the largest fall of the
  window's equity curve (starting at 1) from its running peak, as a positive fraction.
"""


def deliverable(
    price_file: str = "data/prices.csv", keys: tuple[str, ...] = PORTFOLIO_METRICS, *, key: str = "date"
) -> str:
    key_format = "`YYYY-MM-DD`" if key == "date" else "exactly as it appears in the input"
    return DELIVERABLE.format(
        price_file=price_file, keys=", ".join(f"`{k}`" for k in keys), key=key, key_format=key_format
    )


def final_answer(keys: tuple[str, ...] = PORTFOLIO_METRICS) -> str:
    return FINAL_ANSWER.format(claims=", ".join(f'"{k}": <number>' for k in keys))


def accounting_text(cost_bps: float, payout: str = "") -> str:
    cost = "0" if not cost_bps else f"{cost_bps / 1e4:g}"
    return ACCOUNTING.format(cost=cost, payout=payout)
