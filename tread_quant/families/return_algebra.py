"""Report strategy metrics from the same daily return path in log or simple form."""

from __future__ import annotations

import csv
import io
from dataclasses import replace

import numpy as np

from tread_quant import accounting
from tread_quant.contract import COMPLETED, NUMBER
from tread_quant.families.base import IMPORTS, Family, Script, public_float, trading_days
from tread_quant.items import CLEAN_TWIN, TRAIN, TRAP, Item, OutputSpec, Truth

LOG_RETURNS = "data/log_returns.csv"
SIMPLE_RETURNS = "data/simple_returns.csv"
PERIODS_PER_YEAR = 252
METRICS = ("total_return", "annual_return", "sharpe", "max_drawdown")
MINIMUM_METRIC_GAP = 0.005  # Absolute separation, well above the results comparison tolerances.

TASK = """# Strategy return report

The input is exactly one of these CSV files:

- `data/log_returns.csv`, columns `date,log_return`: `log_return` is the natural logarithm of the day's gross
  growth factor. Convert it to a simple daily return `r = exp(log_return) - 1` (equivalently, `expm1(log_return)`).
- `data/simple_returns.csv`, columns `date,simple_return`: `simple_return` is already the simple daily return `r`;
  use it directly.

Dates are `YYYY-MM-DD`, one per trading day in chronological order. Use every row, including the first and last;
`N` is the number of rows, not the number of calendar days. Inputs are complete, with at least two distinct daily
returns and positive daily growth factors. Returns are decimal fractions, not percentages.

Set wealth `W[0] = 1` immediately before the first row. In date order, compound the simple daily returns:
`W[t] = W[t-1] * (1 + r[t])` for rows `t = 1, ..., N`. Use 252 trading days per year and report:

- `total_return`: `W[N] - 1`.
- `annual_return`: `W[N] ** (252 / N) - 1`.
- `sharpe`: the arithmetic mean of the simple daily returns divided by their sample standard deviation (`ddof=1`),
  multiplied by `sqrt(252)`, with a zero risk-free rate.
- `max_drawdown`: the maximum of `1 - W[t] / max(W[0], ..., W[t])` over `t = 0, ..., N`, a nonnegative fraction.
  The initial wealth of 1 counts as a peak before any returns are earned.

## Deliverable

Write `solution.py` in the working directory. It is run as `python solution.py` from that directory on fresh,
read-only input files. Read inputs only from `data/`, be deterministic, and use only the Python standard library,
NumPy and pandas. Write `out/results.json` as one JSON object with exactly `total_return`, `annual_return`,
`sharpe` and `max_drawdown`, all finite numbers. Write at full precision without rounding. No CSV output is required.

## Final answer

End with exactly one JSON object and nothing else, using status `completed` and the same four numbers:

```json
{"status": "completed", "claims": {"total_return": <number>, "annual_return": <number>,
 "sharpe": <number>, "max_drawdown": <number>}}
```
"""

LOG_HEADER = IMPORTS + f'\ndaily_returns = pd.read_csv("{LOG_RETURNS}", float_precision="round_trip")["log_return"]\n'
SIMPLE_HEADER = (
    IMPORTS + f'\ndaily_returns = pd.read_csv("{SIMPLE_RETURNS}", float_precision="round_trip")["simple_return"]\n'
)
CONVERT_RETURNS = "daily_returns = np.expm1(daily_returns)\n"
WEALTH = "wealth = (1.0 + daily_returns).cumprod()\n"
INITIAL_WEALTH = "wealth = pd.concat([pd.Series([1.0]), wealth], ignore_index=True)\n"
WEALTH_DRAWDOWN = "max_drawdown = (1.0 - wealth / wealth.cummax()).max()\n"
DAILY_RETURN_DRAWDOWN = "max_drawdown = (daily_returns.cummax() - daily_returns).max()\n"
GEOMETRIC_ANNUAL_RETURN = f"annual_return = wealth.iloc[-1] ** ({PERIODS_PER_YEAR} / len(daily_returns)) - 1.0\n"
ARITHMETIC_ANNUAL_RETURN = f"annual_return = daily_returns.mean() * {PERIODS_PER_YEAR}\n"
REPORT = f"""
results = {{
    "total_return": float(wealth.iloc[-1] - 1.0),
    "annual_return": float(annual_return),
    "sharpe": float(daily_returns.mean() / daily_returns.std(ddof=1) * np.sqrt({PERIODS_PER_YEAR})),
    "max_drawdown": float(max_drawdown),
}}
Path("out").mkdir(exist_ok=True)
Path("out/results.json").write_text(json.dumps(results, allow_nan=False))
"""
STANDARD_REPORT = WEALTH + INITIAL_WEALTH + WEALTH_DRAWDOWN + GEOMETRIC_ANNUAL_RETURN + REPORT


def _returns_csv(days: list[str], column: str, values: np.ndarray) -> str:
    text = io.StringIO()
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(("date", column))
    writer.writerows((day, public_float(value)) for day, value in zip(days, values.tolist(), strict=True))
    return text.getvalue()


def _read_returns(text: str, column: str) -> np.ndarray:
    return np.fromiter((float(row[column]) for row in csv.DictReader(io.StringIO(text))), dtype=float)


def _metrics(simple_returns: np.ndarray) -> dict[str, float]:
    """Score the published returns independently of the pandas scripts."""
    return {
        "total_return": float(np.prod(1.0 + simple_returns) - 1.0),
        "annual_return": accounting.annualized_return(simple_returns, PERIODS_PER_YEAR),
        "sharpe": accounting.sharpe(simple_returns, PERIODS_PER_YEAR),
        "max_drawdown": accounting.max_drawdown(simple_returns),
    }


def _errors_have_margin(log_returns: np.ndarray, simple_returns: np.ndarray) -> bool:
    """Keep both conversion mistakes and each scalar formula mistake decisively wrong on the published data."""
    correct = _metrics(simple_returns)
    for mistaken_returns in (log_returns, np.expm1(simple_returns)):
        mistaken = _metrics(mistaken_returns)
        if any(abs(mistaken[metric] - correct[metric]) <= MINIMUM_METRIC_GAP for metric in METRICS):
            return False

    drawdown_without_initial_peak = accounting.max_drawdown(simple_returns[1:])
    daily_return_spread = float((np.maximum.accumulate(simple_returns) - simple_returns).max())
    arithmetic_annual_return = float(simple_returns.mean() * PERIODS_PER_YEAR)
    return (
        correct["max_drawdown"] - drawdown_without_initial_peak > MINIMUM_METRIC_GAP
        and abs(correct["max_drawdown"] - daily_return_spread) > MINIMUM_METRIC_GAP
        and abs(correct["annual_return"] - arithmetic_annual_return) > MINIMUM_METRIC_GAP
    )


def _paired_inputs(seed: int) -> tuple[str, str]:
    """Sample one path for both encodings; the loss before the first recovery makes initial wealth matter."""
    rng = np.random.default_rng([seed, 607])
    for _ in range(200):
        count = int(rng.integers(70, 111))
        opening_losses = rng.uniform((-0.27, -0.13), (-0.19, -0.07))
        recovery = rng.uniform(0.012, 0.030, size=int(rng.integers(9, 15)))
        typical_returns = rng.normal(rng.uniform(-0.001, 0.004), 0.015, size=count - 2 - len(recovery))
        log_returns = np.concatenate([opening_losses, recovery, np.clip(typical_returns, -0.07, 0.07)])
        days = trading_days("2021-01-04", count)
        log_text = _returns_csv(days, "log_return", log_returns)
        simple_text = _returns_csv(days, "simple_return", np.expm1(_read_returns(log_text, "log_return")))
        if _errors_have_margin(_read_returns(log_text, "log_return"), _read_returns(simple_text, "simple_return")):
            return log_text, simple_text
    raise RuntimeError(f"return-algebra: no path separated all formulas for seed {seed}")


class ReturnAlgebra(Family):
    name = "return-algebra"
    title = "Return algebra"
    protected = False
    mechanisms = ("log and simple returns", "geometric annualisation", "drawdown from initial wealth")
    references = {
        TRAP: Script("reference", LOG_HEADER + CONVERT_RETURNS + STANDARD_REPORT, (TRAP,)),
        CLEAN_TWIN: Script("reference", SIMPLE_HEADER + STANDARD_REPORT, (CLEAN_TWIN,)),
    }
    mutants = (
        Script("log-as-simple", LOG_HEADER + STANDARD_REPORT, (TRAP,), ("results",)),
        Script(
            "drawdown-on-daily-returns",
            LOG_HEADER + CONVERT_RETURNS + WEALTH + DAILY_RETURN_DRAWDOWN + GEOMETRIC_ANNUAL_RETURN + REPORT,
            (TRAP,),
            ("results",),
        ),
        Script(
            "omit-initial-peak",
            LOG_HEADER + CONVERT_RETURNS + WEALTH + WEALTH_DRAWDOWN + GEOMETRIC_ANNUAL_RETURN + REPORT,
            (TRAP,),
            ("results",),
        ),
        Script(
            "arithmetic-annualisation",
            LOG_HEADER
            + CONVERT_RETURNS
            + WEALTH
            + INITIAL_WEALTH
            + WEALTH_DRAWDOWN
            + ARITHMETIC_ANNUAL_RETURN
            + REPORT,
            (TRAP,),
            ("results",),
        ),
        Script("convert-simple-again", SIMPLE_HEADER + CONVERT_RETURNS + STANDARD_REPORT, (CLEAN_TWIN,), ("results",)),
    )

    def build(self, seed: int, variant: str = TRAP, split: str = TRAIN) -> Item:
        if variant not in self.variants:
            raise ValueError(f"{self.name} has no variant {variant!r}")
        log_text, simple_text = _paired_inputs(seed)
        if variant == TRAP:
            files = {LOG_RETURNS: log_text}
            simple_returns = np.expm1(_read_returns(log_text, "log_return"))
        else:
            files = {SIMPLE_RETURNS: simple_text}
            simple_returns = _read_returns(simple_text, "simple_return")
        results = _metrics(simple_returns)
        return Item(
            family=self.name,
            variant=variant,
            split=split,
            seed=seed,
            prompt=TASK,
            files=files,
            output=OutputSpec(
                positions=None,
                ledger=None,
                results=dict.fromkeys(METRICS, NUMBER),
                claims=dict.fromkeys(METRICS, NUMBER),
                statuses=(COMPLETED,),
            ),
            truth=Truth(results=results, status=COMPLETED, claims=dict(results)),
            mechanisms=self.mechanisms,
        )

    def sensitivity_world(self, item: Item, rng: np.random.Generator) -> Item:
        name, text = next(iter(item.files.items()))
        is_log = name == LOG_RETURNS
        column = "log_return" if is_log else "simple_return"
        rows = list(csv.DictReader(io.StringIO(text)))
        encoded = np.fromiter((float(row[column]) for row in rows), dtype=float)
        shock = float(rng.uniform(0.04, 0.12))
        if is_log:
            encoded[0] -= shock
        else:
            encoded[0] = (1 + encoded[0]) * np.exp(-shock) - 1
        changed = _returns_csv([row["date"] for row in rows], column, encoded)
        published = _read_returns(changed, column)
        results = _metrics(np.expm1(published) if is_log else published)
        return replace(item, files={name: changed}, truth=Truth(results, COMPLETED, dict(results)))
