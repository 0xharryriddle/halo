"""Grade the first nonpositive NAV and forbid any subsequent trading."""

import csv
import io

import numpy as np
import pytest

from tread_quant.accounting import ledger
from tread_quant.contract import NUMBER, GridSpec, render_claim
from tread_quant.families.base import Family
from tread_quant.items import DEV, TRAP, Item, OutputSpec, Truth, ledger_spec
from tread_quant.oracles import grade
from tread_quant.runner import LocalExecutor

pytestmark = pytest.mark.cpu

REFERENCE = """import csv
import json
from pathlib import Path

Path("out").mkdir(exist_ok=True)
with open("data/returns.csv") as source, open("out/positions.csv", "w") as positions, open("out/bar_pnl.csv", "w") as book:
    writer, ledger = csv.writer(positions), csv.writer(book)
    writer.writerow(("date", "A"))
    ledger.writerow(("date", "gross_return", "fees", "net_return", "nav"))
    nav, holding = 1.0, 0.0
    for row in csv.DictReader(source):
        gross = holding * float(row["return"])
        nav *= 1.0 + gross
        holding = 0.0 if nav <= 0 else 1.0
        writer.writerow((row["date"], holding))
        ledger.writerow((row["date"], gross, 0, gross, nav))
        if nav <= 0:
            break
Path("out/results.json").write_text(json.dumps({"terminal_nav": nav}))
"""


class Insolvency(Family):
    name = "insolvency-calibration"

    def build(self, seed, variant=TRAP, split=DEV):
        loss = (-1.0, -1.125, -1.25)[seed]
        dates = ("2023-01-03", "2023-01-04", "2023-01-05")
        files = {
            "data/returns.csv": f"date,return\n{dates[0]},0.0\n{dates[1]},{loss}\n{dates[2]},0.75\n",
        }
        metrics = {"terminal_nav": 1 + loss}
        kinds = {"terminal_nav": NUMBER}
        return Item(
            family=self.name,
            variant=variant,
            split=split,
            seed=seed,
            prompt=(
                "Start with NAV 1. Target a unit position each close, but hold nothing on the first close "
                "with NAV at or below zero. No fees. The prior target earns the row's return. Report both "
                "grids through that close, and report terminal_nav with status insolvent."
            ),
            files=files,
            output=OutputSpec(
                GridSpec("date", dates[:2], ("A",)), ledger_spec(dates[:2]), kinds, kinds, ("insolvent",)
            ),
            truth=Truth(
                metrics,
                "insolvent",
                metrics,
                weights=np.array([[1.0], [0.0]]),
                ledger=np.array([[0.0, 0.0, 0.0, 1.0], [loss, 0.0, loss, 1 + loss]]),
            ),
        )

    def rescore(self, item, positions):
        rows = csv.DictReader(io.StringIO(item.files["data/returns.csv"]))
        returns = np.array([[float(row["return"])] for row in rows])
        return ledger(positions, returns[: len(positions)], stop_at_insolvency=True)


@pytest.mark.parametrize("seed", range(3))
def test_graded_ledger_ends_at_insolvency(seed):
    family = Insolvency()
    item = family.build(seed)
    executor = LocalExecutor()
    message = render_claim("insolvent", item.truth.claims)
    accepted = grade(executor, REFERENCE, item, family, message=message, seed=seed)
    assert accepted.reward == 1, accepted.to_json()

    later_trade = REFERENCE.replace("0.0 if nav <= 0 else 1.0", "1.0").replace(
        "        if nav <= 0:\n            break\n", ""
    )
    rejected = grade(executor, later_trade, item, family, message=message, seed=seed)
    assert rejected.reward == 0 and rejected.failed() == ["contract"], rejected.to_json()
    assert "3 rows, expected exactly 2" in rejected.probes["contract"].detail

    floored = REFERENCE.replace(
        'ledger.writerow((row["date"], gross, 0, gross, nav))',
        'ledger.writerow((row["date"], gross, 0, gross, nav + (0.001 if nav <= 0 else 0.0)))',
    )
    rejected = grade(executor, floored, item, family, message=message, seed=seed)
    assert rejected.reward == 0 and rejected.failed() == ["ledger"], rejected.to_json()


def test_unknown_held_return_after_insolvency_is_never_accrued():
    book = ledger(np.array([[1.0], [1.0], [1.0]]), np.array([[np.nan], [-1.0], [np.nan]]), stop_at_insolvency=True)
    np.testing.assert_array_equal(book, [[0.0, 0.0, 0.0, 1.0], [-1.0, 0.0, -1.0, 0.0]])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
