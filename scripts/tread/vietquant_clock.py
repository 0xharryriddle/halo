"""Cross-check the shared financial evaluator's publication clock on an unscored synthetic tape."""

import argparse
import csv
import io
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from tread_quant.families.base import World
from tread_quant.families.point_in_time import REPORT_COLUMNS, REPORTS, PointInTimeFundamentals, Report
from tread_quant.items import TRAP

VIETQUANT_COMMIT = "05a6b344942b9420b848ea2fb87d7182b3b95909"
ASSETS = ("TOY0", "TOY1", "TOY2")
TAPE = """symbol,field,period,value,available_at,revision
TOY0,surprise,2024-06-30,20,2024-07-22T12:00:00Z,new-quarter
TOY1,surprise,2024-03-31,0,2024-04-22T12:00:00.500001Z,zero-release
TOY0,surprise,2024-03-31,12,2024-07-23T12:00:00Z,old-quarter-restated
TOY2,surprise,2024-06-30,-4,2024-07-23T12:00:00.000001Z,not-yet
TOY0,surprise,2024-03-31,10,2024-04-22T19:00:00.500000+07:00,first-release
TOY0,surprise,2024-03-31,11,2024-04-23T12:00:00Z,same-quarter-correction
"""
# Hand-derived (Tread, VietQuant) pairs in asset order. A late Q1 filing is not the latest fiscal quarter.
CASES = (
    ("before_release", "2024-04-22T12:00:00.499999Z", ((None, None), (None, None), (None, None))),
    ("at_release", "2024-04-22T12:00:00.500000Z", ((10, 10), (None, None), (None, None))),
    ("same_instant_offset", "2024-04-22T07:00:00.500000-05:00", ((10, 10), (None, None), (None, None))),
    ("after_release", "2024-04-22T12:00:00.500001Z", ((10, 10), (0, 0), (None, None))),
    ("same_period_revision", "2024-04-23T12:00:00Z", ((11, 11), (0, 0), (None, None))),
    ("new_period", "2024-07-22T12:00:00Z", ((20, 20), (0, 0), (None, None))),
    ("old_period_restatement", "2024-07-23T12:00:00Z", ((12, 20), (0, 0), (None, None))),
)


def _tread_rows():
    reports = io.StringIO()
    writer = csv.writer(reports)
    writer.writerow(REPORT_COLUMNS)
    writer.writerows(
        (r["revision"], r["symbol"], r["period"], r["available_at"], r["value"])
        for r in csv.DictReader(io.StringIO(TAPE))
    )
    family = PointInTimeFundamentals()
    prices = np.ones((1, len(ASSETS)))
    for _, cutoff, _ in CASES:
        # The family's clock gates raw filings; its truth calculation chooses among those visible at this one close.
        visible = family.known_table(REPORTS, reports.getvalue(), cutoff, TRAP)
        world = World([cutoff], list(ASSETS), prices)
        world.reports = [
            Report(r["symbol"], r["period_end"], 0, float(r["surprise"]), r["available_at"], r["report_id"])
            for r in csv.DictReader(io.StringIO(visible))
        ]
        yield [None if np.isnan(value) else float(value) for value in family.known_surprise(world)[0]]


def _vietquant_rows(repo: Path):
    modules = ("data/fundamentals.py", "core/identity.py")
    members = ("__init__.py", *modules, *(str(Path(m).parent / "__init__.py") for m in modules))
    git = ["git", "--no-replace-objects", "--no-lazy-fetch", "-C", repo]
    git_env = {"PATH": os.environ["PATH"], "GIT_ALLOW_PROTOCOL": ""}
    commit = subprocess.check_output(
        [*git, "rev-parse", "--verify", f"{VIETQUANT_COMMIT}^{{commit}}"],
        env=git_env,
        stderr=subprocess.PIPE,
        text=True,
    ).strip()
    if commit != VIETQUANT_COMMIT:
        raise ValueError(f"expected the approved commit, got {commit}")
    with tempfile.TemporaryDirectory() as tmp:
        for member in members:
            path = Path(tmp) / "vietquant" / member
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("wb") as blob:
                subprocess.run(
                    [*git, "cat-file", "blob", f"{commit}:src/vietquant/{member}"],
                    env=git_env,
                    stdout=blob,
                    stderr=subprocess.PIPE,
                    text=True,
                    check=True,
                )
        result = subprocess.run(
            [sys.executable, "-I", "-S", Path(__file__).with_name("_vietquant_asof.py"), tmp],
            input=json.dumps([TAPE, [cutoff for _, cutoff, _ in CASES], ASSETS]),
            env={},
            capture_output=True,
            text=True,
            check=True,
        )
    return json.loads(result.stdout)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--vietquant-repo", type=Path, required=True, help="Local Git repository containing the pinned commit"
    )
    args = parser.parse_args(argv)
    try:
        vietquant = _vietquant_rows(args.vietquant_repo)
    except (OSError, subprocess.CalledProcessError, ValueError) as exc:
        detail = exc.stderr.strip() if isinstance(exc, subprocess.CalledProcessError) and exc.stderr else str(exc)
        print(f"Cannot check VietQuant {VIETQUANT_COMMIT} from {args.vietquant_repo}: {detail}", file=sys.stderr)
        return 2

    observations = []
    for (case, cutoff, expected), tread, other in zip(CASES, _tread_rows(), vietquant, strict=True):
        for asset, want, left, right in zip(ASSETS, expected, tread, other, strict=True):
            status = "unexpected" if (left, right) != want else "agree" if left == right else "expected_difference"
            observations.append(
                {
                    "case": case,
                    "cutoff": cutoff,
                    "asset": asset,
                    "tread": left,
                    "vietquant": right,
                    "expected": {"tread": want[0], "vietquant": want[1]},
                    "status": status,
                }
            )
    failed = any(row["status"] == "unexpected" for row in observations)
    print(
        json.dumps(
            {
                "scope": "Unscored evaluator cross-check for Qwen and GPT-OSS; not a model score.",
                "family": PointInTimeFundamentals.name,
                "vietquant_commit": VIETQUANT_COMMIT,
                "verdict": "fail" if failed else "pass",
                "observations": observations,
            },
            indent=2,
            allow_nan=False,
        )
    )
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
