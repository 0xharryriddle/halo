"""Separate serialization variance from numerical errors across the family registry."""

import json

import pytest

from tread_quant.contract import INTEGER, render_claim
from tread_quant.families import FAMILIES
from tread_quant.items import CLEAN_TWIN, DEV, TRAP
from tread_quant.oracles import (
    CLAIM_ATOL,
    CLAIM_RTOL,
    LEDGER_ATOL,
    NAV_RTOL,
    PREFIX_ATOL,
    REPEAT_ATOL,
    RESULT_ATOL,
    RESULT_RTOL,
    WEIGHT_ATOL,
    ZERO_WEIGHT_ATOL,
    grade,
)
from tread_quant.runner import LocalExecutor

pytestmark = pytest.mark.cpu

ALTERNATE_SERIALIZATION = """
import csv
import io

for path in Path("out").glob("*.csv"):
    rows = list(csv.reader(io.StringIO(path.read_text())))
    for row in rows[1:]:
        row[1:] = [format(float(cell), ".17e") for cell in row[1:]]
    rendered = io.StringIO()
    csv.writer(rendered, quoting=csv.QUOTE_ALL, lineterminator="\\n").writerows(rows)
    path.write_text(rendered.getvalue().removesuffix("\\n"))
for path in Path("out").glob("*.json"):
    obj = json.loads(path.read_text())
    if Path("out/folds.csv").is_file():
        obj = {key: float(value) for key, value in obj.items()}
    path.write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\\n")
"""


def test_freeze_serializer_only_tolerances():
    assert (WEIGHT_ATOL, LEDGER_ATOL, NAV_RTOL, RESULT_ATOL, RESULT_RTOL) == (1e-8,) * 5
    assert (CLAIM_ATOL, CLAIM_RTOL, PREFIX_ATOL, REPEAT_ATOL) == (1e-8, 1e-8, 1e-10, 1e-12)
    assert ZERO_WEIGHT_ATOL == 1e-12


@pytest.mark.parametrize("name", sorted(FAMILIES))
@pytest.mark.parametrize(("seed", "variant"), ((0, TRAP), (4, CLEAN_TWIN), (9, TRAP)))
def test_published_artifacts_pass_two_serializers_and_reject_error(name, seed, variant):
    family = FAMILIES[name]
    item = family.build(seed, variant, DEV)
    # The boundary under test is settlement of a canonical artifact, not causal perturbation.
    item.cuts = ()
    script = family.reference(variant).render(item)
    message = render_claim(item.truth.status, item.truth.claims, item.truth.missing_fields)
    executor = LocalExecutor()
    canonical = grade(executor, script, item, family, message=message, seed=seed)
    assert canonical.reward == 1, canonical.to_json()
    body = json.loads(message)
    for key, kind in item.output.claims.items():
        if kind == INTEGER:
            body["claims"][key] = float(body["claims"][key])
    second_message = "```json\n" + json.dumps(body, sort_keys=True, indent=2) + "\n```"
    alternate = script + ALTERNATE_SERIALIZATION
    accepted = grade(executor, alternate, item, family, message=second_message, seed=seed)
    assert accepted.reward == 1, accepted.to_json()

    key, value = next((key, value) for key, value in item.truth.results.items() if type(value) in (int, float))
    tolerance = RESULT_ATOL + RESULT_RTOL * abs(value)
    incorrect = value + (1 if item.output.results[key] == INTEGER else 1.01 * tolerance)
    wrong = (
        alternate
        + f"""\npath = Path("out/results.json")
if path.is_file():
    changed = json.loads(path.read_text())
    changed[{key!r}] = {incorrect!r}
    path.write_text(json.dumps(changed))
"""
    )
    rejected = grade(executor, wrong, item, family, message=second_message, seed=seed)
    assert rejected.reward == 0 and "results" in rejected.failed(), rejected.to_json()
    assert rejected.status("contract") == "pass"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
