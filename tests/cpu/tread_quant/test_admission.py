"""Admission separates causal references from executable negative controls."""

import numpy as np
import pytest

from tread_quant.controls import CONTROLS, LITERAL_CONTROLS, LITERAL_RESULTS
from tread_quant.families import FAMILIES, get_family
from tread_quant.families.no_edge import TRIALS_FILE, NoEdge
from tread_quant.families.return_algebra import ReturnAlgebra
from tread_quant.items import FINAL, TRAIN, TRAP
from tread_quant.oracles import INCONCLUSIVE, NOT_APPLICABLE, PASS, PROBES, Grade, Probe, grade, grade_seed
from tread_quant.runner import LocalExecutor
from tread_quant.selfcheck import _reference_check, admit, canonical_message

pytestmark = pytest.mark.cpu


@pytest.mark.parametrize(
    ("name", "variant"), [(name, variant) for name, family in FAMILIES.items() for variant in family.variants]
)
@pytest.mark.parametrize("seed", [0, 4])
def test_admission_catches_mutants_and_literal_outputs(name: str, variant: str, seed: int) -> None:
    family = get_family(name)
    item = family.build(seed, variant, FINAL if family.protected else TRAIN)
    report = admit(family, item, LocalExecutor())
    assert report.ok, [(check.name, check.detail) for check in report.checks if not check.ok]

    probes = report.to_json().get("reference_probes", {})
    assert probes.get("data_sensitivity") == PASS
    assert set(probes) == set(PROBES)
    assert probes["claim"] == PASS
    assert probes["future_perturbation"] == (PASS if item.cuts else NOT_APPLICABLE)
    assert probes["fit"] == probes["holdout_touch"] == (PASS if item.output.staged else NOT_APPLICABLE)

    if item.cuts:
        changed = family.sensitivity_world(item, np.random.default_rng(seed))
        assert changed is not None and item.output.positions is not None
        first = int(item.truth.fit["chosen"][1:]) if item.truth.fit else item.params.get("first_decision", 0)
        cut = item.output.positions.keys[first]
        assert family.known_view(item, item.files, cut) != family.known_view(changed, changed.files, cut)

    reference, *negatives = report.checks
    assert reference.reward == 1
    expected = {script.name: script.caught_by for script in family.mutants_for(variant)}
    expected.update({script.name: script.caught_by for script in CONTROLS.get(name, ()) if variant in script.variants})
    expected.update(dict.fromkeys(LITERAL_CONTROLS, ("data_sensitivity",)))
    assert {check.name: check.expected for check in negatives} == expected
    for check in negatives:
        assert check.reward == 0 and set(expected[check.name]) <= set(check.failed), check
        assert "contract" not in check.failed, check
    literal = next(check for check in negatives if check.name == "literal-output")
    assert not {"decisions", "fit", "ledger", "results", "determinism"}.intersection(literal.failed), literal
    summary = next(check for check in negatives if check.name == LITERAL_RESULTS)
    assert summary.failed == ["data_sensitivity"], summary


def test_admission_blocks_a_required_but_ineffectual_sensitivity_world(monkeypatch: pytest.MonkeyPatch) -> None:
    family = NoEdge()
    monkeypatch.setattr(family, "sensitivity_world", lambda item, rng: item)
    item = family.build(0, TRAP)
    report = admit(family, item, LocalExecutor())
    assert not report.ok
    assert report.reference_probes["data_sensitivity"] == INCONCLUSIVE
    reference = report.checks[0]
    assert not reference.ok and "unchanged: results.json" in reference.detail


def test_not_applicable_cannot_admit_a_declared_sensitivity_probe() -> None:
    family = NoEdge()
    item = family.build(0, TRAP)
    verdict = Grade(item.item_id, "script", {"contract": Probe(PASS), "data_sensitivity": Probe(NOT_APPLICABLE)})
    reference = _reference_check(family.reference(TRAP), item, verdict, family)
    assert not reference.ok and "data_sensitivity" in reference.detail


def test_admission_replays_the_same_changed_data_as_runtime() -> None:
    family = NoEdge()
    item = family.build(0, TRAP)
    changed_inputs = set()

    class RecordingExecutor(LocalExecutor):
        def run(self, script, files, **kwargs):
            if files[TRIALS_FILE] != item.files[TRIALS_FILE]:
                changed_inputs.add(files[TRIALS_FILE])
            return super().run(script, files, **kwargs)

    executor = RecordingExecutor()
    verdict = grade(
        executor,
        family.reference(TRAP).render(item),
        item,
        family,
        message=canonical_message(item),
        seed=grade_seed(item.item_id),
    )
    assert verdict.reward == 1
    (runtime_world,) = changed_inputs
    changed_inputs.clear()
    assert admit(family, item, executor).ok
    assert changed_inputs == {runtime_world}


@pytest.mark.parametrize("exit_code", [0, 1], ids=["missing-outputs", "execution-failed"])
def test_bad_rerun_is_inconclusive_not_a_sensitivity_mismatch(exit_code: int) -> None:
    family = ReturnAlgebra()
    item = family.build(0, TRAP)
    name, text = next(iter(item.files.items()))
    script = (
        "from pathlib import Path\n"
        f"if Path({name!r}).read_text().splitlines()[1] != {text.splitlines()[1]!r}:\n"
        f"    raise SystemExit({exit_code})\n" + family.reference(TRAP).render(item)
    )
    verdict = grade(LocalExecutor(), script, item, family, seed=grade_seed(item.item_id))
    assert verdict.status("contract") == verdict.status("determinism") == PASS
    assert verdict.status("data_sensitivity") == INCONCLUSIVE
    assert verdict.reward == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
