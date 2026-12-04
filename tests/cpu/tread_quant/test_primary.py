"""Locked-design inference from frozen per-item Halo trajectories."""

import hashlib
import json
from pathlib import Path

import pytest
from ruamel.yaml import YAML

from scripts.tread.eval_matrix import METHODOLOGY_SHA256
from tread_quant import primary
from tread_quant.store import write_jsonl

pytestmark = pytest.mark.cpu

CONFIGS = Path(__file__).resolve().parents[3] / "tread_quant" / "configs"
COUNTS = YAML(typ="safe").load(CONFIGS / "final-split.yaml")
OUT = COUNTS["eval-out"]
IN = COUNTS["eval-in"]
ARMS = ("raw-base", "prompted-base", "trained")


def _known_score(arm, family, i, variant, seed):
    if variant == "clean_twin":
        return arm != "trained" or i != 0
    cut = {"raw-base": 6, "prompted-base": 12, "trained": 21 + 3 * seed}[arm]
    return family in OUT and i < cut


@pytest.fixture
def build_matrix(tmp_path):
    def build(score, *, fault=None, links=None, omit_pair=None):
        matrix = tmp_path / "matrix"
        matrix.mkdir()
        manifest = tmp_path / "final.manifest.jsonl"
        records = []
        for family, count in (IN | OUT).items():
            for i in range(count):
                if (family, i) == omit_pair:
                    continue
                pair = f"{family}-{i}"
                for variant in ("trap", "clean_twin"):
                    item_id = f"{pair}-{variant}"
                    records.append(
                        {
                            "item_id": item_id,
                            "pair_id": pair,
                            "family": family,
                            "seed": i,
                            "variant": variant,
                            "split": "final",
                            "public_sha256": hashlib.sha256(item_id.encode()).hexdigest(),
                            "files_sha256": (links or {}).get((family, i, variant), {}),
                        }
                    )
        write_jsonl(manifest, records)
        for arm in ARMS:
            folder = matrix / arm
            folder.mkdir()
            for seed in (0, 1, 2):
                path = folder / f"seed-{seed}.jsonl"
                meta = {"type": "meta", "env_type": "tread_quant", "split": "final", "num_samples": 1, "max_turns": 6}
                episodes = []
                for record in records:
                    family, i, variant = (record[k] for k in ("family", "seed", "variant"))
                    bad = fault(arm, family, i, variant, seed) if fault else None
                    if bad == "missing":
                        continue
                    reward = int(score(arm, family, i, variant, seed))
                    info = {"tread_quant_verdict": {"family": family, "variant": variant, "reward": reward}}
                    episode = {
                        "type": "episode",
                        "id": record["item_id"],
                        "sample_index": 0,
                        "reward": reward,
                        "success": bool(reward),
                        "done": True,
                        "truncated": False,
                        "info": {**info, "completed": True},
                    }
                    if bad == "infra":
                        episode.update(
                            reward=0.0, success=False, info={"episode_invalid": True, "sandbox_fault": "infra"}
                        )
                    elif bad == "cap":
                        episode.update(
                            reward=0.0, success=False, truncated=True, info={"output_budget_exhausted": True}
                        )
                    elif bad == "timeout":
                        info["tread_quant_verdict"].update(reward=0, failed={"contract": "candidate timed out"})
                        episode.update(reward=0.0, success=False, info=info)
                    elif bad == "format":
                        info["tread_quant_verdict"].update(reward=0, failed={"contract": "invalid claim format"})
                        episode.update(reward=0.0, success=False, info=info)
                    episodes.append(episode)
                write_jsonl(path, [meta, *episodes])
        (matrix / "eval_summary.json").write_text(
            json.dumps(
                {
                    "schema": "tread-eval-summary/1",
                    "split": "final",
                    "seeds": [0, 1, 2],
                    "arms": [
                        {
                            "name": arm,
                            "model": "fixture/trained" if arm == "trained" else "fixture/base",
                            "prompt_sha256": METHODOLOGY_SHA256 if arm == "prompted-base" else None,
                        }
                        for arm in ARMS
                    ],
                }
            )
        )
        return matrix, manifest

    return build


def test_locked_contrasts_recover_seed_averaged_effect_and_stay_separate(build_matrix):
    matrix, manifest = build_matrix(_known_score)
    report = primary.analyze_matrix(matrix, [manifest])
    assert report["schema"] == "tread-primary-analysis/1"
    assert report["decision"] == "superior"
    held_out = report["primary"]
    assert held_out["scheduled_items"] == 90
    assert held_out["arms"]["trained"]["research_correct_percent"] == pytest.approx(80)
    assert held_out["arms"]["raw-base"]["research_correct_percent"] == pytest.approx(20)
    raw, prompted = (held_out["contrasts"][arm] for arm in ARMS[:2])
    assert raw["discordance"] == {"wins": 162, "losses": 0, "ties": 108, "unevaluable": 0}
    assert raw["eligible_items"] == 90
    assert raw["clusters"] == 90
    assert raw["item_weighted"]["effective_clusters"] == pytest.approx(90)
    for contrast, expected in ((raw, 60), (prompted, 40)):
        for kind in ("item_weighted", "equal_family"):
            effect = contrast[kind]
            lo, hi = effect["ci95_pp"]
            assert effect["effect_pp"] == pytest.approx(expected)
            assert 0 < lo < expected < hi
            assert effect["interval_method"] == "stratified_cluster_percentile"
    pooled = report["secondary"]["pooled"]
    twins = report["secondary"]["clean_twin"]
    assert pooled["scheduled_items"] == 306
    assert pooled["contrasts"]["raw-base"]["item_weighted"]["effect_pp"] == pytest.approx(100 * 44 / 306)
    raw_twin = twins["contrasts"]["raw-base"]
    assert raw_twin["item_weighted"]["effect_pp"] == pytest.approx(-100 * 10 / 153)
    assert raw_twin["item_weighted"]["ci95_pp"][1] < 0
    assert raw_twin["discordance"]["losses"] == 30
    assert report["secondary"]["trap_twin_outcomes"]["trained"] == {
        "both": 207,
        "trap_only": 9,
        "twin_only": 222,
        "neither": 21,
        "unevaluable": 0,
    }
    mde = report["minimum_detectable_effect"]
    assert mde["alpha_two_sided"] == 0.05 and mde["power"] == 0.8
    assert mde["primary"]["units"] == 90 and mde["pooled"]["units"] == 153
    assert mde["primary"]["pp_per_sqrt_unit_variance"] == pytest.approx(29.531, abs=0.002)
    assert mde["pooled"]["pp_per_sqrt_unit_variance"] == pytest.approx(22.65, abs=0.002)


def test_all_equal_has_nonzero_conservative_interval(build_matrix):
    matrix, manifest = build_matrix(lambda *_: True)
    report = primary.analyze_matrix(matrix, [manifest])
    assert report["decision"] == "not_shown"
    for contrast in report["primary"]["contrasts"].values():
        assert contrast["discordance"]["ties"] == 270
        effect = contrast["item_weighted"]
        assert effect["effect_pp"] == 0
        assert effect["interval_method"] == "weighted_hoeffding"
        assert effect["ci95_pp"] == pytest.approx([-28.631, 28.631], abs=0.002)


@pytest.mark.parametrize("fault", ["missing", "infra"])
def test_missing_or_invalid_seed_does_not_shrink_scheduled_denominator(build_matrix, fault):
    def fail_one(arm, family, i, variant, seed):
        if (arm, family, i, variant, seed) == ("trained", "corporate-actions", 0, "trap", 1):
            return fault
        return None

    matrix, manifest = build_matrix(_known_score, fault=fail_one)
    report = primary.analyze_matrix(matrix, [manifest])
    assert report["decision"] == "incomplete"
    trained = report["primary"]["arms"]["trained"]
    assert trained["scheduled"] == 270 and trained["eligible"] == 269
    assert trained["missing" if fault == "missing" else "infra_invalid"] == 1
    assert trained["research_correct_percent"] is None
    raw = report["primary"]["contrasts"]["raw-base"]
    assert raw["status"] == "incomplete" and raw["eligible_items"] == 89
    assert raw["discordance"]["unevaluable"] == 1
    assert raw["item_weighted"]["effect_pp"] is None and raw["item_weighted"]["ci95_pp"] is None
    assert report["secondary"]["clean_twin"]["contrasts"]["raw-base"]["status"] == "complete"


def test_manifest_with_a_missing_whole_world_is_not_the_locked_design(build_matrix):
    matrix, manifest = build_matrix(_known_score, omit_pair=("corporate-actions", 0))
    report = primary.analyze_matrix(matrix, [manifest])
    assert report["decision"] == "incomplete"
    assert report["primary"]["scheduled_items"] == 90
    assert report["primary"]["manifest_items"] == 89
    assert report["primary"]["contrasts"]["raw-base"]["item_weighted"]["ci95_pp"] is None


def test_candidate_failures_are_evaluable_misses(build_matrix):
    def fail_seed(arm, family, i, variant, seed):
        if (arm, family, i, variant) == ("trained", "corporate-actions", 0, "trap"):
            return ("cap", "timeout", "format")[seed]
        return None

    matrix, manifest = build_matrix(_known_score, fault=fail_seed)
    report = primary.analyze_matrix(matrix, [manifest])
    assert report["decision"] == "superior"
    trained = report["primary"]["arms"]["trained"]
    assert trained["eligible"] == 270 and trained["passes"] == 213
    assert trained["missing"] == trained["infra_invalid"] == 0


def test_beating_only_raw_is_not_superiority(build_matrix):
    def score(arm, *item):
        return _known_score("prompted-base" if arm == "trained" else arm, *item)

    matrix, manifest = build_matrix(score)
    report = primary.analyze_matrix(matrix, [manifest])
    raw, prompted = (report["primary"]["contrasts"][arm] for arm in ARMS[:2])
    assert raw["item_weighted"]["ci95_pp"][0] > 0
    assert prompted["item_weighted"]["effect_pp"] == 0
    assert report["decision"] == "not_shown"


def test_shared_draws_keep_cross_family_lineage_intact_through_unscored_twins(build_matrix):
    def score(arm, family, i, variant, _seed):
        return (
            variant == "trap"
            and i < 5
            and (
                (family == "corporate-actions" and arm == "trained")
                or (family == "timestamp-alignment" and arm != "trained")
            )
        )

    links = {}
    for i in range(8):
        left, right = (hashlib.sha256(f"{side}-{i}".encode()).hexdigest() for side in ("left", "right"))
        links["corporate-actions", i, "clean_twin"] = {"other.csv": left}
        links["no-edge", i, "clean_twin"] = {"left.csv": left, "right.csv": right}
        links["timestamp-alignment", i, "trap"] = {"shared.csv": right}
    matrix, manifest = build_matrix(score, links=links)
    report = primary.analyze_matrix(matrix, [manifest])
    raw = report["primary"]["contrasts"]["raw-base"]
    assert raw["clusters"] == 82 and raw["discordant_clusters"] == 5
    assert raw["discordance"] == {"wins": 15, "losses": 15, "ties": 240, "unevaluable": 0}
    effect = raw["item_weighted"]
    assert effect["effective_clusters"] == pytest.approx(90**2 / 106)
    assert effect["effect_pp"] == 0
    # Independent draws in the two families would erase exact cancellation in every shared draw.
    assert effect["interval_method"] == "weighted_hoeffding"


def test_cli_writes_byte_identical_reports_from_same_frozen_inputs(build_matrix):
    matrix, manifest = build_matrix(_known_score)
    out = matrix / "primary_analysis.json"
    args = ["--matrix", str(matrix), "--manifest", str(manifest)]
    primary.main(args)
    first = out.read_bytes()
    primary.main(args)
    assert out.read_bytes() == first
    report = json.loads(first)
    assert report["preregistration_sha256"] == "bc61f2d0470730a2b674b20d57b2b4e7c7c11ef7a35ed50b787a48b2bd6962ec"


def test_frozen_preregistration_bytes():
    config = CONFIGS / "primary-preregistration.yaml"
    assert hashlib.sha256(config.read_bytes()).hexdigest() == (
        "bc61f2d0470730a2b674b20d57b2b4e7c7c11ef7a35ed50b787a48b2bd6962ec"
    )


def test_rejects_non_frozen_prompt_even_with_complete_trajectories(build_matrix):
    matrix, manifest = build_matrix(_known_score)
    path = matrix / "eval_summary.json"
    original = json.loads(path.read_text())
    original["arms"][1]["prompt_sha256"] = "0" * 64
    path.write_text(json.dumps(original))
    with pytest.raises(ValueError, match="methodology prompt"):
        primary.analyze_matrix(matrix, [manifest])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
