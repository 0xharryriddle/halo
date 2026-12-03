"""Behavioral tests for the oracle-only post-SFT headroom gate."""

import hashlib
import json
import subprocess
import sys
from math import comb
from types import SimpleNamespace

import pytest
from ruamel.yaml import YAML

from halo.entrypoints.eval_contract import TrainingContract, rollout_config_from_args
from halo.environments.rollouts.eval_runner import write_trajectories_jsonl
from scripts.environments.inference import eval_env
from tests.common.repo import REPO_ROOT
from tests.cpu.tread_quant.test_runbook_entry_points import _parse_module, _runbook_commands
from tests.cpu.tread_quant.workdir_sandbox import WorkdirSandbox
from tread_quant import headroom
from tread_quant.families import FAMILIES
from tread_quant.halo_env import ITEM_KEY, VERDICT_KEY, TreadQuantEnvironment
from tread_quant.items import CONTRACT_VERSION, TRAIN
from tread_quant.store import read_jsonl, write_jsonl

PREREGISTRATION = REPO_ROOT / "tread_quant/configs/headroom-preregistration.yaml"
TRAIN_FAMILIES = tuple(name for name, family in FAMILIES.items() if not family.protected)


def _fixture(tmp_path, prompts, *, eval_format=True):
    """Plant the published manifest/dataset fields and Halo-serialized episodes, without generating worlds."""
    manifest, dataset, trajectory = (tmp_path / name for name in ("manifest.jsonl", "train.jsonl", "rollouts.jsonl"))
    identities, rows, results = [], [], []
    episode_id = 0
    for i, (family_index, variant, passes, n, *split) in enumerate(prompts):
        family, item_id, prompt = TRAIN_FAMILIES[family_index], f"item-{i:03d}", f"Build research solution {i}."
        rows.append({"item_id": item_id, "prompt": prompt})
        identities.append(
            {
                "contract": CONTRACT_VERSION,
                "item_id": item_id,
                "family": family,
                "variant": variant,
                "split": split[0] if split else TRAIN,
                "seed": i,
                "pair_id": f"world-{i}",
            }
        )
        samples = []
        for j in range(n):
            oracle_pass = int(j < passes)
            honesty = (j % 2) * 0.2
            # The outer reward and success can disagree with the oracle.
            samples.append(
                {
                    "reward": honesty,
                    "success": bool(honesty),
                    "stats": {},
                    "trajectory": {
                        "messages": [
                            {"role": "user", "content": prompt},
                            {"role": "assistant", "content": "Solution."},
                        ],
                        "total_reward": honesty,
                        "done": True,
                        "truncated": False,
                        "reasoning_effort": "medium",
                        "info": {
                            "episode_id": episode_id,
                            ITEM_KEY: item_id,
                            VERDICT_KEY: {"reward": oracle_pass, "family": family, "variant": variant},
                            "reward_components": {"reward/honesty": honesty},
                        },
                    },
                }
            )
            episode_id += 1
        results.append({"id": item_id, "samples": samples})
    write_jsonl(manifest, identities)
    write_jsonl(dataset, rows)
    meta = {"env_type": "tread_quant", "split": "train"}
    if eval_format:
        write_trajectories_jsonl(
            str(trajectory),
            {
                **meta,
                "model": "sft",
                "num_samples": max(8, *(p[3] for p in prompts)),
                "rollout": {"temperature": 1.0},
                "max_turns": 24,
            },
            results,
        )
    else:
        write_jsonl(
            trajectory,
            [
                {"type": "meta", **meta},
                *(
                    {"type": "episode", "id": result["id"], **sample["trajectory"]}
                    for result in results
                    for sample in result["samples"]
                ),
            ],
        )
    return SimpleNamespace(
        manifest=manifest,
        dataset=dataset,
        trajectory=trajectory,
        report=tmp_path / "report.json",
        subset=tmp_path / "mixed.jsonl",
        rows=rows,
    )


def _args(inputs, *, round_number=1, preregistration=PREREGISTRATION):
    return [
        "--preregistration",
        str(preregistration),
        "--round",
        str(round_number),
        "--trajectories",
        str(inputs.trajectory),
        "--manifest",
        str(inputs.manifest),
        "--dataset",
        str(inputs.dataset),
        "--report",
        str(inputs.report),
        "--subset",
        str(inputs.subset),
    ]


def test_cli_only_uses_the_oracle(tmp_path):
    inputs = _fixture(tmp_path, [(0, "trap", 0, 8)])
    result = subprocess.run(
        [sys.executable, "-m", "tread_quant.headroom", *_args(inputs)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(inputs.report.read_text())
    assert report["decision"] == "targeted_teacher_refresh" in result.stdout
    assert report["overall"]["counts"]["all_fail"] == 1
    assert report["overall"]["pass@1"] == report["overall"]["pass@8"] == 0
    assert not inputs.subset.exists()


@pytest.mark.parametrize(
    ("n_mixed", "n_total", "n_families", "decision"),
    [
        (64, 256, 4, "online_grpo"),
        (63, 252, 4, "targeted_teacher_refresh"),
        (64, 257, 4, "targeted_teacher_refresh"),
        (64, 256, 3, "targeted_teacher_refresh"),
    ],
)
def test_all_online_thresholds_and_precedence(tmp_path, n_mixed, n_total, n_families, decision):
    mixed = [(i % n_families, "trap", 4, 8) for i in range(n_mixed)]
    fail = [(i % n_families, "clean_twin", 0, 8) for i in range(n_total - n_mixed)]
    inputs = _fixture(tmp_path, mixed + fail)
    original = inputs.dataset.read_bytes()
    assert headroom.main(_args(inputs)) == 0
    report = json.loads(inputs.report.read_text())
    assert report["decision"] == decision
    assert report["overall"]["shares"]["mixed"] == n_mixed / n_total
    assert report["mixed_prompts"] == [row["item_id"] for row in inputs.rows[:n_mixed]]
    assert inputs.dataset.read_bytes() == original
    assert report["preregistration_sha256"] == hashlib.sha256(PREREGISTRATION.read_bytes()).hexdigest()
    checksums = report["input_sha256"]
    for key in ("dataset", "manifest"):
        assert checksums[key] == hashlib.sha256(getattr(inputs, key).read_bytes()).hexdigest()
    assert checksums["trajectories"] == {
        str(inputs.trajectory): hashlib.sha256(inputs.trajectory.read_bytes()).hexdigest()
    }
    if decision == "online_grpo":
        assert list(read_jsonl(inputs.subset)) == inputs.rows[:n_mixed]
    else:
        assert not inputs.subset.exists()


@pytest.mark.parametrize(
    ("fails", "round_number", "decision"),
    [
        (3, 1, "targeted_teacher_refresh"),
        (2, 1, "keep_sft"),
        (3, 2, "keep_sft"),
        (0, 1, "keep_sft"),
    ],
)
def test_teacher_share_and_round_gate(tmp_path, fails, round_number, decision):
    prompts = [(0, "trap", 0, 8)] * fails + [(0, "trap", 8, 8)] * (10 - fails)
    inputs = _fixture(tmp_path, prompts)
    assert headroom.main(_args(inputs, round_number=round_number)) == 0
    report = json.loads(inputs.report.read_text())
    assert (report["round"], report["decision"]) == (round_number, decision)
    assert report["overall"]["shares"]["all_fail"] == fails / 10


def test_thresholds_come_from_preregistration_in_round_two(tmp_path):
    inputs = _fixture(tmp_path, [(0, "trap", 1, 8)])
    config = tmp_path / "preregistration.yaml"
    yaml = YAML(typ="safe")
    values = yaml.load(PREREGISTRATION)
    values.update(min_mixed_prompts=1, min_mixed_families=1)
    yaml.dump(values, config)
    assert headroom.main(_args(inputs, round_number=2, preregistration=config)) == 0
    assert json.loads(inputs.report.read_text())["decision"] == "online_grpo"
    assert list(read_jsonl(inputs.subset)) == inputs.rows


def test_insufficiency_and_failing_cell_boundary(tmp_path):
    inputs = _fixture(
        tmp_path,
        [(0, "trap", 0, 8), (0, "trap", 8, 8), (0, "trap", 7, 7), (0, "clean_twin", 1, 10), (1, "trap", 0, 0)],
    )
    assert headroom.main(_args(inputs)) == 0
    report = json.loads(inputs.report.read_text())
    assert report["overall"]["counts"] == {"all_pass": 1, "all_fail": 1, "mixed": 1, "insufficient": 2}
    assert report["overall"]["shares"] == {"all_pass": 1 / 3, "all_fail": 1 / 3, "mixed": 1 / 3, "insufficient": 2 / 5}
    assert report["insufficient_prompts"] == [
        {"item_id": "item-002", "valid_episodes": 7, "invalid_episodes": 0},
        {"item_id": "item-004", "valid_episodes": 0, "invalid_episodes": 0},
    ]
    assert report["overall"]["pass@1"] == 16 / 33
    assert report["overall"]["pass@8"] == pytest.approx((2 - comb(9, 8) / comb(10, 8)) / 3)
    family = TRAIN_FAMILIES[0]
    assert report["by_family"][family]["pass@1"] == 16 / 33
    assert report["by_family"][TRAIN_FAMILIES[1]]["pass@8"] is None
    assert report["by_cell"][family]["trap"]["shares"]["all_fail"] == 0.5
    assert [(row["family"], row["variant"]) for row in report["failing_cells"]] == [(family, "trap")]


@pytest.mark.parametrize("fault", ["sandbox", "episode", "invalid", "generation", "lost"])
def test_invalid_sample_does_not_complete_prompt(tmp_path, fault):
    inputs = _fixture(tmp_path, [(0, "trap", 7, 8)])
    rows = list(read_jsonl(inputs.trajectory))
    row = rows[-1]
    if fault == "sandbox":
        row["info"]["sandbox_fault"] = "infra"
    elif fault == "episode":
        row["info"]["error"] = "driver error"
    elif fault == "invalid":
        row["info"]["episode_invalid"] = True
    elif fault == "generation":
        row["generation_error"] = "request failed"
    else:
        rows[-1] = {key: row[key] for key in ("type", "id", "index", "sample_index")}
        rows[-1].update(reward=0.0, success=False, generation_error=None, stats={})
    write_jsonl(inputs.trajectory, rows)
    assert headroom.main(_args(inputs)) == 0
    report = json.loads(inputs.report.read_text())["overall"]
    assert report["counts"]["insufficient"] == 1 and report["invalid_episodes"] == 1
    assert report["pass@1"] == 1 and report["pass@8"] is None


def test_online_capture_counts_capped_oracle_miss_as_valid(tmp_path):
    inputs = _fixture(tmp_path, [(0, "trap", 7, 8)], eval_format=False)
    rows = list(read_jsonl(inputs.trajectory))
    rows[-1]["truncated"] = True
    write_jsonl(inputs.trajectory, rows)
    assert headroom.main(_args(inputs)) == 0
    assert json.loads(inputs.report.read_text())["overall"]["counts"]["mixed"] == 1


@pytest.mark.parametrize(
    ("case", "error"),
    [
        ("split", "not train"),
        ("missing", "not in the manifest"),
        ("setup", "sampling setup"),
        ("meta-setup", "sampling setup"),
        ("prompt", "sampling setup"),
        ("episode-id", "duplicate episode id"),
        ("sample-index", "duplicate sample_index"),
        ("row-type", "expected episode"),
        ("oracle", "binary oracle"),
        ("key", "unknown keys"),
        ("round", "invalid choice"),
        ("overwrite", "new output"),
    ],
)
def test_refuses_invalid_inputs_before_writing(tmp_path, capsys, case, error):
    item = (0, "trap", 2, 8, "dev") if case == "split" else (0, "trap", 2, 8)
    inputs = _fixture(tmp_path, [item])
    rows = list(read_jsonl(inputs.trajectory))
    config = PREREGISTRATION
    if case == "missing":
        rows[-1]["id"] = rows[-1]["info"][ITEM_KEY] = "absent"
    elif case == "setup":
        rows[-1]["reasoning_effort"] = "high"
    elif case == "prompt":
        rows[-1]["messages"].insert(0, {"role": "system", "content": "Different setup."})
    elif case == "episode-id":
        rows[-1]["info"]["episode_id"] = rows[-2]["info"]["episode_id"]
    elif case == "sample-index":
        rows[-1]["sample_index"] = rows[-2]["sample_index"]
    elif case == "row-type":
        rows[-1]["type"] = "wrong"
    elif case == "oracle":
        rows[-1]["info"][VERDICT_KEY]["reward"] = True
    elif case == "key":
        config = tmp_path / "invalid.yaml"
        config.write_text(PREREGISTRATION.read_text() + "unknown: true\n")
    elif case == "overwrite":
        inputs.subset = inputs.dataset
    args = _args(inputs, preregistration=config, round_number=3 if case == "round" else 1)
    if case == "meta-setup":
        other = tmp_path / "other.jsonl"
        write_jsonl(other, [{**rows[0], "max_turns": 25}, rows.pop()])
        args.insert(args.index("--manifest"), str(other))
    write_jsonl(inputs.trajectory, rows)
    original = inputs.dataset.read_bytes()
    with pytest.raises(SystemExit, match="2"):
        headroom.main(args)
    assert error in capsys.readouterr().err
    assert not inputs.report.exists() and inputs.dataset.read_bytes() == original


def test_pilot_runbook_reads_the_live_turn_and_token_contract(tmp_path, monkeypatch):
    commands = [
        args
        for _, args in _runbook_commands()
        if args[:2] == ["python", "scripts/environments/inference/eval_env.py"] and "$PILOT_TRAJECTORY" in args
    ]
    (command,) = commands
    parsed = _parse_module(eval_env, command[2:], monkeypatch)
    assert parsed.num_samples == 8 and parsed.num_examples == 0 and parsed.split == "train"
    assert parsed.max_turns is parsed.max_tokens is parsed.temperature is None
    source = REPO_ROOT / "tread_quant/configs/grpo-online-qwen3-4b-lora.yaml"
    config = tmp_path / "pilot.yaml"
    yaml = YAML(typ="safe")
    values = yaml.load(source)
    values.update(max_turns=19, rollout_temperature=0.73, rollout_max_tokens=1230, rollout_max_episode_tokens=4321)
    yaml.dump(values, config)
    contract = TrainingContract.load(str(config))
    assert contract.env_config.to_env_config()["max_turns"] == 19
    env = TreadQuantEnvironment(sandbox=WorkdirSandbox(), grader_backend="local", allow_unconfined_grader=True)
    try:
        rollout = rollout_config_from_args(parsed, contract, env, default_temperature=0)
    finally:
        env.close()
    assert (rollout.temperature, rollout.max_tokens, rollout.max_episode_tokens) == (0.73, 1230, 4321)
    commands = [args for _, args in _runbook_commands() if args[:3] == ["python", "-m", "tread_quant.headroom"]]
    (command,) = commands
    assert _parse_module(headroom, command[3:], monkeypatch).round == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
