"""A family subset must reach RL rollouts and online training intact, and never admit a withheld family."""

import json
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from scripts.tread import launch_hf_online_grpo as hf
from scripts.tread import modal_app
from tread_quant.store import StoreError
from tread_quant.subset import require_families, select_families

PIN = "c" * 40
ORIGIN = "https://github.com/example/private-halo.git"
LFO = ["holdout-selection", "missing-required-data", "no-edge", "return-algebra", "survivorship"]
WITHHELD = ["signal-timing", "point-in-time-fundamentals"]


def _data(root: Path, families=(*LFO, *WITHHELD), split="train") -> tuple[Path, Path]:
    rows, manifest = root / "train.jsonl", root / "train.manifest.jsonl"
    names = [f"{family}-{i}" for family in families for i in range(2)]
    rows.write_text("".join(json.dumps({"item_id": name, "prompt": f"p {name}"}) + "\n" for name in names))
    manifest.write_text(
        "".join(
            json.dumps({"item_id": f"{family}-{i}", "family": family, "split": split}) + "\n"
            for family in families
            for i in range(2)
        )
    )
    return rows, manifest


def test_subset_keeps_only_named_families_byte_for_byte(tmp_path):
    rows, manifest = _data(tmp_path)
    receipt = select_families(rows, manifest, LFO, tmp_path / "r.jsonl", tmp_path / "m.jsonl")
    kept = (tmp_path / "r.jsonl").read_text().splitlines()
    assert kept == [line for line in rows.read_text().splitlines() if not any(name in line for name in WITHHELD)]
    assert receipt["rows"] == 10 and set(receipt["by_family"]) == set(LFO)
    capped = select_families(rows, manifest, LFO, tmp_path / "c1.jsonl", per_family=1)
    assert capped["rows"] == 5 and (tmp_path / "c1.jsonl").read_text().splitlines() == [
        line for line in kept if line.split('"')[3].endswith("-0")
    ]
    assert {json.loads(line)["family"] for line in (tmp_path / "m.jsonl").read_text().splitlines()} == set(LFO)


@pytest.mark.parametrize(
    "families,match",
    [
        (["corporate-actions"], "protected"),
        (["no-such-family"], "unknown"),
        ([], "at least one"),
    ],
)
def test_subset_refuses_protected_unknown_and_empty_selections(families, match):
    with pytest.raises(ValueError, match=match):
        require_families(families)


def test_subset_refuses_untrusted_rows_missing_families_and_non_train_records(tmp_path):
    rows, manifest = _data(tmp_path, families=LFO)
    with pytest.raises(StoreError, match="no rows for families"):
        select_families(rows, manifest, ["signal-timing"], tmp_path / "a.jsonl")
    with rows.open("a") as handle:
        handle.write(json.dumps({"item_id": "stranger"}) + "\n")
    with pytest.raises(StoreError, match="not in the trusted manifest"):
        select_families(rows, manifest, LFO, tmp_path / "b.jsonl")
    (tmp_path / "dev").mkdir()
    rows, manifest = _data(tmp_path / "dev", families=LFO, split="dev")
    with pytest.raises(StoreError, match="train items only"):
        select_families(rows, manifest, LFO, tmp_path / "c.jsonl")


def test_modal_rollout_stages_only_the_named_families(tmp_path, monkeypatch):
    volume = tmp_path / "vol"
    export = volume / "export" / "model"
    export.mkdir(parents=True)
    (export / "config.json").write_text("{}")
    rows, manifest = _data(volume)
    monkeypatch.setattr(modal_app, "OUTPUTS", str(volume))
    options = {
        "gpu": "H100",
        "commit": PIN,
        "output_name": "rollouts",
        "family": "gpt-oss",
        "vllm_secret": "tread-vllm",
        "model": str(export),
        "dataset": str(rows),
        "manifest": str(manifest),
        "split": "train",
        "samples": 2,
    }
    job = modal_app.build_spec("rollout", **options, families=[*LFO[::-1], LFO[0]], items_per_family=1)
    assert (job["families"], job["items_per_family"]) == (LFO, 1)
    assert "families" not in modal_app.build_spec("rollout", **options)
    for fault in ({"families": ["corporate-actions"]}, {"dataset": str(volume / "train.parquet")}):
        with pytest.raises(ValueError, match="protected|--families"):
            modal_app.build_spec("rollout", **{**options, "families": LFO, **fault})
    with pytest.raises(ValueError, match="--families"):
        modal_app.build_spec("eval", **{**options, "split": "dev", "samples": None, "families": LFO})

    seen = []

    def evaluator(argv, *, env, check):
        option = lambda name: argv[argv.index(name) + 1]  # noqa: E731
        staged_manifest = json.loads(option("--env_kwargs"))["manifest"]
        seen.append((Path(option("--dataset")).read_text(), Path(staged_manifest).read_text()))
        meta = {"type": "meta", "model": option("--model"), "split": option("--split")}
        Path(option("--save_trajectories")).write_text(json.dumps(meta) + "\n")

    monkeypatch.setattr(modal_app.subprocess, "run", evaluator)
    (output := tmp_path / "out").mkdir()
    (output / "launch.json").write_text("{}")
    modal_app._run_eval(job, "https://engine", output)
    assert len(seen) == 2
    for staged_rows, staged_manifest in seen:
        for text in (staged_rows, staged_manifest):
            assert text and not any(name in text for name in WITHHELD)
    arm = json.loads((output / "arm.json").read_text())
    assert arm["subset"]["families"] == LFO and arm["subset"]["rows"] == 5


def test_hf_job_rewrites_its_config_to_the_family_subset(tmp_path):
    rows, manifest = _data(tmp_path)
    config = tmp_path / "config.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "environment_type": "tread_quant",
                "environment_kwargs": {"sandbox_backend": "modal", "manifest": "train.manifest.jsonl"},
                "model_name_or_path": "Qwen/Qwen3-4B-Instruct-2507",
                "dataset": "train.jsonl",
                "max_steps": 200,
            }
        )
    )
    build = lambda **kw: hf.build_jobs(  # noqa: E731
        config, root=tmp_path, family="qwen", origin=ORIGIN, commit=PIN, group="rl", bucket="org/b", **kw
    )
    plain = build()[-1]
    assert not any(arg.startswith("TREAD_RL_PATCH=") for arg in plain["argv"])
    with pytest.raises(ValueError, match="protected"):
        build(families=["corporate-actions"])
    with pytest.raises(ValueError, match="--max-steps"):
        build(max_steps=0)
    trainer = build(families=LFO, max_steps=30)[-1]
    (patch,) = (arg.split("=", 1)[1] for arg in trainer["argv"] if arg.startswith("TREAD_RL_PATCH="))
    assert json.loads(patch) == {"families": LFO, "max_steps": 30}
    script = trainer["argv"][-1]
    words = shlex.split(script[script.index("python -c ") :])
    out = tmp_path / "run" / "runtime.yaml"
    out.parent.mkdir()
    subprocess.run(
        [sys.executable, "-c", words[2], str(config), str(out), *words[5:9]],
        cwd=tmp_path,
        env={"HF_NETWORK_GROUP_PREFIX": "ng-", "TREAD_RL_PATCH": patch, "PYTHONPATH": str(Path.cwd())},
        check=True,
    )
    runtime = yaml.safe_load(out.read_text())
    assert runtime["max_steps"] == 30 and runtime["dataset"] == str(out.with_name("rows.jsonl"))
    kept = {
        json.loads(line)["item_id"].rsplit("-", 1)[0] for line in Path(runtime["dataset"]).read_text().splitlines()
    }
    assert kept == set(LFO)
    assert json.loads(out.with_name("subset.json").read_text())["rows"] == 10


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
