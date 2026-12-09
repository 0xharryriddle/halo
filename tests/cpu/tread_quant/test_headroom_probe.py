"""Probe 1B: the headroom summary and the two HF Jobs it submits."""

import json
import os
import shlex
import subprocess

from scripts.tread import launch_hf_headroom as probe
from scripts.tread.eval_matrix import option
from scripts.tread.launch_hf_online_grpo import _CHECKOUT, git_secrets

PIN = "a" * 40
ORIGIN = "https://github.com/org/private.git"


def _episode(family, item, success):
    return {"type": "episode", "id": item, "success": success, "info": {"tread_quant_verdict": {"family": family}}}


def test_summary_counts_pass_at_1_pass_at_k_and_mixed_items(tmp_path):
    rows = [{"type": "meta"}]
    rows += [_episode("no-edge", "a", s) for s in (True,) * 8]  # all pass
    rows += [_episode("no-edge", "b", s) for s in (True, False, False, False, False, False, False, False)]
    rows += [_episode("survivorship", "c", False) for _ in range(8)]  # all fail
    path = tmp_path / "train.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    report = probe.summarize({"train-32": str(path)})["train-32"]
    assert report["no-edge"] == {"items": 2, "samples": [8], "pass@1": 0.5625, "pass@8": 1.0, "mixed": 0.5}
    assert report["survivorship"]["pass@8"] == 0.0
    assert report["all"] == {"items": 3, "samples": [8], "pass@1": 0.375, "pass@8": 0.6667, "mixed": 0.3333}


def test_jobs_serve_the_frozen_engine_and_evaluate_eight_seeded_samples():
    jobs = probe.build_jobs(
        model="/outputs/oss-base-bf16",
        datasets={"train-32": ("data/v2-probe/train32.jsonl", "data/v2-probe/train32.manifest.jsonl")},
        origin=ORIGIN,
        commit=PIN,
        group="probe",
        bucket="org/b",
        namespace="team",
    )
    server, client = jobs
    assert option(server["argv"], "--flavor") == "h200" and option(client["argv"], "--flavor") == "cpu-upgrade"
    assert server["argv"][-1].count("--served-model-name tread-quant-eval") == 1
    spec = json.loads(option(client["argv"], "--env").split("=", 1)[1])
    (argv,) = spec["argv"].values()
    assert (option(argv, "--num_samples"), option(argv, "--seed"), option(argv, "--max_turns")) == ("8", "0", "8")
    assert option(argv, "--split") == "train" and "seed" not in json.loads(spec["extra_body"])
    assert json.loads(option(argv, "--env_kwargs"))["sandbox_backend"] == "modal"
    assert {"MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET"} <= set(client["secret_names"])
    assert client["argv"][client["argv"].index("--volume") + 1] == "hf://buckets/org/b:/outputs"
    assert server["argv"][server["argv"].index("--volume") + 1].endswith(":ro")
    assert shlex.split(client["argv"][-1])  # a well-formed script


def test_bundle_origin_checks_out_the_pin_without_a_git_credential(tmp_path):
    origin = f"/outputs/src/{PIN}.bundle"
    jobs = probe.build_jobs(
        model="/outputs/oss-base-bf16",
        datasets={"train-32": ("d.jsonl", "m.jsonl")},
        origin=origin,
        commit=PIN,
        group="probe",
        bucket="org/b",
        namespace="team",
    )
    assert all("TREAD_GIT_TOKEN" not in job["secret_names"] for job in jobs)
    assert git_secrets(ORIGIN) == ("TREAD_GIT_TOKEN",) and git_secrets("/outputs/src/x.bundle") == ("TREAD_GIT_TOKEN",)
    # Execute the real checkout preamble against a bundle at a local stand-in for /outputs/src.
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", "pin"], check=True)
    sha = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    bundle = tmp_path / "outputs/src" / f"{sha}.bundle"
    bundle.parent.mkdir(parents=True)
    subprocess.run([*git, "bundle", "create", "-q", str(bundle), "HEAD"], check=True)
    script = _CHECKOUT.replace("/outputs/src/", f"{tmp_path}/outputs/src/").replace("{origin}", str(bundle))
    script = script.replace("{commit}", sha) + "git rev-parse HEAD\n"
    env = {k: v for k, v in os.environ.items() if k != "TREAD_GIT_TOKEN"}
    out = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, check=True).stdout
    assert out.strip() == sha
