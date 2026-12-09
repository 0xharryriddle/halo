"""Probe 1B: pass@1 / pass@8 headroom of a served checkpoint on HF Jobs, under the frozen eval contract.

One vLLM job serves the model on a GPU; one CPU job runs Halo's eval_env.py over each staged dataset with
``--num_samples 8 --seed 0`` (one seed per row, sample and request) and Modal sandboxes, then writes
``headroom.json`` (per family: items, pass@1, pass@k, mixed share) next to the trajectories. Preview by default;
``--execute`` submits both jobs after the same monetary admission as the GRPO launcher.
"""

import argparse
import json
import os
import shlex
import subprocess
from collections import defaultdict
from pathlib import Path

from scripts.tread.eval_matrix import (
    EVAL_SCRIPT,
    EXTRA_BODY_VARIABLE,
    SERVED_MODEL,
    build_eval_contract,
    build_vllm_command,
    eval_env_kwargs,
    eval_extra_body,
    option,
    require_commit,
    require_run_name,
)
from scripts.tread.launch_hf_online_grpo import (
    _CHECKOUT,
    GPUS,
    ROLLOUT_IMAGE,
    SANDBOX_SECRETS,
    _billed_seconds,
    git_secrets,
)
from scripts.tread.launch_spend import (
    Allocation,
    add_spend_args,
    require_account,
    require_launch_spend,
    require_max_usd,
)

SAMPLES = 8
CLIENT_FLAVOR = "cpu-upgrade"
CLIENT_RESOURCE = "CPU Upgrade"

# Runs in the client job from the pinned checkout: wait for the engine, evaluate each dataset, summarize.
_CLIENT = r"""
import json, os, subprocess, sys, time, urllib.request
from pathlib import Path
from scripts.tread.launch_hf_headroom import summarize
spec = json.loads(os.environ["TREAD_HEADROOM_SPEC"])
base = f"http://{os.environ['HF_NETWORK_GROUP_PREFIX']}vllm-1:8000"
deadline = time.monotonic() + spec["startup_seconds"]
while True:
    try:
        urllib.request.urlopen(base + "/health", timeout=10)
        break
    except OSError:
        if time.monotonic() > deadline:
            sys.exit("engine never became healthy")
        time.sleep(15)
out = Path(spec["output"])
out.mkdir(parents=True, exist_ok=True)
Path(out / "eval-contract.yaml").write_text(json.dumps(spec["contract"]))
files = {}
for name, data in spec["datasets"].items():
    argv = [a.replace("{BASE_URL}", base + "/v1").replace("{OUT}", str(out)) for a in spec["argv"][name]]
    subprocess.run(argv, env={**os.environ, spec["extra_body_variable"]: spec["extra_body"]}, check=True)
    files[name] = str(out / f"{name}.jsonl")
(out / "headroom.json").write_text(json.dumps(summarize(files), indent=1))
"""


def summarize(files: dict[str, str]) -> dict:
    """Per dataset and family: items, mean pass@1, pass@k (any sample solved) and the share of mixed items."""
    report = {}
    for name, path in files.items():
        outcomes = defaultdict(list)
        for line in Path(path).read_text().splitlines():
            row = json.loads(line)
            if row.get("type") != "episode":
                continue
            verdict = row["info"].get("tread_quant_verdict", {})
            outcomes[verdict.get("family"), row["id"]].append(bool(row.get("success")))
        families = defaultdict(list)
        for (family, _), samples in outcomes.items():
            families[family].append(samples)
        rows = {}
        for family, items in sorted(families.items()):
            rows[family] = _stats(items)
        rows["all"] = _stats([samples for items in families.values() for samples in items])
        report[name] = rows
    return report


def _stats(items: list[list[bool]]) -> dict:
    n = len(items)
    return {
        "items": n,
        "samples": sorted({len(s) for s in items}),
        "pass@1": round(sum(sum(s) / len(s) for s in items) / n, 4),
        f"pass@{SAMPLES}": round(sum(any(s) for s in items) / n, 4),
        "mixed": round(sum(0 < sum(s) < len(s) for s in items) / n, 4),
    }


def build_jobs(
    *,
    model: str,
    datasets: dict[str, tuple[str, str]],
    origin: str,
    commit: str,
    group: str,
    bucket: str,
    namespace: str | None,
    gpu: str = "h200",
    server_timeout: str = "50m",
    client_timeout: str = "45m",
    max_workers: int = 32,
) -> list[dict]:
    require_commit(commit)
    require_run_name(group)
    checkout = _CHECKOUT.replace("{origin}", shlex.quote(origin)).replace("{commit}", commit)
    output = f"/outputs/{group}"
    contract = build_eval_contract("gpt-oss")
    argv = {}
    for name, (data, manifest) in datasets.items():
        kwargs = eval_env_kwargs("gpt-oss", Path(manifest), "modal")
        argv[name] = [
            "python",
            EVAL_SCRIPT,
            *("--env_type", "tread_quant", "--dataset", data, "--split", name.split("-")[0]),
            *("--id_field", "item_id", "--context_fields", "item_id", "--env_kwargs", json.dumps(kwargs)),
            *("--model", SERVED_MODEL, "--base_url", "{BASE_URL}", "--max_turns", "8", "--num_examples", "0"),
            *("--num_samples", str(SAMPLES), "--seed", "0", "--max_workers", str(max_workers)),
            *("--training_config", "{OUT}/eval-contract.yaml", "--save_trajectories", f"{{OUT}}/{name}.jsonl"),
            *("--output_path", f"{{OUT}}/{name}.results.json", "--keep_reasoning"),
        ]
    spec = {
        "output": output,
        "startup_seconds": 1500,
        "contract": contract,
        "datasets": {name: data for name, (data, _) in datasets.items()},
        "argv": argv,
        "extra_body_variable": EXTRA_BODY_VARIABLE,
        "extra_body": eval_extra_body("gpt-oss"),
    }
    server = "exec " + shlex.join(build_vllm_command(model, "gpt-oss", port=8000, host="0.0.0.0", root=Path(".")))
    client = (
        'export PYTHONPATH="$checkout"\nif [ ! -e data ] && [ -d /outputs/data ]; then ln -s /outputs/data data; fi\n'
        + "exec "
        + shlex.join(["python", "-c", _CLIENT])
    )

    def job(alias, flavor, image, timeout, script, env, secrets):
        args = ["hf", "jobs", "run", "--detach", "--name", f"{group}-{alias}", "--flavor", flavor]
        args += ["--timeout", timeout, "--network-group", group, "--network-alias", alias]
        if namespace:
            args += ["--namespace", namespace]
        for key, value in env.items():
            args += ["--env", f"{key}={value}"]
        for secret in secrets:
            args += ["--secrets", secret]
        mount = f"hf://buckets/{bucket}:/outputs" + ("" if alias == "client" else ":ro")
        args += ["--volume", mount, image, "--", "bash", "-c", script]
        return {"alias": alias, "secret_names": list(secrets), "argv": args}

    net = {"NCCL_IB_DISABLE": "1", "HF_HOME": "/tmp/hf"}
    return [
        job("vllm-1", GPUS[gpu][0], ROLLOUT_IMAGE, server_timeout, checkout + server, net, git_secrets(origin)),
        job(
            "client",
            CLIENT_FLAVOR,
            GPUS["h200"][1],
            client_timeout,
            checkout + client,
            {"TREAD_HEADROOM_SPEC": json.dumps(spec, separators=(",", ":")), "PYTHONDONTWRITEBYTECODE": "1"},
            (*git_secrets(origin), *SANDBOX_SECRETS),
        ),
    ]


def _admission(jobs, *, bucket, gpu, sandbox_workspace, max_usd, pricing):
    cap = require_max_usd(max_usd)
    primary = ("hf", require_account(option(jobs[0]["argv"], "--namespace", None), "--namespace"))
    scopes = defaultdict(set)
    scopes[primary] |= {"jobs-overhead"}
    scopes["hf", bucket.split("/", 1)[0]].add(f"bucket:{bucket}")
    scopes["modal", require_account(sandbox_workspace, "--sandbox-workspace")].add("eval-sandboxes")
    resources = {"vllm-1": GPUS[gpu][2], "client": CLIENT_RESOURCE}
    allocations = {
        job["alias"]: Allocation(resources[job["alias"]], 1, _billed_seconds(option(job["argv"], "--timeout", None)))
        for job in jobs
    }
    return require_launch_spend(
        cap, pricing, route="hf-headroom", primary=primary, allocations=allocations, scopes=scopes
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="Served checkpoint, e.g. /outputs/oss-base-bf16")
    parser.add_argument(
        "--dataset",
        action="append",
        required=True,
        metavar="NAME=DATA:MANIFEST",
        help="Bucket-relative rows and manifest; NAME starts with the split (train-..., dev-...)",
    )
    parser.add_argument("--commit", required=True)
    parser.add_argument("--origin", required=True)
    parser.add_argument("--group", required=True)
    parser.add_argument("--bucket", required=True)
    parser.add_argument("--namespace")
    parser.add_argument("--gpu", default="h200", choices=sorted(GPUS))
    parser.add_argument("--server-timeout", default="50m")
    parser.add_argument("--client-timeout", default="45m")
    parser.add_argument("--sandbox-workspace")
    add_spend_args(parser)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    datasets = {}
    for entry in args.dataset:
        name, _, paths = entry.partition("=")
        data, _, manifest = paths.partition(":")
        if not (name and data and manifest) or name.split("-")[0] not in ("train", "dev"):
            parser.error("--dataset takes NAME=DATA:MANIFEST with NAME starting train- or dev-")
        datasets[name] = (data, manifest)
    try:
        jobs = build_jobs(
            model=args.model,
            datasets=datasets,
            origin=args.origin,
            commit=args.commit,
            group=args.group,
            bucket=args.bucket,
            namespace=args.namespace,
            gpu=args.gpu,
            server_timeout=args.server_timeout,
            client_timeout=args.client_timeout,
        )
        capped = args.execute or args.max_usd is not None
        admission = (
            _admission(
                jobs,
                bucket=args.bucket,
                gpu=args.gpu,
                sandbox_workspace=args.sandbox_workspace,
                max_usd=args.max_usd,
                pricing=args.pricing,
            )
            if capped
            else None
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if not args.execute:
        print(json.dumps(jobs if admission is None else {"jobs": jobs, "spend_admission": admission}, indent=2))
        return
    missing = sorted({s for job in jobs for s in job["secret_names"] if not os.environ.get(s)})
    if missing:
        parser.error(f"export the required secret environment variables: {', '.join(missing)}")
    print(json.dumps(admission), flush=True)
    for job in jobs:
        print(f"Submitting {job['alias']}", flush=True)
        subprocess.run(job["argv"], check=True)


if __name__ == "__main__":
    main()
