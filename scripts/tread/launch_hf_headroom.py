"""Probe 1B: pass@1 / pass@8 headroom of a served checkpoint, under the frozen eval contract.

``serve`` previews or (``--execute``) submits one HF GPU job that serves the bucket checkpoint with the frozen vLLM
command behind the authenticated jobs proxy (``--expose``). ``client`` then runs Halo's eval_env.py from this
checkout against that endpoint, over each local dataset with ``--num_samples 8 --seed 0`` (one seed per row, sample
and request) and Modal sandboxes, and writes ``headroom.json`` (per family: items, pass@1, pass@k, mixed share).
The client runs here because HF network groups offer no CPU flavor where the GPUs run; the proxy takes the HF
token as the OpenAI key.
"""

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

from scripts.tread.eval_matrix import (
    _PROMPTED_EVAL,
    EVAL_SCRIPT,
    EXTRA_BODY_VARIABLE,
    METHODOLOGY_FILE,
    METHODOLOGY_SHA256,
    SERVED_MODEL,
    build_eval_contract,
    build_vllm_command,
    eval_env_kwargs,
    eval_extra_body,
    option,
    require_commit,
    require_run_name,
)
from scripts.tread.launch_hf_online_grpo import _CHECKOUT, GPUS, ROLLOUT_IMAGE, _billed_seconds, git_secrets
from scripts.tread.launch_spend import (
    Allocation,
    add_spend_args,
    require_account,
    require_launch_spend,
    require_max_usd,
)
from scripts.tread.modal_app import general_dataset
from tread_quant.general.items import DEFAULT_SEED, EVAL_SETTINGS, MAX_TURNS

SAMPLES = 8
PORT = 8000


def summarize(files: dict[str, str]) -> dict:
    """Per dataset and family: items, mean pass@1, pass@k (any sample solved) and the share of mixed items."""
    report = {}
    for name, path in files.items():
        outcomes = defaultdict(list)
        for line in Path(path).read_text().splitlines():
            row = json.loads(line)
            if row.get("type") != "episode" or not isinstance(row.get("info"), dict):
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
    k = max((len(s) for s in items), default=SAMPLES)
    return {
        "items": n,
        "samples": sorted({len(s) for s in items}),
        "pass@1": round(sum(sum(s) / len(s) for s in items) / n, 4),
        f"pass@{k}": round(sum(any(s) for s in items) / n, 4),
        "mixed": round(sum(0 < sum(s) < len(s) for s in items) / n, 4),
    }


def _build_qwen3_think_vllm_command(model: str) -> list[str]:
    return [
        "vllm",
        "serve",
        model,
        *(["--revision", "40c069824f4251a91eefaf281ebe4c544efd3e18"] if model == "Qwen/Qwen3-14B" else []),
        "--served-model-name",
        SERVED_MODEL,
        "--host",
        "0.0.0.0",
        "--port",
        str(PORT),
        "--tensor-parallel-size",
        "1",
        "--max-model-len",
        "20480",
        "--dtype",
        "bfloat16",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "hermes",
        "--reasoning-parser",
        "qwen3",
        "--generation-config",
        "vllm",
    ]


def build_server(
    *,
    model: str,
    origin: str,
    commit: str,
    group: str,
    bucket: str,
    namespace: str | None,
    family: str = "gpt-oss",
    gpu: str = "h200",
    timeout: str = "50m",
) -> dict:
    require_commit(commit)
    require_run_name(group)
    checkout = _CHECKOUT.replace("{origin}", shlex.quote(origin)).replace("{commit}", commit)
    vllm_cmd = (
        _build_qwen3_think_vllm_command(model)
        if family == "qwen3-think"
        else build_vllm_command(model, family, port=PORT, host="0.0.0.0", root=Path("."))
    )
    server = "exec " + shlex.join(vllm_cmd)
    args = ["hf", "jobs", "run", "--detach", "--name", group, "--flavor", GPUS[gpu][0], "--timeout", timeout]
    args += ["--expose", str(PORT)]
    if namespace:
        args += ["--namespace", namespace]
    secrets = git_secrets(origin)
    for secret in secrets:
        args += ["--secrets", secret]
    args += ["--env", "HF_HOME=/tmp/hf", "--volume", f"hf://buckets/{bucket}:/outputs:ro"]
    args += [ROLLOUT_IMAGE, "--", "bash", "-c", checkout + server]
    return {"alias": "vllm-1", "secret_names": list(secrets), "argv": args}


def general_argv(panel: str, base_url: str, out: Path, *, max_workers: int = 32) -> list:
    """The general guard's greedy pass, as ``modal_app._run_general`` runs it."""
    env_kwargs = {"panel_set": panel, "seed": DEFAULT_SEED, "grader_backend": "halo:modal"}
    settings = [arg for key, value in EVAL_SETTINGS.items() for arg in (f"--{key}", str(value))]
    return [
        *(sys.executable, EVAL_SCRIPT, "--env_type", "tread_general", "--dataset", general_dataset(panel)),
        *(
            "--split",
            panel,
            "--id_field",
            "item_id",
            "--context_fields",
            "item_id",
            "--env_kwargs",
            json.dumps(env_kwargs),
        ),
        *("--num_examples", "0", "--num_samples", "1", "--seed", str(DEFAULT_SEED), "--max_turns", str(MAX_TURNS)),
        *settings,
        *("--max_workers", str(max_workers), "--base_url", base_url, "--model", SERVED_MODEL),
        *("--save_trajectories", str(out / f"general-{panel}-seed-{DEFAULT_SEED}.jsonl")),
    ]


def client_argv(
    name: str,
    data: str,
    manifest: str,
    base_url: str,
    out: Path,
    *,
    family: str = "gpt-oss",
    samples: int = SAMPLES,
    prompted: bool = False,
    max_workers: int = 32,
) -> list:
    """``prompted`` appends the frozen methodology prompt to the system prompt, as the matrix's prompted-base arm."""
    env_family = "qwen" if family == "qwen3-think" else family
    kwargs = eval_env_kwargs(env_family, Path(manifest), "modal")
    wrapper = ["-c", _PROMPTED_EVAL, str(METHODOLOGY_FILE), METHODOLOGY_SHA256] if prompted else []
    return [
        sys.executable,
        *wrapper,
        EVAL_SCRIPT,
        *("--env_type", "tread_quant", "--dataset", data, "--split", name.split("-")[0]),
        *("--id_field", "item_id", "--context_fields", "item_id", "--env_kwargs", json.dumps(kwargs)),
        *("--model", SERVED_MODEL, "--base_url", base_url, "--max_turns", "8", "--num_examples", "0"),
        *("--num_samples", str(samples), "--seed", "0", "--max_workers", str(max_workers)),
        *("--training_config", str(out / "eval-contract.yaml"), "--save_trajectories", str(out / f"{name}.jsonl")),
        *("--output_path", str(out / f"{name}.results.json"), "--keep_reasoning"),
    ]


def run_client(
    endpoint: str,
    datasets: dict[str, tuple[str, str]],
    out: Path,
    *,
    family: str = "gpt-oss",
    samples: dict[str, int] | None = None,
    prompted: set[str] = frozenset(),
    general: list[str] = (),
    startup_seconds: int = 1500,
) -> dict:
    token = (
        os.environ.get("OPENAI_API_KEY")
        or subprocess.check_output(["hf", "auth", "token"], text=True, stderr=subprocess.DEVNULL)
        .strip()
        .splitlines()[0]
    )
    base = endpoint.rstrip("/")
    deadline = time.monotonic() + startup_seconds
    while True:
        try:
            request = urllib.request.Request(base + "/health", headers={"Authorization": f"Bearer {token}"})
            urllib.request.urlopen(request, timeout=10)
            break
        except OSError:
            if time.monotonic() > deadline:
                raise SystemExit("engine never became healthy") from None
            time.sleep(15)
    out.mkdir(parents=True, exist_ok=True)
    if family == "qwen3-think":
        contract = {
            "rollout_temperature": 0.6,
            "rollout_top_p": 0.95,
            "rollout_top_k": 20,
            "rollout_min_p": 0.0,
            "rollout_repetition_penalty": 1.0,
            "rollout_thinking": True,
            "rollout_max_tokens": 2560,
            "rollout_max_episode_tokens": 9216,
        }
        extra_body = "{}"
    else:
        contract = build_eval_contract(family)
        extra_body = eval_extra_body(family)
    (out / "eval-contract.yaml").write_text(json.dumps(contract))
    # The checkout first: an editable install of another checkout must not supply halo (and its CLI flags).
    root = str(Path(__file__).resolve().parents[2])
    path = os.pathsep.join(filter(None, (root, os.environ.get("PYTHONPATH"))))
    env = {**os.environ, "PYTHONPATH": path, "OPENAI_API_KEY": token, EXTRA_BODY_VARIABLE: extra_body}
    files = {}
    for panel in general:
        subprocess.run(general_argv(panel, base + "/v1", out), env=env, cwd=root, check=True)
    for name, (data, manifest) in datasets.items():
        n = (samples or {}).get(name, SAMPLES)
        argv = client_argv(
            name, data, manifest, base + "/v1", out, family=family, samples=n, prompted=name in prompted
        )
        subprocess.run(argv, env=env, cwd=root, check=True)
        files[name] = str(out / f"{name}.jsonl")
    report = summarize(files)
    (out / "headroom.json").write_text(json.dumps(report, indent=1))
    return report


def _admission(job, *, bucket, gpu, sandbox_workspace, max_usd, pricing):
    cap = require_max_usd(max_usd)
    primary = ("hf", require_account(option(job["argv"], "--namespace", None), "--namespace"))
    scopes = defaultdict(set)
    scopes[primary] |= {"jobs-overhead"}
    scopes["hf", bucket.split("/", 1)[0]].add(f"bucket:{bucket}")
    scopes["modal", require_account(sandbox_workspace, "--sandbox-workspace")].add("eval-sandboxes")
    seconds = _billed_seconds(option(job["argv"], "--timeout", None))
    allocations = {job["alias"]: Allocation(GPUS[gpu][2], 1, seconds)}
    return require_launch_spend(
        cap, pricing, route="hf-headroom", primary=primary, allocations=allocations, scopes=scopes
    )


def _datasets(parser, entries):
    datasets = {}
    for entry in entries:
        name, _, paths = entry.partition("=")
        data, _, manifest = paths.partition(":")
        if not (name and data and manifest) or name.split("-")[0] not in ("train", "dev"):
            parser.error("--dataset takes NAME=DATA:MANIFEST with NAME starting train- or dev-")
        datasets[name] = (data, manifest)
    return datasets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)
    serve = sub.add_parser("serve", help="Preview or submit the exposed vLLM job")
    serve.add_argument("--model", required=True, help="Served checkpoint, e.g. /outputs/oss-base-bf16")
    serve.add_argument("--commit", required=True)
    serve.add_argument("--origin", required=True)
    serve.add_argument("--group", required=True)
    serve.add_argument("--bucket", required=True)
    serve.add_argument("--namespace")
    serve.add_argument("--family", default="gpt-oss", choices=("gpt-oss", "qwen", "qwen3-think"))
    serve.add_argument("--gpu", default="h200", choices=sorted(GPUS))
    serve.add_argument("--timeout", default="50m")
    serve.add_argument("--sandbox-workspace")
    add_spend_args(serve)
    serve.add_argument("--execute", action="store_true")
    client = sub.add_parser("client", help="Evaluate local datasets against the exposed endpoint")
    client.add_argument("--endpoint", required=True, help="The job's exposed URL (hf jobs inspect)")
    client.add_argument("--family", default="gpt-oss", choices=("gpt-oss", "qwen", "qwen3-think"))
    client.add_argument("--dataset", action="append", required=True, metavar="NAME=DATA:MANIFEST")
    client.add_argument("--out", type=Path, required=True)
    client.add_argument("--samples", action="append", default=[], metavar="NAME=N", help="Samples for one dataset")
    client.add_argument("--prompted", action="append", default=[], metavar="NAME", help="Prompted-base arm")
    client.add_argument("--general", action="append", default=[], choices=("dev",), help="Also run a general panel")
    args = parser.parse_args()
    if args.mode == "client":
        samples = {name: int(n) for name, _, n in (entry.partition("=") for entry in args.samples)}
        report = run_client(
            args.endpoint,
            _datasets(parser, args.dataset),
            args.out,
            family=args.family,
            samples=samples,
            prompted=set(args.prompted),
            general=args.general,
        )
        print(json.dumps(report, indent=1))
        return
    try:
        job = build_server(
            model=args.model,
            origin=args.origin,
            commit=args.commit,
            group=args.group,
            bucket=args.bucket,
            namespace=args.namespace,
            family=args.family,
            gpu=args.gpu,
            timeout=args.timeout,
        )
        capped = args.execute or args.max_usd is not None
        admission = (
            _admission(
                job,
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
        print(json.dumps(job if admission is None else {"jobs": [job], "spend_admission": admission}, indent=2))
        return
    missing = sorted(s for s in job["secret_names"] if not os.environ.get(s))
    if missing:
        parser.error(f"export the required secret environment variables: {', '.join(missing)}")
    print(json.dumps(admission), flush=True)
    subprocess.run(job["argv"], check=True)


if __name__ == "__main__":
    main()
