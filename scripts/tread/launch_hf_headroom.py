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
    max_num_seqs: int | None = None,
    with_hf_secret: bool = False,
) -> dict:
    require_commit(commit)
    require_run_name(group)
    if max_num_seqs is not None and max_num_seqs < 1:
        raise ValueError("--max-num-seqs must be positive")
    checkout = _CHECKOUT.replace("{origin}", shlex.quote(origin)).replace("{commit}", commit)
    vllm_cmd = (
        _build_qwen3_think_vllm_command(model)
        if family == "qwen3-think"
        else build_vllm_command(model, family, port=PORT, host="0.0.0.0", root=Path("."))
    )
    if max_num_seqs is not None:
        vllm_cmd = [*vllm_cmd, "--max-num-seqs", str(max_num_seqs)]
    server = "exec " + shlex.join(vllm_cmd)
    args = ["hf", "jobs", "run", "--detach", "--name", group, "--flavor", GPUS[gpu][0], "--timeout", timeout]
    args += ["--expose", str(PORT)]
    if namespace:
        args += ["--namespace", namespace]
    secrets = (*git_secrets(origin), "HF_TOKEN") if with_hf_secret else git_secrets(origin)
    for secret in secrets:
        args += ["--secrets", secret]
    args += ["--env", "HF_HOME=/tmp/hf", "--volume", f"hf://buckets/{bucket}:/outputs:ro"]
    args += [ROLLOUT_IMAGE, "--", "bash", "-c", checkout + server]
    return {"alias": "vllm-1", "secret_names": list(secrets), "argv": args}


def general_argv(
    panel: str,
    base_url: str,
    out: Path,
    *,
    max_workers: int = 32,
    grader_backend: str = "sandbox",
) -> list:
    """The general guard's greedy pass, as ``modal_app._run_general`` runs it."""
    if panel not in ("dev", "locked"):
        raise ValueError(f"unsupported general panel {panel!r}; expected 'dev' or 'locked'")
    if grader_backend not in ("sandbox", "bwrap"):
        raise ValueError(f"unsupported grader_backend {grader_backend!r}; expected 'sandbox' or 'bwrap'")
    if max_workers < 1:
        raise ValueError("--max-workers must be positive")
    grader = "halo:modal" if grader_backend == "sandbox" else "bwrap"
    env_kwargs = {"panel_set": panel, "seed": DEFAULT_SEED, "grader_backend": grader}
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


def _output_stem(name: str, *, seed: int = 0, single_seed: bool = False, out_stem: str | None = None) -> str:
    if out_stem is not None:
        if not out_stem or "/" in out_stem or "\\" in out_stem or out_stem in (".", ".."):
            raise ValueError(f"invalid --out-stem {out_stem!r}")
        return out_stem
    if single_seed or seed != 0:
        return f"{name}-seed-{seed}"
    return name


def _parse_sandbox_options(raw: str | dict | None) -> dict | None:
    if raw is None:
        return None
    if isinstance(raw, dict):
        return dict(raw)
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError("--sandbox-options must decode to a JSON object")
    return parsed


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
    grader_backend: str = "sandbox",
    sandbox_options: dict | None = None,
    seed: int = 0,
    single_seed: bool = False,
    out_stem: str | None = None,
) -> list:
    """``prompted`` appends the frozen methodology prompt to the system prompt, as the matrix's prompted-base arm."""
    if grader_backend not in ("sandbox", "bwrap"):
        raise ValueError(f"unsupported grader_backend {grader_backend!r}; expected 'sandbox' or 'bwrap'")
    if max_workers < 1 or seed < 0:
        raise ValueError("--max-workers must be positive and --seed must be nonnegative")
    opts = _parse_sandbox_options(sandbox_options)
    env_family = "qwen" if family == "qwen3-think" else family
    kwargs = eval_env_kwargs(env_family, Path(manifest), "modal")
    if grader_backend == "bwrap":
        kwargs["grader_backend"] = "bwrap"
    if opts:
        kwargs["sandbox_options"] = opts
    effective_samples = 1 if single_seed else samples
    stem = _output_stem(name, seed=seed, single_seed=single_seed, out_stem=out_stem)
    wrapper = ["-c", _PROMPTED_EVAL, str(METHODOLOGY_FILE), METHODOLOGY_SHA256] if prompted else []
    return [
        sys.executable,
        *wrapper,
        EVAL_SCRIPT,
        *("--env_type", "tread_quant", "--dataset", data, "--split", name.split("-")[0]),
        *("--id_field", "item_id", "--context_fields", "item_id", "--env_kwargs", json.dumps(kwargs)),
        *("--model", SERVED_MODEL, "--base_url", base_url, "--max_turns", "8", "--num_examples", "0"),
        *("--num_samples", str(effective_samples), "--seed", str(seed), "--max_workers", str(max_workers)),
        *("--training_config", str(out / "eval-contract.yaml"), "--save_trajectories", str(out / f"{stem}.jsonl")),
        *("--output_path", str(out / f"{stem}.results.json"), "--keep_reasoning"),
    ]


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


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
    max_workers: int = 32,
    grader_backend: str = "sandbox",
    sandbox_options: dict | None = None,
    seed: int = 0,
    single_seed: bool = False,
    out_stem: str | None = None,
) -> dict:
    if out_stem is not None and len(datasets) > 1:
        raise ValueError("--out-stem requires at most one --dataset")
    opts = _parse_sandbox_options(sandbox_options)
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
    _write_atomic(out / "eval-contract.yaml", json.dumps(contract))
    # The checkout first: an editable install of another checkout must not supply halo (and its CLI flags).
    root = str(Path(__file__).resolve().parents[2])
    path = os.pathsep.join(filter(None, (root, os.environ.get("PYTHONPATH"))))
    env = {**os.environ, "PYTHONPATH": path, "OPENAI_API_KEY": token, EXTRA_BODY_VARIABLE: extra_body}
    files = {}
    for panel in general:
        subprocess.run(
            general_argv(panel, base + "/v1", out, max_workers=max_workers, grader_backend=grader_backend),
            env=env,
            cwd=root,
            check=True,
        )
    for name, (data, manifest) in datasets.items():
        n = (samples or {}).get(name, SAMPLES)
        stem = _output_stem(name, seed=seed, single_seed=single_seed, out_stem=out_stem)
        argv = client_argv(
            name,
            data,
            manifest,
            base + "/v1",
            out,
            family=family,
            samples=n,
            prompted=name in prompted,
            max_workers=max_workers,
            grader_backend=grader_backend,
            sandbox_options=opts,
            seed=seed,
            single_seed=single_seed,
            out_stem=out_stem,
        )
        subprocess.run(argv, env=env, cwd=root, check=True)
        files[name] = str(out / f"{stem}.jsonl")
    report = summarize(files)
    report_name = (
        f"headroom-{out_stem}.json"
        if out_stem is not None
        else f"headroom-seed-{seed}.json"
        if (single_seed or seed != 0)
        else "headroom.json"
    )
    _write_atomic(out / report_name, json.dumps(report, indent=1))
    return report


def _admission(job, *, bucket, gpu, sandbox_workspace, hub_account=None, max_usd, pricing):
    cap = require_max_usd(max_usd)
    primary = ("hf", require_account(option(job["argv"], "--namespace", None), "--namespace"))
    scopes = defaultdict(set)
    scopes[primary] |= {"jobs-overhead"}
    scopes["hf", bucket.split("/", 1)[0]].add(f"bucket:{bucket}")
    if "HF_TOKEN" in job["secret_names"]:
        scopes["hf", require_account(hub_account, "--hub-account")].add("private-hub:HF_TOKEN")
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
        if not (name and data and manifest) or name.split("-")[0] not in ("train", "dev", "fresh"):
            parser.error("--dataset takes NAME=DATA:MANIFEST with NAME starting train-, dev- or fresh-")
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
    serve.add_argument("--max-num-seqs", type=int, default=None, help="Optional vLLM --max-num-seqs override")
    serve.add_argument("--with-hf-secret", action="store_true", help="Pass HF_TOKEN by name for private Hub models")
    serve.add_argument("--hub-account", help="HF Hub account for private-hub:HF_TOKEN spend scope")
    serve.add_argument("--sandbox-workspace")
    add_spend_args(serve)
    serve.add_argument("--execute", action="store_true")
    client = sub.add_parser("client", help="Evaluate local datasets against the exposed endpoint")
    client.add_argument("--endpoint", required=True, help="The job's exposed URL (hf jobs inspect)")
    client.add_argument("--family", default="gpt-oss", choices=("gpt-oss", "qwen", "qwen3-think"))
    client.add_argument("--dataset", action="append", default=[], metavar="NAME=DATA:MANIFEST")
    client.add_argument("--out", type=Path, required=True)
    client.add_argument("--samples", action="append", default=[], metavar="NAME=N", help="Samples for one dataset")
    client.add_argument("--prompted", action="append", default=[], metavar="NAME", help="Prompted-base arm")
    client.add_argument(
        "--general", action="append", default=[], choices=("dev", "locked"), help="Also run a general panel"
    )
    client.add_argument(
        "--grader-backend",
        default="sandbox",
        choices=("sandbox", "bwrap"),
        help="Oracle grading backend: sandbox (Modal, default) or bwrap (local confined CPU)",
    )
    client.add_argument("--max-workers", type=int, default=32, help="Concurrent evaluation workers (default: 32)")
    client.add_argument(
        "--sandbox-options",
        default=None,
        help="Optional JSON object merged into env_kwargs.sandbox_options (e.g. cpu/memory_mb/max_concurrency)",
    )
    client.add_argument("--seed", type=int, default=0, help="Sampling seed passed to eval_env.py (default: 0)")
    client.add_argument(
        "--single-seed",
        action="store_true",
        help="Run 1 sample at --seed and write <name>-seed-<seed>.jsonl (or --out-stem)",
    )
    client.add_argument(
        "--out-stem",
        default=None,
        help="Optional trajectory/results stem (e.g. seed-0); requires at most one --dataset",
    )
    args = parser.parse_args()
    if args.mode == "client":
        if not args.dataset and not args.general:
            parser.error("pass at least one --dataset or --general")
        try:
            sandbox_options = _parse_sandbox_options(args.sandbox_options)
            samples = {name: int(n) for name, _, n in (entry.partition("=") for entry in args.samples)}
            report = run_client(
                args.endpoint,
                _datasets(parser, args.dataset),
                args.out,
                family=args.family,
                samples=samples,
                prompted=set(args.prompted),
                general=args.general,
                max_workers=args.max_workers,
                grader_backend=args.grader_backend,
                sandbox_options=sandbox_options,
                seed=args.seed,
                single_seed=args.single_seed,
                out_stem=args.out_stem,
            )
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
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
            max_num_seqs=args.max_num_seqs,
            with_hf_secret=args.with_hf_secret,
        )
        capped = args.execute or args.max_usd is not None
        admission = (
            _admission(
                job,
                bucket=args.bucket,
                gpu=args.gpu,
                sandbox_workspace=args.sandbox_workspace,
                hub_account=args.hub_account,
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
