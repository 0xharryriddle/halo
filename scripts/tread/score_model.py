"""Score one model and seed on final (default) or an explicitly selected auditor-fresh bundle via Halo.
Supply <split>.jsonl (item_id, prompt) and <split>.manifest.jsonl from one local bundle or anonymous Hub snapshot.
Only the evaluator reads the manifest. Do not publish fresh items, salts, private references or solutions,
or train on held-out items.
"""

import argparse
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from scripts.tread.eval_matrix import (
    HARMONY_DATE,
    HARMONY_TOOL_PLUGIN,
    HARMONY_TOOL_PLUGIN_RELATIVE,
    RECEIPT_FILE,
    ROOT,
    VLLM_IMAGE,
    build_arm_receipt,
    build_eval_contract,
    build_eval_run,
    build_vllm_command,
    checkout_receipt,
    record_served_arm,
    require_halo_vllm,
    save_receipt,
    schema_sha256,
    stop_server,
    wait_for_server,
)

TRACKS = {"ft-gpt-oss": "gpt-oss", "ft-hf": "qwen"}
BASE_TRACKS = {"openai/gpt-oss-20b": "ft-gpt-oss", "Qwen/Qwen3-4B-Instruct-2507": "ft-hf"}
MODEL_TYPES = {"gpt_oss": "ft-gpt-oss", "qwen3": "ft-hf"}
SCORE_SPLITS = ("final", "fresh")
HUB_ID = re.compile(r"[\w.-]+/[\w.-]+", re.ASCII)
EVALUATOR_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
EVALUATOR_IMAGE_BLACKWELL = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
EVALUATOR_IMAGE_ENV = "TREAD_EVALUATOR_IMAGE"
_COMPUTE_CAP = re.compile(r"(\d+)(?:\.\d+)?")
DOCKER_OUTPUT = Path("/tread-run")
ENGINE_ERROR = (
    "No usable eval engine: provide vllm on PATH (--engine vllm) or a working Docker Compose daemon (--engine docker)."
)


@dataclass(frozen=True)
class ServerPlan:
    argv: list[str]
    env: dict[str, str] = field(default_factory=dict)
    override: dict = field(default_factory=dict)
    cleanup: list[str] = field(default_factory=list)
    vllm_argv: list[str] = field(default_factory=list)
    image: str | None = None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="Public Hub model ID or standalone checkpoint directory")
    parser.add_argument("--seed", type=int, required=True, help="Sampling seed for the scoring run")
    parser.add_argument("--track", choices=TRACKS, help="Required for a Hub model other than the two official bases")
    parser.add_argument(
        "--eval-data", required=True, help="Public Hub dataset ID (optionally @commit) or local bundle"
    )
    parser.add_argument("--split", choices=SCORE_SPLITS, default="final", help="Bundle to score (default: final)")
    parser.add_argument("--out", type=Path, help="New or empty directory outside the checkout (default: mkdtemp)")
    parser.add_argument(
        "--offline", action="store_true", help="Require staged local model and eval assets; disable Hub I/O"
    )
    parser.add_argument(
        "--engine",
        default="auto",
        choices=("auto", "vllm", "docker"),
        help="Use PATH vLLM or the Halo Docker Compose image",
    )
    parser.add_argument(
        "--evaluator-image",
        help=f"Docker image for the evaluator container (overrides {EVALUATOR_IMAGE_ENV} and GPU auto-detection)",
    )
    return parser.parse_args(argv)


def resolve_track(model: str, track: str | None) -> str:
    if track is not None:
        return track
    if model in BASE_TRACKS:
        return BASE_TRACKS[model]
    config = Path(model) / "config.json"
    if config.is_file() and (
        inferred := MODEL_TYPES.get(json.loads(config.read_text(encoding="utf-8")).get("model_type"))
    ):
        return inferred
    raise ValueError("pass --track ft-gpt-oss or --track ft-hf for this checkpoint")


def create_output(out: Path | None, temp: Path, *, root: Path = ROOT) -> Path:
    path = (temp if out is None else out).resolve()
    if path.is_relative_to(root.resolve()):
        raise ValueError("--out and the default TMPDIR must be outside the repository")
    if out is None:
        return Path(tempfile.mkdtemp(prefix="tread-score-", dir=path))
    path.mkdir(parents=True, exist_ok=True)
    if any(path.iterdir()):
        raise ValueError("--out must be empty; use a different directory for each run")
    return path


def build_environment(inherited: Mapping[str, str], output: Path) -> dict[str, str]:
    # Build an allowlist rather than giving subprocesses unrelated service credentials from the invoking shell.
    allowed = {
        "PATH",
        "HOME",
        "LANG",
        "LC_ALL",
        "LD_LIBRARY_PATH",
        "PYTHONPATH",
        "CUDA_VISIBLE_DEVICES",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "REQUESTS_CA_BUNDLE",
        "CURL_CA_BUNDLE",
        "DOCKER_HOST",
        "DOCKER_CONTEXT",
        EVALUATOR_IMAGE_ENV,
    }
    cache = output / "hf"
    env = {key: value for key, value in inherited.items() if key in allowed}
    return {
        **env,
        "HF_HOME": str(cache),
        "HF_HUB_CACHE": str(cache / "hub"),
        "HF_DATASETS_CACHE": str(cache / "datasets"),
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
        "VLLM_NO_USAGE_STATS": "1",
        "VLLM_SERVER_DEV_MODE": "0",
        "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0",
        "WANDB_MODE": "disabled",
        "XDG_CACHE_HOME": str(cache / "xdg"),
        "HALO_DATA_ROOT": str(output),
        "PYTHONPATH": os.pathsep.join(filter(None, (str(ROOT), env.get("PYTHONPATH")))),
        "PYTHONDONTWRITEBYTECODE": "1",
    }


def resolve_engine(requested: str, env: dict[str, str], family: str = "qwen") -> str:
    path = env.get("PATH", os.defpath)
    # gpt-oss auto uses the known image when present; never choose stock PATH vLLM by name alone.
    if requested == "vllm" or (requested == "auto" and family != "gpt-oss" and shutil.which("vllm", path=path)):
        if family == "gpt-oss":
            require_halo_vllm("vllm", env)
        elif not shutil.which("vllm", path=path):
            raise RuntimeError(ENGINE_ERROR)
        return "vllm"
    if requested != "vllm" and shutil.which("docker", path=path):
        try:
            for command in (["docker", "compose", "version"], ["docker", "info", "--format", "{{.ServerVersion}}"]):
                subprocess.run(command, env=env, capture_output=True, timeout=15, check=True)
            return "docker"
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as exc:
            if requested == "docker" or family != "gpt-oss" or not shutil.which("vllm", path=path):
                raise RuntimeError(ENGINE_ERROR) from exc
    if requested == "auto" and family == "gpt-oss" and shutil.which("vllm", path=path):
        require_halo_vllm("vllm", env)
        return "vllm"
    raise RuntimeError(ENGINE_ERROR)


def resolve_evaluator_image(explicit: str | None = None, env: Mapping[str, str] | None = None) -> str:
    """Select the pinned Halo evaluator image: CLI flag, env override, host GPU compute cap, else Hopper 1.3.0."""
    if explicit is not None:
        image = explicit.strip()
        if not image:
            raise ValueError("--evaluator-image must not be empty")
        return image
    source = os.environ if env is None else env
    if (configured := source.get(EVALUATOR_IMAGE_ENV)) and configured.strip():
        return configured.strip()
    try:
        probe = subprocess.run(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            env=dict(source),
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return EVALUATOR_IMAGE
    first = next((line.strip() for line in probe.stdout.splitlines() if line.strip()), "")
    if (match := _COMPUTE_CAP.fullmatch(first)) and int(match.group(1)) >= 10:
        return EVALUATOR_IMAGE_BLACKWELL
    return EVALUATOR_IMAGE


def model_mount(model: str) -> tuple[Path, str]:
    """Map a local model directory to its bind source and in-container path.

    A Hugging Face cache snapshot holds symlinks into ../../blobs. Mounting only
    the snapshot leaves those links dangling, so a cache snapshot mounts its
    cache root and the server points at the snapshot inside it.
    """
    path = Path(model).absolute()
    repo = path.parent.parent
    if path.parent.name == "snapshots" and repo.name.startswith("models--") and (repo / "blobs").is_dir():
        return repo, f"/tread-model/snapshots/{path.name}"
    return path, "/tread-model"


def build_server(
    engine: str,
    model: str,
    family: str,
    port: int,
    output: Path,
    cache: Path,
    *,
    offline: bool = False,
    evaluator_image: str | None = None,
) -> ServerPlan:
    # A local engine reads the text tool parser from this checkout; the compose server gets that file mounted.
    argv = build_vllm_command(
        model, family, port=port, host="127.0.0.1", plugin=HARMONY_TOOL_PLUGIN if engine == "docker" else None
    )
    if engine == "vllm":
        return ServerPlan(argv, vllm_argv=argv)
    if engine != "docker":
        raise ValueError(f"unsupported engine {engine!r}")
    prefix = [
        "docker",
        "compose",
        "--env-file",
        "/dev/null",
        "--project-name",
        f"tread-score-{port}",
        "-f",
        "docker-compose.vllm.yml",
        "-f",
        str(output / "compose.json"),
    ]
    local = Path(model).is_absolute()
    mount_source, container_model = model_mount(model) if local else (None, model)
    parser = argv[argv.index("--tool-call-parser") + 1]
    env = {
        "VLLM_IMAGE": VLLM_IMAGE,
        "VLLM_MODEL": container_model,
        "VLLM_TOOL_PARSER": parser,
        "VLLM_PORT": str(port),
        "VLLM_CUDA_DEVICES": "0",
        "HF_HOME": str(cache),
        "HALO_SCRATCH": str(cache),
    }
    # Compose interpolates dollars even in strings passed to the CLI as a literal template.
    command = ["${VLLM_MODEL}", *(arg.replace("$", "$$") for arg in argv[3:])]
    for option, key in (("--port", "VLLM_PORT"), ("--tool-call-parser", "VLLM_TOOL_PARSER")):
        command[command.index(option) + 1] = "${" + key + "}"
    service = {
        "command": command,
        "environment": {
            "HF_TOKEN": "",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
            "VLLM_NO_USAGE_STATS": "1",
            "VLLM_SERVER_DEV_MODE": "0",
            "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0",
        },
        "restart": "no",
    }
    if offline:
        service["pull_policy"] = "never"
        service["environment"].update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    volumes = []
    if "--tool-parser-plugin" in argv:
        source = str(ROOT / HARMONY_TOOL_PLUGIN_RELATIVE).replace("$", "$$")
        volumes.append({"type": "bind", "source": source, "target": str(HARMONY_TOOL_PLUGIN), "read_only": True})
    if local:
        volumes.append(
            {
                "type": "bind",
                "source": str(mount_source).replace("$", "$$"),
                "target": "/tread-model",
                "read_only": True,
            }
        )
    if volumes:
        service["volumes"] = volumes
    image = EVALUATOR_IMAGE if evaluator_image is None else evaluator_image.strip()
    if not image:
        raise ValueError("evaluator_image must not be empty")
    # The Docker host need not have Halo's Python stack. Run the evaluator in the public training image without GPU access.
    evaluator = {
        "image": image,
        "network_mode": "host",
        "init": True,
        "cap_add": ["SYS_ADMIN"],
        "security_opt": ["seccomp=unconfined", "apparmor=unconfined"],
        "working_dir": "/workspace",
        "entrypoint": [
            "bash",
            "-ec",
            'mkdir -p /run/fullproc; mount -t proc proc /run/fullproc; exec "$$@"',
            "tread-eval",
        ],
        "environment": {
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
            "WANDB_MODE": "disabled",
            "HF_HOME": f"{DOCKER_OUTPUT}/hf",
            "HF_DATASETS_CACHE": f"{DOCKER_OUTPUT}/hf/datasets",
            "HALO_DATA_ROOT": str(DOCKER_OUTPUT),
            "TMPDIR": "/tmp",
            "PYTHONPATH": "/workspace",
            "PYTHONDONTWRITEBYTECODE": "1",
        },
        "volumes": [
            {"type": "bind", "source": str(ROOT).replace("$", "$$"), "target": "/workspace", "read_only": True},
            {"type": "bind", "source": str(output).replace("$", "$$"), "target": str(DOCKER_OUTPUT)},
        ],
    }
    if offline:
        evaluator["pull_policy"] = "never"
        evaluator["environment"].update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    override = {"services": {"vllm-server": service, "tread-evaluator": evaluator}}
    return ServerPlan(
        [*prefix, "up", "--no-build", "--abort-on-container-exit", "vllm-server"],
        env,
        override,
        [*prefix, "down"],
        vllm_argv=argv,
        image=VLLM_IMAGE,
    )


def build_worker_command(
    plan: ServerPlan, model: str, track: str, seed: int, endpoint: str, out: Path, data: str
) -> list[str]:
    python = ["python" if plan.override else sys.executable, "-B", "-m", "scripts.tread.score_model", "--worker"]
    prefix = [*plan.cleanup[:-1], "run", "--rm", "--no-deps", "-T", "tread-evaluator"] if plan.override else []
    return [*prefix, *python, model, track, str(seed), endpoint, str(DOCKER_OUTPUT if plan.override else out), data]


def _bundle_files(split: str) -> tuple[str, str]:
    if split not in SCORE_SPLITS:
        raise ValueError("the one-model scorer accepts only final or fresh")
    return f"{split}.jsonl", f"{split}.manifest.jsonl"


def stage_eval_data(source: str, out: Path, split: str = "final") -> None:
    """Stage only the selected public rows and grading manifest from one local bundle or anonymous snapshot."""
    files = _bundle_files(split)
    path = Path(source)
    if path.is_dir():
        folder = path
    elif path.is_file():
        if path.name != files[0]:
            raise ValueError(f"--eval-data for {split} must name a directory or its {files[0]}")
        folder = path.parent
    else:
        repo_id, marker, revision = source.partition("@")
        if not HUB_ID.fullmatch(repo_id) or (marker and not re.fullmatch(r"[0-9a-f]{40}", revision)):
            raise ValueError(
                f"--eval-data must name a bundle directory, {files[0]}, or namespace/dataset[@40-hex-commit]"
            )
        from huggingface_hub import snapshot_download  # noqa: PLC0415 — absent on a stdlib-only Docker host

        folder = Path(
            snapshot_download(
                repo_id, repo_type="dataset", token=False, revision=revision or None, allow_patterns=list(files)
            )
        )
    for name in files:
        if not (folder / name).is_file():
            raise ValueError(f"the eval bundle is missing {name}")
    for name in files:
        src, dst = folder / name, out / name
        if src.resolve() != dst.resolve():
            shutil.copyfile(src, dst)


def run_worker(model: str, track: str, seed: int, endpoint: str, out: Path, data: str = "") -> None:
    from halo.inference.endpoints import LOCAL_SERVER_API_KEY  # noqa: PLC0415 — evaluator runtime only
    from tread_quant.evalsum import VARIANTS, save_summary, summarize  # noqa: PLC0415 — evaluator runtime only
    from tread_quant.halo_env import tool_schemas  # noqa: PLC0415 — evaluator runtime only
    from tread_quant.store import (  # noqa: PLC0415 — evaluator runtime only
        Manifest,
        read_jsonl,
        require_split_identity,
    )

    receipt = json.loads((out / RECEIPT_FILE).read_text(encoding="utf-8"))
    split = receipt["split"]
    dataset, manifest = (out / name for name in _bundle_files(split))
    receipt["arm_receipts"]["model"]["tool_schema_sha256"] = schema_sha256(tool_schemas())
    save_receipt(out, receipt)
    if data:
        stage_eval_data(data, out, split)
    grading = Manifest((require_split_identity(record, split) for record in read_jsonl(manifest)), cache_size=0)
    prompts = {}
    for row in read_jsonl(dataset):
        if not isinstance(row, dict) or row.keys() != {"item_id", "prompt"}:
            raise ValueError(f"invalid {split} row: expected item_id and prompt")
        item_id = row["item_id"]
        if not isinstance(item_id, str) or item_id not in grading or item_id in prompts:
            raise ValueError(f"invalid {split} item row: {item_id}")
        prompts[item_id] = row["prompt"]
    if not prompts or len(prompts) != len(grading):
        raise ValueError(f"{split} rows and manifest must name the same non-empty set of items")
    # Rebuild only after every identity and the complete public item set agree.
    for item_id, prompt in prompts.items():
        if prompt != grading.item(item_id).prompt:
            raise ValueError(f"prompt differs from {split} manifest item {item_id}")

    family = TRACKS[track]
    contract = out / "eval-contract.yaml"
    # JSON is a YAML subset; no serialization dependency is needed by the launcher.
    contract.write_text(json.dumps(build_eval_contract(family)) + "\n", encoding="utf-8")
    run = build_eval_run(
        dataset=dataset,
        manifest=manifest,
        output=out,
        split=split,
        seed=seed,
        base_url=endpoint + "/v1",
        contract=contract,
        family=family,
        sandbox="bubblewrap",
        max_workers=4,
        interpreter=sys.executable,
    )
    with (out / "eval.log").open("wb") as log:
        subprocess.run(
            [*run["argv"], "--api_key", LOCAL_SERVER_API_KEY],
            cwd=ROOT,
            env={**os.environ, **run["env"]},
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    trajectory = Path(run["trajectory"])
    summary = summarize(
        {("model", seed): trajectory},
        arms=[{"name": "model", "model": model, "prompt_sha256": None}],
        split=split,
        seeds=[seed],
        manifests=[manifest],
    )
    save_summary(trajectory.with_suffix(".summary.json"), summary)
    cells = [cell for cell in summary["cells"] if cell["seed"] == seed]
    count_keys = ("n_valid", "n_pass", "n_infra_invalid")
    counts = {key: sum(cell[key] for cell in cells) for key in count_keys}
    rates = {}
    for variant in (*VARIANTS, "success"):
        matches = [cell for cell in cells if variant in (cell["variant"], "success")]
        valid = sum(cell["n_valid"] for cell in matches)
        rates[variant] = sum(cell["n_pass"] for cell in matches) / valid if valid else None
    score = {
        "schema": "tread-score/1",
        "model": model,
        "seed": seed,
        "track": track,
        "split": split,
        **counts,
        **rates,
    }
    trajectory.with_suffix(".score.json").write_text(json.dumps(score, allow_nan=False) + "\n", encoding="utf-8")


def run_server(plan: ServerPlan, worker: list[str], endpoint: str, out: Path, env: Mapping[str, str]) -> None:
    if plan.override:
        (out / "compose.json").write_text(json.dumps(plan.override), encoding="utf-8")
    with (out / "vllm.log").open("wb") as log:
        process = subprocess.Popen(
            plan.argv, cwd=ROOT, env={**env, **plan.env}, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            wait_for_server(endpoint, timeout=900, process=process)
            receipt = json.loads((out / RECEIPT_FILE).read_text(encoding="utf-8"))
            record_served_arm(receipt["arm_receipts"]["model"], endpoint, Path(env["HF_HUB_CACHE"]))
            save_receipt(out, receipt)
            subprocess.run(worker, cwd=ROOT, env={**env, **plan.env}, stdout=sys.stderr, check=True)
        finally:
            try:
                stop_server(process)
            finally:
                if plan.cleanup:
                    subprocess.run(
                        plan.cleanup,
                        cwd=ROOT,
                        env={**env, **plan.env},
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=True,
                        timeout=60,
                    )


def terminate(signum: int, _frame) -> None:
    raise SystemExit(128 + signum)


def main() -> None:
    signal.signal(signal.SIGTERM, terminate)
    out = None
    try:
        if sys.argv[1:2] == ["--worker"]:
            model, track, seed, endpoint, output, data = sys.argv[2:]
            out = Path(output)
            run_worker(model, track, int(seed), endpoint, out, data)
            return
        args = parse_args()
        local_model = Path(args.model).expanduser()
        model = str(local_model.resolve()) if local_model.is_dir() else args.model
        if not Path(model).is_absolute() and not HUB_ID.fullmatch(model):
            raise ValueError("--model must name a local checkpoint directory or public namespace/model ID")
        if Path(model).is_absolute() and not local_model.is_dir():
            raise ValueError(f"--model directory does not exist: {model}")
        local_data = Path(args.eval_data).expanduser()
        dataset_name, manifest_name = _bundle_files(args.split)
        if args.offline and (
            not local_model.is_dir()
            or not (local_data.is_dir() or (local_data.is_file() and local_data.name == dataset_name))
        ):
            raise ValueError(f"--offline needs a local checkpoint directory and a local {args.split} eval bundle")
        track = resolve_track(model, args.track)
        probe_env = build_environment(os.environ, ROOT)
        engine = resolve_engine(args.engine, probe_env, TRACKS[track])
        evaluator_image = (
            resolve_evaluator_image(args.evaluator_image, probe_env)
            if engine == "docker" or args.evaluator_image is not None
            else None
        )
        temp = Path(os.environ.get("TMPDIR") or "/tmp").resolve()
        out = create_output(args.out, temp)
        env = build_environment(os.environ, out)
        env["TMPDIR"] = str(Path("/tmp") if temp.is_relative_to(ROOT) else temp)
        cache = Path(env["HF_HOME"])
        cache.mkdir()
        if args.offline:
            env.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        data = args.eval_data
        if local_data.exists():
            stage_eval_data(str(local_data), out, args.split)
            data = ""
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        endpoint = f"http://127.0.0.1:{port}"
        plan = build_server(
            engine,
            model,
            TRACKS[track],
            port,
            out,
            cache,
            offline=args.offline,
            evaluator_image=evaluator_image,
        )
        family = TRACKS[track]
        contract = build_eval_contract(family)
        run = build_eval_run(
            dataset=out / dataset_name,
            manifest=out / manifest_name,
            output=out,
            split=args.split,
            seed=args.seed,
            base_url=endpoint + "/v1",
            contract=out / "eval-contract.yaml",
            family=family,
            sandbox="bubblewrap",
            max_workers=4,
        )
        receipt = {
            **checkout_receipt(ROOT),
            "family": family,
            "track": track,
            "split": args.split,
            "seeds": [args.seed],
            "contract": contract,
            "arm_receipts": {
                "model": build_arm_receipt(
                    plan.vllm_argv, [run], contract, image=plan.image, harmony_date=HARMONY_DATE
                )
            },
        }
        save_receipt(out, receipt)
        worker = build_worker_command(plan, args.model, track, args.seed, endpoint, out, data)
        print(f"Tread-Quant: {engine} engine; output: {out}", file=sys.stderr)
        run_server(plan, worker, endpoint, out, env)
        sys.stdout.write(Path(run["trajectory"]).with_suffix(".score.json").read_text(encoding="utf-8"))
    except (ImportError, OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        detail = f"; see eval.log and vllm.log under {out}" if out is not None else ""
        raise SystemExit(f"score_model: {exc}{detail}") from exc


if __name__ == "__main__":
    main()
