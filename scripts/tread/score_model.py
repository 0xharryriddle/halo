"""Score one model and seed on the Tread-Quant final split via Halo.
Publish one public Hub dataset with root files final.jsonl (item_id, prompt) and final.manifest.jsonl
(grader-only contract, item_id, pair_id, family, variant, split, seed, public_sha256 from the frozen generator).
Publish no salts, fresh items, private reference outputs or solutions; final items must not occur in training data.
A local bundle directory or its final.jsonl also works. Only the evaluator, not the model, reads the manifest.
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
BUNDLE_FILES = ("final.jsonl", "final.manifest.jsonl")
HUB_ID = re.compile(r"[\w.-]+/[\w.-]+", re.ASCII)
EVALUATOR_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell"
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


def build_server(
    engine: str, model: str, family: str, port: int, output: Path, cache: Path, *, offline: bool = False
) -> ServerPlan:
    argv = build_vllm_command(model, family, port=port, host="127.0.0.1")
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
    parser = argv[argv.index("--tool-call-parser") + 1]
    env = {
        "VLLM_IMAGE": VLLM_IMAGE,
        "VLLM_MODEL": "/tread-model" if local else model,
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
    if local:
        service["volumes"] = [
            {"type": "bind", "source": model.replace("$", "$$"), "target": "/tread-model", "read_only": True}
        ]
    # The Docker host need not have Halo's Python stack. Run the evaluator in the public training image without GPU access.
    evaluator = {
        "image": EVALUATOR_IMAGE,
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


def stage_eval_data(source: str, out: Path) -> None:
    """Stage just the frozen rows and grading manifest, at a single Hub revision, without a token."""
    path = Path(source)
    if path.is_dir():
        folder = path
    elif path.is_file() and path.name == BUNDLE_FILES[0]:
        folder = path.parent
    else:
        repo_id, marker, revision = source.partition("@")
        if not HUB_ID.fullmatch(repo_id) or (marker and not re.fullmatch(r"[0-9a-f]{40}", revision)):
            raise ValueError(
                "--eval-data must name a bundle directory, final.jsonl, or namespace/dataset[@40-hex-commit]"
            )
        from huggingface_hub import snapshot_download  # noqa: PLC0415 — absent on a stdlib-only Docker host

        folder = Path(
            snapshot_download(
                repo_id, repo_type="dataset", token=False, revision=revision or None, allow_patterns=list(BUNDLE_FILES)
            )
        )
    for name in BUNDLE_FILES:
        src, dst = folder / name, out / name
        if not src.is_file():
            raise ValueError(f"the eval bundle is missing {name}")
        if src.resolve() != dst.resolve():
            shutil.copyfile(src, dst)


def run_worker(model: str, track: str, seed: int, endpoint: str, out: Path, data: str = "") -> None:
    from halo.inference.endpoints import LOCAL_SERVER_API_KEY  # noqa: PLC0415 — evaluator runtime only
    from tread_quant.evalsum import VARIANTS, save_summary, summarize  # noqa: PLC0415 — evaluator runtime only
    from tread_quant.halo_env import tool_schemas  # noqa: PLC0415 — evaluator runtime only
    from tread_quant.store import FINAL, Manifest, read_jsonl  # noqa: PLC0415 — evaluator runtime only

    receipt = json.loads((out / RECEIPT_FILE).read_text(encoding="utf-8"))
    receipt["arm_receipts"]["model"]["tool_schema_sha256"] = schema_sha256(tool_schemas())
    save_receipt(out, receipt)
    if data:
        stage_eval_data(data, out)
    dataset, manifest = (out / name for name in BUNDLE_FILES)
    grading = Manifest.load(manifest)
    ids = set()
    for row in read_jsonl(dataset):
        item_id = row["item_id"]
        item = grading.item(item_id)
        if item_id in ids or row.keys() != {"item_id", "prompt"} or item.split != FINAL or row != item.public_row():
            raise ValueError(f"invalid final item row: {item_id}")
        ids.add(item_id)
    if not ids or len(ids) != len(grading):
        raise ValueError("final rows and manifest must name the same non-empty set of items")

    family = TRACKS[track]
    contract = out / "eval-contract.yaml"
    # JSON is a YAML subset; no serialization dependency is needed by the launcher.
    contract.write_text(json.dumps(build_eval_contract(family)) + "\n", encoding="utf-8")
    run = build_eval_run(
        dataset=dataset,
        manifest=manifest,
        output=out,
        split=FINAL,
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
    summary = summarize(
        {("model", seed): Path(run["trajectory"])},
        arms=[{"name": "model", "model": model, "prompt_sha256": None}],
        split=FINAL,
        seeds=[seed],
        manifests=[manifest],
    )
    save_summary(out / f"seed-{seed}.summary.json", summary)
    cells = [cell for cell in summary["cells"] if cell["seed"] == seed]
    count_keys = ("n_valid", "n_pass", "n_infra_invalid")
    counts = {key: sum(cell[key] for cell in cells) for key in count_keys}
    rates = {}
    for variant in (*VARIANTS, "success"):
        matches = [cell for cell in cells if variant in (cell["variant"], "success")]
        valid = sum(cell["n_valid"] for cell in matches)
        rates[variant] = sum(cell["n_pass"] for cell in matches) / valid if valid else None
    score = {"schema": "tread-score/1", "model": model, "seed": seed, "track": track, **counts, **rates}
    (out / f"seed-{seed}.score.json").write_text(json.dumps(score, allow_nan=False) + "\n", encoding="utf-8")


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
        if args.offline and (
            not local_model.is_dir()
            or not (local_data.is_dir() or (local_data.is_file() and local_data.name == BUNDLE_FILES[0]))
        ):
            raise ValueError("--offline needs a local checkpoint directory and a local final eval bundle")
        track = resolve_track(model, args.track)
        engine = resolve_engine(args.engine, build_environment(os.environ, ROOT), TRACKS[track])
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
            stage_eval_data(str(local_data.resolve()), out)
            data = ""
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        endpoint = f"http://127.0.0.1:{port}"
        plan = build_server(engine, model, TRACKS[track], port, out, cache, offline=args.offline)
        family = TRACKS[track]
        contract = build_eval_contract(family)
        run = build_eval_run(
            dataset=out / BUNDLE_FILES[0],
            manifest=out / BUNDLE_FILES[1],
            output=out,
            split="final",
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
            "split": "final",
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
        sys.stdout.write((out / f"seed-{args.seed}.score.json").read_text(encoding="utf-8"))
    except (ImportError, OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        detail = f"; see eval.log and vllm.log under {out}" if out is not None else ""
        raise SystemExit(f"score_model: {exc}{detail}") from exc


if __name__ == "__main__":
    main()
