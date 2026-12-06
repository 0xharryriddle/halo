"""Preview Modal eval, gpt-oss replay generation, training, checkpoint export, fit/export smoke checks or weight
staging; --execute requires pricing and a gross USD cap.
Use Modal Image Builder 2025.06+ and existing volumes. Authenticate locally with the Modal CLI or SDK.
Eval uses its container identity for grading sandboxes and a named VLLM_API_KEY secret for the engine.
Optional private Hub access uses a separate HF_TOKEN secret.
"""

import argparse
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

import yaml

from scripts.tread.eval_matrix import (
    BASE_REVISIONS,
    EVAL_SCRIPT,
    EXTRA_BODY_VARIABLE,
    FAMILIES,
    HARMONY_TOOL_PLUGIN,
    HARMONY_TOOL_PLUGIN_RELATIVE,
    ROOT,
    SEEDS,
    SERVED_MODEL,
    VLLM_IMAGE,
    WORKSPACE,
    build_eval_contract,
    build_eval_run,
    build_train_command,
    build_vllm_command,
    eval_extra_body,
    option,
    require_commit,
    require_run_name,
    wait_for_server,
)
from scripts.tread.launch_spend import (
    Allocation,
    add_spend_args,
    require_account,
    require_launch_spend,
    require_max_usd,
)
from tread_quant.budgets import TRACK_FAMILIES
from tread_quant.gate_policy import file_sha256, write_receipt
from tread_quant.general.items import DEFAULT_SEED, EVAL_SETTINGS, MAX_TURNS, panel_digest

GPUS = ("B200", "H100", "H200")
TRAIN_SCRIPTS = {"sft": "sft.py", "offline-grpo": "grpo/offline.py"}
SMOKE_KINDS = ("smoke-weights", "smoke-golden")
SERVING_KINDS = ("eval", "replay", "smoke-golden")
CPU_KINDS = ("export", "convert-bf16")
KINDS = ("stage-weights", "eval", "replay", *CPU_KINDS, *SMOKE_KINDS, *TRAIN_SCRIPTS)
EXPORT_TRACKS = {"ft-gpt-oss": "openai/gpt-oss-20b", "ft-hf": "Qwen/Qwen3-4B-Instruct-2507"}
REPLAY_BASE = EXPORT_TRACKS["ft-gpt-oss"]
REPLAY_FILE = "oss-replay.jsonl"
CACHE = "/hf-cache"
HUB_CACHE = f"{CACHE}/hub"
OUTPUTS = "/outputs"
ARM_SCHEMA = "tread-modal-eval-arm/1"
GENERAL_ARM_SCHEMA = "tread-modal-general-arm/1"
GENERAL_DATASET = "tread_quant/general/data/dev.jsonl"
DEFAULT_EVAL_WORKERS = 16
LOCKED_PANEL = "tread_quant/general/data/locked*.jsonl"


def declared_model_revision(model: str) -> str | None:
    """Read a pinned Hub ID or a revision encoded by an absolute staged path, without opening that path."""
    path = Path(model)
    if not path.is_absolute():
        if model not in BASE_REVISIONS:
            raise ValueError("use a pinned Hub base or an absolute path to the staged checkpoint")
        return BASE_REVISIONS[model]
    if ".." in path.parts:
        raise ValueError("name the staged checkpoint without '..' components")
    parts = path.parts
    for i in range(2, len(parts)):
        if parts[i - 2].startswith("models--") and parts[i - 1] == "snapshots":
            return require_commit(parts[i])
    return None


def _on_volume(value: str | None) -> bool:
    path = Path(value or "")
    return path.is_relative_to(OUTPUTS) and ".." not in path.parts


def _base_snapshot(base: str) -> str:
    return f"{HUB_CACHE}/models--{base.replace('/', '--')}/snapshots/{BASE_REVISIONS[base]}"


def _replay_server() -> list[str]:
    return build_vllm_command(REPLAY_BASE, "gpt-oss", port=8000, host="0.0.0.0", **_served(REPLAY_BASE, False))


def _golden_server(model: str, family: str) -> list[str]:
    # Served under the export path itself: the golden check requires /models to name the tested directory.
    return build_vllm_command(model, family, port=8000, host="0.0.0.0", served_name=model, plugin=HARMONY_TOOL_PLUGIN)


def build_spec(
    kind: str,
    *,
    gpu: str | None = None,
    gpus: int = 1,
    commit: str,
    output_name: str | None = None,
    config: str | None = None,
    model: str | None = None,
    family: str | None = None,
    track: str | None = None,
    checkpoint: str | None = None,
    run: str | None = None,
    export: str | None = None,
    steps: int | None = None,
    weights: str | None = None,
    dataset: str | None = None,
    manifest: str | None = None,
    prompt: str | None = None,
    split: str = "dev",
    general: bool = False,
    max_workers: int = DEFAULT_EVAL_WORKERS,
    keep_reasoning: bool = False,
    rows_per_source: int | None = None,
    timeout: int = 14400,
    startup_timeout: int = 900,
    hf_secret: str | None = None,
    vllm_secret: str | None = None,
    dirty: bool = False,
) -> dict:
    require_commit(commit)
    if kind not in KINDS:
        raise ValueError("unknown Modal launch route")
    if timeout < 1 or startup_timeout < 1:
        raise ValueError("timeouts must be positive")
    if kind == "stage-weights":
        if model not in BASE_REVISIONS:
            raise ValueError("stage-weights needs --model for a pinned public Hub base")
        if gpu is not None or gpus != 1 or hf_secret or vllm_secret:
            raise ValueError("stage-weights uses CPU only and does not accept secrets")
        return {
            "kind": kind,
            "commit": commit,
            "dirty": dirty,
            "model": model,
            "revision": BASE_REVISIONS[model],
            "timeout": timeout,
        }
    exporting = kind in CPU_KINDS
    if exporting:
        if gpu is not None or gpus != 1 or hf_secret or vllm_secret:
            raise ValueError("export uses CPU only and does not accept secrets")
    elif gpu not in GPUS or gpus not in (1, 2, 4, 8):
        raise ValueError("eval and training need --gpu and 1, 2, 4 or 8 GPUs")
    if kind in SMOKE_KINDS and (gpus != 1 or hf_secret or (kind == "smoke-weights" and vllm_secret)):
        raise ValueError("smoke checks use one GPU and no Hub secret; only smoke-golden takes --vllm-secret")
    if output_name is None:
        raise ValueError("eval, training and export need --output-name")
    require_run_name(output_name)
    output = Path(OUTPUTS) / output_name
    architecture = "blackwell" if gpu == "B200" else "hopper"
    job: dict = {
        "kind": kind,
        "image": f"public.ecr.aws/whitecircle/halo:{architecture}-1.3.0",
        "commit": commit,
        "dirty": dirty,
        "gpu": None if exporting else f"{gpu}:{gpus}" if gpus > 1 else gpu,
        "cwd": str(WORKSPACE),
        "timeout": timeout,
        "output": str(output),
        "env": {
            "PYTHONPATH": str(WORKSPACE),
            "PYTHONDONTWRITEBYTECODE": "1",
            "HF_HOME": CACHE,
            "HF_DATASETS_CACHE": f"{CACHE}/datasets",
            "HALO_DATA_ROOT": OUTPUTS,
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        },
        "secret_names": [name for name in (hf_secret, vllm_secret) if name],
    }
    if kind == "convert-bf16":
        base = EXPORT_TRACKS["ft-gpt-oss"]
        source = _base_snapshot(base)
        out = str(output / "model")
        job["env"]["HF_HUB_OFFLINE"] = "1"
        convert = ("python", "-m", "scripts.tread.convert_gpt_oss_bf16")
        job["argv"] = [
            "bash",
            "-c",
            f"{shlex.join((*convert, '--source', source, '--out', out))} && {shlex.join((*convert, '--verify', out))}",
        ]
        return job
    if exporting:
        if track not in EXPORT_TRACKS or not _on_volume(checkpoint):
            raise ValueError("export needs --track and a --checkpoint directory on the outputs volume")
        base = EXPORT_TRACKS[track]
        job["env"]["HF_HUB_OFFLINE"] = "1"
        job["argv"] = [
            *("python", "-m", "scripts.tread.export_checkpoint", "--track", track, "--checkpoint", checkpoint),
            *("--base", base, "--base-revision", BASE_REVISIONS[base], "--out", str(output / "model")),
        ]
        return job
    if kind in SMOKE_KINDS:
        golden = kind == "smoke-golden"
        if track not in EXPORT_TRACKS or not _on_volume(export) or not _on_volume(weights if golden else run):
            raise ValueError(
                "smoke checks need --track, --export and --weights (golden) or --run (weights) on /outputs"
            )
        job["env"]["HF_HUB_OFFLINE"] = "1"
        if not golden:
            if not steps or steps < 1:
                raise ValueError("smoke-weights needs a positive --steps")
            job["argv"] = [
                *("python", "-m", "scripts.tread.fit_export_smoke", "weights", "--track", track, "--run", run),
                *("--steps", str(steps), "--export", export, "--out", str(output / "weights.json")),
            ]
            return job
        if not vllm_secret:
            raise ValueError("smoke-golden needs --vllm-secret")
        job.update(
            server_image=VLLM_IMAGE,
            server_argv=_golden_server(export, TRACK_FAMILIES[track]),
            server_env={"HF_HOME": CACHE, "VLLM_SERVER_DEV_MODE": "0", "HF_HUB_OFFLINE": "1"},
            startup_timeout=startup_timeout,
            hf_secret=None,
            vllm_secret=vllm_secret,
            model=export,
            family=TRACK_FAMILIES[track],
            weights=weights,
        )
        return job
    if kind == "replay":
        if gpus != 1 or hf_secret or not vllm_secret or not rows_per_source or rows_per_source < 1:
            raise ValueError("replay needs one GPU, --vllm-secret, a positive --rows-per-source and no Hub secret")
        job.update(
            server_image=VLLM_IMAGE,
            server_argv=_replay_server(),
            server_env={"HF_HOME": CACHE, "VLLM_SERVER_DEV_MODE": "0"},
            startup_timeout=startup_timeout,
            hf_secret=None,
            vllm_secret=vllm_secret,
            model=REPLAY_BASE,
            family="gpt-oss",
            rows_per_source=rows_per_source,
        )
        return job
    if kind != "eval":
        if not config or Path(config).suffix not in (".yaml", ".yml"):
            raise ValueError("training needs a checkout-relative or volume-mounted --config YAML file")
        job["argv"] = build_train_command(TRAIN_SCRIPTS[kind], config, output / "training", gpus)
        if hf_secret:
            job["hf_secret"] = hf_secret
        return job
    if not model or family not in FAMILIES or not (general or (dataset and manifest)):
        raise ValueError("eval needs --model, --family, --dataset and --manifest (or --general)")
    if general and (dataset or manifest or prompt or keep_reasoning or split != "dev"):
        raise ValueError("--general fixes the dev panel and its settings")
    declared_model_revision(model)
    if split not in ("dev", "final") or max_workers < 1:
        raise ValueError("eval needs split dev/final and a positive max-workers")
    if not vllm_secret or vllm_secret == hf_secret:
        raise ValueError("eval needs --vllm-secret and a distinct optional --hf-secret")
    job.update(
        server_image=VLLM_IMAGE,
        server_argv=build_vllm_command(model, family, port=8000, host="0.0.0.0", tp=gpus, **_served(model, general)),
        server_env={
            "HF_HOME": CACHE,
            "VLLM_SERVER_DEV_MODE": "0",
            **({"HF_HUB_OFFLINE": "1"} if Path(model).is_absolute() else {}),
        },
        startup_timeout=startup_timeout,
        hf_secret=hf_secret,
        vllm_secret=vllm_secret,
        model=model,
        family=family,
        dataset=GENERAL_DATASET if general else dataset,
        manifest=manifest,
        prompt=prompt,
        split=split,
        seeds=[DEFAULT_SEED] if general else list(SEEDS),
        max_workers=max_workers,
        keep_reasoning=keep_reasoning,
        **({"panel": "general"} if general else {}),
    )
    return job


def get_checkout_pin(root: Path, requested_commit: str | None, *, allow_dirty: bool = False) -> tuple[str, bool]:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    require_commit(commit)
    if requested_commit is not None and require_commit(requested_commit) != commit:
        raise ValueError("requested commit is not the current checkout's HEAD")
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain=v1", "--untracked-files=all"], cwd=root))
    if dirty and not allow_dirty:
        raise ValueError("dirty checkout: commit the changes first or explicitly pass --allow-dirty")
    return commit, dirty


def stage_checkout(root: Path, destination: Path, *, commit: str, dirty: bool, exclude: tuple[str, ...] = ()) -> str:
    """Copy and hash tracked files, excluding sealed panel data before touching checkout paths."""
    pathspec = [f":(exclude,glob){pattern}" for pattern in (LOCKED_PANEL, *exclude)]
    out = subprocess.check_output(["git", "ls-files", "--cached", "-z", "--", *pathspec], cwd=root)
    digest = hashlib.sha256()
    for name in sorted(set(out.split(b"\0")) - {b""}):
        source = root / os.fsdecode(name)
        if not source.is_file() or source.is_symlink() or not source.resolve().is_relative_to(root.resolve()):
            continue
        dest = destination / os.fsdecode(name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
        digest.update(name + b"\0" + hashlib.sha256(dest.read_bytes()).digest())
    if get_checkout_pin(root, commit, allow_dirty=dirty) != (commit, dirty):
        raise ValueError("checkout changed while staging files")
    return digest.hexdigest()


def _prepare_remote_output(job: dict, snapshot: str) -> Path:
    os.chdir(job["cwd"])
    if not Path("data").exists() and Path(OUTPUTS, "data").is_dir():
        Path("data").symlink_to(Path(OUTPUTS, "data"), target_is_directory=True)
    Path(job["env"]["HF_DATASETS_CACHE"]).mkdir(parents=True, exist_ok=True)
    output = Path(job["output"])
    output.mkdir(parents=True, exist_ok=False)
    (output / "launch.json").write_text(
        json.dumps({**job, "snapshot_sha256": snapshot}, indent=2) + "\n", encoding="utf-8"
    )
    return output


def _served(model: str, general: bool) -> dict:
    # General arms serve under the checkpoint name itself so the trajectory names the arm the gate compares.
    # The engine sandbox holds no checkout, so the staged parser is copied to HARMONY_TOOL_PLUGIN where the engine sandbox is created.
    return {"plugin": HARMONY_TOOL_PLUGIN, **({"served_name": model} if general else {})}


def eval_launch_binding(job: dict) -> dict:
    """Read checkpoint identity from the launched vLLM command, never from its request alias."""
    model, family, argv = job["model"], job["family"], job["server_argv"]
    general = job.get("panel") == "general"
    if (
        job["kind"] != "eval"
        or job["split"] not in ("dev", "final")
        or not isinstance(model, str)
        or not model.strip()
        or (general and (job["dataset"], job["split"], job["seeds"]) != (GENERAL_DATASET, "dev", [DEFAULT_SEED]))
    ):
        raise ValueError("expected a Modal evaluation launch naming a checkpoint and split")
    declared_model_revision(model)
    if not isinstance(job["gpu"], str):
        raise ValueError("missing Modal GPU topology")
    tp = int(job["gpu"].partition(":")[2] or 1)
    if argv != build_vllm_command(model, family, port=8000, host="0.0.0.0", tp=tp, **_served(model, general)):
        raise ValueError("Modal server command differs from the declared checkpoint or serving recipe")
    return {
        "model": argv[2],
        "model_revision": option(argv, "--revision", None),
        "served_model": option(argv, "--served-model-name"),
        "family": family,
        "split": job["split"],
        "seeds": job["seeds"],
    }


def _checkpoint_pin(model: str, revision: str | None) -> str:
    if revision is not None:
        return revision
    root = Path(model).resolve(strict=True)
    resolved = declared_model_revision(str(root))
    if (declared := declared_model_revision(model)) is not None and resolved != declared:
        raise ValueError(f"{model}: the staged snapshot does not resolve to its declared checkpoint pin")
    if resolved is not None:
        return resolved
    if not (root / "config.json").is_file():
        raise ValueError(f"{root}: stage the same standalone checkpoint on both Modal mounts")
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        digest.update(os.fsencode(path.relative_to(root)) + b"\0" + bytes.fromhex(file_sha256(path)))
    return "tree-sha256:" + digest.hexdigest()


def _run_eval(job: dict, endpoint: str, output: Path) -> None:
    binding = eval_launch_binding(job)
    receipt = {
        "schema": ARM_SCHEMA,
        **binding,
        "checkpoint_pin": _checkpoint_pin(job["model"], binding["model_revision"]),
        "launch_sha256": file_sha256(output / "launch.json"),
        "trajectories": {},
    }
    # Volume inputs may be replaced between seeds. All evaluator subprocesses read this job's private copies.
    with tempfile.TemporaryDirectory(prefix="tread-eval-") as staging:
        stage = Path(staging)
        manifest = stage / "manifest.jsonl"
        shutil.copyfile(job["manifest"], manifest)
        receipt.update(manifest=str(manifest), manifest_sha256=file_sha256(manifest))
        rows = Path(job["dataset"])
        dataset = stage / ("dataset" + "".join(rows.suffixes))
        if rows.is_dir():
            shutil.copytree(rows, dataset)
        else:
            shutil.copyfile(rows, dataset)
        cfg = stage / "eval-contract.yaml"
        cfg.write_text(yaml.safe_dump(build_eval_contract(job["family"])), encoding="utf-8")
        shutil.copyfile(cfg, output / cfg.name)
        prompt = None
        if job["prompt"] is not None:
            prompt = stage / "methodology.txt"
            shutil.copyfile(job["prompt"], prompt)
        receipt["prompt_sha256"] = file_sha256(prompt) if prompt else None
        for seed in job["seeds"]:
            run = build_eval_run(
                dataset=dataset,
                manifest=manifest,
                output=output,
                split=job["split"],
                seed=seed,
                base_url=endpoint + "/v1",
                contract=cfg,
                family=job["family"],
                sandbox="modal",
                max_workers=job["max_workers"],
                prompt=prompt,
                prompt_sha256=receipt["prompt_sha256"],
                keep_reasoning=job["keep_reasoning"],
            )
            subprocess.run(run["argv"], env={**os.environ, **run["env"]}, check=True)
            receipt["trajectories"][str(seed)] = file_sha256(Path(run["trajectory"]))
    write_receipt(output / "arm.json", receipt)


def _run_general(job: dict, endpoint: str, output: Path) -> None:
    """One greedy pass over the public general dev panel; the sealed locked panel is never staged or named."""
    binding = eval_launch_binding(job)
    trajectory = output / f"general-seed-{DEFAULT_SEED}.jsonl"
    env_kwargs = {"panel_set": "dev", "seed": DEFAULT_SEED, "grader_backend": "halo:modal"}
    settings = [arg for key, value in EVAL_SETTINGS.items() for arg in (f"--{key}", str(value))]
    argv = [
        *("python", EVAL_SCRIPT, "--env_type", "tread_general", "--dataset", GENERAL_DATASET, "--split", "dev"),
        *("--id_field", "item_id", "--context_fields", "item_id", "--env_kwargs", json.dumps(env_kwargs)),
        *("--num_examples", "0", "--num_samples", "1", "--max_turns", str(MAX_TURNS), *settings),
        *("--max_workers", str(job["max_workers"]), "--base_url", endpoint + "/v1", "--model", job["model"]),
        *("--save_trajectories", str(trajectory)),
    ]
    env = {**os.environ, EXTRA_BODY_VARIABLE: eval_extra_body(job["family"], DEFAULT_SEED)}
    subprocess.run(argv, env=env, check=True)
    write_receipt(
        output / "arm.json",
        {
            "schema": GENERAL_ARM_SCHEMA,
            **binding,
            "checkpoint_pin": _checkpoint_pin(job["model"], binding["model_revision"]),
            "launch_sha256": file_sha256(output / "launch.json"),
            "panel_sha256": panel_digest(),
            "trajectories": {str(DEFAULT_SEED): file_sha256(trajectory)},
        },
    )


def _run_golden(job: dict, endpoint: str, output: Path) -> None:
    """Grade one smoke episode against the served export; the receipt carries the verdict, a miss exits nonzero."""
    argv = ["python", "-m", "scripts.tread.fit_export_smoke", "golden", "--weights", job["weights"]]
    subprocess.run(
        [*argv, "--base-url", endpoint + "/v1", "--sandbox", "modal", "--out", str(output / "golden.json")], check=True
    )


def _run_replay(job: dict, endpoint: str, output: Path) -> None:
    """Regenerate gpt-oss SFT replay replies from the served pinned base; sources come from their pinned Hub revisions."""
    from huggingface_hub import snapshot_download  # noqa: PLC0415 - heavy; only this route needs it

    for source in json.loads((Path(job["cwd"]) / "tread_quant/replay_sources.json").read_text())["sources"]:
        snapshot_download(
            source["hub_id"],
            repo_type="dataset",
            revision=source["revision"],
            allow_patterns=source["files"],
            token=False,
        )  # into the volume cache, where replay reads them offline
    # replay.py takes a non-loopback endpoint only as a metered hosted one. The tunnel is our own GPU, already capped by the
    # launch admission, so the meter prices tokens at zero; it still enforces the per-request token bounds.
    argv = [
        *("python", "-m", "tread_quant.replay", "--track", "ft-gpt-oss", "--mode", "generate"),
        *("--tokenizer", _base_snapshot(job["model"]), "--rows-per-source", str(job["rows_per_source"])),
        *("--base-url", endpoint + "/v1", "--model", SERVED_MODEL, "--api-key-env", "VLLM_API_KEY"),
        *("--max-usd", "1", "--price-in-per-m", "0", "--price-out-per-m", "0", "--out", str(output / REPLAY_FILE)),
    ]
    subprocess.run(argv, check=True)


def _spend_admission(
    job: dict,
    *,
    cache_volume: str,
    output_volume: str,
    workspace: str | None,
    hub_account: str | None,
    max_usd: str | None,
    pricing: Path | None,
) -> dict:
    cap = require_max_usd(max_usd)
    primary = ("modal", require_account(workspace, "--workspace"))
    kind = job["kind"]
    if kind not in KINDS:
        raise ValueError("unknown Modal launch route")
    timeout = job.get("timeout")
    if type(timeout) is not int or timeout < 1:
        raise ValueError("Modal function timeout must be positive")

    scopes = defaultdict(set)
    scopes[primary].update(("app-overhead", f"volume:{cache_volume}"))
    if kind == "stage-weights":
        allocations = {"stager": Allocation("CPU", 1, timeout)}
    elif kind in CPU_KINDS:
        scopes[primary].add(f"volume:{output_volume}")
        allocations = {"exporter": Allocation("CPU", 1, timeout)}
    else:
        scopes[primary].add(f"volume:{output_volume}")
        gpu, separator, count = job["gpu"].partition(":")
        if gpu not in GPUS or (separator and count not in ("2", "4", "8")):
            raise ValueError("expected a supported Modal GPU allocation")
        devices = int(count or 1)
        if kind in SERVING_KINDS:
            startup = job.get("startup_timeout")
            if type(startup) is not int or startup < 1:
                raise ValueError("Modal server startup timeout must be positive")
            allocations = {
                "server": Allocation(gpu, devices, timeout + startup),
                "evaluator": Allocation("CPU", 1, timeout),
            }
            if kind != "replay":
                scopes[primary].add("eval-sandboxes")
        else:
            allocations = {"trainer": Allocation(gpu, devices, timeout)}
            if set(job["secret_names"]) - {job.get("hf_secret")}:
                raise ValueError("capped Modal training only accepts the optional --hf-secret")
    if hf_secret := job.get("hf_secret"):
        scopes["hf", require_account(hub_account, "--hub-account")].add(f"private-hub:{hf_secret}")
    return require_launch_spend(
        cap, pricing, route=f"modal-{kind}", primary=primary, allocations=allocations, scopes=scopes
    )


def _limits(job: dict) -> dict:
    """CPU and memory limits (MiB) that the all-in rates assume; Modal bills usage above a bare request."""
    if job["kind"] in SERVING_KINDS:
        return {"cpu": (2, 4), "memory": (4096, 8192)}
    if job["kind"] in CPU_KINDS:
        return {"cpu": (2, 4), "memory": (8192, 32768)}
    devices = int(job["gpu"].partition(":")[2] or 1)
    return {"cpu": (2, 8 * devices), "memory": (8192, 65536 * devices)}


def run_modal(
    job: dict,
    *,
    cache_volume: str,
    output_volume: str,
    root: Path,
    workspace: str | None = None,
    hub_account: str | None = None,
    max_usd: str | None = None,
    pricing: Path | None = None,
) -> None:
    admission = _spend_admission(
        job,
        cache_volume=cache_volume,
        output_volume=output_volume,
        workspace=workspace,
        hub_account=hub_account,
        max_usd=max_usd,
        pricing=pricing,
    )
    serves = job["kind"] in SERVING_KINDS
    if job["kind"] == "eval":
        eval_launch_binding(job)
    elif job["kind"] == "replay":
        if job["server_argv"] != _replay_server():
            raise ValueError("Modal server command differs from the pinned gpt-oss serving recipe")
    elif serves and job["server_argv"] != _golden_server(job["model"], job["family"]):
        raise ValueError("Modal server command differs from the tested export")
    job = {**job, "spend_admission": admission}
    print(json.dumps(admission), flush=True)

    import modal  # noqa: PLC0415 - optional SDK; importing it can load credential configuration

    app = modal.App(f"tread-{job['kind']}")
    cache = modal.Volume.from_name(cache_volume, create_if_missing=False, version=2)
    if job["kind"] == "stage-weights":

        @app.function(
            image=modal.Image.debian_slim(python_version="3.12").pip_install("huggingface-hub==1.33.0"),
            cpu=(1, 2),
            memory=(1024, 4096),
            nonpreemptible=True,
            timeout=job["timeout"],
            retries=0,
            volumes={CACHE: cache},
            serialized=True,
            include_source=False,
        )
        def stage_weights(spec: dict) -> str:
            from huggingface_hub import snapshot_download  # noqa: PLC0415 - installed in the CPU download image

            snapshot = snapshot_download(
                spec["model"],
                revision=spec["revision"],
                cache_dir=HUB_CACHE,
                token=False,
                ignore_patterns=["original/*", "metal/*"],
            )
            cache.commit()
            return snapshot

        with modal.enable_output(), app.run(detach=True):  # survives a lost client; T85 reserves the full timeout
            print(stage_weights.remote(job))
        return

    with tempfile.TemporaryDirectory(prefix="tread-modal-") as stage:
        snapshot = stage_checkout(root, Path(stage), commit=job["commit"], dirty=job["dirty"])
        outputs = modal.Volume.from_name(output_volume, create_if_missing=False, version=2)
        volumes = {CACHE: cache, OUTPUTS: outputs}
        image = (
            modal.Image.from_registry(job["image"])
            .entrypoint([])
            .run_commands("find /workspace -mindepth 1 -maxdepth 1 -exec rm -rf -- {} +")
            .env(job["env"])
            .add_local_dir(stage, remote_path=job["cwd"], copy=True)
        )
        if serves:
            secrets = [modal.Secret.from_name(job["vllm_secret"], required_keys=["VLLM_API_KEY"])]
            if job["hf_secret"]:
                secrets.append(modal.Secret.from_name(job["hf_secret"], required_keys=["HF_TOKEN"]))
        else:
            secrets = [modal.Secret.from_name(name) for name in job["secret_names"]]

        @app.function(
            image=image,
            gpu=None if serves else job["gpu"],
            timeout=job["timeout"],
            nonpreemptible=serves or job["gpu"] is None,
            **_limits(job),
            retries=0,
            volumes=volumes,
            secrets=secrets,
            serialized=True,
            include_source=False,
            name=job["kind"].replace("-", "_"),
        )
        def execute(spec: dict, digest: str, endpoint: str | None = None) -> None:
            output = _prepare_remote_output(spec, digest)
            try:
                if endpoint is None:
                    subprocess.run(spec["argv"], check=True)
                else:
                    runner = (
                        _run_replay
                        if spec["kind"] == "replay"
                        else _run_golden
                        if spec["kind"] == "smoke-golden"
                        else _run_general
                        if spec.get("panel") == "general"
                        else _run_eval
                    )
                    runner(spec, endpoint, output)
            finally:
                cache.commit()
                outputs.commit()

        with modal.enable_output(), app.run(detach=True):  # survives a lost client; T85 reserves the full timeout
            if not serves:
                execute.remote(job, snapshot)
                return
            engine_image = (
                modal.Image.from_registry(job["server_image"])
                .entrypoint([])
                .env(job["server_env"])
                .add_local_file(
                    Path(stage) / HARMONY_TOOL_PLUGIN_RELATIVE, str(HARMONY_TOOL_PLUGIN), copy=True
                )  # the reviewed parser, not the one baked into the public image
            )
            server = modal.Sandbox.create(
                "bash",
                "-c",
                'test -n "${VLLM_API_KEY:-}" || exit 1; exec ' + shlex.join(job["server_argv"]),
                image=engine_image,
                app=app,
                gpu=job["gpu"],
                cpu=(2, 8),
                memory=(8192, 65536),
                volumes={CACHE: cache, OUTPUTS: outputs},
                secrets=secrets,
                timeout=job["timeout"] + job["startup_timeout"],
                encrypted_ports=[8000],
            )
            try:
                endpoint = server.tunnels()[8000].url
                wait_for_server(endpoint, timeout=job["startup_timeout"])
                execute.remote(job, snapshot, endpoint)
            finally:
                server.terminate()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("kind", choices=KINDS, help="Job to run")
    parser.add_argument("--gpu", choices=GPUS, help="Modal GPU type for eval or training")
    parser.add_argument("--gpus", type=int, default=1, help="GPUs on the one node")
    parser.add_argument("--commit", help="Expected full git SHA; defaults to the current checkout's HEAD")
    parser.add_argument(
        "--allow-dirty", action="store_true", help="Allow modified tracked files; never upload untracked files"
    )
    parser.add_argument("--output-name", help="New eval or training directory name below /outputs")
    parser.add_argument("--timeout", type=int, default=14400, help="Modal function timeout (seconds)")
    parser.add_argument("--startup-timeout", type=int, default=900, help="Maximum seconds to wait for vLLM")
    parser.add_argument("--config", help="Training config in the checkout or on the outputs volume")
    parser.add_argument(
        "--track", choices=sorted(EXPORT_TRACKS), help="Export or smoke track; picks the official base"
    )
    parser.add_argument("--checkpoint", help="Export: completed training checkpoint directory on the outputs volume")
    parser.add_argument("--run", help="smoke-weights: short SFT output root on the outputs volume")
    parser.add_argument(
        "--export", help="smoke-weights/smoke-golden: standalone export directory on the outputs volume"
    )
    parser.add_argument("--steps", type=int, help="smoke-weights: optimizer steps the fit must record")
    parser.add_argument("--weights", help="smoke-golden: passing weights receipt on the outputs volume")
    parser.add_argument("--model", help="Pinned public Hub ID for staging; Hub ID or staged checkpoint path for eval")
    parser.add_argument("--family", choices=FAMILIES, help="Eval model family; picks the serving recipe")
    parser.add_argument("--dataset", help="Eval rows on the outputs volume or in the checkout")
    parser.add_argument("--manifest", help="Trusted item manifest on the outputs volume or in the checkout")
    parser.add_argument("--prompt", help="Optional methodology prompt in the checkout or on the outputs volume")
    parser.add_argument("--split", choices=("dev", "final"), default="dev", help="Eval split")
    parser.add_argument("--max-workers", type=int, default=DEFAULT_EVAL_WORKERS, help="Concurrent eval episodes")
    parser.add_argument("--rows-per-source", type=int, help="replay: licensed replay rows to generate per source")
    parser.add_argument("--keep-reasoning", action="store_true", help="Keep reasoning in saved eval trajectories")
    parser.add_argument("--general", action="store_true", help="Eval: score the general retention dev panel")
    parser.add_argument("--cache-volume", default="tread-hf-cache", help="Modal volume for the HF cache")
    parser.add_argument("--output-volume", default="tread-runs", help="Modal volume for run outputs")
    parser.add_argument("--hf-secret", help="Optional Modal secret holding HF_TOKEN")
    parser.add_argument(
        "--vllm-secret", help="Eval/replay Modal secret holding VLLM_API_KEY for the engine and its client"
    )
    parser.add_argument("--workspace", help="Approved Modal workspace for the current SDK credentials")
    parser.add_argument("--hub-account", help="Approved HF account for the optional private Hub access")
    add_spend_args(parser)
    parser.add_argument("--execute", action="store_true", help="Run on Modal instead of printing the job spec")
    kwargs = vars(parser.parse_args())
    execute = kwargs.pop("execute")
    spend = {
        key: kwargs.pop(key)
        for key in (
            "cache_volume",
            "output_volume",
            "workspace",
            "hub_account",
            "max_usd",
            "pricing",
        )
    }
    try:
        commit, dirty = get_checkout_pin(ROOT, kwargs.pop("commit"), allow_dirty=kwargs.pop("allow_dirty"))
        job = build_spec(commit=commit, dirty=dirty, **kwargs)
        if execute or spend["pricing"] is not None or spend["max_usd"] is not None:
            job["spend_admission"] = _spend_admission(job, **spend)
    except (OSError, subprocess.CalledProcessError, ValueError) as exc:
        parser.error(str(exc))
    if execute:
        job.pop("spend_admission")
        run_modal(job, root=ROOT, **spend)
        return
    volumes = {"cache_volume": spend["cache_volume"]}
    if job["kind"] != "stage-weights":
        volumes["output_volume"] = spend["output_volume"]
    print(json.dumps({**job, **volumes}, indent=2))


if __name__ == "__main__":
    main()
