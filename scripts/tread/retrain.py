"""Preview or replay a Tread-Quant SFT, refresh, offline-GRPO or online-GRPO stage from staged inputs in the Halo image.

An online-GRPO stage (a v2 ``environment_type: tread_quant`` recipe) is one trainer and its vLLM rollout servers on one
node. The trainer image has no vLLM, so the plan names each server's command, image and GPU; start those first, then
``--execute`` runs the trainer against them. Its reward is the oracle only. The recorded Modal sandbox needs
MODAL_TOKEN_ID/MODAL_TOKEN_SECRET (the one credential passed through); ``--sandbox-backend bubblewrap`` replays keyless.
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

from datasets import DatasetDict
from huggingface_hub.constants import HF_HUB_CACHE
from ruamel.yaml import YAML, YAMLError
from safetensors import SafetensorError

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from halo.data.sources.paths import parse_dataset_source  # noqa: E402
from scripts.tread.eval_matrix import BASE_REVISIONS, ROOT, WORKSPACE, build_train_command  # noqa: E402
from scripts.tread.export_checkpoint import RECEIPT, validate_checkpoint  # noqa: E402
from scripts.tread.launch_hf_online_grpo import (  # noqa: E402
    HOPPER_ATTN,
    PORT,
    ROLLOUT_IMAGE,
    SANDBOX_SECRETS,
    _server_command,
)
from scripts.tread.modal_app import TRAIN_SCRIPTS, build_spec  # noqa: E402
from scripts.tread.score_model import build_environment  # noqa: E402
from tread_quant.budgets import load_budget_preregistration  # noqa: E402
from tread_quant.traces import TRACKS  # noqa: E402

# CUDA toolchain locations the Halo images set for Triton kernel builds; paths and flags only, never credentials.
TOOLCHAIN_ENV = frozenset({"CUDA_HOME", "LIBRARY_PATH", "CUDA_MODULE_LOADING"})

# Online GRPO: the recorded v2 recipes whose keys a replayed recipe may use, per track. Only gpt-oss has one.
ONLINE_RECIPES = {"ft-gpt-oss": "grpo-online-gpt-oss-20b-v2-*.yaml"}
ONLINE_TRAINER = "grpo/environmental.py"
# The sink-carrying backends: eager or flex_attention on Hopper (H200), FlashAttention-4 on Blackwell. The recipe
# names one; nothing here swaps it, since the stage's log-probs were trained under it.
ONLINE_ATTN = (*HOPPER_ATTN, "flash_attention_4")
ONLINE_SANDBOXES = ("modal", "bubblewrap")
GROUP_PORT = 51216


def _modal_source(receipt: Path, digest: str | None) -> tuple[Path, dict, int]:
    job = json.loads(receipt.read_bytes())
    if not isinstance(job, dict) or job.get("kind") not in TRAIN_SCRIPTS or job.get("dirty") is not False:
        raise ValueError("expected a clean SFT or offline-GRPO launch.json, not an eval, online or export receipt")
    if not re.fullmatch(r"[0-9a-f]{64}", job.get("snapshot_sha256", "")):
        raise ValueError("expected a recorded training launch.json, not a Modal preview")
    kind = job["kind"]
    if not isinstance(job.get("gpu"), str):
        raise ValueError("missing GPU topology in launch.json")
    gpu, _, count = job["gpu"].partition(":")
    gpus = int(count or 1)
    argv = job["argv"]
    script = f"scripts/training/{TRAIN_SCRIPTS[kind]}"
    if not isinstance(argv, list) or script not in argv or argv.index(script) + 1 == len(argv):
        raise ValueError("receipt does not name the recorded Halo trainer and config")
    config = argv[argv.index(script) + 1]
    canonical = build_spec(
        kind, gpu=gpu, gpus=gpus, config=config, commit=job["commit"], output_name=Path(job["output"]).name
    )
    if any(job.get(key) != canonical[key] for key in ("argv", "cwd", "env", "gpu", "image", "output")):
        raise ValueError("receipt does not match the native training launch; refusing its command and environment")
    path = Path(config)
    path = (ROOT / (path.relative_to(WORKSPACE) if path.is_relative_to(WORKSPACE) else path)).resolve(strict=True)
    code = ["halo", "scripts/training", "jinja-templates", "pyproject.toml", "uv.lock"]
    if path.is_relative_to(ROOT):
        name = path.relative_to(ROOT).as_posix()
        subprocess.run(["git", "cat-file", "-e", f"{job['commit']}:{name}"], cwd=ROOT, check=True)
        code.append(name)
    elif digest is None:
        raise ValueError("launch.json does not pin volume files; supply --recipe-sha256 frozen at the original fit")
    compare = ["git", "diff", "--quiet", "--no-ext-diff", "--no-textconv", job["commit"], "--", *code]
    if subprocess.run(compare, cwd=ROOT, check=False).returncode:
        raise ValueError("the training checkout differs from the recorded commit; use the original clean sources")
    return path, canonical, gpus


def _pin_staged_inputs(
    config: dict, track: str, kind: str, *, modal: bool, warm: Path | None, cache: Path, out: Path
) -> None:
    """Apply the runbook's local base/backend overrides; a recorded launch must already include them."""
    spec = TRACKS[track]
    model = config.get("model_name_or_path")
    if not isinstance(model, str) or not model:
        raise ValueError("record the training model in the YAML")
    if warm is not None:
        if modal or kind != "offline-grpo" or model != spec.model:
            raise ValueError("--warm-start only supplies the recorded local offline trainer's base override")
        model = config["model_name_or_path"] = str(warm.resolve(strict=True))
    official = model == spec.model
    revision = BASE_REVISIONS[spec.model]
    if official:
        if kind != "sft":
            raise ValueError("offline GRPO needs its actual staged warm start, not the untrained base")
        if config.get("model_revision", None if modal else revision) != revision:
            raise ValueError("the official base needs the exact track revision; unpinned Modal launches cannot replay")
        config["model_revision"] = revision
        directory = cache / f"models--{model.replace('/', '--')}" / "snapshots" / revision
    else:
        directory = Path(model)
        if not directory.is_absolute() or not directory.is_dir() or config.get("model_revision") is not None:
            raise ValueError(
                "stage the original standalone export at its recorded absolute path without a Hub revision"
            )
        origin = json.loads((directory / RECEIPT).read_bytes())
        if not isinstance(origin, dict) or (
            origin.get("track"),
            origin.get("base_model"),
            origin.get("base_revision"),
        ) != (track, spec.model, revision):
            raise ValueError("warm-start export receipt does not match the track and pinned base")
    if track == "ft-gpt-oss":
        if config.get("attn_implementation", None if modal else "flash_attention_4") != "flash_attention_4":
            raise ValueError("record the stage's Blackwell FlashAttention-4 choice; do not guess a Modal backend")
        config["attn_implementation"] = "flash_attention_4"
    if out.is_relative_to(directory.resolve()) or out.is_relative_to(cache):
        raise ValueError("--out must be outside the staged weights and Hub cache")
    if not all((directory / name).is_file() for name in ("tokenizer_config.json", "tokenizer.json")):
        raise ValueError(f"stage the complete checkpoint and tokenizer at {directory}")
    validate_checkpoint(directory, spec, standalone=not official or track == "ft-hf")
    sources = config.get("dataset")
    sources = sources if isinstance(sources, list) else [sources]
    if not sources:
        raise ValueError("empty training dataset list")
    for source in sources:
        if not isinstance(source, str) or parse_dataset_source(source)[0] != "local" or "://" in source:
            raise ValueError("training data must be staged local files, not Hub IDs or remote URIs")
        path = (ROOT / source).resolve(strict=True)
        if out.is_relative_to(path) or not (
            (path / "dataset_dict.json").is_file() if kind == "sft" else path.is_file() and path.suffix == ".jsonl"
        ):
            raise ValueError("stage the frozen SFT DatasetDict or offline GRPO JSONL, outside the output directory")
        if kind == "sft":
            splits = DatasetDict.load_from_disk(str(path), keep_in_memory=False)
            if not all(split in splits and len(splits[split]) for split in ("train", "test")):
                raise ValueError("stage the complete SFT bundle with nonempty train and test splits")


def _staged_jsonl(source, what: str, out: Path) -> Path:
    if not isinstance(source, str) or not source or "://" in source or parse_dataset_source(source)[0] != "local":
        raise ValueError(f"{what} must be a staged local file, not a Hub ID or remote URI")
    path = (ROOT / source).resolve(strict=True)
    if not path.is_file() or path.suffix != ".jsonl" or out.is_relative_to(path):
        raise ValueError(f"stage {what} as a local JSONL file outside the output directory")
    return path


def _online_stage(
    config: dict, track: str, *, out: Path, servers: int, trainer_gpus: int, sandbox_backend: str | None
) -> dict:
    """Check a v2 online-GRPO recipe against the recorded ones and pin it to this node: staged absolute inputs, local
    rollout servers, a scratch trajectory directory. Returns what the plan adds: the servers to start first, the
    trainer's devices, and the sandbox backend with the credentials it needs."""
    pattern = ONLINE_RECIPES.get(track)
    if pattern is None:
        raise ValueError(f"{track} records no online GRPO stage; online replay covers {', '.join(ONLINE_RECIPES)}")
    yaml = YAML(typ="safe")
    recorded = [yaml.load(path) for path in sorted((ROOT / "tread_quant/configs").glob(pattern))]
    if not recorded:
        raise ValueError(f"no recorded online GRPO recipe matches tread_quant/configs/{pattern}")
    if config.keys() - set().union(*(recipe.keys() for recipe in recorded)):
        raise ValueError("expected the recorded v2 online GRPO fields; a key no recorded recipe declares is refused")
    if config.get("environment_type") != "tread_quant" or config.get("rollout_backend", "vllm") != "vllm":
        raise ValueError("online replay runs the tread_quant environment against vLLM rollout servers")
    if config.get("rollout_adapter_sync") or config.get("use_peft") is not True:
        raise ValueError("online replay trains the recorded LoRA with folded weight sync")
    if config.get("rewards") != [{"source": "environment"}]:
        raise ValueError("online replay takes the oracle's reward only, never an external reward service")
    if config.get("push_to_hub", False) is not False or config.get("report_to", "none") not in ("none", [], ["none"]):
        raise ValueError("Hub writes and external reporting are not allowed")
    if config.get("chat_template") not in {recipe.get("chat_template") for recipe in recorded}:
        raise ValueError("use the track's local chat template")
    if config.get("attn_implementation") not in ONLINE_ATTN or config.get("reset_sinks") is not False:
        raise ValueError(
            f"record the stage's sink-carrying attention ({' or '.join(HOPPER_ATTN)} on Hopper, flash_attention_4 on "
            "Blackwell) with reset_sinks: false; the served policy keeps its sinks"
        )
    if servers < 1 or trainer_gpus < 1:
        raise ValueError("--servers and --trainer-gpus must be positive")
    model = config.get("model_name_or_path")
    directory = Path(model) if isinstance(model, str) and model else None
    if directory is None or not directory.is_absolute() or not directory.is_dir() or "model_revision" in config:
        raise ValueError("stage the stage's starting checkpoint at its recorded absolute path, without a Hub revision")
    if out.is_relative_to(directory.resolve()):
        raise ValueError("--out must be outside the staged weights")
    if not all((directory / name).is_file() for name in ("tokenizer_config.json", "tokenizer.json")):
        raise ValueError(f"stage the complete checkpoint and tokenizer at {directory}")
    validate_checkpoint(directory, TRACKS[track], standalone=True)
    sources = config.get("dataset")
    sources = sources if isinstance(sources, list) else [sources]
    if not sources:
        raise ValueError("empty training dataset list")
    rows = [str(_staged_jsonl(source, "the prompt rows", out)) for source in sources]
    config["dataset"] = rows if isinstance(config["dataset"], list) else rows[0]
    environment = config.get("environment_kwargs")
    if not isinstance(environment, dict):
        raise ValueError("record the environment's manifest and sandbox in environment_kwargs")
    environment["manifest"] = str(_staged_jsonl(environment.get("manifest"), "the environment manifest", out))
    backend = sandbox_backend or environment.get("sandbox_backend")
    if backend not in ONLINE_SANDBOXES:
        raise ValueError(f"the episodes' sandbox must be one of {', '.join(ONLINE_SANDBOXES)}, got {backend!r}")
    environment["sandbox_backend"] = backend
    environment["train_trajectory_dir"] = str(out / "trajectories")
    window = load_budget_preregistration().raise_rule.serving_window
    planned = []
    for index in range(servers):
        argv = _server_command(model, "gpt-oss", config["chat_template"], None, window=window)
        argv[argv.index("--port") + 1] = str(PORT + index)
        planned.append(
            {
                "url": f"http://127.0.0.1:{PORT + index}",
                "image": ROLLOUT_IMAGE,
                "argv": argv,
                "env": {
                    "CUDA_VISIBLE_DEVICES": str(trainer_gpus + index),
                    "VLLM_SERVER_DEV_MODE": "1",
                    "VLLM_ENABLE_R3": "1",
                },
            }
        )
    config.pop("rollout_server_url", None)
    config["rollout_server_configs"] = [
        {"url": server["url"], "group_port": GROUP_PORT + index} for index, server in enumerate(planned)
    ]
    return {
        "servers": planned,
        "trainer_devices": ",".join(str(index) for index in range(trainer_gpus)),
        "sandbox_backend": backend,
        "credentials": list(SANDBOX_SECRETS) if backend == "modal" else [],
    }


def _require_live_servers(servers: list[dict]) -> None:
    for server in servers:
        try:
            with urllib.request.urlopen(f"{server['url']}/health", timeout=5) as response:
                healthy = response.status == 200
        except (OSError, ValueError):
            healthy = False
        if not healthy:
            raise ValueError(f"start the plan's rollout servers first: no healthy vLLM at {server['url']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", choices=TRACKS, required=True, help="competition track the recipe belongs to")
    parser.add_argument("--recipe", type=Path, required=True, help="Training YAML, refresh YAML or Modal launch.json")
    parser.add_argument("--recipe-sha256", help="Input YAML digest (required for a volume-mounted Modal recipe)")
    parser.add_argument("--warm-start", type=Path, help="Recorded local offline-GRPO model_name_or_path override")
    parser.add_argument("--hub-cache", type=Path, default=Path(HF_HUB_CACHE), help="Staged HF_HUB_CACHE directory")
    parser.add_argument("--out", type=Path, required=True, help="New run directory outside the checkout")
    parser.add_argument("--execute", action="store_true", help="Write recipe.yaml and train instead of previewing")
    parser.add_argument(
        "--servers", type=int, help="Online GRPO: local vLLM rollout servers, one GPU each (default 1)"
    )
    parser.add_argument(
        "--trainer-gpus", type=int, help="Online GRPO: trainer GPUs, ahead of the servers' (default 1)"
    )
    parser.add_argument(
        "--sandbox-backend",
        choices=ONLINE_SANDBOXES,
        help="Online GRPO: replace the recorded episode sandbox (bubblewrap replays without Modal credentials)",
    )
    args = parser.parse_args(argv)
    try:
        path, launch, gpus = args.recipe.resolve(strict=True), None, 1
        if path.suffix == ".json":
            path, launch, gpus = _modal_source(path, args.recipe_sha256)
        if path.suffix not in {".yaml", ".yml"}:
            raise ValueError("supply a Halo training YAML or a native Modal launch.json")
        out, cache = args.out.resolve(), args.hub_cache.resolve()
        if out.exists() or out.is_relative_to(ROOT) or "%" in str(out):
            raise ValueError("--out must be a new literal path outside the checkout")
        if cache.is_relative_to(ROOT):
            raise ValueError("stage the Hub cache outside the checkout")
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if args.recipe_sha256 is not None and digest != args.recipe_sha256:
            raise ValueError("training YAML differs from its frozen SHA-256")
        yaml = YAML(typ="safe")
        config = yaml.load(raw)
        if not isinstance(config, dict) or type(config.get("seed")) is not int:
            raise ValueError("record the training recipe and integer seed, not an export lineage alone")
        online = None
        if "environment_type" in config:
            if launch is not None or args.warm_start is not None:
                raise ValueError(
                    "an online GRPO stage replays from its own YAML, without a launch.json or --warm-start"
                )
            online = _online_stage(
                config,
                args.track,
                out=out,
                servers=1 if args.servers is None else args.servers,
                trainer_gpus=1 if args.trainer_gpus is None else args.trainer_gpus,
                sandbox_backend=args.sandbox_backend,
            )
            script, gpus = ONLINE_TRAINER, 1 if args.trainer_gpus is None else args.trainer_gpus
        else:
            if (args.servers, args.trainer_gpus, args.sandbox_backend) != (None, None, None):
                raise ValueError("--servers, --trainer-gpus and --sandbox-backend apply to an online GRPO stage only")
            kind = "offline-grpo" if "advantage_method" in config else "sft"
            name = TRACKS[args.track].sft_recipe
            if kind == "offline-grpo":
                name = name.replace("sft-", "grpo-offline-", 1)
            template = yaml.load(ROOT / "tread_quant/configs" / name)
            allowed = template.keys() | {
                "attn_implementation",
                "model_revision",
                "push_to_hub",
                "max_steps",
                "save_steps",
            }
            if config.keys() - allowed or (launch and launch["kind"] != kind):
                raise ValueError("expected the track's SFT/refresh or offline-GRPO fields")
            if config.get("push_to_hub", False) is not False or config.get("report_to", "none") not in (
                "none",
                [],
                ["none"],
            ):
                raise ValueError("Hub writes and external reporting are not allowed")
            if config.get("chat_template") != template.get("chat_template") or config.get(
                "attn_implementation"
            ) not in (
                None,
                "eager",
                "sdpa",
                "flash_attention_2",
                "flash_attention_3",
                "flash_attention_4",
                "flex_attention",
            ):
                raise ValueError("use the track's local chat template and a built-in attention backend")
            _pin_staged_inputs(
                config, args.track, kind, modal=launch is not None, warm=args.warm_start, cache=cache, out=out
            )
            script = TRAIN_SCRIPTS[kind]
        recipe = out / "recipe.yaml"
        command = build_train_command(script, str(recipe), out / "training", gpus)
        command[0] = sys.executable
        plan = {
            "argv": command,
            "source_sha256": digest,
            "seed": config["seed"],
            "model": config["model_name_or_path"],
        }
        if launch:
            plan.update({key: launch[key] for key in ("commit", "gpu", "image")})
        if online:
            plan.update(online)
        print(json.dumps(plan, indent=2), flush=True)
        if not args.execute:
            return 0
        if online:
            missing = [name for name in online["credentials"] if not os.environ.get(name)]
            if missing:
                raise ValueError(f"the {online['sandbox_backend']} sandbox needs {', '.join(missing)} exported")
            _require_live_servers(online["servers"])
        out.mkdir(parents=True, exist_ok=False)
        config.update(output_dir=str(out / "training"), report_to="none", push_to_hub=False)
        yaml.dump(config, recipe)
        env = build_environment(os.environ, out)
        # The trainer compiles Triton kernels: keep the image's CUDA toolchain locations (no credentials among them).
        env.update(
            {key: value for key, value in os.environ.items() if key in TOOLCHAIN_ENV or key.startswith("TRITON_")}
        )
        env.update(
            HOME=str(out / "home"),
            TMPDIR=str(out / "tmp"),
            PYTHONPATH=str(ROOT),
            HF_HUB_CACHE=str(cache),
            HF_HUB_OFFLINE="1",
            HF_DATASETS_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
        )
        Path(env["HOME"]).mkdir()
        Path(env["TMPDIR"]).mkdir()
        if launch:
            env["PYTORCH_CUDA_ALLOC_CONF"] = launch["env"]["PYTORCH_CUDA_ALLOC_CONF"]
        if online:
            # As the recorded HF Jobs trainer ran (launch_hf_online_grpo), plus the sandbox's own credentials.
            env.update(
                CUDA_VISIBLE_DEVICES=online["trainer_devices"],
                PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
                DIST_NCCL_TIMEOUT_MINUTES="60",
                HALO_DATASET_NUM_PROC="4",
                **{name: os.environ[name] for name in online["credentials"]},
            )
        return subprocess.run(command, cwd=ROOT, env=env, check=False).returncode
    except YAMLError:
        parser.error("invalid training YAML")
    except (KeyError, TypeError, OSError, ValueError, SafetensorError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
