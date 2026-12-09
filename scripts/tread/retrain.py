"""Preview or replay a Tread-Quant SFT, refresh or offline-GRPO fit from staged inputs in the Halo image."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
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
from scripts.tread.modal_app import TRAIN_SCRIPTS, build_spec  # noqa: E402
from scripts.tread.score_model import build_environment  # noqa: E402
from tread_quant.traces import TRACKS  # noqa: E402

# CUDA toolchain locations the Halo images set for Triton kernel builds; paths and flags only, never credentials.
TOOLCHAIN_ENV = frozenset({"CUDA_HOME", "LIBRARY_PATH", "CUDA_MODULE_LOADING"})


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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", choices=TRACKS, required=True, help="competition track the recipe belongs to")
    parser.add_argument("--recipe", type=Path, required=True, help="Training YAML, refresh YAML or Modal launch.json")
    parser.add_argument("--recipe-sha256", help="Input YAML digest (required for a volume-mounted Modal recipe)")
    parser.add_argument("--warm-start", type=Path, help="Recorded local offline-GRPO model_name_or_path override")
    parser.add_argument("--hub-cache", type=Path, default=Path(HF_HUB_CACHE), help="Staged HF_HUB_CACHE directory")
    parser.add_argument("--out", type=Path, required=True, help="New run directory outside the checkout")
    parser.add_argument("--execute", action="store_true", help="Write recipe.yaml and train instead of previewing")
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
        kind = "offline-grpo" if "advantage_method" in config else "sft"
        name = TRACKS[args.track].sft_recipe
        if kind == "offline-grpo":
            name = name.replace("sft-", "grpo-offline-", 1)
        template = yaml.load(ROOT / "tread_quant/configs" / name)
        allowed = template.keys() | {"attn_implementation", "model_revision", "push_to_hub", "max_steps", "save_steps"}
        if config.keys() - allowed or (launch and launch["kind"] != kind):
            raise ValueError("expected the track's SFT/refresh or offline-GRPO fields; cannot replay online RL")
        if config.get("push_to_hub", False) is not False or config.get("report_to", "none") not in (
            "none",
            [],
            ["none"],
        ):
            raise ValueError("Hub writes and external reporting are not allowed")
        if config.get("chat_template") != template.get("chat_template") or config.get("attn_implementation") not in (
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
        recipe = out / "recipe.yaml"
        command = build_train_command(TRAIN_SCRIPTS[kind], str(recipe), out / "training", gpus)
        command[0] = sys.executable
        plan = {
            "argv": command,
            "source_sha256": digest,
            "seed": config["seed"],
            "model": config["model_name_or_path"],
        }
        if launch:
            plan.update({key: launch[key] for key in ("commit", "gpu", "image")})
        print(json.dumps(plan, indent=2), flush=True)
        if not args.execute:
            return 0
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
        return subprocess.run(command, cwd=ROOT, env=env, check=False).returncode
    except YAMLError:
        parser.error("invalid training YAML")
    except (KeyError, TypeError, OSError, ValueError, SafetensorError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
