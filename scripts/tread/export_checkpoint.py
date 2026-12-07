"""Validate and export a standalone Tread-Quant checkpoint without uploading it."""

import argparse
import json
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import is_offline_mode, snapshot_download
from safetensors import SafetensorError
from transformers import AutoTokenizer

from halo.checkpoint.adapters import read_adapter_config, read_adapter_keys, resume_adapter_dir
from halo.checkpoint.atomic import link_or_copy_file
from halo.checkpoint.format import ADAPTER_CONFIG_FILE, ADAPTER_SAFETENSORS_FILE, TRAINER_STATE_FILE
from halo.checkpoint.model_card import tag_model_card
from halo.checkpoint.reading import (
    find_hub_snapshot,
    iter_checkpoint_shard_entries,
    read_checkpoint_config,
    reject_partial_checkpoint,
    resolve_checkpoint_weights,
)
from halo.checkpoint.tools.adapter_merge import merge_peft_adapter
from tread_quant.gate_policy import tree_sha256
from tread_quant.traces import TRACKS, TrackRender

RECEIPT = "tread_export.json"


# The staged Hub snapshots (modal_app stage-weights) omit these subfolders; the offline completeness check must too.
BASE_SNAPSHOT_IGNORE = ["original/*", "metal/*"]


def validate_checkpoint(path: Path, spec: TrackRender, *, standalone: bool) -> tuple[str, ...]:
    """Check a checkpoint's configuration and safetensors headers without materializing weights."""
    config = read_checkpoint_config(str(path))
    if config.get("model_type") != spec.model_type:
        raise ValueError(f"{path}: expected model_type {spec.model_type!r}, got {config.get('model_type')!r}")
    if standalone and ((path / ADAPTER_CONFIG_FILE).exists() or config.get("quantization_config") is not None):
        raise ValueError(f"{path}: expected a standalone, unquantized checkpoint, not an adapter or MXFP4 base")
    reject_partial_checkpoint(str(path))
    layout = resolve_checkpoint_weights(str(path)).require_safetensors("model weights")
    if any(Path(name).name != name or not name.endswith(".safetensors") for name in layout.shard_files):
        raise ValueError(f"{path}: weight index must name safetensors files directly in the checkpoint")
    seen = {}
    for shard, reader, key in iter_checkpoint_shard_entries(str(path)):
        if key in seen or (standalone and reader.get_slice(key).get_dtype() in {"U8", "I8"}):
            raise ValueError(f"{path}: repeated or packed tensor {key}")
        seen[key] = Path(shard).name
    if not seen or seen != layout.weight_map:
        raise ValueError(f"{path}: weight headers do not match the checkpoint index")
    return layout.shard_files


def load_tokenizer(path: Path):
    if not (path / "tokenizer_config.json").is_file():
        raise ValueError(f"{path}: missing tokenizer_config.json; use a complete saved tokenizer")
    return AutoTokenizer.from_pretrained(str(path), local_files_only=True, trust_remote_code=False)


def verify_tokenizer(tokenizer, reference, spec: TrackRender) -> None:
    """Allow Halo's pad=EOS default, but refuse changes to the tokenization rules, special IDs or serving template."""
    expected_template = (
        Path(spec.chat_template).read_text(encoding="utf-8") if spec.chat_template else reference.chat_template
    )
    if not expected_template or tokenizer.chat_template != expected_template:
        raise ValueError("checkpoint chat template does not match the track's serving template")
    if not tokenizer.is_fast or not reference.is_fast:
        raise ValueError("export requires the fast tokenizer saved for the track")
    actual, expected = (json.loads(t.backend_tokenizer.to_str()) for t in (tokenizer, reference))
    for value in (actual, expected):
        value.pop("padding", None)
        value.pop("truncation", None)
    if (
        actual != expected
        or any(
            getattr(tokenizer, attr) != getattr(reference, attr)
            for attr in ("bos_token_id", "eos_token_id", "unk_token_id")
        )
        or tokenizer.pad_token_id
        != (reference.pad_token_id if reference.pad_token_id is not None else reference.eos_token_id)
    ):
        raise ValueError("checkpoint tokenizer differs from the pinned base tokenizer")


def resolve_warm_start(base: str, adapter: dict, track: str, spec: TrackRender, revision: str) -> Path:
    """The local warm start an adapter was trained on; its recorded base must be exactly this directory."""
    if not Path(base).is_absolute():
        raise ValueError("--base must be the official Hub ID or an absolute local warm-start path")
    base_dir = Path(base).resolve(strict=True)
    recorded = adapter.get("base_model_name_or_path")
    if not recorded or Path(recorded).resolve() != base_dir or adapter.get("revision") is not None:
        raise ValueError(f"adapter base does not match the local warm start {base_dir}: {recorded!r}")
    origin = json.loads((base_dir / RECEIPT).read_text(encoding="utf-8"))
    if (origin.get("track"), origin.get("base_model"), origin.get("base_revision")) != (track, spec.model, revision):
        raise ValueError(f"{base_dir}: the warm start's base revision or track does not match --base-revision/--track")
    return base_dir


def export_checkpoint(
    track: str, checkpoint: Path, base: str, revision: str, output: Path, *, check_only: bool
) -> None:
    """Validate the stage's exact base and package Halo's merged result, or stream-merge a standalone PEFT adapter."""
    spec = TRACKS[track]
    if not is_offline_mode():
        raise ValueError("set HF_HUB_OFFLINE=1 and stage the pinned base locally before exporting")
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("--base-revision must be the original Hub base's full lowercase 40-character commit")
    checkpoint, output = checkpoint.resolve(strict=True), output.resolve()
    if output.exists() or output.is_relative_to(checkpoint):
        raise ValueError("--out must be a new directory outside the input checkpoint")
    if checkpoint.name.startswith("checkpoint-") and not (checkpoint / TRAINER_STATE_FILE).is_file():
        raise ValueError(f"{checkpoint}: missing {TRAINER_STATE_FILE}; choose a completed save")
    merged_adapter = resume_adapter_dir(str(checkpoint))
    adapter_dir = Path(merged_adapter) if merged_adapter else checkpoint
    adapter = read_adapter_config(str(adapter_dir))
    if not (adapter_dir / ADAPTER_SAFETENSORS_FILE).is_file() or not read_adapter_keys(str(adapter_dir)):
        raise ValueError(f"{adapter_dir}: missing or empty {ADAPTER_SAFETENSORS_FILE}")
    recorded = adapter.get("base_model_name_or_path")
    if base == spec.model:
        if recorded != base or adapter.get("revision") != revision:
            raise ValueError(
                f"adapter base/revision does not match {base}@{revision}: {recorded!r}@{adapter.get('revision')!r}"
            )
        base_dir = Path(
            snapshot_download(base, revision=revision, local_files_only=True, ignore_patterns=BASE_SNAPSHOT_IGNORE)
        )
        if find_hub_snapshot(str(base_dir)) != (base, revision):
            raise ValueError(f"cached base snapshot does not match {base}@{revision}")
    else:
        base_dir = resolve_warm_start(base, adapter, track, spec, revision)
    if output.is_relative_to(base_dir):
        raise ValueError("--out must be outside the adapter's base")
    validate_checkpoint(base_dir, spec, standalone=not merged_adapter or base != spec.model)
    files = validate_checkpoint(checkpoint, spec, standalone=True) if merged_adapter else ()
    if not merged_adapter and adapter.get("peft_type") != "LORA":
        raise ValueError("nonstandard expert adapters must use Halo's complete merge-on-save checkpoint")
    tokenizer = load_tokenizer(checkpoint)
    verify_tokenizer(tokenizer, load_tokenizer(base_dir), spec)
    if check_only:
        return
    # A warm-start export names its exact base by path and content, so later checks can refuse any other lineage.
    warm_start = (
        {"warm_start": {"path": str(base_dir), "tree_sha256": tree_sha256(base_dir)}} if base != spec.model else {}
    )
    with TemporaryDirectory(prefix=".tread-export-", dir=output.parent) as staging:
        staged = Path(staging) / "model"
        if merged_adapter:
            staged.mkdir()
            for name in (*files, "config.json", "generation_config.json", "model.safetensors.index.json"):
                source = checkpoint / name
                if source.exists():
                    link_or_copy_file(source.resolve(strict=True), staged / name)
            tokenizer.save_pretrained(staged)
        else:
            merge_peft_adapter(
                adapter_dir=str(adapter_dir), output_dir=str(staged), streaming=True, trust_remote_code=False
            )
        validate_checkpoint(staged, spec, standalone=True)
        verify_tokenizer(load_tokenizer(staged), tokenizer, spec)
        tag_model_card(str(staged))
        (staged / RECEIPT).write_text(
            json.dumps({"track": track, "base_model": spec.model, "base_revision": revision, **warm_start}, indent=2)
            + "\n",
            encoding="utf-8",
        )
        staged.rename(output)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", choices=TRACKS, required=True, help="Track whose base and renderer to check")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Complete Halo checkpoint directory")
    parser.add_argument(
        "--base", required=True, help="Official Hub base ID or the exact local warm start used to train"
    )
    parser.add_argument("--base-revision", required=True, help="40-hex commit of the original Hub base")
    parser.add_argument("--out", type=Path, required=True, help="New standalone export directory on scratch storage")
    parser.add_argument(
        "--check-only", action="store_true", help="Check input headers and tokenizer without writing or merging"
    )
    args = parser.parse_args(argv)
    try:
        export_checkpoint(
            args.track, args.checkpoint, args.base, args.base_revision, args.out, check_only=args.check_only
        )
    except (OSError, RuntimeError, SafetensorError, ValueError) as exc:
        parser.error(str(exc))
    sys.stdout.write(f"{'Validated ' + str(args.checkpoint) if args.check_only else 'Exported ' + str(args.out)}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
