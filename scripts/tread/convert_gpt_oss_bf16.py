"""Convert a staged official GPT-OSS MXFP4 snapshot to BF16 on CPU, or verify its lineage."""

import argparse
import hashlib
import json
import math
import re
import shutil
import sys
from contextlib import ExitStack
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import BinaryIO

import torch
from huggingface_hub.serialization import StateDictSplit, split_state_dict_into_shards_factory
from safetensors import SafetensorError, safe_open
from transformers.integrations.mxfp4 import convert_moe_packed_tensors
from transformers.utils import CHAT_TEMPLATE_DIR, CHAT_TEMPLATE_FILE, CONFIG_NAME, GENERATION_CONFIG_NAME

from halo.checkpoint.format import (
    SAFETENSORS_INDEX_FILE,
    SAFETENSORS_METADATA,
    SAFETENSORS_SHARD_PATTERN,
    SAFETENSORS_WEIGHTS_FILE,
)
from scripts.tread.eval_matrix import BASE_REVISIONS

SOURCE_REPO = "openai/gpt-oss-20b"
SOURCE_REVISION = BASE_REVISIONS[SOURCE_REPO]
_LINEAGE = "lineage.json"
_SCHEMA = "tread-gpt-oss-bf16-lineage/1"
_MAX_SHARD_BYTES = 5_000_000_000
_REQUIRED_ASSETS = frozenset({"tokenizer.json", "tokenizer_config.json", GENERATION_CONFIG_NAME})
_SIDECARS = _REQUIRED_ASSETS | {CHAT_TEMPLATE_FILE, "special_tokens_map.json", "added_tokens.json"}


@dataclass(frozen=True)
class _Tensor:
    dtype: str
    shape: tuple[int, ...]
    nbytes: int
    shard: str = ""
    offset: int = 0


def _read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path.name}: expected a JSON object")
    return value


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _files(directory: Path) -> dict[str, Path]:
    files = {}
    for path in sorted(directory.rglob("*")):
        if path.is_file():
            files[path.relative_to(directory).as_posix()] = path
        elif path.is_symlink() or not path.is_dir():
            raise ValueError(f"{path} is not a regular file or directory")
    return files


def _require_source_revision(source: Path, allow_other_revision: bool) -> str:
    revision = source.name
    if (
        source.parent.name != "snapshots"
        or source.parent.parent.name != f"models--{SOURCE_REPO.replace('/', '--')}"
        or re.fullmatch(r"[0-9a-f]{40}", revision) is None
    ):
        raise ValueError(f"--source must name a staged {SOURCE_REPO} Hub cache snapshot (snapshots/<commit>)")
    if revision != SOURCE_REVISION and not allow_other_revision:
        raise ValueError(
            f"snapshot revision {revision} does not match {SOURCE_REVISION}; use --allow-other-revision to override"
        )
    return revision


def _read_shards(files: dict[str, Path], stack: ExitStack) -> tuple[dict[str, _Tensor], dict[str, BinaryIO]]:
    index = None
    if SAFETENSORS_INDEX_FILE in files:
        index = _read_json(files[SAFETENSORS_INDEX_FILE]).get("weight_map")
        if not isinstance(index, dict) or not index or not all(isinstance(name, str) for name in index.values()):
            raise ValueError(f"{SAFETENSORS_INDEX_FILE}: expected a nonempty weight_map of shard filenames")
    shards = {SAFETENSORS_WEIGHTS_FILE} if index is None else set(index.values())
    staged = {name for name in files if "/" not in name and name.endswith(".safetensors")}
    if shards != staged:
        raise ValueError(
            f"snapshot shards differ from checkpoint layout: missing {sorted(shards - staged)}, extra {sorted(staged - shards)}"
        )

    tensors = {}
    handles = {}
    for shard in sorted(shards):
        file = handles[shard] = stack.enter_context(files[shard].open("rb"))
        with safe_open(files[shard], framework="pt", device="cpu"):
            # Read offsets to copy untouched tensor bytes without going through Torch.
            length = int.from_bytes(file.read(8), "little")
            header = json.loads(file.read(length))
        for key, value in header.items():
            if key == "__metadata__":
                continue
            if key in tensors or (index is not None and index.get(key) != shard):
                raise ValueError(f"{key!r} is duplicated or its shard disagrees with {SAFETENSORS_INDEX_FILE}")
            start, end = value["data_offsets"]
            tensors[key] = _Tensor(value["dtype"], tuple(value["shape"]), end - start, shard, 8 + length + start)
    if index is not None and (missing := index.keys() - tensors.keys()):
        raise ValueError(f"{SAFETENSORS_INDEX_FILE} names missing tensors: {sorted(missing)}")
    return tensors, handles


def _plan_weights(source: dict[str, _Tensor], config: dict) -> dict[str, _Tensor]:
    dimensions = [
        config.get(key) for key in ("num_hidden_layers", "num_local_experts", "hidden_size", "intermediate_size")
    ]
    if not all(type(n) is int and n > 0 for n in dimensions):
        raise ValueError("GPT-OSS config is missing positive integer model dimensions")
    layers, experts, hidden, intermediate = dimensions
    if hidden % 32 or intermediate % 32:
        raise ValueError("GPT-OSS expert input widths must be divisible by the MXFP4 block size (32)")
    output = source.copy()
    for layer in range(layers):
        for projection, rows, width in (
            ("gate_up_proj", 2 * intermediate, hidden),
            ("down_proj", hidden, intermediate),
        ):
            key = f"model.layers.{layer}.mlp.experts.{projection}"
            if key in output:
                raise ValueError(f"snapshot already contains decoded {key!r} alongside its packed weights")
            for suffix, shape in (
                ("blocks", (experts, rows, width // 32, 16)),
                ("scales", (experts, rows, width // 32)),
            ):
                packed_key = f"{key}_{suffix}"
                part = output.pop(packed_key, None)
                if part is None or part.dtype != "U8" or part.shape != shape:
                    raise ValueError(f"expected native MXFP4 tensor {packed_key!r} with uint8 shape {shape}")
            shape = (experts, width, rows)
            output[key] = _Tensor("BF16", shape, math.prod(shape) * 2)
    return dict(sorted(output.items()))


def _read_expert(file: BinaryIO, part: _Tensor, expert: int) -> torch.Tensor:
    packed = torch.empty((1, *part.shape[1:]), dtype=torch.uint8, device="cpu")
    file.seek(part.offset + expert * packed.nbytes)
    if file.readinto(memoryview(packed.numpy())) != packed.nbytes:
        raise OSError(f"short expert read from {part.shard}")
    return packed


def _write_experts(file: BinaryIO, handles: dict[str, BinaryIO], source: dict[str, _Tensor], key: str) -> None:
    blocks = source[f"{key}_blocks"]
    scales = source[f"{key}_scales"]
    for expert in range(blocks.shape[0]):
        decoded = convert_moe_packed_tensors(
            _read_expert(handles[blocks.shard], blocks, expert),
            _read_expert(handles[scales.shard], scales, expert),
            dtype=torch.bfloat16,
        )
        file.write(memoryview(decoded.view(torch.uint8).numpy()))
        del decoded


def _copy_tensor(file: BinaryIO, source: BinaryIO, tensor: _Tensor) -> None:
    source.seek(tensor.offset)
    remaining = tensor.nbytes
    while remaining:
        payload = source.read(min(remaining, 1 << 20))
        if not payload:
            raise OSError(f"short tensor read from {tensor.shard}")
        file.write(payload)
        remaining -= len(payload)


def _write_weights(
    directory: Path,
    plan: StateDictSplit,
    source: dict[str, _Tensor],
    output: dict[str, _Tensor],
    handles: dict[str, BinaryIO],
) -> None:
    for shard, keys in plan.filename_to_tensors.items():
        header = {"__metadata__": SAFETENSORS_METADATA}
        offset = 0
        for key in keys:
            tensor = output[key]
            header[key] = {
                "dtype": tensor.dtype,
                "shape": tensor.shape,
                "data_offsets": (offset, offset + tensor.nbytes),
            }
            offset += tensor.nbytes
        # Preplan offsets so the safetensors writer never needs an entire decoded weight bank or shard in RAM.
        encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
        encoded += b" " * (-len(encoded) % 8)
        with (directory / shard).open("wb") as file:
            file.write(len(encoded).to_bytes(8, "little"))
            file.write(encoded)
            for key in keys:
                tensor = output[key]
                if tensor.shard:
                    _copy_tensor(file, handles[tensor.shard], tensor)
                else:
                    _write_experts(file, handles, source, key)
    if plan.is_sharded:
        _write_json(
            directory / SAFETENSORS_INDEX_FILE, {"metadata": plan.metadata, "weight_map": plan.tensor_to_filename}
        )


def convert_snapshot(source: Path, output: Path, *, allow_other_revision: bool = False) -> None:
    """Publish a deterministic, standalone checkpoint; never replace a source or an existing output."""
    source = source.resolve(strict=True)
    revision = _require_source_revision(source, allow_other_revision)
    if output.exists() or output.is_symlink() or output.resolve().is_relative_to(source):
        raise ValueError("--out must be a new directory outside the source snapshot")
    if sys.byteorder != "little":
        raise ValueError("the BF16 converter requires a little-endian CPU")

    files = _files(source)
    if missing := (_REQUIRED_ASSETS | {CONFIG_NAME}) - files.keys():
        raise ValueError(f"snapshot is missing {', '.join(sorted(missing))}")
    config = _read_json(files[CONFIG_NAME])
    quantization = config.pop("quantization_config", None)
    if (
        config.get("model_type") != "gpt_oss"
        or not isinstance(quantization, dict)
        or quantization.get("quant_method") != "mxfp4"
    ):
        raise ValueError("the source config must describe native MXFP4 GPT-OSS")
    config.pop("torch_dtype", None)
    config["dtype"] = "bfloat16"

    with ExitStack() as stack:
        source_tensors, handles = _read_shards(files, stack)
        output_tensors = _plan_weights(source_tensors, config)
        plan = split_state_dict_into_shards_factory(
            output_tensors,
            get_storage_size=lambda tensor: tensor.nbytes,
            filename_pattern=SAFETENSORS_SHARD_PATTERN,
            max_shard_size=_MAX_SHARD_BYTES,
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        if plan.metadata["total_size"] > shutil.disk_usage(output.parent).free:
            raise OSError(f"{output.parent} lacks space for {plan.metadata['total_size']:,} bytes of BF16 weights")
        with TemporaryDirectory(prefix=".tread-bf16-", dir=output.parent) as temporary:
            staged = Path(temporary) / "model"
            staged.mkdir()
            source_hashes = {name: _sha256(path) for name, path in files.items()}
            _write_weights(staged, plan, source_tensors, output_tensors, handles)
            _write_json(staged / CONFIG_NAME, config)
            for name, path in files.items():
                if name in _SIDECARS or (name.startswith(f"{CHAT_TEMPLATE_DIR}/") and path.suffix == ".jinja"):
                    destination = staged / name
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(path, destination)
            _write_json(
                staged / _LINEAGE,
                {
                    "schema": _SCHEMA,
                    "source_repo": SOURCE_REPO,
                    "source_revision": revision,
                    "allow_other_revision": allow_other_revision,
                    "source_files": source_hashes,
                    "output_files": {name: _sha256(path) for name, path in _files(staged).items()},
                    "tensor_count": len(output_tensors),
                    "versions": {
                        name: version(name) for name in ("torch", "transformers", "safetensors", "huggingface-hub")
                    },
                    "converter_sha256": _sha256(Path(__file__)),
                },
            )
            staged.rename(output)


def verify_output(output: Path) -> None:
    """Refuse an off-pin conversion and missing, added, or altered files against the saved output hashes."""
    lineage = _read_json(output / _LINEAGE)
    expected = lineage.get("output_files")
    if lineage.get("schema") != _SCHEMA or not isinstance(expected, dict) or not expected:
        raise ValueError(f"invalid {_LINEAGE} output hash manifest")
    if lineage.get("source_revision") != SOURCE_REVISION or lineage.get("allow_other_revision") is not False:
        raise ValueError(
            f"{_LINEAGE} records revision {lineage.get('source_revision')}, not the pinned {SOURCE_REVISION}"
        )
    files = _files(output)
    del files[_LINEAGE]
    if files.keys() != expected.keys():
        raise ValueError(
            f"output files differ from lineage: missing {sorted(expected.keys() - files.keys())}, extra {sorted(files.keys() - expected.keys())}"
        )
    for name, path in files.items():
        if _sha256(path) != expected[name]:
            raise ValueError(f"{name}: SHA-256 mismatch against {_LINEAGE}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--source", type=Path, help="Staged official Hub-cache snapshot directory")
    mode.add_argument("--verify", type=Path, help="Existing BF16 output directory to re-hash against its lineage")
    parser.add_argument("--out", type=Path, help="New output directory (conversion only)")
    parser.add_argument("--allow-other-revision", action="store_true", help="Record a noncanonical revision override")
    args = parser.parse_args(argv)
    try:
        if args.verify is not None:
            if args.out is not None or args.allow_other_revision:
                parser.error("--verify cannot be combined with conversion options")
            verify_output(args.verify)
            print(f"Verified {args.verify}")
        else:
            if args.out is None:
                parser.error("--source requires --out")
            convert_snapshot(args.source, args.out, allow_other_revision=args.allow_other_revision)
            print(f"Converted to BF16: {args.out}")
    except (OSError, RuntimeError, SafetensorError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
