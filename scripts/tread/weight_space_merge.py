"""Stage BF16 base-delta blends, verify both endpoints, and record dev-only selection."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from transformers import AutoConfig

from halo.checkpoint.reading import iter_checkpoint_shard_entries, resolve_checkpoint_weights
from halo.checkpoint.tools.model_merge import merge_models
from tread_quant.gate_policy import (
    DECISION_SCHEMA,
    EXIT_CODE,
    candidate_retention,
    file_sha256,
    load_policy,
    read_object,
    write_receipt,
)

SCHEMA = "tread-weight-space-merge/1"
TRACK_FOR_MODEL = {"gpt_oss": "ft-gpt-oss", "qwen3": "ft-hf"}
CONFIG_PROVENANCE = {"_name_or_path", "transformers_version", "dtype", "torch_dtype", "use_cache", "pad_token_id"}
TOKENIZER_ASSETS = ("tokenizer", "vocab", "merges", "special_tokens", "added_tokens", "chat_template")


def _same_path(recorded: str | None, path: Path) -> bool:
    """A recorded model name and a launch path may reach one checkpoint through different mounts (symlinks)."""
    return recorded is not None and Path(recorded).resolve() == path.resolve()


def _files_sha256(path: Path) -> dict[str, str]:
    return {str(p.relative_to(path)): file_sha256(p) for p in sorted(path.rglob("*")) if p.is_file()}


def _architecture(path: Path) -> dict:
    raw = read_object(path / "config.json")
    if raw.get("quantization_config") is not None or (path / "adapter_config.json").exists():
        raise ValueError(f"{path}: use a standalone BF16 checkpoint, not quantized weights or an adapter")
    if raw.get("model_type") not in TRACK_FOR_MODEL:
        raise ValueError(f"{path}: expected a gpt_oss or qwen3 checkpoint")
    config = AutoConfig.from_pretrained(path, local_files_only=True, trust_remote_code=False).to_dict()
    return {key: value for key, value in config.items() if key not in CONFIG_PROVENANCE}


def _inspect(path: Path) -> tuple[dict, dict[str, str]]:
    layout = resolve_checkpoint_weights(str(path)).require_safetensors("BF16 model weights")
    if not layout.shard_files or any(Path(name).name != name for name in layout.shard_files):
        raise ValueError(f"{path}: weights must be shards directly in the checkpoint")
    headers, locations = {}, {}
    for shard, reader, key in iter_checkpoint_shard_entries(str(path)):
        header = reader.get_slice(key)
        dtype = header.get_dtype()
        if key in headers or dtype not in {"BF16", "I64", "I32", "BOOL"}:
            raise ValueError(f"{path}: duplicate or non-BF16 tensor {key} ({dtype})")
        headers[key] = tuple(header.get_shape()), dtype
        locations[key] = shard
    if not headers or {key: Path(shard).name for key, shard in locations.items()} != layout.weight_map:
        raise ValueError(f"{path}: safetensors index differs from the actual tensors")
    return headers, locations


def _verify_gpt_oss(config: dict, headers: dict) -> None:
    experts, hidden, width = (config[key] for key in ("num_local_experts", "hidden_size", "intermediate_size"))
    for layer in range(config["num_hidden_layers"]):
        for name, shape in {
            "self_attn.sinks": (config["num_attention_heads"],),
            "mlp.experts.gate_up_proj": (experts, hidden, 2 * width),
            "mlp.experts.gate_up_proj_bias": (experts, 2 * width),
            "mlp.experts.down_proj": (experts, width, hidden),
            "mlp.experts.down_proj_bias": (experts, hidden),
        }.items():
            key = f"model.layers.{layer}.{name}"
            if headers.get(key) != (shape, "BF16"):
                raise ValueError(f"gpt-oss expert layout or live attention sinks differ at {key}")


def _verify_endpoint(output: Path, source: dict[str, str]) -> None:
    handles = {}
    for _, reader, key in iter_checkpoint_shard_entries(str(output)):
        shard = source[key]
        if shard not in handles:
            handles[shard] = safe_open(shard, framework="pt", device="cpu")
        if not torch.equal(reader.get_tensor(key), handles[shard].get_tensor(key)):
            raise ValueError(f"{output}: alpha endpoint does not reproduce source tensor {key}")


def materialize(
    base: Path,
    candidate: Path,
    out: Path,
    *,
    source_stage: str = "warm-start",
    retention: Path | None = None,
    note: str | None = None,
) -> dict:
    """Hash local inputs, run Halo's linear merge, and publish verified blends atomically."""
    published_out = Path(os.path.abspath(out))  # blends are named as served (a mount path), not as the mount resolves
    base, candidate, out = (p.resolve() for p in (base, candidate, out))
    if base == candidate or out.exists() or any(out.is_relative_to(p) for p in (base, candidate)):
        raise ValueError("use distinct base and candidate checkpoints and a new output outside both")
    policy, policy_sha = load_policy()
    config = _architecture(base)
    if config != _architecture(candidate):
        raise ValueError("base and candidate model architectures or tie settings differ")
    headers, base_locations = _inspect(base)
    other_headers, candidate_locations = _inspect(candidate)
    if headers != other_headers:
        raise ValueError("base and candidate tensor keys, shapes or dtypes differ")
    if config["model_type"] == "gpt_oss":
        _verify_gpt_oss(config, headers)
    base_hashes, candidate_hashes = _files_sha256(base), _files_sha256(candidate)
    tokenizer_hashes = {k: v for k, v in candidate_hashes.items() if k.startswith(TOKENIZER_ASSETS)}
    if "tokenizer.json" not in tokenizer_hashes or not (base / "tokenizer.json").is_file():
        raise ValueError("both checkpoints must carry the frozen fast tokenizer")
    if read_object(base / "tokenizer.json") != read_object(candidate / "tokenizer.json"):
        raise ValueError("base and candidate tokenization rules differ")
    report = {
        "schema": SCHEMA,
        "track": TRACK_FOR_MODEL[config["model_type"]],
        "preregistration_sha256": policy_sha,
        "source_stage": source_stage,
        "retention_trigger": {"path": str(retention.resolve()), "sha256": file_sha256(retention)}
        if retention
        else None,
        "note": note,
        "base": {"path": str(base), "files_sha256": base_hashes},
        "candidate": {"path": str(candidate), "files_sha256": candidate_hashes},
        "endpoints": [],
        "blends": [],
        "selected_alpha": None,
        "verdict": "hold",
        "reason": "awaiting dev screens and confirmation; no blend is released",
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".tread-blends-") as staging:
        root = Path(staging)
        published = root / "publish"
        published.mkdir()
        for alpha in (*policy["merge"]["alphas"], 0.0, 1.0):
            name = f"alpha-{alpha:g}"
            endpoint = alpha in (0, 1)
            dest = (root if endpoint else published) / name
            # Same API as Halo's `merge_models.py --method linear --models base:(1-alpha) candidate:alpha`.
            specs = [f"{base}:{1 - alpha:.2f}", f"{candidate}:{alpha:.2f}"]
            if endpoint:
                dest = root / "endpoint"
            merge_models(
                specs,
                str(dest),
                method="linear",
                dtype="bfloat16",
                tokenizer_source=str(candidate),
                trust_remote_code=False,
                verbose=False,
            )
            if _inspect(dest)[0] != headers or _architecture(dest) != config:
                raise ValueError(f"alpha {alpha}: merged checkpoint changed tensor or model layout")
            hashes = _files_sha256(dest)
            if {k: hashes.get(k) for k in tokenizer_hashes} != tokenizer_hashes:
                raise ValueError(f"alpha {alpha}: merged checkpoint changed the tokenizer assets")
            entry = {"alpha": alpha, "models": specs, "files_sha256": hashes}
            if endpoint:
                _verify_endpoint(dest, candidate_locations if alpha == 1 else base_locations)
                report["endpoints"].append(entry)
                # Only the checked hashes are needed in addition to the original endpoints.
                for file in dest.iterdir():
                    if file.is_file():
                        file.unlink()
                dest.rmdir()
            else:
                report["blends"].append({**entry, "path": str(published_out / name)})
        write_receipt(published / "run.json", report)
        published.rename(out)
    return report


def select_alpha(ledger: Path, screens: list[Path], confirmation: Path | None) -> dict:
    policy, policy_sha = load_policy()
    report = read_object(ledger, SCHEMA)
    if [b["alpha"] for b in report["blends"]] != policy["merge"]["alphas"] or report[
        "preregistration_sha256"
    ] != policy_sha:
        raise ValueError("merge ledger does not match the frozen alpha order and preregistration")
    if "confirmation" in report or report["selected_alpha"] is not None:
        raise ValueError("run already used its once-only confirmation; do not reselect")
    if not 1 <= len(screens) <= len(report["blends"]):
        raise ValueError("provide the available screens starting with the largest alpha")

    def check_metrics(path: Path, blend: dict, pairs: int) -> dict:
        receipt = read_object(path, DECISION_SCHEMA)
        metrics = receipt["metrics"]
        if (receipt["gate"], receipt["track"], receipt["preregistration_sha256"]) != (
            "merge-screen",
            report["track"],
            policy_sha,
        ) or (metrics["candidate"], metrics["pairs"]) != (blend["path"], pairs):
            raise ValueError(f"{path}: wrong dev panel or checkpoint for selected alpha {blend['alpha']}")
        return receipt

    screen_records = []
    selected, selected_screen = None, None
    screen_manifest = None
    for path, blend in zip(screens, report["blends"], strict=False):
        decision = check_metrics(path, blend, policy["merge"]["screen_pairs"])
        manifest = decision["metrics"]["manifest_sha256"]
        if screen_manifest is not None and manifest != screen_manifest:
            raise ValueError("all alpha screens must use the same prelocked dev panel")
        screen_manifest = manifest
        verdict = decision["verdict"]
        if verdict not in EXIT_CODE:
            raise ValueError(f"{path}: unknown screening verdict")
        screen_records.append(
            {"alpha": blend["alpha"], "path": str(path.resolve()), "sha256": file_sha256(path), "verdict": verdict}
        )
        if verdict == "pass":
            selected, selected_screen = blend, decision
            break
        if verdict == "hold":
            break
    report["screens"] = screen_records
    if confirmation is not None:
        if selected is None:
            raise ValueError("there is no selected alpha to confirm")
        decision = check_metrics(confirmation, selected, policy["merge"]["confirmation_pairs"])
        if decision["metrics"]["screen_manifest_sha256"] != selected_screen["metrics"]["manifest_sha256"]:
            raise ValueError("confirmation must be disjoint from and bound to the selected alpha's screen")
        if (
            report["source_stage"] == "reinforcement"
            and decision["verdict"] == "pass"
            and decision["metrics"].get("reinforcement_promotion_verified") is not True
        ):
            raise ValueError("a repaired reinforcement checkpoint still needs its own passing promotion receipt")
        if _files_sha256(Path(selected["path"])) != selected["files_sha256"]:
            raise ValueError("selected blend differs from the materialized checkpoint")
        report["confirmation"] = {
            "path": str(confirmation.resolve()),
            "sha256": file_sha256(confirmation),
            "verdict": decision["verdict"],
        }
        verdict = decision["verdict"]
        if verdict == "pass":
            report.update(
                selected_alpha=selected["alpha"], verdict=verdict, reason="largest dev-qualified alpha confirmed"
            )
        else:
            report.update(
                verdict=verdict, reason="selected alpha did not confirm; do not select from confirmation feedback"
            )
    elif len(screen_records) == len(report["blends"]) and all(s["verdict"] == "block" for s in screen_records):
        report.update(verdict="block", reason="no preregistered alpha passed its dev screen")
    write_receipt(ledger, report)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    merge = commands.add_parser("materialize", help="stage verified base-delta blends after a dev retention breach")
    for name, text in (
        ("base", "same-precision base checkpoint directory"),
        ("candidate", "fine-tuned candidate checkpoint directory"),
        ("out", "new output directory outside both checkpoints"),
        ("retention", "dev tread-general-summary/1 receipt showing the numeric breach"),
    ):
        merge.add_argument(f"--{name}", type=Path, required=True, help=text)
    merge.add_argument(
        "--approved-retention-caps", action="store_true", required=True, help="confirm the retention caps are approved"
    )
    merge.add_argument(
        "--source-stage",
        required=True,
        choices=("warm-start", "reinforcement"),
        help="stage that produced the candidate",
    )
    merge.add_argument("--note", help="free-text provenance of the retention trigger, recorded in the ledger")
    select = commands.add_parser("select", help="record the dev-only alpha selection")
    select.add_argument("--run", type=Path, required=True, help="merge ledger written by materialize")
    select.add_argument("--screens", type=Path, nargs="+", required=True, help="dev screen receipts in alpha order")
    select.add_argument("--confirmation", type=Path, help="optional dev confirmation receipt")
    args = parser.parse_args(argv)
    try:
        if args.command == "materialize":
            policy, _ = load_policy()
            retention = read_object(args.retention, "tread-general-summary/1")
            caps = retention["caps"]
            models = {a["name"]: a["model"] for a in retention["arms"]}
            if (
                retention["set"] != "dev"
                or candidate_retention(args.retention, retention)[1:] != (0, "block")
                or not caps["breached"]
                or any(caps.get(k) != v for k, v in policy["retention"].items())
                or not _same_path(models.get("candidate"), args.candidate)
                or not _same_path(models.get("baseline"), args.base)
            ):
                raise ValueError("merge requires a measured numeric dev retention breach for these exact checkpoints")
            materialize(
                args.base,
                args.candidate,
                args.out,
                source_stage=args.source_stage,
                retention=args.retention,
                note=args.note,
            )
            return 0
        return EXIT_CODE[select_alpha(args.run, args.screens, args.confirmation)["verdict"]]
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
