"""Check a short SFT fit and its folded export, then grade the served export on one golden episode."""

import argparse
import asyncio
import gc
import math
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

import httpx
import torch
import yaml
from huggingface_hub import is_offline_mode, snapshot_download
from openai import APIError, AsyncOpenAI
from peft import get_peft_model
from safetensors import safe_open

from halo.checkpoint.adapters import is_expert_lora_key, read_adapter_config, resume_adapter_dir
from halo.checkpoint.format import ADAPTER_SAFETENSORS_FILE, TRAINER_STATE_FILE
from halo.checkpoint.parallel.adapters import restore_adapters
from halo.checkpoint.reading import StreamingCheckpointReader
from halo.configs.grpo_environmental import AsyncRolloutConfig
from halo.configs.script_arguments import ModelArguments
from halo.distributed.parallelism_config import ParallelismConfig
from halo.environments.rollouts.eval_runner import run_episode, serialize_trajectory
from halo.inference.endpoints import resolve_local_server_api_key
from halo.model_loading.parallel.loader import load_distributed_model
from halo.model_loading.parallel.peft_setup import build_peft_config, split_expert_lora_targets
from halo.models.attention.gpt_oss_sinks import neutralized_sink_floor
from scripts.tread.eval_matrix import BASE_REVISIONS, HARMONY_CALL_TOKEN_ID, ROOT, build_eval_contract, eval_env_kwargs
from scripts.tread.export_checkpoint import (
    BASE_SNAPSHOT_IGNORE,
    RECEIPT,
    load_tokenizer,
    resolve_warm_start,
    validate_checkpoint,
    verify_tokenizer,
)
from scripts.tread.serve_parity import local_base_url
from tread_quant.budgets import TRACK_FAMILIES
from tread_quant.evalsum import episode_end_reason
from tread_quant.gate_policy import file_sha256, read_object, tree_sha256, write_receipt
from tread_quant.halo_env import ITEM_ID_FIELD, VERDICT_KEY, TreadQuantEnvironment
from tread_quant.items import CLEAN_TWIN, DEV
from tread_quant.oracle_provenance import oracle_digest
from tread_quant.store import build_item, write_jsonl
from tread_quant.traces import TRACKS

_PROMPT = "Only use observations available at the decision close to rank today's assets."
_ATOL, _RTOL = 0.125, 0.015625
LOGITS_BLOCK = "folded export does not reproduce the learned policy on the fixed prompt"


def finite_steps(state, steps):
    if steps < 1 or state.get("global_step") != steps:
        raise ValueError("checkpoint global_step does not equal the requested positive smoke step count")
    history = [r for r in state["log_history"] if "loss" in r]
    if [r.get("step") for r in history] != list(range(1, steps + 1)):
        raise ValueError("expected one training loss per optimizer step; use logging_steps=1")
    for row in history:
        if row.get("nonfinite_steps_skipped", 0) or not all(
            isinstance(row[k], (int, float)) and math.isfinite(row[k]) for k in ("loss", "grad_norm") if k in row
        ):
            raise ValueError(f"nonfinite training window or skipped optimizer update at step {row['step']}")
    return {"count": steps, "first_loss": history[0]["loss"], "last_loss": history[-1]["loss"]}


def compare_logits(base, adapted, folded):
    if not (base.shape == adapted.shape == folded.shape and base.numel()):
        raise ValueError("logit tensors do not share a nonempty shape")
    if not all(torch.isfinite(t).all().item() for t in (base, adapted, folded)):
        raise ValueError("nonfinite logits from base, adapter or folded export")
    delta = (adapted - base).abs()
    error = (adapted - folded).abs()
    return {
        "atol": _ATOL,
        "rtol": _RTOL,
        "shape": list(folded.shape),
        "max_abs_error": error.max().item(),
        "mean_abs_error": error.mean().item(),
        "base_to_adapter_max_abs": delta.max().item(),
        "base_to_adapter_mean_abs": delta.mean().item(),
        "pass": error.mean().item() < delta.mean().item() and torch.allclose(adapted, folded, atol=_ATOL, rtol=_RTOL),
    }


def _frozen_base(base, export, target_modules, hero):
    def changes(key):
        module, _, leaf = key.rpartition(".")
        if leaf == "weight":
            return module.rsplit(".", 1)[-1] in target_modules
        return ".experts." in key and leaf.removesuffix("_blocks").removesuffix("_scales") in target_modules

    with StreamingCheckpointReader(str(base), None) as original, StreamingCheckpointReader(str(export), None) as saved:
        frozen = {k for k in original.available if not changes(k)}
        if not frozen or frozen != {k for k in saved.available if not changes(k)}:
            raise ValueError("frozen parameter keys differ between the base and export")
        for key in saved.available:
            if saved.safetensors_dtype(key) not in {"BF16", "I64", "I32", "BOOL"}:
                raise ValueError(f"{key}: expected standalone BF16 weights")
        sinks = 0
        for key in sorted(frozen):
            a, b = original.get(key), saved.get(key)
            if a.dtype != b.dtype or not torch.equal(a, b):
                raise ValueError(f"frozen base tensor changed: {key}")
            if key.endswith(".sinks"):
                if not torch.isfinite(b).all() or not (b > neutralized_sink_floor(b)).all():
                    raise ValueError(f"nonfinite or neutralized attention sink at {key}")
                sinks += 1
        if hero and sinks != read_object(export / "config.json")["num_hidden_layers"]:
            raise ValueError("not all GPT-OSS layers carry their original live sinks")
    return {"tensors_compared": len(frozen), "live_sink_tensors": sinks}


def _adapter_updates(directory, hero):
    counts = {"linear": 0, "grouped_expert": 0}
    with safe_open(directory / ADAPTER_SAFETENSORS_FILE, framework="pt", device="cpu") as reader:
        for key in reader.keys():  # noqa: SIM118 - safetensors readers are not iterable
            tensor = reader.get_tensor(key)
            if not torch.isfinite(tensor).all():
                raise ValueError(f"nonfinite adapter parameter: {key}")
            # Both adapter types initialize B to zero, while A is already nonzero before a single step.
            if key.endswith((".lora_B.weight", ".lora_B")) and torch.count_nonzero(tensor):
                counts["grouped_expert" if is_expert_lora_key(key) else "linear"] += 1
    if not counts["linear"] or hero != bool(counts["grouped_expert"]):
        raise ValueError(f"missing or unexpected learned LoRA B updates: {counts}")
    return counts


@torch.inference_mode()
def _logits(model, ids):
    model.eval()
    return model(input_ids=ids, use_cache=False).logits.float().cpu()


def _export_hashes(directory):
    return {str(p.relative_to(directory)): file_sha256(p) for p in sorted(directory.rglob("*")) if p.is_file()}


def _fit_checks(args, receipt):
    if not is_offline_mode():
        raise ValueError("set HF_HUB_OFFLINE=1 and stage the pinned base before the smoke")
    track, spec = args.track, TRACKS[args.track]
    checkpoint = (args.run / f"checkpoint-{args.steps}").resolve(strict=True)
    export = args.export.resolve(strict=True)
    receipt.update(
        checkpoint=str(checkpoint),
        export=str(export),
        steps=finite_steps(read_object(checkpoint / TRAINER_STATE_FILE), args.steps),
    )
    revision = BASE_REVISIONS[spec.model]
    origin = read_object(export / RECEIPT)
    if (origin.get("track"), origin.get("base_model"), origin.get("base_revision")) != (track, spec.model, revision):
        raise ValueError("standalone export does not have the pinned track and base revision")
    directory = Path(resume_adapter_dir(str(checkpoint)) or checkpoint)
    adapter = read_adapter_config(str(directory))
    if args.base is None:
        if "warm_start" in origin or (adapter.get("base_model_name_or_path"), adapter.get("revision")) != (
            spec.model,
            revision,
        ):
            raise ValueError("the smoke adapter does not name the SFT recipe's original pinned base")
        base = Path(
            snapshot_download(
                spec.model, revision=revision, local_files_only=True, ignore_patterns=BASE_SNAPSHOT_IGNORE
            )
        )
    else:
        # A warm-start lineage must agree three ways: the adapter's recorded base, the base's own receipt and the
        # export's recorded path and content digest.
        base = resolve_warm_start(str(args.base), adapter, track, spec, revision)
        if origin.get("warm_start") != {"path": str(base), "tree_sha256": tree_sha256(base)}:
            raise ValueError("the export does not record --base's path and content as its warm start")
        receipt["warm_start"] = origin["warm_start"]
    validate_checkpoint(export, spec, standalone=True)
    tokenizer = load_tokenizer(export)
    verify_tokenizer(tokenizer, load_tokenizer(base), spec)
    recipe = yaml.safe_load((ROOT / "tread_quant/configs" / spec.sft_recipe).read_bytes())
    targets = recipe["lora_target_modules"]
    hero = track == "ft-gpt-oss"
    receipt.update(
        base_model=spec.model,
        base_revision=revision,
        adapter_sha256=file_sha256(directory / ADAPTER_SAFETENSORS_FILE),
        updated_b_matrices=_adapter_updates(directory, hero),
        frozen_base=_frozen_base(base, export, set(targets), hero),
    )
    options = ModelArguments(
        model_name_or_path=str(base),
        use_peft=True,
        lora_r=recipe["lora_r"],
        lora_alpha=recipe["lora_alpha"],
        lora_target_modules=list(targets),
        trust_remote_code=False,
    )
    pc = ParallelismConfig(expert_lora=split_expert_lora_targets(options))
    load = {"dtype": torch.bfloat16, "attn_implementation": "eager", "trust_remote_code": False, "reset_sinks": False}
    model, _ = load_distributed_model(str(base), pc, **load)
    model = get_peft_model(model, build_peft_config(model, options))
    ids = tokenizer(_PROMPT, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
    initial = _logits(model, ids)
    if not restore_adapters(str(directory), model, is_cp_mode=False):
        raise ValueError("Halo failed to restore the fitted adapters")
    adapted = _logits(model, ids)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    folded, _ = load_distributed_model(str(export), ParallelismConfig(), **load)
    receipt["standalone_reload"] = True
    receipt["export_files_sha256"] = _export_hashes(export)
    receipt["logits"] = {
        "prompt": _PROMPT,
        "prompt_ids": ids.tolist()[0],
        **compare_logits(initial, adapted, _logits(folded, ids)),
    }
    if not receipt["logits"]["pass"]:
        raise ValueError(LOGITS_BLOCK)


def _server_url(value, sandbox):
    if sandbox == "bubblewrap":
        return local_base_url(value)
    url = urlsplit(value)
    if (
        url.scheme != "https"
        or not (url.hostname or "").endswith(".modal.host")
        or url.username is not None
        or url.password is not None
        or url.path.rstrip("/") != "/v1"
        or url.query
        or url.fragment
    ):
        raise ValueError("--base-url must be a credential-free https Modal tunnel /v1 endpoint")
    return value.rstrip("/")


def fold_accepted(weights, accepted, weights_sha256):
    """Whether a logits-only block is overridden by an independent exact-fold check of the same export.

    The logit allclose compares bf16 forwards: sub-ULP LoRA updates round away in the folded weights, so a short
    fit can miss it on numerics alone. An owner-recorded check that every touched tensor equals the ideal bf16
    fold (and every other tensor is unchanged) then stands in for it.
    """
    return (
        accepted is not None
        and weights["verdict"] == "block"
        and weights.get("error") == f"ValueError: {LOGITS_BLOCK}"
        and weights.get("standalone_reload") is True
        and accepted.get("verdict") == "pass"
        and bool(accepted.get("decision"))
        and accepted.get("weights_sha256") == weights_sha256
        and accepted.get("adapter_sha256") == weights["adapter_sha256"]
        and accepted.get("export_files_sha256") == weights.get("export_files_sha256")
    )


def served_export(cards, export):
    """The served model ID whose ID and root both resolve to the hashed export directory.

    The server names the path it was given (e.g. a volume mount path), which may reach the export through a symlink;
    the receipt records the resolved directory. Requests must use the ID the server advertises.
    """
    for card in cards:
        root = getattr(card, "root", None)
        if root and Path(card.id).resolve() == export and Path(root).resolve() == export:
            return card.id
    raise ValueError("vLLM /models must identify the exact tested export as both model ID and root")


async def _golden(weights, base_url, trajectory_path, sandbox, accepted=False):
    if weights["verdict"] != "pass" and not accepted:
        raise ValueError("golden requires a passing weights receipt or an accepted exact fold")
    export = Path(weights["export"]).resolve(strict=True)
    if trajectory_path.is_relative_to(export):
        raise ValueError("keep receipts and golden trajectories outside the tested export")
    if weights["export_files_sha256"] != _export_hashes(export):
        raise ValueError("the weights-tested export has changed")
    family = TRACK_FAMILIES[weights["track"]]
    item = build_item("return-algebra", DEV, 0, CLEAN_TWIN, salt="fit-export-smoke/1")
    config = AsyncRolloutConfig(**build_eval_contract(family))
    base_rollout = config.get_rollout_config(in_process_group=False)
    body = {"seed": 0}
    if family == "gpt-oss":
        body["stop_token_ids"] = [HARMONY_CALL_TOKEN_ID]
    async with AsyncOpenAI(
        base_url=_server_url(base_url, sandbox),
        api_key=resolve_local_server_api_key(),
        max_retries=0,
        http_client=httpx.AsyncClient(trust_env=False, follow_redirects=False),
    ) as client:
        models = await client.models.list()
        served = served_export(models.data, export)
        rollout = replace(base_rollout, model_name=served, max_retries=0)
        with TemporaryDirectory() as directory:
            manifest = Path(directory) / "golden.manifest.jsonl"
            write_jsonl(manifest, [item.record()])
            options = eval_env_kwargs(family, manifest, sandbox)
            options.setdefault("grader_backend", "bwrap")
            with closing(TreadQuantEnvironment(**options)) as env:
                trajectory = await run_episode(
                    env, item.prompt, {ITEM_ID_FIELD: item.item_id}, client, rollout=rollout, extra_body=body
                )
                row = {"type": "episode", "id": item.item_id, "sample_index": 0, **serialize_trajectory(trajectory)}
                meta = {
                    "type": "meta",
                    "env_type": "tread_quant",
                    "model": str(export),
                    "split": DEV,
                    "num_samples": 1,
                    "max_turns": env.max_turns,
                }
    write_jsonl(trajectory_path, [meta, row], exclusive=True)
    reason = episode_end_reason(row, meta["max_turns"])
    verdict = row["info"].get(VERDICT_KEY) or {}
    return {
        "item_id": item.item_id,
        "input_sha256": item.public_digest(),
        "oracle_sha256": oracle_digest(),
        "trajectory": str(trajectory_path),
        "trajectory_sha256": file_sha256(trajectory_path),
        "end_reason": reason,
        "solution_sha256": verdict.get("solution"),
        "probes": verdict.get("probes"),
        "reward": verdict.get("reward"),
        "pass": reason == "final_answer" and bool(verdict.get("probes")) and verdict.get("reward") == 1,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    weights = commands.add_parser("weights", help="validate the short fit and reload the standalone export on GPU")
    weights.add_argument("--track", choices=TRACKS, required=True, help="competition track of the short fit")
    weights.add_argument("--run", type=Path, required=True, help="short SFT output root containing checkpoint-N")
    weights.add_argument("--steps", type=int, default=20, help="optimizer steps the short fit must record")
    weights.add_argument("--export", type=Path, required=True, help="standalone exported model directory")
    weights.add_argument(
        "--base", type=Path, help="absolute local warm start the short fit trained on and was folded onto"
    )
    golden = commands.add_parser("golden", help="grade the same export after its local server takes over the GPU")
    golden.add_argument("--weights", type=Path, required=True, help="passing weights receipt")
    golden.add_argument("--base-url", required=True, help="vLLM /v1 URL, with the export as its served name")
    golden.add_argument(
        "--sandbox",
        choices=("bubblewrap", "modal"),
        default="bubblewrap",
        help="bubblewrap: loopback server and in-container jail; modal: https modal.host tunnel and Modal sandboxes",
    )
    golden.add_argument(
        "--fold-accept",
        type=Path,
        help="tread-fold-accept/1 receipt: an owner-recorded exact-fold check that overrides a logits-only block",
    )
    for sub in (weights, golden):
        sub.add_argument("--out", type=Path, required=True, help="new JSON receipt outside the checkout")
    args = parser.parse_args(argv)
    trajectory = args.out.resolve().with_suffix(".golden.jsonl")
    if (
        args.out.exists()
        or args.out.resolve().is_relative_to(ROOT)
        or (args.command == "golden" and trajectory.exists())
    ):
        parser.error("choose new scratch paths for the receipt and adjacent golden trajectory")
    receipt = {
        "schema": "tread-fit-weights/1" if args.command == "weights" else "tread-fit-export-smoke/1",
        "verdict": "block",
    }
    try:
        if args.command == "weights":
            receipt["track"] = args.track
            if args.out.resolve().is_relative_to(args.export.resolve()):
                parser.error("keep the weights receipt outside the immutable export")
            _fit_checks(args, receipt)
            receipt["verdict"] = "pass"
        else:
            measured = read_object(args.weights, "tread-fit-weights/1")
            if args.out.resolve().is_relative_to(Path(measured["export"]).resolve()):
                parser.error("keep the golden receipt outside the immutable export")
            receipt.update(
                track=measured["track"],
                export=measured["export"],
                weights=str(args.weights.resolve()),
                weights_sha256=file_sha256(args.weights),
            )
            accepted = None
            if args.fold_accept is not None:
                accepted = read_object(args.fold_accept, "tread-fold-accept/1")
                receipt.update(
                    fold_accept=str(args.fold_accept.resolve()), fold_accept_sha256=file_sha256(args.fold_accept)
                )
                if not fold_accepted(measured, accepted, receipt["weights_sha256"]):
                    raise ValueError("the fold acceptance does not cover this logits-only weights block")
            receipt["golden"] = asyncio.run(
                _golden(measured, args.base_url, trajectory, args.sandbox, accepted is not None)
            )
            if receipt["golden"]["pass"]:
                receipt["verdict"] = "pass"
    except (OSError, KeyError, ValueError, RuntimeError, APIError, httpx.HTTPError) as exc:
        receipt["error"] = f"{type(exc).__name__}: {exc}"
    write_receipt(args.out, receipt)
    return 0 if receipt["verdict"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
