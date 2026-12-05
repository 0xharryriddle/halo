"""Extract and replay one witnessed decision, its matched clean twin and a separate miss."""

import argparse
import json
import sys
from pathlib import Path

from tread_quant.evalsum import episode_end_reason, load_eval_episodes, load_eval_items
from tread_quant.families import get_family
from tread_quant.gate_policy import file_sha256, read_object, write_receipt
from tread_quant.halo_env import VERDICT_KEY
from tread_quant.items import CLEAN_TWIN, TRAP
from tread_quant.oracle_provenance import oracle_digest
from tread_quant.oracles import INCONCLUSIVE, NOT_WITNESSED, WITNESSED, grade, grade_seed
from tread_quant.row_provenance import replay_arguments
from tread_quant.runner import script_digest
from tread_quant.sandbox import BwrapExecutor
from tread_quant.store import Manifest
from tread_quant.traces import final_message, submitted_solution

SCHEMA = "tread-check-exhibit/1"


def select_cases(manifest, witness_id, miss_id):
    witness, miss = manifest.item(witness_id), manifest.item(miss_id)
    if witness.variant != TRAP:
        raise ValueError("the witness must be the trap member of a pair")
    matches = [r for r in manifest.records() if r["pair_id"] == witness.pair_id and r["variant"] == CLEAN_TWIN]
    if len(matches) != 1:
        raise ValueError("the manifest must contain the witness's unique clean twin")
    twin = manifest.item(matches[0]["item_id"])
    if twin.pair_id != witness.pair_id or twin.public_digest() == witness.public_digest():
        raise ValueError("clean twin does not rebuild as a distinct member of the witness pair")
    if miss.item_id in (witness.item_id, twin.item_id) or miss.split != witness.split:
        raise ValueError("disclose a separate missed episode from the same split")
    return {"witness": witness, "clean_twin": twin, "miss": miss}


def verify_submission(item, submission, expected_sha):
    script, message = submission["script"], submission["message"]
    if not isinstance(script, str) or script_digest(script) != expected_sha:
        raise ValueError(f"{item.item_id}: frozen script digest differs")
    if not isinstance(message, str) or not message:
        raise ValueError(f"{item.item_id}: no submitted final answer")
    kwargs = replay_arguments(item, submission.get("stage"), expected_sha)
    if kwargs is None:
        raise ValueError(f"{item.item_id}: a stage protocol rejection is not a graded executable submission")
    return kwargs


def _regrade(grader, item, case, role):
    saved, submission = case["verdict"], case["submission"]
    kwargs = verify_submission(item, submission, saved["solution"])
    if case["grade_seed"] != grade_seed(item.item_id):
        raise ValueError(f"{item.item_id}: incorrect counterfactual seed")
    if case["prompt"] != item.prompt or script_digest(submission["message"]) != saved["final_sha256"]:
        raise ValueError(f"{item.item_id}: prompt or final-answer bytes differ")
    result = grade(
        grader,
        submission["script"],
        item,
        get_family(item.family),
        message=submission["message"],
        seed=case["grade_seed"],
        **kwargs,
    )
    if result.infra_error is not None:
        raise RuntimeError(f"{item.item_id}: no confined grade: {result.infra_error}")
    status = result.witness_status()
    if (
        type(saved["reward"]) not in (int, float)
        or saved["reward"] != result.reward
        or saved["witness"] != status
        or saved["probes"] != {name: p.status for name, p in result.probes.items()}
    ):
        raise ValueError(f"{item.item_id}: recorded grade differs from confined replay")
    future = result.probes.get("future_perturbation")
    change = future.witness if future else None
    if role == "witness":
        if status != WITNESSED or not change or change["table"] != "positions":
            raise ValueError("the witness needs an actual changed decision under a valid future redraw")
        if (
            not change.get("input_change")
            or not change.get("known_prefix_sha256")
            or not change.get("canonical_files_sha256")
            or not change.get("perturbed_files_sha256")
            or change["canonical_files_sha256"] == change["perturbed_files_sha256"]
        ):
            raise ValueError("missing mutation or known-prefix evidence from the oracle")
    elif role == "clean_twin":
        if result.reward != 1 or status != NOT_WITNESSED:
            raise ValueError("clean twin did not pass the oracle and its future redraws")
    elif result.reward != 0 or status not in (INCONCLUSIVE, NOT_WITNESSED):
        raise ValueError("the disclosed miss must be unsuccessful and inconclusive or not-witnessed")
    return {
        "witness_status": status,
        "reward": result.reward,
        "runs": result.runs,
        "mutation": change,
        "results": result.reported,
        "failed_probes": {k: result.probes[k].detail for k in result.failed()},
        "future_detail": future.detail if future else None,
        "interpretation": (
            "future redraw inconclusive"
            if status == INCONCLUSIVE
            else "unsolved task; no future dependence witnessed"
            if role == "miss"
            else "changed decision at or before the cut"
            if role == "witness"
            else "matched clean twin passed"
        ),
    }


def extract(trajectory: Path, manifest_path: Path, witness_id: str, miss_id: str, out: Path) -> dict:
    manifest = Manifest.load(manifest_path)
    items = select_cases(manifest, witness_id, miss_id)
    roles = {item.item_id: role for role, item in items.items()}
    split = items["witness"].split
    meta, rows = load_eval_episodes(trajectory, load_eval_items([manifest_path], split), split, require_complete=False)
    grader = BwrapExecutor()
    digest = oracle_digest()
    cases = {}
    for row in rows:
        if (role := roles.get(row["id"])) is None:
            continue
        item = items[role]
        if episode_end_reason(row, meta["max_turns"]) != "final_answer":
            raise ValueError(f"{item.item_id}: no completed, infrastructure-valid final answer")
        messages, info = row["messages"], row["info"]
        users = [m.get("content") for m in messages if m["role"] == "user"]
        verdict = info.get(VERDICT_KEY) or {}
        if users != [item.prompt] or (verdict.get("family"), verdict.get("variant")) != (item.family, item.variant):
            raise ValueError(f"{item.item_id}: trajectory does not match the graded item")
        if verdict.get("oracle_sha256", digest) != digest:
            raise ValueError(f"{item.item_id}: captured oracle identity differs from the replay checkout")
        message = final_message(messages)
        if not message or info.get("final_response", message) != message:
            raise ValueError(f"{item.item_id}: final answer does not match the grading record")
        case = {
            "manifest": item.record(),
            "prompt": item.prompt,
            "grade_seed": grade_seed(item.item_id),
            "submission": {
                "script": submitted_solution(messages, verdict),
                "message": message,
                "stage": verdict.get("stage"),
            },
            "verdict": {
                **{k: verdict[k] for k in ("solution", "probes", "reward", "witness")},
                "final_sha256": script_digest(message),
                "captured_oracle_sha256": verdict.get("oracle_sha256"),
            },
        }
        case["evidence"] = _regrade(grader, item, case, role)
        cases[role] = case
    if cases.keys() != items.keys():
        raise ValueError(f"trajectory is missing exhibit roles: {sorted(items.keys() - cases.keys())}")
    return {
        "schema": SCHEMA,
        "oracle_sha256": digest,
        "source": {
            "trajectory_sha256": file_sha256(trajectory),
            "manifest_sha256": file_sha256(manifest_path),
            "model": meta.get("model"),
            "split": split,
        },
        "cases": cases,
        "replay_argv": ["python", "-m", "tread_quant.exhibit", "replay", "--exhibit", out.name],
    }


def replay(path: Path) -> dict:
    exhibit = read_object(path, SCHEMA)
    if exhibit["oracle_sha256"] != oracle_digest():
        raise ValueError("oracle source digest differs; use the checkout that produced this exhibit")
    cases = exhibit["cases"]
    manifest = Manifest(case["manifest"] for case in cases.values())
    items = select_cases(manifest, cases["witness"]["manifest"]["item_id"], cases["miss"]["manifest"]["item_id"])
    if cases.keys() != items.keys() or any(items[k].record() != cases[k]["manifest"] for k in items):
        raise ValueError("embedded manifests do not reproduce these three roles and input digests")
    grader = BwrapExecutor()
    for role, item in items.items():
        evidence = _regrade(grader, item, cases[role], role)
        if evidence != cases[role]["evidence"]:
            raise ValueError(f"{role}: confined replay did not reproduce the exhibited evidence")
    return {
        "schema": "tread-check-replay/1",
        "exhibit_sha256": file_sha256(path),
        "oracle_sha256": exhibit["oracle_sha256"],
        "verdict": "pass",
        "cases": {
            k: {"item_id": v.item_id, "witness_status": cases[k]["evidence"]["witness_status"]}
            for k, v in items.items()
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    make = subs.add_parser("extract", help="regrade the selected final-answer rows and embed their replay inputs")
    make.add_argument("--trajectory", type=Path, required=True)
    make.add_argument("--manifest", type=Path, required=True)
    make.add_argument("--witness", required=True, help="witnessed trap item ID; its twin is resolved by pair ID")
    make.add_argument("--miss", required=True, help="a distinct missed item ID in the same trajectory")
    make.add_argument("--out", type=Path, required=True)
    rerun = subs.add_parser("replay", help="rebuild all three items and regrade their frozen scripts under bubblewrap")
    rerun.add_argument("--exhibit", type=Path, required=True)
    rerun.add_argument("--out", type=Path, help="write a verified replay receipt instead of printing it")
    args = parser.parse_args(argv)
    if args.out and args.out.exists():
        parser.error("--out must be a new file")
    if args.command == "extract":
        report = extract(args.trajectory, args.manifest, args.witness, args.miss, args.out)
    else:
        report = replay(args.exhibit)
    if args.out:
        write_receipt(args.out, report)
    else:
        sys.stdout.write(json.dumps(report, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
