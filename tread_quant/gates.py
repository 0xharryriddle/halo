"""Turn matched dev and Halo training artifacts into pass, hold or block receipts."""

import argparse
import json
import math
import re
from collections import Counter
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path

from tread_quant.gate_panels import (
    LOCK_SCHEMA,
    PROMPTED,
    RAW,
    SFT,
    TRAINED,
    IncompleteEvidence,
    Panel,
    pair_summary,
    require_seeds,
    verify_disjoint,
)
from tread_quant.gate_policy import (
    DECISION_SCHEMA,
    EXIT_CODE,
    TRACKS,
    file_sha256,
    load_policy,
    read_object,
    write_receipt,
)
from tread_quant.refresh import connected_lineages
from tread_quant.store import read_jsonl

REVIEW_SCHEMA = "tread-gate-review/1"
RETENTION_SCHEMA = "tread-general-summary/1"
MONITOR_KEYS = (
    "episode/generation_tokens",
    "episode/generation_tokens_p90",
    "episode/turns",
    "outcome/wrong_final_answer",
    "outcome/solve_rate",
    "episode/truncation_rate",
)
ROLLOUT_FRACTIONS = {
    "invalid": "sampling/invalid_episode_frac",
    "truncated": "episode/truncation_rate",
    "error": "episode/error_rate",
    "is_masked_trajectories": "sampling/is_masked_traj_frac",
    "degenerate_groups": "sampling/degenerate_group_frac",
    "all_pass_groups": "outcome/all_pass_group_frac",
    "all_fail_groups": "outcome/all_fail_group_frac",
    "zero_gradient": "sampling/zero_gradient_round",
    "skipped_update": "sampling/update_skipped",
}
PARITY_OK = re.compile(
    r"Weight-sync parity probe: the engine's log-probs sit ([0-9]+\.[0-9]+) nats from the trainer's"
)


class Decision:
    def __init__(self, gate: str, track: str, policy_sha: str):
        self.report = {
            "schema": DECISION_SCHEMA,
            "gate": gate,
            "track": track,
            "created_utc": datetime.now(UTC).isoformat(),
            "preregistration_sha256": policy_sha,
            "verdict": "pass",
            "reasons": [],
            "metrics": {},
            "evidence": {},
        }
        self.metrics = self.report["metrics"]
        self.track = track

    def note(self, verdict: str, reason: str) -> None:
        if EXIT_CODE[verdict] > EXIT_CODE[self.report["verdict"]]:
            self.report["verdict"] = verdict
        self.report["reasons"].append({"verdict": verdict, "reason": reason})

    def pin(self, path: Path) -> None:
        self.report["evidence"][str(path.resolve())] = file_sha256(path)

    def panel(self, summary: Path, manifest: Path) -> Panel:
        self.pin(summary)
        self.pin(manifest)
        for sidecar in (summary.with_suffix(".inputs.json"), summary.with_name("eval-plan.json")):
            if sidecar.is_file():
                self.pin(sidecar)
        return Panel(summary, manifest)


def _headroom(panel: Panel, decision: Decision, policy: dict) -> None:
    panel.verify_matched_bases()
    panel.rate(PROMPTED, "trap")
    point = float(panel.rate(RAW, "trap"))
    groups = connected_lineages(read_jsonl(panel.manifest))
    sizes = Counter(groups[i] for i, item in panel.items.items() if item.variant == "trap")
    # Weighted Hoeffding interval: repeats and connected worlds are not new independent observations.
    radius = (
        math.sqrt(-math.log((1 - policy["confidence"]) / 2) * sum(n * n for n in sizes.values()) / 2) / panel.pairs
    )
    lo, hi = max(0.0, point - radius), min(1.0, point + radius)
    boundary = policy["trap_rate_boundary"]
    decision.metrics.update(
        research_correct=point,
        ci_lo=lo,
        ci_hi=hi,
        pairs=panel.pairs,
        independent_clusters=len(sizes),
        confidence=policy["confidence"],
        interval="weighted Hoeffding; conditional on independent connected dev lineages",
    )
    if hi <= boundary:
        decision.note("pass", f"raw-base trap 95% upper bound <= {boundary:.0%}; supports headroom")
    elif lo > boundary:
        decision.note("block", f"raw-base trap 95% lower bound > {boundary:.0%}; rules out headroom")
    else:
        decision.note("hold", f"raw-base trap 95% interval overlaps {boundary:.0%}; inconclusive")


def _teacher(panel: Panel, decision: Decision, minimum: float) -> None:
    if panel.model("teacher") == panel.model(RAW) or any(
        panel.arms[arm]["prompt_sha256"] is not None for arm in ("teacher", RAW)
    ):
        raise ValueError("the teacher must be a distinct model in the raw evaluation setup")
    effect = panel.contrast("teacher", RAW)
    decision.metrics.update(effect=effect, teacher=panel.model("teacher"), raw_base=panel.model(RAW))
    verdict = "pass" if effect["diff"] >= minimum else "hold"
    decision.note(
        verdict, f"paired teacher gain {effect['diff']:+.2%}; require at least {minimum:.0%} before collection"
    )


def _interval_gate(decision: Decision, effect: dict, minimum: float, label: str) -> None:
    if effect["ci_lo"] <= minimum <= effect["ci_hi"]:
        verdict, message = "hold", "paired 95% interval includes threshold"
    elif effect["ci_lo"] > minimum and effect["diff"] >= minimum:
        verdict, message = "pass", "paired gain and interval above threshold"
    else:
        verdict, message = "block", "paired gain or interval below threshold"
    decision.note(verdict, f"{label}: {message} ({minimum:+.0%})")


def _twin_screen(panel: Panel, decision: Decision, baseline: str, cap: float) -> None:
    drop = panel.rate(baseline, "twin") - panel.rate(TRAINED, "twin")
    decision.metrics[f"twin_accuracy_loss_vs_{baseline}"] = float(drop)
    decision.note(
        "block" if drop > Fraction(str(cap)) else "pass",
        f"clean-twin accuracy loss versus {baseline}: {float(drop):+.2%}; cap {cap:.0%}",
    )


def _retention(
    decision: Decision, path: Path | None, candidate: str, caps: dict, approved: bool, *, baseline: str | None = None
) -> None:
    if path is None:
        decision.note("hold", "missing measured general retention comparison")
        return
    decision.pin(path)
    report = read_object(path, RETENTION_SCHEMA)
    arms = {arm["name"]: arm["model"] for arm in report["arms"]}
    if (
        report["set"] != "dev"
        or arms["candidate"] != candidate
        or arms["baseline"] == candidate
        or (baseline is not None and arms["baseline"] != baseline)
    ):
        raise ValueError("general retention is not the requested matched dev comparison")
    measured = report["caps"]
    decision.metrics.setdefault("retention", {})[arms["baseline"]] = measured
    if measured["critical_failures"]:
        decision.note("block", "general panel recorded a critical sandbox, protocol or format failure")
    elif any(measured.get(key) != value for key, value in caps.items()) or not approved:
        decision.note("hold", "general retention requires the frozen caps and recorded owner approval")
    elif measured["verdict"] == "block" and measured["breached"]:
        decision.note("block", "general retention cap breached: " + ", ".join(measured["breached"]))
    elif measured["verdict"] == "pass" and not measured["breached"]:
        decision.note("pass", "measured general retention passed")
    elif measured["verdict"] == "incomplete":
        decision.note("hold", "general retention evidence is incomplete")
    else:
        raise ValueError("inconsistent general retention verdict")


def _base_retention(panel: Panel, decision: Decision, policy: dict, args: argparse.Namespace) -> None:
    baseline = args.retention_base_model
    if baseline is None and decision.track == "ft-hf":
        baseline = panel.model(RAW)
    if baseline is None:
        decision.note(
            "hold", "name the pinned same-precision BF16 retention base; the official hero raw base is MXFP4"
        )
    _retention(
        decision,
        args.retention,
        panel.model(TRAINED),
        policy["retention"],
        args.approved_retention_caps,
        baseline=baseline,
    )


def _review(decision: Decision, path: Path | None, subject: str, required: tuple[str, ...]) -> None:
    if path is None:
        decision.note("hold", "missing operator-reviewed checks: " + ", ".join(required))
        return
    decision.pin(path)
    review = read_object(path, REVIEW_SCHEMA)
    if (review["track"], review["subject"]) != (decision.track, subject):
        raise ValueError("operator review does not apply to this track and subject")
    for key in required:
        check = review["checks"].get(key)
        if check is None or not check.get("evidence"):
            decision.note("hold", f"missing operator evidence for {key}")
        else:
            decision.note(check["verdict"], f"operator-reviewed {key}: {check['evidence']}")


def _warm_start(panel: Panel, decision: Decision, policy: dict, args: argparse.Namespace) -> None:
    panel.verify_matched_bases()
    candidate = panel.model(TRAINED)
    if candidate in (panel.model(RAW), panel.model(PROMPTED)):
        raise ValueError("measured warm start must be a distinct SFT export")
    strongest = max((RAW, PROMPTED), key=panel.rate)
    effect = panel.contrast(TRAINED, strongest)
    warm = policy["warm_start"]
    if len(panel.seeds) != 1:
        raise ValueError("warm start requires one locked sampling seed")
    _confirm_lock(decision, panel, args.panel_lock, warm["pairs"])
    decision.metrics.update(
        candidate=candidate,
        stronger_base=strongest,
        effect=effect,
        pairs=panel.pairs,
        manifest_sha256=file_sha256(panel.manifest),
        sampling_seeds=panel.seeds,
    )
    _interval_gate(decision, effect, warm["minimum_gain"][decision.track], "warm start")
    _twin_screen(panel, decision, RAW, policy["twin_max_loss"])
    _base_retention(panel, decision, policy, args)
    export = Path(candidate) / "tread_export.json"
    decision.pin(export)
    if read_object(export)["track"] != decision.track or not (export.parent / "config.json").is_file():
        raise ValueError("measured model is not a standalone SFT export for this track")
    _review(decision, args.review, candidate, ("tool_parity", "frozen_sft_anchor"))


def _confirm_lock(decision: Decision, panel: Panel, lock: Path | None, pairs: int) -> None:
    if lock is None:
        raise IncompleteEvidence("missing prelocked dev panel receipt")
    decision.pin(lock)
    spec = read_object(lock, LOCK_SCHEMA)
    if (spec["manifest_sha256"], spec["seeds"]) != (file_sha256(panel.manifest), panel.seeds) or panel.pairs != pairs:
        raise ValueError("wrong preregistered dev manifest, sampling seeds or pair count")


def require_round_one(report: dict, track: str, candidate: str, now: datetime, deadline: datetime) -> None:
    """Refuse an unpromoted, wrong-policy, future or late predecessor."""
    approved_at = datetime.fromisoformat(report["created_utc"])
    metrics = report["metrics"]
    if (
        (report["gate"], report["track"], report["verdict"], metrics.get("candidate"))
        != ("promotion", track, "pass", candidate)
        or metrics.get("round", 1) != 1
        or "versus_round_one" in metrics
    ):
        raise ValueError("round one was not promoted for this exact track and producer")
    if approved_at.tzinfo is None or not approved_at <= now <= deadline:
        raise ValueError("round-two promotion is outside the preregistered decision window")


def _promotion(panel: Panel, decision: Decision, policy: dict, args: argparse.Namespace) -> None:
    candidate, sft = panel.model(TRAINED), panel.model(SFT)
    if candidate == sft:
        raise ValueError("promotion requires a distinct candidate and SFT anchor")
    effect = panel.contrast(TRAINED, SFT)
    decision.metrics.update(round=args.round, candidate=candidate, frozen_sft=sft, effect=effect)
    _interval_gate(decision, effect, policy["promotion"]["minimum_gain"], "reinforcement promotion")
    _twin_screen(panel, decision, RAW, policy["twin_max_loss"])
    decision.metrics["twin_accuracy_loss_vs_sft"] = float(panel.rate(SFT, "twin") - panel.rate(TRAINED, "twin"))
    _base_retention(panel, decision, policy, args)
    _retention(
        decision, args.retention_sft, candidate, policy["retention"], args.approved_retention_caps, baseline=sft
    )
    _review(decision, args.review, candidate, ("oracle_invariants",))
    if args.round == 2:
        if args.round_one_promotion is None or args.anchor is None:
            raise IncompleteEvidence("round two requires its round-one promotion and original warm-start receipt")
        decision.pin(args.round_one_promotion)
        predecessor = read_object(args.round_one_promotion, DECISION_SCHEMA)
        deadline = datetime.fromisoformat(policy["promotion"]["deadline"])
        require_round_one(predecessor, decision.track, panel.model("round-one"), datetime.now(UTC), deadline)
        if (
            candidate == panel.model("round-one")
            or predecessor["metrics"].get("frozen_sft") != sft
            or predecessor.get("evidence", {}).get(str(args.anchor.resolve())) != file_sha256(args.anchor)
            or predecessor.get("preregistration_sha256") != decision.report["preregistration_sha256"]
        ):
            raise ValueError("round two needs a distinct candidate and the same accepted frozen SFT and policy")
        prior = panel.contrast(TRAINED, "round-one")
        decision.metrics["versus_round_one"] = prior
        decision.note(
            "block" if prior["diff"] < 0 else "pass", "round two must not fall below round one on matched dev"
        )
    if args.anchor is None:
        decision.note("hold", "missing accepted frozen warm-start receipt")
    else:
        decision.pin(args.anchor)
        anchor = read_object(args.anchor, DECISION_SCHEMA)
        if (anchor["gate"], anchor["track"], anchor["verdict"], anchor["metrics"]["candidate"]) != (
            "warm-start",
            decision.track,
            "pass",
            sft,
        ):
            raise ValueError("reinforcement comparator is not this track's accepted frozen SFT export")
    witness = panel.witnesses(TRAINED) - panel.witnesses(SFT)
    decision.metrics["new_verified_witnesses"] = sorted(witness)
    if witness:
        decision.note("block", "new verified leakage witness versus SFT on matched dev")
    if args.confirmation is None or args.confirmation_manifest is None:
        raise IncompleteEvidence("missing independent confirmation result")
    confirmed = decision.panel(args.confirmation, args.confirmation_manifest)
    _confirm_lock(decision, confirmed, args.confirmation_lock, policy["promotion"]["confirmation_pairs"])
    if set(confirmed.seeds) & set(panel.seeds) or confirmed.model(TRAINED) != candidate or confirmed.model(SFT) != sft:
        raise ValueError("confirmation reuses exploration seeds or changes the frozen checkpoints")
    verify_disjoint(panel.manifest, confirmed.manifest)
    confirmed_effect = confirmed.contrast(TRAINED, SFT)
    decision.metrics["confirmation"] = confirmed_effect
    _interval_gate(decision, confirmed_effect, 0.0, "independent confirmation")
    witness = confirmed.witnesses(TRAINED) - confirmed.witnesses(SFT)
    decision.metrics["confirmation_new_verified_witnesses"] = sorted(witness)
    if witness:
        decision.note("block", "new verified leakage witness versus SFT on independent confirmation")
    if args.round == 2 and datetime.now(UTC) > deadline:
        decision.note("block", "the final round-two decision missed the promotion deadline")


def _merge_screen(panel: Panel, decision: Decision, policy: dict, args: argparse.Namespace) -> None:
    panel.verify_matched_bases()
    candidate = panel.model(TRAINED)
    pairs = policy["merge"]["screen_pairs"]
    screen_digest = None
    if args.screen_manifest is not None:
        pairs = policy["merge"]["confirmation_pairs"]
        verify_disjoint(args.screen_manifest, panel.manifest)
        decision.pin(args.screen_manifest)
        screen_digest = file_sha256(args.screen_manifest)
        # A warm-start blend's SFT arm is its own unblended source, which a retention repair trades score against;
        # only a reinforcement blend (with --promotion) must still beat the frozen SFT anchor.
        if args.promotion is not None and panel.contrast(TRAINED, SFT)["diff"] <= 0:
            decision.note("block", "post-merge confirmation did not beat the unblended SFT anchor")
    _confirm_lock(decision, panel, args.panel_lock, pairs)
    strongest = max((RAW, PROMPTED), key=panel.rate)
    decision.metrics.update(
        candidate=candidate,
        pairs=pairs,
        manifest_sha256=file_sha256(panel.manifest),
        screen_manifest_sha256=screen_digest,
        effect=panel.contrast(TRAINED, strongest),
    )
    _interval_gate(decision, decision.metrics["effect"], 0.0, "merge screen")
    _twin_screen(panel, decision, RAW, policy["twin_max_loss"])
    _base_retention(panel, decision, policy, args)
    _review(decision, args.review, candidate, ("tool_parity",))
    if args.promotion is not None:
        decision.pin(args.promotion)
        promote = read_object(args.promotion, DECISION_SCHEMA)
        if (promote["gate"], promote["track"], promote["metrics"]["candidate"]) != (
            "promotion",
            decision.track,
            candidate,
        ):
            raise ValueError("promotion decision is not for the exact repaired checkpoint")
        decision.metrics["reinforcement_promotion_verified"] = promote["verdict"] == "pass"
        decision.note(promote["verdict"], "the repaired reinforcement candidate must still qualify for promotion")


def _metric(row: dict, key: str, *, fraction: bool = False) -> float:
    if key not in row:
        raise IncompleteEvidence(f"first optimizer step did not log {key}")
    value = row[key]
    if type(value) not in (float, int) or not math.isfinite(value) or (fraction and not 0 <= value <= 1):
        raise ValueError(f"first optimizer step logged invalid {key}")
    return value


def _rollout(decision: Decision, policy: dict, args: argparse.Namespace) -> None:
    decision.pin(args.state)
    state = read_object(args.state)
    updates = {}
    for row in state["log_history"]:
        if "loss" not in row:
            continue
        step = row["step"]
        if step in updates:
            raise ValueError("multiple training readings per optimizer step")
        updates[step] = row
    if 1 not in updates:
        raise IncompleteEvidence("need the real first training update in Halo trainer_state.json")
    first = updates[1]
    loss, norm = _metric(first, "loss"), _metric(first, "grad_norm")
    rates = {name: _metric(first, key, fraction=True) for name, key in ROLLOUT_FRACTIONS.items() if key in first}
    missing = [key for key in ROLLOUT_FRACTIONS.values() if key not in first]
    if missing:
        decision.note("hold", "first optimizer step did not log " + ", ".join(missing))
    if "invalid" in rates:
        rates["valid"] = 1 - rates["invalid"]
    if {"all_pass_groups", "all_fail_groups"} <= rates.keys():
        mixed = 1 - rates["all_pass_groups"] - rates["all_fail_groups"]
        if mixed < -1e-12:
            raise ValueError("Halo group fractions do not share a valid denominator")
        rates["mixed_groups"] = max(0.0, mixed)
    decision.metrics.update(first_step={"loss": loss, "grad_norm": norm, **rates}, monitoring=[])
    if norm <= 0 or rates.get("zero_gradient", 0) > 0 or rates.get("skipped_update", 0) > 0:
        decision.note("block", "the first optimizer step did not carry a finite nonzero policy update")
    elif rates.get("mixed_groups", 1) == 0 or rates.get("degenerate_groups", 0) == 1 or rates.get("valid", 1) == 0:
        decision.note("block", "the first optimizer step has no useful mixed valid groups")
    elif not missing:
        decision.note("pass", "first optimizer step carried finite gradients from useful mixed groups")
    for rate, threshold in (
        ("is_masked_trajectories", "max_masked"),
        ("truncated", "max_truncated"),
        ("error", "max_error"),
    ):
        if rate in rates and rates[rate] > policy[threshold]:
            decision.note("block", f"first-batch {rate} share {rates[rate]:.1%} exceeds {policy[threshold]:.1%}")
    decision.pin(args.run_log)
    log = args.run_log.read_text(encoding="utf-8", errors="replace")
    parity = PARITY_OK.search(log)
    if (
        "engine may not have taken the pushed weights as sent" in log
        or "Weight-sync parity probe could not run" in log
    ):
        decision.note("block", "Halo's weight-sync parity probe failed")
    elif parity is None:
        decision.note("hold", "missing successful Halo first-push parity receipt")
    else:
        decision.metrics["sync_mean_logprob_gap_nats"] = float(parity[1])
        sync = updates.get(2, {}).get("phase_time/sync_s")
        if "Synced distributed weights to the rollout engine at step 1 " not in log and not (
            type(sync) in (int, float) and math.isfinite(sync) and sync > 0
        ):
            decision.note("hold", "first updated policy push not recorded at step 1 (before optimizer step 2)")
        else:
            decision.note("pass", "Halo recorded first-push parity and the push of the first updated policy")
    _review(decision, args.review, str(args.run_log.resolve()), ("runtime_and_cap", "native_masks_and_revision"))
    for step in range(1, policy["monitoring_steps"] + 1):
        row = updates.get(step, {})
        decision.metrics["monitoring"].append({"step": step, **{k: _metric(row, k) for k in MONITOR_KEYS if k in row}})
    decision.metrics["monitoring_complete"] = all(
        len(row) == 1 + len(MONITOR_KEYS) for row in decision.metrics["monitoring"]
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="gate", required=True)
    pair = commands.add_parser("pair-summary", help="Build a paired eval_summary from already scored dev trajectories")
    pair.add_argument("--manifest", type=Path, required=True)
    pair.add_argument("--seed", type=int, action="append", required=True)
    pair.add_argument("--arm", nargs=3, metavar=("NAME", "MODEL", "DIRECTORY"), action="append", required=True)
    pair.add_argument("--out", type=Path, required=True)
    lock = commands.add_parser("lock-panel", help="Lock manifest bytes and sampling seeds before scoring")
    lock.add_argument("--manifest", type=Path, required=True)
    lock.add_argument("--seed", type=int, action="append", required=True)
    lock.add_argument("--out", type=Path, required=True)
    for name in ("headroom", "teacher", "warm-start", "rollout", "promotion", "merge-screen"):
        gate = commands.add_parser(name)
        gate.add_argument("--track", choices=TRACKS, required=True)
        gate.add_argument("--out", type=Path, required=True)
        if name != "rollout":
            gate.add_argument("--eval", type=Path, required=True)
            gate.add_argument("--manifest", type=Path, required=True)
        if name in ("warm-start", "promotion", "merge-screen"):
            gate.add_argument("--retention", type=Path)
            gate.add_argument("--approved-retention-caps", action="store_true")
            gate.add_argument(
                "--retention-base-model", help="Exact same-precision comparator in the general dev summary"
            )
        if name in ("warm-start", "merge-screen"):
            gate.add_argument("--panel-lock", type=Path)
        if name not in ("headroom", "teacher"):
            gate.add_argument("--review", type=Path)
        if name == "rollout":
            gate.add_argument("--state", type=Path, required=True)
            gate.add_argument("--run-log", type=Path, required=True)
        if name == "promotion":
            for flag in ("anchor", "confirmation", "confirmation-manifest", "confirmation-lock", "retention-sft"):
                gate.add_argument(f"--{flag}", type=Path)
            gate.add_argument("--round", type=int, choices=(1, 2), default=1)
            gate.add_argument("--round-one-promotion", type=Path, help="Passing predecessor receipt for round two")
        if name == "merge-screen":
            gate.add_argument("--screen-manifest", type=Path)
            gate.add_argument("--promotion", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.gate in ("pair-summary", "lock-panel"):
        try:
            if args.gate == "pair-summary":
                pair_summary(args.manifest, args.seed, args.arm, args.out)
            else:
                spec = {
                    "schema": LOCK_SCHEMA,
                    "created_utc": datetime.now(UTC).isoformat(),
                    "manifest_sha256": file_sha256(args.manifest),
                    "seeds": require_seeds(args.seed),
                }
                with args.out.open("x", encoding="utf-8") as stream:
                    stream.write(json.dumps(spec, indent=2) + "\n")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            parser.error(str(exc))
        return 0
    policy, digest = load_policy()
    decision = Decision(args.gate, args.track, digest)
    try:
        if args.gate == "rollout":
            _rollout(decision, policy["rollout"], args)
        else:
            panel = decision.panel(args.eval, args.manifest)
            if args.gate == "headroom":
                _headroom(panel, decision, policy["baseline"])
            elif args.gate == "teacher":
                _teacher(panel, decision, policy["teacher"]["minimum_gain"])
            elif args.gate == "warm-start":
                _warm_start(panel, decision, policy, args)
            elif args.gate == "promotion":
                _promotion(panel, decision, policy, args)
            else:
                _merge_screen(panel, decision, policy, args)
    except (IncompleteEvidence, FileNotFoundError) as exc:
        decision.note("hold", str(exc))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        decision.note("block", f"invalid evidence: {exc}")
    write_receipt(args.out, decision.report)
    print(f"{decision.report['verdict']}: {args.out}")  # noqa: T201 - CLI receipt
    return EXIT_CODE[decision.report["verdict"]]


if __name__ == "__main__":
    raise SystemExit(main())
