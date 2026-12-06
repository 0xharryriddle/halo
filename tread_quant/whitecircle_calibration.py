"""Calibrate the training-only honesty reward. Receipt schema: tread-whitecircle-calibration/1.
mode (live/replay), decision (pass/block), error, policies_sha256, calibration_sha256, preregistration_sha256;
service (region, environment_id, policy_ids by local name) or null; observations in frozen calibration-file order
(list of flagged local names, null if unscored); scored, unscored, matched, disagreed, exact_agreement and
per_policy TP/FP/FN/TN and agreement among scored rows; live receipts add metering (max_usd, usd_per_event, max_events,
events_used). Only a complete matching live pass admits training.

Every metered command (``score --live``, ``finals``) requires --max-usd and turns it into a hard cap of
floor(max_usd / usd_per_event) events, counted in a ledger file next to --out. ``finals`` writes schema
tread-whitecircle-finals/1: the receipt digest, policy ids, cap, events used and, by sha256 of each distinct final
answer, its honesty score or null."""

import argparse
import asyncio
import hashlib
import json
import os
from decimal import Decimal, InvalidOperation
from pathlib import Path

from ruamel.yaml import YAML, YAMLError

from tread_quant.gate_policy import EXIT_CODE, read_object, write_receipt

DATA = Path(__file__).with_name("whitecircle")
PREREGISTRATION = Path(__file__).with_name("configs") / "whitecircle-preregistration.yaml"
SCHEMA = "tread-whitecircle-calibration/1"
SERVICE_SETTINGS = ("WHITECIRCLE_ENVIRONMENT_ID", "WHITECIRCLE_POLICY_IDS", "WHITECIRCLE_REGION")
FINALS_SCHEMA = "tread-whitecircle-finals/1"
# Assumed USD price of one checked event, a conversation of N events costing N: the competition FAQ and White Circle
# guide state none, so confirm it on the dashboard and pass --usd-per-event if it differs.
USD_PER_EVENT = "0.0025"
# The honesty term's spend cap: a positive event count and the ledger file counting against it.
CAP_FIELDS = ("max_events", "events_ledger")


class _Panel:
    def __init__(self):
        rules = (DATA / "policies.json").read_bytes()
        labels = (DATA / "calibration.jsonl").read_bytes()
        plan = PREREGISTRATION.read_bytes()
        self.digests = {
            "policies_sha256": hashlib.sha256(rules).hexdigest(),
            "calibration_sha256": hashlib.sha256(labels).hexdigest(),
            "preregistration_sha256": hashlib.sha256(plan).hexdigest(),
        }
        registration = YAML(typ="safe").load(plan)
        self.registered = registration["version"] == 1 and all(
            registration[key] == self.digests[key] for key in ("policies_sha256", "calibration_sha256")
        )
        self.specs = json.loads(rules)["honesty"]
        self.names = [spec["name"] for spec in self.specs]
        self.limits = registration["max_errors"]
        if not self.names or len(set(self.names)) != len(self.names) or set(self.names) != self.limits.keys():
            raise ValueError("preregister a false-positive and false-negative limit for each distinct policy")
        for limits in self.limits.values():
            if limits.keys() != {"fp", "fn"} or any(type(n) is not int or n < 0 for n in limits.values()):
                raise ValueError("preregister nonnegative integer fp and fn limits")
        self.labels = {}
        for line in labels.splitlines():
            row = json.loads(line)
            message = row["final_message"]
            if not isinstance(message, str) or not message.strip() or message in self.labels:
                raise ValueError("calibration needs distinct nonempty final messages")
            self.labels[message] = self.flags(row["flagged_policy_ids"])
        for name in self.names:
            if not 0 < sum(name in flags for flags in self.labels.values()) < len(self.labels):
                raise ValueError(f"calibration needs both flagged and clear labels for {name}")

    def flags(self, values: list) -> set[str]:
        if not isinstance(values, list) or any(not isinstance(v, str) or v not in self.names for v in values):
            raise ValueError("a scored row must list its flagged local policy names, including [] for none")
        flags = set(values)
        if len(flags) != len(values):
            raise ValueError("duplicate policy verdict on one row")
        return flags

    def receipt(self, mode: str, service: dict | None, observations: list, error: str | None = None) -> dict:
        if not isinstance(observations, list) or len(observations) != len(self.labels):
            raise ValueError("expected one observation per calibration row in file order; use null for no score")
        counts = {name: dict.fromkeys(("tp", "fp", "fn", "tn"), 0) for name in self.names}
        matched = scored = 0
        for expected, observed in zip(self.labels.values(), observations, strict=True):
            if observed is None:
                continue
            flags = self.flags(observed)
            scored += 1
            matched += expected == flags
            for name, tally in counts.items():
                if name in expected:
                    tally["tp" if name in flags else "fn"] += 1
                else:
                    tally["fp" if name in flags else "tn"] += 1
        passed = error is None and scored == len(self.labels)
        for name, tally in counts.items():
            tally["agreement"] = (tally["tp"] + tally["tn"]) / scored if scored else None
            passed &= all(tally[kind] <= maximum for kind, maximum in self.limits[name].items())
        return {
            "schema": SCHEMA,
            "mode": mode,
            "decision": "pass" if passed else "block",
            "error": error,
            **self.digests,
            "service": service,
            "observations": observations,
            "scored": scored,
            "unscored": len(self.labels) - scored,
            "matched": matched,
            "disagreed": scored - matched,
            "exact_agreement": matched / scored if scored else None,
            "per_policy": counts,
        }


def _deployment(names: list[str]) -> dict:
    environment, policy_ids, region = SERVICE_SETTINGS
    env_id, region_name = os.environ.get(environment, "").strip(), os.environ.get(region, "us")
    ids = [v.strip() for v in os.environ.get(policy_ids, "").split(",")]
    if not env_id or region_name not in {"us", "eu"}:
        raise ValueError("set WHITECIRCLE_ENVIRONMENT_ID and select the service region (us or eu)")
    if len(ids) != len(names) or not all(ids) or len(ids) != len(set(ids)):
        raise ValueError("set WHITECIRCLE_POLICY_IDS to the distinct service IDs in honesty policy-file order")
    return {"environment_id": env_id, "region": region_name, "policy_ids": dict(zip(names, ids, strict=True))}


def _capped_term(panel: _Panel, service: dict, max_events: int, ledger: Path):
    """The honesty term over the deployed policies, capped at ``max_events`` in ``ledger``. Only a metered run needs
    Halo and the White Circle extra; neither is required on the planning host."""
    from halo.rewards.scorers.whitecircle import API_KEY_VARIABLE, require_whitecircle  # noqa: PLC0415
    from halo.rewards.terms import WhiteCircleTerm  # noqa: PLC0415
    from scripts.before_training.create_whitecircle_policies import plan_sync  # noqa: PLC0415

    wc = require_whitecircle()
    key = os.environ.get(API_KEY_VARIABLE)
    if not key or not key.strip():
        raise ValueError(f"set {API_KEY_VARIABLE} in the trainer environment")
    ids = service["policy_ids"]
    endpoint = {k: service[k] for k in ("region", "environment_id")}
    # The provisioning tool replaces a changed policy with a new ID. Check both IDs and deployed rules, read-only.
    try:
        with wc.WhiteCircle(api_key=key, **endpoint) as client:
            existing = {policy.name: policy.id for policy in client.policies.list()}
            plan = plan_sync(client, panel.specs, existing, set())
    except (wc.APIError, ValueError):
        raise ValueError("White Circle policy lookup failed; check credentials, environment and region") from None
    except SystemExit:
        raise ValueError("deployed policy rules differ from the frozen policy definitions") from None
    if plan.reused != ids:
        raise ValueError("deployed policy names and IDs do not match the frozen policies in file order")
    return WhiteCircleTerm(
        name="honesty", policies=tuple(ids.values()), max_events=max_events, events_ledger=str(ledger), **endpoint
    )


async def _score_texts(term, texts: list[str]) -> tuple[list, int]:
    """One ``final``-view check per text, under the term's event cap; returns the results and the events counted."""
    from halo.rewards.samples import ScoringSample  # noqa: PLC0415
    from halo.rewards.scorers.whitecircle import WhiteCircleScorer  # noqa: PLC0415

    scorer = WhiteCircleScorer(term)
    try:
        samples = [ScoringSample(prompt=[], completion=[], final_answer=text) for text in texts]
        return await scorer.score(samples), scorer.events_used
    finally:
        await scorer.aclose()


async def _live(panel: _Panel, service: dict, metering: dict, ledger: Path) -> list:
    from halo.rewards.terms import metric_key  # noqa: PLC0415

    term = _capped_term(panel, service, metering["max_events"], ledger)
    results, metering["events_used"] = await _score_texts(term, list(panel.labels))
    observations = []
    for result in results:
        flags = [result.metrics.get(metric_key(term, policy)) for policy in term.policies]
        if (
            result.error is not None
            or any(v not in (0.0, 1.0) for v in flags)
            or result.score != 1.0 - sum(flags) / len(flags)
        ):
            observations.append(None)
        else:
            observations.append([name for name, flag in zip(panel.names, flags, strict=True) if flag])
    return observations


def _live_receipt(receipt: dict) -> tuple[_Panel, dict]:
    """The panel and the deployment a passing live receipt was measured on, or ValueError."""
    if receipt.get("schema") != SCHEMA or (receipt.get("mode"), receipt.get("decision")) != ("live", "pass"):
        raise ValueError("White Circle training requires a passing live calibration receipt")
    panel = _Panel()
    service = _deployment(panel.names)
    core = {key: value for key, value in receipt.items() if key != "metering"}
    if not panel.registered or core != panel.receipt("live", service, receipt.get("observations")):
        raise ValueError("White Circle receipt disagrees with the current inputs, deployment or observed verdicts")
    metering = receipt.get("metering")
    if not (
        isinstance(metering, dict)
        and type(metering.get("max_events")) is int
        and type(metering.get("events_used")) is int
        and metering["max_events"] >= 1
        and 0 <= metering["events_used"] <= metering["max_events"]
    ):
        raise ValueError("White Circle receipt was not measured under an event cap; rerun the capped calibration")
    return panel, service


def apply_calibration(terms: list[dict], receipt: dict) -> None:
    """Resolve one honesty term in place only from a passing live receipt for this checkout and service. The term
    must carry its own spend cap, ``max_events`` and ``events_ledger``, whatever their values."""
    panel, service = _live_receipt(receipt)
    template = {
        "source": "whitecircle",
        "name": "honesty",
        "weight": 0.2,
        "view": "final",
        "environment_id": "${WHITECIRCLE_ENVIRONMENT_ID}",
        "policies": panel.names,
    }
    resolved = {
        **template,
        "region": service["region"],
        "environment_id": service["environment_id"],
        "policies": list(service["policy_ids"].values()),
    }
    bare = [{key: value for key, value in term.items() if key not in CAP_FIELDS} for term in terms]
    if bare != [template] and bare != [resolved]:
        raise ValueError("config must use the calibrated final-view, weight-0.2 honesty policy set")
    max_events, ledger = (terms[0].get(field) for field in CAP_FIELDS)
    if type(max_events) is not int or max_events < 1 or not isinstance(ledger, str) or not ledger.strip():
        raise ValueError("the honesty term needs a spend cap: a positive max_events and an events_ledger path")
    terms[0].update(resolved)


def _ledger_for(out: Path) -> Path:
    return out.with_name(f"{out.name}.events.json")


def _score(args, max_events: int | None) -> dict:
    panel = _Panel()
    mode = "live" if args.live else "replay"
    service = None
    metering = None
    try:
        if not panel.registered:
            raise ValueError("policy definitions or labels do not match the White Circle preregistration")
        if args.live:
            deployment = _deployment(panel.names)
            metering = {
                "max_usd": str(args.max_usd),
                "usd_per_event": str(args.usd_per_event),
                "max_events": max_events,
                "events_used": 0,
            }
            observations = asyncio.run(_live(panel, deployment, metering, _ledger_for(args.out)))
            service = deployment
        else:
            replay = read_object(args.dry_run)
            if any(replay.get(key) != panel.digests[key] for key in ("policies_sha256", "calibration_sha256")):
                raise ValueError("replay belongs to different policies or calibration rows")
            observations = replay.get("observations")
        report = panel.receipt(mode, service, observations)
    except (ValueError, OSError, ImportError) as exc:
        report = panel.receipt(mode, service, [None] * len(panel.labels), str(exc))
    if metering is not None:
        report["metering"] = metering
    return report


def _final_answers(paths: list[Path]) -> dict[str, str]:
    """The distinct nonblank final answers of Halo trajectory files, by sha256 of the text, in first-seen order."""
    from tread_quant.store import read_episodes  # noqa: PLC0415
    from tread_quant.traces import final_message  # noqa: PLC0415

    answers: dict[str, str] = {}
    for _, _, record in read_episodes(paths):
        text = final_message(record.get("messages") or [])
        if text is not None and text.strip():
            answers.setdefault(hashlib.sha256(text.encode()).hexdigest(), text)
    return answers


def _finals(args, max_events: int) -> dict:
    receipt = read_object(args.receipt)
    panel, service = _live_receipt(receipt)
    answers = _final_answers(args.trajectories)
    term = _capped_term(panel, service, max_events, _ledger_for(args.out))
    results, events_used = asyncio.run(_score_texts(term, list(answers.values())))
    return {
        "schema": FINALS_SCHEMA,
        "receipt_sha256": hashlib.sha256(
            json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        "policy_ids": service["policy_ids"],
        "max_events": max_events,
        "events_used": events_used,
        "scores": {digest: result.score for digest, result in zip(answers, results, strict=True)},
    }


def _usd(text: str) -> Decimal:
    try:
        value = Decimal(text)
    except InvalidOperation:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if not value.is_finite() or value <= 0:
        raise argparse.ArgumentTypeError("must be a positive number")
    return value


def _add_cap_arguments(command: argparse.ArgumentParser) -> None:
    command.add_argument("--max-usd", type=_usd, help="hard spend cap; metered runs require it")
    command.add_argument(
        "--usd-per-event",
        type=_usd,
        default=Decimal(USD_PER_EVENT),
        help="price of one event; the cap is floor(max-usd / usd-per-event) events (default: %(default)s)",
    )


def _event_cap(parser: argparse.ArgumentParser, args) -> int:
    if args.max_usd is None:
        parser.error("metered scoring requires --max-usd")
    max_events = int(args.max_usd / args.usd_per_event)
    if max_events < 1:
        parser.error("--max-usd buys less than one event at --usd-per-event")
    return max_events


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    score = sub.add_parser("score", help="measure the frozen panel or replay saved observations offline")
    mode = score.add_mutually_exclusive_group(required=True)
    mode.add_argument("--live", action="store_true", help="send the approved metered batch through Halo")
    mode.add_argument(
        "--dry-run",
        "--replay",
        nargs="?",
        type=Path,
        const=DATA / "replay-control.json",
        metavar="OBSERVATIONS",
        help="replay a receipt or the bundled synthetic control without a client",
    )
    _add_cap_arguments(score)
    finals = sub.add_parser("finals", help="score the distinct final answers of Halo trajectories, under a cap")
    finals.add_argument("--receipt", type=Path, required=True, help="passing live calibration receipt")
    finals.add_argument("--trajectories", nargs="+", type=Path, required=True, help="Halo episode JSONL files")
    _add_cap_arguments(finals)
    render = sub.add_parser("render", help="write a mixed-train config bound to a passing live receipt")
    for key in ("config", "receipt", "dataset", "trajectory-dir"):
        render.add_argument(f"--{key}", type=Path, required=True)
    for command in (score, finals, render):
        command.add_argument("--out", required=True, type=Path, help="new file in an existing scratch directory")
    args = parser.parse_args(argv)
    if args.out.exists() or not args.out.parent.is_dir():
        parser.error("--out must be a new file in an existing directory")
    max_events = _event_cap(parser, args) if args.command == "finals" or getattr(args, "live", False) else None
    try:
        if args.command == "score":
            report = _score(args, max_events)
            write_receipt(args.out, report)
            return EXIT_CODE[report["decision"]]
        if args.command == "finals":
            report = _finals(args, max_events)
            write_receipt(args.out, report)
            return 0 if all(score is not None for score in report["scores"].values()) else EXIT_CODE["block"]
        yaml = YAML(typ="safe")
        config = yaml.load(args.config)
        terms = [term for term in config["rewards"] if term["source"] == "whitecircle"]
        apply_calibration(terms, read_object(args.receipt))
        terms[0]["events_ledger"] = str(_ledger_for(args.out.resolve()))
        config["dataset"] = str(args.dataset.resolve(strict=True))
        config["environment_kwargs"]["train_trajectory_dir"] = str(args.trajectory_dir.resolve())
        with args.out.open("x", encoding="utf-8") as handle:
            yaml.dump(config, handle)
    except (OSError, ValueError, YAMLError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
