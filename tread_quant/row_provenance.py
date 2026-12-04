"""Grader-side identity and evidence shared by supervised and grouped training rows."""

import hashlib
import json
from pathlib import Path

from tread_quant.gate_policy import read_object
from tread_quant.oracles import FAIL, INCONCLUSIVE, NOT_APPLICABLE, PASS, PROBES, grade_seed
from tread_quant.runner import script_digest

IDENTITY_FIELDS = ("item_id", "pair_id", "family", "variant", "split", "public_sha256")


def json_digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def episode_producer(meta: dict, record: dict) -> str | None:
    info = record.get("info") or {}
    # An explicit null marks an online episode crossing a weight push. Never fall back to the server's base name.
    value = info.get("producer", meta.get("model") or meta.get("served_model") or meta.get("source"))
    return value if isinstance(value, str) and value.strip() else None


def producer_rights(path: Path | None) -> dict | None:
    if path is None:
        return None
    rights = read_object(path)
    for producer, entry in rights.items():
        if not isinstance(entry, dict) or not all(
            isinstance(entry.get(key), str) and entry[key].strip() for key in ("license", "revision", "evidence")
        ):
            raise ValueError(f"{producer}: expected reviewed license, revision and evidence")
    return rights


def attribution(record: dict, producer: str, rights: dict | None) -> dict | None:
    captured = record.get("attribution") or {}
    if captured.get("producer", producer) != producer:
        raise ValueError("attribution names a different producer from the recorded policy")
    if rights is None:
        return captured or None
    if producer not in rights:
        if (producer == "first-party-reference" and captured.get("license") == "LicenseRef-Halo"
                and captured.get("code_sha256") and captured.get("producer") == producer):
            return captured
        raise ValueError(f"{producer}: no reviewed publication rights entry")
    entry = rights[producer]
    if any(captured[key] != entry[key] for key in captured.keys() & entry.keys()):
        raise ValueError(f"{producer}: rights manifest contradicts recorded attribution")
    return {**entry, **captured, "producer": producer}


def stage_refusal_probe(stage: dict) -> str:
    """The probe an ungraded staged episode fails: a denied withheld read is a holdout touch, a rejected fit is a
    fit failure, and any other protocol breach (no commit, premature predict, sealed-stage edit) is a contract one."""
    if any(event.startswith("read:") for event in stage["denied"]):
        return "holdout_touch"
    return "fit" if stage.get("commit_rejected") else "contract"


def replay_arguments(item, stage: dict | None, solution_sha: str | None) -> dict | None:
    """Return the committed replay arguments, or None for a recorded protocol refusal (no executable grade)."""
    if not item.output.staged:
        if stage is not None:
            raise ValueError("unexpected stage receipt on a single-stage item")
        return {}
    if not isinstance(stage, dict) or type(stage.get("committed")) is not bool or not isinstance(stage.get("denied"), list):
        raise ValueError("missing or malformed committed-stage receipt")
    if not stage["committed"] or stage["denied"]:
        return None
    fit = stage.get("fit")
    if not isinstance(fit, str) or script_digest(fit) != stage.get("fit_sha256") or stage.get("script_sha256") != solution_sha:
        raise ValueError("committed fit or script digest does not match the staged bytes")
    return None if stage.get("predict_error") else {"committed_fit": fit}


def recorded_oracle(item, verdict: dict, digest: str) -> tuple[str | None, dict]:
    """Validate a captured offline label, distinguishing ungraded protocol failures from graded misses."""
    if verdict.get("oracle_sha256") != digest:
        raise ValueError("missing or stale oracle_sha256; recollect with the pinned oracle")
    if (verdict.get("family"), verdict.get("variant")) != (item.family, item.variant):
        raise ValueError("verdict does not match the manifest family and variant")
    reward = verdict.get("reward")
    if type(reward) not in (int, float) or reward not in (0, 1):
        raise ValueError("expected an exact binary oracle reward")
    solution = verdict.get("solution")
    if solution != "missing" and (
        not isinstance(solution, str) or len(solution) != 64 or any(c not in "0123456789abcdef" for c in solution)
    ):
        raise ValueError("missing or invalid graded solution identity")
    solution_sha = None if solution == "missing" else solution
    stage = verdict.get("stage")
    options = replay_arguments(item, stage, solution_sha)
    probes = verdict.get("probes", {})
    if not isinstance(probes, dict) or probes.keys() - set(PROBES) or any(
        status not in (PASS, FAIL, INCONCLUSIVE, NOT_APPLICABLE) for status in probes.values()
    ):
        raise ValueError("invalid oracle probe verdicts")
    if options is None and stage["committed"] and not stage["denied"]:
        disposition = "predict_error"
        consistent = (reward == 0 and probes == {"contract": FAIL}
                      and verdict.get("failed", {}).get("contract") == stage["predict_error"])
    elif options is None:
        disposition = "stage_rejected"
        consistent = reward == 0 and probes == {stage_refusal_probe(stage): FAIL}
    elif solution_sha is None:
        disposition, consistent = "missing_solution", reward == 0 and not probes
    else:
        disposition = "graded"
        passed = probes.get("contract") == PASS and all(s in (PASS, NOT_APPLICABLE) for s in probes.values())
        consistent = "contract" in probes and int(passed) == reward
    if not consistent:
        raise ValueError("recorded reward, probe verdicts and protocol disposition disagree")
    return solution_sha, {"disposition": disposition, "seed": grade_seed(item.item_id), "probes": probes, "stage": stage}


def episode_evidence(path, record, messages, *, receipt, reward, solution_sha, regrade_seconds=None) -> dict:
    info = record["info"]
    stats = record.get("stats") or info.get("eval_stats") or {}
    timing = dict(info.get("timing") or record.get("timing") or {})
    for key in ("elapsed_s", "duration_s", "wall_time_s", "latency_s", "episode_seconds", "grader_seconds"):
        for source in (stats, record, info):
            if source.get(key) is not None:
                timing[key] = source[key]
                break
    if regrade_seconds is not None:
        timing["regrade_seconds"] = regrade_seconds
    return {
        "lineage": {
            "file": Path(path).name,
            "index": record.get("index"),
            "sample": record.get("sample_index"),
            "episode_sha256": json_digest(record),
        },
        "solution_sha256": solution_sha,
        "trace_sha256": json_digest(messages),
        "reward": int(reward),
        "oracle_receipt": receipt,
        "timing": timing,
        "counts": {
            "assistant_turns": sum(m["role"] == "assistant" for m in messages),
            "tool_calls": sum(len(m.get("tool_calls") or ()) for m in messages if m["role"] == "assistant"),
            "completion_tokens": stats.get("completion_tokens"),
        },
    }
