"""Sample actual training rows and compare them to the source captures, rights and executable oracle."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from random import Random

from datasets import load_from_disk
from jinja2 import TemplateError

from halo.checkpoint.reading import detect_model_type
from halo.environments.episodes.episode_keys import (
    EPISODE_ERROR_KEY,
    EPISODE_INVALID_KEY,
    SANDBOX_FAULT_INFRA,
    SANDBOX_FAULT_KEY,
)
from tread_quant.budgets import TRACK_FAMILIES, load_budget_preregistration
from tread_quant.families import get_family
from tread_quant.gate_policy import file_sha256, read_object, write_receipt
from tread_quant.halo_env import ITEM_KEY, VERDICT_KEY, tool_schemas
from tread_quant.offline_rows import offline_messages
from tread_quant.oracle_provenance import oracle_digest
from tread_quant.oracles import grade, grade_seed
from tread_quant.references import SOURCE as REFERENCE_SOURCE
from tread_quant.replay import SOURCES_PATH, validate_source
from tread_quant.row_provenance import (
    IDENTITY_FIELDS,
    attribution,
    episode_evidence,
    episode_producer,
    json_digest,
    producer_rights,
    recorded_oracle,
    replay_arguments,
)
from tread_quant.runner import script_digest
from tread_quant.sandbox import build_executor
from tread_quant.store import TRAIN, Manifest, read_episodes, read_jsonl
from tread_quant.traces import (
    MAX_SFT_TOKENS,
    TRACKS,
    TraceRenderer,
    final_message,
    has_untrainable_turn,
    render_check,
    submitted_solution,
    supervised_messages,
    written_solution,
)

SCHEMA = "tread-row-audit/1"
SAMPLE_SIZE = 100


def _sample(rows, seed):
    rng, sample, count = Random(seed), [], 0
    for count, row in enumerate(rows, 1):
        if count <= SAMPLE_SIZE:
            sample.append((count, row))
        elif (slot := rng.randrange(count)) < SAMPLE_SIZE:
            sample[slot] = count, row
    return count, sorted(sample, key=lambda pair: pair[0])


def _bundle_pins(directory):
    # Pin only the files used by save_to_disk, not later map caches written alongside the shards.
    files = [directory / "dataset_dict.json"]
    for split in read_object(files[0])["splits"]:
        if split not in ("train", "test"):
            raise ValueError("expected a traces train/test bundle")
        root = directory / split
        state = root / "state.json"
        files.extend((state, root / "dataset_info.json"))
        for shard in read_object(state)["_data_files"]:
            name = shard["filename"]
            if name != Path(name).name:
                raise ValueError("unexpected shard outside the bundle split")
            files.append(root / name)
    return {p.relative_to(directory).as_posix(): file_sha256(p) for p in files}


def _parts(row):
    if "completions" not in row:
        yield row, row["messages"], row.get("reward")
        return
    if set(row["rewards"]) != {0, 1}:
        raise ValueError("offline group is not mixed")
    for evidence, completion, reward in zip(
        json.loads(row["provenance"]), row["completions"], row["rewards"], strict=True
    ):
        yield evidence, row["prompt"] + completion, reward


def _unpack(row, bundled):
    if not isinstance(row, dict):
        raise ValueError("expected row object")
    if not bundled:
        return row
    evidence = json.loads(row["provenance"])
    if not isinstance(evidence, dict) or evidence.keys() & (row.keys() - {"provenance"}):
        raise ValueError("bundle provenance conflicts with training columns")
    return {
        **row,
        **evidence,
        "messages": json.loads(row["messages"]),
        "attribution": json.loads(row["attribution"]) if row.get("attribution") else None,
    }


def _licensed_replay(row, sources):
    origin = row["attribution"]
    source = sources[row["source"]]
    validate_source(source)
    for key in ("hub_id", "revision", "license", "license_url", "card_url", "attribution", "split"):
        if origin.get(key) != source[key]:
            raise ValueError(f"licensed replay {key} differs from the approved source")
    mode = row["replay_mode"]
    if (
        not origin.get("upstream_id")
        or mode not in ("dataset", "generate")
        or bool(origin.get("generated_by")) != (mode == "generate")
    ):
        raise ValueError("unattributed replay row or missing generation policy")
    prompt = [(m["role"], " ".join(m["content"].split())) for m in row["messages"] if m["role"] in ("system", "user")]
    prompt_sha = script_digest(json.dumps(prompt, ensure_ascii=False, allow_nan=False))
    if row["item_id"] != f"{row['source']}:{prompt_sha}":
        raise ValueError("replay prompt does not match its source ID")
    if row.get("reward") is not None or row.get("oracle_sha256") is not None:
        raise ValueError("licensed replay cannot claim an executable reward")
    if "provenance" in row and (
        row.get("oracle_receipt") != {"disposition": "not_applicable"}
        or row.get("producer") != (origin.get("generated_by") or row["source"])
        or row.get("trace_sha256") != json_digest(row["messages"])
    ):
        raise ValueError("invalid bundled replay provenance")
    check = {
        "disposition": "licensed_replay",
        "source": row["source"],
        "upstream_id": origin["upstream_id"],
        "license": origin["license"],
    }
    if row.get("stratum") is not None:
        borrowed = row.get("tools_from") or {}
        if (
            row["stratum"] != "tool-abstention"
            or mode != "dataset"
            or sources.get(borrowed.get("source"), {}).get("adapter") != "hermes"
            or not borrowed.get("upstream_id")
            or not row.get("tools")
            or any(m["role"] == "tool" or m.get("tool_calls") for m in row["messages"])
        ):
            raise ValueError("invalid tool-abstention replay row")
        check |= {"stratum": row["stratum"], "tools_from": borrowed}
    return check


def _research(row, evidence, messages, reward, item, original, oracle_sha, rights, grader, target_track):
    path, meta, record = original
    info, verdict = record["info"], record["info"][VERDICT_KEY]
    producer = episode_producer(meta, record)
    if not producer or row.get("producer") != producer or row.get("source") != producer:
        raise ValueError("row producer/source differs from the recorded policy")
    origin = attribution(record, producer, rights)
    if origin != row.get("attribution") or not origin or not origin.get("license"):
        raise ValueError("missing or mismatched producer rights; supply the reviewed rights manifest")
    if producer not in rights and (
        producer != REFERENCE_SOURCE
        or origin.get("code_sha256") != evidence.get("solution_sha256")
        or script_digest(get_family(item.family).reference(item.variant).render(item))
        != evidence.get("solution_sha256")
    ):
        raise ValueError("research producer has no pinned reference program or reviewed rights entry")
    if (
        meta.get("split", TRAIN) != TRAIN
        or record.get("id", item.item_id) != item.item_id
        or info.get(ITEM_KEY, item.item_id) != item.item_id
        or record.get("done") is not True
        or record.get("truncated") is not False
        or record.get("generation_error")
        or info.get(EPISODE_ERROR_KEY)
        or info.get(EPISODE_INVALID_KEY)
        or info.get(SANDBOX_FAULT_KEY) == SANDBOX_FAULT_INFRA
        or has_untrainable_turn(info, record["messages"])
    ):
        raise ValueError("original is not an eligible completed training episode")
    if (
        type(reward) not in (int, float)
        or reward not in (0, 1)
        or reward != evidence.get("reward")
        or reward != verdict.get("reward")
    ):
        raise ValueError("training and recorded oracle rewards disagree")
    if row["oracle_sha256"] != oracle_sha or verdict.get("oracle_sha256", oracle_sha) != oracle_sha:
        raise ValueError("oracle digest drift")
    canonical = record["messages"]
    if "completions" in row:
        expected_messages = offline_messages(canonical)
        sha, expected_receipt = recorded_oracle(item, verdict, oracle_sha)
        if (
            sha != evidence["solution_sha256"]
            or {k: v for k, v in evidence["oracle_receipt"].items() if k != "script"} != expected_receipt
        ):
            raise ValueError("offline receipt differs from its grading capture")
    else:
        written = written_solution(messages)
        if reward != 1 or written is None or script_digest(written) != evidence["solution_sha256"]:
            raise ValueError("unverified or unwritten solution in a supervised row")
        full = supervised_messages(canonical)
        expected_messages = full
        if target_track == "ft-hf" or (target_track is None and messages != full):
            expected_messages = supervised_messages(canonical, drop_reasoning=True)
        if "source_trace_sha256" in evidence and evidence["source_trace_sha256"] not in (
            json_digest(full),
            json_digest(expected_messages),
        ):
            raise ValueError("bundle source trace digest mismatch")
    if messages != expected_messages or evidence["trace_sha256"] != json_digest(messages):
        raise ValueError("training messages do not match the capture and trace digest")
    if [m["content"].strip() for m in messages if m["role"] == "user"] != [item.prompt.strip()]:
        raise ValueError("training prompt differs from the manifest")
    if json.loads(row["tools"]) != (meta.get("tools") or tool_schemas()):
        raise ValueError("training tools differ from collection")
    receipt = evidence["oracle_receipt"]
    if receipt["seed"] != grade_seed(item.item_id) or receipt["stage"] != verdict.get("stage"):
        raise ValueError("regrade seed or stage receipt mismatch")
    sha = evidence["solution_sha256"]
    source_evidence = episode_evidence(path, record, messages, receipt=receipt, reward=reward, solution_sha=sha)
    if any(evidence[key] != source_evidence[key] for key in ("lineage", "counts")):
        raise ValueError("capture lineage or tool/token counts differ")
    timing = dict(evidence["timing"])
    if "completions" not in row:
        elapsed = timing.pop("regrade_seconds")
        if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError("invalid regrade timing")
    if timing != source_evidence["timing"]:
        raise ValueError("captured timing differs")
    options = replay_arguments(item, receipt["stage"], sha)
    label = receipt["disposition"]
    if label == "graded":
        solution = submitted_solution(messages, verdict)
        if (
            solution is None
            or options is None
            or sha != verdict.get("solution")
            or ("script" in receipt and receipt["script"] != solution)
        ):
            raise ValueError("no matching frozen program and stage for regrade")
        replay = grade(
            grader,
            solution,
            item,
            get_family(item.family),
            message=final_message(messages),
            seed=receipt["seed"],
            **options,
        )
        probes = {name: probe.status for name, probe in replay.probes.items()}
        if (
            replay.infra_error
            or replay.reward != reward
            or probes != receipt["probes"]
            or probes != verdict.get("probes", probes)
        ):
            raise ValueError(
                f"regrade differs: reward={replay.reward}, probes={probes}, infrastructure={bool(replay.infra_error)}"
            )
        regrade = {"reward": replay.reward, "probes": probes, "runs": replay.runs}
    else:
        # These valid misses never ran an executable grade; do not credit them with a replay that did not occur.
        if (
            "completions" not in row
            or reward != 0
            or label not in ("missing_solution", "stage_rejected", "predict_error")
        ):
            raise ValueError("unexpected non-executable disposition")
        regrade = {"reward": 0, "disposition": label, "probes": receipt["probes"], "runs": 0}
    return {
        "producer": producer,
        "license": origin["license"],
        "trace_sha256": evidence["trace_sha256"],
        "lineage": evidence["lineage"],
        "timing": evidence["timing"],
        "counts": evidence["counts"],
        "regrade": regrade,
    }


def audit_rows(rows: Path, manifests, *, seed, grader, trajectories=(), rights=None, renderer=None, track=None):
    bundled = rows.is_dir()
    pins = {
        "rows": _bundle_pins(rows) if bundled else file_sha256(rows),
        "manifests": sorted(file_sha256(Path(p)) for p in manifests),
        "trajectories": sorted(file_sha256(Path(p)) for p in trajectories),
        "oracle_sha256": oracle_digest(),
        "rights": file_sha256(rights) if rights else None,
        "replay_sources": file_sha256(SOURCES_PATH),
        "track": track,
    }
    if renderer is not None:
        budget = load_budget_preregistration().families[TRACK_FAMILIES[track]]
        pins["renderer"] = json_digest(
            [
                renderer.tokenizer.backend_tokenizer.to_str(),
                renderer.tokenizer.chat_template,
                renderer.marker,
                renderer.packing,
                sorted(renderer.eos),
            ]
        )
    corpus = load_from_disk(str(rows))["train"] if bundled else read_jsonl(rows)
    if bundled:
        count = len(corpus)
        selected = [(i + 1, corpus[i]) for i in sorted(Random(seed).sample(range(count), min(count, SAMPLE_SIZE)))]
    else:
        count, selected = _sample(corpus, seed)
    manifest = Manifest.load(*manifests)
    origins = producer_rights(rights) or {}
    sources = {f"replay:{s['hub_id']}@{s['revision']}": s for s in read_object(SOURCES_PATH)["sources"]}
    ids = {row.get("item_id") for _, row in selected if isinstance(row, dict) and isinstance(row.get("item_id"), str)}
    captured = {}
    for path, meta, record in read_episodes(trajectories):
        if (record.get("id") or (record.get("info") or {}).get(ITEM_KEY)) in ids:
            captured[Path(path).name, json_digest(record), episode_producer(meta, record)] = (path, meta, record)
    sample, strata = [], Counter()
    for number, raw in selected:
        entry = {"row": number, "checks": [], "errors": []}
        sample.append(entry)
        try:
            row = _unpack(raw, bundled)
            entry.update(item_id=row["item_id"], source=row["source"])
            if row.get("replay_mode"):
                if row["item_id"] in manifest:
                    raise ValueError("research item mislabelled as general replay")
                check = _licensed_replay(row, sources)
                entry["checks"].append(check)
                strata["licensed_replay" + ("/" + check["stratum"] if "stratum" in check else "")] += 1
            else:
                item = manifest.item(row["item_id"])
                identity = manifest.record(item.item_id)
                if (
                    item.split != TRAIN
                    or get_family(item.family).protected
                    or item.pair_id != identity["pair_id"]
                    or any(row[key] != identity[key] for key in IDENTITY_FIELDS)
                ):
                    raise ValueError("row differs from its trusted train identity")
                entry.update(family=item.family, variant=item.variant, expected_claim_status=item.truth.status)
                strata[f"{item.family}/{item.variant}/{item.truth.status}"] += 1
                for evidence, messages, reward in _parts(row):
                    key = evidence["lineage"]["file"], evidence["lineage"]["episode_sha256"], row["producer"]
                    if key not in captured:
                        raise ValueError("no matching original trajectory for this producer and episode digest")
                    entry["checks"].append(
                        _research(
                            row,
                            evidence,
                            messages,
                            reward,
                            item,
                            captured[key],
                            pins["oracle_sha256"],
                            origins,
                            grader,
                            track if bundled else None,
                        )
                    )
            if renderer is not None and "completions" not in row:
                checked = render_check(
                    [row],
                    renderer.model,
                    renderer.chat_template,
                    renderer.marker,
                    renderer.packing,
                    renderer=renderer,
                    budget=budget,
                )
                entry["native_render"] = {
                    k: checked[k] for k in ("tokens", "served_prefix", "problems", "budget_drops")
                }
                if checked["problems"] or checked["budget_dropped"] or checked["tokens"]["max"] > MAX_SFT_TOKENS:
                    raise ValueError("native render or target budget failed")
        except (AttributeError, KeyError, IndexError, TypeError, ValueError, TemplateError) as exc:
            entry["errors"].append(str(exc))
    return {
        "schema": SCHEMA,
        "verdict": "pass" if sample and not any(r["errors"] for r in sample) else "block",
        "seed": seed,
        "population": count,
        "sample_size": len(sample),
        "shorter_census": count < SAMPLE_SIZE,
        "human_review": "pending",
        "pins": pins,
        "strata": dict(sorted(strata.items())),
        "sample": sample,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, required=True, help="JSONL rows or a traces bundle (train split only)")
    parser.add_argument("--manifest", type=Path, nargs="+", required=True)
    parser.add_argument("--trajectories", type=Path, nargs="+", required=True, help="Original episode captures")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--rights", type=Path)
    parser.add_argument("--track", choices=TRACKS)
    parser.add_argument("--tokenizer", type=Path, help="Local native tokenizer for the SFT track")
    parser.add_argument(
        "--expect-receipt", type=Path, help="Require the same inputs, seed and sample as the early audit"
    )
    parser.add_argument("--out", type=Path, required=True, help="New JSON receipt for human review")
    args = parser.parse_args(argv)
    try:
        if args.out.exists() or args.out.resolve().is_relative_to(args.rows.resolve()):
            raise ValueError("use a new receipt outside the input dataset")
        if bool(args.track) != bool(args.tokenizer):
            raise ValueError("--track and --tokenizer must be supplied together")
        renderer = None
        if args.track:
            spec = TRACKS[args.track]
            tokenizer = str(args.tokenizer.resolve(strict=True))
            if detect_model_type(tokenizer) != spec.model_type:
                raise ValueError("tokenizer snapshot does not match the audit track")
            renderer = TraceRenderer(tokenizer, spec.chat_template, spec.marker, spec.packing, local_only=True)
        report = audit_rows(
            args.rows,
            args.manifest,
            seed=args.seed,
            grader=build_executor("bwrap"),
            trajectories=args.trajectories,
            rights=args.rights,
            renderer=renderer,
            track=args.track,
        )
        if args.expect_receipt:
            prior = read_object(args.expect_receipt, SCHEMA)
            if prior["verdict"] != "pass" or any(
                prior[k] != report[k] for k in ("pins", "seed", "population", "sample")
            ):
                report.update(verdict="block", mismatch="does not reproduce the pinned early audit")
        write_receipt(args.out, report)
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    return 0 if report["verdict"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
