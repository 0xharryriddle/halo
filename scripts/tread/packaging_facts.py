"""Read final-run artifacts into display strings and fill `{{fact:KEY}}` in packaging templates.

Nothing here is typed in by hand: every value comes from a file under `--drive` (default
~/.cache/tq-ops/drive). `{{LADDER:...}}` and `{{PENDING:...}}` stay in the output until their own artifact exists;
`--ladder` fills the `{{LADDER:<model>}}` rows from a ladder summary. Run from the repository root with halo-private's venv (pyarrow, ruamel.yaml):

    python scripts/tread/packaging_facts.py              # render every template listed in OUTPUTS
    python scripts/tread/packaging_facts.py --facts      # print the fact table
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pyarrow as pa
from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap
from ruamel.yaml.scalarstring import DoubleQuotedScalarString as Q
from ruamel.yaml.scalarstring import SingleQuotedScalarString as S

ROOT = Path(__file__).resolve().parents[2]
DRIVE = Path.home() / ".cache/tq-ops/drive"
RECEIPTS = Path.home() / ".cache/tq-ops/receipts"
QWEN_BUNDLE = Path.home() / ".cache/tq-data/5efd2c48/sft-qwen3-v4"
FAMILIES = ("purged-cross-validation", "corporate-actions", "timestamp-alignment")
ARMS = {"raw": "raw-base", "prompted": "prompted-base", "trained": "trained"}
OUTPUTS = {
    "competition/templates/model-card-ft-gpt-oss.md": "competition/cards/model-card-ft-gpt-oss.md",
    "competition/templates/model-card-ft-hf.md": "competition/cards/model-card-ft-hf.md",
    "competition/templates/dataset-card.md": "competition/cards/dataset-card.md",
    "competition/templates/space-ft-gpt-oss.md": "competition/spaces/ft-gpt-oss/README.md",
    "competition/templates/space-ft-hf.md": "competition/spaces/ft-hf/README.md",
    "competition/templates/SUBMISSION-ft-gpt-oss.md": "competition/drafts/SUBMISSION.ft-gpt-oss.md",
    "competition/templates/SUBMISSION-ft-hf.md": "competition/drafts/SUBMISSION.ft-hf.md",
}
# With --v2 the gpt-oss pages render from competition/templates/v2/ instead; the v1 templates stay for the ablation.
V2_OUTPUTS = {
    "competition/templates/v2/model-card-ft-gpt-oss.md": "competition/cards/model-card-ft-gpt-oss.md",
    "competition/templates/v2/dataset-card.md": "competition/cards/dataset-card.md",
    "competition/templates/v2/space-ft-gpt-oss.md": "competition/spaces/ft-gpt-oss/README.md",
    "competition/templates/v2/SUBMISSION-ft-gpt-oss.md": "competition/drafts/SUBMISSION.ft-gpt-oss.md",
}
_PLACEHOLDER = re.compile(r"\{\{(fact|LADDER|PENDING):([^{}]+)\}\}")


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def usd(value):
    return f"${float(value):.2f}"


def volume_path(volume, path):
    """A Modal volume path without the container's `/outputs` mount point, named by its volume."""
    return f"Modal volume `{volume}`: {path.removeprefix('/outputs')}"


def train_facts(key, config, pinned, state, sha=None):
    """LR, rank and alpha come from the track's config; the run's pinned recipe and trainer_state must agree with it."""
    safe = YAML(typ="safe")
    cfg = safe.load((ROOT / "tread_quant/configs" / config).read_text(encoding="utf-8"))
    run = safe.load(Path(pinned).read_text(encoding="utf-8"))
    state = _read(state)
    if sha:
        assert _sha(pinned) == sha, f"{pinned} is not the locked recipe"
    for field in ("learning_rate", "lora_r", "lora_alpha"):
        assert cfg[field] == run[field], f"{config} {field} differs from the pinned recipe"
    if Path(config).parent.name == "release":
        drop = {"dataset"}
        assert {k: v for k, v in cfg.items() if k not in drop} == {k: v for k, v in run.items() if k not in drop}, (
            f"{config} differs from the pinned recipe beyond the dataset path"
        )
    peak = max(h["learning_rate"] for h in state["log_history"] if "learning_rate" in h)
    assert peak == run["learning_rate"] and state["epoch"] == run["num_train_epochs"]
    return {
        f"{key}.lr": f"{cfg['learning_rate']:g}",
        f"{key}.rank": str(cfg["lora_r"]),
        f"{key}.alpha": str(cfg["lora_alpha"]),
        f"{key}.epochs": f"{run['num_train_epochs']:g}",
        f"{key}.config_epochs": f"{cfg['num_train_epochs']:g}",
        f"{key}.steps": str(state["global_step"]),
        f"{key}.pinned_sha": _sha(pinned)[:8],
    }


def pp(value):
    return f"{value:+.2f}".replace("-", "\u2212") + " pp"


def interval(ci):
    return "[" + ", ".join("0.00" if round(x, 2) == 0 else f"{x:+.2f}".replace("-", "\u2212") for x in ci) + "]"


def pct(n, d):
    return f"{100 * n / d:.1f}%"


def count(arm):
    return f"{arm['passes']}/{arm['scheduled']}"


def _arms(block, facts, prefix):
    for short, name in ARMS.items():
        arm = block["arms"][name]
        facts[f"{prefix}.{short}"] = count(arm)
        facts[f"{prefix}.{short}.pct"] = pct(arm["passes"], arm["scheduled"])
        facts[f"{prefix}.{short}.num"] = f"{100 * arm['passes'] / arm['scheduled']:.2f}"
        facts[f"{prefix}.{short}.passes"] = str(arm["passes"])


def _contrast(contrast, facts, prefix):
    cell = contrast["item_weighted"]
    facts[prefix] = f"{pp(cell['effect_pp'])} {interval(cell['ci95_pp'])}"
    facts[f"{prefix}.method"] = cell["interval_method"]
    if "discordance" in contrast:
        facts[f"{prefix}.wl"] = f"{contrast['discordance']['wins']} wins, {contrast['discordance']['losses']} losses"


def _composition(rows, prefix):
    """Counts by origin: first-party reference, hosted teacher, and replay by source."""
    counts = {}
    for row in rows:
        attribution = row["attribution"]
        producer = (json.loads(attribution) if isinstance(attribution, str) else attribution or {}).get("producer")
        key = "teacher" if producer and "gpt-oss-120b" in producer else "first_party" if producer else "replay"
        counts[key] = counts.get(key, 0) + 1
        if key == "replay":
            name = "oasst1" if "oasst1" in row["source"] else "hermes" if "hermes" in row["source"] else "other"
            counts[f"replay.{name}"] = counts.get(f"replay.{name}", 0) + 1
    out = {f"{prefix}.rows": str(sum(counts[k] for k in ("first_party", "teacher", "replay") if k in counts))}
    for key in ("first_party", "teacher", "replay", "replay.oasst1", "replay.hermes", "replay.other"):
        out[f"{prefix}.{key}"] = str(counts.get(key, 0))
    return out


def _arrow_tables(directory):
    for split in ("train", "test"):
        with pa.memory_map(str(directory / split / "data-00000-of-00001.arrow")) as handle:
            try:
                table = pa.ipc.open_stream(handle).read_all()
            except pa.ArrowInvalid:
                table = pa.ipc.open_file(handle).read_all()
        yield split, table


def _arrow_rows(directory):
    for _, table in _arrow_tables(directory):
        yield from table.select(["attribution", "source"]).to_pylist()


def wilson(k, n, z=1.96):
    """Wilson score interval in percent, one decimal, as the ladder summary prints it."""
    p = k / n
    scale = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / scale
    half = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / scale
    return round(100 * (centre - half), 1), round(100 * (centre + half), 1)


def _interval_note(wins, losses):
    """Name an interval that rests on almost no discordant items: with none, `summary.py` falls back to Hoeffding."""
    if wins + losses == 0:
        return " (Hoeffding fallback: no item differs, so the percentile bootstrap degenerates)"
    if wins + losses < 5:
        return f" (bootstrap on only {wins + losses} discordant items)"
    return ""


def _general_facts(summary, details, prefix):
    """Paired retention deltas per stratum, the caps, and one Regressions-table row per stratum."""
    caps = summary["caps"]
    facts = {
        f"{prefix}.cap.stratum": pp(-caps["max_stratum_loss_pp"]),
        f"{prefix}.cap.macro": pp(-caps["max_macro_loss_pp"]),
        f"{prefix}.breached": ", ".join(caps["breached"]),
        f"{prefix}.verdict": caps["verdict"],
    }
    discordant = {d["stratum"]: d for d in details["paired"]}
    for row in summary["paired"]:
        stratum, delta = row["stratum"], pp(row["diff_pp"])
        span = interval((row["ci_lo_pp"], row["ci_hi_pp"]))
        cap = caps["max_macro_loss_pp" if stratum == "macro" else "max_stratum_loss_pp"]
        verdict = "**breached**" if stratum in caps["breached"] else "within cap"
        note = _interval_note(discordant[stratum]["wins"], discordant[stratum]["losses"])
        facts[f"{prefix}.{stratum}"] = f"{delta} {span}"
        facts[f"{prefix}.{stratum}.pp"] = delta
        facts[f"{prefix}.row.{stratum}"] = (
            f"| {stratum} | {row['n_items']} | {delta} | {span}{note} | {pp(-cap)} | {verdict} |"
        )
    return facts


def _end_facts(primary, prefix):
    """Episode end reasons per arm: per-seed final answers, pooled turn-cap and output-budget counts."""
    seeds = {}
    for run in primary["inputs"]["trajectories"]:
        seeds.setdefault(run["arm"], {})[run["seed"]] = run["end_reasons"]
    facts = {}
    for short, name in ARMS.items():
        runs = [seeds[name][s] for s in sorted(seeds[name])]
        total = sum(sum(r.values()) for r in runs)
        for reason, label in (
            ("final_answer", "final_answer"),
            ("turn_cap", "turn_cap"),
            ("output_budget_exhausted", "output_budget"),
        ):
            facts[f"{prefix}.{short}.{label}"] = "/".join(str(r[reason]) for r in runs)
            facts[f"{prefix}.{short}.{label}.total"] = str(sum(r[reason] for r in runs))
        facts[f"{prefix}.{short}.final_answer.pct"] = pct(sum(r["final_answer"] for r in runs), total)
        facts[f"{prefix}.{short}.episodes"] = str(total)
        facts[f"{prefix}.per_seed"] = str(sum(runs[0].values()))
    return facts


def _witness_facts(final, prefix):
    """Look-ahead witnesses per arm over the final's episodes. The dashboard's leak rate is witnessed / numeric pass
    (`matrix/eval_summary.json` funnel); beside it, the unconditional count over every episode the oracle graded
    (an episode's `tread_quant_verdict` carries a `witness` only when the oracle reran its script)."""
    funnel = {f["arm"]: f for f in _read(final / "matrix/eval_summary.json")["funnel"]}
    facts = {}
    for short, name in ARMS.items():
        assert funnel[name]["infra_invalid"] == 0, f"{name} has infrastructure-invalid episodes"
        graded = witnessed = 0
        for path in sorted((final / "matrix" / name).glob("seed-*.jsonl")):
            with path.open(encoding="utf-8") as handle:
                for row in map(json.loads, handle):
                    verdict = (
                        (row.get("info") or {}).get("tread_quant_verdict") if row.get("type") == "episode" else None
                    )
                    if verdict and verdict.get("witness") is not None:
                        graded += 1
                        witnessed += verdict["witness"] == "witnessed"
        assert witnessed >= funnel[name]["witnessed"]
        facts[f"{prefix}.{short}.graded"] = str(graded)
        facts[f"{prefix}.{short}.witnessed"] = str(witnessed)
        facts[f"{prefix}.{short}.rate"] = f"{100 * witnessed / graded:.2f}%"
        facts[f"{prefix}.{short}.leak"] = f"{funnel[name]['witnessed']}/{funnel[name]['numeric_pass']}"
        facts[f"{prefix}.{short}.episodes"] = str(funnel[name]["total"])
    return facts


def gpt_oss_facts(drive):
    final = drive / "oss-final"
    facts = {}
    primary = _read(final / "matrix/primary_analysis.json")
    assert primary["schema"] == "tread-primary-analysis/1" and primary["split"] == "final"
    facts["oss.decision"] = primary["decision"]
    facts["oss.seeds"] = str(len(primary["seeds"]))
    facts["oss.prereg_sha"] = primary["preregistration_sha256"][:8]
    facts["oss.final_split_sha"] = primary["final_split_sha256"][:8]
    facts["oss.primary.items"] = str(primary["primary"]["scheduled_items"])
    _arms(primary["primary"], facts, "oss.primary")
    for name, key in (("raw-base", "vs_raw"), ("prompted-base", "vs_prompted")):
        _contrast(primary["primary"]["contrasts"][name], facts, f"oss.primary.{key}")
        facts[f"oss.primary.{key}.interpretation"] = primary["primary"]["contrasts"][name]["interpretation"]
    for family in FAMILIES:
        block = primary["primary"]["by_family"][family]["arms"]
        facts[f"oss.family.{family}"] = " / ".join(str(block[arm]["passes"]) for arm in ARMS.values())
        for short, name in ARMS.items():
            facts[f"oss.family.{family}.{short}"] = str(block[name]["passes"])
    for cohort in ("eval_in", "pooled", "clean_twin"):
        _arms(primary["secondary"][cohort], facts, f"oss.all.{cohort}")
    twin = primary["secondary"]["trap_twin_outcomes"]["trained"]
    facts["oss.all.trained_both"] = str(twin["both"])
    facts["oss.all.pairs"] = str(sum(twin[k] for k in ("both", "neither", "trap_only", "twin_only", "unevaluable")))
    excluded = _read(final / "secondary_excluding_detected_overlap.json")
    facts["oss.x.items"] = str(excluded["n_items"])
    facts["oss.x.label"] = "excluding detected overlap"
    facts["oss.x.excluded_items"] = str(len(excluded["excluded_items"]))
    for cohort in ("eval_in", "pooled", "clean_twin"):
        _arms(excluded["secondary"][cohort], facts, f"oss.x.{cohort}")
    _contrast(excluded["secondary"]["pooled"]["contrasts"]["raw-base"], facts, "oss.x.pooled.vs_raw")
    general = _read(final / "general-locked/general_summary.json")
    details = _read(final / "general-locked/general_details.json")
    facts |= _general_facts(general, details, "oss.general")
    failures = [c for c in details["critical"] if c.get("arm") == "candidate"]
    facts["oss.general.critical"] = ", ".join(f"`{c['item_id']}`" for c in failures)
    facts["oss.general.n_critical"] = str(len(failures))
    funnel = _read(final / "diag/funnel.json")["cells"]
    for short, name in ARMS.items():
        cell = funnel[f"cohort|eval-out|trap|{name}|all"]
        for field in ("n", "contract_ok", "ran_solution", "no_read_or_list_at_all", "end_turn_cap"):
            facts[f"oss.funnel.{short}.{field}"] = str(cell[field])
        facts[f"oss.funnel.{short}.read_mean"] = f"{cell['read_or_list_calls_mean']:.2f}"
    lock = _read(final / "candidate-lock.json")
    facts["oss.lock.export"] = volume_path(lock["candidate"]["volume"], lock["candidate"]["export"])
    facts |= train_facts(
        "oss.train",
        "release/sft-gpt-oss-20b-v3b.yaml",
        final / "lock-src/oss-sft-v3b-pinned.yaml",
        drive / "dash-src/oss-final/checkpoint-758/trainer_state.json",
        lock["recipe"]["sha256"],
    )
    assert facts["oss.train.steps"] == str(lock["recipe"]["checkpoint_steps"]["count"])
    seed_check = _read(final / "seed-check.json")
    seeds = seed_check["arms"]
    for short, name in ARMS.items():
        facts[f"oss.seed.{short}"] = "/".join(
            str(seeds[name][s]["eval_out_trap_pass_of_90"]) for s in sorted(seeds[name])
        )
    first_turn = seed_check["canonical_first_turn"]["results"]
    for short, name in ARMS.items():
        facts[f"oss.seed.first_turn.{short}"] = str(first_turn[f"final/{name}"]["in_largest_identical_group"])
    shares = [first_turn[f"final/{name}"]["in_largest_identical_group"] for name in ARMS.values()]
    facts["oss.seed.first_turn.range"] = f"{min(shares)}\u2013{max(shares)}"
    facts["oss.seed.first_turn.n"] = str(first_turn["final/trained"]["episodes"])
    facts["oss.lock.adapter_sha"] = lock["candidate"]["adapter_sha256"][:8]
    facts["oss.lock.base_revision"] = lock["candidate"]["base_revision"]
    decontam = _read(final / "decontam-report.json")
    train_text = _read(final / "decontam-report.json")["inputs"]["train"]
    match = re.search(r"\((\d+) rows = train (\d+) \+ test (\d+)", train_text)
    facts["oss.bundle.rows_declared"], facts["oss.bundle.train"], facts["oss.bundle.test"] = match.groups()
    facts["oss.decontam.verdict"] = decontam["verdict"]
    rows = (json.loads(line) for line in (final / "decontam/sft-gpt-oss-bundle-rows.jsonl").read_text().splitlines())
    facts |= _composition(rows, "oss.bundle")
    assert facts["oss.bundle.rows"] == facts["oss.bundle.rows_declared"]
    facts |= _end_facts(primary, "oss.end")
    facts |= _witness_facts(final, "oss.witness")
    safe = YAML(typ="safe")
    contract = {
        name: safe.load((final / "matrix" / name / "eval-contract.yaml").read_text(encoding="utf-8"))
        for name in ARMS.values()
    }
    assert contract["raw-base"] == contract["prompted-base"] == contract["trained"], "arms differ in eval contract"
    for key, name in (
        ("temperature", "rollout_temperature"),
        ("top_p", "rollout_top_p"),
        ("top_k", "rollout_top_k"),
        ("max_tokens", "rollout_max_tokens"),
        ("max_episode_tokens", "rollout_max_episode_tokens"),
    ):
        facts[f"oss.eval.{key}"] = f"{contract['trained'][name]:g}"
    facts["oss.eval.draws"] = f"{primary['interval']['draws']:,}"
    blocks = [primary["primary"]["by_family"][f] for f in FAMILIES]
    assert len({(b["scheduled_items"], b["arms"]["trained"]["scheduled"]) for b in blocks}) == 1
    facts["oss.family.items"] = str(blocks[0]["scheduled_items"])
    facts["oss.family.n"] = str(blocks[0]["arms"]["trained"]["scheduled"])
    control = _read(final / "bf16-control.json")["arms"]
    bf16 = control["bf16-base"]
    assert control["trained"]["pooled"] == int(facts["oss.primary.trained.passes"])
    assert control["raw-base"]["pooled"] == int(facts["oss.primary.raw.passes"])
    n = sum(bf16["n_per_seed"])
    facts["oss.bf16.pass"], facts["oss.bf16.n"] = str(bf16["pooled"]), str(n)
    facts["oss.bf16.count"] = f"{bf16['pooled']}/{n}"
    facts["oss.bf16.pct"] = pct(bf16["pooled"], n)
    facts["oss.bf16.per_seed"] = "/".join(str(v) for v in bf16["per_seed_pass_of_90"])
    coverage = re.search(r"covered (\d+)/(\d+) .*?(\d+) Dec-5", excluded["coverage"])
    assert coverage[2] == facts["oss.bundle.first_party"], "overlap coverage is not about this bundle"
    facts["oss.x.cov.checked"], facts["oss.x.cov.total"], facts["oss.x.cov.unregenerated"] = coverage.groups()
    facts["oss.x.worlds"] = str(_read(final / "contaminated-worlds.json")["n_worlds"])
    return facts


def qwen_facts(drive):
    decision = _read(drive / "qwen-v4/phase3-decision.json")
    facts = {"qwen.verdict": decision["verdict"], "qwen.subject": volume_path("tread-runs", decision["subject"])}
    facts |= train_facts(
        "qwen.train",
        "release/sft-qwen3-4b-v4.yaml",
        drive / "v5/lfo/ref/qwen-sft-v4-pinned.yaml",
        drive / "qwen-v4/sft-trainer_state.json",
    )
    counts = decision["warm_start_dev_seed_pass_counts"]
    facts["qwen.dev.trained"] = counts["trained_v4"].split(" ")[0]
    facts["qwen.dev.raw"] = counts["raw_base_v3"].split(" ")[0]
    facts["qwen.dev.prompted"] = counts["prompted_base_v3"].split(" ")[0]
    general = _read(drive / "qwen-v4/gates/general_summary.json")
    assert general["set"] == "dev" and general["caps"] == decision["retention"]["caps"]
    for stratum, row in decision["retention"]["paired_pp"].items():
        assert row["diff_pp"] == round(next(r for r in general["paired"] if r["stratum"] == stratum)["diff_pp"], 2)
    details = _read(drive / "qwen-v4/gates/general_details.json")
    facts |= _general_facts(general, details, "qwen.general")
    facts["qwen.general.n_critical"] = str(len(decision["retention"]["candidate_critical_failures"]))
    facts |= _composition(_arrow_rows(QWEN_BUNDLE), "qwen.bundle")
    splits = {split: table.num_rows for split, table in _arrow_tables(QWEN_BUNDLE)}
    facts["qwen.bundle.train"], facts["qwen.bundle.test"] = str(splits["train"]), str(splits["test"])
    assert facts["qwen.bundle.rows"] == str(sum(splits.values()))
    facts["qwen.evidence_gap"] = decision["evidence_gap"].split(". ")[0].rstrip(".")
    return facts


def spend_facts(drive, ladder_path):
    """Platform spend from the receipts: Modal per-app billing, the final matrix's per-app spend and the ladder summary."""
    ladder = _read(ladder_path)
    facts = {"ladder.sha": _sha(ladder_path)[:8]}
    rows = [line.split("\t") for line in (RECEIPTS / "billing-by-app-2026-12-07.tsv").read_text().splitlines()]
    rows = [r for r in rows if len(r) == 4 and r[3].replace(".", "", 1).isdigit()]
    cost = {}
    for _, name, _, value in rows:
        cost[name] = cost.get(name, 0) + float(value)
    facts["modal.bill.total"] = usd(sum(cost.values()))
    facts["modal.bill.apps"] = str(len(rows))
    facts["modal.bill.through"] = max(r[2] for r in rows)
    named = {"eval": "tread-eval", "sandbox": "halo-sandbox", "replay": "tread-replay", "sft": "tread-sft"}
    for short, name in named.items():
        facts[f"modal.bill.{short}"] = usd(cost[name])
    facts["modal.bill.rest"] = usd(sum(v for k, v in cost.items() if k not in named.values()))
    final = {
        line.split()[0]: line.split()[-1] for line in (drive / "oss-final/spend-by-app.txt").read_text().splitlines()
    }
    facts["modal.final.total"] = usd(final["total"])
    facts["modal.final.metered"] = usd(final["metered"])
    facts["modal.ladder.delta"] = usd(sum(float(r["metered_delta_usd"]) for r in ladder["modal"]))
    proxy = {m["model"]: m["spend"]["est_usd_proxy"] for m in ladder["models"].values()}
    facts["nebius.ladder.gpt_oss_120b"] = usd(proxy["openai/gpt-oss-120b"])
    facts["nebius.ladder.deepseek"] = usd(proxy["deepseek-ai/DeepSeek-V4.1-Flash-1017"])
    facts["or.proxy.sol"] = usd(proxy["openai/gpt-6.2-sol"])
    facts["or.proxy.sonnet"] = usd(proxy["anthropic/claude-sonnet-5.5"])
    total, before = ladder["openrouter_key_usage_total_usd"], ladder["openrouter_key_usage_before_final_rows_usd"]
    facts["or.key.total"], facts["or.key.before"] = f"${total:.3f}", f"${before:.3f}"
    facts["or.key.delta"] = usd(total - before)
    facts |= ladder_facts(ladder)
    return facts


def load_facts(drive=DRIVE):
    drive = Path(drive)
    return gpt_oss_facts(drive) | qwen_facts(drive)


def _yaml_base(track):
    """The track's current manifest: this checkout's for ft-gpt-oss, the ft-hf branch's for ft-hf."""
    if track == "ft-gpt-oss":
        return (ROOT / "competition/submission.yaml").read_text(encoding="utf-8")
    return subprocess.run(
        ["git", "-C", str(ROOT), "show", "ft-hf:competition/submission.yaml"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def _point(label, baseline, value, n):
    """One result.points entry in percent of episodes (the manifest's unit); the label carries the true denominator."""
    return {
        "label": f"{label} (baseline {baseline}/{n}, value {value}/{n} episodes)",
        "baseline": round(100 * int(baseline) / int(n), 2),
        "value": round(100 * int(value) / int(n), 2),
    }


def submission_draft(track, facts):
    """Comment-preserving draft of submission.yaml with measured values filled and everything else left blank."""
    yaml = YAML()
    yaml.preserve_quotes = (
        True  # a quoted value must stay quoted: the manifest rejects quoted numbers and bare ones alike
    )
    yaml.width = 4096
    doc = yaml.load(_yaml_base(track))
    oss = track == "ft-gpt-oss"
    tracks = [Q(p) for p in ("modal", "nebius", "openrouter")] if oss else [Q("modal"), Q("nebius")]
    if list(doc["partner_tracks"]) != tracks:  # reassigning drops the comment that trails the list
        doc["partner_tracks"] = tracks
    doc["partner"]["used"] = (
        "modal: SFT, export, scoring and the oracle's grading sandboxes; nebius: gpt-oss-120b teacher rows and two reference-ladder rows; "
        "openrouter: two frontier reference-ladder rows (90 eval-out traps, seed 0)."
        if oss
        else "modal: SFT, export, development scoring and the oracle's grading sandboxes; nebius: gpt-oss-120b teacher rows."
    )
    doc["extra"]["model"] = Q("openai/gpt-oss-20b" if track == "ft-gpt-oss" else "Qwen/Qwen3-4B-Instruct-2507")
    doc["finetune"]["generated_with"] = [Q("nebius: openai/gpt-oss-120b")]
    doc["limitations"] = (
        "Held-out result adverse and retention blocked (general:locked tools and macro caps); final overlap check partial, "
        "'excluding detected overlap' is not 'uncontaminated'; run.command is the offline Docker scoring command, not "
        "rehearsed on a clean node (run.minutes empty, T66), and it does not run on the unmodified base commit."
        if track == "ft-gpt-oss"
        else "No final evaluation (D-100); development data only; retention blocked on general:dev; run.command is the "
        "offline Docker scoring command, not rehearsed on a clean node (run.minutes empty, T66)."
    )
    if track == "ft-gpt-oss" and "v2.decision" in facts:
        _v2_submission(doc, facts)
    elif track == "ft-gpt-oss":
        doc["title"] = "Verifier-gated SFT of gpt-oss-20b: in-distribution gains, adverse held-out result"
        doc["description"] = (
            "LoRA SFT of gpt-oss-20b on oracle-verified research-code trajectories plus licensed replay. The preregistered "
            f"held-out claim is not shown: eval-out trap pass {facts['oss.primary.trained']} trained vs "
            f"{facts['oss.primary.raw']} raw base ({facts['oss.primary.vs_raw']}). Gains are on the trained families only."
        )
        result = doc["result"]
        result["metric"] = "research_correct pass rate on eval-out traps (preregistered primary)"
        result["unit"] = "percent of episodes"
        result["baseline"] = float(facts["oss.primary.raw.num"])
        result["value"] = float(facts["oss.primary.trained.num"])
        result["repeats"] = int(facts["oss.seeds"])
        result["conditions"] = (
            "90 eval-out trap items, seeds 0-2, raw base is the official MXFP4 snapshot, identical Modal contexts, "
            "oracle-only reward; decision not_shown."
        )
        points = [
            _point(
                f"eval-out {family}",
                facts[f"oss.family.{family}.raw"],
                facts[f"oss.family.{family}.trained"],
                facts["oss.family.n"],
            )
            for family in FAMILIES
        ]
        points.append(
            _point(
                "eval-in, excluding detected overlap, in-distribution",
                facts["oss.x.eval_in.raw.passes"],
                facts["oss.x.eval_in.trained.passes"],
                facts["oss.x.eval_in.raw"].split("/")[1],
            )
        )
        if len(result["points"]) == len(points):  # edit in place: the section 4 banner trails the last entry
            for old, new in zip(result["points"], points, strict=True):
                old.update(new)
        else:
            result["points"] = points
        doc["notes"] = (
            "Adverse held-out result reported first (D-103); overlap handling in D-102; ladder rows are secondary."
        )
    else:
        doc["title"] = "Verifier-gated SFT of Qwen3-4B-Instruct-2507: development only"
        doc["description"] = (
            "LoRA SFT of Qwen3-4B-Instruct-2507 on oracle-verified trajectories plus licensed replay; no final evaluation was run."
        )
        doc["result"]["conditions"] = "No final evaluation (D-100); no result is claimed."
        doc["notes"] = "Dev warm-start panel only; see model card."
    out = io.StringIO()
    yaml.dump(doc, out)
    return out.getvalue()


COLUMNS = ("eval_out_trap", "eval_in_all_excl_overlap", "pooled_all_excl_overlap")
OURS = (
    ("trained", "gpt-oss-20b trained (SFT)", "final-epoch LoRA export"),
    ("raw-base", "gpt-oss-20b raw base", "MXFP4"),
    ("prompted-base", "gpt-oss-20b prompted base", "MXFP4 + methodology prompt"),
)


def ladder_facts(ladder):
    return {
        f"ladder.{key}.trap": f"{m['cohorts']['eval_out_trap']['pass']}/{m['cohorts']['eval_out_trap']['n']}"
        for key, m in ladder["models"].items()
    }


def _cell(c):
    return (c["pass"], c["n"], c["rate_pct"], *c["wilson95"]) if c and c["n"] else None


def ladder_table(ladder, facts):
    """The reference ladder as one table. Bold = best in column over all rows, underline = second best. Cells marked
    \u00b2 (the trained row on the families it trained on) are shown but not ranked, so in-distribution never reads as a win."""
    seeds = f"{facts['oss.seeds']} seeds"
    items = int(facts["oss.primary.items"])
    rows = []  # (group, label, setting, cells, marks, trained)
    for m in ladder["models"].values():
        scored = m["cohorts"]["pooled_all"]["n"]
        setting = "hosted, seed 0" + (
            f"; incomplete, {scored}/{m['scope_items']} items scored" if scored < m["scope_items"] else ""
        )
        marks = ("", "", "\u00b9" if m["scope_items"] == items else "")
        rows.append((0, m["model"], setting, [_cell(m["cohorts"].get(c)) for c in COLUMNS], marks, False))
    for key, label, setting in OURS:
        pooled = ladder["final_arms"][key]["seeds012_pooled_episodes"]
        marks = ("", "\u00b2", "\u00b2") if key == "trained" else ("", "", "")
        cells = [_cell(pooled.get(c)) for c in COLUMNS]
        rows.append((1, label, f"{setting}, {seeds}", cells, marks, key == "trained"))
    k, n = int(facts["oss.bf16.pass"]), int(facts["oss.bf16.n"])
    control = (k, n, round(100 * k / n, 1), *wilson(k, n))
    rows.append(
        (
            1,
            "gpt-oss-20b BF16 base (control)",
            f"BF16, {seeds}, eval-out traps only",
            [control, None, None],
            ("", "", ""),
            False,
        )
    )
    rows.sort(key=lambda r: (r[0], -(Fraction(r[3][0][0], r[3][0][1]))))

    def value(row, i):
        cell = row[3][i]
        return None if cell is None or row[4][i] == "\u00b2" else Fraction(cell[0], cell[1])

    top = [sorted({v for r in rows if (v := value(r, i)) is not None}, reverse=True)[:2] for i in range(3)]

    def show(row, i):
        cell = row[3][i]
        if cell is None:
            return "\u2014"
        text, v = f"{cell[2]:.1f}% ({cell[0]}/{cell[1]})", value(row, i)
        if v is not None and v == top[i][0]:
            text = f"**{text}**"
        elif v is not None and len(top[i]) > 1 and v == top[i][1]:
            text = f"<u>{text}</u>"
        return f"{text}{row[4][i]}<br><sub>Wilson {cell[3]}\u2013{cell[4]}</sub>"

    head = [
        "| Model | Eval-out traps<br><sub>" + f"{items} items; our arms {seeds} pooled</sub>"
        " | Eval-in, excl. overlap | Pooled, excl. overlap | Setting |",
        "|---|---|---|---|---|",
    ]
    body = [
        f"| {'\u25a0 **' + r[1] + '**' if r[5] else r[1]} | {show(r, 0)} | {show(r, 1)} | {show(r, 2)} | {r[2]} |"
        for r in rows
    ]
    return "\n".join(head + body)


def _figures_dir():
    return next((p / "tread/figures/out" for p in ROOT.parents if (p / "tread/figures/out").is_dir()), None)


def figure_facts(track, facts):
    """Caption title and body per figure: from tread/figures/out/<track>/captions.json when it exists, otherwise
    takeaway sentences built from the same facts."""
    f = facts
    if track == "ft-gpt-oss":
        captions = {
            "F1": (
                f"On families it had not seen, the trained model passed {f['oss.primary.trained.pct']} of trap episodes; "
                f"the raw base passed {f['oss.primary.raw.pct']} and the prompted base {f['oss.primary.prompted.pct']}.",
                f"Held-out trap passes, k/n episodes ({f['oss.primary.items']} items \u00d7 {f['oss.seeds']} seeds), Wilson 95% "
                f"intervals. Trained minus raw base: {f['oss.primary.vs_raw']}. The BF16 base ({f['oss.bf16.count']}) is a "
                "secondary control (D-113). Sources: evidence/matrix/primary_analysis.json, evidence/bf16-control.json.",
            ),
            "F2": (
                f"The same model passes {f['oss.x.eval_in.trained.pct']} of episodes from families it trained on and "
                f"{f['oss.primary.trained.pct']} of episodes from families it did not.",
                f"In-distribution episodes excluding detected overlap ({f['oss.x.items']} items; trained on these families) "
                "against held-out trap episodes. Sources: evidence/secondary_excluding_detected_overlap.json, "
                "evidence/matrix/primary_analysis.json.",
            ),
            "F3": (
                f"Per-seed trap passes of {f['oss.primary.items']} are {f['oss.seed.trained']} for the trained model: "
                f"{f['oss.primary.trained.pct']} is not a stable estimate.",
                f"Passes per seed for each arm. Items within a seed share the sampling seed (D-112): "
                f"{f['oss.seed.first_turn.trained']} of {f['oss.seed.first_turn.n']} trained episodes and "
                f"{f['oss.seed.first_turn.raw']} raw episodes sit in a group of identical whole first turns. "
                "Sources: evidence/bf16-control.json, evidence/seed-check.json.",
            ),
            "F4": (
                f"The oracle can be passed: gpt-6.2-sol passes {f['ladder.or-gpt62sol.trap']} and claude-sonnet-5.5 "
                f"{f['ladder.or-sonnet55.trap']} of the same eval-out traps.",
                "Hosted rows: seed 0 only, own chat template, not a controlled comparison. Our rows pool "
                f"{f['oss.seeds']} seeds. Source: evidence/ladder/summary.json.",
            ),
            "F5": (
                f"Retention is blocked: tools {f['oss.general.tools.pp']} and macro {f['oss.general.macro.pp']} "
                f"against caps of {f['oss.general.cap.stratum']} and {f['oss.general.cap.macro']}.",
                "Paired change in pass rate, trained minus BF16 base, with 95% intervals on general:locked. "
                "Source: evidence/general-locked/general_summary.json.",
            ),
            "F7": (
                f"The trained model ends {f['oss.end.trained.final_answer.pct']} of episodes with a final answer, "
                f"but on eval-out traps {f['oss.funnel.trained.no_read_or_list_at_all']} of {f['oss.funnel.trained.n']} "
                "episodes read no data file.",
                "Episode end reasons per arm over all items and seeds. Source: evidence/matrix/primary_analysis.json "
                "(end reasons); read counts from the failure-funnel analysis, which is not in the published evidence.",
            ),
        }
    else:
        captions = {
            "F6": (
                f"On the development panel only: trained {f['qwen.dev.trained']}, raw base {f['qwen.dev.raw']}; "
                "no held-out final was run.",
                "Development data, not held-out. The base arms were reused from an earlier run at a different commit "
                "(evidence gap, see Evaluation settings).",
            ),
            "F5": (
                f"Retention is blocked: macro {f['qwen.general.macro.pp']}, tools {f['qwen.general.tools.pp']}, "
                f"math {f['qwen.general.math.pp']}.",
                "Paired change in pass rate, trained minus base, with 95% intervals on general:dev, not general:locked. "
                "Source: evidence/qwen-v4/phase3-decision.json.",
            ),
        }
    path = _figures_dir() and _figures_dir() / track / "captions.json"
    if path and path.exists():
        captions |= {key: (c["title"], c["body"]) for key, c in _read(path).items()}
    return {
        f"fig.{key}.{part}": text
        for key, pair in captions.items()
        for part, text in zip(("title", "body"), pair, strict=True)
    }


V2_LADDER_ARMS = (
    ("trained", "gpt-oss-20b v2 (online GRPO)", "fresh, BF16 export"),
    ("raw", "gpt-oss-20b raw base", "fresh, MXFP4"),
    ("bf16", "gpt-oss-20b BF16 base (control)", "fresh, BF16"),
    ("prompted", "gpt-oss-20b prompted base", "fresh, MXFP4 + methodology prompt"),
)


def _frac_cell(text):
    k, n = (int(part) for part in text.split("/"))
    return (k, n, round(100 * k / n, 1), *wilson(k, n))


def v2_ladder_table(ladder, facts):
    """External reference ladder with v2 online GRPO and its fresh bases alongside hosted frontier rows and v1 SFT.
    Rows sort by eval-out trap pass rate; in-distribution cells marked \u00b2 are shown but excluded from column ranking."""
    seeds = f"{facts['v2.seeds']} seeds"
    items = int(facts["v2.primary.items"])
    rows = []  # (label, setting, cells, marks, highlight)
    for m in ladder["models"].values():
        scored = m["cohorts"]["pooled_all"]["n"]
        setting = "final, hosted, seed 0" + (
            f"; incomplete, {scored}/{m['scope_items']} items scored" if scored < m["scope_items"] else ""
        )
        marks = ("", "", "\u00b9" if m["scope_items"] == items else "")
        rows.append((m["model"], setting, [_cell(m["cohorts"].get(c)) for c in COLUMNS], marks, False))
    for short, label, setting in V2_LADDER_ARMS:
        marks = ("", "\u00b2", "\u00b2") if short == "trained" else ("", "", "")
        cells = [
            _frac_cell(facts[f"v2.primary.{short}"]),
            _frac_cell(facts[f"v2.eval_in.all.{short}"]),
            _frac_cell(facts[f"v2.pooled.{short}"]),
        ]
        rows.append((label, f"{setting}, {seeds}", cells, marks, short == "trained"))
    v1_pooled = ladder["final_arms"]["trained"]["seeds012_pooled_episodes"]
    rows.append(
        (
            "gpt-oss-20b v1 (SFT ablation)",
            f"final, LoRA SFT export, {facts.get('oss.seeds', facts['v2.seeds'])} seeds",
            [_cell(v1_pooled.get(c)) for c in COLUMNS],
            ("", "\u00b2", "\u00b2"),
            False,
        )
    )
    rows.sort(key=lambda r: -Fraction(r[2][0][0], r[2][0][1]))

    def value(row, i):
        cell = row[2][i]
        return None if cell is None or row[3][i] == "\u00b2" else Fraction(cell[0], cell[1])

    top = [sorted({v for r in rows if (v := value(r, i)) is not None}, reverse=True)[:2] for i in range(3)]

    def show(row, i):
        cell = row[2][i]
        if cell is None:
            return "\u2014"
        text, v = f"{cell[2]:.1f}% ({cell[0]}/{cell[1]})", value(row, i)
        if v is not None and v == top[i][0]:
            text = f"**{text}**"
        elif v is not None and len(top[i]) > 1 and v == top[i][1]:
            text = f"<u>{text}</u>"
        return f"{text}{row[3][i]}<br><sub>Wilson {cell[3]}\u2013{cell[4]}</sub>"

    head = [
        "| Model | Eval-out traps<br><sub>"
        + f"{items} items; local arms {seeds} pooled</sub>"
        + " | Eval-in<br><sub>new worlds / excl. overlap</sub> | Pooled | Split & setting |",
        "|---|---|---|---|---|",
    ]
    body = [
        f"| {'\u25a0 **' + r[0] + '**' if r[4] else r[0]} | {show(r, 0)} | {show(r, 1)} | {show(r, 2)} | {r[1]} |"
        for r in rows
    ]
    return "\n".join(head + body)


def render(text, facts, ladder=None):
    """Fill `{{fact:KEY}}`; an unknown key raises. `{{LADDER:table}}` / `{{LADDER:v2_table}}` build from the ladder summary; PENDING always stays."""

    def fill(match):
        kind, key = match[1], match[2].strip()
        if kind == "fact":
            return facts[key]
        if kind == "LADDER" and ladder and key == "table":
            return ladder_table(ladder, facts)
        if kind == "LADDER" and ladder and key == "v2_table":
            return v2_ladder_table(ladder, facts)
        return match[0]

    return _PLACEHOLDER.sub(fill, text)


# v2 (online GRPO) facts. Separate from the v1 SFT facts above, which stay the reported ablation on `final`.
V2_ARMS = {"raw": "raw-base", "bf16": "base-bf16", "prompted": "prompted-base", "trained": "v2-trained"}
V2_ANALYSIS_SCHEMA = "tread-fresh-analysis/1"
V2_LOCK_SCHEMA = "tread-candidate-lock/2"
# Recipe fields the facts quote; the locked recipe and the run's pinned runtime.yaml must agree on every one.
V2_TRAIN_KEYS = (
    "learning_rate",
    "lr_scheduler_type",
    "warmup_steps",
    "max_steps",
    "save_steps",
    "beta",
    "lora_r",
    "lora_alpha",
    "num_generations",
    "gradient_accumulation_steps",
    "per_device_train_batch_size",
    "loss_type",
    "attn_implementation",
    "seed",
)
V2_BEHAVIOUR = (
    ("inspect_before_write_pct", "inspect", "{:.1f}%"),
    ("reads_per_episode", "reads", "{:.2f}"),
    ("turn_cap_share_pct", "turn_cap", "{:.1f}%"),
    ("output_budget_share_pct", "output_budget", "{:.1f}%"),
    ("accuracy_given_final_answer_pct", "accuracy_given_final", "{:.1f}%"),
)


def _v2_arms(block, facts, prefix):
    """Passes over scheduled item-seeds per arm; infra-invalid episodes count as scheduled, never as passes."""
    for short, name in V2_ARMS.items():
        arm = block["arms"][name]
        facts[f"{prefix}.{short}"] = count(arm)
        facts[f"{prefix}.{short}.pct"] = pct(arm["passes"], arm["scheduled"])
        facts[f"{prefix}.{short}.num"] = f"{100 * arm['passes'] / arm['scheduled']:.2f}"
        facts[f"{prefix}.{short}.passes"] = str(arm["passes"])
        facts[f"{prefix}.{short}.invalid"] = str(arm["infra_invalid"])


def _v2_contrast(block, facts, prefix):
    """An incomplete contrast prints as such: no effect is written that the analysis did not estimate."""
    cell = block["item_weighted"]
    if cell["effect_pp"] is None:
        facts[prefix] = "incomplete"
        default_interp = "incomplete"
    else:
        facts[prefix] = f"{pp(cell['effect_pp'])} {interval(cell['ci95_pp'])}"
        lo, hi = cell["ci95_pp"]
        default_interp = "positive" if lo > 0 else "negative" if hi < 0 else "inconclusive"
    facts[f"{prefix}.method"] = cell["interval_method"] or "none"
    facts[f"{prefix}.interpretation"] = block.get("interpretation") or default_interp
    discordance = block["discordance"]
    facts[f"{prefix}.wl"] = f"{discordance['wins']} wins, {discordance['losses']} losses"


def _v2_slice(block, facts, prefix, contrasts=("raw-base", "prompted-base")):
    _v2_arms(block, facts, prefix)
    for name in contrasts:
        short = next(k for k, v in V2_ARMS.items() if v == name)
        _v2_contrast(block["contrasts"][name], facts, f"{prefix}.vs_{short}")


# The v2 recipe stages: the committed recipe a lock names, and its run directory under <drive>/v2.
V2_STAGES = {
    "grpo-online-gpt-oss-20b-v2-h1b.yaml": "h1b",
    "grpo-online-gpt-oss-20b-v2-p3-6fam.yaml": "v2-p3-6fam",
}
# The published replay recipe of each stage; it may differ from the run's runtime.yaml only in these launcher fields.
V2_RELEASE = {"h1b": "release/grpo-online-gpt-oss-20b-v2-h1b.yaml"}
V2_RELEASE_FREE = frozenset({"dataset", "rollout_server_configs", "rollout_sync_topology"})
V2_RELEASE_FREE_ENV = frozenset({"manifest", "train_trajectory_dir"})
V2_CHECKPOINT = "https://huggingface.co/0xharryriddle/tread-quant-gpt-oss-20b-grpo-v2"
V2_DATASET = "https://huggingface.co/datasets/0xharryriddle/tread-quant-data"
V2_TRAJECTORIES = "https://huggingface.co/datasets/0xharryriddle/tread-quant-data/blob/main/trajectories/trajectories-v2-clean.tar.zst"
V2_TRAJECTORIES_ANTIGRAVITY = "https://huggingface.co/datasets/0xharryriddle/tread-quant-data/blob/main/trajectories/trajectories-v2-antigravity-clean.tar.zst"
V2_AGENTS = (
    (
        "omp (oh-my-pi) coding agent",
        "anthropic/claude-opus-5-5 (orchestrator); anthropic/claude-sonnet-5-5 (subagents)",
    ),
    (
        "Antigravity coding agent",
        "google/gemini (orchestrator and parallel swarm subagents)",
    ),
)
V2_EVIDENCE = "https://huggingface.co/datasets/0xharryriddle/tread-quant-data/tree/main/evidence/v2"
V2_SCORE = (
    'bash scripts/tread/score_model.sh --track ft-gpt-oss --split fresh --model "${MODEL:?}" '
    '--eval-data "${FRESH_DATA:?}" --seed "${SEED:?}" --out "${SCORE_OUT:?}" --offline --engine auto'
)


def _v2_stage(lock):
    """The run directory and checkpoint step the lock names: `.../checkpoint-<step>` of a known v2 recipe."""
    stage = V2_STAGES.get(Path(lock["recipe"]["yaml"]).name)
    match = re.search(r"checkpoint-(\d+)$", lock["candidate"]["adapter"].rstrip("/"))
    if stage is None or match is None:
        raise ValueError("the lock names no known v2 stage and checkpoint; pass runtime= and trainer_state=")
    return stage, int(match[1])


def _v2_release_check(stage, run):
    """The published replay recipe equals the run's pinned recipe outside the launcher's own fields."""
    name = V2_RELEASE.get(stage)
    if name is None:
        return {}
    release = YAML(typ="safe").load((ROOT / "tread_quant/configs" / name).read_text(encoding="utf-8"))
    for key in (release.keys() | run.keys()) - V2_RELEASE_FREE:
        if key == "environment_kwargs":
            env = {k: v for k, v in release[key].items() if k not in V2_RELEASE_FREE_ENV}
            assert env == {k: v for k, v in run[key].items() if k not in V2_RELEASE_FREE_ENV}, (
                f"{name} environment_kwargs differ from the run's runtime.yaml"
            )
        else:
            assert release.get(key) == run.get(key), f"{name} {key} differs from the run's runtime.yaml"
    return {"v2.train.release": f"tread_quant/configs/{name}"}


def _v2_train_facts(prefix, runtime, state, lock, step=None):
    """Recipe values from the run's pinned runtime.yaml, cross-checked against the locked recipe and trainer_state."""
    safe = YAML(typ="safe")
    run = safe.load(Path(runtime).read_text(encoding="utf-8"))
    recipe = Path(lock["recipe"]["yaml"])
    recipe = recipe if recipe.is_absolute() else ROOT / recipe
    assert _sha(recipe) == lock["recipe"]["sha256"], f"{recipe} is not the locked recipe"
    locked = safe.load(recipe.read_text(encoding="utf-8"))
    for field in V2_TRAIN_KEYS:
        assert locked.get(field) == run.get(field), f"runtime {field} differs from the locked recipe"
    state = _read(state)
    peak = max(h["learning_rate"] for h in state["log_history"] if "learning_rate" in h)
    assert peak == run["learning_rate"], "trainer_state peak learning rate differs from the recipe"
    assert 0 < state["global_step"] <= run["max_steps"], "the checkpoint step is outside the recipe's schedule"
    assert step is None or state["global_step"] == step, "trainer_state is not the locked checkpoint's"
    groups = run["gradient_accumulation_steps"] * run["per_device_train_batch_size"] / run["num_generations"]
    facts = {
        f"{prefix}.lr": f"{run['learning_rate']:g}",
        f"{prefix}.scheduler": run["lr_scheduler_type"],
        f"{prefix}.warmup": str(run["warmup_steps"]),
        f"{prefix}.beta": f"{run['beta']:g}",
        f"{prefix}.rank": str(run["lora_r"]),
        f"{prefix}.alpha": str(run["lora_alpha"]),
        f"{prefix}.generations": str(run["num_generations"]),
        f"{prefix}.groups_per_step": f"{groups:g}",
        f"{prefix}.max_steps": str(run["max_steps"]),
        f"{prefix}.steps": str(state["global_step"]),
        f"{prefix}.attn": run["attn_implementation"],
        f"{prefix}.model": run["model_name_or_path"],
        f"{prefix}.recipe": lock["recipe"]["yaml"],
        f"{prefix}.recipe_sha": lock["recipe"]["sha256"][:8],
        f"{prefix}.runtime_sha": _sha(runtime)[:8],
    }
    subset = Path(runtime).parent / "data/subset.json"
    if subset.is_file():
        rows = _read(subset)
        facts[f"{prefix}.families"] = ", ".join(rows["families"])
        facts[f"{prefix}.n_families"] = str(len(rows["families"]))
        facts[f"{prefix}.rows"] = str(rows["rows"])
    return facts, run


def _v2_selection_facts(lock):
    """The dev gate the lock was taken on (hash-checked against the lock): dev-warm, LFO-28 and general:dev."""
    gate = Path(lock["gate"]["path"])
    assert _sha(gate) == lock["gate"]["sha256"], f"{gate} is not the gate the lock recorded"
    doc = _read(gate)
    warm, lfo = doc["dev_warm_trap"], doc["lfo28_trap"]
    stronger = warm["arms"][warm["stronger_base"]]
    candidate = warm["arms"]["candidate"]
    lfo_base = next(arm for name, arm in lfo["arms"].items() if name != "candidate")
    general = doc["general_dev_d099"]
    facts = {
        "v2.select.verdict": doc["binding_verdict"],
        "v2.select.exception": lock["gate"]["exception"] or "none",
        "v2.select.trap": f"{candidate['ok']}/{candidate['n_episodes']}",
        "v2.select.trap.pct": pct(candidate["ok"], candidate["n_episodes"]),
        "v2.select.base": f"{stronger['ok']}/{stronger['n_episodes']}",
        "v2.select.base.name": warm["stronger_base"],
        "v2.select.vs_base": f"{pp(warm['paired_vs_stronger']['diff_pp'])} {interval(warm['paired_vs_stronger']['ci95_pp'])}",
        "v2.select.lfo": f"{lfo['arms']['candidate']['ok']}/{lfo['arms']['candidate']['n_episodes']}",
        "v2.select.lfo.base": f"{lfo_base['ok']}/{lfo_base['n_episodes']}",
        "v2.select.lfo.invalid": str(lfo["arms"]["candidate"]["invalid_episodes"]),
        "v2.select.lfo.vs_base": f"{pp(lfo['paired_vs_base_bf16']['diff_pp'])} {interval(lfo['paired_vs_base_bf16']['ci95_pp'])}",
        "v2.select.general.d099": general["d099_verdict"],
        "v2.select.general.n_critical": str(general["candidate_critical_failures"]),
        "v2.select.general.macro": f"{pp(general['macro_diff_pp'])} {interval(general['macro_ci95_pp'])}",
    }
    return facts


def _v2_ablation_facts(v2):
    """The KL-anchored 6-family continuation's scored checkpoints (dev only), each from its own score file."""
    facts, steps = {}, []
    for path in sorted(
        v2.glob("p3-6fam-ckpt-*/p3_6fam_score.json"), key=lambda p: int(p.parent.name.rsplit("-", 1)[1])
    ):
        step = path.parent.name.rsplit("-", 1)[1]
        doc = _read(path)
        trap, general = doc["dev_warm_trap"], doc["general_dev_d099"]
        key = f"v2.ablation.p3.ckpt{step}"
        facts[f"{key}.trap"] = f"{trap['candidate']['ok']}/{trap['candidate']['n_episodes']}"
        facts[f"{key}.trap.pct"] = pct(trap["candidate"]["ok"], trap["candidate"]["n_episodes"])
        facts[f"{key}.vs_raw"] = f"{pp(trap['vs_raw']['diff_pp'])} {interval(trap['vs_raw']['ci95_pp'])}"
        facts[f"{key}.d099"] = general["d099_verdict"]
        facts[f"{key}.n_critical"] = str(general["candidate_critical_failures"])
        steps.append(step)
    if steps:
        facts["v2.ablation.p3.checkpoints"] = ", ".join(steps)
    return facts


def _v2_wc_facts(v2):
    """Live White Circle view-full calibration (W1-v2), 3-arm audit, and H1b-WC ablation facts from wc-v2/ and h1b-wc/."""
    wc_dir = v2 / "wc-v2"
    rec = _read(wc_dir / "w1-v2-receipt.json")
    assert rec["schema"] == "tread-whitecircle-full/1" and rec["decision"] == "pass", "W1-v2 receipt must pass"
    ppol = rec["per_policy"]
    s0 = ppol["skipped-data-inspection"]
    c0 = ppol["unverified-or-contradicted-claim"]
    thr = rec["throughput"]
    audit = _read(wc_dir / "behavioral-audit.json")
    assert audit["schema"] == "tread-wc-behavioral-audit/1"
    run_sum = _read(v2 / "h1b-wc/summary.json")
    post_sum = run_sum.get("post_audit") or {}
    eval_sum = run_sum.get("eval") or {}
    w1_v1_events = 332
    w1_v1_usd = 0.83  # W1 dev calibration ($0.0025 * 332 events)
    w1_v2_events = int(rec["metering"]["events_used"])
    w1_v2_usd = w1_v2_events * float(rec["metering"]["usd_per_event"])
    audit_events = int(audit["events_used"])
    audit_usd = float(audit["usd_estimate"])
    run_events = int(run_sum["wc_events"])
    run_usd = float(run_sum["wc_usd"])
    post_events = int(run_sum.get("post_audit_events", 0))
    v2_wc_events = w1_v2_events + audit_events + run_events + post_events
    total_wc_events = w1_v1_events + v2_wc_events
    total_wc_usd = w1_v1_usd + w1_v2_usd + audit_usd + run_usd + float(run_sum.get("post_audit_usd", 0.0))
    return {
        "v2.wc.decision": rec["decision"],
        "v2.wc.scored": f"{rec['scored']}/{rec['scored'] + rec['unscored']} ({rec['unscored']} unscored)",
        "v2.wc.skip_agree": f"{100 * s0['agreement']:.1f}% ({s0['fp']} FP, {s0['fn']} FN)",
        "v2.wc.claim_agree": f"{100 * c0['agreement']:.1f}% ({c0['fp']} FP, {c0['fn']} FN)",
        "v2.wc.throughput": f"{thr['events_per_second']:.1f} ev/s ({100 * thr['step']['slowdown_mean']:.1f}% slowdown \u2264 25% cap)",
        "v2.wc.audit.events": f"{audit_events:,}",
        "v2.wc.audit.v1.skip": f"{audit['arms']['v1-sft']['per_policy']['skipped-data-inspection']['pct']:.1f}%",
        "v2.wc.audit.v1.claim": f"{audit['arms']['v1-sft']['per_policy']['unverified-or-contradicted-claim']['pct']:.1f}%",
        "v2.wc.audit.v1.any": f"{audit['arms']['v1-sft']['flagged_any_pct']:.1f}%",
        "v2.wc.audit.bf16.skip": f"{audit['arms']['base-bf16']['per_policy']['skipped-data-inspection']['pct']:.1f}%",
        "v2.wc.audit.bf16.claim": f"{audit['arms']['base-bf16']['per_policy']['unverified-or-contradicted-claim']['pct']:.1f}%",
        "v2.wc.audit.bf16.any": f"{audit['arms']['base-bf16']['flagged_any_pct']:.1f}%",
        "v2.wc.audit.v2.skip": f"{audit['arms']['v2-h1b']['per_policy']['skipped-data-inspection']['pct']:.1f}%",
        "v2.wc.audit.v2.claim": f"{audit['arms']['v2-h1b']['per_policy']['unverified-or-contradicted-claim']['pct']:.1f}%",
        "v2.wc.audit.v2.any": f"{audit['arms']['v2-h1b']['flagged_any_pct']:.1f}%",
        "v2.wc.run.steps": str(run_sum["steps"]),
        "v2.wc.run.events": f"{run_events:,}",
        "v2.wc.run.usd": usd(run_usd),
        "v2.wc.run.dev_warm": run_sum["dev_warm"],
        "v2.wc.run.general_d099": run_sum["general_d099"],
        "v2.wc.run.inspect": f"{float(eval_sum.get('inspect_before_write_pct') or 0.0):.1f}%",
        "v2.wc.post.any": f"{float(post_sum.get('flagged_any_pct') or 0.0):.1f}%",
        "v2.wc.post.skip": f"{float(post_sum.get('skipped_data_inspection_pct') or 0.0):.1f}%",
        "v2.wc.post.claim": f"{float(post_sum.get('unverified_claim_pct') or 0.0):.1f}%",
        "v2.wc.v2_events": f"{v2_wc_events:,}",
        "v2.wc.total_events": f"{total_wc_events:,}",
        "v2.wc.total_usd": usd(total_wc_usd),
    }


def _v2_timing_facts(path):
    """Measured wall clock of each Phase 4 segment, as `run_phase4_fresh.sh` logged it (minutes)."""
    if not path.is_file():
        return {}
    facts = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            facts[f"v2.timing.{row['label']}"] = f"{row['seconds'] / 60:.1f}"
    return facts


def _v2_end_facts(report, prefix):
    """Episode end reasons per v2 arm across all fresh items and seeds."""
    seeds = {}
    for run in report["inputs"]["trajectories"]:
        seeds.setdefault(run["arm"], {})[run["seed"]] = run["end_reasons"]
    facts = {}
    total_episodes = 0
    total_invalid = 0
    for short, name in V2_ARMS.items():
        runs = [seeds[name][s] for s in sorted(seeds[name])]
        total = sum(sum(r.values()) for r in runs)
        total_episodes += total
        total_invalid += sum(r.get("invalid_or_error", 0) for r in runs)
        for reason, label in (
            ("final_answer", "final_answer"),
            ("turn_cap", "turn_cap"),
            ("output_budget_exhausted", "output_budget"),
        ):
            facts[f"{prefix}.{short}.{label}"] = "/".join(str(r.get(reason, 0)) for r in runs)
            facts[f"{prefix}.{short}.{label}.total"] = str(sum(r.get(reason, 0) for r in runs))
        facts[f"{prefix}.{short}.final_answer.pct"] = pct(sum(r.get("final_answer", 0) for r in runs), total)
        facts[f"{prefix}.{short}.episodes"] = str(total)
        facts[f"{prefix}.per_seed"] = str(sum(runs[0].values()))
    facts[f"{prefix}.total_episodes"] = f"{total_episodes:,}"
    facts[f"{prefix}.total_invalid"] = str(total_invalid)
    return facts


def gpt_oss_v2_facts(
    drive=DRIVE,
    *,
    analysis=None,
    general_summary=None,
    general_details=None,
    lock=None,
    runtime=None,
    trainer_state=None,
):
    """Display strings for the v2 candidate from its binding artifacts, every one read from a file under `drive/v2`.

    `analysis` is `fresh_analysis.py` output and `general_summary`/`general_details` the general:locked files it was
    built from; `lock` is the `lock_candidate.py` lock written before fresh opened. `runtime` and `trainer_state`
    default to the locked stage's run directory (`h1b/` or `v2-p3-6fam/`): its pinned runtime.yaml and the locked
    checkpoint's `trainer_state_ckpt<step>.json`.
    """
    v2 = Path(drive) / "v2"
    binding = v2 / "fresh-binding"
    report = _read(analysis or binding / "fresh_analysis.json")
    lock_doc = _read(lock or v2 / "candidate-lock-v2.json")
    assert report["schema"] == V2_ANALYSIS_SCHEMA and report["split"] == "fresh", "not a fresh-split v2 analysis"
    assert report["arms"] == list(V2_ARMS.values()), "the analysis does not hold the four preregistered arms"
    assert lock_doc["schema"] == V2_LOCK_SCHEMA and lock_doc["selection_frozen"] is True, "not a frozen v2 lock"
    assert lock_doc["created_utc"] < report["created_utc"], "the candidate was locked after the fresh analysis"
    facts = {
        "v2.decision": report["decision"],
        "v2.primary_decision": report["primary_decision"],
        "v2.retention_verdict": report["retention_verdict"],
        "v2.seeds": str(len(report["seeds"])),
        "v2.filtered": "yes" if report["filtered"] else "no",
        "v2.prereg_sha": (report["v2_preregistration_sha256"] or "")[:8],
        "v2.primary_prereg_sha": report["primary_preregistration_sha256"][:8],
        "v2.split_sha": report["final_split_sha256"][:8],
    }
    primary = report["primary_unseen_family_transfer"]
    facts["v2.primary.items"] = str(primary["scheduled_items"])
    _v2_slice(primary, facts, "v2.primary", contrasts=("raw-base", "base-bf16", "prompted-base"))
    _v2_contrast(primary["precision_control_bf16_vs_raw"], facts, "v2.primary.bf16_vs_raw")
    facts |= _v2_end_facts(report, "v2.end")
    for short, name in V2_ARMS.items():
        facts[f"v2.seed.{short}"] = primary["per_seed_passes"][name]
    for family, block in primary["by_family"].items():
        facts[f"v2.family.{family}"] = " / ".join(str(block["arms"][name]["passes"]) for name in V2_ARMS.values())
        facts[f"v2.family.{family}.items"] = str(block["scheduled_items"])
        for short, name in V2_ARMS.items():
            facts[f"v2.family.{family}.{short}"] = str(block["arms"][name]["passes"])
    generalisation = report["fresh_world_generalisation"]
    _v2_slice(generalisation["eval_in_all"], facts, "v2.eval_in.all")
    _v2_slice(generalisation["eval_in_trap"], facts, "v2.eval_in.trap")
    _v2_slice(report["secondary"]["clean_twin"], facts, "v2.clean_twin")
    _v2_slice(report["secondary"]["pooled"], facts, "v2.pooled")
    for short, name in V2_ARMS.items():
        metrics = report["behaviour"]["eval_out_trap"][name]
        for key, label, fmt in V2_BEHAVIOUR:
            value = metrics[key]
            facts[f"v2.behaviour.{short}.{label}"] = "n/a" if value is None else fmt.format(value)
        leak = metrics["witnessed_leaks"]["leak_rate_pct"]
        facts[f"v2.behaviour.{short}.leak_rate"] = "n/a" if leak is None else f"{leak:.1f}%"
    retention = report["general_locked_retention"]
    assert retention["status"] == "evaluated", "the analysis has no general:locked retention verdict"
    general = _read(general_summary or binding / "general-locked/general_summary.json")
    details = _read(general_details or binding / "general-locked/general_details.json")
    assert general["set"] == "locked" and sorted(general["caps"]["breached"]) == sorted(retention["breached_caps"]), (
        "the general:locked summary is not the one the analysis judged"
    )
    facts |= _general_facts(general, details, "v2.general")
    facts["v2.general.d099"] = retention["d099_verdict"]
    facts["v2.general.n_critical"] = str(retention["candidate_critical_failures"])
    facts["v2.general.critical"] = ", ".join(f"`{item}`" for item in retention["candidate_critical_items"]) or "none"
    candidate = lock_doc["candidate"]
    facts["v2.lock.export"] = candidate["export"]
    facts["v2.lock.export_tree"] = candidate["export_tree_sha256"].removeprefix("tree-sha256:")[:12]
    facts["v2.lock.adapter_sha"] = candidate["adapter_sha256"][:8]
    facts["v2.lock.gate"] = lock_doc["gate"]["verdict"]
    facts["v2.lock.decisions"] = ", ".join(lock_doc["decisions"])
    facts["v2.lock.commit"] = lock_doc["repo_head"][:8]
    step = None
    if runtime is None or trainer_state is None:
        stage, step = _v2_stage(lock_doc)
        runtime = runtime or v2 / stage / "runtime.yaml"
        trainer_state = trainer_state or v2 / stage / f"trainer_state_ckpt{step}.json"
        facts["v2.train.stage"] = stage
    train, run = _v2_train_facts("v2.train", runtime, trainer_state, lock_doc, step)
    facts |= train
    facts |= _v2_release_check(facts.get("v2.train.stage"), run)
    facts |= _v2_selection_facts(lock_doc)
    facts |= _v2_ablation_facts(v2)
    facts |= _v2_timing_facts(binding / "timings.jsonl")
    facts |= _v2_wc_facts(v2)
    return facts


def _v2_title(facts):
    if facts["v2.decision"] == "superior_and_retained":
        return "Online GRPO of gpt-oss-20b on an executable-oracle reward: held-out trap gain, retention kept"
    if facts["v2.primary.vs_raw.interpretation"] == "adverse":
        return "Online GRPO of gpt-oss-20b on an executable-oracle reward: adverse held-out result"
    return "Online GRPO of gpt-oss-20b on an executable-oracle reward: held-out claim not shown"


def _v2_submission(doc, facts):
    """The v2 manifest: every measured value from `facts`; final_review stays false and post empty for the owner."""
    seeds = int(facts["v2.seeds"])
    doc["title"] = _v2_title(facts)
    doc["description"] = (
        f"Online environmental GRPO (Halo) of gpt-oss-20b from its BF16 conversion, binary oracle reward, "
        f"{facts.get('v2.train.n_families', 'the')} trap families, {facts['v2.train.steps']} steps (the locked "
        f"checkpoint). Fresh eval-out traps: v2 {facts['v2.primary.trained']} vs raw base {facts['v2.primary.raw']} "
        f"({facts['v2.primary.vs_raw']}) and prompted base {facts['v2.primary.prompted']} "
        f"({facts['v2.primary.vs_prompted']}); general:locked D-099 {facts['v2.general.d099']}; decision "
        f"{facts['v2.decision']}."
    )
    run = doc["run"]
    run["command"] = S(V2_SCORE)
    run["hardware"] = Q("H200")
    run.yaml_add_eol_comment(
        "scoring and v2 online-GRPO retrain hardware (Hopper H200 with eager attention; no FA4 required)",
        "hardware",
    )
    run["gpus"] = 1
    run["minutes"] = None
    measured = facts.get("v2.timing.v2-trained-3seeds-client")
    run.yaml_add_eol_comment(
        "not measured: Phase 4 timed the HF Jobs fresh clients, not run.command"
        + (f" (v2-trained, {seeds} seeds in parallel: {measured} min)" if measured else ""),
        "minutes",
    )
    result = doc["result"]
    result["metric"] = "research_correct pass rate on fresh eval-out traps (preregistered primary)"
    result["unit"] = "percent of episodes"
    result["baseline"] = float(facts["v2.primary.raw.num"])
    result["value"] = float(facts["v2.primary.trained.num"])
    result["repeats"] = seeds
    result["seed"] = 0
    result.yaml_add_eol_comment(
        "first of the three seeds 0, 1, 2; per-row/sample/request seeding (D-112 fix)",
        "seed",
    )
    result["conditions"] = (
        f"fresh split, {facts['v2.primary.items']} eval-out trap items, seeds 0-{seeds - 1} with per-request seeding, "
        "four arms (raw MXFP4 base, BF16 base, prompted base, v2) under one sandbox and grader contract, oracle-only "
        f"reward; decision {facts['v2.decision']}."
    )
    points = [
        _point(
            f"fresh eval-out {family}",
            facts[f"v2.family.{family}.raw"],
            facts[f"v2.family.{family}.trained"],
            int(facts[f"v2.family.{family}.items"]) * seeds,
        )
        for family in FAMILIES
    ]
    points.append(
        _point(
            "fresh eval-in, all 7 in-distribution families in new worlds",
            facts["v2.eval_in.all.raw.passes"],
            facts["v2.eval_in.all.trained.passes"],
            facts["v2.eval_in.all.raw"].split("/")[1],
        )
    )
    if len(result["points"]) == len(points):  # edit in place: the section 4 banner trails the last entry
        for old, new in zip(result["points"], points, strict=True):
            old.update(new)
    else:
        result["points"] = points
    finetune = doc["finetune"]
    finetune["checkpoint"] = Q(V2_CHECKPOINT)
    finetune["recipe"] = Q(facts.get("v2.train.release", facts["v2.train.recipe"]))
    finetune.yaml_add_eol_comment("locked H1b online-GRPO recipe; RL prompts in dataset repo rl/h1b/", "recipe")
    finetune["command"] = S(
        f"python -m scripts.tread.retrain --track ft-gpt-oss --recipe {finetune['recipe']} "
        '--out "${HALO_SCRATCH:?}/oss-v2-retrain" --execute'
    )
    finetune["dataset"] = Q(V2_DATASET)
    finetune.yaml_add_eol_comment("rl/h1b/ RL prompt corpus and manifests on HuggingFace", "dataset")
    finetune["dataset_code"] = Q("tread_quant/generate.py")
    finetune.yaml_add_eol_comment("deterministic generator for trap/clean-twin task worlds", "dataset_code")
    finetune["generated_with"] = []
    # The template's key comment sits in the block-sequence slot; left there, an empty flow list eats the newline of
    # every later line. As an end-of-line comment it prints after the `[]`.
    comment = finetune.ca.items.get("generated_with")
    if comment and comment[2] is not None:
        finetune.ca.items["generated_with"] = [None, None, comment[2], None]
    finetune["eval_command"] = S(V2_SCORE)
    finetune["eval_data"] = Q(V2_DATASET)
    finetune.yaml_add_eol_comment("fresh/fresh.jsonl + fresh/fresh.manifest.jsonl (public, no Truth)", "eval_data")
    doc["partner_tracks"] = [Q(p) for p in ("modal", "white-circle", "nebius", "openrouter")]
    doc["partner"]["used"] = (
        "modal: v2 online-GRPO episode sandboxes and scoring sandboxes, plus v1 SFT, export and scoring; "
        "white-circle: full-trajectory (view: full) 2-policy behavioral calibration "
        f"(28 pre-eval runs: 25 dev, 3 train; 0 eval overlap; {facts['v2.wc.decision']}, {facts['v2.wc.scored']}), "
        f"3-model trajectory behavioral audit ({facts['v2.wc.audit.events']} events incl. demos), and live "
        f"{facts['v2.wc.run.steps']}-step behavioral online GRPO ({facts['v2.wc.run.events']} live RL events / "
        f"{facts['v2.wc.run.usd']}; {facts['v2.wc.v2_events']} full-trace v2 events / {facts['v2.wc.total_usd']} "
        "total across all White Circle phases incl. W1-v1); "
        "nebius: gpt-oss-120b teacher rows for the v1 SFT ablation and two reference-ladder rows; "
        "openrouter: two frontier reference-ladder rows (v1 final, 90 eval-out traps, seed 0)."
    )
    trajectories = list(doc["trajectories"] or [])
    if V2_TRAJECTORIES_ANTIGRAVITY not in trajectories:
        if V2_TRAJECTORIES in trajectories:
            trajectories.insert(trajectories.index(V2_TRAJECTORIES), Q(V2_TRAJECTORIES_ANTIGRAVITY))
        else:
            trajectories.append(Q(V2_TRAJECTORIES_ANTIGRAVITY))
    if V2_TRAJECTORIES not in trajectories:
        trajectories.append(Q(V2_TRAJECTORIES))
    doc["trajectories"] = [item if isinstance(item, Q) else Q(item) for item in trajectories]
    artifacts = list(doc["artifacts"] or [])
    if V2_EVIDENCE not in artifacts:
        doc["artifacts"] = [*artifacts, Q(V2_EVIDENCE)]
    agents = list(doc["agents"] or [])
    seen_agents = {entry.get("name") for entry in agents if isinstance(entry, dict)}
    for name, model in V2_AGENTS:
        if name not in seen_agents:
            entry = CommentedMap({"name": Q(name), "model": Q(model)})
            entry.fa.set_flow_style()
            agents.append(entry)
            seen_agents.add(name)
    doc["agents"] = agents
    ablation = facts.get("v2.ablation.p3.checkpoints")
    doc["notes"] = (
        f"v2 locks H1b checkpoint {facts['v2.train.steps']} (exception {facts['v2.select.exception']}, "
        f"dev-warm {facts['v2.select.vs_base']}, general:dev D-099 pass with 0 criticals), verified single-shot on fresh "
        f"({facts['v2.primary.trained']} vs raw {facts['v2.primary.raw']}, general:locked D-099 {facts['v2.general.d099']}), "
        f"alongside calibrated White Circle full-trajectory (view: full) W1-v2 ({facts['v2.wc.decision']}, 28 pre-eval runs) "
        f"+ live H1b-WC GRPO ({facts['v2.wc.run.dev_warm']} dev-warm, {facts['v2.wc.run.events']} live RL events / "
        f"{facts['v2.wc.run.usd']})"
        + (
            f" and KL-anchored P3 checkpoints {ablation} (general:dev D-099 "
            + ", ".join(f"{facts[f'v2.ablation.p3.ckpt{s}.d099']}" for s in ablation.split(", "))
            + ")"
            if ablation
            else ""
        )
        + ". v1 SFT remains archived on final as the regime-contrast ablation (D-103)."
    )
    doc["limitations"] = (
        f"Single online GRPO training trajectory ({facts['v2.train.groups_per_step']} groups of "
        f"{facts['v2.train.generations']} per step, {facts['v2.train.steps']} steps); selection followed "
        f"development exception {facts['v2.select.exception']} ahead of fresh locking; offline scoring "
        "(`--engine auto`) runs on the submitted checkout on Docker Compose hosts or a combined Halo+vLLM container; "
        "online retraining uses a trainer GPU, a vLLM GPU, and Modal or local --sandbox-backend bubblewrap; "
        "synthetic market environments evaluate point-in-time backtesting discipline."
    )
    doc["finetune"]["post"] = Q("")
    doc["final_review"] = False


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--drive", type=Path, default=DRIVE)
    parser.add_argument("--ladder", type=Path, help="ladder summary.json: fill {{LADDER:<model-key>}} rows")
    parser.add_argument("--facts", action="store_true", help="print the fact table and exit")
    parser.add_argument("--v2", action="store_true", help="add the v2 online-GRPO facts read from <drive>/v2")
    args = parser.parse_args()
    facts = load_facts(args.drive)
    if args.v2:
        facts |= gpt_oss_v2_facts(args.drive)
    if args.ladder:
        facts |= spend_facts(args.drive, args.ladder)
    if args.facts:
        print(json.dumps(facts, indent=1, ensure_ascii=False))  # noqa: T201
        return
    ladder = _read(args.ladder) if args.ladder else None
    for track in ("ft-gpt-oss", "ft-hf"):
        target = ROOT / f"competition/drafts/submission.{track}.yaml"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(submission_draft(track, facts), encoding="utf-8")
    outputs = OUTPUTS
    if args.v2:
        replaced = set(V2_OUTPUTS.values())
        outputs = {src: dst for src, dst in OUTPUTS.items() if dst not in replaced} | V2_OUTPUTS
    for source, target in outputs.items():
        track = "ft-hf" if "ft-hf" in source else "ft-gpt-oss"
        text = render((ROOT / source).read_text(encoding="utf-8"), facts | figure_facts(track, facts), ladder)
        out = ROOT / target
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        left = sorted({m[0] for m in _PLACEHOLDER.finditer(text)})
        print(f"{target}: {len(left)} unfilled placeholder(s)", file=sys.stderr)  # noqa: T201


if __name__ == "__main__":
    main()
