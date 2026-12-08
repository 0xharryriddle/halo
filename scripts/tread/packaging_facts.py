"""Read final-run artifacts into display strings and fill `{{fact:KEY}}` in packaging templates.

Nothing here is typed in by hand: every value comes from a file under `--drive` (default
~/.cache/tq-ops/drive). `{{LADDER:...}}` and `{{PENDING:...}}` stay in the output until their own artifact exists;
`--ladder` fills the `{{LADDER:<model>}}` rows from a ladder summary. Run from the repository root with halo-private's venv (pyarrow, ruamel.yaml):

    python scripts/tread/packaging_facts.py              # render every template listed in OUTPUTS
    python scripts/tread/packaging_facts.py --facts      # print the fact table
"""

from __future__ import annotations

import argparse
import io
import json
import re
import subprocess
import sys
from pathlib import Path

import pyarrow as pa
from ruamel.yaml import YAML
from ruamel.yaml.scalarstring import DoubleQuotedScalarString as Q

ROOT = Path(__file__).resolve().parents[2]
DRIVE = Path.home() / ".cache/tq-ops/drive"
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
_PLACEHOLDER = re.compile(r"\{\{(fact|LADDER|PENDING):([^{}]+)\}\}")


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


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


def _arrow_rows(directory):
    for split in ("train", "test"):
        with pa.memory_map(str(directory / split / "data-00000-of-00001.arrow")) as handle:
            try:
                table = pa.ipc.open_stream(handle).read_all()
            except pa.ArrowInvalid:
                table = pa.ipc.open_file(handle).read_all()
        yield from table.select(["attribution", "source"]).to_pylist()


def gpt_oss_facts(drive):
    final = drive / "oss-final"
    facts = {}
    primary = _read(final / "matrix/primary_analysis.json")
    assert primary["schema"] == "tread-primary-analysis/1" and primary["split"] == "final"
    facts["oss.decision"] = primary["decision"]
    facts["oss.seeds"] = str(len(primary["seeds"]))
    facts["oss.prereg_sha"] = primary["preregistration_sha256"][:16]
    facts["oss.final_split_sha"] = primary["final_split_sha256"][:16]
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
    paired = {row["stratum"]: row for row in general["paired"]}
    for stratum in ("tools", "macro"):
        row = paired[stratum]
        facts[f"oss.general.{stratum}"] = f"{pp(row['diff_pp'])} {interval((row['ci_lo_pp'], row['ci_hi_pp']))}"
    facts["oss.general.breached"] = ", ".join(general["caps"]["breached"])
    facts["oss.general.verdict"] = general["caps"]["verdict"]
    details = _read(final / "general-locked/general_details.json")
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
    facts["oss.lock.export"] = lock["candidate"]["export"]
    facts["oss.lock.adapter_sha"] = lock["candidate"]["adapter_sha256"][:16]
    facts["oss.lock.base_revision"] = lock["candidate"]["base_revision"]
    decontam = _read(final / "decontam-report.json")
    train_text = _read(final / "decontam-report.json")["inputs"]["train"]
    match = re.search(r"\((\d+) rows = train (\d+) \+ test (\d+)", train_text)
    facts["oss.bundle.rows_declared"], facts["oss.bundle.train"], facts["oss.bundle.test"] = match.groups()
    facts["oss.decontam.verdict"] = decontam["verdict"]
    rows = (json.loads(line) for line in (final / "decontam/sft-gpt-oss-bundle-rows.jsonl").read_text().splitlines())
    facts |= _composition(rows, "oss.bundle")
    assert facts["oss.bundle.rows"] == facts["oss.bundle.rows_declared"]
    return facts


def qwen_facts(drive):
    decision = _read(drive / "qwen-v4/phase3-decision.json")
    facts = {"qwen.verdict": decision["verdict"], "qwen.subject": decision["subject"]}
    counts = decision["warm_start_dev_seed_pass_counts"]
    facts["qwen.dev.trained"] = counts["trained_v4"].split(" ")[0]
    facts["qwen.dev.raw"] = counts["raw_base_v3"].split(" ")[0]
    facts["qwen.dev.prompted"] = counts["prompted_base_v3"].split(" ")[0]
    paired = decision["retention"]["paired_pp"]
    for stratum in ("tools", "math", "macro"):
        row = paired[stratum]
        facts[f"qwen.general.{stratum}"] = f"{pp(row['diff_pp'])} {interval((row['ci_lo_pp'], row['ci_hi_pp']))}"
    facts["qwen.general.breached"] = ", ".join(decision["retention"]["caps"]["breached"])
    facts["qwen.general.n_critical"] = str(len(decision["retention"]["candidate_critical_failures"]))
    facts |= _composition(_arrow_rows(QWEN_BUNDLE), "qwen.bundle")
    facts["qwen.evidence_gap"] = decision["evidence_gap"].split(". ")[0].rstrip(".")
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


def submission_draft(track, facts):
    """Comment-preserving draft of submission.yaml with measured values filled and everything else left blank."""
    yaml = YAML()
    yaml.preserve_quotes = (
        True  # a quoted value must stay quoted: the manifest rejects quoted numbers and bare ones alike
    )
    yaml.width = 4096
    doc = yaml.load(_yaml_base(track))
    doc["partner_tracks"] = [Q("modal"), Q("nebius")]
    doc["extra"]["model"] = Q("openai/gpt-oss-20b" if track == "ft-gpt-oss" else "Qwen/Qwen3-4B-Instruct-2507")
    doc["finetune"]["generated_with"] = [Q("nebius: openai/gpt-oss-120b")]
    doc["limitations"] = (
        "Held-out result adverse and retention blocked (general:locked tools and macro caps); final overlap check partial, "
        "'excluding detected overlap' is not 'uncontaminated'; run.command withheld (T66)."
        if track == "ft-gpt-oss"
        else "No final evaluation (D-100); development data only; retention blocked on general:dev; run.command withheld (T66)."
    )
    if track == "ft-gpt-oss":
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
            {
                "label": f"eval-out {family}",
                "baseline": int(facts[f"oss.family.{family}.raw"]),
                "value": int(facts[f"oss.family.{family}.trained"]),
            }
            for family in FAMILIES
        ]
        points.append(
            {
                "label": "eval-in, excluding detected overlap (in-distribution)",
                "baseline": int(facts["oss.x.eval_in.raw.passes"]),
                "value": int(facts["oss.x.eval_in.trained.passes"]),
            }
        )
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


def ladder_row(label, cells):
    def cell(key):
        c = cells.get(key)
        if not c or not c["n"]:
            return "\u2014"
        return f"{c['pass']}/{c['n']} ({c['rate_pct']}%, Wilson {c['wilson95'][0]}\u2013{c['wilson95'][1]})"

    return f"| {label} | {cell('eval_out_trap')} | {cell('eval_in_all_excl_overlap')} | {cell('pooled_all_excl_overlap')} |"


def render(text, facts, ladder=None):
    """Fill `{{fact:KEY}}`; an unknown key raises. `{{LADDER:<hub model id>|arm:<name>}}` is filled only from a
    ladder summary that has the row; PENDING always stays."""

    def fill(match):
        kind, key = match[1], match[2].strip()
        if kind == "fact":
            return facts[key]
        if kind == "LADDER" and ladder:
            if key.startswith("arm:") and key[4:] in ladder["final_arms"]:
                return ladder_row(f"{key[4:]} (our final arm, seed 0)", ladder["final_arms"][key[4:]]["seed0"])
            row = next((m for m in ladder["models"].values() if m["model"] == key), None)
            if row:
                scored = (row["cohorts"].get("pooled_all") or {}).get("n", 0)
                note = (
                    f", incomplete: {scored}/{row['scope_items']} items scored" if scored < row["scope_items"] else ""
                )
                return ladder_row(f"{key} (hosted, seed 0{note})", row["cohorts"])
        return match[0]

    return _PLACEHOLDER.sub(fill, text)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--drive", type=Path, default=DRIVE)
    parser.add_argument("--ladder", type=Path, help="ladder summary.json: fill {{LADDER:<model-key>}} rows")
    parser.add_argument("--facts", action="store_true", help="print the fact table and exit")
    args = parser.parse_args()
    facts = load_facts(args.drive)
    if args.facts:
        print(json.dumps(facts, indent=1, ensure_ascii=False))  # noqa: T201
        return
    ladder = _read(args.ladder) if args.ladder else None
    for track in ("ft-gpt-oss", "ft-hf"):
        target = ROOT / f"competition/drafts/submission.{track}.yaml"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(submission_draft(track, facts), encoding="utf-8")
    for source, target in OUTPUTS.items():
        text = render((ROOT / source).read_text(encoding="utf-8"), facts, ladder)
        out = ROOT / target
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        left = sorted({m[0] for m in _PLACEHOLDER.finditer(text)})
        print(f"{target}: {len(left)} unfilled placeholder(s)", file=sys.stderr)  # noqa: T201


if __name__ == "__main__":
    main()
