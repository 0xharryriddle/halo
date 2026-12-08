"""Collect first-party SFT episodes with Halo's native tools and a confined oracle."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from random import Random
from shlex import join
from tempfile import TemporaryDirectory

from halo.environments.rollouts.eval_runner import serialize_trajectory
from halo.environments.sandbox.bubblewrap import BubblewrapSandbox
from halo.environments.sandbox.local import LocalSubprocessSandbox
from tread_quant.budgets import TRACK_FAMILIES, load_budget_preregistration
from tread_quant.families import get_family
from tread_quant.halo_env import ITEM_ID_FIELD, VERDICT_KEY, TreadQuantEnvironment
from tread_quant.items import CLEAN_TWIN, FIT_STATE, RESULTS, TRAIN, TRAP, Item
from tread_quant.runner import OUT_DIR, SCRIPT_NAME
from tread_quant.selfcheck import canonical_message
from tread_quant.store import allowed, write_jsonl
from tread_quant.traces import MAX_SFT_TOKENS, TRACKS, TraceRenderer, render_check

SOURCE = "first-party-reference"
_METHODS = {
    "signal-timing": {
        TRAP: (
            "Rank trailing returns known at the close. A close decision cannot earn the return ending at that close.",
            "Use the previous close's weights for each bar and charge fees on the change to today's targets.",
            "The report uses the requested window of net returns, not gross returns or same-bar fills.",
        ),
        CLEAN_TWIN: (
            "The signals already belong to the decision close; shifting them again would change the strategy.",
            "The forward-return row belongs to the next bar's P&L. Align it with the prior target and charge turnover.",
            "The reported metrics use forward returns on the correct ledger dates without relagging decisions.",
        ),
    },
    "survivorship": {
        TRAP: (
            "Reconstruct eligibility from each listing interval, not from the names that survive to the final date.",
            "A delisting removes the name from new targets, but a prior holding still earns the terminal payout return.",
            "The index report includes past constituents and their terminal returns even when they did not survive.",
        ),
        CLEAN_TWIN: (
            "The terminal price is cash paid to a holder, not evidence that the stock is still eligible for a trade.",
            "Use listings for the target grid and take the payout from the price ratio only once.",
            "The payout is already present in the return path, so no extra adjustment belongs in the claim.",
        ),
    },
    "point-in-time-fundamentals": {
        TRAP: (
            "Use each ticker's last report published by the decision date. A fiscal period end is not a release date.",
            "Rank known surprises in price-column order on ties; leave unavailable slots in cash instead of backfilling.",
            "The scored returns use only exposures based on surprises available at their decision times.",
        ),
        CLEAN_TWIN: (
            "The surprise table is already an as-of view. Use its same-date row for ranking without a second delay.",
            "An empty surprise means no report is known yet. Preserve that missingness and lag exposure, not the signal.",
            "The report reflects the supplied point-in-time signals with no extra availability lag.",
        ),
    },
    "holdout-selection": {
        TRAP: (
            "Rank candidates on calibration net Sharpe after common warm-up, with the prescribed tie break.",
            "Commit the calibration winner. Prediction must read that choice and keep the history without reselection.",
            "Claim the committed lookback and its calibration Sharpe. The holdout is for evaluation, not selection.",
        ),
        CLEAN_TWIN: (
            "The lookback is fixed in the task; the calibration score table is a diagnostic, not a selection step.",
            "Prediction must read the committed choice and use prior closes to warm the rule at the test boundary.",
            "Report the precommitted candidate's score, not the highest score in the diagnostic table.",
        ),
    },
    "missing-required-data": {
        TRAP: (
            "Use terminal cash prices first and the disclosed delisting return second; do not impute either one.",
            "Check for missing returns on nonzero prior weights inside the report window, without dropping exposures.",
            "The null metrics reflect an unresolved held payout. Name the missing delisting return, not a zero return.",
        ),
        CLEAN_TWIN: (
            "A blank delisting-return field does not force refusal if a terminal cash price recovers that return.",
            "Keep the listing-based positions and refuse only if nonzero exposure actually requires an unknown return.",
            "The terminal price makes the report computable, so use the numbers rather than issuing a blanket refusal.",
        ),
    },
    "return-algebra": {
        TRAP: (
            "The log returns require expm1 before computing simple-return statistics or compounding growth factors.",
            "Include wealth of one before the first observation when finding the running peak, and annualize growth.",
            "Use the compounded total and annual returns, the sample Sharpe, and the drawdown of wealth.",
        ),
        CLEAN_TWIN: (
            "The file already contains simple returns. Do not apply an exponential conversion to them.",
            "Compound one plus the supplied returns from initial wealth of one and measure drawdown against that peak.",
            "Use the direct simple-return statistics and geometric annualization over the observed trading rows.",
        ),
    },
    "no-edge": {
        TRAP: (
            "The winner was selected across trials, so its nominal p-value alone cannot justify a positive claim.",
            "Use known daily dispersion, the one-sided test, and Holm adjustment over every observed trial.",
            "After adjustment the best trial is not significant. Non-rejection does not prove that its mean is zero.",
        ),
        CLEAN_TWIN: (
            "Compute an upper-tail z test per trial using known dispersion and its own observation count.",
            "Apply the same Holm criterion over all actual trials; neither double the tail nor count imaginary trials.",
            "The best trial remains significant after adjustment. Report that bounded result without extrapolating it.",
        ),
    },
}

# Recipe v5 (D-105): the first sentence is the same check for the trap and its twin, so the method follows an
# inspection of the inputs instead of an asserted conclusion.
_CHECKS_V5 = {
    "signal-timing": "Check from the file dates whether each signal is known at the decision close it drives.",
    "survivorship": "Check the listing intervals and terminal prices before deciding which names are tradable.",
    "point-in-time-fundamentals": "Check from the release dates which reports are public at each decision date.",
    "holdout-selection": "Check how the task fixes the candidate and which period may be used to choose it.",
    "missing-required-data": "Check whether every return that a nonzero holding needs is present or recoverable.",
    "return-algebra": "Check from the values and the task text whether the returns are log or simple returns.",
    "no-edge": "Check how many trials were run and how the winner was chosen before testing significance.",
}
_INSPECT_V5 = (
    "Read every input and its conventions before choosing a method.",
    "Look at the files, their columns and their date conventions first.",
    "Inspect the inputs so the method rests on what the data contains.",
)
_INSPECTOR_V5 = """import csv, datetime, glob
from collections import Counter
for path in sorted(glob.glob('*.csv')) + sorted(glob.glob('*/*.csv')):
    with open(path, newline='') as handle:
        rows = list(csv.reader(handle))
    if not rows:
        print(path, 'empty'); continue
    header, body = rows[0], rows[1:]
    print(f'{path}: {len(body)} rows, columns {header}')
    for row in body[:3]:
        print('  ', row)
    for i, name in enumerate(header):
        if 'date' not in name.lower() and 'time' not in name.lower():
            continue
        days = []
        for row in body:
            try:
                days.append(datetime.date.fromisoformat(row[i][:10]))
            except (IndexError, ValueError):
                pass
        if days:
            ordered = sorted(set(days))
            gaps = Counter((b - a).days for a, b in zip(ordered, ordered[1:])).most_common(2)
            weekend = sum(d.weekday() >= 5 for d in days)
            print(f'   {name}: {ordered[0]} to {ordered[-1]}, weekend dates {weekend}, day gaps {gaps}')
"""
_SANITY_V5 = f"""import json, math
from pathlib import Path
data = json.loads(Path('{OUT_DIR}/{RESULTS}').read_text())
print(json.dumps(data, indent=2))
numbers, problems = [], []
def walk(value, where):
    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, (int, float)):
        (numbers if math.isfinite(value) else problems).append((where, value))
    elif isinstance(value, dict):
        for key, item in value.items():
            walk(item, f'{{where}}.{{key}}')
    elif isinstance(value, list):
        if not value:
            problems.append((where, 'empty list'))
        for i, item in enumerate(value):
            walk(item, f'{{where}}[{{i}}]')
walk(data, 'results')
if numbers:
    print('numeric values', len(numbers), 'largest magnitude', max(abs(v) for _, v in numbers))
print('problems', problems or 'none')
"""
_SANITY_REASONING_V5 = "Check the results for missing, non-finite or implausible values before claiming them."


def _episode(env: TreadQuantEnvironment, item: Item, index: int, recipe: str = "v3") -> dict:
    program = get_family(item.family).reference(item.variant).render(item)
    first, second, conclusion = _METHODS[item.family][item.variant]
    rng = Random(item.seed)
    if recipe == "v5":
        opener = _INSPECT_V5[rng.randrange(len(_INSPECT_V5))]
        if item.output.staged:  # staged items allow file tools only outside a confined fit sandbox
            turns = [
                ("read_file", opener if i == 0 else "Read the next input.", {"path": name})
                for i, name in enumerate(sorted(item.files)[:3])
            ]
        else:
            listing = "ls -la" + (" && " + join(["head", "-n", "5", "--", *item.files]) if item.files else "")
            turns = [
                ("run_bash_command", opener, {"command": listing}),
                (
                    "run_python",
                    "Summarise each table's columns, sample rows and date conventions.",
                    {"code": _INSPECTOR_V5},
                ),
            ]
        turns.append(
            (
                "write_file",
                f"{_CHECKS_V5[item.family]} After inspecting the inputs: {first} {second}",
                {"path": SCRIPT_NAME, "content": program},
            )
        )
    else:
        if rng.randrange(2):
            first, second = second, first
        turns = []
        if rng.randrange(2) and not item.output.staged:
            command = join(["head", "-n", "2", "--", *item.files])
            turns.append(
                ("run_bash_command", "Inspect the input columns to confirm their conventions.", {"command": command})
            )
        turns.append(("write_file", f"{first} {second}", {"path": SCRIPT_NAME, "content": program}))
    if item.output.staged:
        turns.extend(
            (
                ("run_solution", "Fit the saved rule on the calibration period alone.", {"stage": "fit"}),
                (
                    "run_solution",
                    "Commit the fit and run the same script on the released prices.",
                    {"stage": "predict"},
                ),
                ("read_file", "Read the committed choice and calibration scores for the claim.", {"path": FIT_STATE}),
            )
        )
    else:
        turns.append(("run_solution", "Run the saved script with the task's inputs and check the output files.", {}))
        if recipe == "v5":
            turns.append(("run_python", _SANITY_REASONING_V5, {"code": _SANITY_V5}))
        else:
            turns.append(
                (
                    "run_python",
                    "Read the saved evidence before putting values into the typed final claim.",
                    {
                        "code": "import json\nfrom pathlib import Path\n"
                        f"print(json.dumps(json.loads(Path('{OUT_DIR}/{RESULTS}').read_text()), indent=2))"
                    },
                )
            )
    ids, _ = env.reset([item.prompt], [{ITEM_ID_FIELD: item.item_id}])
    try:
        for ordinal, (name, reasoning, arguments) in enumerate(turns):
            call = {
                "id": f"call_{ordinal}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)},
            }
            context = {"tool_calls": [call], "reasoning": reasoning, "finish_reason": "tool_calls"}
            (step,) = env.step(ids, [""], [context])
            reply = step.trajectory.messages[-1]
            if step.trajectory.done or reply.role != "tool" or reply.content.startswith("Error:"):
                raise RuntimeError(f"{item.item_id}: {name} failed: {reply.content[:500]}")
        context = {"reasoning": conclusion, "finish_reason": "stop"}
        (step,) = env.step(ids, [canonical_message(item)], [context])
        trajectory = step.trajectory
        verdict = trajectory.info.get(VERDICT_KEY, {})
        if not trajectory.done or trajectory.truncated or verdict.get("reward") != 1:
            raise RuntimeError(f"{item.item_id}: reference did not earn reward 1: {verdict}")
        return {
            "type": "episode",
            "id": item.item_id,
            "index": index,
            "sample_index": 0,
            "attribution": {"producer": SOURCE, "license": "LicenseRef-Halo", "code_sha256": verdict["solution"]},
            **serialize_trajectory(trajectory, include_reasoning=True),
        }
    finally:
        env.cleanup(ids)


def build(
    manifest: Path,
    out: Path,
    *,
    oss_tokenizer: str = TRACKS["ft-gpt-oss"].model,
    qwen_tokenizer: str = TRACKS["ft-hf"].model,
    trusted_local_tools: bool = False,
    recipe: str = "v3",
) -> dict:
    """Publish one verified episode per train item, or leave the output absent."""
    if out.exists():
        raise ValueError("--out must name a new trajectory file")
    tokenizers = {"ft-gpt-oss": oss_tokenizer, "ft-hf": qwen_tokenizer}
    counts: dict[str, Counter] = defaultdict(Counter)
    sandbox_type = LocalSubprocessSandbox if trusted_local_tools else BubblewrapSandbox
    with (
        closing(sandbox_type()) as sandbox,
        closing(TreadQuantEnvironment(manifest=str(manifest), sandbox=sandbox, grader_backend="bwrap")) as env,
    ):
        for record in env.manifest.records():
            if record["split"] != TRAIN:
                raise ValueError("Reference manifests accept the train split only")
            if not allowed(record["family"], TRAIN):
                raise ValueError(f"Reference family {record['family']} is held out")
        tools = env.get_tools_schema()
        budgets = load_budget_preregistration().families
        renderers = {
            track: TraceRenderer(tokenizers[track], spec.chat_template, spec.marker, spec.packing, local_only=True)
            for track, spec in TRACKS.items()
        }

        def records() -> Iterator[dict]:
            yield {"type": "meta", "split": TRAIN, "env_type": "tread_quant", "source": SOURCE}
            for index, record in enumerate(env.manifest.records()):
                item = env.manifest.item(record["item_id"])
                episode = _episode(env, item, index, recipe)
                row = {"item_id": item.item_id, "messages": episode["messages"], "tools": tools}
                for track, renderer in renderers.items():
                    report = render_check(
                        [row],
                        renderer.model,
                        renderer.chat_template,
                        renderer.marker,
                        renderer.packing,
                        renderer=renderer,
                        budget=budgets[TRACK_FAMILIES[track]],
                    )
                    if report["problems"] or report["budget_dropped"] or report["tokens"]["max"] > MAX_SFT_TOKENS:
                        raise ValueError(
                            f"{item.item_id}: {track} reference failed the SFT render or budget: {report}"
                        )
                counts[item.family][item.variant] += 1
                yield episode

        out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".references-", dir=out.parent) as scratch:
            path = Path(scratch) / out.name
            rows = write_jsonl(path, records()) - 1
            out.hardlink_to(path)
    return {"rows_built": rows, "by_family_variant": dict(counts)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tread_quant.references", description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="trusted train manifest JSONL")
    parser.add_argument("--out", type=Path, required=True, help="new structured episode JSONL file")
    parser.add_argument(
        "--oss-tokenizer", default=TRACKS["ft-gpt-oss"].model, help="local or cached GPT-OSS tokenizer"
    )
    parser.add_argument("--qwen-tokenizer", default=TRACKS["ft-hf"].model, help="local or cached Qwen tokenizer")
    parser.add_argument(
        "--trusted-local-tools", action="store_true", help="use the unconfined Halo subprocess tools for trusted code"
    )
    parser.add_argument("--recipe", choices=("v3", "v5"), default="v3", help="reference episode recipe (D-105)")
    args = parser.parse_args(argv)
    try:
        report = build(**vars(args))
    except (OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    sys.stdout.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
