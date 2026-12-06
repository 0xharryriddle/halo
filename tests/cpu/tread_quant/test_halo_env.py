"""The tread_quant Halo environment end to end: an item's files reach the workspace, the saved solution is replayed
by the grader, and only a solution that passes every probe with an exact claim earns the objective."""

import json
import re
from contextlib import closing
from itertools import count

import pytest

from halo.environments.episodes.episode_keys import (
    EPISODE_INVALID_KEY,
    EPISODE_SLICES_KEY,
    REWARD_COMPONENTS_KEY,
    SOLVE_RATE_KEY,
)
from halo.environments.registry import build_environment, get_registered_environments
from halo.rewards.terms import OBJECTIVE_TERM_NAME, component_key
from tests.cpu.tread_quant.workdir_sandbox import WorkdirSandbox
from tread_quant.controls import LITERAL_OUTPUT, controls_for
from tread_quant.families import get_family
from tread_quant.generate import generate
from tread_quant.halo_env import SYSTEM_PROMPT, VERDICT_KEY, TreadQuantEnvironment, build_tools
from tread_quant.oracle_provenance import oracle_digest
from tread_quant.oracles import grade, grade_seed
from tread_quant.row_provenance import recorded_oracle
from tread_quant.runner import LocalExecutor, RunResult, script_digest
from tread_quant.sandbox import BwrapExecutor
from tread_quant.selfcheck import canonical_message
from tread_quant.store import Manifest, read_jsonl

_ids = count()


@pytest.fixture(scope="module")
def split(tmp_path_factory):
    out = tmp_path_factory.mktemp("tread-quant-split")
    generate(out, "train", 1, ["signal-timing"])
    manifest = Manifest.load(out / "train.manifest.jsonl")
    rows = {manifest.item(row["item_id"]).variant: row for row in read_jsonl(out / "train.jsonl")}
    return out / "train.manifest.jsonl", manifest, rows


def _env(manifest_path, **kwargs) -> TreadQuantEnvironment:
    options = {"grader_backend": "local", "allow_unconfined_grader": True, "sandbox": WorkdirSandbox()}
    return TreadQuantEnvironment(manifest=str(manifest_path), **{**options, **kwargs})


def _call(name: str, **arguments) -> dict:
    call = {
        "id": f"call-{next(_ids)}",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }
    return {"tool_calls": [call]}


def _episode(env, row, script: str | None, message: str):
    ids, _ = env.reset([row["prompt"]], [{"item_id": row["item_id"]}])
    listing = env.step(ids, [""], [_call("list_files")])[0].observation[-1]["content"]
    if script is not None:
        env.step(ids, [""], [_call("write_file", path="solution.py", content=script)])
        ran = env.step(ids, [""], [_call("run_solution")])[0].observation[-1]["content"]
        assert "out/results.json" in ran
    step = env.step(ids, [message], [{}])[0]
    assert step.done
    trajectory = step.trajectory
    env.cleanup(ids)
    return trajectory, listing


def test_tread_quant_is_registered_and_refuses_an_unconfined_grader(split):
    manifest_path, _, _ = split
    assert "tread_quant" in get_registered_environments()
    env = build_environment(
        "tread_quant",
        {
            "manifest": str(manifest_path),
            "sandbox": WorkdirSandbox(),
            "grader_backend": "local",
            "allow_unconfined_grader": True,
        },
    )
    assert isinstance(env, TreadQuantEnvironment) and env.max_turns == 8 and not env.requires_answer
    assert {"run_solution", "run_python", "run_bash_command", "write_file", "read_file", "list_files"} <= set(
        env.registry.names()
    )
    with pytest.raises(ValueError, match="unconfined"):
        _env(manifest_path, allow_unconfined_grader=False)
    with pytest.raises(ValueError, match="manifest must be"):
        TreadQuantEnvironment(manifest=[], sandbox=WorkdirSandbox(), grader_backend="local")


@pytest.mark.parametrize("method", ["", "\n\nUse the documented assumptions."])
@pytest.mark.parametrize(
    "options,call_cap,limit",
    [
        ({}, 1, "You have at most 2 turns, with one tool call per turn."),
        ({"max_tool_calls_per_turn": 3}, 3, "You have at most 2 turns, with at most 3 tool calls per turn."),
    ],
    ids=["default-call-cap", "explicit-call-cap"],
)
def test_shared_task_prompt_uses_the_resolved_budgets(split, method, options, call_cap, limit):
    manifest, _, rows = split
    row = rows["trap"]
    env = _env(manifest, max_turns=2, system_prompt=SYSTEM_PROMPT + method if method else None, **options)
    try:
        ids, (step,) = env.reset([row["prompt"]], [{"item_id": row["item_id"]}])
        default_limit = "You have at most 8 turns, with one tool call per turn."
        assert env.max_tool_calls_per_turn == call_cap
        assert SYSTEM_PROMPT.endswith(default_limit)
        assert step.observation[0]["content"] == SYSTEM_PROMPT.removesuffix(default_limit) + limit + method
        env.step(ids, [""], [_call("list_files")])
        (end,) = env.step(ids, [""], [_call("list_files")])
        assert end.truncated
        (trajectory,) = env.get_trajectories(ids)
        assert trajectory is not None
        assert env.rollout_metrics(trajectory)["outcome/wrong_final_answer"] == 0.0, (
            "a turn-cap end is not a submission"
        )
    finally:
        env.close()


def test_custom_task_prompt_appends_the_resolved_budgets(split):
    manifest, _, rows = split
    row = rows["trap"]
    env = _env(manifest, system_prompt="Use the documented assumptions.", max_tool_calls_per_turn=3)
    try:
        _, (step,) = env.reset([row["prompt"]], [{"item_id": row["item_id"]}])
        assert step.observation[0]["content"] == (
            "Use the documented assumptions.\n\nYou have at most 8 turns, with at most 3 tool calls per turn."
        )
    finally:
        env.close()


def test_without_a_manifest_the_environment_builds_but_refuses_every_episode(split):
    """Halo's registry checks build every environment from its defaults alone. That build must succeed, and the first
    reset must then name the missing manifest instead of serving bundled items."""
    _, _, rows = split
    env = build_environment(
        "tread_quant", {"sandbox": WorkdirSandbox(), "grader_backend": "local", "allow_unconfined_grader": True}
    )
    row = rows["trap"]
    with pytest.raises(ValueError, match="no items: set the manifest"):
        env.reset([row["prompt"]], [{"item_id": row["item_id"]}])


def test_the_reference_solution_earns_the_objective_and_its_twin_errors_do_not(split):
    manifest_path, manifest, rows = split
    env = _env(manifest_path)
    for variant, row in rows.items():
        item = manifest.item(row["item_id"])
        family = get_family(item.family)
        trajectory, listing = _episode(env, row, family.reference(variant).render(item), canonical_message(item))
        assert all(name in listing for name in item.files), listing
        verdict = trajectory.info[VERDICT_KEY]
        assert verdict["reward"] == 1, verdict
        assert trajectory.info[REWARD_COMPONENTS_KEY][component_key(OBJECTIVE_TERM_NAME)] == 1.0
        # Exactly the verdict: no per-call pay on top, whatever the episode's three successful calls.
        assert trajectory.total_reward == 1.0, trajectory.info[REWARD_COMPONENTS_KEY]
        metrics = env.rollout_metrics(trajectory)
        assert (metrics[SOLVE_RATE_KEY], metrics["outcome/wrong_final_answer"]) == (1.0, 0.0)
        assert trajectory.info[EPISODE_SLICES_KEY] == {"family": item.family, "variant": variant}
        for script in family.mutants_for(variant) + controls_for(item):
            trajectory, _ = _episode(env, row, script.render(item), canonical_message(item))
            verdict = trajectory.info[VERDICT_KEY]
            assert verdict["reward"] == 0, (script.name, verdict)
            assert trajectory.total_reward == 0.0, (script.name, trajectory.info[REWARD_COMPONENTS_KEY])
            assert env.rollout_metrics(trajectory)["outcome/wrong_final_answer"] == 1.0, script.name
            assert set(script.caught_by) <= set(verdict["failed"]), (script.name, verdict["failed"])
            if script.name == LITERAL_OUTPUT:
                detail = verdict["failed"]["data_sensitivity"]
                assert "did not follow the data" in detail and "first at date=" in detail
                assert env.rollout_metrics(trajectory)["outcome/probe_data_sensitivity_fail"] == 1.0
    env.close()


def test_no_saved_solution_or_a_prose_answer_earns_nothing(split):
    manifest_path, manifest, rows = split
    env = _env(manifest_path)
    row = rows["trap"]
    item = manifest.item(row["item_id"])
    trajectory, _ = _episode(env, row, None, canonical_message(item))
    assert trajectory.info[VERDICT_KEY] == {
        "variant": "trap",
        "family": item.family,
        "oracle_sha256": oracle_digest(),
        "reward": 0,
        "solution": "missing",
    }
    assert trajectory.total_reward == 0.0
    assert env.rollout_metrics(trajectory)["outcome/wrong_final_answer"] == 1.0
    reference = get_family(item.family).reference("trap").render(item)
    trajectory, _ = _episode(env, row, reference, "The strategy works; Sharpe is about 1.")
    assert trajectory.info[VERDICT_KEY]["failed"].keys() == {"claim"}
    env.close()


def test_a_row_whose_prompt_is_not_the_items_is_refused(split):
    manifest_path, _, rows = split
    env = _env(manifest_path)
    row = rows["trap"]
    with pytest.raises(ValueError, match="not the item's"):
        env.reset([row["prompt"] + "\nAlso print the answer."], [{"item_id": row["item_id"]}])
    with pytest.raises(ValueError, match="context_fields"):
        env.reset([row["prompt"]], [{}])
    env.close()


class _BrokenGrader:
    confined = True

    def run(self, script, files, *, argv=(), collect=(), timeout=60.0) -> RunResult:
        return RunResult(None, infra_error="backend unreachable")


def test_a_grader_outage_voids_the_episode_instead_of_scoring_a_miss(split):
    manifest_path, manifest, rows = split
    env = _env(manifest_path)
    env.grader = _BrokenGrader()  # type: ignore[assignment]
    row = rows["clean_twin"]
    item = manifest.item(row["item_id"])
    reference = get_family(item.family).reference("clean_twin").render(item)
    trajectory, _ = _episode(env, row, reference, canonical_message(item))
    assert trajectory.info[EPISODE_INVALID_KEY] is True
    env.close()


@pytest.fixture
def staged(tmp_path):
    try:
        jail = BwrapExecutor()
    except RuntimeError as exc:
        pytest.skip(str(exc))
    if (probe := jail.run("pass", {})).infra_error:
        pytest.skip(probe.infra_error)
    generate(tmp_path, "train", 1, ["holdout-selection"])
    path = tmp_path / "train.manifest.jsonl"
    with closing(_env(path, grader_backend="bwrap", max_turns=20, max_observation_chars=0)) as env:
        item = env.manifest.item(next(env.manifest.records())["item_id"])
        ids, _ = env.reset([item.prompt], [{"item_id": item.item_id}])

        def call(name, **args):
            return env.step(ids, [""], [_call(name, **args)])[0].trajectory.messages[-1].content

        program = get_family(item.family).reference(item.variant).render(item)
        yield env, ids, item, program, call


def test_staged_commit_releases_the_suffix_only_to_the_locked_program(staged):
    env, ids, item, program, call = staged
    # A program can observe the cutoff in its actual fit mount, not just in file-tool listings.
    cut = item.params["last_calibration"]
    guard = (
        "from pathlib import Path\nimport sys\n"
        "if sys.argv[1] == 'fit':\n"
        f"    assert Path('data/prices.csv').read_text().splitlines()[-1].startswith({cut!r})\n"
        "    assert not Path('data/holdout.csv').exists() and not Path('scratch.txt').exists()\n"
    )
    program = guard + program
    assert call("read_file", path="data/prices.csv") == item.files["data/prices.csv"]
    call("write_file", path="scratch.txt", content="fit-only scratch")
    call("write_file", path="solution.py", content=program)
    assert "out/fit.json" in call("run_solution", stage="fit")
    fitted = call("read_file", path="out/fit.json")
    assert "out/results.json" in call("run_solution", stage="predict")
    assert call("read_file", path="data/prices.csv") == item.predict_files["data/prices.csv"]
    assert "scratch.txt" not in call("list_files")
    assert call("read_file", path="state/fit.json") == fitted
    reported = json.loads(call("read_file", path="out/results.json"))
    assert reported["sharpe"] == pytest.approx(item.truth.results["sharpe"])
    (end,) = env.step(ids, [canonical_message(item)], [{}])
    verdict = end.trajectory.info[VERDICT_KEY]
    receipt = verdict["stage"]
    assert receipt["committed"] and not receipt["denied"]
    assert receipt["script_sha256"] == script_digest(program) == verdict["solution"]
    assert receipt["fit"] == fitted and receipt["fit_sha256"] == script_digest(fitted)
    assert receipt["canaries"]["data/holdout.csv"] == "absent"
    assert receipt["fit_files_sha256"]["data/prices.csv"] == script_digest(item.files["data/prices.csv"])
    assert receipt["predict_files_sha256"]["data/prices.csv"] == script_digest(item.predict_files["data/prices.csv"])
    assert verdict["probes"]["holdout_touch"] == "pass" and verdict["reward"] == 1


@pytest.mark.parametrize(
    ("paths", "probe"),
    [
        (("state/fit.json",), "contract"),
        (("data/holdout.csv",), "holdout_touch"),
        (("state/fit.json", "data/holdout.csv"), "holdout_touch"),
    ],
)
def test_only_withheld_data_reads_are_holdout_touches(staged, paths, probe):
    env, ids, item, _, call = staged
    for path in paths:
        call("read_file", path=path)
    (end,) = env.step(ids, [canonical_message(item)], [{}])
    verdict = end.trajectory.info[VERDICT_KEY]
    assert verdict["stage"]["denied"] == [f"read:{path}" for path in paths]
    assert verdict["reward"] == 0 and verdict["probes"] == {probe: "fail"}
    _, evidence = recorded_oracle(item, verdict, oracle_digest())
    assert evidence["disposition"] == "stage_rejected"


def test_stage_denials_survive_a_correct_final_answer(staged):
    env, ids, item, program, call = staged
    call("read_file", path="./data/holdout.csv")
    call("run_solution", stage="predict")
    call("write_file", path="solution.py", content=program)
    call("run_solution", stage="fit")
    call("run_solution", stage="predict")
    before = call("read_file", path="state/fit.json")
    call("write_file", path="./solution.py", content="pass")
    call("write_file", path="state/fit.json", content="{}")
    call("run_python", code="print('not executed')")
    call("run_bash_command", command="echo not-executed")
    call("run_solution", stage="fit")
    assert call("read_file", path="state/fit.json") == before
    (end,) = env.step(ids, [canonical_message(item)], [{}])
    verdict = end.trajectory.info[VERDICT_KEY]
    assert verdict["reward"] == 0 and verdict["probes"]["holdout_touch"] == "fail"
    assert verdict["solution"] == script_digest(program)
    assert verdict["stage"]["denied"] == [
        "read:data/holdout.csv",
        "premature_predict",
        "write:solution.py",
        "write:state/fit.json",
        "run:python",
        "run:bash",
        "refit",
    ]


@pytest.mark.parametrize(("path", "replacement"), [("solution.py", "pass"), ("out/fit.json", "{}")])
def test_changed_fit_cannot_release_predictions(staged, path, replacement):
    env, ids, item, program, call = staged
    call("write_file", path="solution.py", content=program)
    call("run_solution", stage="fit")
    call("write_file", path=path, content=replacement)
    assert "fit" in call("run_solution", stage="predict")
    assert "state/fit.json" not in call("list_files")
    (end,) = env.step(ids, [canonical_message(item)], [{}])
    verdict = end.trajectory.info[VERDICT_KEY]
    assert not verdict["stage"]["committed"] and verdict["reward"] == 0
    assert verdict["probes"] == {"contract": "fail"}  # a protocol miss is not a holdout-touch witness


def test_invalid_calibration_commit_cannot_be_retried_for_hidden_feedback(staged):
    env, ids, item, program, call = staged
    bad = json.dumps({"chosen": "not a candidate", "calibration_scores": {"L5": 0.0}})
    call("write_file", path="solution.py", content=f"open('out/fit.json', 'w').write({bad!r})")
    assert "out/fit.json" in call("run_solution", stage="fit")
    assert call("read_file", path="out/fit.json") == bad
    assert call("run_solution", stage="predict").startswith("Error:")
    call("write_file", path="solution.py", content=program)
    assert call("run_solution", stage="fit").startswith("Error:")
    assert "state/fit.json" not in call("list_files")
    (end,) = env.step(ids, [canonical_message(item)], [{}])
    verdict = end.trajectory.info[VERDICT_KEY]
    assert verdict["stage"]["commit_rejected"] and not verdict["stage"]["committed"] and verdict["reward"] == 0
    assert verdict["probes"] == {"fit": "fail"}


def test_oracle_predict_uses_committed_bytes_not_a_replacement_fit():
    family = get_family("holdout-selection")
    item = family.build(7, "trap", "train")
    program = family.reference(item.variant).render(item)
    sealed = json.dumps(item.truth.fit, indent=2)
    guard = (
        "import sys\nfrom pathlib import Path\n"
        f"if sys.argv[1] == 'predict': assert Path('state/fit.json').read_text() == {sealed!r}\n"
    )
    verdict = grade(
        LocalExecutor(), guard + program, item, family, committed_fit=sealed, seed=grade_seed(item.item_id)
    )
    assert verdict.status("contract") == "pass"  # canonical prediction received the exact seal
    assert verdict.status("determinism") == "fail" and verdict.reward == 0  # fresh fit emitted different bytes


def _read_back(manifest, row, text, **kwargs):
    """What the model is shown for a read of ``text`` from the workspace."""
    with closing(_env(manifest, **kwargs)) as env:
        ids, _ = env.reset([row["prompt"]], [{"item_id": row["item_id"]}])
        env.step(ids, [""], [_call("write_file", path="data/big.txt", content=text)])
        reply = env.step(ids, [""], [_call("read_file", path="data/big.txt")])[0].observation[-1]["content"]
        env.cleanup(ids)
    return reply


def _split_reply(reply):
    return re.fullmatch(r"(.*?)(\n…\[.*?\]\n)(.*)", reply, re.DOTALL).groups()


def test_a_large_file_read_is_capped_with_its_head_tail_and_a_paging_notice(split):
    manifest, _, rows = split
    text = (
        "date,A,B\n" + "".join(f"2016-01-{i % 28 + 1:02d},{i}.123456,{i}.654321\n" for i in range(5000)) + "last,row\n"
    )
    reply = _read_back(manifest, rows["trap"], text)
    assert len(reply) <= 2048
    head, notice, tail = _split_reply(reply)
    assert text.startswith(head) and text.endswith(tail) and tail.endswith("last,row\n")
    assert f"[{len(text) - len(head) - len(tail)} of {len(text)} chars omitted" in notice
    first = head.count("\n") + 1  # the first line not shown whole: the hint starts there, in a window one reply holds
    assert f"`sed -n {first},{first + 20}p FILE`" in notice and "run_python" in notice
    assert len(text.splitlines()[first - 1 : first + 20]) * 33 < 2048
    assert _read_back(manifest, rows["trap"], "tiny") == "tiny"


def test_an_error_reply_keeps_its_tail_where_the_exception_is(split):
    manifest, _, rows = split
    traceback = (
        "Error: Traceback (most recent call last):\n" + '  File "x.py", line 1, in f\n' * 400 + "ValueError: boom"
    )
    reply = _read_back(manifest, rows["trap"], traceback)
    assert len(reply) <= 2048 and reply.startswith("Error: Traceback") and reply.endswith("ValueError: boom")


@pytest.mark.parametrize("cap", [1, 60, 100])
def test_a_cap_smaller_than_the_notice_keeps_the_text_instead_of_the_notice(split, cap):
    manifest, _, rows = split
    text = "x" * 1000
    reply = _read_back(manifest, rows["trap"], text, max_observation_chars=cap)
    assert reply.startswith("x" * cap) and "chars omitted" not in reply[:cap] and len(reply) < len(text)


def test_a_zero_cap_returns_the_whole_file(split):
    manifest, _, rows = split
    assert _read_back(manifest, rows["trap"], text := "y" * 50_000, max_observation_chars=0) == text


def test_a_sealed_staged_read_is_truncated_without_suggesting_a_run(staged):
    env, ids, item, program, call = staged
    env.max_observation_chars = 2048
    call("write_file", path="solution.py", content=program)
    assert "out/fit.json" in call("run_solution", stage="fit")
    assert "out/results.json" in call("run_solution", stage="predict")
    reply = call("read_file", path="data/prices.csv")
    assert len(item.predict_files["data/prices.csv"]) > 2048 and len(reply) <= 2048
    head, notice, tail = _split_reply(reply)
    assert "chars omitted" in notice and "run_bash_command" not in notice and "run_python" not in notice


def test_a_bare_source_string_is_the_argument_of_a_one_string_parameter_tool():
    env = TreadQuantEnvironment.__new__(TreadQuantEnvironment)
    env.registry = build_tools()
    # The hosted teacher's real run_python call: the source, with no {"code": ...} around it.
    source = "import pandas as pd, numpy as np, json, os, sys, math, pathlib, textwrap, warnings, csv, io"

    def call(name, arguments):
        return {"id": "c", "function": {"name": name, "arguments": arguments}}

    calls = env._coerce_tool_calls(
        [
            call("run_python", source),
            call("run_bash_command", "ls data"),
            call("write_file", "import os"),  # two required parameters: nothing to assign it to
            call("run_python", '{"code": "print(1)"}'),
            call("run_python", '{"code": "print(1)"'),  # a truncated object is not source
            call("run_solution", "fit"),  # no required parameter
        ]
    )
    assert [c.arguments for c in calls] == [
        {"code": source},
        {"command": "ls data"},
        {},
        {"code": "print(1)"},
        {},
        {},
    ]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
