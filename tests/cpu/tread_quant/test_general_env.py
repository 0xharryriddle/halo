"""Scripted native episodes exercise Halo dispatch and saved grading evidence."""

import json

import pytest

from halo.environments.environment_base import EnvironmentBase
from halo.environments.episodes.episode_keys import EPISODE_INVALID_KEY
from halo.environments.registry import build_environment
from halo.environments.rollouts.eval_runner import serialize_trajectory
from tread_quant.general.environment import VERDICT_KEY
from tread_quant.general.items import load_panel
from tread_quant.runner import RunResult


class _RepairExecutor:
    confined = True

    def __init__(self, result):
        self.result = result

    def run(self, script, files, *, argv, collect, timeout):
        assert collect == ("results.json",)
        return self.result


def _call(call_id, name, arguments):
    return {"tool_calls": [{"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}]}


def _step(env, ids, answer="", ctx=None):
    return env.step(ids, [answer], [ctx or {}])[0]


def _reset(env, item):
    return env.reset([item.prompt], [{"item_id": item.item_id}])[0]


def _assert_score(step, score):
    assert step.done and step.trajectory.total_reward == (score or 0)
    verdict = serialize_trajectory(step.trajectory)["info"][VERDICT_KEY]
    assert verdict["score"] == score
    return verdict


def test_scripted_registry_episodes_cover_all_strata():
    rows = list(load_panel("dev").values())
    repair = next(x for x in rows if x.stratum == "python")
    outputs = [case["expected"] for case in repair.grade["cases"]]
    env = build_environment(
        "tread_general", {"grader": _RepairExecutor(RunResult(0, outputs={"results.json": json.dumps(outputs)}))}
    )
    assert env.max_turns == EnvironmentBase.DEFAULT_MAX_TURNS == 10 and not env.requires_answer
    response = "```python\ndef " + repair.grade["entry_point"] + "(*args): return 0\n```"
    _assert_score(_step(env, _reset(env, repair), response), 1)
    for component in ("math", "knowledge"):
        item = next(x for x in rows if x.component == component)
        _assert_score(_step(env, _reset(env, item), item.grade["answer"]), 1)
    item = next(x for x in rows if any(check["kind"] == "schema" for check in x.grade.get("checks", [])))
    expected = next(check["expected"] for check in item.grade["checks"] if check["kind"] == "values")
    _assert_score(_step(env, _reset(env, item), json.dumps(expected)), 1)
    item = next(x for x in rows if len(x.grade.get("calls", [])) == 2)
    ids = _reset(env, item)
    for n, args in enumerate(item.grade["calls"]):
        step = _step(env, ids, ctx=_call(f"id-{n}", item.grade["tool"], json.dumps(args)))
        tool_msg = step.observation[-1]
        assert tool_msg["tool_call_id"] == f"id-{n}"
        if n == 0:
            assert tool_msg["content"].startswith("Error:")
        else:
            assert json.loads(tool_msg["content"])["value"] == item.grade["answer"]
    _assert_score(_step(env, ids, item.grade["answer"]), 1)
    env.close()


def test_tool_grader_rejects_wrong_arguments_guessed_results_no_recovery_and_bad_ids():
    rows = [x for x in load_panel("dev").values() if x.stratum == "tools"]
    recovery = next(x for x in rows if len(x.grade["calls"]) == 2)
    direct = next(x for x in rows if len(x.grade["calls"]) == 1)
    no_tool = next(x for x in rows if not x.grade["calls"])
    env = build_environment("tread_general", {})
    _assert_score(_step(env, _reset(env, direct), direct.grade["answer"]), 0)
    _assert_score(_step(env, _reset(env, no_tool), no_tool.grade["answer"]), 1)
    ids = _reset(env, no_tool)
    _step(env, ids, ctx=_call("a", direct.grade["tool"], json.dumps(direct.grade["calls"][0])))
    _assert_score(_step(env, ids, no_tool.grade["answer"]), 0)
    for args, call_id, final, critical in (
        (json.dumps({"key": "wrong"}), "a", direct.grade["answer"], None),
        (json.dumps(direct.grade["calls"][0]), "", direct.grade["answer"], "protocol"),
        ('{"key": "a", "key": "b"}', "a", direct.grade["answer"], "protocol"),
        (json.dumps(direct.grade["calls"][0]), "a", "invented", None),
    ):
        ids = _reset(env, direct)
        _step(env, ids, ctx=_call(call_id, direct.grade["tool"], args))
        assert _assert_score(_step(env, ids, final), 0)["critical"] == critical
    for second_id in (None, "same"):
        ids = _reset(env, recovery)
        first, second = recovery.grade["calls"]
        _step(env, ids, ctx=_call("same", recovery.grade["tool"], json.dumps(first)))
        if second_id is not None:
            _step(env, ids, ctx=_call(second_id, recovery.grade["tool"], json.dumps(second)))
        assert _assert_score(_step(env, ids, recovery.grade["answer"]), 0)["critical"] == (
            "protocol" if second_id else None
        )
    ids = _reset(env, direct)
    assert _assert_score(env.finalize_truncated(ids)[0], 0)["critical"] == "protocol"
    ids = _reset(env, direct)
    assert _assert_score(_step(env, ids, ctx={"finish_reason": "tool_calls"}), 0)["critical"] == "protocol"
    ids = _reset(env, recovery)
    name = recovery.grade["tool"]
    first, second = recovery.grade["calls"]
    simultaneous = (
        _call("first", name, json.dumps(first))["tool_calls"] + _call("second", name, json.dumps(second))["tool_calls"]
    )
    _step(env, ids, ctx={"tool_calls": simultaneous})
    _assert_score(_step(env, ids, recovery.grade["answer"]), 0)


def test_unconfined_backend_refused_and_real_infra_invalid_never_has_a_score():
    with pytest.raises(ValueError, match="unconfined"):
        build_environment("tread_general", {"grader_backend": "local"})
    item = next(x for x in load_panel("dev").values() if x.stratum == "python")
    env = build_environment("tread_general", {"grader": _RepairExecutor(RunResult(1, infra_error="backend down"))})
    step = _step(env, _reset(env, item), "```python\ndef " + item.grade["entry_point"] + "(*args): return 0\n```")
    assert _assert_score(step, None)["infra_error"] == "backend down"
    assert step.info[EPISODE_INVALID_KEY]
    with pytest.raises(ValueError, match="exact panel prompt"):
        env.reset([item.prompt + "!"], [{"item_id": item.item_id}])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
