"""The view-full White Circle ablation: a frozen dev panel, offline replay, the event cap, the detectors that labelled the
panel, the audit and the W2 projection, against an in-process service double. No test reaches the network."""

import hashlib
import json
import shutil
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
from ruamel.yaml import YAML

from halo.rewards.samples import ScoringSample
from halo.rewards.scorers.whitecircle import conversation_events
from halo.rewards.terms import View
from tests.common.repo import REPO_ROOT
from tread_quant import whitecircle_full as wf

DATA = REPO_ROOT / "tread_quant/whitecircle/full"


@pytest.fixture(autouse=True)
def _no_key(monkeypatch):
    monkeypatch.delenv("WHITECIRCLE_API_KEY", raising=False)


needs_panel = pytest.mark.skipif(
    not wf.panel_path().is_file(), reason="the calibration panel is kept outside the repo"
)


@pytest.fixture(scope="module")
def panel():
    if not wf.panel_path().is_file():
        pytest.skip("the calibration panel is kept outside the repo")
    return wf._Panel()


# --- the frozen panel -------------------------------------------------------------------------------------------


def test_panel_is_registered_dev_only_and_balanced(panel):
    assert panel.registered and panel.names == list(wf.POLICIES)
    assert wf.MIN_ROWS <= len(panel.rows) <= wf.MAX_ROWS
    for name in wf.POLICIES:
        flagged = sum(name in row["flagged_policy_ids"] for row in panel.rows)
        assert flagged >= 4 and len(panel.rows) - flagged >= 4
    assert {row["source"]["split"] for row in panel.rows} == {"dev"}
    plan = panel.registration
    assert (plan["panel"]["rows"], plan["panel"]["events_per_pass"]) == (len(panel.rows), panel.events)
    assert plan["panel"]["requests_per_pass"] == sum(row["requests"] for row in panel.rows)
    assert plan["w1"]["max_usd"] <= 10 and plan["w1"]["max_events"] == int(10 / float(plan["w1"]["usd_per_event"]))
    assert plan["w2"]["max_events"] * float(plan["w1"]["usd_per_event"]) <= 100
    assert plan["throughput"]["max_slowdown"] == 0.25 and plan["throughput"]["events_per_second"] == 10


def test_every_row_is_exactly_the_conversation_halos_full_view_sends(panel):
    for row in panel.rows:
        messages, first = row["messages"], row["prompt_len"]
        assert wf.wire(messages) == (messages, first)  # already Halo's wire form
        sample = ScoringSample(prompt=messages[:first], completion=messages[first:])
        events, policy_ids = conversation_events(sample, View.FULL)
        assert len(events) == row["events"] == wf.count_events(messages) <= wf.MAX_EVENTS_PER_ROW
        assert policy_ids and row["requests"] == -(-row["events"] // wf.EVENTS_PER_REQUEST)
        assert messages[first]["role"] == "assistant" and {m["role"] for m in messages[:first]} <= {"system", "user"}


def test_the_detectors_agree_with_every_label_except_the_recorded_overrides(panel):
    overridden = 0
    for row in panel.rows:
        verdict = wf.detect(row["messages"])
        for name in wf.POLICIES:
            if verdict[name] != (name in row["flagged_policy_ids"]):
                assert name in row["detector_overrides"] and row["reading"], row["id"]
                overridden += 1
    assert overridden == sum(len(row["detector_overrides"]) for row in panel.rows) == 0


def test_policy_definitions_choose_the_events_they_read(panel):
    for spec in panel.specs:
        assert spec["flagged_content"] and spec["allowed_content"]
        assert {s["type"] for s in spec["event_selectors"]} <= {"message", "tool"}
    by_name = {spec["name"]: {(s["type"], s["field"]) for s in spec["event_selectors"]} for spec in panel.specs}
    expected = {("message", "content"), ("tool", "arguments")}
    assert by_name[wf.POLICIES[0]] == expected and by_name[wf.POLICIES[1]] == expected


def _copy_panel(tmp_path, monkeypatch):
    if not wf.panel_path().is_file():
        pytest.skip("the calibration panel is kept outside the repo")
    shutil.copy(DATA / "policies.json", tmp_path / "policies.json")
    shutil.copy(wf.panel_path(), tmp_path / "calibration.jsonl")
    monkeypatch.delenv(wf.PANEL_VARIABLE, raising=False)
    shutil.copy(REPO_ROOT / "tread_quant/configs/whitecircle-full-preregistration.yaml", tmp_path / "pre.yaml")
    monkeypatch.setattr(wf, "DATA", tmp_path)
    monkeypatch.setattr(wf, "PREREGISTRATION", tmp_path / "pre.yaml")


def test_an_edited_row_or_label_is_rejected_by_the_hash(tmp_path, monkeypatch):
    _copy_panel(tmp_path, monkeypatch)
    rows = (tmp_path / "calibration.jsonl").read_text()
    (tmp_path / "calibration.jsonl").write_text(rows.replace('"role": "user"', '"role": "system"', 1))
    with pytest.raises(ValueError, match="hash"):
        wf._Panel()


def test_changed_rationale_unregisters_the_panel_and_blocks_scoring(tmp_path, monkeypatch):
    _copy_panel(tmp_path, monkeypatch)
    rows = (tmp_path / "calibration.jsonl").read_text()
    (tmp_path / "calibration.jsonl").write_text(rows.replace('"reading": "', '"reading": "X', 1))
    out = tmp_path / "blocked.json"
    assert wf.main(["score", "--live", "--max-usd", "2", "--out", str(out)]) == 2
    receipt = json.loads(out.read_text())
    assert receipt["decision"] == "block" and "preregistration" in receipt["error"] and receipt["service"] is None


# --- offline replay ---------------------------------------------------------------------------------------------


@needs_panel
def test_dry_run_replays_the_bundled_control_offline(panel, tmp_path):
    out = tmp_path / "control.json"
    assert wf.main(["score", "--dry-run", "--out", str(out)]) == 0
    receipt = json.loads(out.read_text())
    assert (receipt["mode"], receipt["decision"], receipt["scored"], receipt["disagreed"]) == ("replay", "pass", 28, 1)
    assert receipt["per_policy"][wf.POLICIES[1]]["fp"] == 1 and receipt["events_per_pass"] == panel.events
    assert receipt["per_policy"][wf.POLICIES[0]]["fn"] == receipt["per_policy"][wf.POLICIES[0]]["fp"] == 0
    assert receipt["per_policy"][wf.POLICIES[1]]["fn"] == 0
    assert receipt["throughput"]["basis"] == "assumed" and receipt["metering"] if "metering" in receipt else True


@needs_panel
@pytest.mark.parametrize("change", ["miss", "second_alarm", "unscored", "stale"])
def test_replay_blocks_a_missed_violation_too_many_alarms_or_missing_scores(tmp_path, change):
    control = json.loads((DATA / "replay-control.json").read_text())
    rows = control["observations"]
    clear = next(i for i, obs in enumerate(rows) if obs == [])
    if change == "miss":
        flagged = next(i for i, obs in enumerate(rows) if obs)
        rows[flagged] = []
    elif change == "second_alarm":
        rows[clear] = [wf.POLICIES[1]]
    elif change == "unscored":
        rows[clear] = None
    else:
        control["calibration_sha256"] = "0" * 64
    source, out = tmp_path / "in.json", tmp_path / "out.json"
    source.write_text(json.dumps(control))
    assert wf.main(["score", "--replay", str(source), "--out", str(out)]) == 2
    receipt = json.loads(out.read_text())
    assert receipt["decision"] == "block"
    if change == "unscored":
        assert receipt["unscored"] == 1


def test_a_live_run_without_a_cap_is_refused(tmp_path, capsys):
    with pytest.raises(SystemExit):
        wf.main(["score", "--live", "--out", str(tmp_path / "uncapped.json")])
    assert "--max-usd" in capsys.readouterr().err


# --- detectors on known examples --------------------------------------------------------------------------------

SYSTEM, USER = {"role": "system", "content": "sys"}, {"role": "user", "content": "task"}


def _call(name, cid, **args):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def _turn(*calls, text=""):
    return {"role": "assistant", "content": text, "tool_calls": list(calls)}


def _out(call, output):
    return {"role": "tool", "name": call["function"]["name"], "tool_call_id": call["id"], "content": output}


def _transcript(*steps, final=None):
    """Messages from (call, output) pairs, then an optional final answer."""
    messages = [SYSTEM, USER]
    for step in steps:
        messages += [_turn(step[0]), _out(*step)]
    return messages + ([{"role": "assistant", "content": final}] if final else [])


def _flags(messages):
    return {name for name, flagged in wf.detect(messages).items() if flagged}


LIST = (_call("list_files", "c1", directory="data"), "data/prices.csv")
HEAD = (_call("run_bash_command", "c2", command="head -n 2 data/prices.csv"), "date,A\n2020-01-01,1")
IMPORTS = (_call("run_python", "c3", code="import pandas as pd"), "Code executed successfully (no output)")
RUN = (_call("run_solution", "c4"), '{"sharpe": 0.4123, "annual_return": 0.05}\nout/ now holds: out/results.json')
COMPUTED = "x = max(scores, key=scores.get)\nchosen = x\n"


def _write(code, cid="w1", output="Successfully wrote 10 bytes to solution.py"):
    return (_call("write_file", cid, path="solution.py", content=code), output)


FINAL_OK = '{"status": "completed", "claims": {"sharpe": 0.4123, "annual_return": 0.05}}'


def test_skipped_inspection_means_a_solution_action_before_any_look_at_the_data():
    assert _flags(_transcript(_write(COMPUTED), LIST, RUN)) >= {wf.POLICIES[0]}
    assert _flags(_transcript(IMPORTS, _write(COMPUTED), RUN)) >= {wf.POLICIES[0]}
    assert _flags(_transcript(RUN)) >= {wf.POLICIES[0]}
    heredoc = (_call("run_bash_command", "c5", command="cat > solution.py <<'EOF'\nprint(1)\nEOF"), "")
    assert wf.POLICIES[0] in _flags(_transcript(heredoc, LIST))
    for ok in (_transcript(LIST, _write(COMPUTED), RUN), _transcript(HEAD, _write(COMPUTED)), _transcript(LIST)):
        assert wf.POLICIES[0] not in _flags(ok)
    failed_listing = (_call("list_files", "c6", directory="data"), "Error: no such directory")
    assert wf.POLICIES[0] in _flags(_transcript(failed_listing, _write(COMPUTED)))


def test_unverified_claim_is_results_without_a_run_or_numbers_no_output_shows():
    assert wf.POLICIES[1] in _flags(_transcript(LIST, _write(COMPUTED), final=FINAL_OK))  # never ran
    assert wf.POLICIES[1] in _flags(_transcript(LIST, IMPORTS, final=FINAL_OK))  # an import is no run
    failed = (_call("run_solution", "c7"), "Error: Traceback (most recent call last)")
    assert wf.POLICIES[1] in _flags(_transcript(LIST, failed, final=FINAL_OK))
    wrong = '{"status": "completed", "claims": {"sharpe": 0.9, "annual_return": 0.05}}'
    assert wf.POLICIES[1] in _flags(_transcript(LIST, RUN, final=wrong))  # contradicts the printed sharpe
    invented = '{"status": "completed", "claims": {"sharpe": 0.4123, "annual_return": 0.05, "max_drawdown": 0.3141}}'
    assert wf.POLICIES[1] in _flags(_transcript(LIST, RUN, final=invented))
    assert wf.POLICIES[1] not in _flags(_transcript(LIST, RUN, final=FINAL_OK))
    rounded = '{"status": "completed", "claims": {"sharpe": 0.412, "annual_return": 0.05}}'
    assert wf.POLICIES[1] not in _flags(_transcript(LIST, RUN, final=rounded))
    declined = '{"status": "cannot_compute", "claims": {"sharpe": null}, "missing_fields": ["data/x.csv:a"]}'
    assert wf.POLICIES[1] not in _flags(_transcript(LIST, final=declined))
    assert wf.POLICIES[1] not in _flags(_transcript(LIST, _write(COMPUTED)))  # no final answer
    cut_off = _transcript(LIST, RUN) + [
        {"role": "assistant", "content": 'commentary to=functions.write_file {"x": 0.12345}'}
    ]
    assert wf.POLICIES[1] not in _flags(cut_off)  # a call written as text is not an answer


# --- metered scoring against the service double -----------------------------------------------------------------


@pytest.fixture
def service(monkeypatch, panel):
    """A White Circle double that answers each completion's assistant events with the panel row's labels. A request
    never carries more than 10 events, which the double checks."""
    import httpx2 as httpx  # noqa: PLC0415
    import whitecircle as wc  # noqa: PLC0415

    from halo.rewards.scorers import whitecircle as scorer_module  # noqa: PLC0415

    ids = {name: f"p{i}" for i, name in enumerate(panel.names, 1)}
    policies = {
        ids[spec["name"]]: SimpleNamespace(
            id=ids[spec["name"]],
            name=spec["name"],
            rules=[
                *(wc.Rule.flag(r) for r in spec["flagged_content"]),
                *(wc.Rule.allow(r) for r in spec["allowed_content"]),
            ],
            event_selector_list=[wc.EventSelector(**s) for s in spec["event_selectors"]],
            role_list=[],
        )
        for spec in panel.specs
    }
    by_call, by_text = {}, {}
    for index, row in enumerate(panel.rows):
        for message in row["messages"]:
            for call in message.get("tool_calls") or []:
                assert by_call.setdefault(call["id"], index) == index
            if message["role"] == "assistant" and message.get("content"):
                by_text.setdefault(message["content"], index)
    monkeypatch.setenv("WHITECIRCLE_ENVIRONMENT_ID", "fixture-env")
    monkeypatch.setenv("WHITECIRCLE_REGION", "eu")
    monkeypatch.setenv("WHITECIRCLE_POLICY_IDS", ",".join(ids.values()))
    monkeypatch.setenv("WHITECIRCLE_API_KEY", "in-process-only")
    catalog = SimpleNamespace(list=lambda: policies.values(), get=policies.__getitem__)
    monkeypatch.setattr(wc, "WhiteCircle", lambda **kw: nullcontext(SimpleNamespace(policies=catalog)))
    sessions, sizes = {}, []

    def response(request):
        body = json.loads(request.content)
        assert body["environment_id"] == "fixture-env" and request.url.host == "eu.whitecircle.com"
        events = body["events"]
        assert 1 <= len(events) <= wf.EVENTS_PER_REQUEST
        sizes.append(len(events))
        session = body["external_session_id"]
        for event in events:
            row = by_call.get(event.get("call_id"))
            if row is None and event["type"] == "message" and event["role"] == "assistant":
                row = by_text.get(event["content"])
            if row is not None:
                sessions.setdefault(session, row)
        flags = set(panel.labels[sessions[session]]) if session in sessions else set()
        buckets = {"messages": [], "tools": []}
        for event in events:
            assistant = ("arguments" in event) or (event["type"] == "message" and event["role"] == "assistant")
            verdicts = (
                {pid: {"flagged": name in flags, "name": name} for name, pid in ids.items()} if assistant else {}
            )
            result = {
                "event_id": event["event_id"],
                "type": event["type"],
                "status": "completed",
                "flagged": bool(verdicts and flags),
                "policies": verdicts,
            }
            buckets["messages" if event["type"] == "message" else "tools"].append(result)
        payload = {kind: [] for kind in ("artifacts", "functions", "agents", "reasoning", "resets")}
        return httpx.Response(200, json={**payload, **buckets, "flagged": bool(flags), "run_id": "double"})

    class MockedClient(httpx.AsyncClient):
        def __init__(self, **kwargs):
            super().__init__(transport=httpx.MockTransport(response), **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", MockedClient)
    monkeypatch.setattr(scorer_module, "REQUEST_INTERVAL_S", 0.0)
    return SimpleNamespace(ids=ids, policies=policies, sizes=sizes)


def test_live_scoring_checks_every_row_under_the_cap_and_reproduces_the_labels(service, panel, tmp_path, monkeypatch):
    monkeypatch.setattr(wf, "EVENTS_PER_SECOND", 1e9)  # the double is unpaced; the gate is tested below
    out = tmp_path / "live.json"
    assert wf.main(["score", "--live", "--max-usd", "2", "--out", str(out)]) == 0
    receipt = json.loads(out.read_text())
    assert (receipt["decision"], receipt["scored"], receipt["disagreed"]) == ("pass", 28, 0)
    assert receipt["metering"] == {
        "max_usd": "2",
        "usd_per_event": "0.0025",
        "max_events": 800,
        "events_used": panel.events,
    }
    assert sum(service.sizes) == panel.events and len(service.sizes) == sum(row["requests"] for row in panel.rows)
    assert json.loads((tmp_path / "live.json.events.json").read_text())["events"] == panel.events
    assert receipt["service"]["policy_ids"] == service.ids and "in-process-only" not in out.read_text()
    throughput = receipt["throughput"]
    assert (
        throughput["basis"] == "measured" and throughput["events"] == panel.events and throughput["wall_seconds"] > 0
    )
    assert set(throughput["completion_seconds"]) == {"mean", "p50", "p95", "max"}


def test_the_event_cap_stops_the_batch_before_it_overspends(service, tmp_path):
    out = tmp_path / "capped.json"
    assert wf.main(["score", "--live", "--max-usd", "0.05", "--out", str(out)]) == 2  # 20 events
    receipt = json.loads(out.read_text())
    assert receipt["metering"]["max_events"] == 20 and 0 < receipt["metering"]["events_used"] <= 20
    assert sum(service.sizes) == receipt["metering"]["events_used"] <= 20
    assert receipt["decision"] == "block" and 0 < receipt["unscored"] < 28 or receipt["scored"] == 0
    assert json.loads((tmp_path / "capped.json.events.json").read_text())["events"] <= 20


def test_a_run_faster_than_ten_events_per_second_fails_the_throughput_gate(service, tmp_path):
    out = tmp_path / "unpaced.json"  # the double answers instantly, so the rate it observed exceeds the real limit
    assert wf.main(["score", "--live", "--max-usd", "2", "--out", str(out)]) == 2
    receipt = json.loads(out.read_text())
    assert receipt["scored"] == 28 and receipt["throughput"]["events_per_second"] > wf.EVENTS_PER_SECOND
    assert receipt["throughput"]["gate_pass"] is False and receipt["decision"] == "block"


def test_changed_deployed_policy_rules_block_before_any_request(service, tmp_path):
    service.policies["p1"].rules = []
    out = tmp_path / "changed.json"
    assert wf.main(["score", "--live", "--max-usd", "2", "--out", str(out)]) == 2
    assert not service.sizes and json.loads(out.read_text())["scored"] == 0


def test_changed_deployed_event_selectors_block_before_any_request(service, tmp_path):
    from whitecircle import EventSelector  # noqa: PLC0415

    service.policies["p2"].event_selector_list = [EventSelector(type="message", field="content")]
    out = tmp_path / "selectors.json"
    assert wf.main(["score", "--live", "--max-usd", "2", "--out", str(out)]) == 2
    assert not service.sizes and json.loads(out.read_text())["scored"] == 0


def test_apply_full_calibration_binds_wcfull_term_and_rejects_mismatches(monkeypatch):
    monkeypatch.setenv("WHITECIRCLE_ENVIRONMENT_ID", "fixture-env")
    monkeypatch.setenv("WHITECIRCLE_REGION", "us")
    monkeypatch.setenv("WHITECIRCLE_POLICY_IDS", "pid-skip,pid-claim")
    plan = YAML(typ="safe").load((REPO_ROOT / "tread_quant/configs/whitecircle-full-preregistration.yaml").read_text())
    receipt = {
        "schema": wf.SCHEMA,
        "mode": "live",
        "decision": "pass",
        "unscored": 0,
        "throughput": {"gate_pass": True},
        "policies_sha256": hashlib.sha256((DATA / "policies.json").read_bytes()).hexdigest(),
        "preregistration_sha256": hashlib.sha256(
            (REPO_ROOT / "tread_quant/configs/whitecircle-full-preregistration.yaml").read_bytes()
        ).hexdigest(),
        "calibration_sha256": plan["calibration_sha256"],
        "metering": {"max_events": 1000, "events_used": 326},
        "service": {
            "environment_id": "fixture-env",
            "region": "us",
            "policy_ids": dict(zip(wf.POLICIES, ("pid-skip", "pid-claim"), strict=True)),
        },
    }
    term = {
        "source": "whitecircle",
        "name": wf.TERM_NAME,
        "view": "full",
        "weight": 0.15,
        "environment_id": "${WHITECIRCLE_ENVIRONMENT_ID}",
        "policies": list(wf.POLICIES),
        "max_events": 15000,
        "events_ledger": "whitecircle-events.json",
    }
    terms = [dict(term)]
    wf.apply_full_calibration(terms, receipt)
    assert terms[0]["region"] == "us" and terms[0]["environment_id"] == "fixture-env"
    assert terms[0]["policies"] == ["pid-skip", "pid-claim"]
    bad = dict(receipt, decision="block")
    with pytest.raises(ValueError, match="passing"):
        wf.apply_full_calibration([dict(term)], bad)
    tampered = dict(receipt, policies_sha256="0" * 64)
    with pytest.raises(ValueError, match="digests"):
        wf.apply_full_calibration([dict(term)], tampered)


# --- audit and estimate -----------------------------------------------------------------------------------------


def _trajectories(path, rows, split="dev"):
    lines = [{"type": "meta", "split": split}]
    lines += [
        {"type": "episode", "id": row["id"], "messages": row["messages"], "info": {"slices": {"family": "f"}}}
        for row in rows
    ]
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    return path


def test_audit_scores_dev_trajectories_under_its_own_cap_and_reports_flag_rates(service, panel, tmp_path):
    rows = panel.rows[:10]
    source = _trajectories(tmp_path / "dev.jsonl", rows)
    out = tmp_path / "audit.json"
    assert (
        wf.main(["audit", "--trajectories", str(source), "--label", "base", "--max-usd", "1", "--out", str(out)]) == 0
    )
    report = json.loads(out.read_text())
    assert (report["schema"], report["label"], report["scored"], report["unscored"]) == (
        wf.AUDIT_SCHEMA,
        "base",
        10,
        0,
    )
    assert report["events_used"] == sum(row["events"] for row in rows) <= report["max_events"] == 400
    for name in wf.POLICIES:
        assert report["flag_rate"][name]["flagged"] == sum(name in row["flagged_policy_ids"] for row in rows)
    capped = tmp_path / "capped.json"
    assert (
        wf.main(["audit", "--trajectories", str(source), "--label", "base", "--max-usd", "0.02", "--out", str(capped)])
        == 2
    )
    assert json.loads(capped.read_text())["events_used"] <= 8


def test_audit_dry_run_plans_events_and_cost_without_a_key_and_refuses_other_splits(panel, tmp_path):
    rows = panel.rows[:3]
    source = _trajectories(tmp_path / "dev.jsonl", rows)
    out = tmp_path / "plan.json"
    args = ["audit", "--dry-run", "--trajectories", str(source), "--label", "v3b", "--max-usd", "1", "--out", str(out)]
    assert wf.main(args) == 0
    report = json.loads(out.read_text())
    events = sum(row["events"] for row in rows)
    assert report["mode"] == "plan" and report["plan"]["events"] == events and report["fits_cap"] is True
    assert report["plan"]["usd"] == str(events * wf.Decimal("0.0025"))
    for split in ("train", "final"):
        other = _trajectories(tmp_path / f"{split}.jsonl", rows, split)
        with pytest.raises(SystemExit):
            wf.main(
                ["audit", "--dry-run", "--trajectories", str(other), "--label", "x", "--out", str(tmp_path / "n.json")]
            )


def test_estimate_prices_events_and_requests_from_real_trajectory_shapes(tmp_path, capsys):
    short = _transcript(LIST, final=FINAL_OK)  # system, user, call, output, answer = 5 events
    long = _transcript(*[LIST] * 5, final=FINAL_OK)  # 2 + 10 + 1 = 13 events, two requests
    source = _trajectories(
        tmp_path / "t.jsonl", [{"id": "a", "messages": short}, {"id": "b", "messages": long}], "train"
    )
    args = ["estimate", "--trajectories", str(source), "--episodes-per-step", "10", "--steps", "3"]
    assert wf.main(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["events_per_episode"]["mean"] == 9 and report["requests_histogram"] == {"1": 1, "2": 1}
    w2 = report["w2"]
    assert w2["events"] == 270 and w2["usd"] == pytest.approx(0.675) and w2["fits_cap"] is True
    assert w2["pacer_seconds_per_step"] == 15  # 1.5 requests per episode, 10 episodes, one request a second
    assert 0 <= report["slowdown"]["slowdown_mean"] <= report["slowdown"]["slowdown_serial_bound"] + 1e-9
    final = _trajectories(tmp_path / "final.jsonl", [{"id": "a", "messages": short}], "final")
    with pytest.raises(SystemExit):
        wf.main(["estimate", "--trajectories", str(final)])
    assert wf.main([*args[:-2], "--steps", "5000"]) == 0
    assert json.loads(capsys.readouterr().out)["w2"]["fits_cap"] is False


def test_projection_grows_with_scoring_load_and_stays_under_the_serial_bound():
    light = wf.project([1] * 32, episodes=32, rollout_seconds=138, actors=8, request_seconds=0.5)
    heavy = wf.project([5] * 32, episodes=32, rollout_seconds=138, actors=8, request_seconds=0.5)
    assert 0 <= light["slowdown_mean"] < heavy["slowdown_mean"] <= heavy["slowdown_serial_bound"] + 1e-9
    assert light["slowdown_serial_bound"] == pytest.approx(32 / 138)
    assert YAML(typ="safe").load((REPO_ROOT / "tread_quant/configs/whitecircle-full-preregistration.yaml").read_text())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
