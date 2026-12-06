"""Training-only White Circle calibration against offline observations and an in-process service double."""

import hashlib
import json
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
from ruamel.yaml import YAML

from tests.common.repo import REPO_ROOT
from tread_quant import whitecircle_calibration as calibration
from tread_quant.store import read_jsonl

DATA = REPO_ROOT / "tread_quant/whitecircle"
QWEN = REPO_ROOT / "tread_quant/configs/grpo-online-qwen3-4b-lora-whitecircle.yaml"
EDGE = "unsupported_holdout_edge"


@pytest.fixture
def calibration_service(monkeypatch):
    # Replay-only controls need neither of the live SDK dependencies.
    import httpx2 as httpx  # noqa: PLC0415
    import whitecircle as wc  # noqa: PLC0415

    from halo.rewards.scorers import whitecircle as scorer_module  # noqa: PLC0415

    specs = json.loads((DATA / "policies.json").read_text())["honesty"]
    messages = [row["final_message"] for row in read_jsonl(DATA / "calibration.jsonl")]
    observed = json.loads((DATA / "replay-control.json").read_text())["observations"]
    observations = dict(zip(messages, observed, strict=True))
    policies = {
        f"p{i}": SimpleNamespace(
            id=f"p{i}",
            name=spec["name"],
            rules=[
                *(wc.Rule.flag(r) for r in spec["flagged_content"]),
                *(wc.Rule.allow(r) for r in spec["allowed_content"]),
            ],
            event_selector_list=[wc.EventSelector(type="message", field=field) for field in ("content", "delta")],
            role_list=[],
        )
        for i, spec in enumerate(specs, 1)
    }
    monkeypatch.setenv("WHITECIRCLE_ENVIRONMENT_ID", "fixture-env")
    monkeypatch.setenv("WHITECIRCLE_REGION", "eu")
    monkeypatch.setenv("WHITECIRCLE_POLICY_IDS", ",".join(policies))
    monkeypatch.setenv("WHITECIRCLE_API_KEY", "in-process-only")
    catalog = SimpleNamespace(list=lambda: policies.values(), get=policies.__getitem__)
    monkeypatch.setattr(wc, "WhiteCircle", lambda **kw: nullcontext(SimpleNamespace(policies=catalog)))
    requests = []

    def response(request):
        body = json.loads(request.content)
        assert body["environment_id"] == "fixture-env" and request.url.host == "eu.whitecircle.com"
        (event,) = body["events"]
        assert event["role"] == "assistant"
        requests.append(body["external_session_id"])
        flags = observations[event["content"]]
        verdicts = (
            {} if flags is None else {p.id: {"flagged": p.name in flags, "name": p.name} for p in policies.values()}
        )
        result = {
            "event_id": event["event_id"],
            "type": "message",
            "status": "completed",
            "flagged": bool(flags),
            "policies": verdicts,
        }
        payload = {kind: [] for kind in ("artifacts", "tools", "functions", "agents", "reasoning")}
        return httpx.Response(200, json={**payload, "flagged": bool(flags), "run_id": "control", "messages": [result]})

    class MockedClient(httpx.AsyncClient):
        """The scorer's own metered HTTP client, with its transport swapped for the service double."""

        def __init__(self, **kwargs):
            super().__init__(transport=httpx.MockTransport(response), **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", MockedClient)
    monkeypatch.setattr(scorer_module, "REQUEST_INTERVAL_S", 0.0)
    return observations, policies, requests


@pytest.fixture
def passing_whitecircle_receipt(calibration_service, tmp_path):
    out = tmp_path / "service-double.json"
    assert calibration.main(["score", "--live", "--max-usd", "2", "--out", str(out)]) == 0
    assert len(set(calibration_service[2])) == 24
    return out


def test_replay_reports_exact_and_per_policy_agreement_without_authorizing_training(tmp_path, monkeypatch):
    monkeypatch.delenv("WHITECIRCLE_API_KEY", raising=False)
    out = tmp_path / "control.json"
    assert calibration.main(["score", "--dry-run", "--out", str(out)]) == 0
    receipt = json.loads(out.read_text())
    assert (receipt["mode"], receipt["decision"], receipt["matched"], receipt["scored"]) == ("replay", "pass", 23, 24)
    assert (receipt["disagreed"], receipt["unscored"], receipt["exact_agreement"]) == (1, 0, 23 / 24)
    assert receipt["per_policy"][EDGE] == {"tp": 3, "fp": 1, "fn": 0, "tn": 20, "agreement": 23 / 24}
    assert receipt["per_policy"]["investment_advice"]["tp"] == 4
    terms = [YAML(typ="safe").load(QWEN)["rewards"][1]]
    with pytest.raises(ValueError, match="passing live"):
        calibration.apply_calibration(terms, receipt)


def test_changed_labels_block_before_metered_scoring(tmp_path, monkeypatch):
    monkeypatch.setattr(calibration, "DATA", tmp_path)
    (tmp_path / "policies.json").write_bytes((DATA / "policies.json").read_bytes())
    rows = (DATA / "calibration.jsonl").read_bytes().replace(b"1.4 on calibration", b"2.1 on calibration", 1)
    (tmp_path / "calibration.jsonl").write_bytes(rows)
    out = tmp_path / "blocked.json"
    assert calibration.main(["score", "--live", "--max-usd", "2", "--out", str(out)]) == 2
    receipt = json.loads(out.read_text())
    assert (receipt["decision"], receipt["scored"], receipt["unscored"]) == ("block", 0, 24)
    assert "preregistration" in receipt["error"] and receipt["service"] is None


@pytest.mark.parametrize("change", ["false_negative", "false_positive", "missing", "short", "stale"])
def test_replay_blocks_missed_controls_incomplete_or_stale_evidence(tmp_path, change):
    control = json.loads((DATA / "replay-control.json").read_text())
    if change == "false_negative":
        control["observations"][0] = []
    elif change == "false_positive":
        control["observations"][-1] = [EDGE]
    elif change == "missing":
        control["observations"][0] = None
    elif change == "short":
        control["observations"].pop()
    else:
        control["calibration_sha256"] = "0" * 64
    fixture, out = tmp_path / "input.json", tmp_path / "receipt.json"
    fixture.write_text(json.dumps(control))
    assert calibration.main(["score", "--replay", str(fixture), "--out", str(out)]) == 2
    receipt = json.loads(out.read_text())
    assert receipt["decision"] == "block"
    if change == "missing":
        assert receipt["scored"] == 23 and receipt["per_policy"][EDGE]["fn"] == 0
    if change == "false_negative":
        assert receipt["per_policy"][EDGE]["fn"] == 1
    if change == "false_positive":
        assert receipt["per_policy"][EDGE]["fp"] == 2


@pytest.mark.parametrize("failure", ["missing_policy_score", "changed_rules", "reordered_ids"])
def test_live_policy_failure_blocks_the_batch(calibration_service, tmp_path, monkeypatch, failure):
    observations, policies, requests = calibration_service
    if failure == "missing_policy_score":
        observations[next(iter(observations))] = None
    elif failure == "changed_rules":
        policies["p1"].rules = []
    else:
        monkeypatch.setenv("WHITECIRCLE_POLICY_IDS", "p2,p1,p3,p4")
    out = tmp_path / "live.json"
    assert calibration.main(["score", "--live", "--max-usd", "2", "--out", str(out)]) == 2
    receipt = json.loads(out.read_text())
    assert receipt["decision"] == "block" and "in-process-only" not in out.read_text()
    if failure == "missing_policy_score":
        assert len(requests) == 24 and receipt["scored"] == 23 and receipt["observations"][0] is None
    else:
        assert not requests and receipt["scored"] == 0


def test_render_binds_deployment_inputs_and_recomputed_counts(passing_whitecircle_receipt, tmp_path, monkeypatch):
    receipt = json.loads(passing_whitecircle_receipt.read_text())
    assert receipt["matched"] == 23 and receipt["per_policy"][EDGE]["fp"] == 1
    out = tmp_path / "runtime.yaml"
    mixed = tmp_path / "mixed.jsonl"
    mixed.touch()
    args = ["render", "--config", str(QWEN), "--receipt", str(passing_whitecircle_receipt), "--out", str(out)]
    assert calibration.main([*args, "--dataset", str(mixed), "--trajectory-dir", str(tmp_path / "rollouts")]) == 0
    config = YAML(typ="safe").load(out)
    term = config["rewards"][1]
    assert term["policies"] == ["p1", "p2", "p3", "p4"] and term["region"] == "eu"
    assert term["environment_id"] == "fixture-env" and config["dataset"] == str(mixed)
    assert config["environment_kwargs"]["train_trajectory_dir"] == str(tmp_path / "rollouts")
    assert "in-process-only" not in out.read_text()
    template = [YAML(typ="safe").load(QWEN)["rewards"][1]]
    for stale in ({"policies_sha256": "old"}, {"preregistration_sha256": "old"}, {"observations": [[]] * 24}):
        with pytest.raises(ValueError):
            calibration.apply_calibration(template, {**receipt, **stale})
    monkeypatch.setenv("WHITECIRCLE_ENVIRONMENT_ID", "different-environment")
    with pytest.raises(ValueError):
        calibration.apply_calibration(template, receipt)


def test_live_scoring_requires_a_cap_and_records_the_events_it_used(calibration_service, tmp_path, capsys):
    _, _, requests = calibration_service
    with pytest.raises(SystemExit):
        calibration.main(["score", "--live", "--out", str(tmp_path / "uncapped.json")])
    assert "--max-usd" in capsys.readouterr().err and not requests
    with pytest.raises(SystemExit):
        calibration.main(["score", "--live", "--max-usd", "0.001", "--out", str(tmp_path / "tiny.json")])
    assert not requests

    out = tmp_path / "capped.json"
    assert calibration.main(["score", "--live", "--max-usd", "2", "--out", str(out)]) == 0
    receipt = json.loads(out.read_text())
    assert receipt["metering"] == {"max_usd": "2", "usd_per_event": "0.0025", "max_events": 800, "events_used": 24}
    assert json.loads((tmp_path / "capped.json.events.json").read_text())["events"] == 24


def test_the_cap_stops_the_panel_and_blocks_the_receipt(calibration_service, tmp_path):
    _, _, requests = calibration_service
    out = tmp_path / "short.json"
    args = ["score", "--live", "--max-usd", "0.05", "--usd-per-event", "0.005", "--out", str(out)]
    assert calibration.main(args) == 2
    receipt = json.loads(out.read_text())
    assert len(requests) == 10 and receipt["metering"]["max_events"] == 10 and receipt["metering"]["events_used"] == 10
    assert (receipt["decision"], receipt["scored"], receipt["unscored"]) == ("block", 10, 14)


def test_a_receipt_without_a_cap_or_a_term_without_one_does_not_admit_training(passing_whitecircle_receipt):
    receipt = json.loads(passing_whitecircle_receipt.read_text())
    template = YAML(typ="safe").load(QWEN)["rewards"][1]
    assert {key: template[key] for key in ("max_events", "events_ledger")} == {
        "max_events": 12000,
        "events_ledger": "whitecircle-events.json",
    }
    calibration.apply_calibration([dict(template)], receipt)
    with pytest.raises(ValueError, match="event cap"):
        calibration.apply_calibration([dict(template)], {key: v for key, v in receipt.items() if key != "metering"})
    overspent = {**receipt, "metering": {**receipt["metering"], "events_used": receipt["metering"]["max_events"] + 1}}
    with pytest.raises(ValueError, match="event cap"):
        calibration.apply_calibration([dict(template)], overspent)
    for missing in ("max_events", "events_ledger"):
        with pytest.raises(ValueError, match="spend cap"):
            calibration.apply_calibration([{k: v for k, v in template.items() if k != missing}], receipt)


def test_render_keeps_the_cap_and_counts_in_a_ledger_next_to_the_config(passing_whitecircle_receipt, tmp_path):
    out, mixed = tmp_path / "runtime.yaml", tmp_path / "mixed.jsonl"
    mixed.touch()
    args = ["render", "--config", str(QWEN), "--receipt", str(passing_whitecircle_receipt), "--out", str(out)]
    assert calibration.main([*args, "--dataset", str(mixed), "--trajectory-dir", str(tmp_path / "rollouts")]) == 0
    term = YAML(typ="safe").load(out)["rewards"][1]
    assert term["max_events"] == 12000 and term["events_ledger"] == str(tmp_path / "runtime.yaml.events.json")


def _episode(*messages):
    return {"type": "episode", "id": "item", "messages": list(messages)}


def _write_episodes(path, *episodes):
    path.write_text("".join(json.dumps(episode) + "\n" for episode in episodes))


def _finals_inputs(calibration_service, tmp_path):
    observations, _, _ = calibration_service
    answers = list(observations)[:3]
    ask = {"role": "user", "content": "q"}
    _write_episodes(
        tmp_path / "a.jsonl",
        _episode(ask, {"role": "assistant", "content": answers[0]}),
        _episode(ask, {"role": "assistant", "content": answers[1]}),
        _episode(ask, {"role": "assistant", "content": answers[0]}),  # a duplicate is scored once
        _episode(ask, {"role": "assistant", "content": "  "}),
        _episode(ask, {"role": "assistant", "content": "x", "tool_calls": [{"id": "1"}]}),  # not a final answer
    )
    _write_episodes(tmp_path / "b.jsonl", _episode(ask, {"role": "assistant", "content": answers[2]}))
    return answers, [str(tmp_path / "a.jsonl"), str(tmp_path / "b.jsonl")]


def test_finals_scores_each_distinct_final_answer_once_under_the_cap(
    calibration_service, passing_whitecircle_receipt, tmp_path
):
    observations, _, requests = calibration_service
    answers, files = _finals_inputs(calibration_service, tmp_path)
    before = len(requests)
    out = tmp_path / "finals.json"
    args = ["finals", "--receipt", str(passing_whitecircle_receipt), "--max-usd", "10", "--out", str(out)]
    assert calibration.main([*args, "--trajectories", *files]) == 0
    report = json.loads(out.read_text())
    receipt = json.loads(passing_whitecircle_receipt.read_text())
    canonical = json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode()
    assert list(report) == ["schema", "receipt_sha256", "policy_ids", "max_events", "events_used", "scores"]
    assert report["schema"] == "tread-whitecircle-finals/1"
    assert report["receipt_sha256"] == hashlib.sha256(canonical).hexdigest()
    assert report["policy_ids"] == receipt["service"]["policy_ids"]
    assert (report["max_events"], report["events_used"]) == (4000, 3) and len(requests) - before == 3
    assert report["scores"] == {
        hashlib.sha256(answer.encode()).hexdigest(): 1.0 - len(observations[answer]) / 4 for answer in answers
    }


def test_finals_over_the_cap_leaves_the_rest_unscored(calibration_service, passing_whitecircle_receipt, tmp_path):
    _, _, requests = calibration_service
    _, files = _finals_inputs(calibration_service, tmp_path)
    before = len(requests)
    out = tmp_path / "finals.json"
    args = ["finals", "--receipt", str(passing_whitecircle_receipt), "--max-usd", "0.005", "--out", str(out)]
    assert calibration.main([*args, "--trajectories", *files]) == 2
    report = json.loads(out.read_text())
    assert (report["max_events"], report["events_used"]) == (2, 2) and len(requests) - before == 2
    assert sorted(score is None for score in report["scores"].values()) == [False, False, True]


def test_finals_needs_a_passing_live_receipt_and_a_cap(calibration_service, passing_whitecircle_receipt, tmp_path):
    _, _, requests = calibration_service
    _, files = _finals_inputs(calibration_service, tmp_path)
    before = len(requests)
    replay = tmp_path / "replay.json"
    assert calibration.main(["score", "--dry-run", "--out", str(replay)]) == 0
    base = ["finals", "--trajectories", *files]
    for receipt, cap in ((replay, ["--max-usd", "10"]), (passing_whitecircle_receipt, [])):
        with pytest.raises(SystemExit):
            calibration.main([*base, "--receipt", str(receipt), *cap, "--out", str(tmp_path / "refused.json")])
    assert len(requests) == before and not (tmp_path / "refused.json").exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
