"""Training-only White Circle calibration against offline observations and an in-process service double."""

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

    sdk_client = wc.AsyncWhiteCircle

    def async_client(**kwargs):
        return sdk_client(**kwargs, http_client=httpx.AsyncClient(transport=httpx.MockTransport(response)))

    monkeypatch.setattr(wc, "AsyncWhiteCircle", async_client)
    return observations, policies, requests


@pytest.fixture
def passing_whitecircle_receipt(calibration_service, tmp_path):
    out = tmp_path / "service-double.json"
    assert calibration.main(["score", "--live", "--out", str(out)]) == 0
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
    assert calibration.main(["score", "--live", "--out", str(out)]) == 2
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
    assert calibration.main(["score", "--live", "--out", str(out)]) == 2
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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
