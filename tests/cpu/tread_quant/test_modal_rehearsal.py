"""The CPU rehearsal gates paid submission and only runs the approved fixture steps."""

import hashlib
import json
import subprocess
import sys
from contextlib import contextmanager, nullcontext
from decimal import Decimal
from types import SimpleNamespace

import pytest

from scripts.tread import modal_rehearsal as rehearsal

PLAN = "tread_quant/configs/calibration-plan.json"
LOCKED = "tread_quant/general/data/locked.jsonl"
DIGEST = "sha256:" + "b" * 64
WORKSPACE = "fixture-workspace"
KNOWN_FAILURE = "tests/cpu/environments/test_reasoning_key_render.py::test_matrix_covers_the_reasoning_roster"


def _git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "--quiet", "--initial-branch=work")
    _git(repo, "config", "user.name", "Fixture")
    _git(repo, "config", "user.email", "fixture@example.test")
    _git(repo, "config", "commit.gpgsign", "false")
    for name, text in (
        (PLAN, '{"oracle_sha256": "' + "a" * 64 + '"}\n'),
        (LOCKED, "synthetic sealed fixture\n"),
        ("competition/submission.yaml", "schema: 1\n"),
    ):
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    _git(repo, "add", ".")
    _git(repo, "commit", "--quiet", "-m", "Fixture")
    commit = _git(repo, "rev-parse", "HEAD")
    _git(repo, "update-ref", "refs/remotes/halo/competition", commit)
    monkeypatch.setattr(rehearsal, "ROOT", repo)
    monkeypatch.setattr(rehearsal, "PLAN_FREEZE", commit)
    monkeypatch.setattr(rehearsal, "oracle_digest", lambda: "a" * 64)
    monkeypatch.setitem(sys.modules, "modal", None)
    return repo, commit, tmp_path / "receipt.json"


def _pricing(tmp_path, route, rate, attempts, ceiling):
    scope = {"provider": "modal", "account": WORKSPACE}
    path = tmp_path / "pricing.json"
    path.write_text(
        json.dumps(
            {
                "schema": "tread-launch-pricing/1",
                "route": route,
                "rates": [
                    {**scope, "resource": "CPU", "usd_per_hour": rate, "attempts": attempts, "provenance": "fixture"}
                ],
                "ceilings": [
                    {
                        **scope,
                        "provider_gross_usd": ceiling,
                        "covers": ["app-overhead"],
                        "t02_evidence": "fixture ceiling",
                        "t82_evidence": "fixture cleanup ceiling",
                    }
                ],
            }
        )
    )
    return str(path)


@pytest.fixture
def pricing(tmp_path):
    return _pricing(tmp_path, "modal-image-rehearsal", "0.5064", 2, "2.0192")


@pytest.mark.parametrize("digest", [None, DIGEST])
def test_preview_is_keyless_and_does_not_create_the_output(checkout, capsys, digest):
    repo, commit, out = checkout
    args = ["--commit", commit, "--arch", "hopper", "--out", str(out)]
    if digest is not None:
        args += ["--image-digest", digest]
    assert rehearsal.main(args) == 0
    spec = json.loads(capsys.readouterr().out)
    tag = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
    assert spec["image"] == (f"{tag}@{digest}" if digest else tag)
    assert spec["image_pin"] == ("digest" if digest else "tag-only")
    assert spec["commit"] == commit
    assert spec["plan_sha256"] == hashlib.sha256((repo / PLAN).read_bytes()).hexdigest()
    assert spec["pricing"]["assumed_attempts"] == 2
    assert Decimal(spec["compute_timeout_usd"]) == Decimal("1.5192")
    assert not out.exists()


@pytest.mark.parametrize("cap", [None, "nan", "inf", "0", "2.019199"])
def test_missing_invalid_or_low_cap_refuses_before_modal(checkout, pricing, cap, capsys):
    _, commit, out = checkout
    args = ["--commit", commit, "--out", str(out), "--workspace", WORKSPACE, "--execute", "--pricing", pricing]
    if cap is not None:
        args += ["--max-usd", cap]
    with pytest.raises(SystemExit) as exc:
        rehearsal.main(args)
    assert exc.value.code == 2
    assert "--max-usd" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize("workspace", [None, "not a workspace"])
def test_execution_requires_an_explicit_workspace(checkout, capsys, workspace):
    _, commit, out = checkout
    args = ["--commit", commit, "--out", str(out), "--execute", "--max-usd", "2.0192"]
    if workspace is not None:
        args += ["--workspace", workspace]
    with pytest.raises(SystemExit) as exc:
        rehearsal.main(args)
    assert exc.value.code == 2
    assert "--workspace" in capsys.readouterr().err


@pytest.mark.parametrize("failure", [None, "bwrap-userns", "calibration-check"])
def test_receipt_records_order_and_stops_after_failure(checkout, failure, tmp_path, monkeypatch):
    repo, commit, _ = checkout
    calls = []
    elapsed = 0

    def run_step(argv, *, root, env, timeout):
        nonlocal elapsed
        elapsed += 2040 if argv[1:3] == ["-m", "pytest"] else 10
        calls.append(argv)
        if (failure, argv[:2]) == ("bwrap-userns", ["bwrap", "--unshare-all"]):
            return 1, "bwrap: creating a user namespace: Operation not permitted"
        if failure == "calibration-check" and argv[1:4] == ["-m", "tread_quant.calibration", "check"]:
            return 1, "block: admission control failed"
        assert root == repo and env["HF_HUB_OFFLINE"] == "1" and timeout > 0
        return 0, "fixture output"

    monkeypatch.setattr(rehearsal, "_run_step", run_step)
    monkeypatch.setattr(rehearsal, "time", SimpleNamespace(monotonic=lambda: elapsed))
    spec = {
        "commit": commit,
        "image": "public.ecr.aws/whitecircle/halo:blackwell-1.3.0",
        "plan_sha256": "b" * 64,
        "oracle_sha256": "a" * 64,
    }
    receipt = rehearsal.run_rehearsal(spec, root=repo, hub=tmp_path / "hub")
    names = [
        "environment",
        "bwrap-version",
        "bwrap-userns",
        "calibration-dev",
        "calibration-protected",
        "calibration-check",
        "calibration-coverage",
        "score-model-help",
        "eval-matrix-help",
        "manifest-lint-help",
        "tread-cpu-tests",
    ]
    assert receipt["schema"] == "tread-image-rehearsal/1"
    assert all(receipt[key] == value for key, value in spec.items())
    assert receipt["non_model_limit_seconds"] == 1800
    fixture_steps = [step for step in receipt["steps"] if step["name"] != "tread-cpu-tests"]
    assert receipt["total_non_model_seconds"] == sum(step["seconds"] for step in fixture_steps)
    assert receipt["cpu_test_seconds"] == (None if failure else receipt["steps"][-1]["seconds"])
    assert receipt["verdict"] == ("fail" if failure else "pass")
    assert receipt["within_non_model_limit"]
    assert [step["name"] for step in receipt["steps"]] == (names[: names.index(failure) + 1] if failure else names)
    assert [step["argv"] for step in receipt["steps"]] == calls
    assert [step["exit"] for step in receipt["steps"]] == [0] * (len(calls) - 1) + [int(failure is not None)]
    assert all(step["seconds"] >= 0 and step["tail"] for step in receipt["steps"])
    if failure == "bwrap-userns":
        assert "Operation not permitted" in receipt["steps"][-1]["tail"]
        return
    assert calls[3][1:-1] == [
        "-m",
        "tread_quant.selfcheck",
        "--split",
        "dev",
        "--indices",
        "0-4",
        "--salt",
        "oracle-calibration",
        "--backend",
        "bwrap",
        "--jobs",
        "2",
        "--json",
    ]
    assert calls[4][1:-1] == [
        "-m",
        "tread_quant.selfcheck",
        "--split",
        "final",
        "--family",
        "corporate-actions",
        "--family",
        "timestamp-alignment",
        "--family",
        "purged-cross-validation",
        "--indices",
        "0-4",
        "--salt",
        "oracle-calibration",
        "--backend",
        "bwrap",
        "--jobs",
        "2",
        "--json",
    ]
    if not failure:
        assert receipt["total_non_model_seconds"] == 100
        assert receipt["cpu_test_seconds"] == 2040
        assert calls[7] == ["bash", "scripts/tread/score_model.sh", "--help"]
        assert calls[-1][1:4] == ["-m", "pytest", "-x"]
        assert "tests/cpu/tread_quant" in calls[-1]
        assert not any("test_move_kit" in arg for arg in calls[-1])
        assert {
            "--deselect=tests/cpu/tread_quant/test_general_panel.py::"
            "test_manifest_locks_all_rows_and_the_eval_view_does_not_expose_answers",
            "--deselect=tests/cpu/tread_quant/test_integrated_preflight.py::"
            "test_modal_stages_importable_checkout_at_the_requested_commit",
        } <= set(calls[-1])


@pytest.mark.parametrize("conflict,digest", [(False, None), (True, DIGEST)])
def test_execute_preserves_the_receipt_without_staging_sealed_blobs(
    checkout, pricing, monkeypatch, capsys, conflict, digest
):
    _, commit, out = checkout
    submitted = []
    cache = out.parent / "hub"
    bf16 = "unsloth/gpt-oss-20b-BF16"
    revisions = {**rehearsal.BASE_REVISIONS, bf16: "d" * 40}
    for model, revision in revisions.items():
        model_dir = cache / f"models--{model.replace('/', '--')}"
        snapshot = model_dir / "snapshots" / revision
        snapshot.mkdir(parents=True)
        for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json"):
            (snapshot / name).write_text("{}")
        (snapshot / "model.safetensors").touch()
        if model == bf16:
            (model_dir / "refs").mkdir()
            (model_dir / "refs/main").write_text(revision)

    def add_local_dir(local_path, *, remote_path):
        stage = local_path / "checkout"
        remote = "halo"
        assert _git(stage, "rev-parse", "HEAD") == commit
        assert _git(stage, "status", "--porcelain") == ""
        assert _git(stage, "show", f"{remote}/competition:competition/submission.yaml") == "schema: 1"
        assert not (stage / LOCKED).exists()
        result = subprocess.run(["git", "-C", str(stage), "show", f"HEAD:{LOCKED}"], capture_output=True)
        assert result.returncode != 0 and not result.stdout
        staged_cache = local_path / "hub"
        assert (staged_cache / "models--unsloth--gpt-oss-20b-BF16/refs/main").read_text() == "d" * 40
        assert not list(staged_cache.rglob("*.safetensors"))
        return image

    def remote(spec):
        assert spec["tokenizer_revisions"] == revisions
        submitted.append(spec)
        if conflict:
            out.write_text("a competing writer's file")
        return {**spec, "schema": "tread-image-rehearsal/1", "verdict": "fail"}

    def function(**kwargs):
        assert kwargs["gpu"] is None and kwargs["retries"] == 0 and kwargs["block_network"]
        assert kwargs["cpu"] == (8, 8) and kwargs["memory"] == (16384, 16384)
        assert kwargs["timeout"] == 5400
        return lambda fn: SimpleNamespace(remote=remote)

    image = SimpleNamespace(add_local_dir=add_local_dir)
    image.entrypoint = image.env = lambda *args, **kwargs: image

    @contextmanager
    def run_app():
        image.object_id = "im-fixture"
        try:
            yield
        finally:
            del image.object_id

    def from_registry(reference):
        tag = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
        assert reference == (f"{tag}@{digest}" if digest else tag)
        return image

    api = SimpleNamespace(
        App=lambda name: SimpleNamespace(function=function, run=run_app),
        Image=SimpleNamespace(from_registry=from_registry),
        enable_output=nullcontext,
    )
    monkeypatch.setitem(sys.modules, "modal", api)
    args = [
        "--commit",
        commit,
        "--out",
        str(out),
        "--hub-cache",
        str(cache),
        "--workspace",
        WORKSPACE,
        "--execute",
        "--max-usd",
        "2.0192",
        "--pricing",
        pricing,
    ]
    if digest is not None:
        args += ["--image-digest", digest]
    if conflict:
        with pytest.raises(SystemExit) as exc:
            rehearsal.main(args)
        assert exc.value.code == 2
        assert out.read_text() == "a competing writer's file"
    else:
        assert rehearsal.main(args) == 1
    stdout = json.loads(capsys.readouterr().out)
    assert stdout["schema"] == "tread-image-rehearsal/1"
    assert stdout["verdict"] == "fail"
    assert stdout["commit"] == commit
    assert stdout["workspace"] == WORKSPACE
    assert stdout["modal_image_id"] == "im-fixture"
    assert stdout["image_pin"] == ("digest" if digest else "tag-only")
    if not conflict:
        assert json.loads(out.read_text()) == stdout
        with pytest.raises(SystemExit) as exc:
            rehearsal.main(args)
        assert exc.value.code == 2
    assert len(submitted) == 1


def test_check_scope_expands_and_balances_tracked_cpu_files(checkout, tmp_path):
    repo, _, _ = checkout
    area = "area"
    test_root = repo / "tests/cpu" / area
    for name in (
        "test_a.py",
        "sub/test_b.py",
        "test_c.py",
        "conftest.py",
    ):
        path = test_root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    _git(repo, "add", "tests")
    (test_root / "test_untracked.py").touch()
    scope = tmp_path / "scope"
    scope.write_text(f"tests/cpu/{area}\ntests/cpu/{area}/test_a.py\n")

    assert rehearsal._split_check_scope(repo, scope, 2) == [
        [f"tests/cpu/{area}/sub/test_b.py", f"tests/cpu/{area}/test_c.py"],
        [f"tests/cpu/{area}/test_a.py"],
    ]
    with pytest.raises(ValueError, match="--shards"):
        rehearsal._split_check_scope(repo, scope, 4)


def test_check_shard_deselects_locked_panel_and_reports_exact_test_ids(tmp_path):
    test_path = "tests/cpu/tread_quant/test_general_panel.py"
    (tmp_path / test_path).parent.mkdir(parents=True)
    (tmp_path / test_path).write_text(
        "import pytest\npytestmark = pytest.mark.cpu\n"
        "def test_manifest_locks_all_rows_and_the_eval_view_does_not_expose_answers():\n    raise AssertionError\n"
        "def test_pass():\n    pass\n"
        '@pytest.mark.parametrize("value", ["bad.value"])\n'
        'def test_fail(value):\n    assert value == "good"\n'
    )
    spec = {"check_shards": [[KNOWN_FAILURE.split("::")[0]], [test_path]], "timeout_seconds": 90}

    result = rehearsal._run_check_shard(spec, 1, root=tmp_path, hub=tmp_path / "hub")

    assert result["exit"] == 1
    assert result["counts"] == {"passed": 1, "failed": 1, "errors": 0, "skipped": 0}
    assert result["failing_test_ids"] == [f"{test_path}::test_fail[bad.value]"]


@pytest.mark.parametrize(
    "guard_exit,shard_exit,failures,errors,expected",
    [
        (0, 0, [], [], "pass"),
        (0, 1, [KNOWN_FAILURE], [], "pass"),
        (0, 1, [KNOWN_FAILURE + "_regression"], [], "fail"),
        (0, 1, [], [KNOWN_FAILURE], "fail"),
        (0, 1, [], [], "fail"),
        (0, 124, [KNOWN_FAILURE], [], "fail"),
        (0, None, [], [], "fail"),
        (1, 0, [], [], "fail"),
    ],
)
def test_checks_verdict_requires_clean_guards_and_completed_allowlisted_shards(
    guard_exit, shard_exit, failures, errors, expected
):
    spec = {"check_shards": [[KNOWN_FAILURE.split("::")[0]]]}
    one_shard = {
        "exit": shard_exit,
        "counts": {"passed": 1, "failed": len(failures), "errors": len(errors)},
        "failing_test_ids": failures,
        "error_test_ids": errors,
        "passed_known_environment_failures": [KNOWN_FAILURE] if shard_exit == 0 else [],
        "steps": [
            {"name": n, "exit": guard_exit if n == "ruff-check" else 0}
            for n in ("ruff-check", "ruff-format", "harmony-import")
        ],
    }
    result = RuntimeError("container exited") if shard_exit is None else one_shard

    receipt = rehearsal._checks_receipt(spec, [result])

    assert receipt["verdict"] == expected
    if shard_exit is not None:
        assert (
            receipt["shards"][0]["passed_known_environment_failures"] == one_shard["passed_known_environment_failures"]
        )


def test_check_admission_reserves_each_nonpreemptible_shard(checkout, tmp_path, capsys):
    repo, _, out = checkout
    area = "area"
    test_root = repo / "tests/cpu" / area
    test_root.mkdir(parents=True)
    for name in ("test_a.py", "test_b.py"):
        (test_root / name).touch()
    _git(repo, "add", "tests")
    _git(repo, "commit", "--quiet", "-m", "Add test scope")
    scope = tmp_path / "scope"
    scope.write_text(f"tests/cpu/{area}\n")
    args = [
        "--check-scope",
        str(scope),
        "--shards",
        "2",
        "--commit",
        _git(repo, "rev-parse", "HEAD"),
        "--out",
        str(out),
        "--workspace",
        WORKSPACE,
    ]

    with pytest.raises(SystemExit) as exc:
        rehearsal.main([*args, "--execute", "--max-usd", "2"])
    assert exc.value.code == 2
    assert "--pricing" in capsys.readouterr().err

    price = _pricing(tmp_path, "modal-image-checks", "0.6678", 1, "0.01")
    with pytest.raises(SystemExit) as exc:
        rehearsal.main([*args, "--max-usd", "1", "--pricing", price])
    assert exc.value.code == 2
    assert "exceeds --max-usd" in capsys.readouterr().err

    assert rehearsal.main([*args, "--max-usd", "1.5", "--pricing", price]) == 0
    spec = json.loads(capsys.readouterr().out)
    assert Decimal(spec["compute_timeout_usd"]) == Decimal("1.2243")
    assert Decimal(spec["spend_admission"]["reserved_usd"]) == Decimal("1.269562")
    assert not out.exists()


def test_preemptible_checks_bill_the_list_rate(checkout, tmp_path, capsys):
    repo, _, out = checkout
    area = "area"
    test_root = repo / "tests/cpu" / area
    test_root.mkdir(parents=True)
    for name in ("test_a.py", "test_b.py"):
        (test_root / name).touch()
    _git(repo, "add", "tests")
    _git(repo, "commit", "--quiet", "-m", "Add test scope")
    scope = tmp_path / "scope"
    scope.write_text(f"tests/cpu/{area}\n")
    price = _pricing(tmp_path, "modal-image-checks", "0.2226", 1, "0.01")
    args = ["--check-scope", str(scope), "--shards", "2", "--commit", _git(repo, "rev-parse", "HEAD")]
    args += ["--out", str(out), "--workspace", WORKSPACE, "--max-usd", "1", "--pricing", price, "--preemptible"]
    assert rehearsal.main(args) == 0
    spec = json.loads(capsys.readouterr().out)
    assert spec["nonpreemptible"] is False
    assert Decimal(spec["compute_timeout_usd"]) == Decimal("0.4081")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
