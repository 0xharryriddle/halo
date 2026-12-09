"""Run keyless CPU calibration or repository checks in the versioned public Halo image."""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from decimal import Decimal
from pathlib import Path

from scripts.tread.eval_matrix import BASE_REVISIONS, ROOT, require_commit
from scripts.tread.launch_spend import (
    SECONDS_PER_HOUR,
    Allocation,
    add_spend_args,
    require_account,
    require_launch_spend,
    require_max_usd,
)
from scripts.tread.modal_app import HALO_IMAGE, get_checkout_pin, stage_checkout
from tread_quant.gate_policy import file_sha256
from tread_quant.oracle_provenance import oracle_digest
from tread_quant.runner import kill_group

SCHEMA = "tread-image-rehearsal/1"
CHECK_SCHEMA = "tread-image-checks/1"
REMOTE = Path("/tread-image-rehearsal")
PLAN = "tread_quant/configs/calibration-plan.json"
PLAN_FREEZE = "f6c3c0d7"
LOCKED_PANEL = "tread_quant/general/data/locked*.jsonl"
FIXTURE_TESTS = "tests/cpu/tread_quant"
LOCKED_PANEL_TEST = (
    f"{FIXTURE_TESTS}/test_general_panel.py::test_manifest_locks_all_rows_and_the_eval_view_does_not_expose_answers"
)
DESELECT = (
    LOCKED_PANEL_TEST,
    f"{FIXTURE_TESTS}/test_integrated_preflight.py::test_modal_stages_importable_checkout_at_the_requested_commit",
)
SERVING_PARITY = "tests/cpu/tread_quant/test_serving_parity.py"
KNOWN_FAILURE_BASE = "3a2f14edf675a35eb8330a781918df6909521524"
KNOWN_ENVIRONMENT_FAILURES = frozenset(
    f"tests/cpu/environments/test_{file}.py::{test}"
    for file, tests in (
        (
            "reasoning_key_render",
            (
                "test_matrix_covers_the_reasoning_roster",
                "test_template_alone_loses_a_single_key_emission_on_most_of_the_roster",
            ),
        ),
        (
            "sandbox_multilang",
            (
                "test_cpp_memory_cap_applies_to_binary",
                "test_bubblewrap_probe_fails_fast_when_cannot_sandbox",
                "test_bubblewrap_reaps_the_init_bwrap_leaves_and_reads_its_signal_status",
                "test_a_group_that_outlives_its_wait_is_reaped_at_a_later_run",
                "test_bubblewrap_probe_names_a_bind_path_its_root_cannot_reach",
                "test_bubblewrap_probe_names_the_clean_proc_remedy",
                "test_bubblewrap_refuses_a_host_that_cannot_map_the_jail_root[newuidmap]",
                "test_bubblewrap_refuses_a_host_that_cannot_map_the_jail_root[subuid]",
            ),
        ),
        ("sandbox_modal", ("test_concurrent_runs_are_capped_at_max_concurrency",)),
    )
    for test in tests
)
CPU_CORES = 8
MEMORY_GIB = 16
TIMEOUT = 90 * 60
# Check shards run single-threaded pytest: a small preemptible container with room for the Halo CPU suites.
CHECK_CORES = 2
CHECK_MEMORY_GIB = 16
CHECK_TIMEOUT = 3300
STARTUP_TIMEOUT = 120
SCALEDOWN_WINDOW = 2
JUDGE_LIMIT = 30 * 60
CPU_RATE = Decimal("0.0473")
MEMORY_RATE = Decimal("0.008")
ASSUMED_ATTEMPTS = 2
NONPREEMPTIBLE_MULTIPLIER = 3
TAIL_BYTES = 8192
TOKENIZER_REQUIRED = ("config.json", "tokenizer_config.json", "tokenizer.json", "generation_config.json")
TOKENIZER_OPTIONAL = ("chat_template.jinja", "special_tokens_map.json", "vocab.json", "merges.txt")
CALIBRATION_ARTIFACTS = ("admission-dev.jsonl", "admission-protected.jsonl", "receipt.json", "coverage.json")

_ENVIRONMENT_REPORT = """\
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from tread_quant.gate_policy import file_sha256
from tread_quant.oracle_provenance import oracle_digest

print("python", sys.version)
for package in ("torch", "transformers", "accelerate", "datasets", "huggingface-hub", "numpy", "scipy", "pyyaml", "pytest"):
    try:
        print(package, version(package))
    except PackageNotFoundError:
        print(package, "not installed")
plan, oracle = file_sha256(Path(sys.argv[1])), oracle_digest()
print("plan_sha256", plan)
print("oracle_sha256", oracle)
if [plan, oracle] != sys.argv[2:4]:
    sys.exit("staged calibration plan or oracle differs from the frozen inputs")
head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
if head != sys.argv[4] or subprocess.check_output(["git", "status", "--porcelain"]):
    sys.exit("staged Git checkout does not match the clean pin")
"""

_PYTEST_REPORT = """\
import json
import sys
from pathlib import Path

import pytest

class Report:
    def pytest_terminal_summary(self, terminalreporter):
        stats = terminalreporter.stats
        ids = {kind: sorted({report.nodeid for report in stats.get(kind, ())}) for kind in ("passed", "failed", "error")}
        ids["skipped"] = {
            report.nodeid: str(report.longrepr[-1]) if isinstance(report.longrepr, tuple) else str(report.longrepr)
            for report in stats.get("skipped", ())
        }
        Path(sys.argv[1]).write_text(json.dumps(ids), encoding="utf-8")

sys.exit(pytest.main(sys.argv[2:], plugins=[Report()]))
"""


def _spec(
    commit: str,
    architecture: str,
    plan: Path,
    digest: str | None,
    shards: list[list[str]] | None,
    preemptible: bool = False,
) -> dict:
    image = HALO_IMAGE.format(architecture=architecture)
    checks = shards is not None
    timeout = CHECK_TIMEOUT if checks else TIMEOUT
    attempts = 1 if checks else ASSUMED_ATTEMPTS
    multiplier = NONPREEMPTIBLE_MULTIPLIER if checks and not preemptible else 1
    cores, memory = (CHECK_CORES, CHECK_MEMORY_GIB) if checks else (CPU_CORES, MEMORY_GIB)
    hourly = (cores * CPU_RATE + memory * MEMORY_RATE) * multiplier
    compute = hourly * (len(shards) if checks else 1) * attempts * timeout / SECONDS_PER_HOUR
    return {
        "commit": commit,
        "image": f"{image}@{digest}" if digest else image,
        "image_pin": "digest" if digest else "tag-only",
        "plan_sha256": file_sha256(plan),
        "oracle_sha256": json.loads(plan.read_bytes())["oracle_sha256"],
        "cpu_cores": cores,
        "memory_mib": memory * 1024,
        "timeout_seconds": timeout,
        "startup_timeout_seconds": STARTUP_TIMEOUT,
        "non_model_limit_seconds": JUDGE_LIMIT,
        "pricing": {
            "source": "modal billing rates (2026-12-05)",
            "cpu_usd_per_core_hour": str(CPU_RATE),
            "memory_usd_per_gib_hour": str(MEMORY_RATE),
            "assumed_attempts": attempts,
            "nonpreemptible_multiplier": multiplier,
        },
        "compute_timeout_usd": str(compute),
        **(
            {"check_shards": shards, "deselected_test_ids": [LOCKED_PANEL_TEST], "nonpreemptible": not preemptible}
            if checks
            else {}
        ),
    }


def _split_check_scope(root: Path, scope: Path, count: int) -> list[list[str]]:
    tracked = subprocess.check_output(["git", "ls-files", "-z", "--", "tests/cpu"], cwd=root)
    tests = {name for name in os.fsdecode(tracked).split("\0") if Path(name).match("test_*.py")}
    selected = set()
    for line in scope.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        name = Path(line.strip()).as_posix()
        matches = {test for test in tests if test == name or test.startswith(f"{name}/")}
        if not matches:
            raise ValueError(f"--check-scope entry is not a tracked CPU test or test directory: {line}")
        selected.update(matches)
    files = sorted(selected)
    if not 1 <= count <= len(files):
        raise ValueError(f"--shards must be between 1 and the number of scoped test files ({len(files)})")
    return [files[index::count] for index in range(count)]


def _admit_spend(spec: dict, cap: Decimal, pricing: Path | None, workspace: str) -> dict:
    shards = spec.get("check_shards")
    primary = ("modal", workspace)
    admission = require_launch_spend(
        cap,
        pricing,
        route="modal-image-checks" if shards else "modal-image-rehearsal",
        primary=primary,
        allocations={
            "cpu-containers": Allocation(
                "CPU", len(shards) if shards else 1, spec["timeout_seconds"] + STARTUP_TIMEOUT + SCALEDOWN_WINDOW
            )
        },
        scopes={primary: {"app-overhead"}},
    )
    if Decimal(admission["allocations_usd"]["cpu-containers"]) < Decimal(spec["compute_timeout_usd"]):
        raise ValueError("--pricing does not cover the configured CPU and memory allocation at published rates")
    return admission


def _stage_git(root: Path, stage: Path, commit: str) -> None:
    # The eval fixtures use HEAD and the cached upstream template. Do not pack historical blobs or local Git config.
    ref = "refs/remotes/halo/competition"
    upstream = subprocess.check_output(["git", "rev-parse", "--verify", ref], cwd=root, text=True).strip()
    template = subprocess.check_output(["git", "show", f"{upstream}:competition/submission.yaml"], cwd=root)
    subprocess.run(["git", "init", "-q", "--template="], cwd=stage, check=True)
    with tempfile.TemporaryFile() as pack:
        subprocess.run(
            ["git", "pack-objects", "--stdout", "--revs", "--filter=blob:none"],
            cwd=root,
            input=f"{commit}\n{upstream}\n".encode("ascii"),
            stdout=pack,
            check=True,
        )
        pack.seek(0)
        subprocess.run(["git", "index-pack", "--stdin"], cwd=stage, stdin=pack, stdout=subprocess.DEVNULL, check=True)
    commands = (
        ["update-ref", ref, upstream],
        ["update-ref", "--no-deref", "HEAD", commit],
        ["config", "core.fileMode", "false"],
        ["read-tree", commit],
    )
    for args in commands:
        subprocess.run(["git", *args], cwd=stage, check=True)
    subprocess.run(
        ["git", "hash-object", "-w", "--stdin"], cwd=stage, input=template, stdout=subprocess.DEVNULL, check=True
    )
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=stage).split(b"\0")
    omitted = b"".join(name + b"\0" for name in tracked if name and not (stage / os.fsdecode(name)).exists())
    if omitted:
        subprocess.run(
            ["git", "update-index", "--skip-worktree", "-z", "--stdin"], cwd=stage, input=omitted, check=True
        )
    get_checkout_pin(stage, commit)


def _stage_tokenizers(cache: Path, stage: Path) -> dict[str, str]:
    cache = cache.resolve()
    revisions = dict(BASE_REVISIONS)
    # The native Harmony preflight also looks up the public BF16 mirror by its cached main ref.
    bf16 = "unsloth/gpt-oss-20b-BF16"
    bf16_ref = cache / f"models--{bf16.replace('/', '--')}" / "refs/main"
    if bf16_ref.resolve() != bf16_ref or not bf16_ref.is_file():
        raise ValueError(f"--hub-cache needs the cached public tokenizer for {bf16}")
    revisions[bf16] = require_commit(bf16_ref.read_text().strip())
    for model, revision in revisions.items():
        model_dir = f"models--{model.replace('/', '--')}"
        snapshot = Path(model_dir) / "snapshots" / revision
        dest = stage / snapshot
        dest.mkdir(parents=True)
        for name in (*TOKENIZER_REQUIRED, *TOKENIZER_OPTIONAL):
            source = cache / snapshot / name
            if source.is_file() and source.resolve().is_relative_to(cache / model_dir):
                shutil.copyfile(source, dest / name)
            elif name in TOKENIZER_REQUIRED:
                raise ValueError(f"--hub-cache needs {model}@{revision} file {name}")
        ref = stage / model_dir / "refs/main"
        ref.parent.mkdir()
        ref.write_text(revision, encoding="ascii")
    return revisions


def _run_step(argv: list[str], *, root: Path, env: dict[str, str], timeout: float) -> tuple[int, str]:
    with tempfile.TemporaryFile() as log:
        try:
            with subprocess.Popen(
                argv,
                cwd=root,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            ) as process:
                try:
                    exit_code = process.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    kill_group(process)
                    process.wait()
                    exit_code = 124
                    log.write(b"\nstep exceeded the rehearsal time budget\n")
                    log.flush()
                finally:
                    kill_group(process)
        except OSError as exc:
            return 127, str(exc)
        log.seek(max(0, log.tell() - TAIL_BYTES))
        return exit_code, log.read().decode(errors="replace")


def _commands(spec: dict, scratch: Path, py: str) -> tuple[tuple[str, list[str]], ...]:
    dev, protected, calibration, coverage = (str(scratch / name) for name in CALIBRATION_ARTIFACTS)
    selfcheck = [py, "-m", "tread_quant.selfcheck"]
    controls = ["--indices", "0-4", "--salt", "oracle-calibration", "--backend", "bwrap", "--jobs", "2", "--json"]
    return (
        (
            "environment",
            [py, "-c", _ENVIRONMENT_REPORT, PLAN, spec["plan_sha256"], spec["oracle_sha256"], spec["commit"]],
        ),
        ("bwrap-version", ["bwrap", "--version"]),
        ("bwrap-userns", ["bwrap", "--unshare-all", "--unshare-user", "--ro-bind", "/", "/", "--", "/usr/bin/true"]),
        ("calibration-dev", [*selfcheck, "--split", "dev", *controls, dev]),
        (
            "calibration-protected",
            [
                *selfcheck,
                "--split",
                "final",
                "--family",
                "corporate-actions",
                "--family",
                "timestamp-alignment",
                "--family",
                "purged-cross-validation",
                *controls,
                protected,
            ],
        ),
        (
            "calibration-check",
            [py, "-m", "tread_quant.calibration", "check", "--admissions", dev, protected, "--out", calibration],
        ),
        ("calibration-coverage", [py, "-m", "tread_quant.coverage", "--out", coverage]),
        ("score-model-help", ["bash", "scripts/tread/score_model.sh", "--help"]),
        ("eval-matrix-help", [py, "-m", "scripts.tread.eval_matrix", "--help"]),
        ("manifest-lint-help", [py, "-m", "scripts.tread.manifest_lint", "--help"]),
        (
            "tread-cpu-tests",
            [
                py,
                "-m",
                "pytest",
                "-x",
                "-p",
                "no:cacheprovider",
                FIXTURE_TESTS,
                *(f"--deselect={node}" for node in DESELECT),
            ],
        ),
    )


def _run_env(root: Path, hub: Path, scratch: str) -> dict[str, str]:
    return {
        **{key: os.environ[key] for key in ("PATH", "LD_LIBRARY_PATH", "LANG", "LC_ALL", "TZ") if key in os.environ},
        "CUDA_VISIBLE_DEVICES": "",
        "GIT_NO_LAZY_FETCH": "1",
        "GIT_OPTIONAL_LOCKS": "0",
        "HF_HUB_CACHE": str(hub),
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": str(root),
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HOME": scratch,
        "TMPDIR": scratch,
        "HALO_SCRATCH": scratch,
        "RUFF_CACHE_DIR": str(Path(scratch) / "ruff-cache"),
        "TOKENIZERS_PARALLELISM": "false",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }


def _run_timed_step(name: str, argv: list[str], root: Path, env: dict[str, str], deadline: float) -> dict:
    started = time.monotonic()
    if (remaining := deadline - started) > 0:
        exit_code, tail = _run_step(argv, root=root, env=env, timeout=remaining)
    else:
        exit_code, tail = 124, "time budget exhausted before step"
    elapsed = time.monotonic() - started
    print(f"{name}: exit {exit_code} in {elapsed:.2f}s", flush=True)
    return {"name": name, "argv": argv, "exit": exit_code, "seconds": elapsed, "tail": tail}


def _check_commands(py: str) -> dict[str, list[str]]:
    return {
        "ruff-check": ["ruff", "check", "--output-format=github", "."],
        "ruff-format": ["ruff", "format", "--check", "."],
        "harmony-import": [py, "-c", "import openai_harmony; print('openai_harmony', openai_harmony.__file__)"],
    }


def _run_check_shard(spec: dict, index: int, *, root: Path, hub: Path) -> dict:
    # Leave room to stop the last process and return its result before the container times out.
    deadline = time.monotonic() + spec["timeout_seconds"] - 20
    with tempfile.TemporaryDirectory(prefix="tread-image-checks-") as directory:
        env = _run_env(root, hub, directory)
        steps = (
            [
                _run_timed_step(name, argv, root, env, deadline)
                for name, argv in _check_commands(sys.executable).items()
            ]
            if index == 0
            else []
        )
        report = Path(directory) / "pytest.json"
        argv = [
            sys.executable,
            "-c",
            _PYTEST_REPORT,
            str(report),
            "-m",
            "cpu",
            "-p",
            "no:cacheprovider",
            "-p",
            "anyio.pytest_plugin",
            f"--deselect={LOCKED_PANEL_TEST}",
            *spec["check_shards"][index],
        ]
        shard = _run_timed_step(f"cpu-shard-{index + 1}", argv, root, env, deadline)
        ids = json.loads(report.read_bytes()) if report.is_file() else None
    failed = set(ids["failed"]) if ids else set()
    errors = set(ids["error"]) if ids else set()
    passed = set(ids["passed"]) - failed - errors if ids else set()
    skipped = ids["skipped"] if ids else {}
    parity = {
        **{test: "passed" for test in passed if SERVING_PARITY in test},
        **{test: "failed" for test in failed | errors if SERVING_PARITY in test},
        **{test: f"skipped: {reason}" for test, reason in skipped.items() if SERVING_PARITY in test},
    }
    return {
        **shard,
        "steps": steps,
        "euid": os.geteuid(),
        "counts": (
            {"passed": len(passed), "failed": len(failed), "errors": len(errors), "skipped": len(skipped)}
            if ids
            else None
        ),
        "skipped_tests": skipped,
        "serving_parity_outcomes": parity,
        "failing_test_ids": sorted(failed),
        "error_test_ids": sorted(errors),
        "passed_known_environment_failures": sorted(passed & KNOWN_ENVIRONMENT_FAILURES),
    }


def _checks_receipt(spec: dict, results: list[dict | BaseException]) -> dict:
    steps = []
    shards = []
    for index, result in enumerate(results, 1):
        if isinstance(result, BaseException):
            shards.append({"name": f"cpu-shard-{index}", "exit": None, "counts": None, "remote_error": str(result)})
        else:
            steps.extend(result["steps"])
            shards.append({key: value for key, value in result.items() if key != "steps"})
    guards_ok = [step["name"] for step in steps] == list(_check_commands("python")) and all(
        step["exit"] == 0 for step in steps
    )
    shards_ok = len(shards) == len(spec["check_shards"]) and all(
        shard["counts"] is not None
        and not shard["error_test_ids"]
        and shard["exit"] == int(bool(shard["failing_test_ids"]))
        and KNOWN_ENVIRONMENT_FAILURES.issuperset(shard["failing_test_ids"])
        for shard in shards
    )
    return {
        **spec,
        "schema": CHECK_SCHEMA,
        "steps": steps,
        "shards": shards,
        "known_environment_failure_base": KNOWN_FAILURE_BASE,
        "known_environment_failures": sorted(KNOWN_ENVIRONMENT_FAILURES),
        "verdict": "pass" if guards_ok and shards_ok else "fail",
    }


def run_rehearsal(spec: dict, *, root: Path, hub: Path) -> dict:
    """Execute in the image, retaining all completed calibration evidence in a single receipt."""
    deadline = time.monotonic() + TIMEOUT - 20
    steps = []
    with tempfile.TemporaryDirectory(prefix="tread-image-rehearsal-") as directory:
        scratch = Path(directory) / "calibration"
        scratch.mkdir()
        env = _run_env(root, hub, directory)
        for name, argv in _commands(spec, scratch, sys.executable):
            step = _run_timed_step(name, argv, root, env, deadline)
            steps.append(step)
            if step["exit"] != 0:
                break
        artifacts = {
            name: (scratch / name).read_text(encoding="utf-8")
            for name in CALIBRATION_ARTIFACTS
            if (scratch / name).is_file()
        }
    test_ran = steps[-1]["name"] == "tread-cpu-tests"
    judged_seconds = sum(step["seconds"] for step in (steps[:-1] if test_ran else steps))
    within_limit = judged_seconds <= JUDGE_LIMIT
    return {
        **spec,
        "schema": SCHEMA,
        "steps": steps,
        "calibration_artifacts": artifacts,
        "total_non_model_seconds": judged_seconds,
        "non_model_limit_seconds": JUDGE_LIMIT,
        "within_non_model_limit": within_limit,
        "cpu_test_seconds": steps[-1]["seconds"] if test_ran else None,
        "verdict": "pass" if steps[-1]["exit"] == 0 and within_limit else "fail",
    }


def _submit(spec: dict, hub_cache: Path) -> dict:
    with tempfile.TemporaryDirectory(prefix="tread-rehearsal-") as directory:
        stage = Path(directory)
        checkout = stage / "checkout"
        snapshot = stage_checkout(ROOT, checkout, commit=spec["commit"], dirty=False, exclude=(LOCKED_PANEL,))
        _stage_git(ROOT, checkout, spec["commit"])
        revisions = _stage_tokenizers(hub_cache, stage / "hub")
        spec = {**spec, "checkout_sha256": snapshot, "tokenizer_revisions": revisions}

        import modal  # noqa: PLC0415 - optional SDK; import only after local admission and staging

        shards = spec.get("check_shards")
        app = modal.App("tread-image-checks" if shards else "tread-image-rehearsal")
        image = (
            modal.Image.from_registry(spec["image"])
            .entrypoint([])
            .env({"PYTHONPATH": str(REMOTE / "checkout")})
            .add_local_dir(stage, remote_path=str(REMOTE))
        )

        @app.function(
            image=image,
            cpu=(spec["cpu_cores"],) * 2,
            memory=(spec["memory_mib"],) * 2,
            gpu=None,
            timeout=spec["timeout_seconds"],
            startup_timeout=STARTUP_TIMEOUT,
            retries=0,
            max_containers=len(shards) if shards else 1,
            nonpreemptible=bool(spec.get("nonpreemptible")),
            scaledown_window=SCALEDOWN_WINDOW,
            block_network=True,
            serialized=True,
            include_source=False,
        )
        def execute(job: dict, index: int | None = None) -> dict:
            root, hub = REMOTE / "checkout", REMOTE / "hub"
            if index is not None:
                return _run_check_shard(job, index, root=root, hub=hub)
            return run_rehearsal(job, root=root, hub=hub)

        with modal.enable_output(), app.run():
            job = {**spec, "modal_image_id": image.object_id}
            if shards:
                results = list(execute.starmap(((job, index) for index in range(len(shards))), return_exceptions=True))
                return _checks_receipt(job, results)
            return execute.remote(job)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", required=True, help="Full SHA of the current clean checkout")
    parser.add_argument(
        "--arch", choices=("blackwell", "hopper"), default="blackwell", help="Public Halo image architecture"
    )
    parser.add_argument("--image-digest", help="Known registry digest for the selected tag (sha256:<64 hex digits>)")
    parser.add_argument("--out", type=Path, required=True, help="New local JSON receipt path in an existing directory")
    parser.add_argument(
        "--hub-cache", type=Path, help="Local HF Hub cache of public test tokenizers; required with --execute"
    )
    parser.add_argument(
        "--workspace", help="Approved Modal workspace for current SDK credentials; required with --execute"
    )
    parser.add_argument(
        "--execute", action="store_true", help="Submit a CPU-only Modal job instead of printing its spec"
    )
    parser.add_argument("--check-scope", type=Path, help="Run repository checks and shard the CPU tests listed here")
    parser.add_argument("--shards", type=int, default=8, help="Number of parallel check shards (default: %(default)s)")
    parser.add_argument(
        "--preemptible",
        action="store_true",
        help="Run check shards preemptibly at the list rate (Modal restarts them)",
    )
    add_spend_args(parser)
    args = parser.parse_args(argv)
    try:
        admit = args.execute or args.max_usd is not None or args.pricing is not None
        cap = require_max_usd(args.max_usd) if admit else None
        workspace = require_account(args.workspace, "--workspace") if admit or args.workspace is not None else None
        if args.image_digest is not None and not re.fullmatch(r"sha256:[0-9a-f]{64}", args.image_digest):
            raise ValueError("--image-digest must be sha256: followed by 64 lowercase hex digits")
        if os.path.lexists(args.out) or not args.out.parent.is_dir():
            raise ValueError("--out must not exist and must be in an existing directory")
        if args.out.resolve().is_relative_to(ROOT):
            raise ValueError("--out must be outside the checkout")
        commit, _ = get_checkout_pin(ROOT, args.commit)
        if subprocess.run(["git", "diff", "--quiet", PLAN_FREEZE, commit, "--", PLAN], cwd=ROOT).returncode != 0:
            raise ValueError("cannot verify the committed calibration plan against its freeze")
        shards = _split_check_scope(ROOT, args.check_scope, args.shards) if args.check_scope is not None else None
        spec = _spec(commit, args.arch, ROOT / PLAN, args.image_digest, shards, args.preemptible)
        if workspace is not None:
            spec["workspace"] = workspace
        if spec["oracle_sha256"] != oracle_digest():
            raise ValueError("checkout oracle digest differs from the frozen calibration plan")
        if cap is not None and workspace is not None:
            spec["spend_admission"] = _admit_spend(spec, cap, args.pricing, workspace)
        if args.execute and shards and args.image_digest is None:
            raise ValueError("--image-digest is required when executing repository checks")
        if args.execute and args.hub_cache is None:
            raise ValueError("--hub-cache is required with --execute")
    except (OSError, subprocess.CalledProcessError, ValueError) as exc:
        parser.error(str(exc))
    commands = (
        _check_commands("python") if shards else dict(_commands(spec, Path("$HALO_SCRATCH/calibration"), "python"))
    )
    stream = sys.stderr if args.execute else sys.stdout
    print(json.dumps({**spec, "commands": commands}, indent=2), file=stream, flush=True)
    if not args.execute:
        return 0
    try:
        receipt = _submit(spec, args.hub_cache)
        text = json.dumps(receipt, indent=2, allow_nan=False) + "\n"
        try:
            print(text, end="", flush=True)
        finally:
            with args.out.open("x", encoding="utf-8") as handle:
                handle.write(text)
    except (OSError, subprocess.CalledProcessError, ValueError) as exc:
        parser.error(str(exc))
    return int(receipt["verdict"] != "pass")


if __name__ == "__main__":
    raise SystemExit(main())
