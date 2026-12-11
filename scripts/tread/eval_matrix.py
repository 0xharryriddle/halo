"""Preview with `python -m scripts.tread.eval_matrix --help`; add --execute to run three vLLM arms sequentially.
Use local model directories or --hf-home with pre-cached Hub IDs. Supply the already-installed engine executable
with --vllm-bin if it is in a separate environment. GPT-OSS requires the Halo vLLM image or its verified Python
console script. --allow-download opts in to Hub access (HF_TOKEN optional).
The methodology text is appended to the default system prompt only on the prompted arm. GPU cost is unmeasured.
"""

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from types import EllipsisType
from typing import overload

ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = Path("/workspace")
BUDGET_PREREGISTRATION = ROOT / "tread_quant/configs/budget-preregistration.yaml"
RECEIPT_FILE = "eval-plan.json"
_SNAPSHOT = re.compile(r"(?:^|/)snapshots/([0-9a-f]{40})(?:/|$)")
SERVED_MODEL = "tread-quant-eval"
EVAL_SCRIPT = "scripts/environments/inference/eval_env.py"
EXTRA_BODY_VARIABLE = "HALO_EVAL_EXTRA_BODY"
SEEDS = (0, 1, 2)
FAMILIES = ("gpt-oss", "qwen")
MATRIX_SPLITS = ("dev", "final")
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0"
BASE_REVISIONS = {
    "openai/gpt-oss-20b": "6cee5e81ee83917806bbde320786a8fb61efebee",
    "Qwen/Qwen3-4B-Instruct-2507": "cdbee75f17c01a7cc42f958dc650907174af0554",
}
HARMONY_TEMPLATE = Path("jinja-templates/gpt-oss/gpt-oss-harmony.jinja")
HARMONY_CALL_TOKEN_ID = 200012
HARMONY_DATE = "2026-12-03"
_HARMONY_DATE_EXPRESSION = 'strftime_now("%Y-%m-%d")'
METHODOLOGY_FILE = Path("tread_quant/prompts/methodology.txt")
METHODOLOGY_SHA256 = "0561c5b496991c940b058c0a687693a13941682778e97b29fb1e83b30c7e97c4"
# The text tool parser is served from the pinned checkout, never from the copy baked into the public vLLM image
# (``/opt/gpt_oss_text_tool_parser.py``), so a judge's rerun runs the parser this commit reviewed. Containers that
# do not already hold the checkout (the Modal engine sandbox, the compose server) receive the file at the
# ``HARMONY_TOOL_PLUGIN`` path; a local engine reads it from its own checkout.
HARMONY_TOOL_PLUGIN_RELATIVE = Path("docker/vllm/plugins/gpt_oss_text_tool_parser.py")
HARMONY_TOOL_PLUGIN = WORKSPACE / HARMONY_TOOL_PLUGIN_RELATIVE
HARMONY_REASONING_PLUGIN = Path("/opt/gpt_oss_reasoning_parser.py")
HALO_VLLM_SOURCE_CHECK = Path("/opt/halo/patch_vllm_source.py")
HALO_VLLM_REQUIRED = (
    f"gpt-oss evaluation requires Halo's patched {VLLM_IMAGE} engine and both gpt-oss parser plugins; "
    "stock vLLM ignores the Harmony Jinja template. Use the Halo vLLM image."
)

# Keep the task's matched user text untouched; the environment verifies it against the manifest.
_PROMPTED_EVAL = """\
import hashlib, json, runpy, sys
from pathlib import Path
from tread_quant.halo_env import SYSTEM_PROMPT
prompt, digest, *sys.argv = sys.argv[1:]
text = Path(prompt).read_bytes()
if hashlib.sha256(text).hexdigest() != digest:
    raise SystemExit('The methodology prompt changed after planning')
i = sys.argv.index('--env_kwargs') + 1
settings = json.loads(sys.argv[i])
settings['system_prompt'] = SYSTEM_PROMPT + '\\n\\n' + text.decode('utf-8')
sys.argv[i] = json.dumps(settings)
runpy.run_path(sys.argv[0], run_name='__main__')
"""


def require_commit(commit: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("commit must be a full lowercase 40-character git SHA")
    return commit


def require_run_name(name: str) -> str:
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,39}", name):
        raise ValueError("run name must be 1–40 lowercase letters, digits or hyphens, starting with a letter/digit")
    return name


def build_train_command(script: str, config: str, output: Path, gpus: int, *overrides: str) -> list[str]:
    prefix = (
        ["python"]
        if gpus == 1
        else ["python", "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={gpus}"]
    )
    return [
        *prefix,
        f"scripts/training/{script}",
        config,
        f"--output_dir={output}",
        "--report_to=none",
        "--push_to_hub=false",
        *overrides,
    ]


def require_halo_vllm(executable: str, env: dict[str, str]) -> None:
    """Check the actual vLLM console script's Python installation before it can load a model."""
    launcher = shutil.which(executable, path=env.get("PATH", os.defpath))
    if launcher is None or not all(
        path.is_file()
        for path in (HALO_VLLM_SOURCE_CHECK, ROOT / HARMONY_TOOL_PLUGIN_RELATIVE, HARMONY_REASONING_PLUGIN)
    ):
        raise RuntimeError(HALO_VLLM_REQUIRED)
    try:
        with open(launcher, "rb") as handle:
            shebang = handle.readline(256).decode("ascii")
        if not shebang.startswith("#!"):
            raise ValueError("vLLM executable has no interpreter line")
        interpreter = shlex.split(shebang[2:])
        if interpreter and Path(interpreter[0]).name == "env":
            interpreter = interpreter[1:]
        if len(interpreter) != 1 or not Path(interpreter[0]).name.startswith("python"):
            raise ValueError("use the Halo image's vLLM Python console script directly")
        subprocess.run(
            [*interpreter, str(HALO_VLLM_SOURCE_CHECK), "--verify"],
            env=env,
            capture_output=True,
            check=True,
            timeout=30,
        )
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        raise RuntimeError(HALO_VLLM_REQUIRED) from exc


def get_serving_window(path: Path = BUDGET_PREREGISTRATION) -> int:
    """The frozen ``serving_window``, read without a YAML parser: the judged command runs on a stdlib-only host."""
    found = re.findall(r"^\s+serving_window:\s*(\d+)\s*$", path.read_text(), re.MULTILINE)
    if len(found) != 1:
        raise ValueError(f"{path}: expected exactly one serving_window entry, found {len(found)}")
    return int(found[0])


def harmony_template_for_date(template: str, date: str) -> str:
    if template.count(_HARMONY_DATE_EXPRESSION) != 1:
        raise ValueError("Harmony template no longer exposes a single conversation date")
    return template.replace(_HARMONY_DATE_EXPRESSION, json.dumps(date))


def build_vllm_command(
    model: str,
    family: str,
    *,
    port: int,
    host: str,
    tp: int = 1,
    root: Path = ROOT,
    served_name: str = SERVED_MODEL,
    plugin: Path | None = None,
) -> list[str]:
    """``plugin`` is where the serving process finds the text tool parser; default, the checkout at ``root``."""
    if family not in FAMILIES:
        raise ValueError(f"unknown model family: {family}")
    template = None
    if family == "gpt-oss":
        template = harmony_template_for_date((root / HARMONY_TEMPLATE).read_text(encoding="utf-8"), HARMONY_DATE)
    return [
        "vllm",
        "serve",
        model,
        *(["--revision", BASE_REVISIONS[model]] if model in BASE_REVISIONS else []),
        "--served-model-name",
        served_name,
        "--host",
        host,
        "--port",
        str(port),
        "--tensor-parallel-size",
        str(tp),
        "--max-model-len",
        str(get_serving_window()),
        "--dtype",
        "bfloat16",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "gpt_oss_text" if family == "gpt-oss" else "hermes",
        *(
            [
                "--chat-template",
                template,
                "--tool-parser-plugin",
                str(plugin or root / HARMONY_TOOL_PLUGIN_RELATIVE),
                "--reasoning-parser-plugin",
                str(HARMONY_REASONING_PLUGIN),
                "--reasoning-parser",
                "openai_gptoss",
                "--moe-backend",
                "triton",
            ]
            if template is not None
            else ["--generation-config", "vllm"]
        ),
    ]


def build_eval_contract(family: str) -> dict:
    if family not in FAMILIES:
        raise ValueError(f"unknown model family: {family}")
    if family == "gpt-oss":
        return {
            "rollout_temperature": 1.0,
            "rollout_top_p": 1.0,
            "rollout_top_k": -1,
            "rollout_min_p": 0.0,
            "rollout_repetition_penalty": 1.0,
            "rollout_max_tokens": 2560,
            "rollout_max_episode_tokens": 9216,
        }
    return {
        "rollout_temperature": 0.7,
        "rollout_top_p": 0.8,
        "rollout_top_k": 20,
        "rollout_min_p": 0.0,
        "rollout_repetition_penalty": 1.0,
        "rollout_thinking": False,
        "rollout_max_tokens": 2048,
        "rollout_max_episode_tokens": 6912,
    }


def eval_env_kwargs(family: str, manifest: Path, sandbox: str) -> dict:
    kwargs = {"manifest": str(manifest), "sandbox_backend": sandbox, "max_tool_calls_per_turn": 1}
    if sandbox == "modal":
        kwargs["grader_backend"] = "sandbox"
    if family == "gpt-oss":
        kwargs.update(reasoning_effort="medium", carry_reasoning="current_turn")
    return kwargs


def eval_extra_body(family: str) -> str:
    """No ``seed`` here: ``--seed`` derives one per row, sample and request (Halo #335). A seed in the body went out on
    every request of the run, so every item drew the same sampling noise (D-112)."""
    extra_body: dict[str, list[int]] = {}
    if family == "gpt-oss":
        # The evaluator can run without model files (e.g. in a separate CPU image).
        extra_body["stop_token_ids"] = [HARMONY_CALL_TOKEN_ID]
    return json.dumps(extra_body)


def build_eval_run(
    *,
    dataset: Path,
    manifest: Path,
    output: Path,
    split: str,
    seed: int,
    base_url: str,
    contract: Path,
    family: str,
    sandbox: str,
    max_workers: int,
    prompt: Path | None = None,
    prompt_sha256: str | None = None,
    interpreter: str = "python",
    keep_reasoning: bool = False,
    model: str = SERVED_MODEL,
) -> dict:
    if split not in ("dev", "final", "fresh", "train") or max_workers < 1 or sandbox not in ("bubblewrap", "modal"):
        raise ValueError(
            "use split dev/final/fresh/train, positive worker count and a confined bubblewrap or modal sandbox"
        )
    prefix = "fresh-" if split == "fresh" else ""
    trajectory = output / f"{prefix}seed-{seed}.jsonl"
    kwargs = eval_env_kwargs(family, manifest, sandbox)
    argv = [interpreter]
    if prompt is not None:
        if prompt_sha256 is None:
            raise ValueError("a methodology prompt must have a SHA-256 digest")
        argv.extend(["-c", _PROMPTED_EVAL, str(prompt), prompt_sha256])
    argv.extend(
        [
            EVAL_SCRIPT,
            "--env_type",
            "tread_quant",
            "--dataset",
            str(dataset),
            "--split",
            split,
            "--id_field",
            "item_id",
            "--context_fields",
            "item_id",
            "--env_kwargs",
            json.dumps(kwargs),
            "--model",
            model,
            "--base_url",
            base_url,
            "--max_turns",
            "8",
            "--num_examples",
            "0",
            "--num_samples",
            "1",
            "--seed",
            str(seed),
            "--max_workers",
            str(max_workers),
            "--training_config",
            str(contract),
            "--save_trajectories",
            str(trajectory),
            "--output_path",
            str(trajectory.with_suffix(".results.json")),
        ]
    )
    if keep_reasoning:
        argv.append("--keep_reasoning")
    return {
        "seed": seed,
        "trajectory": str(trajectory),
        "argv": argv,
        "env": {EXTRA_BODY_VARIABLE: eval_extra_body(family)},
    }


def build_matrix(
    *,
    base_model: str,
    trained_model: str,
    family: str,
    dataset: Path,
    manifest: Path,
    output: Path,
    split: str,
    prompt: Path | None = None,
    allow_prompt_override: bool = False,
    port: int = 8000,
    max_workers: int = 4,
    tp: int = 1,
    keep_reasoning: bool = False,
    allow_download: bool = False,
    root: Path = ROOT,
    hf_home: Path | None = None,
    vllm_bin: str = "vllm",
) -> dict:
    if split not in MATRIX_SPLITS:
        raise ValueError("matrix split must be dev or final")
    root = root.resolve()
    output = output.resolve()
    cache = hf_home.resolve() if hf_home else output / "hf"
    if output.is_relative_to(root) or cache.is_relative_to(root):
        raise ValueError("output and HF cache must be outside the repository")
    if not (1 <= port <= 65535) or tp < 1:
        raise ValueError("port must be in 1..65535 and TP must be positive")
    dataset, manifest = (path.resolve(strict=True) for path in (dataset, manifest))
    prompt = (prompt if prompt is not None else root / METHODOLOGY_FILE).resolve(strict=True)
    text = prompt.read_bytes()
    if not text.decode("utf-8").strip():
        raise ValueError("the methodology prompt must not be empty")
    digest = hashlib.sha256(text).hexdigest()
    if digest != METHODOLOGY_SHA256 and not allow_prompt_override:
        raise ValueError(
            "methodology prompt differs from the frozen SHA-256; use --allow-prompt-override for exploration"
        )
    methodology = {"path": str(prompt), "pinned_sha256": METHODOLOGY_SHA256, "placement": "append_to_system_prompt"}
    if digest == METHODOLOGY_SHA256:
        methodology.update(
            source="frozen_default",
            provenance="authored from the product methodology before measurement; no measured selection",
        )
    else:
        methodology.update(source="explicit_override", provenance="operator-supplied; not the frozen comparison")
    base_model, trained_model = (
        str(path.resolve()) if (path := Path(model).expanduser()).is_dir() else model
        for model in (base_model, trained_model)
    )
    arms = [
        {"name": name, "model": model, "prompt_sha256": d}
        for name, model, d in (
            ("raw-base", base_model, None),
            ("prompted-base", base_model, digest),
            ("trained", trained_model, None),
        )
    ]
    env = {
        "HF_HOME": str(cache),
        "HF_HUB_CACHE": str(cache / "hub"),
        "HF_DATASETS_CACHE": str(cache / "datasets"),
        "XDG_CACHE_HOME": str(cache / "xdg"),
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1" if not allow_download else "0",
        "VLLM_SERVER_DEV_MODE": "0",
        "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0",
        "TMPDIR": str(output / "tmp"),
        "HALO_DATA_ROOT": str(output),
        "HF_HUB_OFFLINE": "0" if allow_download else "1",
        "HF_DATASETS_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "0" if allow_download else "1",
        "PYTHONPATH": os.pathsep.join(filter(None, (str(root), os.environ.get("PYTHONPATH")))),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    endpoint = f"http://127.0.0.1:{port}"
    cfg = output / "eval-contract.yaml"
    servers = []
    for arm in arms:
        name, prompted = arm["name"], arm["prompt_sha256"] is not None
        argv = build_vllm_command(arm["model"], family, port=port, host="127.0.0.1", tp=tp, root=root)
        argv[0] = str(Path(vllm_bin).resolve()) if "/" in vllm_bin else vllm_bin
        servers.append(
            {
                "name": name,
                "argv": argv,
                "runs": [
                    build_eval_run(
                        dataset=dataset,
                        manifest=manifest,
                        output=output / name,
                        split=split,
                        seed=seed,
                        base_url=endpoint + "/v1",
                        contract=cfg,
                        family=family,
                        sandbox="bubblewrap",
                        max_workers=max_workers,
                        prompt=prompt if prompted else None,
                        prompt_sha256=arm["prompt_sha256"],
                        interpreter=sys.executable,
                        keep_reasoning=keep_reasoning,
                    )
                    for seed in SEEDS
                ],
            }
        )
    return {
        "arms": arms,
        "methodology": methodology,
        "family": family,
        "servers": servers,
        "split": split,
        "dataset": str(dataset),
        "seeds": list(SEEDS),
        "endpoint": endpoint,
        "output": str(output),
        "manifest": str(manifest),
        "contract_file": str(cfg),
        "contract": build_eval_contract(family),
        "env": env,
    }


@overload
def option(argv: list[str], name: str) -> str: ...


@overload
def option(argv: list[str], name: str, default: None) -> str | None: ...


def option(argv: list[str], name: str, default: None | EllipsisType = ...) -> str | None:
    if name in argv:
        return argv[argv.index(name) + 1]
    if default is None:
        return None
    raise ValueError(f"missing required eval option {name}")


def schema_sha256(tools: list[dict]) -> str:
    # Ordering affects the rendered prompt, including the order of a function's arguments.
    return hashlib.sha256(json.dumps(tools, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def checkout_receipt(root: Path) -> dict:
    return {
        "schema": "tread-eval-run/1",
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
        "checkout_dirty": bool(
            subprocess.check_output(["git", "--no-optional-locks", "status", "--porcelain"], cwd=root)
        ),
    }


def build_arm_receipt(
    argv: list[str], runs: list[dict], contract: dict, *, image: str | None, harmony_date: str
) -> dict:
    run = runs[0]["argv"]
    env = json.loads(option(run, "--env_kwargs"))
    overlays = [json.loads(entry["env"][EXTRA_BODY_VARIABLE]) for entry in runs]
    template = option(argv, "--chat-template", None)
    return {
        "model": {"id_or_path": argv[2], "revision": option(argv, "--revision", None)},
        "engine": {"name": "vllm", "image": image, "version": None},
        "dtype": option(argv, "--dtype"),
        "chat_template": {
            "source": "Halo Harmony Jinja" if template is not None else "checkpoint tokenizer",
            "sha256": hashlib.sha256(template.encode()).hexdigest() if template is not None else None,
        },
        "tool_parser": option(argv, "--tool-call-parser"),
        "reasoning_parser": option(argv, "--reasoning-parser", None),
        "sampler": {
            key: contract[f"rollout_{key}"]
            for key in ("temperature", "top_p", "top_k", "min_p", "repetition_penalty", "max_tokens")
        }
        | {
            "seeds": [int(option(entry["argv"], "--seed")) for entry in runs],
            "seeding": "per-request",
            "stop_token_ids": overlays[0].get("stop_token_ids", []),
        },
        "budgets": {
            "max_turns": int(option(run, "--max_turns")),
            "max_tool_calls_per_turn": env["max_tool_calls_per_turn"],
            "max_episode_tokens": contract["rollout_max_episode_tokens"],
            "max_model_len": int(option(argv, "--max-model-len")),
        },
        "thinking": contract.get("rollout_thinking", True),
        "harmony_date": harmony_date if template is not None else None,
        "reasoning_effort": env.get("reasoning_effort"),
        "carry_reasoning": env.get("carry_reasoning", False),
        "tool_schema_sha256": None,
    }


def record_served_arm(arm: dict, endpoint: str, cache: Path) -> None:
    """Record the actual endpoint version and the checkpoint metadata from its mounted Hub cache or local path."""
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with client.open(endpoint + "/version", timeout=10) as response:
        version = json.load(response).get("version")
    if not isinstance(version, str) or not version.strip():
        raise ValueError("vLLM /version returned no version string")
    arm["engine"]["version"] = version

    model = arm["model"]
    checkpoint = Path(model["id_or_path"])
    if checkpoint.is_dir():
        checkpoint = checkpoint.resolve()
        if snapshot := _SNAPSHOT.search(str(checkpoint)):
            model["revision"] = snapshot[1]
        elif (provenance := checkpoint / "tread_export.json").is_file():
            origin = json.loads(provenance.read_text(encoding="utf-8"))
            model["base_revision"] = origin.get("base_revision")
    else:
        repo = cache / ("models--" + model["id_or_path"].replace("/", "--"))
        revision = model["revision"]
        if revision is None:
            revision = (repo / "refs/main").read_text(encoding="utf-8").strip()
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("served Hub model revision is not a full git SHA")
        checkpoint = repo / "snapshots" / revision
        model["revision"] = revision

    config_bytes = (checkpoint / "config.json").read_bytes()
    config = json.loads(config_bytes)
    quantization = config.get("quantization_config") or {}
    model.update(config_sha256=hashlib.sha256(config_bytes).hexdigest(), quantization=quantization.get("quant_method"))
    if arm["chat_template"]["sha256"] is None:
        standalone = checkpoint / "chat_template.jinja"
        if standalone.is_file():
            template = standalone.read_text(encoding="utf-8")
        else:
            template = json.loads((checkpoint / "tokenizer_config.json").read_text(encoding="utf-8")).get(
                "chat_template"
            )
        if not isinstance(template, str) or not template.strip():
            raise ValueError("expected the checkpoint tokenizer to declare a single native Qwen template")
        arm["chat_template"]["sha256"] = hashlib.sha256(template.encode()).hexdigest()


def save_receipt(out: Path, receipt: dict) -> None:
    destination = out / RECEIPT_FILE
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(destination)


def wait_for_server(url: str, *, timeout: float, process: subprocess.Popen | None = None) -> None:
    # A local or explicitly provisioned tunnel should never use the operator's HTTP proxy.
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process is not None and process.poll() is not None:
            raise RuntimeError(f"vLLM exited with status {process.returncode} before readiness; see vllm.log")
        try:
            with client.open(url + "/health", timeout=5) as response:
                if response.status == 200:
                    return
        except OSError:
            time.sleep(1)
    raise TimeoutError(f"vLLM did not become ready within {timeout} seconds")


def stop_server(process: subprocess.Popen) -> None:
    # vLLM has worker children; finish the whole process group before the next arm.
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        process.wait()
        return
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def validate_matrix(plan: dict, root: Path) -> None:
    """Refuse drift in the executable plan, including eval flags that could override the shared contract."""
    expected_arms = ("raw-base", "prompted-base", "trained")
    if (
        plan["split"] not in MATRIX_SPLITS
        or tuple(arm["name"] for arm in plan["arms"]) != expected_arms
        or tuple(server["name"] for server in plan["servers"]) != expected_arms
        or plan["seeds"] != list(SEEDS)
        or plan["contract"] != build_eval_contract(plan["family"])
    ):
        raise ValueError("matrix differs from the frozen arm, seed or evaluation contract")
    raw, prompted, _ = plan["arms"]
    prompt = Path(plan["methodology"]["path"])
    digest = hashlib.sha256(prompt.read_bytes()).hexdigest()
    if (
        raw["model"] != prompted["model"]
        or [arm["prompt_sha256"] for arm in plan["arms"]] != [None, digest, None]
        or (digest != METHODOLOGY_SHA256 and plan["methodology"]["source"] != "explicit_override")
    ):
        raise ValueError("methodology prompt changed after planning or is not confined to the prompted arm")
    common_server = plan["servers"][0]["argv"]
    common_run = plan["servers"][0]["runs"][0]["argv"]
    port = int(plan["endpoint"].rsplit(":", 1)[1])
    for arm, server in zip(plan["arms"], plan["servers"], strict=True):
        name, model = arm["name"], arm["model"]
        expected_server = build_vllm_command(
            model,
            plan["family"],
            port=port,
            host="127.0.0.1",
            tp=int(option(common_server, "--tensor-parallel-size")),
            root=root,
        )
        expected_server[0] = common_server[0]
        if server["argv"] != expected_server or len(server["runs"]) != len(SEEDS):
            raise ValueError(f"{name}: mismatched server or seed contract")
        for seed, run in zip(SEEDS, server["runs"], strict=True):
            expected_run = build_eval_run(
                dataset=Path(plan["dataset"]),
                manifest=Path(plan["manifest"]),
                output=Path(plan["output"]) / name,
                split=plan["split"],
                seed=seed,
                base_url=plan["endpoint"] + "/v1",
                contract=Path(plan["contract_file"]),
                family=plan["family"],
                sandbox="bubblewrap",
                max_workers=int(option(common_run, "--max_workers")),
                prompt=prompt if name == "prompted-base" else None,
                prompt_sha256=arm["prompt_sha256"],
                interpreter=common_run[0],
                keep_reasoning="--keep_reasoning" in common_run,
            )
            if run != expected_run:
                raise ValueError(
                    f"{name}, seed {seed}: mismatched evaluation contract (methodology, tools or budgets)"
                )


def run_matrix(plan: dict, *, startup_timeout: float, root: Path = ROOT) -> Path:
    import yaml  # noqa: PLC0415 — the command builders also run on a stdlib-only Docker host

    from tread_quant.evalsum import save_summary, summarize  # noqa: PLC0415 — evaluation runtime only
    from tread_quant.halo_env import tool_schemas  # noqa: PLC0415 — evaluator runtime only

    validate_matrix(plan, root)
    receipt = {**plan, **checkout_receipt(root), "arm_receipts": {}}
    tool_hash = schema_sha256(tool_schemas())
    for arm, server in zip(plan["arms"], plan["servers"], strict=True):
        entry = build_arm_receipt(
            server["argv"], server["runs"], plan["contract"], image=None, harmony_date=HARMONY_DATE
        )
        entry["tool_schema_sha256"] = tool_hash
        if arm["prompt_sha256"] is not None:
            entry["methodology_prompt_sha256"] = arm["prompt_sha256"]
        receipt["arm_receipts"][arm["name"]] = entry

    env = {**os.environ, **plan["env"], "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost"}
    if plan["family"] == "gpt-oss":
        require_halo_vllm(plan["servers"][0]["argv"][0], env)
    output = Path(plan["output"])
    output.mkdir(parents=True, exist_ok=False)
    for key in ("HF_HOME", "TMPDIR"):
        Path(plan["env"][key]).mkdir(parents=True, exist_ok=True)
    Path(plan["contract_file"]).write_text(yaml.safe_dump(plan["contract"]), encoding="utf-8")
    save_receipt(output, receipt)
    for key in ("VLLM_API_KEY", "OPENAI_API_KEY", "HALO_SANDBOX_URL"):
        env.pop(key, None)
    if plan["env"]["HF_HUB_OFFLINE"] == "1":
        env.pop("HF_TOKEN", None)
        env.pop("HUGGING_FACE_HUB_TOKEN", None)
    port = int(plan["endpoint"].rsplit(":", 1)[1])
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", port))
    files = {}
    for server in plan["servers"]:
        folder = output / server["name"]
        folder.mkdir()
        with (folder / "vllm.log").open("wb") as log:
            process = subprocess.Popen(
                server["argv"], cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
            )
            try:
                wait_for_server(plan["endpoint"], timeout=startup_timeout, process=process)
                entry = receipt["arm_receipts"][server["name"]]
                record_served_arm(entry, plan["endpoint"], Path(env["HF_HUB_CACHE"]))
                save_receipt(output, receipt)
                raw = receipt["arm_receipts"]["raw-base"]
                if server["name"] == "prompted-base" and entry["model"] != raw["model"]:
                    raise ValueError("prompted-base: resolved checkpoint differs from raw-base")
                excluded = {"model", "methodology_prompt_sha256"}
                if {key: value for key, value in entry.items() if key not in excluded} != {
                    key: value for key, value in raw.items() if key not in excluded
                }:
                    raise ValueError(f"{server['name']}: served inference contract differs from raw-base")
                for run in server["runs"]:
                    subprocess.run(run["argv"], cwd=root, env={**env, **run["env"]}, check=True)
                    files[server["name"], run["seed"]] = Path(run["trajectory"])
            finally:
                stop_server(process)
    summary = summarize(
        files, arms=plan["arms"], split=plan["split"], seeds=plan["seeds"], manifests=[Path(plan["manifest"])]
    )
    destination = output / "eval_summary.json"
    save_summary(destination, summary)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-model", required=True, help="Untuned checkpoint or Hub ID")
    parser.add_argument("--trained-model", required=True, help="Post-trained checkpoint or Hub ID")
    parser.add_argument("--family", required=True, choices=FAMILIES, help="Serving and sampling contract")
    parser.add_argument("--dataset", required=True, type=Path, help="Local rows for exactly one split")
    parser.add_argument("--manifest", required=True, type=Path, help="Trusted manifest for those same rows")
    parser.add_argument("--prompt", type=Path, help=f"UTF-8 methodology text (default: {METHODOLOGY_FILE})")
    parser.add_argument(
        "--allow-prompt-override", action="store_true", help="Allow and record a non-frozen methodology prompt"
    )
    parser.add_argument("--output", required=True, type=Path, help="New directory outside the checkout")
    parser.add_argument("--split", choices=MATRIX_SPLITS, required=True, help="Split matching the rows and manifest")
    parser.add_argument("--port", type=int, default=8000, help="Loopback port reused across arms")
    parser.add_argument("--tp", type=int, default=1, help="Tensor parallel size for each server")
    parser.add_argument("--max-workers", type=int, default=4, help="Maximum concurrent eval episodes")
    parser.add_argument("--startup-timeout", type=int, default=900, help="Seconds to wait for each server")
    parser.add_argument(
        "--keep-reasoning", action="store_true", help="Include assistant reasoning in saved trajectories"
    )
    parser.add_argument(
        "--hf-home", type=Path, help="Writable HF cache outside the checkout (optional pre-cached models)"
    )
    parser.add_argument(
        "--vllm-bin", default="vllm", help="Existing vLLM executable (GPT-OSS needs Halo's console script)"
    )
    parser.add_argument("--allow-download", action="store_true", help="Allow uncached Hub model downloads")
    parser.add_argument("--execute", action="store_true", help="Launch local GPU work instead of printing the plan")
    kwargs = vars(parser.parse_args())
    execute, timeout = kwargs.pop("execute"), kwargs.pop("startup_timeout")
    if timeout < 1:
        parser.error("--startup-timeout must be positive")
    try:
        plan = build_matrix(**kwargs)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if execute:
        try:
            print(run_matrix(plan, startup_timeout=timeout))
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
            parser.error(str(exc))
    else:
        print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
