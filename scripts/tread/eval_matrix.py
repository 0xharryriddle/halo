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

ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = Path("/workspace")
SERVED_MODEL = "tread-quant-eval"
EVAL_SCRIPT = "scripts/environments/inference/eval_env.py"
SEEDS = (0, 1, 2)
FAMILIES = ("gpt-oss", "qwen")
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0"
HARMONY_TEMPLATE = Path("jinja-templates/gpt-oss/gpt-oss-harmony.jinja")
HARMONY_CALL_TOKEN_ID = 200012
HARMONY_TOOL_PLUGIN = Path("/opt/gpt_oss_text_tool_parser.py")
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
        path.is_file() for path in (HALO_VLLM_SOURCE_CHECK, HARMONY_TOOL_PLUGIN, HARMONY_REASONING_PLUGIN)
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


def build_vllm_command(model: str, family: str, *, port: int, host: str, tp: int = 1, root: Path = ROOT) -> list[str]:
    if family not in FAMILIES:
        raise ValueError(f"unknown model family: {family}")
    return [
        "vllm",
        "serve",
        model,
        "--served-model-name",
        SERVED_MODEL,
        "--host",
        host,
        "--port",
        str(port),
        "--tensor-parallel-size",
        str(tp),
        "--max-model-len",
        "32768" if family == "gpt-oss" else "12288",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "gpt_oss_text" if family == "gpt-oss" else "hermes",
        *(
            [
                "--chat-template",
                (root / HARMONY_TEMPLATE).read_text(encoding="utf-8"),
                "--tool-parser-plugin",
                str(HARMONY_TOOL_PLUGIN),
                "--reasoning-parser-plugin",
                str(HARMONY_REASONING_PLUGIN),
                "--reasoning-parser",
                "openai_gptoss",
                "--moe-backend",
                "triton",
            ]
            if family == "gpt-oss"
            else ["--generation-config", "vllm"]
        ),
    ]


def build_eval_contract(family: str) -> dict:
    if family not in FAMILIES:
        raise ValueError(f"unknown model family: {family}")
    if family == "gpt-oss":
        return {
            "rollout_temperature": 0.3,
            "rollout_top_p": 1.0,
            "rollout_max_tokens": 2048,
            "rollout_max_episode_tokens": 6144,
        }
    return {
        "rollout_temperature": 0.7,
        "rollout_top_p": 0.8,
        "rollout_top_k": 20,
        "rollout_max_tokens": 1536,
        "rollout_max_episode_tokens": 4608,
    }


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
) -> dict:
    if split not in ("dev", "final") or max_workers < 1 or sandbox not in ("bubblewrap", "modal"):
        raise ValueError("use split dev/final, positive worker count and a confined bubblewrap or modal sandbox")
    trajectory = output / f"seed-{seed}.jsonl"
    kwargs = {"manifest": str(manifest), "sandbox_backend": sandbox, "max_tool_calls_per_turn": 1}
    if family == "gpt-oss":
        kwargs.update(reasoning_effort="medium", carry_reasoning="current_turn")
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
            SERVED_MODEL,
            "--base_url",
            base_url,
            "--max_turns",
            "6",
            "--num_examples",
            "0",
            "--num_samples",
            "1",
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
    extra_body: dict[str, int | list[int]] = {"seed": seed}
    if family == "gpt-oss":
        # The evaluator can run without model files (e.g. in a separate CPU image).
        extra_body["stop_token_ids"] = [HARMONY_CALL_TOKEN_ID]
    return {
        "seed": seed,
        "trajectory": str(trajectory),
        "argv": argv,
        "env": {"HALO_EVAL_EXTRA_BODY": json.dumps(extra_body)},
    }


def build_matrix(
    *,
    base_model: str,
    trained_model: str,
    family: str,
    dataset: Path,
    manifest: Path,
    prompt: Path,
    output: Path,
    split: str,
    port: int = 8000,
    max_workers: int = 4,
    tp: int = 1,
    keep_reasoning: bool = False,
    allow_download: bool = False,
    root: Path = ROOT,
    hf_home: Path | None = None,
    vllm_bin: str = "vllm",
) -> dict:
    root = root.resolve()
    output = output.resolve()
    cache = hf_home.resolve() if hf_home else output / "hf"
    if output.is_relative_to(root) or cache.is_relative_to(root):
        raise ValueError("output and HF cache must be outside the repository")
    if not (1 <= port <= 65535) or tp < 1:
        raise ValueError("port must be in 1..65535 and TP must be positive")
    dataset, manifest, prompt = (path.resolve(strict=True) for path in (dataset, manifest, prompt))
    text = prompt.read_bytes()
    if not text.decode("utf-8").strip():
        raise ValueError("the methodology prompt must not be empty")
    digest = hashlib.sha256(text).hexdigest()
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
        "family": family,
        "servers": servers,
        "split": split,
        "seeds": list(SEEDS),
        "endpoint": endpoint,
        "output": str(output),
        "manifest": str(manifest),
        "contract_file": str(cfg),
        "contract": build_eval_contract(family),
        "env": env,
    }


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


def run_matrix(plan: dict, *, startup_timeout: float, root: Path = ROOT) -> Path:
    import yaml  # noqa: PLC0415 — the command builders also run on a stdlib-only Docker host

    from tread_quant.evalsum import save_summary, summarize  # noqa: PLC0415 — evaluation runtime only

    env = {**os.environ, **plan["env"], "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost"}
    if plan["family"] == "gpt-oss":
        require_halo_vllm(plan["servers"][0]["argv"][0], env)
    output = Path(plan["output"])
    output.mkdir(parents=True, exist_ok=False)
    for key in ("HF_HOME", "TMPDIR"):
        Path(plan["env"][key]).mkdir(parents=True, exist_ok=True)
    Path(plan["contract_file"]).write_text(yaml.safe_dump(plan["contract"]), encoding="utf-8")
    (output / "eval-plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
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
    parser.add_argument("--prompt", required=True, type=Path, help="Frozen UTF-8 methodology text")
    parser.add_argument("--output", required=True, type=Path, help="New directory outside the checkout")
    parser.add_argument(
        "--split", choices=("dev", "final"), required=True, help="Split matching the rows and manifest"
    )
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
        except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
            parser.error(str(exc))
    else:
        print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
