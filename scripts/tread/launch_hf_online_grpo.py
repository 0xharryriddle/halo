"""Preview HF Jobs offline; --execute submits only with scoped pricing and a gross USD cap.
Authenticate the hf CLI for Jobs; export TREAD_GIT_TOKEN for checkout and MODAL_TOKEN_ID/MODAL_TOKEN_SECRET
for trainer sandboxes. Use --with-hf-secret only for approved private Hub access.
For White Circle rewards pass --calibration-receipt from a live pass and export its WHITECIRCLE_ENVIRONMENT_ID,
WHITECIRCLE_POLICY_IDS and region (us by default); WHITECIRCLE_API_KEY is a trainer-only Jobs secret.
Stage config-relative data under the private bucket's data/ or use /outputs paths in the config.
"""

import argparse
import hashlib
import json
import os
import re
import shlex
import subprocess
from collections import defaultdict
from pathlib import Path

from ruamel.yaml import YAML, YAMLError

from scripts.tread.eval_matrix import (
    FAMILIES,
    HARMONY_TOOL_PLUGIN_RELATIVE,
    ROOT,
    build_train_command,
    option,
    require_commit,
    require_run_name,
)
from scripts.tread.launch_spend import (
    Allocation,
    add_spend_args,
    require_account,
    require_launch_spend,
    require_max_usd,
)
from tread_quant.budgets import load_budget_preregistration
from tread_quant.subset import require_families

ROLLOUT_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
# HF Jobs GPU types: flavor stem, trainer image, pricing resource. The Halo images build for SM90 (Hopper) and
# SM100/SM103 (B200/B300); the RTX PRO 6000 is SM120, an unsupported target whose FA4 kernels do not run
# (agent-docs/optimization/flash-attention.md), so it is listed for the Probe 1A check only.
GPUS = {
    "h200": ("h200", "public.ecr.aws/whitecircle/halo:hopper-1.3.0", "H200"),
    "rtx-pro-6000": ("rtx-pro-6000", "public.ecr.aws/whitecircle/halo:blackwell-1.3.0", "RTX PRO 6000"),
}
# Sink-carrying implementations without FA4 (agent-docs/models/gpt-oss.md, live sinks).
HOPPER_ATTN = ("eager", "flex_attention")
PORT = 8000
GIT_SECRET = "TREAD_GIT_TOKEN"
# A git bundle of the pinned commit in the job's bucket replaces the GitHub fetch, so no git credential enters the job.
BUNDLE_ORIGIN = re.compile(r"/outputs/src/[0-9a-f]{40}\.bundle")


def git_secrets(origin: str) -> tuple[str, ...]:
    return () if BUNDLE_ORIGIN.fullmatch(origin) else (GIT_SECRET,)


SANDBOX_SECRETS = ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET")
HARMONY_TEMPLATE = "jinja-templates/gpt-oss/gpt-oss-harmony.jinja"
WHITECIRCLE_SECRET = "WHITECIRCLE_API_KEY"

# The Git credential helper's stdout is a private pipe to Git, never the job log or the command line.
_CHECKOUT = """\
set +x
set -euo pipefail
unset GIT_TRACE GIT_TRACE_PACKET GIT_TRACE_CURL GIT_CURL_VERBOSE GIT_TRACE2 GIT_TRACE2_EVENT GIT_TRACE2_PERF
export GIT_TERMINAL_PROMPT=0 GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null
case {origin} in /outputs/src/*.bundle) ;; *) : "${TREAD_GIT_TOKEN:?HF Jobs secret TREAD_GIT_TOKEN is required}" ;; esac
checkout=$(mktemp -d /tmp/tread-halo.XXXXXXXX)
git init --quiet "$checkout"
cd "$checkout"
git -c credential.helper= \\
  -c 'credential.helper=!f() { if test "$1" = get; then printf "username=x-access-token\\npassword=%s\\n" "$TREAD_GIT_TOKEN"; fi; }; f' \\
  -c http.followRedirects=false fetch --quiet --depth=1 {origin} {commit}
git checkout --quiet --detach FETCH_HEAD
test "$(git rev-parse HEAD)" = {commit}
unset TREAD_GIT_TOKEN
"""

_TRAIN_CONFIG = """\
import hashlib, json, os, sys
from pathlib import Path
from ruamel.yaml import YAML

src, dst, digest, revision, template, *aliases = sys.argv[1:]
raw = Path(src).read_bytes()
if hashlib.sha256(raw).hexdigest() != digest:
    raise SystemExit('Local config does not match the pinned commit')
yaml = YAML(typ='safe')
config = yaml.load(raw.decode('utf-8'))
prefix = os.environ['HF_NETWORK_GROUP_PREFIX']
config.pop('rollout_server_url', None)
config['rollout_server_configs'] = [
    {'url': f'http://{prefix}{alias}:8000', 'group_host': f'{prefix}trainer'} for alias in aliases
]
config['rollout_sync_topology'] = 'per_server'
config['rollout_connection_timeout'] = max(900, config.get('rollout_connection_timeout', 0))
config['environment_kwargs']['train_trajectory_dir'] = str(Path(dst).parent / 'trajectories')
patch = json.loads(os.environ.get('TREAD_RL_PATCH') or '{}')
if 'max_steps' in patch:
    config['max_steps'] = patch['max_steps']
if 'attn_implementation' in patch:
    config['attn_implementation'] = patch['attn_implementation']
if patch.get('families'):
    from tread_quant.gate_policy import write_receipt
    from tread_quant.subset import select_families
    rows = Path(dst).with_name('rows.jsonl')
    subset = select_families(config['dataset'], config['environment_kwargs']['manifest'], patch['families'], rows)
    config['dataset'] = str(rows)
    write_receipt(Path(dst).with_name('subset.json'), subset)
if revision:
    config['model_revision'] = revision
else:
    config.pop('model_revision', None)
if template:
    config['chat_template'] = template
    config['force_chat_template'] = True
if terms := [term for term in config.get('rewards', []) if term.get('source') == 'whitecircle']:
    from tread_quant.gate_policy import write_receipt
    receipt = json.loads(os.environ['TREAD_WHITECIRCLE_RECEIPT'])
    if receipt.get('schema') == 'tread-whitecircle-full/1':
        from tread_quant.whitecircle_full import apply_full_calibration as _apply_wc
    else:
        from tread_quant.whitecircle_calibration import apply_calibration as _apply_wc
    _apply_wc(terms, receipt)
    terms[0]['events_ledger'] = str(Path(dst).with_name('whitecircle-events.json'))
    write_receipt(Path(dst).with_name('whitecircle-calibration.json'), receipt)
yaml.dump(config, Path(dst))
"""


def _server_command(model: str, family: str, template: str | None, revision: str | None, *, window: int) -> list[str]:
    argv = [
        "vllm",
        "serve",
        model,
        "--host",
        "0.0.0.0",
        "--port",
        str(PORT),
        "--tensor-parallel-size",
        "1",
        "--max-model-len",
        str(window),
        "--dtype",
        "bfloat16",
        "--weight-transfer-config",
        '{"backend":"nccl"}',
        "--moe-backend",
        "triton",
        "--return-tokens-as-token-ids",
        "--logprobs-mode",
        "processed_logprobs",
        "--enable-prefix-caching",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "gpt_oss_text" if family == "gpt-oss" else "hermes",
    ]
    if family == "gpt-oss":
        argv.extend(
            [
                "--enable-return-routed-experts",
                "--tool-parser-plugin",
                str(HARMONY_TOOL_PLUGIN_RELATIVE),  # the server script runs from the pinned checkout
                "--reasoning-parser-plugin",
                "/opt/gpt_oss_reasoning_parser.py",
                "--reasoning-parser",
                "openai_gptoss",
            ]
        )
    if template:
        argv.extend(["--chat-template", template])
    if revision:
        argv.extend(["--revision", revision])
    return argv


def _job(
    *,
    group: str,
    alias: str,
    gpus: int,
    offset: int,
    image: str,
    timeout: str,
    bucket: str,
    script: str,
    env: dict[str, str],
    secrets: tuple[str, ...],
    namespace: str | None,
    gpu: str = "h200",
) -> dict:
    argv = [
        "hf",
        "jobs",
        "run",
        "--detach",
        "--name",
        f"{group}-{alias}",
        "--flavor",
        GPUS[gpu][0] if gpus == 1 else f"{GPUS[gpu][0]}x{gpus}",
        "--timeout",
        timeout,
        "--network-group",
        group,
        "--network-alias",
        alias,
    ]
    if namespace:
        argv.extend(["--namespace", namespace])
    for key, value in env.items():
        argv.extend(["--env", f"{key}={value}"])
    for secret in secrets:
        argv.extend(["--secrets", secret])
    mount = f"hf://buckets/{bucket}:/outputs" + (":ro" if alias != "trainer" else "")
    argv.extend(["--volume", mount, image, "--", "bash", "-c", script])
    # These are logical slots across independent HF GPU allocations, not CUDA ordinals in the jobs.
    return {
        "alias": alias,
        "gpus": gpus,
        "allocation": list(range(offset, offset + gpus)),
        "secret_names": list(secrets),
        "argv": argv,
    }


def build_jobs(
    config: Path,
    *,
    family: str,
    origin: str,
    commit: str,
    group: str,
    bucket: str,
    root: Path = ROOT,
    model: str | None = None,
    model_revision: str | None = None,
    namespace: str | None = None,
    trainer_timeout: str = "4h",
    server_timeout: str = "5h",
    with_hf_secret: bool = False,
    calibration_receipt: Path | None = None,
    bounded_rewards: bool = False,
    families: list[str] | None = None,
    max_steps: int | None = None,
    gpu: str = "h200",
    attn_implementation: str | None = None,
    trainer_gpus: int | None = None,
    servers: int | None = None,
) -> list[dict]:
    require_commit(commit)
    require_run_name(group)
    if not (
        re.fullmatch(r"https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+\.git", origin)
        or BUNDLE_ORIGIN.fullmatch(origin)
    ):
        raise ValueError(
            "origin must be a credential-free https://github.com/OWNER/REPO.git URL or /outputs/src/<sha>.bundle"
        )
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*", bucket):
        raise ValueError("bucket must be OWNER/BUCKET")
    if family not in FAMILIES:
        raise ValueError(f"unknown model family: {family}")
    config = config.resolve(strict=True)
    relative = config.relative_to(root.resolve())
    raw = config.read_bytes()
    cfg = YAML(typ="safe").load(raw.decode("utf-8"))
    if not isinstance(cfg, dict) or cfg.get("environment_type") != "tread_quant":
        raise ValueError("config must be an environmental GRPO YAML with environment_type: tread_quant")
    sandbox = cfg.get("environment_kwargs")
    if not isinstance(sandbox, dict) or sandbox.get("sandbox_backend") != "modal":
        raise ValueError("config must select the Modal sandbox backend")
    if cfg.get("rollout_backend", "vllm") != "vllm" or cfg.get("rollout_adapter_sync"):
        raise ValueError("this launcher requires vLLM and folded weight sync")
    start_model = model if model is not None else cfg.get("model_name_or_path")
    if not isinstance(start_model, str) or not start_model.strip() or start_model.startswith("-"):
        raise ValueError("set --model or model_name_or_path to the merged starting checkpoint")
    revision = model_revision or (cfg.get("model_revision") if model is None else None)
    if revision is not None and (not isinstance(revision, str) or not revision or revision.startswith("-")):
        raise ValueError("model revision must be a non-empty Hub revision")
    if gpu not in GPUS:
        raise ValueError(f"unknown HF Jobs GPU type: {gpu}")
    if attn_implementation is not None and attn_implementation not in (*HOPPER_ATTN, "flash_attention_4"):
        raise ValueError(f"unsupported attention implementation: {attn_implementation}")
    attn = attn_implementation or cfg.get("attn_implementation")
    if family == "gpt-oss" and gpu == "h200" and attn == "flash_attention_4":
        raise ValueError(
            "H200 (Hopper) has no FlashAttention-4; pass --attn-implementation eager or flex_attention, the "
            "sink-carrying kernels there (examples/grpo/environmental/gptoss/vllm/gptoss-20b-code-contests-lora-ep1.yaml)"
        )
    template = cfg.get("chat_template") or (HARMONY_TEMPLATE if family == "gpt-oss" else None)
    if template is not None and (
        not isinstance(template, str) or Path(template).is_absolute() or ".." in Path(template).parts
    ):
        raise ValueError("chat_template must point to a file in the pinned checkout")
    checkout = _CHECKOUT.replace("{origin}", shlex.quote(origin)).replace("{commit}", commit)
    net_env = {"NCCL_IB_DISABLE": "1", "NCCL_NET": "Socket"}
    shared_secrets = (*git_secrets(origin), "HF_TOKEN") if with_hf_secret else git_secrets(origin)
    gpus = trainer_gpus or (2 if family == "gpt-oss" else 1)
    n_servers = servers or gpus
    if gpus < 1 or n_servers < 1:
        raise ValueError("trainer GPUs and servers must be positive")
    aliases = [f"vllm-{index + 1}" for index in range(n_servers)]
    window = load_budget_preregistration().raise_rule.serving_window
    servers = []
    for index, alias in enumerate(aliases):
        server_env = {
            **net_env,
            "VLLM_SERVER_DEV_MODE": "1",
            "HF_HOME": "/tmp/hf",
            **({"VLLM_ENABLE_R3": "1"} if family == "gpt-oss" else {}),
        }
        server = "exec " + shlex.join(_server_command(start_model, family, template, revision, window=window))
        servers.append(
            _job(
                group=group,
                alias=alias,
                gpus=1,
                offset=gpus + index,
                image=ROLLOUT_IMAGE,
                timeout=server_timeout,
                bucket=bucket,
                script=checkout + server,
                env=server_env,
                secrets=shared_secrets,
                namespace=namespace,
                gpu=gpu,
            )
        )
    output = Path("/outputs") / group
    rewards = cfg.get("rewards", [])
    if bounded_rewards and (
        not isinstance(rewards, list)
        or any(
            not isinstance(term, dict) or term.get("source") not in ("environment", "whitecircle") for term in rewards
        )
    ):
        raise ValueError("capped HF Jobs cannot use an external reward other than calibrated White Circle")
    whitecircle_terms = [term for term in rewards if term.get("source") == "whitecircle"]
    whitecircle_env = {}
    if whitecircle_terms:
        # Oracle-only previews do not need the calibration dependencies or credentials.
        from tread_quant.gate_policy import read_object  # noqa: PLC0415
        from tread_quant.whitecircle_calibration import SERVICE_SETTINGS, apply_calibration  # noqa: PLC0415
        from tread_quant.whitecircle_full import SCHEMA as FULL_WC_SCHEMA  # noqa: PLC0415
        from tread_quant.whitecircle_full import apply_full_calibration  # noqa: PLC0415

        if calibration_receipt is None:
            raise ValueError("--calibration-receipt is required for White Circle rewards")
        receipt = read_object(calibration_receipt)
        if isinstance(receipt, dict) and receipt.get("schema") == FULL_WC_SCHEMA:
            apply_full_calibration(whitecircle_terms, receipt)
        else:
            apply_calibration(whitecircle_terms, receipt)
        whitecircle_env = {name: os.environ[name] for name in SERVICE_SETTINGS if name in os.environ}
        whitecircle_env["TREAD_WHITECIRCLE_RECEIPT"] = json.dumps(receipt, separators=(",", ":"))
    patch = {}
    if families:
        patch["families"] = require_families(families)
    if max_steps is not None:
        if max_steps < 1:
            raise ValueError("--max-steps must be positive")
        patch["max_steps"] = max_steps
    if attn_implementation is not None:
        patch["attn_implementation"] = attn_implementation
    trainer_env = {
        **net_env,
        **whitecircle_env,
        **({"TREAD_RL_PATCH": json.dumps(patch, separators=(",", ":"))} if patch else {}),
        "DIST_NCCL_TIMEOUT_MINUTES": "60",
        "HF_HOME": "/outputs/hf",
        # Local disk, not the bucket mount: worker processes write and mmap the cache files there. Few workers: with
        # 17, a worker died in the prompt filter on an H200 node (v2 P1A, Dec 9).
        "HF_DATASETS_CACHE": "/tmp/hf-datasets",
        "HALO_DATASET_NUM_PROC": "4",
        "HALO_DATA_ROOT": "/outputs",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    trainer_setup = (
        'export PYTHONPATH="$checkout"\n'
        "if [ ! -e data ] && [ -d /outputs/data ]; then ln -s /outputs/data data; fi\n"
        f'mkdir {output}\nmkdir -p "$HF_DATASETS_CACHE"\n'
        + shlex.join(
            [
                "python",
                "-c",
                _TRAIN_CONFIG,
                str(relative),
                str(output / "runtime.yaml"),
                hashlib.sha256(raw).hexdigest(),
                revision or "",
                template or "",
                *aliases,
            ]
        )
        + "\n"
        + f'printf "%s\\n" {commit} > {output}/git-commit.txt\n'
    )
    trainer = "exec " + shlex.join(
        build_train_command(
            "grpo/environmental.py",
            str(output / "runtime.yaml"),
            output / "training",
            gpus,
            f"--model_name_or_path={start_model}",
        )
    )
    reward_secrets = (WHITECIRCLE_SECRET,) if whitecircle_terms else ()
    return [
        *servers,
        _job(
            group=group,
            alias="trainer",
            gpus=gpus,
            offset=0,
            image=GPUS[gpu][1],
            timeout=trainer_timeout,
            bucket=bucket,
            script=checkout + trainer_setup + trainer,
            env=trainer_env,
            secrets=(*shared_secrets, *SANDBOX_SECRETS, *reward_secrets),
            namespace=namespace,
            gpu=gpu,
        ),
    ]


def _billed_seconds(timeout: str | None) -> int:
    duration = re.fullmatch(r"([0-9]+)([smhd]?)", timeout or "")
    if duration is None or (amount := int(duration[1])) < 1:
        raise ValueError("each HF Jobs timeout must be a positive integer duration (s, m, h or d)")
    seconds = amount * {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400}[duration[2]]
    return ((seconds + 59) // 60) * 60


def _spend_admission(
    jobs: list[dict],
    *,
    bucket: str,
    sandbox_workspace: str | None,
    hub_account: str | None,
    max_usd: str | None,
    pricing: Path | None,
) -> dict:
    cap = require_max_usd(max_usd)
    primary = ("hf", require_account(option(jobs[0]["argv"], "--namespace", None), "--namespace"))
    scopes = defaultdict(set)
    scopes[primary].add("jobs-overhead")
    scopes["hf", bucket.split("/", 1)[0]].add(f"bucket:{bucket}")
    scopes["modal", require_account(sandbox_workspace, "--sandbox-workspace")].add("trainer-sandboxes")
    trainer = jobs[-1]
    if "HF_TOKEN" in trainer["secret_names"]:
        scopes["hf", require_account(hub_account, "--hub-account")].add("private-hub:HF_TOKEN")
    if WHITECIRCLE_SECRET in trainer["secret_names"]:
        deployment = dict(
            value.split("=", 1)
            for value in trainer["argv"]
            if value.startswith(("WHITECIRCLE_ENVIRONMENT_ID=", "WHITECIRCLE_REGION="))
        )
        environment = require_account(
            deployment.get("WHITECIRCLE_ENVIRONMENT_ID", "").strip(), "White Circle environment"
        )
        scopes["whitecircle", environment].add(f"reward:{deployment.get('WHITECIRCLE_REGION', 'us')}")

    allocations = {}
    for job in jobs:
        argv = job["argv"]
        flavor = re.fullmatch(r"(h200|rtx-pro-6000)(?:x([248]))?", option(argv, "--flavor", None) or "")
        if flavor is None or option(argv, "--namespace", None) != primary[1]:
            raise ValueError("each HF Jobs allocation must match the approved GPU flavor and namespace")
        allocations[job["alias"]] = Allocation(
            GPUS[flavor[1]][2], int(flavor[2] or 1), _billed_seconds(option(argv, "--timeout", None))
        )
    return require_launch_spend(
        cap, pricing, route="hf-online-grpo", primary=primary, allocations=allocations, scopes=scopes
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path, help="YAML file in the pinned checkout")
    parser.add_argument("--commit", required=True, help="Full SHA already available on the private origin")
    parser.add_argument(
        "--origin",
        required=True,
        help="Private GitHub origin URL without credentials, or /outputs/src/<sha>.bundle in the bucket",
    )
    parser.add_argument("--family", required=True, choices=FAMILIES, help="Model family; picks the server recipe")
    parser.add_argument(
        "--group", required=True, help="Unique network group and output name; do not reuse across runs"
    )
    parser.add_argument("--bucket", required=True, help="Existing private HF bucket, OWNER/BUCKET")
    parser.add_argument("--model", help="Merged warm-start checkpoint; defaults to config model_name_or_path")
    parser.add_argument("--model-revision", help="Revision of the starting checkpoint (trainer and servers)")
    parser.add_argument("--namespace", help="HF Jobs namespace")
    parser.add_argument("--sandbox-workspace", help="Approved Modal workspace for the trainer sandbox credentials")
    parser.add_argument("--hub-account", help="Approved HF account for the optional private Hub access")
    add_spend_args(parser)
    parser.add_argument(
        "--families", nargs="+", help="Train on these trainable families' rows only (leave-family-out rounds)"
    )
    parser.add_argument(
        "--max-steps", type=int, help="Override the config's max_steps so the run ends inside its caps"
    )
    parser.add_argument("--gpu", default="h200", choices=sorted(GPUS), help="HF Jobs GPU type for every job")
    parser.add_argument(
        "--attn-implementation",
        choices=(*HOPPER_ATTN, "flash_attention_4"),
        help="Override the config's attention kernel (gpt-oss on H200 needs eager or flex_attention)",
    )
    parser.add_argument("--trainer-gpus", type=int, help="GPUs in the trainer job (default 2 for gpt-oss, else 1)")
    parser.add_argument("--servers", type=int, help="One-GPU vLLM server jobs (default: one per trainer GPU)")
    parser.add_argument("--trainer-timeout", default="4h", help="HF Jobs timeout of the trainer job")
    parser.add_argument("--server-timeout", default="5h", help="Leave headroom over the trainer's timeout")
    parser.add_argument("--calibration-receipt", type=Path, help="passing live receipt for White Circle rewards only")
    parser.add_argument(
        "--with-hf-secret", action="store_true", help="Pass HF_TOKEN by name for private Hub models/data"
    )
    parser.add_argument(
        "--execute", action="store_true", help="Submit GPU jobs; retain job IDs and cancel rollout jobs when finished"
    )
    kwargs = vars(parser.parse_args())
    execute = kwargs.pop("execute")
    spend = {key: kwargs.pop(key) for key in ("sandbox_workspace", "hub_account", "max_usd", "pricing")}
    capped = execute or spend["max_usd"] is not None or spend["pricing"] is not None
    try:
        jobs = build_jobs(root=ROOT, bounded_rewards=capped, **kwargs)
        admission = _spend_admission(jobs, bucket=kwargs["bucket"], **spend) if capped else None
    except (OSError, ValueError, YAMLError) as exc:
        parser.error(str(exc))
    if not execute:
        print(json.dumps(jobs if admission is None else {"jobs": jobs, "spend_admission": admission}, indent=2))
        return
    missing = sorted({secret for job in jobs for secret in job["secret_names"] if not os.environ.get(secret)})
    if missing:
        parser.error(f"export the required secret environment variables: {', '.join(missing)}")
    print(json.dumps(admission), flush=True)
    for job in jobs:
        print(f"Submitting {job['alias']} (keep the job ID to monitor or cancel it)", flush=True)
        subprocess.run(job["argv"], check=True)


if __name__ == "__main__":
    main()
