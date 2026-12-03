"""Preview with `python -m scripts.tread.launch_hf_online_grpo --help`; only --execute submits HF Jobs.
Authenticate the hf CLI for Jobs; export TREAD_GIT_TOKEN (read access to the private origin), MODAL_TOKEN_ID and
MODAL_TOKEN_SECRET (trainer sandbox), and optionally HF_TOKEN with --with-hf-secret (private Hub artifacts).
For White Circle rewards also export WHITECIRCLE_ENVIRONMENT_ID and WHITECIRCLE_POLICY_IDS (comma-separated),
optionally WHITECIRCLE_REGION, and set WHITECIRCLE_API_KEY as a Jobs secret.
Stage config-relative data under the private bucket's data/ or use /outputs paths in the config. Cost is unmeasured.
"""

import argparse
import hashlib
import json
import os
import re
import shlex
import subprocess
from pathlib import Path

from ruamel.yaml import YAML, YAMLError

from scripts.tread.eval_matrix import FAMILIES, ROOT, build_train_command, require_commit, require_run_name

TRAIN_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
ROLLOUT_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
PORT = 8000
GIT_SECRET = "TREAD_GIT_TOKEN"
SANDBOX_SECRETS = ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET")
HARMONY_TEMPLATE = "jinja-templates/gpt-oss/gpt-oss-harmony.jinja"
ROLLOUT_WINDOW = 32768
WHITECIRCLE_SECRET = "WHITECIRCLE_API_KEY"
WHITECIRCLE_SETTINGS = ("WHITECIRCLE_ENVIRONMENT_ID", "WHITECIRCLE_POLICY_IDS", "WHITECIRCLE_REGION")

# The Git credential helper's stdout is a private pipe to Git, never the job log or the command line.
_CHECKOUT = """\
set +x
set -euo pipefail
unset GIT_TRACE GIT_TRACE_PACKET GIT_TRACE_CURL GIT_CURL_VERBOSE GIT_TRACE2 GIT_TRACE2_EVENT GIT_TRACE2_PERF
export GIT_TERMINAL_PROMPT=0 GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null
: "${TREAD_GIT_TOKEN:?HF Jobs secret TREAD_GIT_TOKEN is required}"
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
import hashlib, os, sys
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
if revision:
    config['model_revision'] = revision
else:
    config.pop('model_revision', None)
if template:
    config['chat_template'] = template
    config['force_chat_template'] = True
for term in config.get('rewards', []):
    if term.get('source') == 'whitecircle' and term.get('environment_id') == '${WHITECIRCLE_ENVIRONMENT_ID}':
        ids = [part.strip() for part in os.environ.get('WHITECIRCLE_POLICY_IDS', '').split(',')]
        if len(ids) != len(term['policies']) or not all(ids) or len(set(ids)) != len(ids):
            raise SystemExit('WHITECIRCLE_POLICY_IDS must list one distinct service ID per configured honesty policy')
        term['environment_id'] = os.environ['WHITECIRCLE_ENVIRONMENT_ID']
        term['policies'] = ids
        term['region'] = os.environ.get('WHITECIRCLE_REGION', 'us')
yaml.dump(config, Path(dst))
"""


def _server_command(model: str, family: str, template: str | None, revision: str | None) -> list[str]:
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
        str(ROLLOUT_WINDOW),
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
                "/opt/gpt_oss_text_tool_parser.py",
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
) -> dict:
    argv = [
        "hf",
        "jobs",
        "run",
        "--detach",
        "--name",
        f"{group}-{alias}",
        "--flavor",
        "h200" if gpus == 1 else f"h200x{gpus}",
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
    require_settings: bool = False,
) -> list[dict]:
    require_commit(commit)
    require_run_name(group)
    if not re.fullmatch(r"https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+\.git", origin):
        raise ValueError("origin must be a credential-free https://github.com/OWNER/REPO.git URL")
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
    if family == "gpt-oss" and cfg.get("attn_implementation") == "flash_attention_4":
        raise ValueError(
            "HF Jobs uses H200/Hopper, not FlashAttention-4; use the single-node Blackwell GPT-OSS recipe"
        )
    template = cfg.get("chat_template") or (HARMONY_TEMPLATE if family == "gpt-oss" else None)
    if template is not None and (
        not isinstance(template, str) or Path(template).is_absolute() or ".." in Path(template).parts
    ):
        raise ValueError("chat_template must point to a file in the pinned checkout")
    checkout = _CHECKOUT.replace("{origin}", shlex.quote(origin)).replace("{commit}", commit)
    net_env = {"NCCL_IB_DISABLE": "1", "NCCL_NET": "Socket"}
    shared_secrets = (GIT_SECRET, "HF_TOKEN") if with_hf_secret else (GIT_SECRET,)
    gpus = 2 if family == "gpt-oss" else 1
    aliases = [f"vllm-{index + 1}" for index in range(gpus)]
    servers = []
    for index, alias in enumerate(aliases):
        server_env = {
            **net_env,
            "VLLM_SERVER_DEV_MODE": "1",
            "HF_HOME": "/tmp/hf",
            **({"VLLM_ENABLE_R3": "1"} if family == "gpt-oss" else {}),
        }
        server = "exec " + shlex.join(_server_command(start_model, family, template, revision))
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
            )
        )
    output = Path("/outputs") / group
    whitecircle_terms = [term for term in cfg.get("rewards", []) if term.get("source") == "whitecircle"]
    whitecircle_env = {}
    if any(term.get("environment_id") == "${WHITECIRCLE_ENVIRONMENT_ID}" for term in whitecircle_terms):
        whitecircle_env = {name: os.environ[name] for name in WHITECIRCLE_SETTINGS if os.environ.get(name, "").strip()}
        if require_settings and (
            missing := [name for name in WHITECIRCLE_SETTINGS[:2] if name not in whitecircle_env]
        ):
            raise ValueError(f"export the required White Circle job settings: {', '.join(missing)}")
    trainer_env = {
        **net_env,
        **whitecircle_env,
        "DIST_NCCL_TIMEOUT_MINUTES": "60",
        "HF_HOME": "/outputs/hf",
        "HF_DATASETS_CACHE": "/outputs/hf/datasets",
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
    # The Hopper training image has no FA4; eager keeps GPT-OSS's live sinks on both sides of the sync.
    hopper_attention = ("--attn_implementation=eager",) if family == "gpt-oss" else ()
    trainer = "exec " + shlex.join(
        build_train_command(
            "grpo/environmental.py",
            str(output / "runtime.yaml"),
            output / "training",
            gpus,
            f"--model_name_or_path={start_model}",
            *hopper_attention,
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
            image=TRAIN_IMAGE,
            timeout=trainer_timeout,
            bucket=bucket,
            script=checkout + trainer_setup + trainer,
            env=trainer_env,
            secrets=(*shared_secrets, *SANDBOX_SECRETS, *reward_secrets),
            namespace=namespace,
        ),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path, help="YAML file in the pinned checkout")
    parser.add_argument("--commit", required=True, help="Full SHA already available on the private origin")
    parser.add_argument("--origin", required=True, help="Private GitHub origin URL without credentials")
    parser.add_argument("--family", required=True, choices=FAMILIES, help="Model family; picks the server recipe")
    parser.add_argument(
        "--group", required=True, help="Unique network group and output name; do not reuse across runs"
    )
    parser.add_argument("--bucket", required=True, help="Existing private HF bucket, OWNER/BUCKET")
    parser.add_argument("--model", help="Merged warm-start checkpoint; defaults to config model_name_or_path")
    parser.add_argument("--model-revision", help="Revision of the starting checkpoint (trainer and servers)")
    parser.add_argument("--namespace", help="HF Jobs namespace")
    parser.add_argument("--trainer-timeout", default="4h", help="HF Jobs timeout of the trainer job")
    parser.add_argument("--server-timeout", default="5h", help="Leave headroom over the trainer's timeout")
    parser.add_argument(
        "--with-hf-secret", action="store_true", help="Pass HF_TOKEN by name for private Hub models/data"
    )
    parser.add_argument(
        "--execute", action="store_true", help="Submit GPU jobs; retain job IDs and cancel rollout jobs when finished"
    )
    kwargs = vars(parser.parse_args())
    execute = kwargs.pop("execute")
    try:
        jobs = build_jobs(**kwargs, require_settings=execute)
    except (OSError, ValueError, YAMLError) as exc:
        parser.error(str(exc))
    if not execute:
        print(json.dumps(jobs, indent=2))
        return
    missing = sorted({secret for job in jobs for secret in job["secret_names"] if not os.environ.get(secret)})
    if missing:
        parser.error(f"export the required secret environment variables: {', '.join(missing)}")
    for job in jobs:
        print(f"Submitting {job['alias']} (keep the job ID to monitor or cancel it)", flush=True)
        subprocess.run(job["argv"], check=True)


if __name__ == "__main__":
    main()
