"""Generate SFT-ready Tread-Quant teacher trajectories; --help documents replay and billing."""

import argparse
import json
import os
import sys
from collections.abc import Iterator
from contextlib import closing, contextmanager
from decimal import Decimal, InvalidOperation
from pathlib import Path

import httpx
from huggingface_hub import try_to_load_from_cache
from openai import OpenAI

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from halo.environments.sandbox.bubblewrap import BubblewrapSandbox  # noqa: E402
from halo.environments.sandbox.local import LocalSubprocessSandbox  # noqa: E402
from tread_quant.halo_env import TreadQuantEnvironment  # noqa: E402
from tread_quant.items import TRAIN  # noqa: E402
from tread_quant.teacher import (  # noqa: E402
    DEFAULT_API_KEY_ENV,
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    MAX_ATTEMPTS,
    MAX_CONCURRENCY,
    STUDENT_MODEL,
    OpenAITransport,
    ReplayTransport,
    TeacherAbort,
    TeacherOptions,
    collect,
    select_items,
)


def _usd(value: str) -> Decimal:
    try:
        return Decimal(value)
    except InvalidOperation:
        raise argparse.ArgumentTypeError("expected a decimal USD amount") from None


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Live runs require --max_usd and both prices, supplied in USD per million tokens for the selected endpoint.\n"
            "The initial reasoning probe is serial. Later requests reserve the endpoint's hard prompt-token bound\n"
            "and maximum completion before dispatch. Unconfirmed requests keep their worst-case cost reserved.\n"
            "Replay reads one Chat Completion object per line in request order and never calls the teacher API.\n"
            "A full run or guarded abort writes teacher_episodes.jsonl and teacher_funnel.json. Convert the accepted\n"
            "teacher_traces.jsonl to SFT rows with python -m tread_quant.traces build --per-item 1 --manifest ... ."
        ),
    )
    parser.add_argument("--out_dir", type=Path, required=True, help="new or empty output directory")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/tread_quant/train.manifest.jsonl"),
        help="trusted train manifest that selects and grades the items",
    )
    parser.add_argument("--split", default=TRAIN, choices=[TRAIN], help="item split; only train is accepted")
    parser.add_argument("--families", nargs="+", help="space- or comma-separated family names; default: all eligible")
    parser.add_argument("--max_items", type=int, default=1, help="select the first N eligible manifest items")
    parser.add_argument(
        "--attempts_per_item",
        type=int,
        default=1,
        choices=range(1, MAX_ATTEMPTS + 1),
        help="teacher episodes per item; stops at the first accepted trace",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        choices=range(1, MAX_CONCURRENCY + 1),
        help="maximum concurrent HTTP requests after the serial reasoning probe; ordered JSONL replay stays serial",
    )
    parser.add_argument("--max_usd", type=_usd, help="maximum billed plus reserved USD")
    parser.add_argument(
        "--prompt_token_bound", type=int, help="endpoint's hard prompt ceiling; defaults to GPT-OSS context"
    )
    parser.add_argument("--price_in_per_m", type=_usd, help="USD per million prompt tokens, before caching discounts")
    parser.add_argument("--price_out_per_m", type=_usd, help="USD per million completion tokens, including reasoning")
    parser.add_argument("--base_url", default=DEFAULT_BASE_URL, help="OpenAI-compatible API root; override for vLLM")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="teacher model ID at the API")
    parser.add_argument("--api_key_env", default=DEFAULT_API_KEY_ENV, help="environment variable NAME, not the key")
    parser.add_argument("--dry_run", action="store_true", help="offline only; requires --replay PATH")
    parser.add_argument("--replay", type=Path, help="offline Chat Completion JSONL (implies --dry_run)")
    parser.add_argument(
        "--reasoning_effort",
        choices=("low", "medium", "high"),
        default="medium",
        help="gpt-oss reasoning effort sent with each request",
    )
    parser.add_argument("--probe_responses", type=int, default=3, help="initial responses that must contain reasoning")
    parser.add_argument(
        "--tokenizer", type=Path, help=f"local {STUDENT_MODEL} tokenizer snapshot; defaults to HF cache"
    )
    parser.add_argument(
        "--sandbox",
        choices=("bubblewrap", "modal"),
        default="bubblewrap",
        help="tool sandbox for model output: bubblewrap (root only) or isolated Modal sandboxes",
    )
    parser.add_argument(
        "--trusted_local_replay",
        action="store_true",
        help="only with --replay, allow unconfined tools for replay code you trust",
    )
    return parser


def _tokenizer(path: Path | None) -> Path:
    if path is not None:
        return path
    cached = try_to_load_from_cache(STUDENT_MODEL, "tokenizer.json")
    if not isinstance(cached, str):
        raise ValueError(f"Supply --tokenizer with a local {STUDENT_MODEL} snapshot; nothing is downloaded")
    return Path(cached).parent


def _deployment(http: httpx.Client, base_url: str, secret: str, model: str) -> dict:
    """The provider's model entry (creation stamp, quantization, regions, prices): the closest exposed revision."""
    reply = http.get(
        base_url.rstrip("/") + "/models", params={"verbose": "true"}, headers={"Authorization": f"Bearer {secret}"}
    )
    reply.raise_for_status()
    entries = [m for m in reply.json().get("data", []) if m.get("id") == model]
    if len(entries) != 1:
        raise ValueError(f"The endpoint does not list exactly one {model!r}")
    # `created` is re-stamped on every listing; the rest (quantization, regions, prices, limits) identifies the
    # deployment, together with each response's system_fingerprint.
    return {key: value for key, value in entries[0].items() if key != "created"}


@contextmanager
def _environment(
    manifest: Path, effort: str, *, trusted_local: bool, sandbox: str = "bubblewrap"
) -> Iterator[TreadQuantEnvironment]:
    # Do not inherit remote sandbox settings or permit host execution for live model output. Bubblewrap needs root;
    # a non-root host runs model tools in isolated Modal sandboxes that the environment builds with the same pinned
    # NumPy/pandas image as the evaluator, while grading stays in the confined local jail.
    common = {
        "manifest": str(manifest),
        "reasoning_effort": effort,
        # The gpt-oss eval contract the matched teacher screen passed under (eval_matrix.eval_env_kwargs).
        "carry_reasoning": "current_turn",
        "grader_backend": "local" if trusted_local else "auto",
        "allow_unconfined_grader": trusted_local,
    }
    if sandbox == "modal" and not trusted_local:
        env = TreadQuantEnvironment(sandbox_backend="modal", **common)
        try:
            yield env
        finally:
            env.close()
        return
    with closing(LocalSubprocessSandbox() if trusted_local else BubblewrapSandbox()) as executor:
        yield TreadQuantEnvironment(sandbox=executor, **common)


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if (args.dry_run or args.trusted_local_replay) and args.replay is None:
        parser.error("--dry_run and --trusted_local_replay require --replay PATH")
    live = args.replay is None
    secret = os.environ.get(args.api_key_env, "") if live else ""
    families = [family for part in (args.families or []) for family in part.split(",")]
    try:
        items = select_items(args.manifest, split=args.split, families=families, max_items=args.max_items)
        options = TeacherOptions(
            tokenizer=_tokenizer(args.tokenizer),
            model=args.model,
            base_url=args.base_url,
            api_key_env=args.api_key_env,
            reasoning_effort=args.reasoning_effort,
            probe_responses=args.probe_responses,
            attempts_per_item=args.attempts_per_item,
            concurrency=args.concurrency,
            max_usd=args.max_usd,
            price_in_per_m=args.price_in_per_m,
            price_out_per_m=args.price_out_per_m,
            prompt_token_bound=args.prompt_token_bound,
        )
        options.validate(live=live)
        if live and not secret:
            raise ValueError("Set the environment variable named by --api_key_env before a live run")
        if args.replay is not None:
            with (
                closing(ReplayTransport(args.replay)) as transport,
                _environment(
                    args.manifest, args.reasoning_effort, trusted_local=args.trusted_local_replay, sandbox=args.sandbox
                ) as env,
            ):
                collect(transport, env, items, args.out_dir, options)
        else:
            with (
                httpx.Client(follow_redirects=False, trust_env=False, timeout=180.0) as http,
                OpenAI(base_url=args.base_url, api_key=secret, max_retries=0, http_client=http) as sdk,
                _environment(args.manifest, args.reasoning_effort, trusted_local=False, sandbox=args.sandbox) as env,
            ):
                before = _deployment(http, args.base_url, secret, args.model)
                collect(OpenAITransport(sdk), env, items, args.out_dir, options)
                after = _deployment(http, args.base_url, secret, args.model)
                record = {"schema": "tread-teacher-deployment/1", "before": before, "after": after}
                (args.out_dir / "teacher_deployment.json").write_text(json.dumps(record, indent=2, sort_keys=True))
                if before != after:
                    raise ValueError("The hosted teacher deployment changed during collection; traces are not bound")
    except (ValueError, OSError, RuntimeError) as exc:
        message = str(exc)
        for value in (secret, os.environ.get(args.api_key_env, "")):
            if value:
                message = message.replace(value, "[redacted]")
        print(f"Teacher collection stopped: {message}", file=sys.stderr)
        return 1 if isinstance(exc, TeacherAbort) else 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
