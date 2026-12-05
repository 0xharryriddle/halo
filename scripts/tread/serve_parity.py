"""Check a running local vLLM server's own prompt IDs and tool parser against Halo's three render paths."""

import argparse
import hashlib
import json
from dataclasses import fields, replace
from datetime import date
from itertools import zip_longest
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import yaml
from transformers import AutoConfig

from halo.configs.grpo_environmental import AsyncRolloutConfig
from halo.data.chat_render import render_chat_template
from halo.data.pipeline.text_rows import render_row_conversation
from halo.environments.episodes.messages import Message, engine_view
from halo.environments.rollout_config import resolve_rollout_stop_token_ids
from halo.environments.rollouts.engine_wire import build_payload, capture_generation_tokens
from halo.environments.rollouts.eval_runner import _written_body_fields
from halo.inference.response import get_finish_reason, get_reasoning_text
from scripts.tread.eval_matrix import (
    HARMONY_DATE,
    HARMONY_TEMPLATE,
    ROOT,
    build_eval_contract,
    eval_env_kwargs,
    harmony_template_for_date,
    schema_sha256,
)
from scripts.tread.export_checkpoint import load_tokenizer
from tread_quant.budgets import TRACK_FAMILIES
from tread_quant.gate_policy import file_sha256, write_receipt
from tread_quant.halo_env import SYSTEM_PROMPT, tool_schemas
from tread_quant.traces import TRACKS, training_messages

_PROBE_PATH = "data/probe.txt"


def first_mismatch(expected, served):
    return next(
        ({"index": i, "expected": a, "served": b} for i, (a, b) in enumerate(zip_longest(expected, served)) if a != b),
        None,
    )


def inspect_tool_turn(choice, family):
    message = choice["message"]
    reasoning = bool((get_reasoning_text(message) or "").strip())
    calls = message.get("tool_calls") or []
    if not isinstance(calls, list):
        raise ValueError("tool_calls must be an array")
    call = calls[0] if len(calls) == 1 and isinstance(calls[0], dict) else {}
    function = call.get("function")
    if not isinstance(function, dict):
        function = {}
    try:
        args = json.loads(function.get("arguments", ""))
    except (ValueError, TypeError):
        args = None
    read = (
        isinstance(call.get("id"), str)
        and bool(call["id"])
        and call.get("type") == "function"
        and function.get("name") == "read_file"
        and args == {"path": _PROBE_PATH}
    )
    visible_thought = "<think>" in (message.get("content") or "")
    return {
        "call_count": len(calls),
        "requested_file_read": read,
        "reasoning_present": reasoning,
        "visible_think_tag": visible_thought,
        "finish_reason": choice.get("finish_reason"),
        "pass": read
        and reasoning == (family == "gpt-oss")
        and not visible_thought
        and choice.get("finish_reason") in {"tool_calls", "stop"},
    }


def _histories():
    opening = [
        Message.system(SYSTEM_PROMPT),
        Message.user(f"Read {_PROBE_PATH} with read_file, then report its contents."),
    ]
    call = {
        "id": "call-0",
        "type": "function",
        "function": {"name": "read_file", "arguments": json.dumps({"path": _PROBE_PATH})},
    }
    after = [
        *opening,
        Message.assistant("", tool_calls=[call], thinking="I need the file's contents."),
        Message.tool("The test value is 17.", "call-0", "read_file"),
    ]
    return {
        "opening": opening,
        "after-tool": after,
        "after-final": [
            *after,
            Message.assistant("The test value is 17.", thinking="The file was read."),
            Message.user("Which tool read the file?"),
        ],
    }


def _view(history, env):
    return [m.to_dict(include_thinking=True) for m in engine_view(history, env.get("carry_reasoning", False))]


def _token_summary(ids):
    return {"count": len(ids), "sha256": hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()}


def _wire_text(tokenizer, payload):
    kwargs = dict(payload.get("chat_template_kwargs") or {})
    if "reasoning_effort" in payload:
        kwargs["reasoning_effort"] = payload["reasoning_effort"]
    return render_chat_template(
        tokenizer, payload["messages"], tools=payload["tools"], add_generation_prompt=True, **kwargs
    )


def local_base_url(value):
    url = urlsplit(value)
    if (
        url.scheme != "http"
        or url.hostname not in {"127.0.0.1", "localhost", "::1"}
        or url.username is not None
        or url.password is not None
        or url.path.rstrip("/") != "/v1"
        or url.query
        or url.fragment
    ):
        raise ValueError("--base-url must be a credential-free loopback HTTP /v1 endpoint")
    return value.rstrip("/")


def measure(args, report):
    base_url = local_base_url(args.base_url)
    family, spec = TRACK_FAMILIES[args.track], TRACKS[args.track]
    cfg = yaml.safe_load(args.online_config.read_bytes())
    if cfg.get("environment_type") != "tread_quant" or cfg.get("rollout_backend") != "vllm":
        raise ValueError("use the Tread-Quant online vLLM training YAML")
    if (
        AutoConfig.from_pretrained(args.tokenizer, local_files_only=True, trust_remote_code=False).model_type
        != spec.model_type
    ):
        raise ValueError("the tokenizer checkpoint's model type does not match --track")
    tokenizer = load_tokenizer(args.tokenizer)
    native_template = tokenizer.chat_template
    if not isinstance(native_template, str) or not native_template:
        raise ValueError("the checkpoint must contain its own chat template")
    harmony = family == "gpt-oss"
    effective = date.fromisoformat(args.harmony_date).isoformat() if harmony else None
    sft_template = Path(spec.chat_template).read_text() if spec.chat_template else native_template
    online_template = (ROOT / cfg["chat_template"]).read_text() if cfg.get("chat_template") else native_template
    eval_template = (ROOT / HARMONY_TEMPLATE).read_text() if harmony else native_template
    templates = {"sft": sft_template, "online": online_template, "evaluation": eval_template}
    if harmony:
        templates = {k: harmony_template_for_date(v, effective) for k, v in templates.items()}
    config_keys = {field.name for field in fields(AsyncRolloutConfig)}
    online_cfg = AsyncRolloutConfig(**{k: v for k, v in cfg.items() if k in config_keys})
    stops = resolve_rollout_stop_token_ids(tokenizer, online_cfg.rollout_stop_tokens)
    online = replace(
        online_cfg.get_rollout_config(stop_token_ids=stops, in_process_group=False),
        capture_token_ids=True,
        model_name=args.model,
    )
    evaluation = AsyncRolloutConfig(**build_eval_contract(family)).get_rollout_config(in_process_group=False)
    online_env = cfg["environment_kwargs"]
    eval_env = eval_env_kwargs(family, Path(online_env["manifest"]), "bubblewrap")
    tools = tool_schemas()
    report.update(
        model=args.model,
        online_config_sha256=file_sha256(args.online_config),
        harmony_date=effective,
        tool_schema_sha256=schema_sha256(tools),
        template_sha256={k: hashlib.sha256(v.encode()).hexdigest() for k, v in templates.items()},
        turns={},
    )
    with httpx.Client(trust_env=False, follow_redirects=False, timeout=online.request_timeout) as client:
        for name, history in _histories().items():
            payload = build_payload(_view(history, online_env), online, online_env.get("reasoning_effort"), tools)
            keywords, nested = _written_body_fields(
                evaluation, eval_env.get("reasoning_effort"), _view(history, eval_env), tools
            )
            eval_payload = {**keywords, **nested}
            sft_history = training_messages(
                [m.to_dict(include_thinking=True) for m in history], drop_reasoning=not harmony
            )
            row = {"messages": [*sft_history, {"role": "assistant", "content": ""}], "tools": tools}
            expected = {}
            for route, template in templates.items():
                tokenizer.chat_template = template
                if route == "sft":
                    text = render_row_conversation(
                        row, tokenizer, "messages", add_generation_prompt=True, tools_field="tools"
                    )
                else:
                    text = _wire_text(tokenizer, payload if route == "online" else eval_payload)
                expected[route] = tokenizer(text, add_special_tokens=False)["input_ids"]
            # Do not send a template override: that would conceal a misconfigured server.
            payload["seed"] = 0
            if name != "opening":
                payload["max_tokens"] = 1
            response = client.post(base_url + "/chat/completions", json=payload)
            response.raise_for_status()
            body = response.json()
            if not isinstance(body, dict) or body.get("model") != args.model:
                raise ValueError(f"{name}: the engine responded with a different model")
            choices = body.get("choices")
            if (
                not isinstance(choices, list)
                or len(choices) != 1
                or not isinstance(choices[0], dict)
                or not isinstance(choices[0].get("message"), dict)
            ):
                raise ValueError(f"{name}: expected exactly one chat-completion message")
            choice = choices[0]
            _, _, served = capture_generation_tokens(choice, body, "vllm")
            if not isinstance(served, list) or not served or any(type(i) is not int or i < 0 for i in served):
                raise ValueError(f"{name}: server returned no valid prompt_token_ids for return_token_ids")
            report["turns"][name] = {
                "served": _token_summary(served),
                "renders": {
                    route: {**_token_summary(ids), "first_mismatch": first_mismatch(ids, served)}
                    for route, ids in expected.items()
                },
            }
            if name == "opening":
                report["tool_turn"] = inspect_tool_turn(
                    {
                        **choice,
                        "finish_reason": get_finish_reason(
                            choice,
                            completion_tokens=(body.get("usage") or {}).get("completion_tokens"),
                            max_tokens=payload["max_tokens"],
                        ),
                    },
                    family,
                )
    return report["tool_turn"]["pass"] and all(
        render["first_mismatch"] is None for turn in report["turns"].values() for render in turn["renders"].values()
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", choices=TRACKS, required=True, help="competition track of the served checkpoint")
    parser.add_argument("--base-url", required=True, help="already-running approved loopback vLLM /v1 endpoint")
    parser.add_argument("--model", required=True, help="exact model name served on that endpoint")
    parser.add_argument("--tokenizer", type=Path, required=True, help="staged checkpoint directory")
    parser.add_argument("--online-config", type=Path, required=True, help="online GRPO YAML whose render is compared")
    parser.add_argument(
        "--harmony-date", default=HARMONY_DATE, help="effective server date, YYYY-MM-DD (GPT-OSS only)"
    )
    parser.add_argument("--out", type=Path, required=True, help="new JSON parity receipt")
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error("--out must be a new receipt")
    report = {"schema": "tread-serve-parity/1", "track": args.track, "verdict": "block"}
    try:
        if measure(args, report):
            report["verdict"] = "pass"
    except (OSError, KeyError, IndexError, ValueError, RuntimeError, httpx.HTTPError) as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    write_receipt(args.out, report)
    return 0 if report["verdict"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
