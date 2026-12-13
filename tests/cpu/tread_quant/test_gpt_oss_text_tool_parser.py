"""The gpt-oss text tool parser on the raw Harmony text real base-model episodes ended on (vLLM stubbed)."""

import importlib.util
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

PLUGIN = Path(__file__).resolve().parents[3] / "docker/vllm/plugins/gpt_oss_text_tool_parser.py"


@dataclass
class _Plain:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class _Manager:
    @staticmethod
    def register_module(_names):
        return lambda cls: cls


@pytest.fixture(scope="module")
def parser_module():
    stubs = {
        "vllm": {},
        "vllm.entrypoints": {},
        "vllm.entrypoints.generate": {},
        "vllm.entrypoints.generate.base": {},
        "vllm.entrypoints.generate.base.protocol": {
            "DeltaMessage": _Plain,
            "ExtractedToolCallInformation": _Plain,
            "FunctionCall": _Plain,
            "ToolCall": _Plain,
        },
        "vllm.entrypoints.openai": {},
        "vllm.entrypoints.openai.chat_completion": {},
        "vllm.entrypoints.openai.chat_completion.protocol": {"ChatCompletionRequest": object},
        "vllm.logger": {"init_logger": logging.getLogger},
        "vllm.tool_parsers": {},
        "vllm.tool_parsers.abstract_tool_parser": {"ToolParser": object, "ToolParserManager": _Manager},
    }
    saved = {name: sys.modules.get(name) for name in stubs}
    for name, attrs in stubs.items():
        module = ModuleType(name)
        module.__dict__.update(attrs)
        sys.modules[name] = module
    try:
        spec = importlib.util.spec_from_file_location("gpt_oss_text_tool_parser_under_test", PLUGIN)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        for name, old in saved.items():
            if old is None:
                del sys.modules[name]
            else:
                sys.modules[name] = old
    return module


def _tool(name, **params):
    return {
        "type": "function",
        "function": {
            "name": name,
            "parameters": {
                "type": "object",
                "properties": {p: {"type": "string"} for p in params},
                "required": [p for p, required in params.items() if required],
            },
        },
    }


REQUEST = SimpleNamespace(
    tools=[
        _tool("run_python", code=True),
        _tool("run_bash_command", command=True),
        _tool("write_file", path=True, content=True),
        _tool("list_files", directory=False),
    ]
)


def _extract(module, text):
    return module.GptOssTextToolParser.__new__(module.GptOssTextToolParser).extract_tool_calls(text, REQUEST)


def _call(module, text):
    out = _extract(module, text)
    assert out.tools_called and len(out.tool_calls) == 1
    function = out.tool_calls[0].function
    return function.name, json.loads(function.arguments)


# Verbatim openings of raw-base episodes (gpt-oss-20b, seed 0) that ended on this text with no tool call.
SOURCE = "import pandas as pd, numpy as np\ndf = pd.read_csv('data/prices.csv')\nprint({'rows': len(df)})\n"


@pytest.mark.parametrize("lead", ["", "commentary "])
def test_unquoted_source_after_the_code_constraint_word_becomes_the_single_string_argument(parser_module, lead):
    name, args = _call(parser_module, f"{lead}to=functions.run_python code{SOURCE}")
    assert (name, args) == ("run_python", {"code": SOURCE})


def test_json_payload_after_the_code_constraint_word_is_still_json(parser_module):
    payload = {"command": "python - <<'PY'\nimport pandas as pd\nPY"}
    name, args = _call(parser_module, "to=functions.run_bash_command code" + json.dumps(payload))
    assert (name, args) == ("run_bash_command", payload)


def test_constraint_glued_to_the_tool_name_is_still_split_off(parser_module):
    assert _call(parser_module, f"to=functions.run_pythoncode{SOURCE}") == ("run_python", {"code": SOURCE})


def test_a_hallucinated_second_call_is_not_part_of_the_payload(parser_module):
    text = f"to=functions.run_python code{SOURCE}to=functions.run_python code2+2"
    assert _call(parser_module, text) == ("run_python", {"code": SOURCE})


@pytest.mark.parametrize(
    "text",
    [
        # Several required parameters: the payload cannot be assigned to one, so nothing is invented.
        "to=functions.write_file code# solution\nimport pandas",
        # JSON cut at the length limit, and the model's own `\"}` closing quote that never ends the string.
        'to=functions.run_bash_command code{"command":"python - <<\'PY\'\\nimport pandas',
        'to=functions.write_file code{"path":"solution.py","content":"import os\\n\\"}',
        "to=functions.run_python code",
    ],
)
def test_unrecoverable_calls_stay_unparsed(parser_module, text):
    out = _extract(parser_module, text)
    assert not out.tools_called and out.tool_calls == [] and out.content == text


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
