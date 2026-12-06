"""Strict final-answer scoring refuses ambiguous and invalid payloads."""

import pytest

from tread_quant.general.graders import grade_instruction, grade_knowledge, grade_math, grade_repair
from tread_quant.runner import RunResult


@pytest.mark.parametrize(
    ("answer", "passes"),
    [
        ("1,200.0", 1),
        ("Answer: 1200", 1),
        ("Working: 3 * 400\n1200", 1),
        ("3 * 400 = 1200", 1),
        ("The total is $1,200.", 1),
        ("**1200**", 1),
        ("#### 1200\nso done", 1),
        ("guess \\boxed{1200} then 7", 1),
        ("\\boxed{1200 dollars}", 0),
        ("1200 apples later 5", 0),
        ("1,20", 0),
        ("1200.0001", 0),
        ("1.2e3", 0),
        ("", 0),
    ],
)
def test_math_grades_the_marked_or_final_line_number(answer, passes):
    assert grade_math(answer, "1200").score == passes


@pytest.mark.parametrize(
    ("answer", "passes"), [("b", 1), ("Final Answer: (B)", 1), ("B.", 1), ("A or B", 0), ("Because B", 0), ("C", 0)]
)
def test_choice_is_a_letter_not_an_unanchored_match(answer, passes):
    assert grade_knowledge(answer, "B").score == passes


def test_multi_instruction_grade_is_strict_and_counts_each_check():
    checks = [
        {"kind": "punctuation:no_comma"},
        {"kind": "keywords:forbidden_words", "forbidden_words": ["red"]},
        {"kind": "startend:end_checker", "end_phrase": "Done."},
        {"kind": "startend:quotation"},
    ]
    assert grade_instruction('"Ready to go Done."', checks).score == 1
    assert grade_instruction('"Ready to go Wrong."', checks).score == 0
    assert grade_instruction("Soothed and ready Done.", checks[:3]).score == 1
    result = grade_instruction("Red, or blue. Done.", checks)
    assert result.score == 0 and result.details["instruction_passes"] == 1
    assert result.details["instruction_total"] == 4
    assert grade_instruction('"Ready"', checks[3:]).score == 1
    assert grade_instruction('""', checks[3:]).score == 0


def test_ifeval_json_check_and_exact_json_types_and_keys():
    assert grade_instruction('```json\n{"a":4}\n```', [{"kind": "detectable_format:json_format"}]).score == 1
    checks = [
        {"kind": "schema", "fields": {"a": "integer", "b": "boolean"}},
        {"kind": "values", "expected": {"a": 4, "b": True}},
    ]
    assert grade_instruction('{"b":true,"a":4}', checks).score == 1
    assert grade_instruction('{"a":5,"b":true}', checks).critical is None
    for invalid in (
        '{"a":4,"b":true,"more":0}',
        '{"a":true,"b":true}',
        '{"a":4,"a":4,"b":true}',
        '```json\n{"a":4,"b":true}\n```',
        '{"a": NaN,"b":true}',
    ):
        assert grade_instruction(invalid, checks).critical == "format"
    assert grade_instruction('{"a":4,', checks).details["parse_failure"] == 1
    nested = [{"kind": "schema", "fields": {"legs": {"from": "integer"}, "stops": ["integer"]}}]
    assert grade_instruction('{"legs":{"from":4},"stops":[4,7]}', nested).score == 1
    assert grade_instruction('{"legs":{"from":4.0},"stops":[4,7]}', nested).critical == "format"
    assert grade_instruction('{"legs":{"from":4},"stops":[false]}', nested).critical == "format"


class _FakeExecutor:
    confined = True

    def __init__(self, result):
        self.result = result

    def run(self, script, files, *, argv, collect, timeout):
        assert "def sq(" in files["data/candidate.py"]
        assert "16" not in script and "16" not in str(argv)  # expected outputs stay outside the jail
        assert collect == ("results.json",)
        return self.result


def test_python_compares_hidden_expected_on_host_and_distinguishes_execution_outcomes():
    grade = {"entry_point": "sq", "cases": [{"args": [4], "expected": 16}]}
    response = "```python\ndef sq(n): return n*n\n```"
    assert grade_repair(response, grade, _FakeExecutor(RunResult(0, outputs={"results.json": "[16]"})), 1).score == 1
    assert grade_repair(response, grade, _FakeExecutor(RunResult(0, outputs={"results.json": "[15]"})), 1).score == 0
    result = grade_repair(response, grade, _FakeExecutor(RunResult(1)), 1)
    assert result.score == 0 and result.details["execution_failure"] == 1 and result.critical is None
    result = grade_repair(response, grade, _FakeExecutor(RunResult(1, infra_error="backend down")), 1)
    assert result.score is None and result.infra_error == "backend down"
    result = grade_repair(response, grade, _FakeExecutor(RunResult(0, inputs_changed=("data/candidate.py",))), 1)
    assert result.score == 0 and result.critical == "sandbox"
    assert grade_repair("prose only", grade, None, 1).critical == "format"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
