"""A partial LFO rerun must not decide the binding gate: the intersection would accept one item."""

from scripts.tread.evaluate_go_gate import lfo_completeness


def _ep(item: str, *, variant: str = "trap", valid: bool = True) -> dict:
    ep = {"type": "episode", "id": item, "info": {"tread_quant_verdict": {"variant": variant}}, "done": valid}
    if not valid:
        ep["generation_error"] = "infra"
    return ep


def _rows(items: list[str], samples: int = 8) -> list[dict]:
    return [_ep(i) for i in items for _ in range(samples)]


def test_full_schedule_is_complete() -> None:
    report = lfo_completeness(_rows(["a", "b"]), _rows(["a", "b"]))
    assert report["complete"] is True and report["cand_episodes"] == 16 and report["expected_items"] == 2


def test_one_short_item_fails_closed() -> None:
    cand = _rows(["a", "b"])
    cand.pop()  # b now has 7 samples
    report = lfo_completeness(cand, _rows(["a", "b"]))
    assert report["complete"] is False and report["wrong_sample_items"] == 1


def test_missing_item_and_invalid_rows_are_counted() -> None:
    cand = _rows(["a"], samples=8) + [_ep("a", valid=False)]
    report = lfo_completeness(cand, _rows(["a", "b"]))
    assert report["complete"] is False and report["missing_items"] == 1
    assert report["invalid_episodes"] == 1


def test_other_variants_do_not_count_to_the_schedule() -> None:
    cand = _rows(["a"], samples=4) + [_ep("a", variant="clean_twin") for _ in range(4)]
    report = lfo_completeness(cand, _rows(["a"], samples=4), samples=4)
    assert report["complete"] is True and report["cand_episodes"] == 4
