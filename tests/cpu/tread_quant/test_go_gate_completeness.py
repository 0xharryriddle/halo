"""A partial or duplicated LFO rerun must not decide the binding gate."""

import pytest

from scripts.tread.evaluate_go_gate import lfo_completeness

IDS = [f"i{n:02d}" for n in range(28)]


def _ep(item: str, index: int, *, variant: str = "trap", valid: bool = True) -> dict:
    ep = {
        "type": "episode",
        "id": item,
        "sample_index": index,
        "info": {"tread_quant_verdict": {"variant": variant}},
        "done": valid,
    }
    if not valid:
        ep["generation_error"] = "infra"
    return ep


def _rows(items: list[str] = IDS, indices: range = range(8), **kwargs) -> list[dict]:
    return [_ep(item, index, **kwargs) for item in items for index in indices]


def test_full_28_by_8_is_complete() -> None:
    report = lfo_completeness(_rows(), _rows())
    assert report["complete"] is True and report["cand_episodes"] == 224 and report["expected_items"] == 28


def test_a_duplicated_sample_index_fails_closed() -> None:
    cand = _rows()
    cand[-1] = _ep(IDS[-1], 0)  # sample 7 replaced by a second sample 0
    report = lfo_completeness(cand, _rows())
    assert report["complete"] is False and report["wrong_index_items"] == 1 and report["wrong_sample_items"] == 0


def test_one_short_item_fails_closed() -> None:
    report = lfo_completeness(_rows()[:-1], _rows())
    assert report["complete"] is False and report["wrong_sample_items"] == 1


def test_dropping_an_item_from_both_arms_fails_without_a_manifest() -> None:
    report = lfo_completeness(_rows(IDS[1:]), _rows(IDS[1:]))
    assert report["complete"] is False and report["expected_items"] == 27


def test_manifest_pins_the_28_ids() -> None:
    report = lfo_completeness(_rows(IDS[:2]), _rows(IDS[:2]), expected_ids=IDS)
    assert report["complete"] is False and report["missing_items"] == 26


def test_invalid_rows_still_count_toward_the_schedule() -> None:
    cand = _rows()
    cand[0] = _ep(IDS[0], 0, valid=False)
    report = lfo_completeness(cand, _rows())
    assert report["complete"] is True and report["invalid_episodes"] == 1


def test_other_variants_do_not_count() -> None:
    cand = [_ep("a", i) for i in range(4)] + [_ep("a", i, variant="clean_twin") for i in range(4, 8)]
    report = lfo_completeness(cand, _rows(["a"], range(4)), samples=4, expected_ids=["a"], declared_items=1)
    assert report["complete"] is True


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
