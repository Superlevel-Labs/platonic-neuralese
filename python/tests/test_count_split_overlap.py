"""The counts of `tools/count_split_overlap.py` on made-up items; no dataset is loaded."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pytest

_PATH = Path(__file__).resolve().parents[2] / "tools" / "count_split_overlap.py"
_SPEC = importlib.util.spec_from_file_location("_count_split_overlap", _PATH)
assert _SPEC is not None and _SPEC.loader is not None
overlap = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = overlap
_SPEC.loader.exec_module(overlap)


def _puzzle(story: str, person: str, target: str, n_names: int = 3) -> dict[str, object]:
    return {
        "inputs": f"{story}. They swap. At the end, {person} has the",
        "target": target,
        "multiple_choice_targets": [f"ball {i}" for i in range(n_names)],
    }


def test_tracking_counts_say_how_much_the_training_answers_give_away() -> None:
    train = [
        _puzzle("One", "Ann", "ball 0"),
        _puzzle("One", "Bob", "ball 1"),
        _puzzle("Two", "Ann", "ball 2"),
    ]
    test = [
        _puzzle("One", "Cal", "ball 2"),  # both other answers are known: one ball is left
        _puzzle("Two", "Bob", "ball 0"),  # one other answer is known: two balls are left
        _puzzle("Three", "Ann", "ball 1"),  # a new story: three balls are left
    ]
    counts = overlap.tracking_counts(train, test)
    assert counts["story_in_training"] == 2
    assert counts["one_answer_left"] == 1
    assert counts["score_guessing"] == pytest.approx(1 / 3)
    assert counts["score_recall_and_guessing"] == pytest.approx((1 + 1 / 2 + 1 / 3) / 3)


def test_tracking_counts_refuse_a_story_in_which_two_people_have_one_object() -> None:
    with pytest.raises(ValueError, match="ERR_ANSWER_REPEATED"):
        overlap.tracking_counts([_puzzle("One", "Ann", "ball 0")], [_puzzle("One", "Bob", "ball 0")])


def test_count_shared_counts_test_items_and_not_keys() -> None:
    assert overlap.count_shared(["a", "a", "b", "c"], ["a", "b", "b"]) == 3
