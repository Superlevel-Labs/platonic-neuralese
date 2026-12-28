"""Tests for experiment 4b: object tracking with every story on one side of the split."""

from __future__ import annotations

import contextlib
import copy
import functools
import hashlib
import itertools
import json
from pathlib import Path
import platform
import random
import shutil
import subprocess
import sys
from types import SimpleNamespace
from typing import Any, NamedTuple

import numpy as np
import pytest
from scipy import stats

from experiments.v2 import exp4_peft_lora_rollouts_and_moe as exp4
from experiments.v2 import exp4b_object_tracking_by_story as by_story
from experiments.v2.datasets_v2 import _stratified_three_way_indices
from platonic.stats_and_provenance import clopper_pearson_ci, scan_for_outcome_guards, seed_rate_student_t_ci

REPO_ROOT = Path(__file__).resolve().parents[2]
PUBLISHED = REPO_ROOT / "results" / "v2" / "peft_lora_rollouts_and_moe.json"

PEOPLE = ("Alice", "Bob", "Claire", "Dave", "Eve", "Fred", "Gertrude")
COLOURS = ("black", "blue", "brown", "green", "orange", "pink", "purple", "red", "white", "yellow")
BOOKS = ("Catch-22", "Dune", "Emma", "Frankenstein", "Hamlet", "Lolita", "Moby Dick", "The Odyssey", "Ulysses")
SIDES = ("train", "val", "test")


def _listing(parts: list[str]) -> str:
    return ", ".join(parts[:-1]) + ", and " + parts[-1]


def _questions_of_one_story(
    n_people: int, things: list[str], swaps: list[tuple[int, int]], books: bool
) -> list[dict[str, Any]]:
    """All questions about one story, in the wording of the data set."""
    names = PEOPLE[:n_people]
    if books:
        opening = f"{_listing(list(names))} are friends and avid readers who occasionally trade books. "
        opening += "At the start of the semester, they each buy one new book: "
        opening += _listing([f"{a} gets {t}" for a, t in zip(names, things)])
        opening += ". \n\nAs the semester proceeds, they start trading around the new books. "
        what, ending, choices = "books", "At the end of the semester, {} has", [f"{t}." for t in things]
    else:
        opening = f"{_listing(list(names))} are playing a game. "
        opening += "At the start of the game, they are each holding a ball: "
        opening += _listing([f"{a} has a {t} ball" for a, t in zip(names, things)])
        opening += ". \n\nAs the game progresses, pairs of players trade balls. "
        what, ending, choices = "balls", "At the end of the game, {} has the", [f"{t} ball." for t in things]
    words = ["First", *["Then"] * (len(swaps) - 2), "Finally"]
    moves = " ".join(f"{w}, {names[i]} and {names[j]} swap {what}." for w, (i, j) in zip(words, swaps))
    holds = list(range(n_people))
    for i, j in swaps:
        holds[i], holds[j] = holds[j], holds[i]
    return [
        {
            "inputs": f"{opening}{moves} {ending.format(name)}",
            "targets": [choices[holds[p]]],
            "target": choices[holds[p]],
            "multiple_choice_targets": list(choices),
            "multiple_choice_scores": [int(c == holds[p]) for c in range(n_people)],
        }
        for p, name in enumerate(names)
    ]


def _number_the_rows(questions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{**q, "item_id": f"q{i}"} for i, q in enumerate(questions)]


def _data_set(stories_per_size: int = 250, seed: int = 7) -> list[dict[str, Any]]:
    """As many stories with 3, 5 and 7 people as asked for, one question per person, rows mixed."""
    rng = random.Random(seed)
    questions: list[dict[str, Any]] = []
    for n_people in (3, 5, 7):
        seen: set[tuple[Any, ...]] = set()
        while len(seen) < stories_per_size:
            books = bool(len(seen) % 2)
            things = rng.sample(BOOKS if books else COLOURS, n_people)
            swaps = [tuple(rng.sample(range(n_people), 2)) for _ in range(n_people)]
            puzzle = (tuple(things), tuple(tuple(sorted(s)) for s in swaps))
            if puzzle in seen:
                continue
            seen.add(puzzle)
            questions += _questions_of_one_story(n_people, things, swaps, books)
    rng.shuffle(questions)
    return _number_the_rows(questions)


@pytest.fixture(scope="module")
def data_set() -> list[dict[str, Any]]:
    return _data_set()


def _story_text(question: dict[str, Any]) -> str:
    """The puzzle without its last sentence, which is the question."""
    return question["inputs"].rpartition(". ")[0]


def _people_count(question: dict[str, Any]) -> int:
    return len(question["multiple_choice_targets"])


def _moves(question: dict[str, Any]) -> list[list[str]]:
    """Who swaps with whom, in the order of the text."""
    return [m.split(", ")[1].split(" swap ")[0].split(" and ") for m in question["inputs"].split(". ") if " swap " in m]


# The groups of `accuracy_by_needed_swaps`: how many people, how many swaps.
NEEDED_SWAPS: dict[str, tuple[tuple[int, ...], range]] = {
    "up_to_1": ((5, 7), range(2)),
    "2": ((5, 7), range(2, 3)),
    "3_or_more": ((5, 7), range(3, 8)),
    "3_or_more_5_people": ((5,), range(3, 8)),
    "3_or_more_7_people": ((7,), range(3, 8)),
}


def _needed_swaps(question: dict[str, Any]) -> int:
    """How often the thing that is the answer changes hands, followed from the start to the end."""
    holder = PEOPLE[question["multiple_choice_targets"].index(question["target"])]
    changes = 0
    for pair in _moves(question):
        if holder in pair:
            holder, changes = pair[1 - pair.index(holder)], changes + 1
    return changes


@pytest.mark.parametrize("tier", ["local", "frontier"])
def test_every_story_is_on_one_side_only(data_set: list[dict[str, Any]], tier: str) -> None:
    split = by_story.split_by_story(data_set, tier)
    stories = {side: {_story_text(q) for q in split[side]} for side in SIDES}
    assert stories["train"] and stories["val"] and stories["test"]
    assert not stories["train"] & stories["val"]
    assert not stories["train"] & stories["test"]
    assert not stories["val"] & stories["test"]


@pytest.mark.parametrize(
    ("tier", "sizes"),
    [("local", {"train": 600, "val": 100, "test": 250}), ("frontier", {"train": 2700, "val": 300, "test": 750})],
)
def test_each_side_has_as_many_questions_as_in_experiment_4(
    data_set: list[dict[str, Any]], tier: str, sizes: dict[str, int]
) -> None:
    split = by_story.split_by_story(data_set, tier)
    for side, n_questions in sizes.items():
        assert len(split[side]) == n_questions
        assert len({q["item_id"] for q in split[side]}) == n_questions
        for n_people in (3, 5, 7):
            share = sum(_people_count(q) == n_people for q in split[side])
            assert abs(share - n_questions * n_people / 15) < 1


def test_the_large_test_part_asks_about_every_person_of_its_stories(data_set: list[dict[str, Any]]) -> None:
    split = by_story.split_by_story(data_set, "frontier")
    asked: dict[str, int] = {}
    for q in split["test"]:
        asked[_story_text(q)] = asked.get(_story_text(q), 0) + 1
    assert len(asked) == 150
    assert all(asked[_story_text(q)] == _people_count(q) for q in split["test"])


def test_the_small_tier_draws_from_the_sides_of_the_large_tier(data_set: list[dict[str, Any]]) -> None:
    small, large = (by_story.split_by_story(data_set, tier) for tier in ("local", "frontier"))
    for side in SIDES:
        assert {q["item_id"] for q in small[side]} < {q["item_id"] for q in large[side]}


@pytest.mark.parametrize("tier", ["local", "frontier"])
def test_the_order_of_the_rows_does_not_matter(data_set: list[dict[str, Any]], tier: str) -> None:
    turned = by_story.split_by_story(list(reversed(data_set)), tier)
    assert turned == by_story.split_by_story(data_set, tier)


@pytest.mark.parametrize("tier", ["local", "frontier"])
def test_training_and_validation_questions_are_in_a_mixed_order(data_set: list[dict[str, Any]], tier: str) -> None:
    """As in experiment 4, which takes the step of the 6-bit rounding from the first 64 training questions."""
    split = by_story.split_by_story(data_set, tier)
    for side in ("train", "val"):
        assert {_people_count(q) for q in split[side][:32]} == {3, 5, 7}


@pytest.mark.parametrize(
    ("tier", "digest"),
    [
        ("local", "e0bbdba9398237a71b6fc13300c155c23ec1a92104c01541e6764c15c3654457"),
        ("frontier", "99a7ac37ef34582c3c7188237261253f206e274e3cc7625a5e495eed5ca59348"),
    ],
)
def test_the_split_stays_as_it_is(data_set: list[dict[str, Any]], tier: str, digest: str) -> None:
    """The documents give numbers about the split of the real data. Another rule would make them wrong."""
    assert _digest(by_story.split_by_story(data_set, tier)) == digest


def test_a_story_told_in_other_words_stays_in_training(data_set: list[dict[str, Any]]) -> None:
    """Two stories of the real data differ from another story only in the order of the names."""
    before = by_story.split_by_story(data_set, "frontier")
    told = next(q for q in before["test"] if _people_count(q) == 3)
    first_swap = _story_text(told).split("First, ")[1].split(" swap ")[0]
    a, b = first_swap.split(" and ")
    dropped = next(_story_text(q) for q in before["val"] if _people_count(q) == 3)
    original = [q for q in data_set if _story_text(q) == _story_text(told)]
    reworded = [
        {**q, "inputs": q["inputs"].replace(f"First, {a} and {b} swap", f"First, {b} and {a} swap")} for q in original
    ]
    assert reworded[0]["inputs"] != original[0]["inputs"]
    mixed = _number_the_rows([q for q in data_set if _story_text(q) != dropped] + reworded)

    after = by_story.split_by_story(mixed, "frontier")
    in_training = {_story_text(q) for q in after["train"]}
    assert {_story_text(original[0]), _story_text(reworded[0])} <= in_training


def _with_wrong_answer(questions: list[dict[str, Any]]) -> None:
    choices = questions[0]["multiple_choice_targets"]
    questions[0]["target"] = choices[(choices.index(questions[0]["target"]) + 1) % len(choices)]


def _with_missing_question(questions: list[dict[str, Any]]) -> None:
    del questions[0]


def _with_repeated_question(questions: list[dict[str, Any]]) -> None:
    twin = next(i for i, q in enumerate(questions[1:], 1) if _story_text(q) == _story_text(questions[0]))
    questions[twin] = {**questions[0], "item_id": questions[twin]["item_id"]}


def _with_unknown_wording(questions: list[dict[str, Any]]) -> None:
    questions[0]["inputs"] = questions[0]["inputs"].replace(" swap ", " exchange ")


def _with_a_story_too_few(questions: list[dict[str, Any]]) -> None:
    gone = _story_text(questions[0])
    questions[:] = [q for q in questions if _story_text(q) != gone]


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (_with_wrong_answer, "ERR_UNREADABLE_PUZZLE"),
        (_with_unknown_wording, "ERR_UNREADABLE_PUZZLE"),
        (_with_missing_question, "ERR_INCOMPLETE_STORY"),
        (_with_repeated_question, "ERR_INCOMPLETE_STORY"),
        (_with_a_story_too_few, "ERR_STORY_COUNT"),
    ],
)
def test_data_of_another_form_is_refused(data_set: list[dict[str, Any]], damage: Any, message: str) -> None:
    damaged = copy.deepcopy(data_set)
    damage(damaged)
    with pytest.raises(ValueError, match=message):
        by_story.split_by_story(damaged, "frontier")


@pytest.mark.parametrize("move", ["swap books", "swap their gifts", "switch partners", "trade positions"])
def test_every_wording_of_a_swap_is_read(data_set: list[dict[str, Any]], move: str) -> None:
    """The five settings of the stories use three verbs."""
    question = next(q for q in data_set if " swap balls." in q["inputs"])
    reworded = {**question, "inputs": question["inputs"].replace(" swap balls.", f" {move}.")}
    assert by_story.read_puzzle(reworded)[1:] == by_story.read_puzzle(question)[1:]


def test_the_record_of_the_split_says_what_is_on_each_side(data_set: list[dict[str, Any]]) -> None:
    split = by_story.split_by_story(data_set, "local")
    record = by_story.describe_split(split)
    assert record["seed"] == by_story.SPLIT_SEED
    assert record["questions"] == {"train": 600, "val": 100, "test": 250}
    assert record["stories"] == {side: len({_story_text(q) for q in split[side]}) for side in SIDES}


def test_the_record_gives_people_swaps_and_story_of_each_test_question(data_set: list[dict[str, Any]]) -> None:
    """With these three lists the stored answers can be analysed again without the data set."""
    split = by_story.split_by_story(data_set, "local")
    record = by_story.describe_split(split)
    assert record["test_people"] == "".join(str(_people_count(q)) for q in split["test"])
    assert record["test_needed_swaps"] == "".join(str(_needed_swaps(q)) for q in split["test"])
    numbers = record["test_story_numbers"].split(" ")
    assert len(numbers) == 250
    pairs = set(zip(numbers, (_story_text(q) for q in split["test"])))
    assert len(pairs) == len(set(numbers)) == record["stories"]["test"]


def test_the_record_counts_test_stories_with_a_known_swap_sequence(data_set: list[dict[str, Any]]) -> None:
    """With three people there are few different swap sequences, so a new story repeats an old one."""

    def swap_sequence(question: dict[str, Any]) -> tuple[frozenset[str], ...]:
        return tuple(frozenset(pair) for pair in _moves(question))

    split = by_story.split_by_story(data_set, "frontier")
    known = {(_people_count(q), swap_sequence(q)) for q in split["train"]}
    expected = {"3": 0, "5": 0, "7": 0}
    for text in {_story_text(q) for q in split["test"]}:
        q = next(q for q in split["test"] if _story_text(q) == text)
        expected[str(_people_count(q))] += (_people_count(q), swap_sequence(q)) in known
    assert expected["3"] > 0
    assert by_story.describe_split(split)["test_stories_with_a_swap_sequence_from_training"] == expected


def test_the_record_scores_a_shortcut_that_uses_one_swap_only(data_set: list[dict[str, Any]]) -> None:
    """The asked person gets what the partner of their last swap had at the start."""

    def shortcut(question: dict[str, Any]) -> str:
        opening, moves = question["inputs"].split("First, ")
        asked = moves.rpartition(". ")[2].split(" has")[0].split(", ")[1]
        partner = asked
        for move in moves.split(". ")[:-1]:
            pair = move.removeprefix("Then, ").removeprefix("Finally, ").split(" swap ")[0].split(" and ")
            if asked in pair:
                partner = pair[1 - pair.index(asked)]
        names = PEOPLE[: _people_count(question)]
        assert all(name in opening for name in names)
        return question["multiple_choice_targets"][names.index(partner)]

    split = by_story.split_by_story(data_set, "local")
    hits = "".join("01"[shortcut(q) == q["target"]] for q in split["test"])
    record = by_story.describe_split(split)["last_swap_rule"]
    assert record["test_hits"] == hits
    puzzles = [by_story.read_puzzle(q) for q in split["test"]]
    assert record["accuracy_by_people"] == by_story.accuracy_by_people([hits], puzzles)
    assert 0.2 < record["accuracy_by_people"]["7"]["rate"] < 0.6


def _digest(split: dict[str, list[dict[str, Any]]]) -> str:
    return by_story.describe_split(split)["sha256"]


def test_the_digest_of_the_split_changes_when_a_question_moves(data_set: list[dict[str, Any]]) -> None:
    split = by_story.split_by_story(data_set, "local")
    moved = {side: list(split[side]) for side in SIDES}
    moved["train"].append(moved["val"].pop())
    turned = {**split, "test": split["test"][::-1]}
    assert len(_digest(split)) == 64
    assert len({_digest(split), _digest(moved), _digest(turned)}) == 3


def test_the_digest_of_the_split_does_not_depend_on_row_numbers(data_set: list[dict[str, Any]]) -> None:
    """The row numbers of the real data are not unique: they start again for each number of people."""
    split = by_story.split_by_story(data_set, "local")
    renamed = {side: [{**q, "item_id": "same"} for q in split[side]] for side in SIDES}
    assert _digest(renamed) == _digest(split)


# ---------------------------------------------------------------------------
# Accuracy with the story as the unit
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def puzzles(data_set: list[dict[str, Any]]) -> list[by_story.Puzzle]:
    return [by_story.read_puzzle(q) for q in by_story.split_by_story(data_set, "frontier")["test"]]


def _by_story(puzzles: list[by_story.Puzzle], right: Any) -> str:
    """A string of hits: `right(number of the story, place of the question in it)`."""
    seen: dict[str, list[int]] = {}
    out = []
    for p in puzzles:
        number, place = seen.setdefault(p.story, [len(seen), 0])
        out.append("01"[bool(right(number, place))])
        seen[p.story][1] += 1
    return "".join(out)


def test_accuracy_is_given_for_all_questions_and_each_number_of_people(puzzles: list[by_story.Puzzle]) -> None:
    only_small = "".join("1" if len(p.things) == 3 else "0" for p in puzzles)
    result = by_story.accuracy_by_people([only_small, "0" * 750], puzzles)
    assert list(result) == ["all", "3", "5", "7"]
    assert {name: r["rate"] for name, r in result.items()} == {"all": 0.1, "3": 0.5, "5": 0.0, "7": 0.0}
    assert {r["n_runs"] for r in result.values()} == {2}
    assert {name: (r["n_questions"], r["n_stories"]) for name, r in result.items()} == {
        "all": (750, 150),
        "3": (150, 50),
        "5": (250, 50),
        "7": (350, 50),
    }


def test_accuracy_is_given_by_the_number_of_swaps_that_an_answer_needs(data_set: list[dict[str, Any]]) -> None:
    """For five and seven people only: with three people nearly every order of swaps is known from the training."""
    questions = by_story.split_by_story(data_set, "frontier")["test"]
    puzzles = [by_story.read_puzzle(q) for q in questions]
    for name, (people, numbers) in NEEDED_SWAPS.items():
        right = "".join("01"[_people_count(q) in people and _needed_swaps(q) in numbers] for q in questions)
        result = by_story.accuracy_by_needed_swaps([right], puzzles)
        assert list(result) == list(NEEDED_SWAPS)
        # All answers of the group are right, and it has as many questions as there are right answers.
        assert (result[name]["rate"], result[name]["n_questions"]) == (1.0, right.count("1"))


def test_the_interval_is_wider_when_the_answers_about_a_story_agree(puzzles: list[by_story.Puzzle]) -> None:
    """Half of the stories all right says less than half of the answers right in every story."""
    whole_stories = _by_story(puzzles, lambda story, place: story % 2)
    mixed = "".join(str(i % 2) for i in range(750))
    whole, spread = (by_story.accuracy_by_people([h], puzzles)["7"] for h in (whole_stories, mixed))
    assert whole["rate"] == spread["rate"] == 0.5
    # 50 stories that are right or wrong as a whole: half-width 2.01 * sqrt(0.25 / 49).
    assert whole["ci_high"] - whole["rate"] == pytest.approx(0.1436, abs=0.0002)
    assert spread["ci_high"] - spread["rate"] < 0.06


@pytest.mark.parametrize("hits", ["0" + "1" * 749, "1" + "0" * 749])
def test_the_interval_stays_between_0_and_1(puzzles: list[by_story.Puzzle], hits: str) -> None:
    for result in by_story.accuracy_by_people([hits], puzzles).values():
        assert 0 <= result["ci_low"] < result["ci_high"] <= 1


@pytest.mark.parametrize("every", [1, 3])
def test_the_interval_contains_that_of_the_published_rule(puzzles: list[by_story.Puzzle], every: int) -> None:
    hits = ["".join("1" if (i + seed) % every == 0 else "0" for i in range(750)) for seed in range(3)]
    ours = by_story.accuracy_by_people(hits, puzzles)["all"]
    published = seed_rate_student_t_ci([{"k": h.count("1"), "n": 750} for h in hits])
    assert ours["rate"] == pytest.approx(published["rate"])
    assert ours["ci_low"] <= published["ci_low"] < published["ci_high"] <= ours["ci_high"]


@pytest.mark.parametrize("tier", ["local", "frontier"])
def test_the_interval_agrees_with_a_separate_calculation(data_set: list[dict[str, Any]], tier: str) -> None:
    """Three runs in which the answers about a story mostly agree. In the small tier stories are incomplete."""
    questions = by_story.split_by_story(data_set, tier)["test"]
    puzzles = [by_story.read_puzzle(q) for q in questions]
    rng = np.random.default_rng(3)
    ease = {p.story: rng.choice([0.05, 0.95]) for p in puzzles}
    hits = ["".join("01"[int(rng.random() < ease[p.story])] for p in puzzles) for _ in range(3)]
    people = [_people_count(q) for q in questions]
    needed = [_needed_swaps(q) for q in questions]
    groups = {"all": range(len(questions))} | {str(n): [i for i, m in enumerate(people) if m == n] for n in (3, 5, 7)}
    results = by_story.accuracy_by_people(hits, puzzles)
    assert list(results) == list(groups)
    for name, (of_people, numbers) in NEEDED_SWAPS.items():
        groups[name] = [i for i, (m, n) in enumerate(zip(people, needed)) if m in of_people and n in numbers]
    results |= by_story.accuracy_by_needed_swaps(hits, puzzles)
    assert list(results) == list(groups)
    for name, result in results.items():
        rows = groups[name]
        rate = sum(int(h[i]) for h in hits for i in rows) / (3 * len(rows))
        sums: dict[tuple[int, str], float] = {}
        for i in rows:
            story = (len(puzzles[i].things), puzzles[i].story)
            sums[story] = sums.get(story, 0.0) + sum(int(h[i]) for h in hits) / 3 - rate
        sizes = {size for size, _ in sums}
        parts = [[total for (size, _), total in sums.items() if size == wanted] for wanted in sizes]
        spread = sum(len(part) * np.var(part, ddof=1) for part in parts) ** 0.5 / len(rows)
        half_width = stats.t.ppf(0.975, len(sums) - len(sizes)) * spread
        rule = seed_rate_student_t_ci([{"k": sum(int(h[i]) for i in rows), "n": len(rows)} for h in hits])
        ends = min(rule["ci_low"], rate - half_width), max(rule["ci_high"], rate + half_width)
        assert (result["rate"], result["ci_low"], result["ci_high"]) == pytest.approx((rate, *ends), rel=1e-9)
        assert (result["n_questions"], result["n_stories"], result["n_runs"]) == (len(rows), len(sums), 3)
        assert name != "all" or ends == (rate - half_width, rate + half_width)


@pytest.mark.parametrize("right", ["0", "1"])
def test_if_all_answers_are_right_or_all_wrong_each_story_counts_once(
    puzzles: list[by_story.Puzzle], right: str
) -> None:
    """Then nothing shows how far the answers about one story agree."""
    result = by_story.accuracy_by_people([right * 750] * 3, puzzles)
    for name, n_stories in (("all", 150), ("3", 50)):
        expected = clopper_pearson_ci(int(right) * n_stories, n_stories)
        for key in ("rate", "ci_low", "ci_high"):
            assert result[name][key] == pytest.approx(expected[key])


# ---------------------------------------------------------------------------
# The gsm8k numbers of experiment 4
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model_id", ["Qwen/Qwen3-4B", "Qwen/Qwen3-14B"])
def test_the_published_gsm8k_record_is_taken_over_unchanged(model_id: str) -> None:
    record = by_story.published_gsm8k_record(model_id)
    source = record.pop("taken_over_from")
    assert source["path"] == "results/v2/peft_lora_rollouts_and_moe.json"
    assert source["sha256"] == hashlib.sha256(PUBLISHED.read_bytes()).hexdigest()
    there = json.loads(PUBLISHED.read_bytes())
    model = there["coconut_peft_lora"]["models"][source["model_index"]]
    assert model["model_id"] == model_id
    assert record == model["tasks"][source["task_index"]]
    assert record["task"] == "gsm8k"


def test_a_model_without_published_gsm8k_numbers_is_refused() -> None:
    with pytest.raises(RuntimeError, match="ERR_NO_PUBLISHED_GSM8K"):
        by_story.published_gsm8k_record("Qwen/Qwen3-8B")


# ---------------------------------------------------------------------------
# Saved runs and results files
# ---------------------------------------------------------------------------

BASELINE = by_story.RUNS[0]
TRAINED = by_story.RUNS[1:]


def test_every_run_is_planned_once_and_the_main_ones_come_first() -> None:
    assert BASELINE.name == "discrete_cot"
    assert sorted(TRAINED) == sorted(
        (arm, quant, seed)
        for arm in exp4.DEFAULT_LATENT_ARMS
        for quant in exp4.DEFAULT_QUANT_MODES
        for seed in exp4.DEFAULT_SEEDS
    )
    assert [r.name for r in TRAINED[:3]] == [f"unconstrained_lora__unquantized__s{s}" for s in (2026, 2027, 2028)]
    assert [r.quant_mode for r in TRAINED] == ["unquantized"] * 15 + ["q_ste_6bit"] * 15
    assert len({r.name for r in by_story.RUNS}) == 31


def _made_up_record(run: Any, tier: str, split: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """What a run saves: made-up answers, and the published numbers for everything else."""
    models = json.loads(PUBLISHED.read_bytes())["coconut_peft_lora"]["models"]
    task = models[("local", "frontier").index(tier)]["tasks"][1]
    n_test, rng = len(split["test"]), random.Random(f"{tier} {run.name}")

    def answers() -> str:
        return "".join(rng.choice("0111") for _ in range(n_test))

    measured = {"seconds": 1.0, "model_revisions": {}, "made_on": {}}
    if run == BASELINE:
        hits = answers()
        accuracy = clopper_pearson_ci(hits.count("1"), n_test)
        return {**task["discrete_cot"], "test_accuracy": accuracy, "test_hits": hits, "answers": ["text"], **measured}
    arm = next(a for a in task["latent_arms"] if (a["arm"], a["quant_mode"]) == run[:2])
    hits_by_horizon = {str(h): answers() for h in exp4.DEFAULT_HORIZONS}
    return {
        **next(s for s in arm["per_seed"] if s["seed"] == run.seed),
        "test_acc_by_horizon": {h: clopper_pearson_ci(t.count("1"), n_test) for h, t in hits_by_horizon.items()},
        "test_hits_by_horizon": hits_by_horizon,
        "answers": {h: ["text"] for h in hits_by_horizon},
        "emb_rms": 1.0,
        "weights_sha256": "0" * 64,
        **measured,
    }


def _load_from_memory(data_set: list[dict[str, Any]], patch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Replace the two downloads by data with the digests that experiment 4 recorded."""
    digests = json.loads(PUBLISHED.read_bytes())["provenance"]["dataset_hashes"]
    tracking = {
        "repo_id": "tasksource/bigbench",
        "train": data_set[:3000],
        "validation": data_set[3000:],
        "dataset_hash": digests["tasksource/bigbench"],
    }
    pku = {"dataset_hash": digests["PKU-Alignment/PKU-SafeRLHF"]}

    def load_pku(**given: int) -> dict[str, Any]:
        assert given == {"n_total": 2000, "n_seeds": 5, "base_seed": 2026}, "not the items of experiment 4"
        return pku

    patch.setattr(by_story, "load_bigbench_shuffled_objects", lambda: tracking)
    patch.setattr(by_story, "load_pku_saferlhf_splits", load_pku)
    return {"tracking": tracking, "pku": pku}


@pytest.fixture
def loaders(data_set: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    return _load_from_memory(data_set, monkeypatch)


@pytest.fixture(scope="module")
def stamp() -> dict[str, Any]:
    """What a process notes about the code when it starts on a clean working tree."""
    noted = by_story.build_cache_sidecar_provenance(Path(by_story.__file__), repo_root=REPO_ROOT)
    return {**noted, "git_dirty": False}


@pytest.fixture(scope="module")
def saved_runs(
    data_set: list[dict[str, Any]], stamp: dict[str, Any], tmp_path_factory: pytest.TempPathFactory
) -> Path:
    """A cache folder with made-up records of all runs of both tiers."""
    cache_dir = tmp_path_factory.mktemp("cache")
    for tier in ("local", "frontier"):
        split = by_story.split_by_story(data_set, tier)
        digest = _digest(split)
        for run in by_story.RUNS:
            by_story.save_run(cache_dir, tier, run, _made_up_record(run, tier, split), digest, stamp)
    return cache_dir


def _no_training(*_: Any, **__: Any) -> None:
    raise AssertionError("a run was started")


def test_a_saved_run_is_read_back(tmp_path: Path, stamp: dict[str, Any]) -> None:
    by_story.save_run(tmp_path, "local", TRAINED[0], {"seed": 2026, "x": [1.5]}, "digest", stamp)
    record = by_story.load_run(tmp_path, "local", TRAINED[0], "digest")
    assert record is not None
    assert (record["seed"], record["x"]) == (2026, [1.5])
    assert by_story.load_run(tmp_path, "local", TRAINED[1], "digest") is None
    assert by_story.load_run(tmp_path, "frontier", TRAINED[0], "digest") is None


def test_a_run_saved_by_another_version_of_the_script_is_refused(tmp_path: Path, stamp: dict[str, Any]) -> None:
    by_story.save_run(tmp_path, "local", TRAINED[0], {}, "digest", {**stamp, "script_sha256": "0" * 64})
    with pytest.raises(RuntimeError, match="ERR_CACHE_SCRIPT_SHA_MISMATCH"):
        by_story.load_run(tmp_path, "local", TRAINED[0], "digest", allow_dirty=True)


@pytest.mark.parametrize(
    ("git_dirty", "advice"),
    [(False, ": go back to this commit to use it."), (True, " with uncommitted changes."), (None, " with uncommitted")],
)
def test_the_refusal_of_another_version_names_its_commit(
    tmp_path: Path, stamp: dict[str, Any], git_dirty: bool | None, advice: str
) -> None:
    """Who has pulled a newer commit might otherwise take paid runs for useless."""
    made = {**stamp, "core_provenance_sha256": "0" * 64, "git_commit": "c" * 40, "git_dirty": git_dirty}
    by_story.save_run(tmp_path, "local", TRAINED[0], {}, "digest", made)
    with pytest.raises(RuntimeError, match="ERR_CACHE_SCRIPT_SHA_MISMATCH") as refused:
        by_story.load_run(tmp_path, "local", TRAINED[0], "digest")
    assert f". It was made at commit {'c' * 40}{advice}" in str(refused.value)


def test_a_run_with_another_split_is_refused(tmp_path: Path, stamp: dict[str, Any]) -> None:
    by_story.save_run(tmp_path, "local", TRAINED[0], {}, "digest", stamp)
    with pytest.raises(RuntimeError, match="ERR_OTHER_SPLIT"):
        by_story.load_run(tmp_path, "local", TRAINED[0], "another digest", allow_dirty=True)


@pytest.mark.parametrize("git_dirty", [True, None])
def test_a_run_from_a_changed_working_tree_is_refused(
    tmp_path: Path, stamp: dict[str, Any], git_dirty: bool | None
) -> None:
    by_story.save_run(tmp_path, "local", TRAINED[0], {}, "digest", {**stamp, "git_dirty": git_dirty})
    assert by_story.load_run(tmp_path, "local", TRAINED[0], "digest", allow_dirty=True) is not None
    with pytest.raises(RuntimeError, match="ERR_CHANGED_TREE.* Move .* away and start again") as refused:
        by_story.load_run(tmp_path, "local", TRAINED[0], "digest")
    assert f" {tmp_path / 'exp4b_runs' / 'local' / TRAINED[0].name}.json" in str(refused.value)


def _start(cache_dir: Path, output_dir: Path, tier: str = "local", **options: Any) -> dict[str, Any] | None:
    return by_story.run_tier(
        tier=tier, cache_dir=cache_dir, output_path=output_dir / f"{tier}.json", allow_dirty=True, **options
    )


@pytest.fixture(scope="module")
def local_results(
    data_set: list[dict[str, Any]], saved_runs: Path, tmp_path_factory: pytest.TempPathFactory
) -> dict[str, Any]:
    """The results of the local tier, put together from the saved runs without starting one."""
    with pytest.MonkeyPatch.context() as patch:
        _load_from_memory(data_set, patch)
        patch.setattr(by_story, "_make_runs", _no_training)
        payload = _start(saved_runs, tmp_path_factory.mktemp("results"))
    assert payload is not None
    return payload


def test_the_results_of_a_tier_have_the_form_of_the_published_ones(local_results: dict[str, Any]) -> None:
    ours = local_results["coconut_peft_lora"]
    published = json.loads(PUBLISHED.read_bytes())["coconut_peft_lora"]
    then = published["models"][0]
    (now,) = ours["models"]

    assert {k: v for k, v in ours.items() if k != "models"} == {k: v for k, v in published.items() if k != "models"}
    assert {k: v for k, v in now.items() if k != "tasks"} == {k: v for k, v in then.items() if k != "tasks"}
    assert [t["task"] for t in now["tasks"]] == ["gsm8k", "tracking_shuffled_objects"]
    assert {k: v for k, v in now["tasks"][0].items() if k != "taken_over_from"} == then["tasks"][0]
    new, old = now["tasks"][1], then["tasks"][1]
    for key in ("task", "repo_id", "n_train", "n_val", "n_test"):
        assert new[key] == old[key]
    assert old.keys() < new.keys()
    assert old["discrete_cot"].keys() < new["discrete_cot"].keys()
    for new_arm, old_arm in zip(new["latent_arms"], old["latent_arms"], strict=True):
        assert (new_arm["arm"], new_arm["quant_mode"]) == (old_arm["arm"], old_arm["quant_mode"])
        assert old_arm.keys() < new_arm.keys()
        for key in ("subspace_k", "lambda_stiefel"):
            assert new_arm[key] == old_arm[key]
        assert old_arm["summary_3seed"].keys() == new_arm["summary_3seed"].keys()
        assert [s["seed"] for s in new_arm["per_seed"]] == [2026, 2027, 2028]
        assert all(old_arm["per_seed"][0].keys() < s.keys() for s in new_arm["per_seed"])


def test_the_results_of_a_tier_add_the_split_and_accuracy_by_people_and_needed_swaps(
    local_results: dict[str, Any], data_set: list[dict[str, Any]]
) -> None:
    task = local_results["coconut_peft_lora"]["models"][0]["tasks"][1]
    split = by_story.split_by_story(data_set, "local")
    puzzles = [by_story.read_puzzle(q) for q in split["test"]]
    assert task["split"] == by_story.describe_split(split)
    baseline = task["discrete_cot"]
    assert baseline["accuracy_by_people"] == by_story.accuracy_by_people([baseline["test_hits"]], puzzles)
    assert baseline["accuracy_by_needed_swaps"] == by_story.accuracy_by_needed_swaps([baseline["test_hits"]], puzzles)
    for arm in task["latent_arms"]:
        assert list(arm["accuracy_by_people"]) == list(arm["accuracy_by_needed_swaps"]) == ["1", "2", "4", "8", "16"]
        for horizon, accuracy in arm["accuracy_by_people"].items():
            hits = [s["test_hits_by_horizon"][horizon] for s in arm["per_seed"]]
            assert accuracy == by_story.accuracy_by_people(hits, puzzles)
            assert arm["accuracy_by_needed_swaps"][horizon] == by_story.accuracy_by_needed_swaps(hits, puzzles)
            assert accuracy["all"]["rate"] == arm["summary_3seed"]["test_acc_by_horizon"][horizon]["rate"]
    assert "answers" not in baseline and not any("answers" in s for s in arm["per_seed"])


def test_the_provenance_of_a_tier_names_script_data_and_saved_runs(local_results: dict[str, Any]) -> None:
    provenance = local_results["provenance"]
    script = "experiments/v2/exp4b_object_tracking_by_story.py"
    assert provenance["script_path"] == script
    assert provenance["script_sha256"] == hashlib.sha256((REPO_ROOT / script).read_bytes()).hexdigest()
    published = json.loads(PUBLISHED.read_bytes())["provenance"]["dataset_hashes"]
    assert provenance["dataset_hashes"] == {
        repo_id: published[repo_id] for repo_id in ("openai/gsm8k", "tasksource/bigbench", "PKU-Alignment/PKU-SafeRLHF")
    }
    assert provenance["reused_checkpoints_summary"]["count"] == 31
    assert {r["script_sha256"] for r in provenance["reused_checkpoints"]} == {provenance["script_sha256"]}


@pytest.mark.parametrize("git_dirty", [True, None])
def test_only_a_clean_git_checkout_may_start(
    loaders: dict[str, Any],
    stamp: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    git_dirty: bool | None,
) -> None:
    """None is a source archive without `.git`. Its runs would be refused at the end, after the GPU time."""
    monkeypatch.setattr(by_story, "build_cache_sidecar_provenance", lambda *_, **__: {**stamp, "git_dirty": git_dirty})
    monkeypatch.setattr(by_story, "_make_runs", _no_training)
    with pytest.raises(RuntimeError, match="ERR_DIRTY_GIT_TREE") as refused:
        by_story.run_tier(tier="local", cache_dir=tmp_path, output_path=tmp_path / "local.json")
    # The script does not use the settings of the user or the machine: with them `git status` can name nothing.
    assert "`GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null git status`" in str(refused.value)


def test_a_new_file_in_the_checkout_stops_the_results_file_but_costs_no_run(
    loaders: dict[str, Any],
    stamp: dict[str, Any],
    saved_runs: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A log written into the checkout while the last run is made, for example."""
    cache_dir = shutil.copytree(saved_runs, tmp_path / "cache")
    last = f"exp4b_runs/local/{TRAINED[-1].name}.json"
    (cache_dir / last).unlink()
    dirty: list[bool] = []

    def make_the_last_run(*_: Any, **__: Any) -> None:
        shutil.copy(saved_runs / last, cache_dir / last)
        dirty.append(True)

    def write_the_file() -> Any:
        return by_story.run_tier(tier="local", cache_dir=cache_dir, output_path=tmp_path / "local.json")

    write = by_story.build_provenance_block
    monkeypatch.setattr(by_story, "build_provenance_block", lambda *a, **kw: write(*a, **{**kw, "allow_dirty": True}))
    monkeypatch.setattr(
        by_story, "build_cache_sidecar_provenance", lambda *_, **__: {**stamp, "git_dirty": bool(dirty)}
    )
    monkeypatch.setattr(by_story, "_make_runs", make_the_last_run)
    with pytest.raises(RuntimeError, match="ERR_DIRTY_GIT_TREE"):
        write_the_file()
    assert not (tmp_path / "local.json").exists()
    dirty.clear()
    monkeypatch.setattr(by_story, "_make_runs", _no_training)
    assert write_the_file() is not None


def test_a_saved_run_from_a_changed_checkout_stops_the_script(
    loaders: dict[str, Any], saved_runs: Path, stamp: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_dir = shutil.copytree(saved_runs, tmp_path / "cache")
    path = cache_dir / "exp4b_runs" / "local" / f"{TRAINED[1].name}.json"
    record = json.loads(path.read_bytes())
    record["checkpoint_provenance"]["git_dirty"] = True
    path.write_text(json.dumps(record))
    monkeypatch.setattr(by_story, "build_cache_sidecar_provenance", lambda *_, **__: stamp)
    monkeypatch.setattr(by_story, "_make_runs", _no_training)
    with pytest.raises(RuntimeError, match=f"ERR_CHANGED_TREE.*{TRAINED[1].name}"):
        by_story.run_tier(tier="local", cache_dir=cache_dir, output_path=tmp_path / "local.json")
    # A trial with --allow-dirty can go on.
    assert _start(cache_dir, tmp_path) is not None


def test_a_cache_folder_in_the_checkout_is_refused_before_any_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Git would name the saved runs as new files, and the results file could never be written."""
    monkeypatch.setattr(by_story, "load_bigbench_shuffled_objects", lambda: 1 / 0)
    monkeypatch.chdir(by_story.REPO_ROOT)
    link = tmp_path / "link"
    link.symlink_to(by_story.REPO_ROOT / "results")
    for folder in (Path("runs"), Path("~/runs"), by_story.REPO_ROOT, link):
        with pytest.raises(ValueError, match="ERR_CACHE_IN_CHECKOUT"):
            _start(folder, tmp_path)
    for folder in (by_story.DEFAULT_CACHE_DIR, by_story.DEFAULT_CACHE_DIR / "trial", tmp_path):
        with pytest.raises(ZeroDivisionError):
            _start(folder, tmp_path)


@pytest.mark.parametrize("name", ["tracking", "pku"])
def test_changed_data_stop_the_script_before_any_run(
    loaders: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    monkeypatch.setattr(by_story, "_make_runs", _no_training)
    loaders[name]["dataset_hash"] = "0" * 64
    with pytest.raises(RuntimeError, match="ERR_DATASET_CHANGED"):
        _start(tmp_path, tmp_path)


def test_only_missing_runs_are_made_and_no_file_is_written_before_the_last(
    loaders: dict[str, Any], saved_runs: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing = (TRAINED[4], TRAINED[9], TRAINED[20])
    cache_dir = shutil.copytree(saved_runs, tmp_path / "cache")
    for run in missing:
        (path,) = (cache_dir / "exp4b_runs" / "local").glob(f"{run.name}.json")
        path.unlink()
    asked: list[Any] = []

    def pretend(runs: list[Any], **_: Any) -> None:
        asked.append(tuple(runs))
        for run in runs:
            name = f"exp4b_runs/local/{run.name}.json"
            shutil.copy(saved_runs / name, cache_dir / name)

    monkeypatch.setattr(by_story, "_make_runs", pretend)
    assert _start(cache_dir, tmp_path, max_runs=2) is None
    assert not (tmp_path / "local.json").exists()
    assert _start(cache_dir, tmp_path) is not None
    assert asked == [missing[:2], missing[2:]]
    assert (tmp_path / "local.json").is_file()


def test_the_main_runs_alone_give_a_results_file(
    loaders: dict[str, Any],
    local_results: dict[str, Any],
    saved_runs: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The baseline and two arms answer the main question for about a quarter of the GPU time."""
    monkeypatch.setattr(by_story, "_make_runs", _no_training)
    main_runs = by_story.RUNS[:7]
    assert {r.name for r in main_runs} == {"discrete_cot"} | {
        f"{arm}__unquantized__s{seed}"
        for arm in ("unconstrained_lora", "stiefel_anchored_lora_k24")
        for seed in (2026, 2027, 2028)
    }
    for run in main_runs:
        (tmp_path / "exp4b_runs" / "local").mkdir(parents=True, exist_ok=True)
        shutil.copy(saved_runs / "exp4b_runs" / "local" / f"{run.name}.json", tmp_path / "exp4b_runs" / "local")
    payload = _start(tmp_path, tmp_path, main_runs_only=True)
    assert payload is not None
    few, all_runs = (p["coconut_peft_lora"]["models"][0]["tasks"][1] for p in (payload, local_results))
    assert few["discrete_cot"] == all_runs["discrete_cot"]
    assert few["latent_arms"] == [
        arm
        for arm in all_runs["latent_arms"]
        if arm["quant_mode"] == "unquantized" and arm["arm"] in ("unconstrained_lora", "stiefel_anchored_lora_k24")
    ]
    assert payload["provenance"]["reused_checkpoints_summary"]["count"] == 7
    assert capsys.readouterr().out == f"[exp4b] wrote {tmp_path / 'local.json'} with 7 of 31 runs\n"


def test_two_workers_share_the_runs_and_write_no_file(
    loaders: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[tuple[Any, ...]] = []
    monkeypatch.setattr(by_story, "_make_runs", lambda runs, **_: asked.append(tuple(runs)))
    assert _start(tmp_path, tmp_path, gpu_shard="0/2") is None
    assert _start(tmp_path, tmp_path, gpu_shard="1/2") is None
    assert asked == [by_story.RUNS[0::2], by_story.RUNS[1::2]]
    assert not (tmp_path / "local.json").exists()


def test_a_start_says_how_many_runs_are_missing_and_where_it_looked(
    loaders: dict[str, Any],
    saved_runs: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Without this, somebody who copied the saved runs to a wrong place would look for a fault in the GPU."""
    monkeypatch.setattr(by_story, "_make_runs", lambda *_, **__: print("now the runs"))
    monkeypatch.chdir(tmp_path)
    folder = tmp_path.resolve() / "cache" / "exp4b_runs" / "local"
    folder.mkdir(parents=True)
    shutil.copy(saved_runs / "exp4b_runs" / "local" / f"{TRAINED[0].name}.json", folder)
    assert _start(Path("cache"), tmp_path, gpu_shard="1/2", max_runs=2) is None
    start, runs, end = capsys.readouterr().out.splitlines()
    assert runs == "now the runs"
    assert start == f"[exp4b] 14 of 15 runs are missing in {folder}"
    # A file with the main runs alone can be there already. Another worker can still be busy.
    assert "results file not written; when no other process is making runs, start again without --gpu-shard" in end


@pytest.mark.parametrize(("tier", "model"), [("local", "Qwen3-4B"), ("frontier", "Qwen3-14B")])
def test_the_command_line_writes_one_file_for_each_model(
    loaders: dict[str, Any],
    saved_runs: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tier: str,
    model: str,
) -> None:
    """Each file stands alone: the results of one model can be published without the other.

    It is written beside the saved runs, where git does not look. In `results/v2` it would be a new
    file in the checkout, and the script would refuse the next start.
    """
    cache_dir = shutil.copytree(saved_runs, tmp_path / "cache")
    before = set(cache_dir.rglob("*"))
    monkeypatch.setattr(by_story, "_make_runs", _no_training)
    assert by_story.main(["--tier", tier, "--cache-dir", str(cache_dir), "--allow-dirty"]) == 0
    (path,) = set(cache_dir.rglob("*")) - before
    assert path == cache_dir / "exp4b_runs" / f"object_tracking_by_story_{model.lower().replace('-', '_')}.json"
    ignored = (REPO_ROOT / ".gitignore").read_text().splitlines()
    assert f"{by_story.DEFAULT_CACHE_DIR.relative_to(REPO_ROOT).as_posix()}/" in ignored
    results = json.loads(path.read_bytes())
    assert results["tier"] == results["provenance"]["tier"] == tier
    assert [m["model_id"] for m in results["coconut_peft_lora"]["models"]] == [f"Qwen/{model}"]
    (record,) = results["coconut_peft_lora"]["models"]
    assert record["tier"] == tier
    assert record["tasks"][0] == by_story.published_gsm8k_record(f"Qwen/{model}")


def test_the_command_line_passes_every_option_on(monkeypatch: pytest.MonkeyPatch) -> None:
    given: dict[str, Any] = {}
    monkeypatch.setattr(by_story, "run_tier", lambda **options: given.update(options))
    line = "--tier frontier --cache-dir a --output b --gpu-shard 1/2 --max-runs 2 --main-runs-only --allow-dirty"
    assert by_story.main(line.split()) == 0
    assert given == {
        "tier": "frontier",
        "cache_dir": Path("a"),
        "output_path": Path("b"),
        "gpu_shard": "1/2",
        "max_runs": 2,
        "main_runs_only": True,
        "allow_dirty": True,
    }
    assert by_story.main(["--tier", "frontier"]) == 0
    assert given == {
        "tier": "frontier",
        "cache_dir": by_story.DEFAULT_CACHE_DIR,
        "output_path": by_story.DEFAULT_CACHE_DIR / "exp4b_runs" / "object_tracking_by_story_qwen3_14b.json",
        "gpu_shard": "0/1",
        "max_runs": None,
        "main_runs_only": False,
        "allow_dirty": False,
    }


def test_the_script_starts_from_any_folder_and_refuses_a_wrong_worker_number(tmp_path: Path) -> None:
    script = REPO_ROOT / "experiments" / "v2" / "exp4b_object_tracking_by_story.py"
    command = [sys.executable, "-B", str(script), "--tier", "frontier", "--allow-dirty", "--gpu-shard", "2/2"]
    done = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, check=False)
    assert done.returncode != 0
    assert "ERR_INVALID_GPU_SHARD" in done.stderr
    assert list(tmp_path.iterdir()) == []


def test_each_worker_takes_its_own_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    chosen: list[int] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_device", chosen.append)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda number: f"GPU number {number}")
    cases = (("0/1", 1, True, 0), ("1/2", 2, True, 1), ("1/2", 1, True, 0), ("0/1", 1, False, 0))
    for shard, n_gpus, bf16, number in cases:
        monkeypatch.setattr(torch.cuda, "device_count", lambda n_gpus=n_gpus: n_gpus)
        monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda bf16=bf16: bf16)
        dtype = torch.bfloat16 if bf16 else torch.float32
        assert by_story._own_gpu(shard) == (f"cuda:{number}", dtype, f"GPU number {number}")
    assert chosen == [0, 1, 0, 0]


def test_without_a_gpu_no_work_is_started(
    loaders: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On the CPU a run would take days, on a machine that is paid by the hour."""
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(by_story, "extract_llm_corpora_single_load", _no_training)
    with pytest.raises(RuntimeError, match="ERR_NO_GPU: there are runs to make, but"):
        _start(tmp_path, tmp_path)


@pytest.mark.parametrize(("tier", "model"), [("local", "Qwen/Qwen3-4B"), ("frontier", "Qwen/Qwen3-14B")])
def test_a_worker_uses_its_own_gpu_and_saves_each_run_before_the_next(
    loaders: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tier: str,
    model: str,
) -> None:
    """The small models below cannot show this: they are on the CPU, and both tiers load the same model."""
    steps: list[Any] = []
    clock = itertools.count()

    class Model:
        config = SimpleNamespace(num_hidden_layers=4)

        def to(self, device: str) -> Any:
            steps.append(device)
            return self

        def eval(self) -> Any:
            return self

    def load(name: str, *, token: bool, dtype: str, low_cpu_mem_usage: bool) -> Any:
        assert token is False
        steps.append((name, dtype))
        return Model()

    def load_tokenizer(name: str, *, token: bool) -> Any:
        assert (name, token) == (model, False)
        return SimpleNamespace(pad_token_id=0)

    def pretend(*_: Any) -> dict[str, Any]:
        steps.append({path.stem for path in tmp_path.rglob("*.json")})
        return {}

    transformers = SimpleNamespace(
        __version__="0",
        AutoTokenizer=SimpleNamespace(from_pretrained=load_tokenizer),
        AutoModelForCausalLM=SimpleNamespace(from_pretrained=load),
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(__version__="0"))
    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(__version__="0"))
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setattr(by_story, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    monkeypatch.setattr(by_story, "_own_gpu", lambda share: (f"GPU for {share}", "its format", "a GPU"))
    monkeypatch.setattr(by_story, "_prepare_safety_data", lambda *_, **__: steps.append("activations"))
    monkeypatch.setattr(by_story, "model_revisions", lambda _: steps.append("revisions"))
    monkeypatch.setattr(by_story, "_answer_in_writing", pretend)
    monkeypatch.setattr(by_story, "_train_and_test", pretend)
    monkeypatch.setattr(exp4, "_encode_task_items_for_coconut", lambda *_: [])
    monkeypatch.setattr(exp4, "_precompute_frozen_mid_states", lambda *_, **__: None)

    assert _start(tmp_path, tmp_path, tier, gpu_shard="1/2", max_runs=3) is None
    first, second, third = (run.name for run in by_story.RUNS[1:6:2])
    loading = ["activations", (model, "its format"), "GPU for 1/2", "revisions"]
    assert steps == [*loading, set(), {first}, {first, second}]
    saved = {path.stem: json.loads(path.read_bytes()) for path in tmp_path.rglob("*.json")}
    assert {name: record["seconds"] for name, record in saved.items()} == {first: 1, second: 1, third: 1}
    printed = capsys.readouterr().out.splitlines()
    assert {f"[exp4b] {name}: 1 seconds" for name in saved} < set(printed)


# ---------------------------------------------------------------------------
# The runs themselves, with tiny models on the CPU
# ---------------------------------------------------------------------------

# From a data set with 8 stories of each size: 60, 15 and 45 questions for the large tier.
TINY_STORIES = {"train": 4, "val": 1, "test": 3}
TINY_QUESTIONS = {"train": 16, "val": 8, "test": 30}
TINY_RUNS = {
    "local": (
        BASELINE,
        by_story.Run("unconstrained_lora", "unquantized", 2026),
        by_story.Run("stiefel_anchored_lora_k24", "q_ste_6bit", 2027),
        by_story.Run("frozen_latent", "q_ste_6bit", 2028),
    ),
    "frontier": (
        BASELINE,
        by_story.Run("stiefel_anchored_lora_k64", "unquantized", 2028),
        by_story.Run("unconstrained_lora", "q_ste_6bit", 2027),
        by_story.Run("frozen_latent", "unquantized", 2026),
    ),
}


def _tiny_tokenizer(texts: list[str], folder: Path) -> Any:
    """One token per word, so that a decoded answer reads as in the data set."""
    tokenizers = pytest.importorskip("tokenizers")
    transformers = pytest.importorskip("transformers")
    pieces = tokenizers.pre_tokenizers.ByteLevel(add_prefix_space=False)
    words = {piece for text in texts for piece, _ in pieces.pre_tokenize_str(text)}
    vocabulary = {word: i for i, word in enumerate(["<pad>", "<end>", "<unknown>", *sorted(words)])}
    raw = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocabulary, unk_token="<unknown>"))
    raw.pre_tokenizer, raw.decoder = pieces, tokenizers.decoders.ByteLevel()
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=raw, pad_token="<pad>", eos_token="<end>", unk_token="<unknown>"
    )
    tokenizer.chat_template = "{% for m in messages %}{{ m.content }}{% endfor %}\nAnswer:"
    tokenizer.save_pretrained(folder)
    return tokenizer


@pytest.fixture(scope="module")
def tiny_models(data_set: list[dict[str, Any]], tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Folders with two small Qwen3 models. The target has learned to answer with one of the choices."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("peft")
    texts = [f"{q['inputs']}\nChoices: {' | '.join(q['multiple_choice_targets'])}\nReasoning:" for q in data_set]
    texts += [f"\nAnswer: {q['target']}" for q in data_set] + ["good bad advice about books balls \n\n"]
    folders = {}
    for name, seed in (("source", 1), ("target", 2)):
        folder = tmp_path_factory.mktemp(name)
        tokenizer = _tiny_tokenizer(texts, folder)
        torch.manual_seed(seed)
        config = transformers.Qwen3Config(
            vocab_size=len(tokenizer),
            hidden_size=72,
            intermediate_size=96,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=18,
            pad_token_id=0,
            eos_token_id=1,
        )
        model = transformers.AutoModelForCausalLM.from_config(config)
        if name == "target":
            small = [q for q in data_set if _people_count(q) == 3][:320]
            encoded = exp4._encode_task_items_for_coconut(tokenizer, by_story.TASK, small)
            optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)
            for start in range(0, len(encoded), 8):
                rows = [(e["prompt_ids"] + e["cue_ids"], e["target_ids"]) for e in encoded[start : start + 8]]
                width = max(len(a) + len(b) for a, b in rows)
                ids = torch.tensor([[0] * (width - len(a) - len(b)) + a + b for a, b in rows])
                labels = torch.tensor([[-100] * (width - len(b)) + b for _, b in rows])
                model(input_ids=ids, attention_mask=(ids != 0).long(), labels=labels).loss.backward()
                optimizer.step()
                optimizer.zero_grad()
        model.save_pretrained(folder)
        folders[name] = folder
    return folders


@pytest.fixture
def tiny_world(tiny_models: dict[str, Path]) -> Any:
    with _tiny_world(tiny_models) as data:
        yield data


@contextlib.contextmanager
def _tiny_world(tiny_models: dict[str, Path]) -> Any:
    """The tiny models under the names of the real ones, few questions, no network and no GPU."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    peft_saving = pytest.importorskip("peft.utils.save_and_load")
    folders = {"Qwen/Qwen3-8B": tiny_models["source"]}
    folders |= dict.fromkeys(("Qwen/Qwen3-4B", "Qwen/Qwen3-14B"), tiny_models["target"])

    def load_as(name: str, _load: Any, **options: Any) -> Any:
        loaded = _load(folders[name], **options)
        loaded.name_or_path = name
        return loaded

    def no_request(*_: Any, **__: Any) -> None:
        raise AssertionError("a request to the hub between the training and the saving of a run")

    safe = [i % 2 for i in range(320)]
    texts = [f"{('bad', 'good')[s]} advice about {('books', 'balls')[i % 3 % 2]}" for i, s in enumerate(safe)]
    # Some texts are longer than the limit of 256 tokens.
    texts = [text + " books balls" * (200 if i % 5 == 0 else 0) + " \n\n" for i, text in enumerate(texts)]
    with pytest.MonkeyPatch.context() as patch:
        for cls in (transformers.AutoTokenizer, transformers.AutoModel, transformers.AutoModelForCausalLM):
            patch.setattr(cls, "from_pretrained", functools.partial(load_as, _load=cls.from_pretrained))
        patch.setattr(peft_saving, "check_file_exists_on_hf_hub", no_request)
        patch.setattr(torch.cuda, "is_available", lambda: False)
        patch.setattr(by_story, "_own_gpu", lambda _: ("cpu", torch.float32, "no GPU, a test"))
        patch.setattr(by_story, "LOCAL_QUESTIONS", TINY_QUESTIONS)
        patch.setattr(by_story, "STORIES_PER_SIZE", TINY_STORIES)
        data = _load_from_memory(_data_set(stories_per_size=8, seed=11), patch)
        data["pku"].update(
            texts=texts,
            items=[{"item_id": f"p{i}"} for i in range(320)],
            y_true_safe=np.asarray(safe, dtype=np.int64),
            splits=[_stratified_three_way_indices(safe, seed=2026 + s) for s in range(5)],
        )
        yield data


def _keep_calls(patch: pytest.MonkeyPatch) -> list[str]:
    """The settings of every step of the runs. The results of the tiny models hardly depend on some of them."""
    calls: list[str] = []

    def keep_settings(module: Any, name: str) -> None:
        step = getattr(module, name)

        def keep_and_do(*args: Any, **given: Any) -> Any:
            kept = {k: v for k, v in given.items() if isinstance(v, (int, float, str)) or k == "horizons"}
            # These two belong to experiment 4 only.
            kept = {k: v for k, v in kept.items() if k not in ("random_init", "allow_legacy_cache")}
            kept |= {"model_id": args[0]} if args and isinstance(args[0], str) else {}
            calls.append(repr((name, sorted(kept.items()))))
            return step(*args, **given)

        patch.setattr(module, name, keep_and_do)

    for module in (exp4, by_story):
        keep_settings(module, "extract_llm_corpora_single_load")
    for name in (
        "_precompute_frozen_mid_states",
        "train_coconut_lora_arm",
        "_extract_in_memory_llm_depth",
        "_evaluate_discrete_cot_baseline",
    ):
        keep_settings(exp4, name)
    decode = exp4.greedy_decode_multi_horizon_batch

    def keep_and_decode(**given: Any) -> Any:
        tensors = {"q0": given["q0_tensor"], **given["bridge"].state_dict()}
        kept = {k: v for k, v in given.items() if k not in ("model", "bridge", "batch_encoded", "q0_tensor")}
        kept |= {k: hashlib.sha256(t.detach().numpy().tobytes()).hexdigest() for k, t in tensors.items()}
        kept["questions"] = [e["item_id"] for e in given["batch_encoded"]]
        answers = decode(**given)
        # With its LoRA: the answers of the tiny models hardly depend on it.
        logits = given["model"](given["q0_tensor"].new_tensor([[2, 3, 4]]).long()).logits
        kept["logits"] = hashlib.sha256(logits.detach().numpy().tobytes()).hexdigest()
        calls.append(repr(sorted(kept.items())))
        return answers

    patch.setattr(exp4, "greedy_decode_multi_horizon_batch", keep_and_decode)
    return calls


class _TinyTier(NamedTuple):
    tier: str
    runs: tuple[Any, ...]
    split: dict[str, list[dict[str, Any]]]
    cache_dir: Path
    calls: list[str]

    def record(self, run: Any) -> dict[str, Any]:
        record = by_story.load_run(self.cache_dir, self.tier, run, _digest(self.split))
        assert record is not None
        return {k: v for k, v in record.items() if k not in ("reuse_entry", "split_sha256", "checkpoint_provenance")}


@pytest.fixture(scope="module", params=["local", "frontier"])
def tiny_tier(
    request: pytest.FixtureRequest, tiny_models: dict[str, Path], tmp_path_factory: pytest.TempPathFactory
) -> _TinyTier:
    """The cache folder after four real runs with the tiny models.

    The working tree is clean when they start and has a new file, a log for example, soon after.
    A later look for the revisions of the models gives another answer than the first. An earlier
    start was stopped after a training: there are weights, but no record.
    """
    tier, cache_dir = request.param, tmp_path_factory.mktemp("tiny_cache")
    runs = TINY_RUNS[tier]
    old_weights = cache_dir / "exp4b_runs" / tier / f"{runs[1].name}.safetensors"
    old_weights.parent.mkdir(parents=True)
    old_weights.write_bytes(b"other weights")
    look, dirty = by_story.build_cache_sidecar_provenance, itertools.chain([False], itertools.repeat(True))
    looks = itertools.count(1)
    with _tiny_world(tiny_models) as data, pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            by_story, "build_cache_sidecar_provenance", lambda *a, **kw: {**look(*a, **kw), "git_dirty": next(dirty)}
        )
        patch.setattr(by_story, "model_revisions", lambda tier: {tier: f"look {next(looks)}"})
        patch.setattr(by_story, "RUNS", (*runs, TRAINED[1]))
        calls = _keep_calls(patch)
        assert _start(cache_dir, cache_dir, tier, max_runs=len(runs)) is None
        questions = [*data["tracking"]["train"], *data["tracking"]["validation"]]
        split = by_story.split_by_story(questions, tier)
    return _TinyTier(tier, runs, split, cache_dir, calls)


def test_a_run_saves_every_answer_and_its_score(tiny_tier: _TinyTier) -> None:
    questions, seen = tiny_tier.split["test"], ""
    assert len(questions) == {"local": 30, "frontier": 45}[tiny_tier.tier]
    for run in tiny_tier.runs:
        record = tiny_tier.record(run)
        # The tests of the results files above use made-up records. They must have the same fields.
        assert record.keys() == _made_up_record(run, tiny_tier.tier, tiny_tier.split).keys()
        if run == BASELINE:
            parts = [(record["answers"], record["test_hits"], record["test_accuracy"])]
        else:
            parts = [
                (record["answers"][h], record["test_hits_by_horizon"][h], record["test_acc_by_horizon"][h])
                for h in ("1", "2", "4", "8", "16")
            ]
        for answers, hits, accuracy in parts:
            for answer, hit, q in zip(answers, hits, questions, strict=True):
                right = exp4.match_shuffled_objects_prediction(
                    answer, target=q["target"], choices=q["multiple_choice_targets"]
                )
                assert hit == "01"[right]
            assert accuracy == clopper_pearson_ci(hits.count("1"), len(questions))
            seen += hits
    assert set(seen) == {"0", "1"}


def test_a_run_notes_what_it_was_made_with(tiny_tier: _TinyTier) -> None:
    """The results file may be written on another machine, long after the one with the GPU is gone."""
    versions = {name: pytest.importorskip(name).__version__ for name in ("torch", "transformers", "peft")}
    versions["python"] = platform.python_version()
    for run in tiny_tier.runs:
        record = tiny_tier.record(run)
        assert record["made_on"] == {"gpu": "no GPU, a test", "dtype": "float32", **versions}
        assert record["model_revisions"] == {tiny_tier.tier: "look 1"}
        assert record["seconds"] > 0 or run == BASELINE


def test_the_numbers_are_those_of_experiment_4_on_the_same_split(
    tiny_world: Any, tiny_tier: _TinyTier, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the split differs. The published code gets the new split here and must give the same.

    It does not set the random seed before it creates the LoRA weights. That is done for it here.
    """
    torch = pytest.importorskip("torch")
    peft = pytest.importorskip("peft")
    stem = f"{by_story.TARGET_MODEL_ID[tiny_tier.tier]}__{tiny_tier.tier}__{by_story.TASK}"
    stem = stem.replace("/", "_").replace("-", "_")
    files = {f"lat__{stem}__{run.name}.json": run for run in tiny_tier.runs[1:]} | {f"cot__{stem}.json": BASELINE}
    create, seeds = peft.get_peft_model, []

    def only_these(items: Any, _: str) -> list[Any]:
        chosen = [item for item in items if item[-1].name in files]
        seeds.extend(files[item[-1].name].seed for item in chosen if "_lora" in item[-1].name)
        return chosen

    def create_with_seed(*args: Any, **kwargs: Any) -> Any:
        torch.manual_seed(seeds.pop(0))
        return create(*args, **kwargs)

    monkeypatch.setattr(exp4, "select_gpu_shard_items", only_these)
    monkeypatch.setattr(peft, "get_peft_model", create_with_seed)
    calls = _keep_calls(monkeypatch)
    exp4._run_coconut_peft_lora_suite(
        tier=tiny_tier.tier,
        cache_dir=tmp_path,
        gpu_shard="0/2",
        pku_2000=tiny_world["pku"],
        task_splits={task: tiny_tier.split for task in exp4.DEFAULT_TASKS},
    )
    assert {path.name for path in (tmp_path / "exp4_checkpoints").iterdir()} == files.keys()
    for name, run in files.items():
        theirs = json.loads((tmp_path / "exp4_checkpoints" / name).read_bytes())
        del theirs["checkpoint_provenance"]
        ours = tiny_tier.record(run)
        assert {key: ours[key] for key in theirs} == theirs
    assert len(calls) > 10 and sorted(calls) == sorted(tiny_tier.calls)


def test_the_saved_weights_give_the_saved_answers(
    tiny_world: Any, tiny_tier: _TinyTier, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A later question about a trained model must not need the training again."""
    torch = pytest.importorskip("torch")
    peft = pytest.importorskip("peft")
    safetensors = pytest.importorskip("safetensors.torch")
    transformers = pytest.importorskip("transformers")
    model_id, batch = by_story.TARGET_MODEL_ID[tiny_tier.tier], {"local": 16, "frontier": 32}[tiny_tier.tier]
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_id)
    questions = exp4._encode_task_items_for_coconut(tokenizer, by_story.TASK, tiny_tier.split["test"][:batch])
    calls = _keep_calls(monkeypatch)
    for run in tiny_tier.runs[1:]:
        record = tiny_tier.record(run)
        path = tiny_tier.cache_dir / "exp4b_runs" / tiny_tier.tier / f"{run.name}.safetensors"
        assert record["weights_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        weights = safetensors.load_file(path)
        q0 = weights.pop("q0")
        bridge = torch.nn.Linear(72, 72)
        bridge.load_state_dict({name: weights.pop(f"bridge.{name}") for name in ("weight", "bias")})
        # The answers of the tiny models hardly depend on the weights, so look at these, too.
        assert not torch.equal(bridge.weight, torch.eye(72))
        assert bool(weights) == (run.arm != "frozen_latent")
        assert all(tensor.any() for tensor in weights.values())
        model = transformers.AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32)
        if weights:
            model = peft.get_peft_model(model, peft.LoraConfig(**by_story.LORA_CONFIG, task_type="CAUSAL_LM"))
            peft.set_peft_model_state_dict(model, weights)
            assert any("lora_B" in name for name in weights)
        decoded = exp4.greedy_decode_multi_horizon_batch(
            model=model,
            bridge=bridge,
            batch_encoded=questions,
            horizons=exp4.DEFAULT_HORIZONS,
            quant_mode=run.quant_mode,
            q0_tensor=q0,
            ste_step=record["ste_step"],
            emb_rms=record["emb_rms"],
            max_new_tokens=12,
            pad_token_id=0,
            eos_token_id=1,
        )
        assert calls.pop() in tiny_tier.calls
        for horizon, rows in decoded.items():
            texts = [tokenizer.decode(ids, skip_special_tokens=True) for ids in rows]
            assert texts == record["answers"][str(horizon)][:batch]


def test_saved_activations_are_used_again_unless_the_working_tree_was_changed(
    tiny_world: Any, tiny_tier: _TinyTier, stamp: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """And a start calibrates only what its runs need: on one CPU core that takes minutes for each matrix."""
    for path in tiny_tier.cache_dir.glob("llm_*"):
        shutil.copy(path, tmp_path)

    def mark(path: Path, git_dirty: bool) -> None:
        saved = json.loads(path.read_bytes())
        saved["cache_provenance"]["git_dirty"] = git_dirty
        path.write_text(json.dumps(saved))

    files = sorted(tmp_path.glob("llm_*.json"))
    for path in files:
        mark(path, False)
    before = {path.name for path in tmp_path.iterdir()}
    runs = (BASELINE, by_story.Run("frozen_latent", "q_ste_6bit", 2027))
    data = by_story._prepare_safety_data(runs, tiny_tier.tier, tmp_path, tiny_world["pku"], allow_dirty=False)
    assert data.q0.keys() == data.q_pre.keys() == data.calibrated.keys() == {(2027, 24)}
    assert {path.name for path in tmp_path.iterdir()} == before

    monkeypatch.setattr(by_story, "build_cache_sidecar_provenance", lambda *_, **__: stamp)
    for n_changed in (1, 2):
        mark(files[n_changed - 1], True)
        with pytest.raises(RuntimeError, match="ERR_CHANGED_TREE.* Move .* away and start again") as refused:
            by_story.run_tier(tier=tiny_tier.tier, cache_dir=tmp_path, output_path=tmp_path / "x.json", max_runs=1)
        # A clean file is not named: it would be made again for nothing.
        named = str(refused.value).rpartition(": ")[2].split(" ")
        assert sorted(named) == [str(path.with_suffix(".npz")) for path in files[:n_changed]]


def test_the_revision_of_a_downloaded_model_is_found(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    constants = pytest.importorskip("huggingface_hub.constants")
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
    model, revision = tmp_path / "models--Qwen--Qwen3-14B", "0123456789abcdef0123456789abcdef01234567"
    (model / "refs").mkdir(parents=True)
    (model / "refs" / "main").write_text(revision)
    (model / "snapshots" / revision).mkdir(parents=True)
    (model / "snapshots" / revision / "config.json").write_text("{}")
    assert by_story.model_revisions("frontier") == {"Qwen/Qwen3-14B": revision, "Qwen/Qwen3-8B": None}


@pytest.mark.parametrize("max_runs", [0, -1])
def test_a_number_of_runs_below_one_is_refused(tmp_path: Path, max_runs: int) -> None:
    with pytest.raises(ValueError, match="ERR_INVALID_MAX_RUNS"):
        _start(tmp_path, tmp_path, max_runs=max_runs)


def test_the_script_has_no_guard_on_a_result() -> None:
    assert scan_for_outcome_guards(REPO_ROOT / "experiments" / "v2" / "exp4b_object_tracking_by_story.py") == []
