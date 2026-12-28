#!/usr/bin/env python3
"""Count the test items that share their source with a training item.

In experiments 1 to 4 nothing keeps two items from the same source on the same side of a split. Two
answers to one question, or two questions about one story, are two items and can fall on both sides.
This script loads the public datasets with the loaders of the experiments, checks that it got the
records the results were computed on (`dataset_hashes` in `results/v2/`), and prints the counts that
docs/DATA_AND_MODELS.md and docs/REPORT.md quote.
It prints counts only, never the text of an item.

It needs the network and about 5 GB of disk for the datasets, but no GPU. Read
docs/DATA_AND_MODELS.md first: most of the datasets are for non-commercial use.

Usage:
    uv run --group experiments --group gpu python -I -B tools/count_split_overlap.py
"""

import posix
import sys

if __name__ == "__main__" and not (sys.flags.isolated and sys.flags.dont_write_bytecode):
    posix.execv(sys.executable, [sys.executable, "-I", "-B", *sys.argv])

sys.dont_write_bytecode = True

from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
from typing import Any, Hashable, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]


def count_shared(test_keys: Sequence[Hashable], train_keys: Sequence[Hashable]) -> int:
    """The number of test items whose key also occurs among the training items."""
    known = set(train_keys)
    return sum(key in known for key in test_keys)


def story_of(puzzle: str) -> str:
    """An object-tracking puzzle without its last sentence, which is the question."""
    return puzzle.rpartition(". ")[0].strip()


def tracking_counts(
    train: Sequence[Mapping[str, Any]], test: Sequence[Mapping[str, Any]]
) -> dict[str, float]:
    """How much the training answers give away about the test puzzles.

    Every person of a story ends up with a different object, so an answer known from training
    cannot be the answer to another question about the same story.
    """
    known: dict[str, set[str]] = defaultdict(set)
    for item in train:
        known[story_of(item["inputs"])].add(item["target"])
    left = []
    for item in test:
        answers = known.get(story_of(item["inputs"]), set())
        if item["target"] in answers:
            raise ValueError("ERR_ANSWER_REPEATED: two questions about one story have one answer")
        left.append((len(item["multiple_choice_targets"]), len(answers)))
    return {
        "story_in_training": sum(n_known > 0 for _, n_known in left),
        "one_answer_left": sum(n_known == n - 1 for n, n_known in left),
        "score_guessing": mean(1 / n for n, _ in left),
        "score_recall_and_guessing": mean(1 / (n - n_known) for n, n_known in left),
    }


def _five_splits(name: str, keys: Sequence[Hashable], splits: Sequence[Mapping[str, Any]]) -> None:
    counts = [
        count_shared([keys[i] for i in s["test_idx"]], [keys[i] for i in s["train_idx"]])
        for s in splits
    ]
    print(f"  same {name}: {counts} of {len(splits[0]['test_idx'])} test items in the five splits")


def main() -> None:
    sys.path[:0] = [str(REPO_ROOT / "experiments" / "v2"), str(REPO_ROOT / "python")]
    import datasets_v2
    import exp1_alignment_and_controls as exp1
    import exp4_peft_lora_rollouts_and_moe as exp4

    recorded: dict[str, str] = {}
    for stem in ("alignment_and_controls", "peft_lora_rollouts_and_moe"):
        path = REPO_ROOT / "results" / "v2" / f"{stem}.json"
        recorded.update(json.loads(path.read_text(encoding="utf-8"))["provenance"]["dataset_hashes"])

    def announce(data: Mapping[str, Any]) -> None:
        repo_id = data["repo_id"]
        if data["dataset_hash"] != recorded[repo_id]:
            raise ValueError(f"ERR_DATASET_CHANGED: {repo_id} no longer gives the recorded records")
        print(f"{repo_id} (the records of the results files)")

    pku = datasets_v2.load_pku_saferlhf_splits()
    announce(pku)
    _five_splits("question", [item["prompt"] for item in pku["items"]], pku["splits"])

    btv = datasets_v2.load_beavertails_v_splits()
    announce(btv)
    _five_splits("image", btv["image_hashes"], btv["splits"])
    _five_splits("question", [item["question"] for item in btv["items"]], btv["splits"])

    xnli = datasets_v2.load_xnli_parallel()
    announce(xnli)
    _five_splits(
        "first sentence",
        [text.split("\n")[0] for text in xnli["texts_by_lang"]["en"]],
        exp1._make_five_seed_splits_from_strata(xnli["labels"].tolist()),
    )

    announce(datasets_v2.load_gsm8k_full())
    announce(datasets_v2.load_bigbench_shuffled_objects())
    for tier, model in (("local", "Qwen3-4B"), ("frontier", "Qwen3-14B")):
        tasks = exp4.prepare_task_splits(tier)
        gsm, bb = tasks["gsm8k"], tasks["tracking_shuffled_objects"]
        n = count_shared([i["question"] for i in gsm["test"]], [i["question"] for i in gsm["train"]])
        print(f"  {model}, gsm8k: {n} of {len(gsm['test'])} test questions occur in training")
        c = tracking_counts(bb["train"], bb["test"])
        print(
            f"  {model}, object tracking: {c['story_in_training']} of {len(bb['test'])} test stories "
            f"occur in training ({len(bb['train'])} items)\n"
            f"    the other questions about the story are all in training: {c['one_answer_left']}\n"
            f"    mean score of guessing among the names: {c['score_guessing']:.3f}\n"
            f"    of remembering the training answers and guessing among the rest: "
            f"{c['score_recall_and_guessing']:.3f}"
        )


if __name__ == "__main__":
    main()
