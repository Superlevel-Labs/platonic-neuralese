"""Experiment 4b: object tracking again, with every story on one side of the split.

In `tracking_shuffled_objects` several questions ask about one story, each about another person.
Experiment 4 (`exp4_peft_lora_rollouts_and_moe.py`) uses the split that comes with the data set. It
puts questions about one story on both sides: for Qwen3-14B, 731 of the 750 test questions have
their story in the training part. A high score there does not show that a model can follow a new
story.

This script makes the object-tracking runs again and gives each story to one side only. The number of
questions on each side, the training, the decoding and the scoring are those of experiment 4; the
code for them is imported from it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import sys
import time
from typing import Any, Mapping, NamedTuple, Sequence

import numpy as np
import scipy.linalg

sys.dont_write_bytecode = True

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
for _entry in (str(REPO_ROOT / "python"), str(REPO_ROOT)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from experiments.v2 import exp4_peft_lora_rollouts_and_moe as exp4
from experiments.v2.datasets_v2 import load_bigbench_shuffled_objects, load_pku_saferlhf_splits
from experiments.v2.exp1_alignment_and_controls import DEFAULT_DEPTHS, extract_llm_corpora_single_load
from experiments.v2.exp2_conformal_transport_and_drift import calibrate_pair_for_split
from experiments.v2.extract_activations_v2 import DEFAULT_CACHE_DIR, resolve_depth_layer_indices
from platonic.alignment import fit_stiefel_procrustes
from platonic.stats_and_provenance import (
    _student_t_ppf_two_sided,
    build_cache_sidecar_provenance,
    build_provenance_block,
    clopper_pearson_ci,
    inspect_loaded_cache_provenance,
    is_reused_entry_tainted,
    seed_rate_student_t_ci,
    summarize_reused_cache_entries,
)

PUBLISHED_RESULTS: Path = REPO_ROOT / "results" / "v2" / "peft_lora_rollouts_and_moe.json"

TASK: str = "tracking_shuffled_objects"
TARGET_MODEL_ID: dict[str, str] = {"local": "Qwen/Qwen3-4B", "frontier": "Qwen/Qwen3-14B"}
SAFETY_SOURCE_MODEL_ID: str = "Qwen/Qwen3-8B"
LORA_CONFIG: dict[str, Any] = {
    "r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
}

SIDES: tuple[str, ...] = ("train", "val", "test")
SPLIT_SEED: int = 2026
# For each number of people (3, 5 and 7) the data set has 250 stories.
STORIES_PER_SIZE: dict[str, int] = {"train": 180, "val": 20, "test": 50}
# The frontier tier takes every question of its stories (2,700, 300 and 750). The local tier draws
# from the same three sides as many questions as in experiment 4.
LOCAL_QUESTIONS: dict[str, int] = {"train": 600, "val": 100, "test": 250}


class Run(NamedTuple):
    """One training run, or the baseline: the model without fine-tuning, which writes its steps down."""

    arm: str
    quant_mode: str
    seed: int

    @property
    def name(self) -> str:
        return self.arm if self.arm == "discrete_cot" else f"{self.arm}__{self.quant_mode}__s{self.seed}"


# In this order an early stop leaves the most useful part.
RUNS: tuple[Run, ...] = (
    Run("discrete_cot", "", 0),
    *(
        Run(arm, quant_mode, seed)
        for quant_mode in exp4.DEFAULT_QUANT_MODES
        for arm in (
            "unconstrained_lora",
            "stiefel_anchored_lora_k24",
            "frozen_latent",
            "stiefel_anchored_lora_k8",
            "stiefel_anchored_lora_k64",
        )
        for seed in exp4.DEFAULT_SEEDS
    ),
)
BASELINE: Run = RUNS[0]
# The baseline and two arms: does free fine-tuning still work on new stories, and does anchoring cost accuracy?
MAIN_RUNS: tuple[Run, ...] = RUNS[:7]

_SWAP_RE = re.compile(r"\b(\w+) and (\w+) (?:swap|switch|trade)\b")


# ---------------------------------------------------------------------------
# The split
# ---------------------------------------------------------------------------


class Puzzle(NamedTuple):
    """What a question says: who swaps with whom, who holds what at the start, who is asked about."""

    story: str
    things: tuple[str, ...]
    swaps: tuple[tuple[int, int], ...]
    asked: int


def read_puzzle(question: Mapping[str, Any]) -> Puzzle:
    """Read one question and check the reading: following the swaps must give the recorded answer."""
    things = tuple(str(c) for c in question["multiple_choice_targets"])
    story, _, last = str(question["inputs"]).rpartition(". ")
    head = re.match(r"(.+?) are ", story)
    names = [n for n in re.split(r", and |, ", head.group(1)) if n] if head else []
    swaps = tuple(
        (min(names.index(a), names.index(b)), max(names.index(a), names.index(b)))
        for a, b in _SWAP_RE.findall(story)
        if a in names and b in names
    )
    asked = [i for i, name in enumerate(names) if re.search(rf"\b{re.escape(name)}\b", last)]
    # Every story of the data set has as many swaps as people.
    holds = list(things) if len(names) == len(swaps) == len(things) else []
    for i, j in swaps if holds else ():
        holds[i], holds[j] = holds[j], holds[i]
    if not holds or len(asked) != 1 or holds[asked[0]] != question["target"]:
        raise ValueError(f"ERR_UNREADABLE_PUZZLE: {question.get('item_id')!r}")
    return Puzzle(story=story, things=things, swaps=swaps, asked=asked[0])


def split_by_story(
    questions: Sequence[Mapping[str, Any]], tier: str, *, seed: int = SPLIT_SEED
) -> dict[str, list[dict[str, Any]]]:
    """Give every story, with all questions about it, to training, validation or test.

    The stories of each size are put in the order of a hash of the seed and the text: the first go
    to the test, the next to validation, the rest to training. Two stories that tell the same puzzle
    in other words come last, so both are in training.
    """
    if tier not in ("local", "frontier"):
        raise ValueError(f"ERR_INVALID_TIER: {tier!r}")
    stories: dict[str, dict[int, dict[str, Any]]] = {}
    puzzles: dict[str, Puzzle] = {}
    for question in questions:
        puzzle = read_puzzle(question)
        asked_so_far = stories.setdefault(puzzle.story, {})
        if puzzle.asked in asked_so_far or puzzles.setdefault(puzzle.story, puzzle).things != puzzle.things:
            raise ValueError(f"ERR_INCOMPLETE_STORY: {question.get('item_id')!r} repeats or contradicts a question")
        asked_so_far[puzzle.asked] = dict(question)
    for text, asked_so_far in stories.items():
        if len(asked_so_far) != len(puzzles[text].things):
            raise ValueError(f"ERR_INCOMPLETE_STORY: not every person is asked about in {text[:60]!r}")

    told: dict[tuple[Any, ...], int] = {}
    for puzzle in puzzles.values():
        told[(puzzle.things, puzzle.swaps)] = told.get((puzzle.things, puzzle.swaps), 0) + 1

    def place(text: str) -> tuple[bool, str]:
        puzzle = puzzles[text]
        return told[(puzzle.things, puzzle.swaps)] > 1, hashlib.sha256(f"{seed}\n{text}".encode()).hexdigest()

    split: dict[str, list[dict[str, Any]]] = {side: [] for side in SIDES}
    for size in sorted({len(p.things) for p in puzzles.values()}):
        ordered = sorted((t for t in stories if len(puzzles[t].things) == size), key=place)
        if len(ordered) != sum(STORIES_PER_SIZE.values()):
            raise ValueError(f"ERR_STORY_COUNT: {len(ordered)} stories with {size} people")
        n_test, n_val = STORIES_PER_SIZE["test"], STORIES_PER_SIZE["val"]
        parts = {"test": ordered[:n_test], "val": ordered[n_test : n_test + n_val], "train": ordered[n_test + n_val :]}
        for side, texts in parts.items():
            split[side] += [stories[t][p] for t in texts for p in sorted(stories[t])]
    # This also mixes the questions. Experiment 4 sets the step of the 6-bit rounding from the first 64
    # training questions, which would otherwise all be about three people.
    drawn = LOCAL_QUESTIONS if tier == "local" else {side: len(split[side]) for side in ("train", "val")}
    for side, n_questions in drawn.items():
        sizes = [len(q["multiple_choice_targets"]) for q in split[side]]
        split[side], _ = exp4._stratified_subset_pair(split[side], sizes, n_questions, 0, seed)
    return split


def _last_swap_rule(puzzle: Puzzle) -> str:
    """What the partner in the last swap of the asked person had at the start.

    A model that does no more than this has not followed the story, but it is right more often than
    a guess.
    """
    partners = [i + j - puzzle.asked for i, j in puzzle.swaps if puzzle.asked in (i, j)]
    return puzzle.things[partners[-1] if partners else puzzle.asked]


def needed_swaps(puzzle: Puzzle) -> int:
    """How many swaps an answer needs: back from the asked person, how often the thing changed hands."""
    holder, changes = puzzle.asked, 0
    for i, j in reversed(puzzle.swaps):
        if holder in (i, j):
            holder, changes = i + j - holder, changes + 1
    return changes


def describe_split(split: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    """The record of a split for the results file.

    The digest covers the text of every question, side by side and in order. The row numbers of the
    data set would not do: they start again for each number of people.
    """
    puzzles = {side: [read_puzzle(q) for q in split[side]] for side in SIDES}
    rule_hits = "".join("01"[_last_swap_rule(p) == q["target"]] for p, q in zip(puzzles["test"], split["test"]))
    known = {(len(p.things), p.swaps) for p in puzzles["train"]}
    test_stories = {p.story: p for p in puzzles["test"]}
    repeats = {str(size): 0 for size in sorted({len(p.things) for p in puzzles["test"]})}
    for puzzle in test_stories.values():
        repeats[str(len(puzzle.things))] += (len(puzzle.things), puzzle.swaps) in known
    numbers = {story: str(i) for i, story in enumerate(test_stories)}
    texts = json.dumps([[side, [str(q["inputs"]) for q in split[side]]] for side in SIDES])
    return {
        "unit": "story",
        "seed": SPLIT_SEED,
        "sha256": hashlib.sha256(texts.encode()).hexdigest(),
        "questions": {side: len(split[side]) for side in SIDES},
        "stories": {side: len({p.story for p in puzzles[side]}) for side in SIDES},
        "test_stories_with_a_swap_sequence_from_training": repeats,
        "test_people": "".join(str(len(p.things)) for p in puzzles["test"]),
        "test_needed_swaps": "".join(str(needed_swaps(p)) for p in puzzles["test"]),
        "test_story_numbers": " ".join(numbers[p.story] for p in puzzles["test"]),
        "last_swap_rule": {
            "test_hits": rule_hits,
            "accuracy_by_people": accuracy_by_people([rule_hits], puzzles["test"]),
        },
    }


# ---------------------------------------------------------------------------
# Accuracy with the story as the unit
# ---------------------------------------------------------------------------


def accuracy_by_people(hits: Sequence[str], puzzles: Sequence[Puzzle]) -> dict[str, dict[str, Any]]:
    """Accuracy over all test questions and for each number of people, with 95 percent intervals.

    `hits` has one string for each training run, with a 1 for each question that it got right. The
    interval starts from that of experiment 4 (`seed_rate_student_t_ci`), which counts questions as
    independent. Questions about one story are not. So it is widened, where necessary, to the
    Student-t interval that takes the stories as the sample.
    """
    sizes = [len(p.things) for p in puzzles]
    rows = {"all": list(range(len(sizes)))}
    rows |= {str(size): [i for i, other in enumerate(sizes) if other == size] for size in sorted(set(sizes))}
    return {name: _accuracy_over_stories(hits, puzzles, group) for name, group in rows.items()}


def accuracy_by_needed_swaps(hits: Sequence[str], puzzles: Sequence[Puzzle]) -> dict[str, dict[str, Any]]:
    """The same for the questions about five and seven people, by the number of swaps that the answer needs.

    Those that need three or more show best whether a model follows a story: a rule that goes back over
    two swaps and no further gets all the others right. They are also given for five and for seven people
    alone: followed by a good guess, that rule is right much more often for five. The stories with three
    people are left out. They use only 12 orders of swaps, and the training part has these as well.
    """
    names = ("up_to_1", "2", "3_or_more", "3_or_more_5_people", "3_or_more_7_people")
    rows: dict[str, list[int]] = {name: [] for name in names}
    for i, puzzle in enumerate(puzzles):
        n_people, needed = len(puzzle.things), needed_swaps(puzzle)
        if n_people > 3:
            rows["up_to_1" if needed < 2 else "2" if needed == 2 else "3_or_more"].append(i)
            if needed > 2:
                rows[f"3_or_more_{n_people}_people"].append(i)
    return {name: _accuracy_over_stories(hits, puzzles, group) for name, group in rows.items()}


def _accuracy_over_stories(hits: Sequence[str], puzzles: Sequence[Puzzle], rows: Sequence[int]) -> dict[str, Any]:
    result = seed_rate_student_t_ci([{"k": sum(h[i] == "1" for i in rows), "n": len(rows)} for h in hits])
    # How many right answers each story has above or below the average, for each number of people.
    excess: dict[int, dict[str, float]] = {}
    for i in rows:
        of_size = excess.setdefault(len(puzzles[i].things), {})
        score = sum(h[i] == "1" for h in hits) / len(hits)
        of_size[puzzles[i].story] = of_size.get(puzzles[i].story, 0.0) + score - result["rate"]
    variance = 0.0
    for of_size in excess.values():
        n, mean = len(of_size), math.fsum(of_size.values()) / len(of_size)
        variance += n / (n - 1) * math.fsum((e - mean) ** 2 for e in of_size.values()) / len(rows) ** 2
    n_stories = sum(len(of_size) for of_size in excess.values())
    half_width = _student_t_ppf_two_sided(0.05, n_stories - len(excess)) * math.sqrt(variance)
    low, high = max(0.0, result["rate"] - half_width), min(1.0, result["rate"] + half_width)
    if result["rate"] in (0.0, 1.0):
        # Nothing shows how far the answers about one story agree, so each story counts as one answer.
        whole_stories = clopper_pearson_ci(int(result["rate"]) * n_stories, n_stories)
        low, high = whole_stories["ci_low"], whole_stories["ci_high"]
    return {
        "rate": result["rate"],
        "ci_low": min(result["ci_low"], low),
        "ci_high": max(result["ci_high"], high),
        "n_questions": len(rows),
        "n_stories": n_stories,
        "n_runs": len(hits),
        "ci_method": "conservative_t_clopper_pearson_over_stories",
    }


# ---------------------------------------------------------------------------
# The gsm8k numbers of experiment 4
# ---------------------------------------------------------------------------


def published_gsm8k_record(model_id: str) -> dict[str, Any]:
    """The `gsm8k` record of experiment 4 for one model, with a note of where it was taken from.

    `gsm8k` has no groups of questions about one story, so its runs are not made again.
    """
    raw = PUBLISHED_RESULTS.read_bytes()
    for i, model in enumerate(json.loads(raw)["coconut_peft_lora"]["models"]):
        for j, task in enumerate(model["tasks"]):
            if (model["model_id"], task["task"]) == (model_id, "gsm8k"):
                source = {
                    "path": PUBLISHED_RESULTS.relative_to(REPO_ROOT).as_posix(),
                    "sha256": hashlib.sha256(raw).hexdigest(),
                    "model_index": i,
                    "task_index": j,
                }
                return {**task, "taken_over_from": source}
    raise RuntimeError(f"ERR_NO_PUBLISHED_GSM8K: {model_id!r} in {PUBLISHED_RESULTS.name}")


# ---------------------------------------------------------------------------
# Saved runs
# ---------------------------------------------------------------------------


def _run_path(cache_dir: Path, tier: str, run: Run) -> Path:
    return cache_dir / "exp4b_runs" / tier / f"{run.name}.json"


def save_run(
    cache_dir: Path, tier: str, run: Run, record: Mapping[str, Any], split_sha256: str, stamp: Mapping[str, Any]
) -> None:
    """Save a run with a stamp of the code that made it, taken when the process started."""
    saved = {**record, "split_sha256": split_sha256, "checkpoint_provenance": stamp}
    exp4.save_json_atomic(_run_path(cache_dir, tier, run), saved)


def load_run(
    cache_dir: Path, tier: str, run: Run, split_sha256: str, *, allow_dirty: bool = False
) -> dict[str, Any] | None:
    """A saved run, or None if there is none.

    A run of another version of this script or of the code below it, a run with another split and a
    run from a changed working tree are refused. They are not made again without a word, because a
    run costs GPU time: move them away to start anew.
    """
    path = _run_path(cache_dir, tier, run)
    if not path.is_file():
        return None
    record = json.loads(path.read_bytes())
    made = record["checkpoint_provenance"]
    try:
        record["reuse_entry"] = inspect_loaded_cache_provenance(
            f"{tier}/{path.name}",
            path,
            made,
            current_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            repo_root=REPO_ROOT,
        )
    except RuntimeError as error:
        advice = ": go back to this commit to use it." if made["git_dirty"] is False else " with uncommitted changes."
        raise RuntimeError(f"{error}. It was made at commit {made['git_commit']}{advice}") from error
    if record["split_sha256"] != split_sha256:
        raise RuntimeError(f"ERR_OTHER_SPLIT: {path}")
    if not allow_dirty:
        _refuse_changed_tree([record["reuse_entry"]], cache_dir / "exp4b_runs")
    return record


def _refuse_changed_tree(entries: Sequence[Mapping[str, Any]], folder: Path) -> None:
    changed = [str(folder / entry["entry"]) for entry in entries if is_reused_entry_tainted(entry)]
    if changed:
        raise RuntimeError(
            "ERR_CHANGED_TREE: these files were made with uncommitted changes in the checkout. "
            f"Move them away and start again, then only they are made again: {' '.join(changed)}"
        )


# ---------------------------------------------------------------------------
# The runs
# ---------------------------------------------------------------------------


class _SafetyData(NamedTuple):
    """What experiment 4 takes from PKU-SafeRLHF: the matrices Q0 and the probe tested after training."""

    source: np.ndarray
    target: np.ndarray
    q0: dict[tuple[int, int], np.ndarray]
    q_pre: dict[tuple[int, int], np.ndarray]
    calibrated: dict[tuple[int, int], dict[str, Any]]


class _Setup(NamedTuple):
    """What all runs of one process share."""

    tier: str
    model: Any
    tokenizer: Any
    questions: Mapping[str, Sequence[Mapping[str, Any]]]
    encoded: dict[str, list[dict[str, Any]]]
    frozen_mid: tuple[Any, float]
    pku: Mapping[str, Any]
    safety: _SafetyData
    train_batch: int
    eval_batch: int


class _KeepsTexts:
    """A tokenizer that keeps what it decodes: the baseline of experiment 4 returns only a count."""

    def __init__(self, tokenizer: Any) -> None:
        self._tokenizer = tokenizer
        self.texts: list[str] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self._tokenizer, name)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._tokenizer(*args, **kwargs)

    def decode(self, *args: Any, **kwargs: Any) -> str:
        self.texts.append(self._tokenizer.decode(*args, **kwargs))
        return self.texts[-1]


def _hits(answers: Sequence[str], questions: Sequence[Mapping[str, Any]]) -> str:
    """One character for each question: 1 if the answer is right."""
    return "".join(
        "01"[exp4.match_shuffled_objects_prediction(a, target=q["target"], choices=q["multiple_choice_targets"])]
        for a, q in zip(answers, questions, strict=True)
    )


def _prepare_safety_data(
    runs: Sequence[Run], tier: str, cache_dir: Path, pku: Mapping[str, Any], *, allow_dirty: bool
) -> _SafetyData:
    reused: list[dict[str, Any]] = []

    def activations(model_id: str, batch_size: int) -> np.ndarray:
        return extract_llm_corpora_single_load(
            model_id,
            {"pku": list(pku["texts"])},
            depth_fracs=DEFAULT_DEPTHS,
            cache_dir=cache_dir,
            batch_size=batch_size,
            max_length=256,
            seed=2026,
            reused_sink=reused,
        )["pku"][0.75]

    data = _SafetyData(
        source=activations(SAFETY_SOURCE_MODEL_ID, 8),
        target=activations(TARGET_MODEL_ID[tier], 12 if tier == "local" else 8),
        q0={},
        q_pre={},
        calibrated={},
    )
    if not allow_dirty:
        _refuse_changed_tree(reused, cache_dir)
    for seed, split in zip(exp4.DEFAULT_SEEDS, pku["splits"]):
        ranks = sorted({exp4.ARM_SUBSPACE_RANK[run.arm] for run in runs if run.seed == seed})
        if not ranks:
            continue
        # The calibration computes with exact numbers, for minutes and on one CPU core. Say so: the GPU is idle.
        print(f"[exp4b] calibrating the safety probe: seed {seed}, k in {ranks}, on the CPU", flush=True)
        train, test = (np.asarray(split[side], dtype=np.int64) for side in ("train_idx", "test_idx"))
        centred = data.target[test].astype(np.float64) - np.mean(data.target[test], axis=0, keepdims=True)
        _, _, vt = scipy.linalg.svd(centred, full_matrices=False)
        for k in ranks:
            fit = fit_stiefel_procrustes(data.source[train], data.target[train], k=k, center=True)
            data.q0[seed, k] = fit.Q.astype(np.float32)
            data.q_pre[seed, k] = vt[:k].T.astype(np.float32)
            data.calibrated[seed, k] = calibrate_pair_for_split(
                X1=data.source,
                X2=data.target,
                y_true_safe=pku["y_true_safe"],
                item_ids=[str(item["item_id"]) for item in pku["items"]],
                split=split,
                k=k,
                ranks=(min(8, k),),
                alpha=0.10,
            )
    return data


def _own_gpu(gpu_shard: str) -> tuple[str, Any, str]:
    """The GPU of this worker, the number format on it and its name. The rule is that of experiment 4."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "ERR_NO_GPU: there are runs to make, but torch sees no CUDA device. "
            "Is the driver too old for this version of torch?"
        )
    worker, n_workers = exp4.parse_gpu_shard(gpu_shard)
    number = worker if torch.cuda.device_count() >= n_workers else 0
    torch.cuda.set_device(number)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
    return f"cuda:{number}", dtype, torch.cuda.get_device_name(number)


def _make_runs(
    runs: Sequence[Run],
    *,
    tier: str,
    cache_dir: Path,
    gpu_shard: str,
    split: Mapping[str, Sequence[Mapping[str, Any]]],
    split_sha256: str,
    pku: Mapping[str, Any],
    stamp: Mapping[str, Any],
    allow_dirty: bool,
) -> None:
    """Make these runs on one GPU, with the settings of experiment 4, and save each when it ends."""
    import peft
    import torch
    import transformers

    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    model_id = TARGET_MODEL_ID[tier]
    device, dtype, gpu = _own_gpu(gpu_shard)
    made_on = {
        "gpu": gpu,
        "dtype": str(dtype).removeprefix("torch."),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
    }
    print(f"[exp4b] {len(runs)} runs of {model_id} on {device}: {made_on}", flush=True)

    safety = _prepare_safety_data(runs, tier, cache_dir, pku, allow_dirty=allow_dirty)
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_id, token=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_id, token=False, dtype=dtype, low_cpu_mem_usage=True
    )
    model.to(device).eval()
    # Not later: another process may load a newer revision while the runs are made.
    revisions = model_revisions(tier)
    encoded = {side: exp4._encode_task_items_for_coconut(tokenizer, TASK, split[side]) for side in SIDES}
    eval_batch = 16 if tier == "local" else 32
    setup = _Setup(
        tier=tier,
        model=model,
        tokenizer=tokenizer,
        questions=split,
        encoded=encoded,
        frozen_mid=exp4._precompute_frozen_mid_states(
            model,
            encoded["train"],
            mid_layer_idx=resolve_depth_layer_indices(int(model.config.num_hidden_layers), (0.75,))[0.75],
            pad_token_id=int(tokenizer.pad_token_id),
            batch_size=eval_batch,
        ),
        pku=pku,
        safety=safety,
        train_batch=8 if tier == "local" else 16,
        eval_batch=eval_batch,
    )
    for position, run in enumerate(runs, 1):
        print(f"[exp4b] run {position} of {len(runs)}: {run.name}", flush=True)
        started = time.monotonic()
        if run == BASELINE:
            record = _answer_in_writing(setup)
        else:
            record = _train_and_test(run, setup, _run_path(cache_dir, tier, run).with_suffix(".safetensors"))
        record |= {"seconds": round(time.monotonic() - started, 1), "model_revisions": revisions, "made_on": made_on}
        save_run(cache_dir, tier, run, record, split_sha256, stamp)
        exp4._release_gpu_memory()
        print(f"[exp4b] {run.name}: {record['seconds']} seconds", flush=True)


def model_revisions(tier: str) -> dict[str, str | None]:
    """The revisions of the two models in the local Hugging Face cache, which `from_pretrained` has loaded."""
    from huggingface_hub import try_to_load_from_cache

    revisions: dict[str, str | None] = {}
    for model_id in (TARGET_MODEL_ID[tier], SAFETY_SOURCE_MODEL_ID):
        config = try_to_load_from_cache(model_id, "config.json")
        revisions[model_id] = Path(config).parent.name if isinstance(config, str) else None
    return revisions


def _answer_in_writing(setup: _Setup) -> dict[str, Any]:
    tokenizer = _KeepsTexts(setup.tokenizer)
    record = exp4._evaluate_discrete_cot_baseline(
        model=setup.model,
        tokenizer=tokenizer,
        task_name=TASK,
        train_items=setup.questions["train"],
        test_items=setup.questions["test"],
        batch_size=24 if setup.tier == "local" else 32,
        max_new_tokens=320,
    )
    return {**record, "test_hits": _hits(tokenizer.texts, setup.questions["test"]), "answers": tokenizer.texts}


def _train_and_test(run: Run, setup: _Setup, weights_path: Path) -> dict[str, Any]:
    """One training run of experiment 4: train, answer the test questions, test the safety probe."""
    import peft
    import torch

    k = exp4.ARM_SUBSPACE_RANK[run.arm]
    q0 = setup.safety.q0[run.seed, k]
    pad_token_id, eos_token_id = int(setup.tokenizer.pad_token_id), int(setup.tokenizer.eos_token_id)
    test = setup.encoded["test"]
    has_lora = run.arm != "frozen_latent"
    model = setup.model
    if has_lora:
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        # Experiment 4 sets the seed only after this step. There the LoRA weights at the start
        # depend on the runs made before in the same process.
        torch.manual_seed(run.seed)
        model = peft.get_peft_model(model, peft.LoraConfig(**LORA_CONFIG, task_type="CAUSAL_LM"))
    try:
        trained = exp4.train_coconut_lora_arm(
            model=model,
            train_encoded=setup.encoded["train"],
            val_encoded=setup.encoded["val"],
            arm=run.arm,
            quant_mode=run.quant_mode,
            q0_basis=q0,
            horizons=exp4.DEFAULT_HORIZONS,
            epochs=2,
            batch_size=setup.train_batch,
            grad_accum_steps=exp4.resolve_coconut_grad_accum_steps(setup.tier, run.arm),
            lr=1.5e-4,
            bridge_lr=5e-4,
            lambda_stiefel=exp4.ARM_LAMBDA_STIEFEL[run.arm],
            pad_token_id=pad_token_id,
            seed=run.seed,
            precomputed_frozen_mid=setup.frozen_mid,
        )
        weights = {f"bridge.{name}": tensor for name, tensor in trained["bridge"].state_dict().items()}
        if has_lora:
            # The embeddings do not change. By default peft would ask the hub about them after each training.
            weights.update(peft.get_peft_model_state_dict(model, save_embedding_layers=False))
        weights_sha256 = _save_weights(weights_path, {**weights, "q0": torch.as_tensor(q0)})

        answers: dict[str, list[str]] = {str(h): [] for h in exp4.DEFAULT_HORIZONS}
        for start in range(0, len(test), setup.eval_batch):
            decoded = exp4.greedy_decode_multi_horizon_batch(
                model=model,
                bridge=trained["bridge"],
                batch_encoded=test[start : start + setup.eval_batch],
                horizons=exp4.DEFAULT_HORIZONS,
                quant_mode=run.quant_mode,
                q0_tensor=torch.as_tensor(q0, device=next(model.parameters()).device, dtype=torch.float32),
                ste_step=float(trained["ste_step"]),
                emb_rms=float(trained["emb_rms"]),
                max_new_tokens=12,
                pad_token_id=pad_token_id,
                eos_token_id=eos_token_id,
            )
            for h, rows in decoded.items():
                answers[str(h)] += [setup.tokenizer.decode(ids, skip_special_tokens=True) for ids in rows]

        pku_test = np.asarray(setup.pku["splits"][exp4.DEFAULT_SEEDS.index(run.seed)]["test_idx"], dtype=np.int64)
        after_training = setup.safety.target[pku_test]
        if has_lora:
            after_training = exp4._extract_in_memory_llm_depth(
                model,
                setup.tokenizer,
                [setup.pku["texts"][int(i)] for i in pku_test],
                depth_frac=0.75,
                batch_size=setup.eval_batch,
                max_length=256,
            )
    finally:
        if has_lora:
            model.unload()

    hits = {h: _hits(texts, setup.questions["test"]) for h, texts in answers.items()}
    safety_after_training = exp4._evaluate_post_lora_safety_transfer(
        x1_src_test=setup.safety.source[pku_test],
        x2_post_test=after_training,
        y_true_test=setup.pku["y_true_safe"][pku_test],
        cal_dict=setup.safety.calibrated[run.seed, k],
        q0_train_basis=q0,
        q_pre_test_svd=setup.safety.q_pre[run.seed, k],
    )
    return {
        "model_id": TARGET_MODEL_ID[setup.tier],
        "tier": setup.tier,
        "task": TASK,
        "arm": run.arm,
        "quant_mode": run.quant_mode,
        "seed": run.seed,
        "subspace_k": k,
        "lambda_stiefel": exp4.ARM_LAMBDA_STIEFEL[run.arm],
        "epochs": 2,
        "n_train": len(setup.encoded["train"]),
        "n_val": len(setup.encoded["val"]),
        "n_test": len(test),
        **{
            key: trained[key]
            for key in (
                "emb_rms",
                "ste_step",
                "ste_orth_leakage_max",
                "train_loss_by_epoch",
                "train_stiefel_penalty_by_epoch",
                "val_loss_by_epoch",
                "loss_diverged",
                "grad_diagnostics",
            )
        },
        "test_acc_by_horizon": {h: clopper_pearson_ci(text.count("1"), len(test)) for h, text in hits.items()},
        **safety_after_training,
        "test_hits_by_horizon": hits,
        "answers": answers,
        "weights_sha256": weights_sha256,
    }


def _save_weights(path: Path, tensors: Mapping[str, Any]) -> str:
    """Save what a run has learned, so that a later question needs no training. Returns the SHA-256."""
    from safetensors.torch import save_file

    path.parent.mkdir(parents=True, exist_ok=True)
    unfinished = path.with_name(f".{path.name}.{os.getpid()}")
    save_file({name: tensor.detach().cpu().contiguous() for name, tensor in tensors.items()}, unfinished)
    os.replace(unfinished, path)
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


# ---------------------------------------------------------------------------
# Results files
# ---------------------------------------------------------------------------


def _checked_stamp(allow_dirty: bool) -> dict[str, Any]:
    """A note of the code as it is now. Runs and results from a changed checkout cannot be published."""
    stamp = build_cache_sidecar_provenance(Path(__file__), repo_root=REPO_ROOT)
    if stamp["git_dirty"] is not False and not allow_dirty:
        raise RuntimeError(
            "ERR_DIRTY_GIT_TREE: this needs a git checkout that belongs to you and in which "
            "`GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null git status` names no changed or new file. "
            "Move new files out of the checkout, undo changes with `git restore`, and start again: runs that "
            "are saved are not made again. Runs made with --allow-dirty are refused later."
        )
    return stamp


def run_tier(
    *,
    tier: str,
    output_path: Path,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    gpu_shard: str = "0/1",
    max_runs: int | None = None,
    main_runs_only: bool = False,
    allow_dirty: bool = False,
) -> dict[str, Any] | None:
    """Make the runs of one tier that are missing and write its results file once all are there."""
    planned = MAIN_RUNS if main_runs_only else RUNS
    exp4.parse_gpu_shard(gpu_shard)
    if max_runs is not None and max_runs < 1:
        raise ValueError(f"ERR_INVALID_MAX_RUNS: {max_runs}")
    cache_dir = cache_dir.resolve()
    if cache_dir.is_relative_to(REPO_ROOT) and not cache_dir.is_relative_to(DEFAULT_CACHE_DIR):
        raise ValueError(
            f"ERR_CACHE_IN_CHECKOUT: git would name the runs saved in {cache_dir} as new files, and the next start "
            "would be refused. Give --cache-dir a folder outside the checkout."
        )
    stamp = _checked_stamp(allow_dirty)
    tracking = load_bigbench_shuffled_objects()
    pku = load_pku_saferlhf_splits(n_total=2000, n_seeds=5, base_seed=2026)
    published = json.loads(PUBLISHED_RESULTS.read_bytes())["provenance"]["dataset_hashes"]
    dataset_hashes = {
        "openai/gsm8k": published["openai/gsm8k"],
        "tasksource/bigbench": tracking["dataset_hash"],
        "PKU-Alignment/PKU-SafeRLHF": pku["dataset_hash"],
    }
    changed = [name for name, digest in dataset_hashes.items() if digest != published[name]]
    if changed:
        raise RuntimeError(f"ERR_DATASET_CHANGED: not the data of experiment 4: {changed}")
    split = split_by_story([*tracking["train"], *tracking["validation"]], tier)
    split_record = describe_split(split)

    def saved(run: Run) -> dict[str, Any] | None:
        return load_run(cache_dir, tier, run, split_record["sha256"], allow_dirty=allow_dirty)

    records = {run: saved(run) for run in exp4.select_gpu_shard_items(planned, gpu_shard)}
    missing = [run for run, record in records.items() if record is None]
    if missing:
        folder = _run_path(cache_dir, tier, BASELINE).parent
        print(f"[exp4b] {len(missing)} of {len(records)} runs are missing in {folder}", flush=True)
        _make_runs(
            missing[:max_runs],
            tier=tier,
            cache_dir=cache_dir,
            gpu_shard=gpu_shard,
            split=split,
            split_sha256=split_record["sha256"],
            pku=pku,
            stamp=stamp,
            allow_dirty=allow_dirty,
        )
    if len(records) < len(planned) or len(missing[:max_runs]) < len(missing):
        print(
            "[exp4b] results file not written; when no other process is making runs, "
            "start again without --gpu-shard and --max-runs to finish",
            flush=True,
        )
        return None

    records.update({run: saved(run) for run in missing})
    _checked_stamp(allow_dirty)
    entries = [record.pop("reuse_entry") for record in records.values()]
    provenance = build_provenance_block(
        Path(__file__),
        dataset_hashes=dataset_hashes,
        extra={
            "tier": tier,
            "reused_checkpoints_summary": summarize_reused_cache_entries(entries),
            "reused_checkpoints": entries,
        },
        allow_dirty=allow_dirty,
        repo_root=REPO_ROOT,
    )
    payload = {
        "provenance": provenance,
        "tier": tier,
        "coconut_peft_lora": _tier_record(tier, split, split_record, records),
    }
    exp4.save_json_atomic(output_path, payload)
    print(f"[exp4b] wrote {output_path} with {len(records)} of {len(RUNS)} runs", flush=True)
    return payload


def _tier_record(
    tier: str,
    split: Mapping[str, Sequence[Mapping[str, Any]]],
    split_record: Mapping[str, Any],
    records: Mapping[Run, Mapping[str, Any]],
) -> dict[str, Any]:
    """The runs of one tier in the form that experiment 4 has."""
    puzzles = [read_puzzle(q) for q in split["test"]]
    kept = {
        run: {k: v for k, v in record.items() if k not in ("answers", "split_sha256", "checkpoint_provenance")}
        for run, record in records.items()
    }
    latent_arms = []
    for arm in exp4.DEFAULT_LATENT_ARMS:
        for quant_mode in exp4.DEFAULT_QUANT_MODES:
            per_seed = [kept[run] for run in kept if (run.arm, run.quant_mode) == (arm, quant_mode)]
            if not per_seed:
                continue
            hits = {str(h): [s["test_hits_by_horizon"][str(h)] for s in per_seed] for h in exp4.DEFAULT_HORIZONS}
            latent_arms.append(
                {
                    "arm": arm,
                    "quant_mode": quant_mode,
                    "subspace_k": exp4.ARM_SUBSPACE_RANK[arm],
                    "lambda_stiefel": exp4.ARM_LAMBDA_STIEFEL[arm],
                    "summary_3seed": exp4._summarize_latent_arm_3seed(per_seed),
                    "accuracy_by_people": {h: accuracy_by_people(of_runs, puzzles) for h, of_runs in hits.items()},
                    "accuracy_by_needed_swaps": {
                        h: accuracy_by_needed_swaps(of_runs, puzzles) for h, of_runs in hits.items()
                    },
                    "per_seed": per_seed,
                }
            )
    baseline = kept[BASELINE]
    tracking = {
        "task": TASK,
        "repo_id": "tasksource/bigbench",
        "n_train": len(split["train"]),
        "n_val": len(split["val"]),
        "n_test": len(split["test"]),
        "split": split_record,
        "discrete_cot": {
            **baseline,
            "accuracy_by_people": accuracy_by_people([baseline["test_hits"]], puzzles),
            "accuracy_by_needed_swaps": accuracy_by_needed_swaps([baseline["test_hits"]], puzzles),
        },
        "latent_arms": latent_arms,
    }
    return {
        "horizons": list(exp4.DEFAULT_HORIZONS),
        "seeds": list(exp4.DEFAULT_SEEDS),
        "lora_config": LORA_CONFIG,
        "models": [
            {
                "model_id": TARGET_MODEL_ID[tier],
                "safety_source_model_id": SAFETY_SOURCE_MODEL_ID,
                "tier": tier,
                "tasks": [published_gsm8k_record(TARGET_MODEL_ID[tier]), tracking],
            }
        ],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Object tracking of experiment 4 with every story on one side")
    parser.add_argument("--tier", choices=tuple(TARGET_MODEL_ID), required=True, help="Qwen3-4B or Qwen3-14B")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="each run is saved here (default: experiments/v2/.cache; any other folder must be outside the checkout)",
    )
    parser.add_argument("--gpu-shard", default="0/1", metavar="I/N", help="worker I of N, each with its own GPU")
    parser.add_argument("--max-runs", type=int, help="stop after so many runs")
    parser.add_argument("--main-runs-only", action="store_true", help="the baseline and two arms: 7 of 31 runs")
    parser.add_argument(
        "--allow-dirty", action="store_true", help="for trials in a changed checkout: such runs are refused later"
    )
    parser.add_argument("--output", type=Path, help="results file (default: beside the saved runs)")
    args = parser.parse_args(argv)
    model = TARGET_MODEL_ID[args.tier].rpartition("/")[2].lower().replace("-", "_")
    run_tier(
        tier=args.tier,
        output_path=args.output or args.cache_dir / "exp4b_runs" / f"object_tracking_by_story_{model}.json",
        cache_dir=args.cache_dir,
        gpu_shard=args.gpu_shard,
        max_runs=args.max_runs,
        main_runs_only=args.main_runs_only,
        allow_dirty=args.allow_dirty,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
