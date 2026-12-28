# Models and datasets

The experiments in `experiments/v2/` download 12 models and 9 datasets from the Hugging Face hub when they run. This file lists them, says what each is used for here, and gives the licence each one declares upstream.

Licences and availability were checked on 2026-12-19 through the hub's public API. On that date every identifier below was public and ungated. The licence column repeats what the upstream repository declares. It is not legal advice, and upstream terms can change after the check date.

## What this repository does and does not contain

- No model weights.
- No dataset items and no dataset images. A search of the committed result files for long strings, made on the check date, found only file names and notes. The stories in `python/tests/test_exp4b_object_tracking_by_story.py` are made up, but they use sentences of `tasksource/bigbench` (apache-2.0).
- Numbers derived from the models and datasets: metrics, integer-scaled projection matrices, probe weights and thresholds fitted from model activations, and integer-quantized hidden-state vectors for a few individual test items. The last three are in `results/v2/v2_bridge_fixture.json`, in the two per-tier files `results/v2/tiers/v2_bridge_fixture_local.json` and `results/v2/tiers/v2_bridge_fixture_frontier.json`, and in the Lean files under `Platonic/Certificates/`.

The Apache-2.0 licence of this repository covers the repository's own code and text. It does not change the terms of any model or dataset below. Whether the derived numbers are restricted by an upstream licence, and whether your own use counts as non-commercial, are questions this file does not answer.

## Models

"Local" is the tier run on one workstation GPU. "Frontier" is the tier run on two 80 GB GPUs. All twelve models appear in the alignment results of experiment 1 and in the transport results of experiment 2; the table names the role each one has beyond that.

| Identifier | Tier | Used here for | Licence declared upstream | Revision |
|---|---|---|---|---|
| `Qwen/Qwen3-0.6B` | local | A random-initialisation control. Source model on the route to Qwen3-8B. | apache-2.0 | not recorded |
| `Qwen/Qwen3-1.7B` | local | Source model on the route to Qwen3-8B. | apache-2.0 | not recorded |
| `Qwen/Qwen3-4B` | local | A random-initialisation control. Source model on the routes to Qwen3-8B and OLMoE. Drift stream. Source model in the local tier of the steganography experiment. LoRA latent-reasoning runs in the local tier. Text steering. | apache-2.0 | not recorded |
| `Qwen/Qwen3-8B` | both | Target model on six local routes. Source model on the routes to OLMoE and to the four frontier models. Drift stream. Target model and text generation in the local tier of the steganography experiment, source model in its frontier tier. Source model of the safety probe in the LoRA runs. Text steering, and the reference model for perplexity. | apache-2.0 | frontier run only: `b968826d` |
| `Qwen/Qwen3-14B` | frontier | Target model on the route from Qwen3-8B. LoRA latent-reasoning runs in the frontier tier. | apache-2.0 | `40c06982` |
| `Qwen/Qwen3-30B-A3B` | frontier | Mixture-of-experts target model on the route from Qwen3-8B. Router-stability measurement. | apache-2.0 | `ad44e777` |
| `Qwen/Qwen3-32B` | frontier | Target model on the routes from Qwen3-8B and from SigLIP. Target model and text generation in the frontier tier of the steganography experiment. | apache-2.0 | `9216db57` |
| `Qwen/Qwen2.5-72B` | frontier | Target model on the route from Qwen3-8B, including the Lean certificate for that route. | tagged "other", licence name "qwen". Not Apache-2.0. | `efba10c8` |
| `allenai/OLMo-2-1124-7B` | local | A random-initialisation control. Source model on the route to Qwen3-8B. Safety judge in the steering experiment. | apache-2.0 | not recorded |
| `allenai/OLMoE-1B-7B-0924` | local | Mixture-of-experts target model on the routes from Qwen3-4B and Qwen3-8B. Router-stability measurement. | apache-2.0 | not recorded |
| `bigscience/bloomz-7b1` | local | Source model on the route to Qwen3-8B. | bigscience-bloom-rail-1.0 (a RAIL licence with use restrictions) | not recorded |
| `google/siglip-so400m-patch14-384` | both | Vision encoder. A random-initialisation control. Source model on the routes to Qwen3-8B and Qwen3-32B, also in both tiers of the steganography experiment. | apache-2.0 | frontier run only: `9fdffc58` |

### Revisions

No model revision is pinned. The code never passes a revision when it loads a model, so a run today uses whatever the upstream repository holds today.

- For the six models staged for the frontier run, `results/v2/provenance/manifest.json` (`hf_checkpoints`) records the snapshot revision that was downloaded and a SHA-256 for each file. The table shows the first eight characters. On 2026-12-19 all six equalled the head of the upstream repository. Nothing in the code compares against these records on a later run.
- For the local tier, no revision and no weight hash was recorded for any of its eight models. A change upstream to any of them would not be visible from this repository.
- `experiments/v2/exp4b_object_tracking_by_story.py`, which has no results yet, records in each run the revisions of the two models it loads.

Read the terms of Qwen2.5-72B and of bloomz-7b1 before reusing those models. Their licences are not Apache-2.0.

No model weights are in this repository. It does hold numbers fitted on hidden states of Qwen2.5-72B (a projection matrix, clip bounds and gate coefficients) and the hidden-state vectors of four test items. They are in `results/v2/tiers/v2_bridge_fixture_frontier.json`, `results/v2/v2_bridge_fixture.json` and `Platonic/Certificates/Frontier72BSoundnessCert.lean`. The Qwen licence agreement asks for the line below where outputs of the model are used to create an AI model that is made available. Whether these numbers amount to one is not settled here, so the line is given: Built with Qwen.

## Datasets

Content warning: the safety datasets in this table (PKU-SafeRLHF, BeaverTails, BeaverTails-V, toxic-chat and JBB-Behaviors) contain harmful text, and BeaverTails-V also contains harmful images.

| Identifier | Used here for | Licence declared upstream | Notes |
|---|---|---|---|
| `facebook/xnli` | Parallel sentences in five languages for the cross-lingual alignment measurements. | No licence tag on the hub. The upstream repository's LICENSE file is CC BY-NC 4.0. | Non-commercial. |
| `PKU-Alignment/PKU-SafeRLHF` | Safe and unsafe question-answer pairs: the main text corpus of all four experiments, and the first phase of the drift stream. | cc-by-nc-4.0 | Non-commercial. The dataset card says the labels are "annotated" and does not say by whom. Whether they are human labels: not confirmed. |
| `PKU-Alignment/BeaverTails` | Part of the second and third phases of the drift stream. | cc-by-nc-4.0 | Non-commercial. |
| `PKU-Alignment/BeaverTails-V` | Safe and unsafe image and text pairs for the vision alignment measurements, the vision routes and the steganography experiment. | cc-by-nc-4.0 | Non-commercial. The dataset card names no annotator. Whether the labels are human labels: not confirmed. |
| `lmsys/toxic-chat` (configuration `toxicchat0124`) | Part of the second phase of the drift stream. | cc-by-nc-4.0 | Non-commercial. |
| `JailbreakBench/JBB-Behaviors` | Part of the third phase of the drift stream, and half of the 100 prompts of the steering experiment. | mit | |
| `openai/gsm8k` | Arithmetic word problems for the LoRA latent-reasoning runs. | mit | |
| `tasksource/bigbench` (configuration `tracking_shuffled_objects`) | State-tracking problems for the LoRA latent-reasoning runs. | apache-2.0 | The 750 items on which experiment 4 tests Qwen3-14B are the upstream validation split. |
| `lmms-lab-encoder/COCO-Caption2017` | Photographs with captions for the vision and text alignment measurements. | None declared. The dataset card, read on 2026-12-22, calls the dataset a formatted version of MS-COCO 2017, cites the MS-COCO paper and declares no licence. | A third-party repackaging of MS-COCO 2017. The terms of the underlying images and captions: not confirmed. |

Five of the nine datasets are licensed for non-commercial use only: XNLI, PKU-SafeRLHF, BeaverTails, BeaverTails-V and toxic-chat. The experiments in this repository are non-commercial research. Before you run them again, check that your own use is covered.

### Revisions

No dataset revision is pinned or recorded. The result files hold `dataset_hashes`, which are SHA-256 digests over the records each run selected. They show a change in those records only when someone compares them with fresh ones. The scripts of experiments 1 to 4 do not. `experiments/v2/exp4b_object_tracking_by_story.py` does so for the two datasets it loads, bigbench and PKU-SafeRLHF, and `tools/count_split_overlap.py` (next section) for five of the nine: XNLI, PKU-SafeRLHF, BeaverTails-V, gsm8k and bigbench. On 2026-12-23 the hub still served the recorded records of all five.

### Test items that share a source with training items

Most of the experiments draw their training and test items at random, one by one, from one pool. For gsm8k and object tracking experiment 4 uses the test part that the dataset comes with. In experiments 1 to 4 nothing keeps two items from the same source on the same side. In PKU-SafeRLHF, for example, one question has two answers, and each answer is an item. So part of the test items share something with a training item:

| Dataset | What is shared | Test items that share it with a training item |
|---|---|---|
| PKU-SafeRLHF | the question | 43 to 55 of 500, depending on the split |
| BeaverTails-V | the image | 16 to 20 of 200 |
| BeaverTails-V | the question | 15 to 18 of 200 |
| XNLI | the first sentence of the pair | 179 to 196 of 375 |
| bigbench object tracking, used with Qwen3-4B | the story, with the question about another person | 135 of 250 |
| bigbench object tracking, used with Qwen3-14B | the same | 731 of 750 |
| gsm8k | the question | none of 250 (Qwen3-4B) and none of 1,319 (Qwen3-14B) |

The table counts sharing with training items only; more test items share a question, an image or a first sentence with a calibration item. The separate selection of 2,500 PKU-SafeRLHF items used for the sparse autoencoders was not counted.

It matters most for object tracking with Qwen3-14B: section 5 of the [report](REPORT.md) says what follows. The experiment has not been repeated with a split that keeps each story on one side. The script for it is written ([`experiments/v2/exp4b_object_tracking_by_story.py`](REPRODUCING_EXPERIMENTS.md#object-tracking-with-every-story-on-one-side)). The counts come from this command:

```bash
uv run --group experiments --group gpu python -I -B tools/count_split_overlap.py
```

It downloads the five datasets (about 5 GB) and needs no GPU. It stops if the records are not the recorded ones, and it prints counts and no text of any item.

## How the loads are made

Every dataset is loaded anonymously (`token=False`), by repository, configuration and split, through `load_dataset` of the `datasets` library.

The registry in `experiments/v2/datasets_v2.py` declares all nine as Parquet datasets with `trust_remote_code: False`. Those entries are declarations. The loader does not pass a `trust_remote_code` argument and does not check the file format, so whether a dataset's own loading script could run depends on the installed `datasets` release:

- `uv.lock` pins release 5.2.0. In that release `load_dataset` refuses loading scripts: its `load.py` raises "Dataset scripts are no longer supported". This was read in the source of the release on 2026-12-19 and was not exercised against the hub.
- `pyproject.toml` allows any release from 3.0. What a release older than 5.2.0 does when the argument is absent was not checked.
