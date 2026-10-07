<div align="center">

**Reading historic Barbados handwriting, one line at a time**

1st place solution · [R.O.A.D. Barbados Historic Handwriting Challenge](https://zindi.africa/competitions/road-barbados-historic-handwriting-challenge) on Zindi

[![Zindi](https://img.shields.io/badge/Zindi-1st%20place-f58220?style=flat-square)](https://zindi.africa/competitions/road-barbados-historic-handwriting-challenge/leaderboard)
[![Weights](https://img.shields.io/badge/weights-Hugging%20Face-1e3a5f?style=flat-square)](https://huggingface.co/DariusTheGeek/road-weights)
[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11-3776ab?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.10%20%7C%202.11-ee4c2c?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![CUDA](https://img.shields.io/badge/CUDA-12.8-76b900?style=flat-square&logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![GPU](https://img.shields.io/badge/GPU-one%2048%20GB%20card-5c6bc0?style=flat-square)](#4--hardware-and-run-time)

</div>

<br>

The task: transcribe **1,374 handwritten lines** from historic Barbados deeds, learning from **4,098 transcribed
lines**. **8 models × 5 folds** read every test line. Single-strip models see the whole line; nine-view
models see the whole line, six overlapping word-aligned windows and two filtered copies of the whole line. A
**weighted vote** writes the answer. An **aligner** uses the supplied transcripts to locate words in training
images; separate **word-boundary models** predict the positions in test images. Scores: **0.9331** on the private
leaderboard (1st place), **0.9361** on the public leaderboard and **0.9306** out-of-fold CV. Every step, with its
own picture: [SOLUTION.md](SOLUTION.md).

<br>

<div align="center">

<img src="assets/scoreboard.png" width="85%" alt="Private leaderboard 0.9331, 1st place; public leaderboard 0.9361; CV 0.9306, 5-fold out-of-fold over all 4,098 training lines. 8 models × 5 folds; about 53 GPU-hours to read the test set; 320–330 GPU-hours to train; 63.5 GB of weights">

[Quick start](#1--quick-start) · [Pipeline](#2--pipeline-at-a-glance) · [Results](#3--results) ·
[Hardware](#4--hardware-and-run-time) · [Training](#5--training) · [Data](#6--data) · [Weights](#7--weights) ·
[Environments](#8--environments-and-configuration) · [Layout](#9--repository-layout) ·
[Limitations](#10--limitations)

</div>

<br>

## 1 · Quick start

*Four ways to run it, from a one-minute rebuild on a CPU to full training.*

| Needs | For |
|---|---|
| Linux (tested on Ubuntu 22.04) with `python3`, `pip`, `curl`, `g++` and the zlib headers | everything |
| Internet: PyPI, the PyTorch wheels, GitHub, Hugging Face and the [line images](https://storage.googleapis.com/road-handwriting/images.zip) (442 MB) | install, data, weights |
| One NVIDIA GPU with 48 GB and a CUDA 12.8 driver | spot check, full, train |
| Disk, environments included: about 140 GB for inference; 500 GB for training, enough to keep every checkpoint | full run / train |
| 64 GB system RAM recommended for inference; 128 GB for training (planning estimates; host peaks not measured) | full run / train |

Choose the installation for your run:

| Run | Install |
|---|---|
| **Spot check, full inference or training** | `bash install.sh` — all six pinned environments in `.venvs/` |
| **CPU quick mode only** | `bash install.sh core` |

| | Command | Time (about) | What you get |
|---|---|:---:|---|
| **Quick** | `bash run_inference.sh --quick` | 1 min · CPU | reference replay only; checks the frozen predictions |
| **Spot check** | `bash run_inference.sh --limit 20` | 1 h · GPU | 20 test lines; every reading compared with the shipped ones |
| **Full** | `bash run_inference.sh` | 53 h · GPU | every test line, read by every model |
| **Train** | `bash run_training.sh --release my-run` | 320–330 h · GPU, estimated | every model from its public base, then a new release |

> **A complete test run’s answer** lands in `outputs/submission/final_submission.csv`: header `ID,Target`, each of the
> 1,374 test IDs once, in `Test.csv` order. The file shipped there is the scored answer; a run that writes a new
> answer deletes it first.

- **More GPUs:** `--gpus 0,1,2,3` spreads the folds over four cards; full inference then takes about 21 h.
- **Quick mode:** reads no images or weights and cannot validate a new release; it rejects `--release`.
- **Exact reproduction:** `bash run_inference.sh --strict-reference` fails unless the full output matches the frozen
  submission byte for byte. Without it, the check reports differences from the shipped predictions instead of failing.
- **After training:** `bash run_inference.sh --release my-run` reads with the new release.
- **Stopped?** Rerun the same command: finished work is checked and skipped. Logs are in
  `outputs/runs/<release>/logs/<step>/`.
- **Small differences are normal:** GPU results are not guaranteed bit-exact; card models, drivers and kernel choices
  can change a reading slightly. A spot check can therefore show a few readings that differ from the shipped ones;
  the answers rarely change.

<br>

## 2 · Pipeline at a glance

*Seven steps, from transcribed lines to one answer per test line. Each step, with its own picture:
[SOLUTION.md](SOLUTION.md).*

<img src="assets/pipeline-overview.png" alt="Training: folds, alignment, extra crops and word boundaries. Prediction: 8 models × 5 folds, 47 votes and one answer per test line." width="100%">

<p align="center"><sub><b>Figure 1.</b> Top row: learning from the training lines. Bottom row: reading the test lines.</sub></p>

<br>

## 3 · Results

*Out-of-fold scores over all 4,098 training lines: each line is read by the model versions that never trained on
it.*

| Model | Votes | OOF score | CER % | WER % | Licence | Commercial |
|---|:---:|:---:|:---:|:---:|---|:---:|
| ***Vision-language models*** | | | | | | |
| Qwen3.5 9B · nine views | 5 | **0.9181** | 3.62 | 12.93 | [Apache-2.0](https://huggingface.co/Qwen/Qwen3.5-9B) | ✓ |
| LightOnOCR-2 1B · nine views | 6 | 0.9169 | 3.72 | 13.07 | [Apache-2.0](https://huggingface.co/lightonai/LightOnOCR-2-1B-base) | ✓ |
| Qwen3-VL 8B · nine views | 5 | 0.9166 | 3.71 | 13.13 | [Apache-2.0](https://huggingface.co/unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit) | ✓ |
| Qwen3.5 9B · single strip | 5 | 0.9165 | 3.70 | 13.16 | [Apache-2.0](https://huggingface.co/Qwen/Qwen3.5-9B) | ✓ |
| LightOnOCR-2 1B · single strip | 6 | 0.9143 | 3.81 | 13.48 | [Apache-2.0](https://huggingface.co/lightonai/LightOnOCR-2-1B-base) | ✓ |
| Qwen3-VL 8B · single strip | 5 | 0.9141 | 3.87 | 13.47 | [Apache-2.0](https://huggingface.co/unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit) | ✓ |
| ***CTC models*** | | | | | | |
| Kraken + KenLM · single strip | 12 | 0.9092 | 3.84 | 14.55 | [Apache-2.0](https://doi.org/10.5281/zenodo.21788410) + [LGPL-2.1](https://kheafield.com/code/kenlm/) | ✓ |
| ConvNeXt-large · single strip | 3 | 0.8633 | 5.85 | 21.68 | [Apache-2.0](https://huggingface.co/timm/convnext_large.fb_in22k_ft_in1k) | ✓ |
| ***Ensemble*** | | | | | | |
| **Weighted vote of all 8** | **47** | **0.9306** | **2.98** | **11.06** | | **✓** |

- **Votes:** each model's fixed share of the vote. Kraken has the most because it adds the most to the others.
- **CER and WER:** total edits ÷ total reference length. The score is the competition metric ([6 · Data](#6--data)).
- **Kraken + KenLM:** Kraken's beam search with a character language model, run by KenLM.
- **Licence:** of each model's public base, plus KenLM's LGPL-2.1; all of them allow commercial use.

<br>

## 4 · Hardware and run time

*One 48 GB card runs everything; more cards only make it faster.*

- **Machine:** 4 × NVIDIA RTX A6000 (48 GB), AMD Ryzen Threadripper PRO 5995WX (64 cores), 1 TB of RAM,
  Ubuntu 22.04, NVIDIA driver 580.
- **Timing basis (one card):**
  - **Inference:** the 1,374 test lines with all 5 folds of a model. `--rows all` adds about 60 % for the
    held-out lines.
  - **Training:** all 5 folds, estimated from bounded runs.
  - **GPU memory:** the inference peak. The largest, LightOnOCR-2 on nine views, needs 47.6 GB.

| Step | Model | Inference | Training | GPU memory |
|:---:|---|---:|---:|---:|
| 02 | Word-boundary models | 0.2 h | 15–23 h, estimated | 6 GB |
| 10 | Qwen3-VL 8B, single strip | 3.6 h | 16 h | 14 GB |
| 11 | Qwen3-VL 8B, nine views | 14 h | 105 h | 38 GB |
| 12 | Qwen3.5 9B, single strip | 4.6 h | 10.5 h | 24 GB |
| 13 | Qwen3.5 9B, nine views | 18 h | 70 h | 36 GB |
| 14 | LightOnOCR-2 1B, single strip | 2.3 h | 17.5 h | 12 GB |
| 15 | LightOnOCR-2 1B, nine views | 10 h | 70 h | 48 GB |
| 16 | ConvNeXt-large CTC | 0.1 h | 5 h | 5 GB |
| 17 | Kraken + KenLM | 0.1 h | 10 h | 0.4 GB |
| 20 | Weighted vote | 1 min, CPU | – | – |
| | **Total** | **about 53 h** | **320–330 h, estimated** | |

<br>

## 5 · Training

*One command trains every model from its public base on the competition data only, then writes a new release.*

| Stage | | What happens | Script |
|:---:|---|---|---|
| 1 | **Competition data** | verify CSVs; acquire and content-check every line image | `scripts/00_get_data.sh` |
| 2 | **Public bases** | download the pinned starting points | `scripts/01_get_weights.sh --training --bases-only` |
| 3 | **ConvNeXt CTC** | 5 folds | `scripts/train/convnext_large.sh` |
| 4 | **Aligner** | word boundaries of every training line | `scripts/train/align.sh` |
| 5 | **Word-boundary models** | 2 word counters, 5 boundary finders, and the word-span crops | `count_short.sh`, `count_tall.sh`, `gap_finder.sh`, `crops.sh` |
| 6 | **Language models** | six character models, equal to the shipped `artifacts/lm/` | `scripts/train/lm_build.sh` |
| 7 | **Held-out windows** | word boundaries and views of the held-out lines | `scripts/02_cuts.sh`, `scripts/03_views.sh` |
| 8 | **Seven readers** | 5 folds each, spread over the cards | `scripts/train/<model>.sh` |
| 9 | **Release** | `weights/releases/<name>/` and its manifest | `run_training.sh` |

- **Competition data only:** fold K trains on the other four folds; the two word counters use every fold.
- **Resumes exactly:** rerun the same command after any stop. Checkpoints restore the optimizer, schedule and
  random states.
- **Flags:** `--release NAME` (required; never `bundle-001`), `--gpus 0,1,2,3` (one job per card), `--folds`,
  `--max-steps N` (a bounded test run), `--resume`, `--force`.
- **Selected folds:** `--folds` limits the seven reader variants in stage 8. ConvNeXt still trains all five folds;
  the boundary stage still trains both word counters and all five boundary finders.
- **Bounded training:** `--max-steps N` creates a smoke-test release, usable only with bounded inference
  (`bash run_inference.sh --release my-test --limit 20`). It cannot produce a submission; use a separate release
  name for full training.
- **Settings:** `configs/recipes/`; training settings are in `<model>_train.yaml` where provided, otherwise in
  the model's shared recipe.
- **CV of the new release:** `bash run_inference.sh --release my-run --rows all` also reads the held-out lines,
  and step 21 scores them.

<br>

## 6 · Data

*The competition files from [Zindi](https://zindi.africa/competitions/road-barbados-historic-handwriting-challenge/data);
the line images download from the organizer's URL.*

| File | Content |
|---|---|
| `data/Train.csv` | 4,098 rows: `ID`, `Target` |
| `data/Test.csv` | 1,374 rows: `ID` (the submission keeps this order) |
| `data/SampleSubmission.csv` | answer format: `ID`, `Target` |
| `data/images/<ID>.jpg` | 5,472 line images: step 00 downloads [images.zip](https://storage.googleapis.com/road-handwriting/images.zip) (442 MB) and checks it |
| `artifacts/folds/membership.csv` | 5 folds of 820, 820, 820, 819 and 819 lines; same text or near-copy images share a fold |

- **Lines:** wide and short (median 1,119 × 65 px); one in four is 200 px or taller and shows parts of the lines
  above and below.
- **Transcripts:** original spelling; raised letters are written with `^` (`M^r`).
- **Split provenance:** `preprocessing/folds.py` rebuilds groups, strata and seed selection from the official
  training images and transcripts using `configs/recipes/folds.yaml`. Install with `bash install.sh core seg`,
  then acquire and verify the images with `bash scripts/00_get_data.sh` before running
  `.venvs/seg/bin/python -m preprocessing.folds --output /tmp/road-folds --verify-frozen` (choose a new output
  directory). It requires both generated CSVs to match `artifacts/folds/` byte for byte and leaves the frozen
  files unchanged. This is an explicit CPU preparation check; normal training uses the shipped assignments.
- **Word-span crops:** cut only from training lines of the other four folds whose word boundaries the aligner
  accepts; test lines are never used.
- **Metric** (`common/metrics.py`): `score = 1 − 0.5 × C / 55 − 0.5 × W / 12`, where C and W are the mean character
  and word edits per line. C uses the square root of the reference character count as each line's weight;
  W uses the square root of the reference word count. A zero count is treated as one for weighting.
- **Checks:** every step checks its inputs by SHA-256 and writes atomically; every prediction carries a sidecar
  that ties it to its weights, recipe and code.

<br>

## 7 · Weights

*Two kinds of weights: what this solution trained, and the public models they build on.*

- **Trained weights:** [huggingface.co/DariusTheGeek/road-weights](https://huggingface.co/DariusTheGeek/road-weights),
  public and ungated; no account or token needed. Revision `96fa774b`, 189 files, 63.5 GB, into `weights/releases/bundle-001/`.
  The pinned download also includes the Kraken training base under `upstream/`; the other public bases come from
  their pinned repositories. The source delivery can use these downloads without bundling the weights.
- **Public bases:** each from its own repository at a pinned revision, into `weights/upstream/`. Inference needs
  only the two Qwen bases, because the Qwen weights are adapters that plug into them; the others are where
  training starts.
- **Checks:** step 01 downloads only what is missing and refuses any file whose size or SHA-256 differs from
  `artifacts/manifests/bundle-001.json`.

| Model | Our weights, 5 folds each | GB | Built on (public base) |
|---|---|---:|---|
| Qwen3-VL 8B | `qwen3vl_strip/`, `qwen3vl_nine/` · adapters | 7.32 | [Qwen3-VL-8B-Instruct, 4-bit](https://huggingface.co/unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit) · 7.72 GB |
| Qwen3.5 9B | `qwen35_strip/`, `qwen35_nine/` · adapters | 5.69 | [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) · 19.33 GB |
| LightOnOCR-2 1B | `lighton_strip/`, `lighton_nine/` · full checkpoints | 40.34 | [LightOnOCR-2-1B-base](https://huggingface.co/lightonai/LightOnOCR-2-1B-base) · 2.02 GB |
| ConvNeXt-large | `convnext_large/`, `segmenter/` · full checkpoints | 9.81 | [ConvNeXt-large, timm](https://huggingface.co/timm/convnext_large.fb_in22k_ft_in1k) · 0.79 GB |
| Kraken medium | `kraken_medium/` · full checkpoints | 0.32 | [PP-OCRv6 (medium)](https://doi.org/10.5281/zenodo.21788410) · 0.06 GB |
| **All** | **189 files** | **63.47** | **29.92 GB** |

- **`segmenter/`** holds the word-boundary models (2 word counters, 5 boundary finders); the Kraken base is a
  byte-identical copy in the weights repository.
- **Same weights for training and inference?** No. Inference reads the downloaded release, `bundle-001`. Full
  training never reads it: it starts from the public bases and writes a new release in the same layout,
  `weights/releases/<name>/`, with its own manifest; `bash run_inference.sh --release <name>` reads with it. Only a
  bounded test run (`--max-steps`) borrows the published ConvNeXt models for its aligner, because a few updates
  cannot teach a model to find word boundaries.
- **Shipped in this repository, no download:** the six character language models (`artifacts/lm/`, 22 MB), which
  we count from `Train.csv` (training rebuilds them byte for byte), and every model's predictions for the test and
  held-out lines (`outputs/reference/`, 35 MB).
- **Licences:** per model in [3 · Results](#3--results); the ConvNeXt-based files also carry Meta's MIT notice for
  the original ConvNeXt weights. Full texts are in `LICENSES/`; every third-party model, library and data file is
  in [NOTICE.md](NOTICE.md).

<details>
<summary>Files in each folder</summary>

| Folder | Files per fold or model |
|---|---|
| `qwen3vl_strip/`, `qwen3vl_nine/` | `adapter_model.safetensors`, `adapter_config.json`, `README.md` |
| `qwen35_strip/`, `qwen35_nine/` | `adaptation.safetensors`, `adaptation.json` |
| `lighton_strip/`, `lighton_nine/` | three safetensors shards, index, configs, tokenizer |
| `convnext_large/` | `model_ema.safetensors`, `config.json` |
| `segmenter/` (`count_short`, `count_tall`, `gap_f0` … `gap_f4`) | `model_ema.safetensors`, `config.json` |
| `kraken_medium/` | `model.safetensors`, `codec.json`, `config.json` |

</details>

<br>

## 8 · Environments and configuration

*Six pinned environments, because the models need different PyTorch and Transformers versions.*

`bash install.sh` builds them with uv, each from `install/requirements-<environment>.txt` (exact versions) and
`install/locks/<environment>.lock` (every package with its hash), so no single `requirements.txt` is needed.
Heavy libraries (PyTorch, Transformers, timm, kraken) are imported inside functions, because each step runs in its
own environment. If uv is missing, `install.sh` installs uv 0.12.5 for your user with pip; on Ubuntu 24.04 or
Debian 12, whose Python refuses such installs (PEP 668), it retries with `--break-system-packages`, which writes
only to `~/.local`. Downloads use 4 parallel connections and a 300 s timeout, with 3 tries per environment;
`UV_CONCURRENT_DOWNLOADS` and `UV_HTTP_TIMEOUT` override them.

| Environment | Python | Key libraries | Used by |
|---|---|---|---|
| `core` | 3.10.12 | NumPy, RapidFuzz, PyYAML, huggingface_hub | data checks, views, vote, checks, downloads, language models |
| `seg` | 3.11.13 | torch 2.10.0, timm 1.0.28, scikit-learn 1.9.0 | word boundaries, ConvNeXt, aligner, crops, fold preparation |
| `kraken` | 3.11.13 | torch 2.10.0, kraken 7.1.1 | Kraken |
| `qwen3vl` | 3.11.13 | torch 2.11.0, transformers 5.5.0, Unsloth 2026.9.2, PEFT 0.20.0 | Qwen3-VL |
| `qwen35` | 3.11.13 | torch 2.10.0, transformers 5.17.0, PEFT 0.19.1 | Qwen3.5 |
| `lighton` | 3.11.13 | torch 2.10.0, transformers 5.17.0 | LightOnOCR-2 |

| Config | Controls |
|---|---|
| `configs/pipeline.yaml` | the default release and the 8 models |
| `configs/data.yaml` | the data files, image URL, sizes and hashes |
| `configs/ensemble.yaml` | votes, families, text clean-up and word-fix settings |
| `configs/kenlm.yaml` | the six character language models and their SHA-256 |
| `configs/recipes/folds.yaml` | explicit fold preparation: text normalization, image grouping, strata, seeds and balance weights |
| `configs/recipes/<model>.yaml`, `<model>_train.yaml` | rendering, prompts, decoding; training settings |

<details>
<summary>Flags of the step scripts</summary>

| Flag | Meaning |
|---|---|
| `--strict-reference` | `run_inference.sh`: require a complete test submission equal to the frozen reference |
| `--no-reference` | `run_inference.sh`: check outputs without the shipped reference predictions; not with `--quick` or `--strict-reference` |
| `--release NAME` | weights and output folder (`bundle-001`) |
| `--gpus 0,1,...` | GPUs (default: `CUDA_VISIBLE_DEVICES`, else GPU 0); steps 10–15 spread their folds over them, steps 02, 16 and 17 use the first |
| `--folds 0-4\|0,2` | folds to run (default all five); an answer for the test lines needs all five |
| `--rows test\|oof\|all` | test lines, held-out training lines, or both (then step 21 scores them) |
| `--limit N` | a spot check in `outputs/runs/<release>-limit<N>/`, never a submission |
| `--workers N` | CPU worker processes per step (default 8) |
| `--force` | recompute even when outputs check out |
| `--from STEP`, `--only STEP` | `run_inference.sh` only: start at a step, or run only these steps |
| `--ids FILE` | steps 10–15 only: read only these lines (never feeds step 20) |

If a download stalls, `export HF_HUB_DISABLE_XET=1` and rerun step 01; checked files are kept. When Qwen3-VL
loads, torchao prints a few "Failed to load …" lines; they are harmless.

</details>

<br>

## 9 · Repository layout

*Where everything lives, and how it maps to the Zindi submission guide.*

```text
road/
├── install.sh             # the six environments
├── run_training.sh        # every model, then a new release
├── run_inference.sh       # steps 00 -> 21, the answer
├── SOLUTION.md            # the write-up: why each step, with pictures
├── NOTICE.md              # third-party models, libraries and data
├── download_weights.py    # weight download and checks (step 01)
├── install/               # requirements and hash-locked locks per environment
├── configs/               # pipeline, data, vote, language models, recipes
├── data/                  # competition CSVs and SHA256SUMS; images/ is downloaded
├── artifacts/             # folds, character language models, release manifests
├── scripts/               # one script per inference step; scripts/train/ for training
├── common/                # paths, data checks, metric, logs, command line
├── preprocessing/         # word boundaries, nine-view windows, word-span crops
├── models/                # one folder per model family, with its model card
├── ensemble/              # weighted vote, word fixes, submission writer, check
├── tests/                 # CPU tests; tests/gpu/ for GPU tests
├── assets/                # pictures
├── LICENSES/              # Apache-2.0 and MIT texts
├── outputs/reference/     # shipped predictions, answer and scores (reference-001)
├── outputs/submission/    # final_submission.csv
└── weights/               # downloaded or trained weights
```

| Zindi guide | This repository |
|---|---|
| `install.sh`, `run_training.sh`, `run_inference.sh` | the same three scripts at the root |
| `outputs/submission/final_submission.csv` | written by every complete run of `run_inference.sh` |
| `requirements.txt` | `install/requirements-<environment>.txt` and `install/locks/<environment>.lock` |
| `data/`, `configs/` | `data/`, `configs/` |
| `models/` (weights) | `weights/`, downloaded and checked by step 01 |
| `scripts/`, `utils/` | `scripts/`, `models/`, `preprocessing/`, `ensemble/`, `common/` |

<details>
<summary>Tests</summary>

```bash
bash install.sh core && .venvs/core/bin/python -m pytest
.venvs/seg/bin/python -m pytest tests/test_cuts.py tests/test_align.py tests/test_crops.py tests/test_seg_train.py tests/test_release_readers.py
.venvs/seg/bin/python -m pytest tests/test_fold_generation.py tests/test_folds.py
.venvs/kraken/bin/python -m pytest tests/test_fusion.py tests/test_release_readers.py
.venvs/qwen3vl/bin/python -m pytest tests/test_release_readers.py
.venvs/qwen35/bin/python -m pytest tests/test_work_files.py tests/test_release_readers.py
.venvs/lighton/bin/python -m pytest tests/test_work_files.py tests/test_release_readers.py tests/test_lighton_completion.py
```

GPU tests run in their model's environment, one card at a time:
`CUDA_VISIBLE_DEVICES=0 .venvs/<environment>/bin/python -m pytest -m gpu -s tests/gpu/test_<model>_smoke.py` (load
and read, seconds to 13 minutes) and `tests/gpu/test_<model>_train*.py` (bounded training, 1 to 24 minutes on one
RTX A6000); `seg` covers `test_seg_*` and `test_convnext_smoke.py`.

</details>

<br>

## 10 · Limitations

- **Heavy:** full inference needs a 48 GB card and about 53 GPU-hours.
- **Window edges:** nine-view models depend on the predicted word boundaries; a missed or extra boundary moves a
  window edge.
- **Exact text:** lines are scored exactly as written; nothing is normalised.

<br>

## Contact and thanks

**Darius Moruri** · [moruridarius@gmail.com](mailto:moruridarius@gmail.com) ·
[LinkedIn](https://www.linkedin.com/in/dariusmoruri/) · [GitHub](https://github.com/DariusTheGeek)

Thanks to the R.O.A.D. challenge organizers for the data and a fascinating problem, to Zindi for hosting, and to
the authors of the open models and tools this builds on: Qwen (Alibaba Cloud), Unsloth, LightOn, kraken
(Benjamin Kiessling), timm and ConvNeXt (Meta), KenLM and Hugging Face.
