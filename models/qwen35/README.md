# Qwen3.5-9B readers: `qwen35_strip` and `qwen35_nine`

Two line readers built on the public vision-language model
[Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) at revision
`c202236235762e1c871ad0ccb60c8ee5ba337b9a` (Apache-2.0). Each role has five adapter packages, one per
fold. A package is loaded on top of the unchanged base; it is never merged into the base or converted.

| Role | Step | Input per row | Package folder |
|---|---|---|---|
| `qwen35_strip` | `scripts/12_qwen35_strip.sh` | one image: the line at height 160 | `weights/releases/<release>/qwen35_strip/f<k>/` |
| `qwen35_nine` | `scripts/13_qwen35_nine.sh` | nine images: overview, six windows at height 448, two filtered copies | `weights/releases/<release>/qwen35_nine/f<k>/` |

## Weights

**Base** (`weights/upstream/Qwen--Qwen3.5-9B@c2022362/`, downloaded from its own repository at the pinned
revision): `config.json`, the four `model.safetensors-0000N-of-00004.safetensors` shards with
`model.safetensors.index.json`, the processor and tokenizer files (`preprocessor_config.json`,
`video_preprocessor_config.json`, `tokenizer.json`, `tokenizer_config.json`, `vocab.json`, `merges.txt`,
`chat_template.jinja`) and `LICENSE`. Loaded in bfloat16. The folder must not contain a
`generation_config.json`: the decoding defaults come from `config.json` only. The checkpoint's
multi-token-prediction tensors (`mtp.*`) are not used by the forward pass and are skipped when loading.

**Adapter package** (per role and fold):

| File | Content |
|---|---|
| `adaptation.safetensors` | 718 float32 tensors (568,402,280 bytes): LoRA A/B matrices, rank 32, alpha 32, for 108 vision modules (`attn.qkv`, `attn.proj`, `mlp.linear_fc1`, `mlp.linear_fc2` of all 27 vision blocks) and 248 language modules (`self_attn.{q,k,v,o}_proj` of the 8 full-attention layers, `linear_attn.{in_proj_qkv,in_proj_z,in_proj_a,in_proj_b,out_proj}` of the 24 linear-attention layers, `mlp.{gate,up,down}_proj` of all 32 layers), plus the complete visual merger (`model.visual.merger.norm`, `linear_fc1`, `linear_fc2`, weights and biases). |
| `adaptation.json` | Descriptor: base repository and revision, LoRA settings, target-module patterns and lists, every tensor's name, dtype and shape, the file's SHA-256 and a tensor-level digest. |

Byte counts and SHA-256 of every file (base and packages) are in
`artifacts/manifests/parts/qwen35_strip.json` and `qwen35_nine.json`. `bash scripts/01_get_weights.sh --release
bundle-001` downloads the base and the packages; the base is one the readers load on, so training needs no
`--training` download either.

## Loading (`models/qwen35/model.py`)

1. Load the base with `Qwen3_5ForConditionalGeneration` in bfloat16, SDPA attention, local files only.
2. Inject LoRA layers with `peft.inject_adapter_in_model` (adapter name `default`, rank 32, alpha 32,
   no dropout, no bias, no rsLoRA or DoRA) into the target modules listed above.
3. Keep every LoRA and merger parameter in float32 and copy each tensor of `adaptation.safetensors` into
   the parameter of the same name. The loader checks the file hashes, the tensor names, shapes and
   dtypes, finiteness, and the tensor-level digest of the loaded state against `adaptation.json`.
4. Run every forward pass under bfloat16 autocast.

The linear-attention layers must run on the `flash-linear-attention` and `causal-conv1d` kernels; the
loader refuses to run on the slow reference path.

## Rendering and prompts (`render.py`, `prompts.py`)

Every image is resized with its aspect ratio kept (Lanczos) to the target height, or to the width cap
when that is smaller, and pasted centred on a canvas whose sides are multiples of 32 pixels; the canvas
colour is the per-channel median of the source image's border pixels.

* **strip**: the line at height 160, width cap 5120.
* **nine**: image 1 is the line at height 160 (cap 5120); images 2-7 are six overlapping full-height
  windows at height 448 (cap 1792); images 8 and 9 are an illumination-flattened and an ink-residual
  copy of the line at height 160. The six window extents come from step 03 (`views/<part>.jsonl`, the
  shared geometry in `preprocessing/views.py`, rule `balanced6` on step 02's word cuts): every window
  starts and ends on a cut (rounded to whole pixels) or an image edge, the windows aim at equal widths
  and even spacing, neighbours overlap (target 35 % of the smaller window), and together they cover the
  whole line. No other source of windows is accepted.

The instruction text is in `prompts.py`; it follows the images in one user turn, rendered with the base
model's chat template (`add_generation_prompt=True`, `enable_thinking=False`).

## Decoding (`predict.py`)

* One row per call; beam search with 4 beams, no sampling, length penalty 1.0, no early stopping, at most
  256 new tokens. Both the tokenizer's end token and the model's end-of-text token stop a beam.
* The answer is the token text before the first stop token, with special tokens kept and no clean-up of
  spaces. Raw text is written; text clean-up for voting happens in the ensemble.
* A row that reaches the 256-token cap passes through a repetition guard that cuts a trailing cycle
  (period 1-60 characters, at least three repeats) back to one copy.
* A capped row that the guard leaves unchanged is decoded again greedily (same cap and guard) in a fresh
  process after the fold's beam pass; that answer replaces the beam answer. If it is still capped
  without a cycle, its text is kept and the row is listed under `unresolved_cap_rows` in the sidecar.
* Every row gets an answer: the sidecar's `no_answer` list is always empty.

Determinism: `PYTHONHASHSEED=20260811`, `CUBLAS_WORKSPACE_CONFIG=:4096:8` and `OMP_NUM_THREADS=1` are set by
the step scripts before Python starts; deterministic algorithms, no TF32 and no reduced-precision
reductions, one CPU thread, flash SDPA with the memory-efficient and cuDNN attention kernels disabled.
The `flash-linear-attention` kernels pick some block sizes by timing on first use; Triton caches those
choices (by default under `~/.triton/cache`).

## Running

Run these commands from the repository root, with the competition CSVs prepared as described in the
[root README](../../README.md). The nine-view example prepares both test and held-out windows.

```bash
bash install.sh core seg qwen35
bash scripts/00_get_data.sh
bash scripts/01_get_weights.sh --release bundle-001
bash scripts/02_cuts.sh --gpus 0 --rows all
bash scripts/03_views.sh --rows all
bash scripts/12_qwen35_strip.sh --gpus 0 --folds 0-4 --rows all
bash scripts/13_qwen35_nine.sh  --gpus 0 --folds 0-4 --rows all # needs step 03's windows
```

Outputs per fold `k` and part (`test` or `oof`), under `outputs/runs/<release>/`:

* `predictions/<role>/<part>/f<k>.csv`: `ID,text`, test rows in Test.csv order, held-out rows of fold `k`
  in Train.csv order;
* `predictions/<role>/<part>/f<k>.json`: sidecar (role, fold, release, recipe hash, reader-code hash, weights
  digest, input windows file, row count, CSV SHA-256, capped / guarded / fallback rows, timing, peak GPU memory);
* `work/<role>/<part>/f<k>.details.jsonl`: per-row token ids, scores and guard/fallback details.

A verified output is kept unless `--force` (a complete output also covers any `--limit` request). Rows
finished before an interruption are reused from `work/<role>/<part>/f<k>.jsonl`. Outputs and finished rows
are reused only with the same recipe, weights, inputs and reader code (`model.py`, `predict.py`,
`prompts.py`, `render.py`); after a code change they are decoded again. A SIGTERM stops the step at once
(exit 143) and its `run.json` notes the interruption. `--limit N` produces a smoke artifact. Several GPUs
(`--gpus 0,2`) spread the folds, one process per GPU.

Measured on one RTX A6000 (48 GB):

| | strip | nine-view |
|---|---:|---:|
| Load base + package (fresh process, including the base SHA-256 check) | about 19 s | about 19 s |
| Load a further fold in the same process | about 5 s | about 5 s |
| Decoding, seconds per row | 2.1-2.6 | 9.2-9.8 |
| Peak reserved GPU memory (84-row runs) | 22.7 GiB | 32.2 GiB |
| One fold, 1,374 test rows + about 820 held-out rows | about 1.5 h | about 6 h |

## Training (`train.py`)

The training code produces packages in exactly this format. It starts every fold of every role anew from the
pinned public base `Qwen/Qwen3.5-9B` (revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`, bfloat16, frozen) with
freshly initialised LoRA layers (rank 32, alpha 32, no dropout; the A matrices are drawn by PEFT under seed 42 and
the B matrices start at zero) on the same target modules as above, plus the visual merger trained in full. The
trainable tensors and their AdamW moments are float32; nothing is taken from another fold, role or run.

| Setting (`train` section of `configs/recipes/qwen35_*.yaml`) | Value |
|---|---|
| Rows | fold k: the labelled rows of the other four folds (3,278 or 3,279 rows of `data/Train.csv`); targets exactly as written |
| Inputs | the inference rendering and prompt; nine-view training rows take their six windows from the aligner's word boundaries (`align/oof.jsonl`, `scripts/train/align.sh`) through `preprocessing/views.py` |
| Augmentation | from the second epoch, per image, each with probability 0.5: contrast x0.85-1.15, brightness x0.9-1.1, rotation -1.5 to 1.5 degrees (keyed by seed, row, image and epoch) |
| Loss | cross-entropy on the target tokens and the end token only (prompt and image tokens masked); each update averages over the target tokens of its 8 rows |
| Optimizer | AdamW, betas 0.9 / 0.95, eps 1e-8, weight decay 0.01; learning rate 2e-4 for the LoRA layers and 1e-5 for the merger |
| Schedule | 2 epochs of 410 updates (8 rows per update, one row per forward pass; the last update of an epoch takes the remaining rows) = 820 updates; linear warmup from 0 over 37 updates, then cosine to 0 |
| Numerics | bfloat16 autocast, gradient checkpointing, gradient norm clipped at 1.0, deterministic kernels, row order per epoch from a generator seeded 20260811 + epoch |
| Checkpoints | every 50 updates or 900 s, after the last update of a run (`--max-steps` included) and on SIGTERM (the update in progress finishes first, then the run exits with code 75): trainable tensors, optimizer moments, schedule, RNG streams, data cursor and per-update history, bound by SHA-256 in `ready.json`; the newest two are kept |
| End of run | `endpoint/` (`adaptation.safetensors` + `adaptation.json`), reloaded through the inference loader with bit-identical logits; then fold k's held-out rows are decoded from it with the decoding policy above, into the run's `heldout/` folder |

```bash
bash scripts/train/qwen35_strip.sh --release <name> --gpus 0 --fold 0                    # full run (820 updates)
bash scripts/train/qwen35_nine.sh  --release <name> --gpus 0 --fold 0                    # needs align/oof.jsonl
bash scripts/train/qwen35_strip.sh --release <name> --gpus 0 --fold 0 --max-steps 3 --eval-limit 2   # bounded test
bash scripts/train/qwen35_strip.sh --release <name> --gpus 0 --fold 0 --resume           # continue after a stop
```

Outputs: `outputs/runs/<release>/train/<role>_f<k>/` (checkpoints, `endpoint/`, `telemetry.jsonl` with one line per
update, `health.json`, `summary.json`, `data_order_epoch<e>.json`, `heldout_score.json`) with the held-out predictions
in `heldout/predictions/<role>/oof/f<k>.csv` (the reader's sidecar, marked `development`; the release's own
`predictions/` are never written by training). `--resume` continues from the newest verified checkpoint with exactly
the updates an uninterrupted run makes; when that checkpoint is already at the end (the run stopped after its last
update, before the endpoint or the held-out decode were finished), it redoes that end from the checkpoint. SIGTERM
during the updates writes a checkpoint after the update in progress and exits with code 75; at other times it stops
at once (exit 143) and the newest checkpoint stays valid. `--force` starts over and keeps the old folder under a new
name. The nine-view held-out decode needs step 03's `views/oof.jsonl` (steps 02 and 03 with `--rows oof`); a run
checks for it before training starts, and rerunning a finished run only repeats a missing held-out decode. One GPU
per run. `tests/gpu/test_qwen35_train.py` runs the bounded tests.

Measured on one RTX A6000 (48 GB) in bounded runs: about 7 s per update for the strip reader and about 53 s per
update for the nine-view reader (8 rows each), so about 1.6 h and 12 h of updates for a full fold, plus the
held-out decode (about 0.5 h and 2 h); peak reserved GPU memory was 25.6 GiB (strip) and up to 45.1 GiB
(nine-view). A checkpoint holds 1.7 GB (trainable tensors and optimizer moments).

## Environment

`install/stacks/qwen35.env`, `install/requirements-qwen35.txt`, `install/locks/qwen35.lock`: Python 3.11.13,
torch 2.10.0+cu128, torchvision 0.25.0+cu128, triton 3.6.0 (PyTorch wheel-index build), transformers
5.17.0, peft 0.19.1, tokenizers 0.23.2, safetensors 0.8.0, flash-linear-attention 0.5.2, causal-conv1d
1.7.0 (official prebuilt wheel), pillow 12.2.0, numpy 2.4.6.

## Licence

The base model is distributed by its authors under the Apache License 2.0 (`LICENSE` in the base folder).
