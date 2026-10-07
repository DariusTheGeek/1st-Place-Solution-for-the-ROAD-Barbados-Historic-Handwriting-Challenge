# LightOnOCR-2 readers: `lighton_strip` and `lighton_nine`

Two reader roles, five folds each (ten packages). Each package is a complete LightOnOCR-2 checkpoint, so
nothing else is downloaded at load time.

| Item | Value |
|---|---|
| Architecture | LightOnOCR-2-1B: Pixtral-style vision encoder (24 layers, 14-pixel patches, 2 x 2 spatial merge), vision projection, Qwen3-style language model (28 layers); about 1.0 B parameters |
| Native implementation | transformers 5.17.0, `LightOnOcrForConditionalGeneration` + `LightOnOcrProcessor` (Pixtral image processor, torchvision backend) |
| Package format | float32 safetensors in three shards + `model.safetensors.index.json`, `config.json`, `generation_config.json`, `processor_config.json`, `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`; 4,034,144,757 bytes per fold |
| Stored scope | every weight (vision encoder, projection, language model); no adapters |
| Base needed at load time | none |
| Upstream checkpoint of this architecture | [`lightonai/LightOnOCR-2-1B-base`](https://huggingface.co/lightonai/LightOnOCR-2-1B-base), revision `c1bc8eb6625be7b34178ff53481b242f7b8ffcb8`, Apache-2.0; staged under `weights/upstream/lightonai--LightOnOCR-2-1B-base@c1bc8eb6/` and listed with per-file hashes in the `start` block (`"use": "training"`) of `artifacts/manifests/parts/lighton_*.json`; only training reads it |
| Location | `weights/releases/<release>/lighton_strip/f<k>/`, `weights/releases/<release>/lighton_nine/f<k>/` |
| Manifest | `artifacts/manifests/parts/lighton_strip.json`, `artifacts/manifests/parts/lighton_nine.json` (files, bytes, SHA-256, tensor digest, loaded-state digest, loader settings) |
| Recipes | inference: `configs/recipes/lighton_strip.yaml`, `configs/recipes/lighton_nine.yaml`; training: `configs/recipes/lighton_strip_train.yaml`, `configs/recipes/lighton_nine_train.yaml` |
| Environment | `bash install/install.sh lighton` (`install/locks/lighton.lock`; torch 2.10.0+cu128, torchvision 0.25.0+cu128, transformers 5.17.0, tokenizers 0.23.2, pillow 11.3.0) |

## Inputs

* **Strip** (`lighton_strip`): the whole line image resized to height 160 with its aspect ratio kept (width
  capped at 5120), Lanczos resampling, then padded (never stretched) to a multiple of 28 pixels with the
  median colour of its border.
* **Nine views** (`lighton_nine`): nine images in a fixed order. (1) the strip above; (2-7) six overlapping
  windows at height 320 (width cap 1280), always the full image height; (8) an illumination-flattened copy
  and (9) an ink-residual copy of the whole line, each computed at full resolution and then sized like the
  strip. The six windows' left and right edges come from the shared nine-view geometry
  (`preprocessing/views.py`, rule `balanced6`): every window starts and ends on a predicted word boundary or
  an image edge, with equal target widths, evenly spaced targets, about 35 % overlap between neighbours and
  full coverage of the line. The reader reads step 02's word cuts (`outputs/runs/<release>/cuts/<part>.jsonl`)
  through the shared loader (`preprocessing/cuts.py`: stamp, row coverage, cut-model files) and computes the
  windows with the shared `row_views` (the same function step 03 uses), then turns them into pixels.
* The prompt (`prompts.py`) asks for an exact transcription of the main central line; the nine-view
  prompt first explains the nine images.

All rendered images already fit the processor grid, so the processor never resizes them (checked for
every row).

## Loading

```python
from models.lighton.model import Reader
from models.lighton.predict import load_recipe, weights_entry
recipe, _, _ = load_recipe('lighton_strip')
directory, entry = weights_entry('bundle-001', 'lighton_strip', 0)
reader = Reader(directory, entry, recipe)          # needs one CUDA GPU
```

`Reader` checks every file's size and SHA-256 against the manifest, loads float32 weights with eager
attention and local files only, and compares a digest of the loaded state (names, dtypes, shapes, values)
with the manifest's `state_sha256`, so a run cannot silently use different weights.

## Decoding

| Setting | Value |
|---|---|
| Precision | float32 weights, bfloat16 autocast for every forward pass |
| Batch | one row per forward pass; vision features computed once per image before the beams expand |
| Search | beam 4, no sampling, length penalty 1.0, no early stopping, up to 256 new tokens |
| End of answer | the `im_end` special token (`<\|im_end\|>`); special tokens are dropped from the text |
| Repetition guard | only for answers that reach 256 tokens: a trailing cycle of 1-60 characters repeated at least three times is cut back to one copy |
| Repair | an answer that reached 256 tokens and has no such cycle is decoded again greedily with a 512-token cap; if it still does not finish, the run stops with an error instead of writing a truncated answer |
| Determinism | `CUBLAS_WORKSPACE_CONFIG=:4096:8`, deterministic algorithms, no TF32, cuDNN benchmark off, one CPU thread |

The text written is the decoded answer after the guard/repair, with no other clean-up (whitespace is
handled by the ensemble). This policy never produces a "no answer" row, so sidecars list `"no_answer": []`.

## Running

Run these commands from the repository root, with the competition CSVs prepared as described in the
[root README](../../README.md). The nine-view example needs cuts for both test and held-out rows.

```bash
bash install.sh core seg lighton
bash scripts/00_get_data.sh
bash scripts/01_get_weights.sh --release bundle-001
bash scripts/02_cuts.sh --gpus 0 --rows all
bash scripts/14_lighton_strip.sh --gpus 0 --folds 0-4 --rows all
bash scripts/15_lighton_nine.sh  --gpus 0 --folds 0-4 --rows all
```

* `--rows test|oof|all`: test rows (Test.csv order) and/or each fold's held-out rows (Train.csv order).
* `--limit N`: first N rows of each part; the sidecar says `"smoke": true`.
* Outputs that already verify (same recipe, weights, reader code, windows and rows; CSV hash matches) are kept;
  a full output also satisfies a later `--limit` request. `--force` decodes again.
* Every finished row is appended to `outputs/runs/<release>/work/<role>/<part>/f<k>.jsonl`; a restarted
  run continues from there. A last line cut short by a crash or kill is dropped (that row is decoded
  again). The work file is removed once the part's CSV and sidecar are written.
* `--gpus 0,2` deals the folds over the listed GPUs, one process per GPU (logs in `process<n>-gpu<id>/`).
* `--workers` has no effect here: rendering runs inside the reader process.
* `--ids FILE` (JSON list or one ID per line) decodes only those rows, in the part's order. The output is
  partial (sidecar `"partial": true`, `ids_sha256` of the ordered ID list, `ids_file_sha256`); every text in
  it equals what a full run writes for that row, because rows are decoded one at a time and independently.
  A verified output that already contains every listed row is kept, so a partial run never overwrites a
  complete one.

GPU smoke test (two test rows for every fold of both roles, in a temporary run folder; the texts must equal
the saved reference texts of those rows, the nine-view ones read with windows from step 02's cut file):

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. .venvs/lighton/bin/python -m pytest tests/gpu/test_lighton_smoke.py -m gpu
```

## Training

Code: `models/lighton/train.py`; commands `scripts/train/lighton_strip.sh` and `scripts/train/lighton_nine.sh`;
settings `configs/recipes/lighton_<view>_train.yaml` (separate from the inference recipes, so editing training
settings never changes the identity of inference outputs).

```bash
bash scripts/01_get_weights.sh --release bundle-001 --training --bases-only   # public bases shared by new runs
bash scripts/train/lighton_strip.sh --release <name> --gpus 0 --fold K
bash scripts/train/lighton_nine.sh  --release <name> --gpus 0 --fold K
```

The public base is a training-only file set: the weights step fetches it only with `--training`.

| Item | Setting |
|---|---|
| Start | the public base `lightonai/LightOnOCR-2-1B-base` @ `c1bc8eb6` (bfloat16 file, loaded as float32); every fold and view starts from it independently |
| Trained scope | everything: vision encoder, vision projection, language model (full fine-tuning; no adapters) |
| Rows for fold K | competition data only: the labelled rows of the other four folds (`Train.csv` order), then the word crops of those rows from `preprocessing/crops.py` (`outputs/runs/<release>/crops/f<K>.jsonl`, run `scripts/train/crops.sh` first). Fold K's rows are never used for training. |
| Images | strip: one image per row, rendered as at inference. Nine-view: lines get the nine inference images, their six windows from the aligner's word boundaries (`align/oof.jsonl`, `scripts/train/align.sh`; the crop bank must come from the same alignment); crops are one strip image in both roles |
| Answer | the exact reference text plus the end-of-answer token; the loss covers only these tokens |
| Batch | effective batch 8 (8 micro-batches of one row, gradients accumulated); the last batch of an epoch may be shorter |
| Duration | 2 epochs; updates = 2 x ceil(rows / 8) |
| Optimizer | AdamW, betas 0.9/0.95, eps 1e-8, weight decay 0.01; learning rate 2e-5 (vision encoder and language model) and 1e-5 (projection); global gradient clipping 1.0 |
| Schedule | linear warmup from 0 over ceil(0.045 x updates) updates, then cosine decay to 0 at the last update |
| Precision | float32 weights, gradients and AdamW moments; bfloat16 autocast in the forward pass; no loss scaling; eager attention; gradient checkpointing |
| Augmentation | second epoch only, per image: contrast 0.85-1.15, brightness 0.90-1.10, rotation -1.5 to 1.5 degrees, each with probability 0.5, keyed by (seed, row, image, epoch) |
| Seeds | runtime 20260811; data order: epoch e uses `torch.randperm` with seed 42 + e |
| Checkpoints | every 50 updates (strip) or 20 (nine), after the third update of every process, at the last update and on SIGTERM; model, optimizer, schedule, RNG and position, each file bound by SHA-256 in `ready.json`; written to a temporary folder and renamed; the newest two verified ones are kept (about 12 GB each). After a completed schedule with a verified export and evaluation they are removed (listed in `summary.json`); `--max-steps` runs keep them |
| End of run | export `endpoints/step-<N>/` in the inference package format (+ `package.json`), reload it with the inference loader and check it decodes exactly like the in-memory model, then decode and score fold K's held-out rows with the inference decoding (`heldout.csv`, `heldout.json`; nine-view windows from step 02's predicted cuts). A row still unfinished after the 512-token repair is listed as unresolved and the score is marked not deployable, instead of stopping the run (the reader step itself refuses such rows) |

Flags: `--max-steps N` stops after N updates of the full schedule (bounded tests); `--resume` continues from
the newest verified checkpoint of the same setup (same rows, recipe, start and code); `--force` starts over
(the old folder is renamed, not deleted); `--eval-rows N` decodes only the first N held-out rows (`0` skips
the held-out decode). The nine-view trainer checks step 02's held-out cut file (`cuts/oof.jsonl` and its
stamp, for the rows it will decode) before the first update and stops at once if it is missing or does
not verify. SIGTERM finishes the update in progress, writes a checkpoint and exits with code 75; the step
log (`run.json`) never records such a stop as completed. Telemetry: `telemetry.jsonl`
(one line per update: loss, learning rates, gradient norms, answer tokens, rows, seconds, peak memory),
`summary.json`, and the step log under `outputs/runs/<release>/logs/train_<role>_f<K>/`.

Bounded tests (`tests/gpu/test_lighton_train.py`: three real updates from the base, export and reload,
interruption and resume, prediction from the saved endpoint, and the early stop of a nine-view run whose
held-out cut file is missing; the module is skipped outside the lighton stack) on one RTX A6000 (48 GB):
strip 4.3–5.5 s per update, peak GPU memory 20 GB; nine-view 10.6–27.6 s per update, peak 27 GB (32 GB
during the held-out decode). A fold has about 2,426 updates (3,278 lines and about 6,420 crops, two
epochs): roughly 3.5 h (strip) or 14 h (nine-view) of training, then the held-out decode.

## Outputs

`outputs/runs/<release>/predictions/<role>/<part>/f<k>.csv` (`ID,text`) and `f<k>.json` (role, fold, part,
release, recipe SHA-256, weights digest and state digest, window source and hash, rows, limit/smoke,
CSV SHA-256, rows that hit the cap / were guarded / were repaired, load time, seconds per row, peak GPU
memory, start and end times).

## Licence

The LightOnOCR-2 architecture, processor and tokenizer files follow the upstream release
`lightonai/LightOnOCR-2-1B-base` (Apache-2.0). The tokenizer's vocabulary, merges, special tokens,
normalizer and pre-tokenizer are identical to the upstream `tokenizer.json`; the file was re-serialized by
transformers (only its stored padding default differs, which inference does not use).
