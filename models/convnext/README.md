# ConvNeXt-large CTC reader (`convnext_large`)

A line-level handwriting reader: a ConvNeXt-Large convolutional encoder, a two-layer
bidirectional LSTM and a CTC character head, decoded greedily. Five folds, one checkpoint each.
Pipeline step: `scripts/16_convnext.sh` (stack `seg`).

## Weights and format

| Item | Value |
|---|---|
| Folders | `weights/releases/<release>/convnext_large/f0` … `f4` |
| Files per fold | `model_ema.safetensors` (835,489,596 bytes, 368 float32 tensors), `config.json` |
| Format | full checkpoint: the complete network state, exponential-moving-average copy of the weights |
| Inference base | no separate download: the network is built from the timm `convnext_large` definition (configuration tag `fb_in22k_ft_in1k`, structure only) and the whole state is loaded from the release checkpoint |
| Training base | pinned `timm/convnext_large.fb_in22k_ft_in1k` public ImageNet weights, downloaded by `scripts/01_get_weights.sh --training` |
| Hashes | `artifacts/manifests/parts/convnext_large.json` (file SHA-256 and a tensor-level digest); step 16 checks each fold's files against it before loading and refuses any difference |

`config.json` holds the architecture, the input geometry and the character codec (81 symbols,
blank = class 0, SHA-256 of the joined symbols). The state also contains a small word-count head
(`count_head.*`); decoding does not use it. It is built only so the full state loads strictly.

## Architecture

| Part | Setting |
|---|---|
| Encoder | timm `convnext_large`, `features_only`, outputs at stride 8 and 32, 1 input channel |
| Fusion | mean over height; both scales projected to 512 channels; stride 32 linearly resampled to the stride-8 length and added; resampled to one frame per 4 input columns; LayerNorm |
| Sequence | BiLSTM, 2 layers, 512 hidden units per direction |
| Head | linear to 82 classes, log-softmax |

## Input

8-bit grayscale; bicubic resize to height 128 keeping the aspect ratio, squeezed horizontally
to at most 4,480 columns (never cropped); values `x / 127.5 - 1`; right padding with -1 to a
multiple of 224 columns. Frames per row: `ceil(resized_width / 4)`.

Batching is part of the recipe (`configs/recipes/convnext_large.yaml`) because padded columns
reach the bidirectional LSTM: the rows of one part are sorted by resized width and grouped while
`widest * rows <= 60,000` and `rows <= 32`. A `--limit N` run computes the same plan and runs only
the batches holding the first N rows, so those rows get the texts of a full run.

## Decoding and outputs

Greedy CTC: best class per frame, merge repeats, drop blanks. No language model, no text
clean-up. An empty string is a valid answer; this reader never returns "no answer".

- `outputs/runs/<release>/predictions/convnext_large/<part>/f<k>.csv`: `ID,text`; test rows in
  Test.csv order, held-out rows of fold k in Train.csv order.
- `f<k>.json` sidecar: role, fold, part, release, recipe hash, weight and config hashes, code hash
  (`models/convnext/predict.py`, `model.py`, `codec.py`), rows, CSV SHA-256, row-list hash, `limit`,
  `no_answer` (always empty), timings, peak GPU memory. A later run reuses an output only when all of
  these still match, unless `--force`.
- `--emissions`: per-frame log-probabilities in `outputs/runs/<release>/emissions/convnext_large/<part>/f<k>.npz`.

The step reads whole parts; `--ids` is refused.

## Loading in code

```python
from models.convnext.model import load_reader, load_gray, prepare_strip, reader_log_probs
from models.convnext.codec import greedy_decode

reader = load_reader('weights/releases/bundle-001/convnext_large/f0', device='cuda')
strip = prepare_strip(load_gray('data/images/<ID>.jpg'), reader.geometry)
text = greedy_decode(reader_log_probs(reader, [strip])[0], reader.codec)
```

A single row run this way is padded only to its own width; the pipeline's batched texts come
from `scripts/16_convnext.sh`.

## Run

Run these commands from the repository root, with the competition CSVs prepared as described in the
[root README](../../README.md).

```bash
bash install.sh core seg
bash scripts/00_get_data.sh
bash scripts/01_get_weights.sh --release bundle-001
bash scripts/16_convnext.sh --release bundle-001 --gpus 0 --folds 0-4 --rows all
```

Inference runs in float32 without autocast, under PyTorch's default math settings (torch 2.10): on
GPUs with TensorFloat-32 support, cuDNN may compute the convolutions and the LSTM in TF32
(`torch.backends.cudnn.conv.fp32_precision` and `torch.backends.cudnn.rnn.fp32_precision` are `tf32`),
while matrix multiplications stay in full float32. The step records `cudnn_tf32` and `matmul_tf32` in
its `run.json`. On another GPU type the log-probabilities can differ in their last bits, which can
change a decoded text.

## Training

The training code, `models/convnext/train.py`, trains one fold per run (stack `seg`):

```bash
bash scripts/01_get_weights.sh --release bundle-001 --training --bases-only      # public bases shared by new runs
bash scripts/train/convnext_large.sh --release <name> --gpus 0 --fold K            # full schedule
bash scripts/train/convnext_large.sh --release <name> --gpus 0 --fold K --resume   # continue after a stop
```

| Item | Setting (`training` in `configs/recipes/convnext_large.yaml`) |
|---|---|
| Starting weights | the public base `timm/convnext_large.fb_in22k_ft_in1k`, revision `dc2e53fa`, file SHA-256 `e70c6c68…` (`weights/upstream/`); timm adapts the stem to one channel (sum of the RGB filters); the projections, LSTM, CTC head and word-count head start from PyTorch's default initialisation under the recipe seed |
| Rows | fold K's model trains on the labelled rows of the other four folds (3,278–3,279 rows, `data/Train.csv` references unchanged) and is scored on fold K's rows at the end |
| Codec | the 81 characters of `data/Train.csv`, blank = class 0 |
| Loss | CTC (mean over rows; computed on the CPU, where its gradient is repeatable) + 1.0 × word-count cross-entropy (count head, 41 classes) |
| Optimiser | AdamW, learning rate 3e-4 (encoder 3e-5), weight decay 1e-4, gradient clip 5, bf16 autocast |
| Schedule | 30 epochs of 137 width batches = 4,110 steps; linear warmup over max(50, steps/20) steps, then cosine to 0 |
| Batches | rows sorted by resized width, at most 32 rows with widest width × rows ≤ 60,000; batch order shuffled per epoch with a fixed seed |
| Augmentation | per row and epoch: horizontal stretch 0.94–1.06, contrast 0.85–1.15, brightness 0.88–1.12, Gaussian noise (σ up to 4) |
| Endpoint | exponential moving average of the weights (decay 0.999) after the last step |
| Repeatability | PyTorch's deterministic mode with deterministic cuDNN algorithms (an operation without a deterministic GPU version stops the run with an error rather than running); the CTC loss on the CPU; the gradient of the two linear resampling steps as a fixed matrix product (the forward is `F.interpolate` unchanged); dropout keyed by the seed and the step number |

Each run writes `outputs/runs/<name>/train/convnext_large_f<K>/`: full-state checkpoints every 200
steps (raw and EMA weights, optimizer, schedule position, RNG streams, data order; each bound by
SHA-256 in `ready.json`; the newest two kept), `telemetry.jsonl` (loss, learning rate, gradient
norm, batch identity, memory per step), and `endpoint/` (`model_ema.safetensors` + `config.json`,
loadable by `load_reader`; its `training.json` records the step, the training and held-out row
hashes and the weights' SHA-256). A fresh model loaded from `endpoint/` is checked to give exactly
the outputs of the in-memory weights. `--max-steps N` stops after N steps of the full schedule; a
later `--resume` continues with the same batches, augmentation and dropout, so a resumed run repeats
an uninterrupted run exactly (see Repeatability above). When a run stopped after its last checkpoint
but before its endpoint and summary were complete, `--resume` loads that checkpoint and redoes only
the end (endpoint export and reload check, held-out scores of a complete run, summary); when the end
already finished it reports that there is nothing to do.

Bounded test on one RTX A6000 (48 GB): the first three steps took 0.9–7.3 s each (up to 28 rows per
step) with peak GPU memory 36 GB; full-schedule times were not measured.

## Licences

timm (Apache-2.0) provides the ConvNeXt implementation; ConvNeXt is described in Liu et al.,
"A ConvNet for the 2020s" (2022). The original ConvNeXt weights were released by Meta under the MIT
licence (text: `LICENSES/MIT-ConvNeXt.txt`); see `NOTICE.md`.
