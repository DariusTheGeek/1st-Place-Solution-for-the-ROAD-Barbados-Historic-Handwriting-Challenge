# Word-cut models (`segmenter`)

Step 02 (`scripts/02_cuts.sh`, stack `seg`) predicts the word boundaries of every row from the raw
image with seven models. The nine-view renderers and other consumers read the resulting cut
files; nothing else supplies cuts.

## Models

| Name | Kind | Serves | Input height | Width cap |
|---|---|---|---:|---:|
| `count_short` | CTC word-count reader | rows under 200 px | 128 | 4,480 |
| `count_tall` | CTC word-count reader | rows of 200 px and taller | 192 | 4,480 |
| `gap_f0` … `gap_f4` | gap finder | every row; the five profiles are averaged (weight 1 each) | 192 | 5,376 |

Each model folder `weights/releases/<release>/segmenter/<name>/` holds `config.json`
(architecture, input geometry, codec for the readers, weight-file size and SHA-256) and
`model_ema.safetensors` (float32; readers 835,489,596 bytes with 368 tensors, gap finders
792,315,060 bytes with 350 tensors). They are full checkpoints: the networks are built from the
timm `convnext_large` definition (configuration tag `fb_in22k_ft_in1k`, structure only) and no
base weights are downloaded. Hashes and tensor-level digests:
`artifacts/manifests/parts/segmenter.json`; step 02 checks the seven folders against it before
loading and refuses any difference.

- **Word-count readers** have the same architecture as the `convnext_large` reader
  (`models/convnext/`); only their per-frame character posteriors are used.
- **Gap finders**: ConvNeXt-Large encoder on two channels (grayscale strip and a band mask that
  is 1 on the main text-line rows), stride-8 and stride-32 maps mean-pooled over height,
  projected to 384 channels and added, resampled to one value per 4 input columns, then a 1-D
  convolution head (kernel 5, 5, 3) giving one gap logit per column; sigmoid gives the gap score.

## Per-row procedure

1. Decode the JPEG to 8-bit grayscale.
2. **Band**: row ink profile `sum(clip((255 - gray) - p25(255 - gray), 0))`, smoothed with a
   9-row box filter; the band is the run of rows around the strongest row that stays at or above
   25 % of the peak, widened by 10 % of its height on both sides (full height for a blank image).
3. **Gap profile**: each gap finder sees the strip resized to height 192 (bicubic, aspect kept,
   squeezed to at most 5,376 columns, `x / 127.5 - 1`) plus the band mask, right-padded to a
   multiple of 224 columns (image -1, mask 0). The five sigmoid profiles are averaged.
4. **Word count**: the reader picked by the image height gives per-frame posteriors; each frame
   is split into blank / space / other mass and an exact two-state recursion gives
   `P(words = 0..40)`; the count is the most likely value (`poe_map`, the product over the count
   readers in use, here one per row).
5. **Cuts**: the `count - 1` strongest local maxima of the averaged profile after non-maximum
   suppression with a minimum distance of 6 columns (ties keep the lower position), mapped to
   source pixels as `column * width / columns`.
6. `abstain` is set when the count posterior entropy exceeds 2.0 or fewer cuts than requested
   were found.

Every row runs as its own forward pass, so its cuts do not depend on the other rows in a run.
Settings: `configs/recipes/segmenter.yaml`.

## Output

`outputs/runs/<release>/cuts/<part>.jsonl` (`test`: Test.csv order; `oof`: training rows of the
requested folds in Train.csv order; with `--limit N`, the first N test rows or the first N rows of
each requested fold, as the readers take them) with one object per row:

```json
{"ID": "<row id>", "width": 1200, "height": 80, "band_px": [10, 60], "cuts": [210.4, 455.0],
 "boundaries": [210.4166666666667, 455.0], "word_count": 3,
 "word_count_posterior": [...41 values...], "word_count_entropy": 0.01, "abstain": false,
 "confidence": 0.98, "band_confidence": 0.6, "peak_margin": 0.9, "count_model": "count_short"}
```

The values above are illustrative.

`cuts` are full-image x positions rounded to 0.1, left to right. The stamp `<part>.json`
records rows, the JSONL SHA-256, the seven model hashes, the recipe hash, the code hash
(`models/segmenter/predict.py` and `model.py`, `models/convnext/model.py` and `codec.py`,
`preprocessing/cuts.py`), `limit` and the creation time; a later run reuses a cut file only when
these still match, unless `--force`. Consumers load cuts with
`preprocessing.cuts.load_cuts(release, part, ids)`, which refuses a missing or mismatching stamp,
a `--limit` smoke file (unless asked for), rows the file does not cover, and cuts made with other
model files. The step cuts whole parts; `--ids` is refused.

## Run

Run these commands from the repository root, with the competition CSVs prepared as described in the
[root README](../../README.md).

```bash
bash install.sh core seg
bash scripts/00_get_data.sh
bash scripts/01_get_weights.sh --release bundle-001
bash scripts/02_cuts.sh --release bundle-001 --gpus 0 --rows all
```

Inference runs in float32 without autocast, under PyTorch's default math settings (torch 2.10): on
GPUs with TensorFloat-32 support, cuDNN may compute the convolutions (and the word-count readers'
LSTM) in TF32 (`torch.backends.cudnn.conv.fp32_precision` and `torch.backends.cudnn.rnn.fp32_precision`
are `tf32`), while matrix multiplications stay in full float32. The step records `cudnn_tf32` and
`matmul_tf32` in its `run.json`. On another GPU type the scores can differ in their last bits, which
can move a cut or change a word count.

## Training

The training code starts every cut model from the public base `timm/convnext_large.fb_in22k_ft_in1k`
(revision `dc2e53fa`, `weights/upstream/`; fetched with
`bash scripts/01_get_weights.sh --release bundle-001 --training --bases-only`)
and uses the competition's labelled rows; heads start from PyTorch's default initialisation
under the recipe seed. Settings: `training`, `align` and `crop_bank` in `configs/recipes/segmenter.yaml`.
The loop, checkpoints, resume (including a run stopped between its last checkpoint and its endpoint)
and endpoint checks are those of the ConvNeXt-large reader (`models/convnext/README.md`).

| Model | Command | Rows | Schedule |
|---|---|---|---|
| `count_short` | `bash scripts/train/count_short.sh --release <name> --gpus 0` | all 4,098 labelled rows, height 128 | the reader recipe: 30 epochs × 171 batches = 5,130 steps |
| `count_tall` | `bash scripts/train/count_tall.sh --release <name> --gpus 0` | the 1,031 labelled rows at least 200 px tall, height 192, width budget 40,000 | 1,410 steps (74 batches per epoch) |
| `gap_f<K>` | `bash scripts/train/gap_finder.sh --release <name> --gpus 0 --fold K` | usable aligned rows of the other four folds | 40 epochs (steps follow from the rows) |

Both word-count readers report their fit on fold 0's rows, which are part of their training data. Like the
ConvNeXt-large reader, they compute the CTC loss on the CPU so that runs are repeatable.

**Word boundaries of training rows.** `bash scripts/train/align.sh --release <name> --gpus 0` aligns
every labelled row's exact reference through the ConvNeXt-large reader of its own fold, which did not
train on that row (`models/segmenter/align.py`): Viterbi forced alignment on the CTC lattice, then
one boundary per whitespace run between words, at the centre of the run's space frames, in
full-image pixels. A row abstains when its reference cannot be aligned; a boundary counts as
accepted when the mean space posterior over its frames is at least 0.2; a row is usable when it
aligned and every boundary was accepted. The output `outputs/runs/<name>/align/oof.jsonl` (+ stamp)
uses the cut-file row format and is read with `preprocessing.cuts.load_alignment`. By default the
readers are the release's `convnext_large` folds; `--reader-dir` points at other fold readers with a
`{fold}` pattern (for example newly trained endpoints,
`outputs/runs/<name>/train/convnext_large_f{fold}/endpoint`). Before reading anything the aligner
checks, from what each reader records, that the reader for fold K was held out on fold K: a release
reader through the manifest fragment `artifacts/manifests/parts/convnext_large.json` (its files are
also checked against it), a trained endpoint through its `training.json` (its training rows must be
exactly the labelled rows outside fold K). Other readers, a pattern without `{fold}` and two folds
with the same weights are refused; the stamp lists each fold's reader and this evidence.

**Gap finder.** Input: the grayscale strip at height 192 (width cap 5,376) plus the band channel;
target: a Gaussian bump (σ 1.5 columns) at every aligned word boundary on the 4-pixel column grid;
loss: binary cross-entropy with positive weight 8, averaged over valid columns; AdamW at 2e-4
(encoder 2e-5), weight decay 1e-4, gradient clip 5, bf16 autocast; batches of at most 16 rows with
widest width × rows ≤ 40,000; warmup max(50, steps/20) then cosine; EMA decay 0.999 endpoint after
40 epochs. Augmentation, keyed by row (the same draw every epoch): contrast ±15 %, brightness
±0.12 × 255, Gaussian noise σ 4, band edges moved by up to 15 % of the band height. Fold K's
aligned rows are scored at the end (threshold peaks against the aligned boundaries).

**Crops for reader training.** `bash scripts/train/crops.sh --release <name>` builds, for every
held-out fold K, word-window crops from usable aligned rows of the other folds only
(`preprocessing/crops.py`); the crop coordinates come from the forced aligner described above. Seven
kinds (generic, nearmiss, caretpunct, case, numlatin, tail, fivegram), 1,000 crops each at most,
seed 20260904; labels are exact reference substrings; boxes are full-height windows between aligned
boundaries. No image bytes are written: `preprocessing.crops.load_bank` returns verified rows and
`crop_image` cuts a crop from its parent.

`--max-steps N` stops a training run after N steps of the full schedule; `--resume` continues from
the newest verified checkpoint (or only redoes the end of a run that stopped after its last
checkpoint); `--force` starts over (the previous run folder is kept under a new name).

Bounded tests on one RTX A6000 (48 GB), first three steps: `count_short` 0.8–7.0 s per step (peak GPU
memory 34 GB), `count_tall` 5.3–7.8 s (33 GB), gap finder 0.7–7.6 s (30 GB); full-schedule times were
not measured.

## Licences

timm (Apache-2.0) provides the ConvNeXt implementation; ConvNeXt is described in Liu et al.,
"A ConvNet for the 2020s" (2022). The original ConvNeXt weights were released by Meta under the MIT
licence (text: `LICENSES/MIT-ConvNeXt.txt`); see `NOTICE.md`.
