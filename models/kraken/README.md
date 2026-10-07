# Kraken medium CTC line reader (`kraken_medium`)

A PP-OCRv6 `medium` text-line recognizer for the kraken OCR engine: a convolutional backbone, a
non-recurrent sequence neck and a CTC head over 1,624 classes (the blank, class 0, and 1,623
characters). The release holds one complete checkpoint per fold (`f0` … `f4`). Every fold reads
the test rows; fold k also reads the held-out rows of fold k. For each row the reader returns up
to 25 alternatives whose scores fuse the CTC likelihood with a character 6-gram language model
(`models/kenlm/README.md`).

## Files

`weights/releases/<release>/kraken_medium/f<k>/`

| File | Content |
| --- | --- |
| `model.safetensors` | the complete checkpoint in kraken's native safetensors format: 418 tensors (float32 weights, batch-norm running statistics and counters); the codec and the architecture arguments are in its `kraken_meta` header |
| `codec.json` | the same codec as readable JSON, one `"character": [class index]` entry per line; class 0 is the blank |
| `config.json` | architecture, class count and preprocessing summary; the step refuses to run when the architecture or preprocessing disagrees with `configs/recipes/kraken_medium.yaml`, or the class count with the checkpoint |

| Fold | `model.safetensors` bytes | SHA-256 |
| --- | ---: | --- |
| f0 | 63,763,120 | `2681695069ff5098eb4e012365362a50d9c2caf0c46810b0b61c44dc3b1c3d57` |
| f1 | 63,763,120 | `de252cfe30b8d887e88cf7d6116f756b5f0320e1840c6057c65d0b677060991f` |
| f2 | 63,763,120 | `a23f2b57991894367d664f124b3d4663514cacbf7f6af327709c645da49f4a35` |
| f3 | 63,763,120 | `9357c1a230d24707cc0cdffdeebb0a006158fdfebb466406ecfe2480f63e91ad` |
| f4 | 63,763,120 | `6a6397d0ae164cd0fe0e300f49d49c38c62037f4d7d55cb285fec48003ac502b` |

`artifacts/manifests/parts/kraken_medium.json` lists every file with its bytes and SHA-256; the
step checks them before reading anything.

## Loading

`models/kraken/model.py`: `Reader(model.safetensors, recipe, device)`.

- kraken's own loader, `kraken.models.loaders.load_safetensors(path, tasks=['recognition'])`,
  builds `PPOCRv6Model` (variant `medium`, 1,624 classes) from the header and loads every tensor.
  Nothing else is downloaded.
- The network runs in eval mode with float32 weights, so batch-norm layers use the running
  statistics stored in the file.

## Preprocessing (one line image at a time)

1. Open the JPEG and convert it to RGB.
2. kraken `ImageInputTransforms(batch=1, height=160, width=0, channels=3, pad=(16, 0),
   valid_norm=False)`: aspect-preserving Lanczos resize to a height of 160 pixels, 16 white columns
   on each side, scaling to [0, 1], inversion (ink high, paper 0).
3. Zero padding on the right to a multiple of 8 columns. This padded width is the sequence length
   passed to the network; wider than 32,768 columns fails loudly (nothing is cropped).

## Inference

The forward pass runs under bfloat16 autocast on CUDA (weights stay float32); log-softmax is taken
in float32. Emissions have shape (frames, 1,624), with frames = padded width / 8. Batch size 1.
`configure_torch()` turns on deterministic kernels and turns off TF32, so repeated runs on the same
GPU type give identical emissions.

## Decoding

CTC prefix beam search with language-model fusion (`models/kenlm/fusion.py`): beam 64, per-frame
top 6 classes above log-probability -11, LM weight 0.8, length bonus 2.0, the best 25 kept. Test
rows use `char6_all`; the held-out rows of fold k use `char6_f<k>`. The beam search runs on
`--workers` CPU processes while the GPU computes the next rows' emissions.

## Output

`outputs/runs/<release>/predictions/kraken_medium/<test|oof>/f<k>.jsonl`, one line per row (test:
Test.csv order; oof: fold k's held-out rows in Train.csv order):

```text
{"ID": "...", "nbest": [{"text": "...", "score": 106.01}, ...]}     best first, at most 25
```

The sidecar `f<k>.json` records role, fold, part, release, recipe and code hashes, the
language-model file and SHA-256, the checkpoint SHA-256, the row count and ID-list hash, the
`--limit` used (`smoke: true` for bounded runs, never a submission), the output SHA-256, the
`no_answer` IDs (rows whose beam emptied, written with `"nbest": []`), device, timestamps and peak
GPU memory. A later run skips a part whose files still verify against all of these, unless
`--force`. The step reads whole parts; `--ids` is refused.

## Commands

Run these commands from the repository root, with the competition CSVs and character language models
prepared as described in the [root README](../../README.md).

```bash
bash install.sh core kraken
bash scripts/00_get_data.sh
bash scripts/01_get_weights.sh --release bundle-001
bash scripts/17_kraken.sh --gpus 0 --folds 0-4 --rows all --workers 4
.venvs/kraken/bin/python -m pytest tests/test_fusion.py -q
CUDA_VISIBLE_DEVICES=0 .venvs/kraken/bin/python -m pytest tests/gpu/test_kraken_smoke.py -q
```

`17_kraken.sh` runs `python -m models.kraken.predict` in the kraken environment, with the shipped
language models in `artifacts/lm/` (checked against `configs/kenlm.yaml`).

## Measured resources

One RTX A6000 and `--workers 4` CPU decoders (2026-10-06):

| Run | Rows | Time | Peak GPU memory |
| --- | ---: | ---: | ---: |
| fold 0, test rows | 1,374 | 52.6 s for the part, 56.9 s for the step (about 26 rows per second) | 0.38 GB |
| all five folds, test and held-out rows (`--rows all`) | 10,968 | 385 s for the step: about 46 s per test part, 28 s per held-out part | 0.38 GB |

## Checks

- On all five folds, test and held-out rows, the step's ten output files are byte-identical to
  `outputs/reference/predictions/{test,oof}/kraken_medium/f<k>.jsonl` (SHA-256 in
  `outputs/reference/MANIFEST.sha256`).
- `tests/test_fusion.py` (CPU) and `tests/gpu/test_kraken_smoke.py` (GPU: every fold loads and reads
  two rows, repeatably).

## Training

`models/kraken/train.py` trains one fold. The settings are in `configs/recipes/kraken_medium_train.yaml`,
kept apart from the inference recipe so that editing them never changes the identity of inference outputs;
the architecture and image geometry are the `model` and `preprocess` sections of
`configs/recipes/kraken_medium.yaml`, the same ones inference uses.

```bash
bash scripts/01_get_weights.sh --release bundle-001 --training --bases-only   # public bases shared by new runs
bash scripts/train/crops.sh --release <name>        # word-crop banks (needs scripts/train/align.sh)
bash scripts/train/kraken_medium.sh --release <name> --gpus 0 --fold K [--max-steps N] [--resume] [--force]
```

| Item | Setting |
| --- | --- |
| Start | the public PP-OCRv6 medium model, `weights/upstream/kraken--medium@zenodo-21788410/medium.safetensors` (bytes and SHA-256 checked); no other weights are loaded |
| Training rows | the labelled rows of the other four folds (`data/Train.csv`, `artifacts/folds/membership.csv`), plus the word crops `preprocessing/crops.py` cuts from those rows (training partition only, rows marked `duplicate_of` left out) |
| Held-out rows | fold K's rows, decoded greedily and scored with `common/metrics.py` every 2 epochs and at the end |
| Codec | union: the base codec plus every training character it lacks, each with a new seeded output row |
| Trainable | every layer; batch-norm layers stay in eval mode, so their running statistics stay as loaded |
| Data order | per epoch, the training rows are shuffled into updates of 8 rows; crop updates are spread evenly between them, `ceil(100 × crops / rows) / 100 × rows` crop slots per epoch, drawn parent by parent |
| Augmentation | contrast and brightness (probability 0.5), rotation of at most 1 degree (probability 0.25), keyed by data seed, epoch and row |
| Optimisation | 12 epochs; micro-batches of 2 rows; AdamW, learning rate 1e-4, weight decay 0.01 on tensors with two or more dimensions; linear warm-up over 5% of updates, then cosine decay to 5%; gradient-norm clipping at 1.0; bfloat16 autocast with float32 weights; CTC loss on the CPU, each row's loss divided by its label length |
| Seeds | 20260811 (generators at start), 42 (new output rows), 2026 (data order, crops, augmentation) |
| Length | about 14,300 updates per fold with the current crop banks (1,193–1,197 per epoch) |

Outputs, under `outputs/runs/<release>/train/kraken_medium_f<K>/`:

- `checkpoints/step-<N>/`: model, optimizer, random generators and trainer state, with `ready.json`
  binding every file by SHA-256. They are written every 25 updates, at evaluations and at every stop;
  the newest two are kept.
- `endpoints/step-<N>/`: the inference package described above (`model.safetensors`, `codec.json`,
  `config.json`), plus `training.json` and `probe.npz` (emissions of two held-out rows from the
  in-memory model). It is written at the end of the schedule and at a `--max-steps` stop.
  The reader takes the class count from the checkpoint and checks `config.json` and `codec.json`
  against it, so the inference recipe reads a trained endpoint unchanged.
- `evaluation/`, `telemetry.jsonl` (one line per update) and `summary.json`.

`--resume` continues from the newest verified checkpoint of the same binding (recipe, base, data,
crops, code and software). SIGTERM finishes the update in progress, writes a checkpoint and exits
with code 75. Kernels are deterministic, so a resumed run continues exactly as an uninterrupted one.
When the newest checkpoint is already at the requested stop but that update's endpoint is missing or
does not verify (the run stopped after its last checkpoint), `--resume` redoes only the end from that
checkpoint: the held-out evaluation where one is due and the endpoint export, with the same package
files (model, codec, config, probe emissions) an uninterrupted run writes. With a verified endpoint it
reports that there is nothing to do; it never ends successfully without a verified endpoint at the
requested stop.
`tests/gpu/test_kraken_train.py` checks one update from the base, saving and reloading, an
interruption with resume, and a two-row prediction from the saved endpoint. On one RTX A6000 (48 GB)
it ran at about 0.5 s per update (8 rows), peak GPU memory 6.7 GB: roughly 2 h for a fold's
14,300 updates, plus the held-out evaluations.

## Environment

`.venvs/kraken` (`install/install.sh kraken`): Python 3.11.13, torch 2.10.0+cu128, torchvision
0.25.0+cu128, kraken 7.1.1, numpy 2.4.6, pillow 12.3.0, safetensors 0.7.0, and the kenlm 0.3.0
query module compiled with maximum order 12. All versions come from `install/locks/kraken.lock`.

## Licences

- kraken 7.1.1: Apache License 2.0.
- The upstream PP-OCRv6 medium model record (Benjamin Kiessling, DOI 10.5281/zenodo.21788410,
  Apache License 2.0) is mirrored byte for byte in `weights/upstream/kraken--medium@zenodo-21788410/`
  with its notice. Only training uses that file; inference never reads it.
