# Qwen3-VL 8B readers

Two reader roles, five folds each, all on one public base model:

| Role | Step | Input per line | Recipe |
|---|---|---|---|
| `qwen3vl_strip` | `scripts/10_qwen3vl_strip.sh` | one image of the whole line | `configs/recipes/qwen3vl_strip.yaml` |
| `qwen3vl_nine` | `scripts/11_qwen3vl_nine.sh` | nine images: overview, six windows, two filtered copies | `configs/recipes/qwen3vl_nine.yaml` |

## Weights

| Part | Where | Format |
|---|---|---|
| Base | `weights/upstream/unsloth--Qwen3-VL-8B-Instruct-unsloth-bnb-4bit@b5b904c3/` | [`unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit`](https://huggingface.co/unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit) at revision `b5b904c3fcdc7541adf2a2bb219b0ed95288c794` (Apache-2.0): Qwen3-VL-8B-Instruct with most language-model linear layers in 4-bit NF4 (bitsandbytes), the vision tower, mergers, embeddings and output head in bfloat16. Downloaded from its own repository; files checked against that repository's hashes |
| Packages | `weights/releases/<release>/<role>/f<k>/` | `adapter_model.safetensors` (744 tensors), `adapter_config.json`, `README.md` |

Each package holds a rank-32 LoRA adapter (alpha 32, no dropout, no bias) on the attention and MLP
projections of both the vision tower and the language model (720 float32 tensors), plus the
visual merger and the three deepstack mergers as complete modules (24 bfloat16 tensors). The
processor, tokenizer and chat template are the base's, unchanged. File sizes and SHA-256 values
are in `artifacts/manifests/parts/qwen3vl_strip.json` and `qwen3vl_nine.json`.

## Loading (`model.py`)

No merge and no conversion. In a fresh process with the environment of
`model.process_environment` (deterministic cuBLAS workspace, TF32 off, bitsandbytes CUDA 12.4
kernels):

1. `FastVisionModel.from_pretrained(<base>, load_in_4bit=True, use_gradient_checkpointing='unsloth', device_map='sequential')`
   with the recipe's context length; the base must expose 245 4-bit linear layers, none in the vision tower.
2. `FastVisionModel.get_peft_model` builds the LoRA layout above, with the four merger modules as
   `modules_to_save`; those modules are cast to bfloat16.
3. Every tensor of `adapter_model.safetensors` is loaded (`set_peft_model_state_dict`) and compared
   with the file, bit for bit.
4. The tokenizer pads on the left; the image processor keeps every rendered image at its size
   (`shortest_edge` 1024, `longest_edge` = the recipe's pixel budget); the model is switched to
   training mode and the Unsloth vision data collator is built with the settings `train.py` uses,
   for the warm-up pass below.
5. Warm-up: one forward pass (no gradient, no update, bfloat16 autocast) on four generated noise
   lines rendered as the role's view, with the target text `warm up` (recipe key `warmup`). Then
   inference mode. Unsloth's compiled model switches torch.compile to "eager on recompile" after
   its second inference call; the warm-up gives the compiled functions a second set of shapes
   before that switch, so every batch runs the same compiled code. Without it, batches whose
   image sizes differ from the first batch run some functions eagerly and a few rows decode
   differently. The warm-up reads no data and the adapter weights are checked unchanged afterwards.

## Pixels and prompt (`render.py`, `prompts.py`)

* Strip view: the line scaled to height 160 (width capped at 5120, aspect kept, Lanczos), padded to
  multiples of 32 with the median colour of the image border, content centred.
* Nine views: (1) the strip view; (2-7) six full-height windows from `preprocessing/views.py`
  (balanced six, on word boundaries), each scaled to height 320 (width capped at 1280) and padded to
  multiples of 32 with the median of its border pixels; (8) an illumination-flat line and (9) an
  ink-residual line, both as strip views.
* Prompts: `STRIP_PROMPT` and `nine_prompt(6)` in `prompts.py`, after the images in one user turn.

## Decoding (`predict.py`)

Rows: test rows in `Test.csv` order; with `--rows oof|all`, the held-out rows of fold k in
`Train.csv` order. For each fold and part:

Every pass below runs in a fresh process that loads the reader and runs the warm-up first.

1. Beam pass (fresh process): batches of 4 rows in file order, 4 beams, no sampling, length
   penalty 1, at most 192 new tokens; text = generated tokens without special tokens.
2. Guard: a row that used all 192 new tokens has its repeated tail cut (a unit of up to 60
   characters repeated at least 3 times).
3. Fallback (fresh process): rows the guard could not shorten are decoded again greedily together
   with their original batch of 4; the greedy text replaces the row's text when it ends before 192 tokens.
4. No answer: if the greedy pass also uses all 192 tokens, the reader gives no answer for that row:
   empty text in the CSV and the ID under `no_answer` in the sidecar. An empty decoded text is an
   ordinary empty answer.

Outputs: `outputs/runs/<release>/predictions/<role>/<part>/f<k>.csv` (`ID,text`, texts exactly as
decoded) and `f<k>.json` (rows, CSV SHA-256, recipe/weights/views/code hashes, `no_answer`, rows cut
by the guard, fallback decisions, timing, peak GPU memory, package versions). A part whose CSV and
sidecar verify is skipped unless `--force`. Per-batch token ids are kept under
`outputs/runs/<release>/work/<role>/<part>/f<k>/`.

The base and package files must match `artifacts/manifests/parts/<role>.json` of the requested
release (sizes and SHA-256); other weights are refused. Each pass compiles from an empty cache. A
stopped step (SIGTERM or Ctrl-C) also stops its decode processes; rerun the same command to finish.

## Running

Run these commands from the repository root, with the competition CSVs prepared as described in the
[root README](../../README.md). The nine-view example prepares both test and held-out windows.

```bash
bash install.sh core seg qwen3vl
bash scripts/00_get_data.sh
bash scripts/01_get_weights.sh --release bundle-001
bash scripts/02_cuts.sh --gpus 0 --rows all          # nine-view only: word cuts (step 02)
bash scripts/03_views.sh --rows all                  # nine-view only: window geometry from those cuts
bash scripts/10_qwen3vl_strip.sh --gpus 0 --folds 0-4 --rows test
bash scripts/11_qwen3vl_nine.sh  --gpus 0 --folds 0-4 --rows all
```

Use `--gpus 0,1` to spread folds over two GPUs. To read a custom list instead, create `rows.txt` and run
`bash scripts/11_qwen3vl_nine.sh --gpus 0 --folds 1-3 --ids rows.txt`.

`--ids FILE` (JSON list or one ID per line) decodes only the batches of 4 that contain a listed
row, using the same batches as a full run, and writes only the listed rows (sidecar
`"partial": true`); their texts equal the full run's. A `--limit N` smoke run decodes the first N
rows of each part; with N a multiple of 4 its texts equal the full run's, otherwise the shorter last
batch can change them.

Measured on one RTX A6000 (beam 4, batches of 4): loading and warm-up about 25 s per pass; strip
about 1.9 s per row, peak about 14 GiB; nine views about 7.3 to 8.1 s per row, peak about 35 GiB.

## Training

Training code for new packages of both roles; it does not run during inference.

| Item | Value |
|---|---|
| Code | `models/qwen3vl/train.py`, started by `scripts/train/qwen3vl_strip.sh` / `scripts/train/qwen3vl_nine.sh` (one GPU, one fold per run) |
| Recipe | `configs/recipes/qwen3vl_strip_train.yaml`, `configs/recipes/qwen3vl_nine_train.yaml` (rendering, prompt and decoding come from the inference recipes) |
| Start | the pinned public base above with freshly initialised LoRA layers (rank 32, alpha 32, no dropout, init seed 42) on the vision and language attention and MLP projections, plus the visual merger and the three deepstack mergers trained in full (bfloat16); each fold and view starts independently from the base |
| Training rows | fold k trains on the labelled rows of the other four folds of `Train.csv` (3,278 or 3,279 rows) and on about 6,400 word n-gram crops of those rows (`preprocessing/crops.py`: held-out rows never make crops; a crop is labelled with its exact substring); fold k's held-out rows are only decoded at the end |
| Inputs | rows rendered as at inference; nine-view windows from the aligner's word boundaries (`align/oof.jsonl`) for every training row, including rows where some boundaries have low evidence (crops come only from rows whose boundaries are all accepted); a crop is one strip image with the strip prompt; the target is the exact text, with loss on the target tokens only |
| Steps | 2 epochs, batches of 4 examples, 2 batches per update (about 2,424 to 2,428 updates per fold); order per epoch from `torch.randperm` seeded 2026 + epoch; jitter from the second epoch (contrast, brightness, small rotation for rows) |
| Optimizer | bitsandbytes AdamW8bit; learning rate 2e-4 (LoRA) and 1e-5 (mergers); weight decay 0.01 (not on merger biases and norms); linear warm-up over ceil(horizon x 0.04516) updates, then cosine decay to 0; gradient norm clipped at 1; bfloat16 mixed precision; Unsloth gradient checkpointing; seed 20260811 |
| Outputs | `outputs/runs/<release>/train/<role>_f<k>/`: verified checkpoints (adapter, optimizer, schedule, RNG states, consumed batches), `endpoint/` in the package format above (reloaded once and checked for identical logits), held-out predictions and score, telemetry, `summary.json` |

```bash
bash scripts/train/crops.sh --release R            # crop banks (needs scripts/train/align.sh first)
bash scripts/train/qwen3vl_strip.sh --release R --gpus 0 --fold 0
bash scripts/train/qwen3vl_nine.sh  --release R --gpus 0 --fold 0  # held-out windows: steps 02 and 03 with --rows oof
bash scripts/train/qwen3vl_strip.sh --release R --gpus 0 --fold 0 --max-steps 100   # a bounded run, endpoint at update 100
bash scripts/train/qwen3vl_strip.sh --release R --gpus 0 --fold 0 --resume   # after an interruption, or to go on to the end
```

Flags of both scripts: `--release --gpus --fold` (one GPU, one fold), `--max-steps N`, `--stop-after N`,
`--resume`, `--force`, `--eval-limit N` or `--no-eval`, `--check-frozen`, `--crops-from NAME` and, for the
nine-view role only, `--align-from NAME` (NAME: another release's run folder under `outputs/runs/`).
`--max-steps N` ends a run at update N of the full schedule (same learning rates and data order) and writes its
endpoint; `--stop-after N` pauses at update N. Both continue with `--resume`, given a larger `--max-steps` or
none (the full schedule), and the continued run makes exactly the updates of an uninterrupted one. A stop
request (SIGTERM, or Ctrl-C through the script) finishes the update in progress, writes a checkpoint and exits
with code 75; outside the update loop (loading, export, held-out decode) the run exits with code 75 at once,
everything finished being in a checkpoint already; `--resume` continues. Before the first
update a run checks that its held-out decode can run at the end (the held-out images and, for the nine-view role,
their windows from steps 02 and 03 of the same release) and stops at once if not, unless `--no-eval`.

The bounded tests (`tests/gpu/test_qwen3vl_train.py`) run four updates per role from the base and check the
frozen base, the trained tensors, the package reload, a two-row held-out decode through the inference code, a
run ended by `--max-steps 1` and extended with `--resume` (paused at update 2, stopped on request during update 3
with a checkpoint after it, resumed to update 4) against an uninterrupted run of four updates, and the early stop
when the held-out windows are missing.

Measured cost on one 48 GB RTX A6000 (12 updates through the step scripts, paused at update 6 and resumed):
about 4.7 s per update for the strip role (peak 11.4 GiB) and about 31 s per update for the nine-view role
(peak 14.7 GiB), so one fold trains in about 3.2 h (strip) or about 21 h (nine-view), followed by the
held-out decode of its rows.

## Reproducibility

The decoded text depends on the GPU kernels. On NVIDIA RTX A6000 GPUs with the pinned stack
(`install/requirements-qwen3vl.txt`), the GPU smoke test (`tests/gpu/test_qwen3vl_smoke.py`) decodes the
first batch of four test rows with every fold of both roles and requires exactly the texts saved in
`outputs/reference/predictions/test/`. Other GPU models or package versions can change rare rows.
