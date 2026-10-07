#!/usr/bin/env bash
# Train one fold of the Qwen3.5-9B nine-view reader (windows at 448 px): fresh adapters on the pinned public base (stack "qwen35").
#
#   bash scripts/train/qwen35_nine.sh --release <name> --gpus 0 --fold K [--max-steps N] [--resume] [--force]
#
# Fold K trains on the other folds' labelled rows (820 updates) and its endpoint decodes fold K's held-out rows
# at the end. Outputs: outputs/runs/<release>/train/qwen35_nine_f<K>/ (checkpoints, endpoint/, telemetry.jsonl,
# summary.json, and heldout/predictions/qwen35_nine/oof/f<K>.csv; the release's own predictions/ are never
# written). --max-steps stops early (bounded tests; add --eval-limit N to decode N held-out rows); --resume
# continues from the newest verified checkpoint (and finishes a run stopped after its last update); SIGTERM
# writes a checkpoint after the update in progress and exits with code 75; --force starts over (the old
# folder is kept under a new name). One GPU per run.
# Needs the word boundaries of the training rows from the aligner (scripts/train/align.sh: align/oof.jsonl; or
# --align-from <release> for the aligner output of another release's run folder) and, for the held-out decode,
# step 03's views/oof.jsonl.
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
parse_args "$@"
FOLD=""
for ((i = 0; i < ${#EXTRA_ARGS[@]}; i++)); do [[ "${EXTRA_ARGS[$i]}" == "--fold" ]] && FOLD="${EXTRA_ARGS[$((i + 1))]}"; done
if [[ -z "$FOLD" ]]; then echo "error: --fold K is required" >&2; exit 2; fi
# The training and decoding policies were qualified with exactly this environment; models/qwen35 checks it.
export PYTHONHASHSEED=20260811 CUBLAS_WORKSPACE_CONFIG=":4096:8" NVIDIA_TF32_OVERRIDE=0 \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
mapfile -t flags < <(common_flags)
run_logged "train_qwen35_nine_f${FOLD}" qwen35 models.qwen35.train --role qwen35_nine "${flags[@]}" "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"
