#!/usr/bin/env bash
# Step 12: Qwen3.5-9B single-strip reader, beam 4; pinned public base + one adapter package per fold.
#   bash scripts/12_qwen35_strip.sh --gpus 0 [--folds 0-4] [--rows test|oof|all] [--limit N] [--force]
# Several GPUs (--gpus 0,2) spread the folds, one process per GPU. Needs: install/install.sh qwen35,
# data/images (step 00), weights/upstream/Qwen--Qwen3.5-9B@c2022362/ and
# weights/releases/<release>/qwen35_strip/f<k>/ (step 01).
# Writes <run dir>/predictions/qwen35_strip/<part>/f<k>.csv + f<k>.json (run dir: outputs/runs/<release>/).
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
parse_args "$@"
# The decoding policy was qualified with exactly this environment; models/qwen35/model.py checks it.
export PYTHONHASHSEED=20260811 CUBLAS_WORKSPACE_CONFIG=":4096:8" NVIDIA_TF32_OVERRIDE=0 \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
mapfile -t flags < <(common_flags)
run_logged 12_qwen35_strip qwen35 models.qwen35.predict --role qwen35_strip "${flags[@]}" "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"
