#!/usr/bin/env bash
# Step 14: LightOnOCR-2 single-strip reader, beam 4, one complete checkpoint per fold.
#   bash scripts/14_lighton_strip.sh --gpus 0 [--folds 0-4] [--rows test|oof|all] [--limit N] [--force]
# Several GPUs (--gpus 0,2) spread the folds, one process per GPU. Needs: install/install.sh lighton,
# data/images (step 00) and weights/releases/<release>/lighton_strip/f<k>/ (step 01).
# Writes outputs/runs/<release>/predictions/lighton_strip/<part>/f<k>.csv + f<k>.json.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
parse_args "$@"
export CUBLAS_WORKSPACE_CONFIG=":4096:8" NVIDIA_TF32_OVERRIDE=0 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
mapfile -t flags < <(common_flags)
run_logged 14_lighton_strip lighton models.lighton.predict --role lighton_strip "${flags[@]}" "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"
