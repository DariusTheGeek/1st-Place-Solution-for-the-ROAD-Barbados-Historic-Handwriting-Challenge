#!/usr/bin/env bash
# Step 15: LightOnOCR-2 nine-view reader (overview, six word-boundary windows, two filtered strips), beam 4.
#   bash scripts/15_lighton_nine.sh --gpus 0 [--folds 0-4] [--rows test|oof|all] [--limit N] [--force]
# Several GPUs (--gpus 0,2) spread the folds, one process per GPU. Needs: install/install.sh lighton,
# data/images (step 00), weights/releases/<release>/lighton_nine/f<k>/ (step 01) and the word cuts of the
# requested rows: outputs/runs/<release>/cuts/<part>.jsonl with its .json stamp (step 02). The six windows
# come from the shared nine-view geometry (preprocessing/views.py, as in step 03).
# Writes outputs/runs/<release>/predictions/lighton_nine/<part>/f<k>.csv + f<k>.json.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
parse_args "$@"
export CUBLAS_WORKSPACE_CONFIG=":4096:8" NVIDIA_TF32_OVERRIDE=0 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
mapfile -t flags < <(common_flags)
run_logged 15_lighton_nine lighton models.lighton.predict --role lighton_nine "${flags[@]}" "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"
