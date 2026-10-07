#!/usr/bin/env bash
# Step 11: Qwen3-VL 8B nine-view reader. Pinned 4-bit base + one adapter package per fold; beam 4.
#   bash scripts/11_qwen3vl_nine.sh --gpus 0 [--release R] [--folds 0-4] [--rows test|oof|all] [--limit N] [--force]
#        [--ids FILE]
# Needs outputs/runs/<release>/views/<part>.jsonl from step 03, built from step 02's cuts of the same run.
# Writes outputs/runs/<release>/predictions/qwen3vl_nine/<part>/f<k>.csv (ID,text) + f<k>.json.
# Several GPUs (--gpus 0,2) decode different folds in parallel, one process per GPU. --limit N (a multiple of 4
# keeps the full run's batches) is a smoke run; --ids FILE writes only the listed rows (a partial output).
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
parse_args "$@"
mapfile -t flags < <(common_flags)
run_logged 11_qwen3vl_nine qwen3vl models.qwen3vl.predict --role qwen3vl_nine "${flags[@]}" "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"
