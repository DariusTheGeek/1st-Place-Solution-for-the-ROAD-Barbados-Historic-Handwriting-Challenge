#!/usr/bin/env bash
# Step 10: Qwen3-VL 8B strip reader. Pinned 4-bit base + one adapter package per fold; beam 4.
#   bash scripts/10_qwen3vl_strip.sh --gpus 0 [--release R] [--folds 0-4] [--rows test|oof|all] [--limit N] [--force]
#        [--ids FILE]
# Writes outputs/runs/<release>/predictions/qwen3vl_strip/<part>/f<k>.csv (ID,text) + f<k>.json.
# Several GPUs (--gpus 0,2) decode different folds in parallel, one process per GPU. --limit N (a multiple of 4
# keeps the full run's batches) is a smoke run; --ids FILE writes only the listed rows (a partial output).
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
parse_args "$@"
mapfile -t flags < <(common_flags)
run_logged 10_qwen3vl_strip qwen3vl models.qwen3vl.predict --role qwen3vl_strip "${flags[@]}" "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"
