#!/usr/bin/env bash
# Step 03: nine-view window geometry (six full-height windows per row) from the word cuts.
#   bash scripts/03_views.sh [--release R] [--rows test|oof|all] [--limit N] [--force]
# Reads  outputs/runs/<release>/cuts/<part>.jsonl (+ stamp, from step 02).
# Writes outputs/runs/<release>/views/<part>.jsonl (+ stamp views/<part>.json). CPU only, core stack.
# A views file that verifies against its stamp and the current cut file is kept unless --force.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
parse_args "$@"
export CUDA_VISIBLE_DEVICES=""
mapfile -t flags < <(common_flags)
run_logged 03_views core preprocessing.views "${flags[@]}" "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"
