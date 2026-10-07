#!/usr/bin/env bash
# Train the word-count reader for rows under 200 px (all labelled rows, height 128; stack "seg").
#
#   bash scripts/train/count_short.sh --release <name> --gpus 0 [--max-steps N] [--resume] [--force]
#
# Outputs: outputs/runs/<release>/train/count_short/ (checkpoints, endpoint/, telemetry.jsonl, summary.json).
# --resume as in scripts/train/convnext_large.sh. The public base comes from:
# bash scripts/01_get_weights.sh --release <name> --training
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
parse_args "$@"
mapfile -t flags < <(common_flags)
run_logged train_count_short seg models.segmenter.train --model count_short "${flags[@]}" "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"
