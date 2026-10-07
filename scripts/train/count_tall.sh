#!/usr/bin/env bash
# Train the word-count reader for rows of 200 px and taller (those labelled rows, height 192; stack "seg").
#
#   bash scripts/train/count_tall.sh --release <name> --gpus 0 [--max-steps N] [--resume] [--force]
#
# Outputs: outputs/runs/<release>/train/count_tall/ (checkpoints, endpoint/, telemetry.jsonl, summary.json).
# --resume as in scripts/train/convnext_large.sh. The public base comes from:
# bash scripts/01_get_weights.sh --release <name> --training
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
parse_args "$@"
mapfile -t flags < <(common_flags)
run_logged train_count_tall seg models.segmenter.train --model count_tall "${flags[@]}" "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"
