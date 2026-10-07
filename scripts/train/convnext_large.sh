#!/usr/bin/env bash
# Train one fold of the ConvNeXt-large CTC reader from the pinned public base (stack "seg").
#
#   bash scripts/train/convnext_large.sh --release <name> --gpus 0 --fold K [--max-steps N] [--resume] [--force]
#
# Fold K trains on the other folds' labelled rows. Outputs: outputs/runs/<release>/train/convnext_large_f<K>/
# (checkpoints, endpoint/, telemetry.jsonl, summary.json). --max-steps stops early (bounded tests);
# --resume continues from the newest verified checkpoint, or only redoes the end (endpoint, checks,
# summary) when the run stopped after its last checkpoint; --force starts over (the old folder is kept).
# The public base comes from: bash scripts/01_get_weights.sh --release <name> --training
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
parse_args "$@"
FOLD=0
for ((i = 0; i < ${#EXTRA_ARGS[@]}; i++)); do [[ "${EXTRA_ARGS[$i]}" == "--fold" ]] && FOLD="${EXTRA_ARGS[$((i + 1))]}"; done
mapfile -t flags < <(common_flags)
run_logged "train_convnext_large_f${FOLD}" seg models.convnext.train "${flags[@]}" "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"
