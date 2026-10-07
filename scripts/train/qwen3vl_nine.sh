#!/usr/bin/env bash
# Train one fold of the Qwen3-VL 8B nine-view reader: fresh adapters on the pinned public base (stack "qwen3vl").
#
#   bash scripts/train/qwen3vl_nine.sh --release <name> --gpus 0 --fold K [--max-steps N] [--stop-after N]
#        [--resume] [--force] [--eval-limit N | --no-eval] [--check-frozen] [--crops-from NAME]
#        [--align-from NAME]
#
# Fold K trains on the other folds' labelled rows (nine views; windows from the aligner's word boundaries,
# scripts/train/align.sh) and their word crops (one strip image each, scripts/train/crops.sh), two epochs.
# The endpoint decodes fold K's held-out rows at the end; their windows come from steps 02 and 03 of the same
# release (scripts/02_cuts.sh and scripts/03_views.sh with --rows oof), checked before the first update.
# Outputs: outputs/runs/<release>/train/qwen3vl_nine_f<K>/ (checkpoints, endpoint/, telemetry, heldout/,
# summary.json). --max-steps N ends the run at update N (bounded tests; endpoint written); --stop-after N
# pauses; --resume continues from the newest verified checkpoint, also past an earlier --max-steps (give a
# larger one or none), exactly as an uninterrupted run; a stop request (SIGTERM or Ctrl-C) finishes the update
# in progress, writes a checkpoint and exits with code 75 (continue with --resume); --force starts over (the old
# folder is kept under a new name). One GPU per run.
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
parse_args "$@"
FOLD=""
for ((i = 0; i < ${#EXTRA_ARGS[@]}; i++)); do [[ "${EXTRA_ARGS[$i]}" == "--fold" ]] && FOLD="${EXTRA_ARGS[$((i + 1))]:-}"; done
if [[ -z "$FOLD" ]]; then echo "error: --fold K is required" >&2; exit 2; fi
if [[ -z "$GPUS" || "$GPUS" == *,* ]]; then echo "error: --gpus must name exactly one GPU" >&2; exit 2; fi
mapfile -t flags < <(common_flags)
run_logged "train_qwen3vl_nine_f${FOLD}" qwen3vl models.qwen3vl.train --role qwen3vl_nine "${flags[@]}" "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"
