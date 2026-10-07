#!/usr/bin/env bash
# Train one fold of the gap finder from the pinned public base (stack "seg").
#
#   bash scripts/train/gap_finder.sh --release <name> --gpus 0 --fold K [--align-from <name>] [--max-steps N] [--resume] [--force]
#
# Labels: word boundaries from scripts/train/align.sh (outputs/runs/<release>/align/oof.jsonl, or the
# release named by --align-from). Fold K trains on the usable aligned rows of the other folds.
# Outputs: outputs/runs/<release>/train/gap_f<K>/. --resume as in scripts/train/convnext_large.sh.
# The public base comes from: bash scripts/01_get_weights.sh --release <name> --training
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
parse_args "$@"
FOLD=0
for ((i = 0; i < ${#EXTRA_ARGS[@]}; i++)); do [[ "${EXTRA_ARGS[$i]}" == "--fold" ]] && FOLD="${EXTRA_ARGS[$((i + 1))]}"; done
mapfile -t flags < <(common_flags)
run_logged "train_gap_f${FOLD}" seg models.segmenter.train --model gap "${flags[@]}" "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"
