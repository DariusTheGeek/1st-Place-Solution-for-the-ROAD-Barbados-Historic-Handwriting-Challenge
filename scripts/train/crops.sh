#!/usr/bin/env bash
# Word n-gram crop banks for reader training, one per held-out fold (CPU; stack "seg").
#
#   bash scripts/train/crops.sh --release <name> [--folds 0-4] [--align-from <name>] [--force]
#
# Needs the word boundaries of scripts/train/align.sh. Writes outputs/runs/<release>/crops/f<K>.jsonl
# + f<K>.json; no image bytes (preprocessing.crops.crop_image cuts a crop from its parent on demand).
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
parse_args "$@"
mapfile -t flags < <(common_flags)
run_logged train_crops seg preprocessing.crops "${flags[@]}" "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"
