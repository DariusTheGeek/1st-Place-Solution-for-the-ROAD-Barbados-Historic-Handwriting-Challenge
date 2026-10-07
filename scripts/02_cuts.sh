#!/usr/bin/env bash
# Step 02: model-predicted word cuts (two word-count readers + five gap finders; stack "seg").
#
#   bash scripts/02_cuts.sh --release bundle-001 --gpus 0 --rows test|oof|all [--folds 0-4] [--limit N] [--force]
#
# Writes outputs/runs/<release>/cuts/<part>.jsonl and its stamp <part>.json. "oof" covers the
# training rows of the requested folds; --limit N keeps the first N test rows or the first N rows of
# each fold. The staged cut models are checked against the release's manifest fragment (models/releases.py).
# Parts whose verified files already cover the request with the same models, recipe and code are
# skipped unless --force. --ids is refused (cuts are made for whole parts). Uses the first GPU listed
# in --gpus.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
parse_args "$@"
mapfile -t flags < <(common_flags)
run_logged 02_cuts seg models.segmenter.predict "${flags[@]}" "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"
