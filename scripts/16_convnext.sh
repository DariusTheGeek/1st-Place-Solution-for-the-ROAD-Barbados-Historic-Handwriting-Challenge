#!/usr/bin/env bash
# Step 16: ConvNeXt-large CTC reader, greedy decoding, five folds (stack "seg").
#
#   bash scripts/16_convnext.sh --release bundle-001 --gpus 0 --folds 0-4 --rows test|oof|all [--limit N] [--force] [--emissions]
#
# Writes outputs/runs/<release>/predictions/convnext_large/<part>/f<k>.csv (ID,text) and the
# sidecar f<k>.json; --emissions also writes per-frame log-probabilities under emissions/. The staged
# folds are checked against the release's manifest fragment (models/releases.py); outputs that verify
# against the same weights, recipe and code are skipped unless --force. --ids is refused (whole parts only).
# Uses the first GPU listed in --gpus.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
parse_args "$@"
mapfile -t flags < <(common_flags)
run_logged 16_convnext seg models.convnext.predict "${flags[@]}" "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"
