#!/usr/bin/env bash
# Step 01: resolve one weight release (2 upstream bases, 8 models x 5 folds, 7 cut models).
# Files that already verify are not downloaded again; the release is selected only when complete.
#   bash scripts/01_get_weights.sh [--release bundle-001] [--verify] [--training]
#   (--training also fetches the training-only starting points)
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
parse_args "$@"
no_ids
export CUDA_VISIBLE_DEVICES=""
run_logged 01_get_weights core download_weights --release "$RELEASE" "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"
