#!/usr/bin/env bash
# Step 21: compare a finished run with reference-001 (CPU). Run after step 20. A bounded run gets the spot
# check: its readings and answers on the test rows it read, against the shipped ones in outputs/reference/.
#   bash scripts/21_check.sh [--release bundle-001] [--limit N]
#   bash scripts/21_check.sh --release bundle-001 --no-reference  # public output validation
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
parse_args "$@"
no_ids
export CUDA_VISIBLE_DEVICES=""
run_logged 21_check core ensemble.check --release "$RELEASE" "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"
