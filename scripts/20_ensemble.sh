#!/usr/bin/env bash
# Step 20: 8 models x 5 folds -> weighted vote -> submission.csv (and the held-out ensemble with --rows oof|all). CPU only.
# A complete run also writes outputs/submission/final_submission.csv (never a --limit run or the replay).
#   bash scripts/20_ensemble.sh --rows all
#   bash scripts/20_ensemble.sh --replay-reference --rows all   # rebuild reference-001 from saved predictions
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
parse_args "$@"
export CUDA_VISIBLE_DEVICES=""
mapfile -t flags < <(common_flags)
replay=""
for a in "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"; do [[ "$a" == "--replay-reference" ]] && replay=1; done
if [[ -n "$replay" ]]; then
  RELEASE="replay-reference"
  run_logged 20_ensemble core ensemble.run --replay-reference --rows "$ROWS" --workers "$WORKERS" \
    ${LIMIT:+--limit "$LIMIT"}
  # A bounded replay is a smoke test (step 21 has nothing to compare it with)
  [[ -n "$LIMIT" ]] || run_logged 21_check core ensemble.check --release replay-reference --replay-reference
else
  run_logged 20_ensemble core ensemble.run "${flags[@]}" "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"
fi
