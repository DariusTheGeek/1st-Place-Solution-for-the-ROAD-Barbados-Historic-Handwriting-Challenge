#!/usr/bin/env bash
# Step 17: Kraken medium CTC reader -> up to 25 alternatives per row with language-model fused scores.
#
#   bash scripts/17_kraken.sh --gpus 0 [--folds 0-4] [--rows test|oof|all] [--limit N] [--workers 4] [--force]
#
# Runs models.kraken.predict in the kraken environment: emissions on the GPU, then beam search fused with
# the shipped character language models (artifacts/lm/, checked against configs/kenlm.yaml) on --workers
# CPU processes (the first GPU of --gpus is used). Writes
#   outputs/runs/<release>/predictions/kraken_medium/<test|oof>/f<k>.jsonl  (+ f<k>.json sidecar)
# Outputs that already verify are skipped unless --force. --ids is refused (whole parts only).
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
parse_args "$@"
mapfile -t flags < <(common_flags)
run_logged 17_kraken kraken models.kraken.predict "${flags[@]}" "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"
