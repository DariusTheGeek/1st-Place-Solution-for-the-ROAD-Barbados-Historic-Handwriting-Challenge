#!/usr/bin/env bash
# Rebuild the six character language models from data/Train.csv (CPU, stack "core") and check them against
# configs/kenlm.yaml, so they equal, byte for byte, the files shipped in artifacts/lm/ that step 17 reads.
#
#   bash scripts/train/lm_build.sh --release <name> [--force]
#
# Writes outputs/runs/<release>/lm/char6_f0.arpa ... char6_f4.arpa, char6_all.arpa and models.json.
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
parse_args "$@"
no_ids
export CUDA_VISIBLE_DEVICES=""
mapfile -t flags < <(common_flags)
run_logged lm_build core models.kenlm.build "${flags[@]}"
