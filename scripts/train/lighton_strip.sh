#!/usr/bin/env bash
# Train one fold of the LightOnOCR-2 single-strip reader from the pinned public base (stack "lighton").
#
#   bash scripts/train/lighton_strip.sh --release <name> --gpus 0 --fold K [--max-steps N] [--resume] [--force] [--eval-rows N]
#
# Needs the public base (once: bash scripts/01_get_weights.sh --release bundle-001 --training).
# Fold K trains on the other folds' labelled rows plus their word crops (scripts/train/crops.sh) and its
# held-out rows are decoded at the end. Settings: configs/recipes/lighton_strip_train.yaml. Outputs:
# outputs/runs/<release>/train/lighton_strip_f<K>/ (checkpoints, endpoints/step-<N>/ inference package,
# heldout.csv/.json, telemetry.jsonl, summary.json). --max-steps stops early (bounded tests); --resume
# continues from the newest verified checkpoint; SIGTERM saves a checkpoint and exits (code 75).
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
parse_args "$@"
export CUBLAS_WORKSPACE_CONFIG=":4096:8" NVIDIA_TF32_OVERRIDE=0 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
FOLD=0
for ((i = 0; i < ${#EXTRA_ARGS[@]}; i++)); do [[ "${EXTRA_ARGS[$i]}" == "--fold" ]] && FOLD="${EXTRA_ARGS[$((i + 1))]}"; done
mapfile -t flags < <(common_flags)
run_logged "train_lighton_strip_f${FOLD}" lighton models.lighton.train --role lighton_strip "${flags[@]}" "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"
