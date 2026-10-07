#!/usr/bin/env bash
# Train one fold of the Kraken medium CTC reader from the public base model (stack "kraken").
#
#   bash scripts/train/kraken_medium.sh --release <name> --gpus 0 --fold K [--max-steps N] [--resume] [--force] [--eval-rows N]
#
# Fold K trains on the other folds' labelled rows plus their word crops (scripts/train/crops.sh) and is
# checked on fold K's held-out rows. Settings: configs/recipes/kraken_medium_train.yaml.
# Outputs: outputs/runs/<release>/train/kraken_medium_f<K>/ (checkpoints/, endpoints/step-<N>/ inference
# package, evaluation/, telemetry.jsonl, summary.json). --max-steps stops early (bounded tests); --resume
# continues from the newest verified checkpoint, or only redoes the end (evaluation where due, endpoint)
# when the run stopped after its last checkpoint; it never ends successfully without a verified endpoint.
# SIGTERM finishes the update in progress, writes a checkpoint and exits with code 75; --force starts over
# (the old folder is renamed, not deleted). The public base comes from:
# bash scripts/01_get_weights.sh --release <name> --training
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
parse_args "$@"
export CUBLAS_WORKSPACE_CONFIG=":4096:8" NVIDIA_TF32_OVERRIDE=0
FOLD=0
for ((i = 0; i < ${#EXTRA_ARGS[@]}; i++)); do [[ "${EXTRA_ARGS[$i]}" == "--fold" ]] && FOLD="${EXTRA_ARGS[$((i + 1))]}"; done
mapfile -t flags < <(common_flags)
run_logged "train_kraken_medium_f${FOLD}" kraken models.kraken.train "${flags[@]}" "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"
