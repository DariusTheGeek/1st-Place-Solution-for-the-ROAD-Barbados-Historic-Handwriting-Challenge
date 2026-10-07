#!/usr/bin/env bash
# Build the weight release of a run_training.sh release (CPU; stack "core"; scripts/train/make_release.py).
#
#   bash scripts/train/release.sh --release <name> [--roles segmenter,convnext_large] [--folds 0-4] [--force]
#
# Checks every trained endpoint under outputs/runs/<name>/train/ (finished, files as its trainer listed them, held out on its
# fold), copies the files inference loads into weights/releases/<name>/ (real copies, SHA-256 checked) and writes
# artifacts/manifests/<name>/<role>.json and artifacts/manifests/<name>.json. --roles builds some roles only (a
# partial release: run_training.sh stages the word-boundary models this way before step 02); --folds names the
# folds of the 7 other models (default: those run_training.sh trained for the release); --force copies again even
# when a staged file already verifies. run_training.sh runs this script in its stages "cuts" and "release".
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
FOLDS_GIVEN=""
for a in "$@"; do [[ "$a" == "--folds" ]] && FOLDS_GIVEN=1; done
parse_args "$@"
no_ids
export CUDA_VISIBLE_DEVICES=""
flags=(--release "$RELEASE" --workers "$WORKERS")
[[ -n "$FOLDS_GIVEN" ]] && flags+=(--folds "$FOLDS")
[[ -n "$FORCE" ]] && flags+=("$FORCE")
run_logged train_release core scripts.train.make_release "${flags[@]}" "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"
