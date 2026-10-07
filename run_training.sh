#!/usr/bin/env bash
# Whole training workflow: every model from its pinned public base on the competition's training lines only,
# then a new weight release that run_inference.sh loads with --release NAME. No step needs editing.
#
#   bash run_training.sh --release NAME [--gpus 0,1,2,3] [--folds 0-4] [--max-steps N] [--eval-limit N]
#                        [--resume] [--force] [--from STAGE] [--only STAGE] [--workers N]
#
#   --release NAME   the new release (required): weights/releases/NAME/, artifacts/manifests/NAME.json and every
#                    output in outputs/runs/NAME/. The published release (bundle-001) and any release or folder
#                    that run_training.sh did not start are refused.
#   --gpus LIST      GPUs, e.g. 0 or 0,1,2,3 (default: CUDA_VISIBLE_DEVICES, else GPU 0); the trainers of a stage
#                    run one per card, longest first
#   --folds LIST     folds of the 7 models of stage "models" (default 0-4); the ConvNeXt CTC model and the
#                    word-boundary models always train all five folds, since each fold's word boundaries come
#                    from models held out on it
#   --max-steps N    a bounded test: every trainer stops after N updates (N below every schedule's length); with
#                    it, the held-out decodes default to the first 4 rows of each fold, and the aligner reads the
#                    published ConvNeXt models (a few updates do not teach a model to find word boundaries)
#   --eval-limit N   decode only the first N held-out rows of each fold at the end of each trainer
#                    Either flag makes a smoke release: read only by bounded runs (run_inference.sh --limit N),
#                    never a submission. A release keeps the bounded settings of its first run.
#   --resume         continue a release that run_training.sh started (rerunning the same command does the same)
#   --force          redo the stages named by --only or --from (trainers start over; old run folders are kept
#                    under a new name)
#   --from STAGE     start at STAGE; --only STAGE runs just that stage (repeatable)
#   --workers N      CPU worker processes per step (default 8)
#
# Stages, in order:
#   1 data        competition files and line images    scripts/00_get_data.sh
#   2 bases       public base models                    scripts/01_get_weights.sh --training --bases-only
#   3 convnext    ConvNeXt CTC model, 5 folds           scripts/train/convnext_large.sh --fold K
#   4 align       aligner: word boundaries of the       scripts/train/align.sh --reader-dir
#                 training lines, from the new models     outputs/runs/{release}/train/convnext_large_f{fold}/endpoint
#   5 boundaries  word-span crops, word counters,       scripts/train/crops.sh, count_short.sh, count_tall.sh,
#                 boundary finders (5 folds)              gap_finder.sh --fold K
#   6 lm          character language models            scripts/train/lm_build.sh
#   7 cuts        word boundaries and views of the      scripts/train/release.sh --roles segmenter,convnext_large,
#                 held-out lines, for the nine-view       then scripts/02_cuts.sh and scripts/03_views.sh --rows oof
#                 models
#   8 models      Qwen3-VL, Qwen3.5 and LightOnOCR-2     scripts/train/<model>.sh --fold K
#                 (single strip and nine views) and Kraken, the folds of --folds
#   9 release     weights/releases/NAME/ and            scripts/train/release.sh
#                 artifacts/manifests/NAME.json
#
# Rerun the same command after any stop: finished stages are checked and skipped, and the trainers continue from
# their last checkpoint. Logs: outputs/runs/NAME/logs/<step>/ (this script: logs/run_training/, with progress.jsonl
# and heartbeat.json). Ctrl-C or SIGTERM stops every running trainer after it has written a checkpoint.
#
#   bash run_training.sh --release my-run --gpus 0,1,2,3
#   bash run_training.sh --release my-run --gpus 0 --folds 0          # one fold of the 7 models first ...
#   bash run_training.sh --release my-run --gpus 0,1,2,3 --folds 1-4  # ... the other folds later, same release
#   bash run_training.sh --release my-test --gpus 0 --folds 0 --max-steps 3 --eval-limit 2   # a bounded test
#   bash run_inference.sh --release my-run --gpus 0,1,2,3
set -euo pipefail
for a in "$@"; do
  if [[ "$a" == "-h" || "$a" == "--help" ]]; then
    sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'
    exit 0
  fi
done
source "$(dirname "${BASH_SOURCE[0]}")/scripts/common.sh"

unset ROAD_RUN_DIR                      # training writes to outputs/runs/NAME/ only
STAGE_ARGS=()
ARGS=()
RELEASE_GIVEN=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --from|--only|--max-steps|--eval-limit)
      [[ $# -ge 2 ]] || { echo "error: $1 needs a value" >&2; exit 2; }
      STAGE_ARGS+=("$1" "$2"); shift 2 ;;
    --resume) STAGE_ARGS+=("$1"); shift ;;
    --release)
      [[ $# -ge 2 && -n "$2" ]] || { echo "error: --release needs a name" >&2; exit 2; }
      RELEASE_GIVEN=1; ARGS+=("$1" "$2"); shift 2 ;;
    --limit|--rows|--ids)
      echo "error: $1 does not apply to training (a bounded training run uses --max-steps N and --eval-limit N)" >&2
      exit 2 ;;
    *) ARGS+=("$1"); shift ;;
  esac
done
if [[ -z "$RELEASE_GIVEN" ]]; then
  echo "error: --release NAME is required: training writes a new release (see: bash run_training.sh --help)" >&2
  exit 2
fi
parse_args "${ARGS[@]}"
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
  echo "error: unknown flag(s): ${EXTRA_ARGS[*]} (see: bash run_training.sh --help)" >&2
  exit 2
fi
if [[ -z "$GPUS" ]]; then
  echo "error: training needs a GPU: pass --gpus, e.g. --gpus 0" >&2
  exit 2
fi
flags=(--release "$RELEASE" --gpus "$GPUS" --folds "$FOLDS" --workers "$WORKERS")
[[ -n "$FORCE" ]] && flags+=("$FORCE")
flags+=("${STAGE_ARGS[@]+"${STAGE_ARGS[@]}"}")

# Refuse a release this script may not write before anything is created; claim a new name.
CUDA_VISIBLE_DEVICES="" "$(stack_python core)" -m scripts.train.stages --claim "${flags[@]}"
run_logged run_training core scripts.train.stages "${flags[@]}"
