#!/usr/bin/env bash
# Whole inference pipeline: images -> weights -> word boundaries -> views -> 8 models x 5 folds ->
# weighted vote -> check. It loads finished models and never trains.
#
#   bash run_inference.sh                                 # test rows -> outputs/submission/final_submission.csv
#   bash run_inference.sh --quick                         # CPU: the answer from the shipped predictions
#   bash run_inference.sh --limit 20                      # spot check: 20 test rows, compared with the shipped ones
#   bash run_inference.sh --rows all                      # also every fold's held-out rows (scored by the check)
#   bash run_inference.sh --gpus 0,1 --from 10_qwen3vl_strip
#   bash run_inference.sh --only 20_ensemble
#
# Flags: --release --gpus --folds --rows --limit --workers --force (see scripts/common.sh),
# --strict-reference (require the complete submission to match the frozen reference),
# --no-reference (check outputs without the shipped reference predictions in outputs/reference/),
# --from STEP (start at STEP), --only STEP (run just STEP; repeatable), --quick (steps 20-21 on the
# predictions shipped in outputs/reference/, checked byte for byte, then the answer). Every step skips work
# whose outputs already verify, so an interrupted run resumes where it stopped.
source "$(dirname "${BASH_SOURCE[0]}")/scripts/common.sh"

FROM=""
ONLY=()
QUICK=""
STRICT=""
NO_REFERENCE=""
ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --from) FROM="$2"; shift 2 ;;
    --only) ONLY+=("$2"); shift 2 ;;
    --quick) QUICK=1; shift ;;
    --strict-reference) STRICT=1; shift ;;
    --no-reference) NO_REFERENCE=1; shift ;;
    *) ARGS+=("$1"); shift ;;
  esac
done
parse_args "${ARGS[@]+"${ARGS[@]}"}"
if [[ -n "$IDS" ]]; then
  echo "error: --ids applies to a single reader step (for example scripts/13_qwen35_nine.sh --ids FILE), not to the pipeline" >&2
  exit 2
fi

if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
  echo "error: unknown flag(s): ${EXTRA_ARGS[*]}" >&2
  exit 2
fi

FINAL="outputs/submission/final_submission.csv"
if [[ -n "$NO_REFERENCE" && -n "$QUICK$STRICT" ]]; then
  echo 'error: --no-reference cannot be combined with --quick or --strict-reference' >&2
  exit 2
fi
if [[ -n "$QUICK$STRICT" && ! -f outputs/reference/MANIFEST.sha256 ]]; then
  echo 'error: this option needs the shipped reference predictions in outputs/reference/; without them, use --no-reference' >&2
  exit 2
fi

if [[ -n "$QUICK" ]]; then
  if [[ -n "$LIMIT$FROM" || ${#ONLY[@]} -gt 0 ]]; then
    echo "error: --quick runs steps 20-21 on the shipped predictions; it takes no --limit, --from or --only" >&2
    exit 2
  fi
  for a in "${ARGS[@]+"${ARGS[@]}"}"; do
    if [[ "$a" == "--release" ]]; then
      echo 'error: --quick replays the frozen reference and cannot select --release' >&2
      exit 2
    fi
  done
  # The vote over the shipped predictions of the 8 models x 5 folds (test and held-out rows), CPU only. Step 21
  # must find the answer, the held-out answers and the held-out scores byte-identical to outputs/reference/;
  # only then is the answer copied to its final place.
  rm -f "$FINAL"
  bash scripts/20_ensemble.sh --replay-reference --rows all --workers "$WORKERS"
  mkdir -p "$(dirname "$FINAL")"
  cp outputs/runs/replay-reference/submission.csv "$FINAL.tmp"
  mv -f "$FINAL.tmp" "$FINAL"
  echo "answer: $FINAL (from the shipped predictions, checked byte for byte)"
  exit 0
fi

if [[ -n "$STRICT" && ( -n "$LIMIT" || "$ROWS" == "oof" ) ]]; then
  echo 'error: --strict-reference requires a complete test run' >&2
  exit 2
fi

STEPS=(00_get_data 01_get_weights 02_cuts 03_views
       10_qwen3vl_strip 11_qwen3vl_nine 12_qwen35_strip 13_qwen35_nine
       14_lighton_strip 15_lighton_nine 16_convnext 17_kraken
       20_ensemble 21_check)

known() { local s; for s in "${STEPS[@]}"; do [[ "$s" == "$1" ]] && return 0; done; return 1; }
[[ -z "$FROM" ]] || known "$FROM" || { echo "error: unknown step '$FROM'" >&2; exit 2; }
for s in "${ONLY[@]+"${ONLY[@]}"}"; do known "$s" || { echo "error: unknown step '$s'" >&2; exit 2; }; done

# Does this run include step $1 (all steps, those from --from on, or only those named by --only)?
selected() {
  local s on=""
  if [[ ${#ONLY[@]} -gt 0 ]]; then
    for s in "${ONLY[@]}"; do [[ "$s" == "$1" ]] && return 0; done
    return 1
  fi
  [[ -z "$FROM" ]] && return 0
  for s in "${STEPS[@]}"; do
    [[ "$s" == "$FROM" ]] && on=1
    [[ -n "$on" && "$s" == "$1" ]] && return 0
  done
  return 1
}

if [[ -n "$STRICT" ]] && ! selected 21_check; then
  echo 'error: --strict-reference requires step 21_check' >&2
  exit 2
fi

if [[ -n "$LIMIT" ]]; then
  # A bounded run is a spot check: its own folder, never a submission.
  export ROAD_RUN_DIR="$ROAD_ROOT/outputs/runs/${RELEASE}-limit${LIMIT}"
  echo "bounded run: outputs go to ${ROAD_RUN_DIR#$ROAD_ROOT/} (not a submission)"
elif [[ "$ROWS" != "oof" ]] && selected 20_ensemble; then
  # Step 20 writes this run's answer; an answer left by an earlier run must never pass for it.
  rm -f "$FINAL"
fi

flags=(--release "$RELEASE" --folds "$FOLDS" --rows "$ROWS" --workers "$WORKERS" --gpus "$GPUS")
[[ -n "$LIMIT" ]] && flags+=(--limit "$LIMIT")
[[ -n "$FORCE" ]] && flags+=("$FORCE")

# Each step runs as a child of this script, so that a stop request sent to the pipeline (SIGTERM or Ctrl-C)
# is passed on to the running step, which stops cleanly.
run_step() {
  set +e
  "$@" &
  local pid=$! status
  trap 'kill -TERM "$pid" 2>/dev/null' TERM INT
  wait "$pid"
  status=$?
  while kill -0 "$pid" 2>/dev/null; do wait "$pid"; status=$?; done
  trap - TERM INT
  set -e
  return "$status"
}

T0=$SECONDS
for step in "${STEPS[@]}"; do
  selected "$step" || continue
  echo "=== $step ($(date '+%H:%M:%S'), $((SECONDS - T0)) s elapsed)"
  case "$step" in
    00_get_data) run_step bash scripts/00_get_data.sh --release "$RELEASE" ${FORCE:+--force} ;;
    01_get_weights) run_step bash scripts/01_get_weights.sh --release "$RELEASE" ;;
    21_check) run_step bash scripts/21_check.sh --release "$RELEASE" ${STRICT:+--strict-reference} ${NO_REFERENCE:+--no-reference} ;;
    *) run_step bash "scripts/$step.sh" "${flags[@]}" ;;
  esac
done
echo "=== pipeline finished in $((SECONDS - T0)) s"
