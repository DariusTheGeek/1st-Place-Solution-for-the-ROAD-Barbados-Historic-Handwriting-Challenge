# Shared flags and helpers for every step script. Source it; do not run it.
#
#   --release NAME   weight release and output folder (default from configs/pipeline.yaml)
#   --gpus LIST      physical GPU indices, e.g. 0 or 0,1 (default: CUDA_VISIBLE_DEVICES if set, else GPU 0 when
#                    one is present, else none = CPU)
#   --folds LIST     folds to run, e.g. 0-4 or 0,2 (default 0-4)
#   --rows SET       test | oof | all (default test)
#   --limit N        only the first N rows of each part (smoke runs in outputs/runs/<release>-limit<N>/;
#                    never a submission)
#   --workers N      CPU worker processes (default 8)
#   --force          redo work even when its outputs already verify
#   --ids FILE       vision-language reader steps only: read only these row IDs (a partial output, never a
#                    submission input); the other steps refuse it
set -euo pipefail

ROAD_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROAD_ROOT"

RELEASE=""
GPUS=""
GPUS_GIVEN=""
FOLDS="0-4"
ROWS="test"
LIMIT=""
WORKERS="8"
FORCE=""
IDS=""
EXTRA_ARGS=()

parse_args() {
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --release) RELEASE="$2"; shift 2 ;;
      --gpus) GPUS="$2"; GPUS_GIVEN=1; shift 2 ;;
      --folds) FOLDS="$2"; shift 2 ;;
      --rows) ROWS="$2"; shift 2 ;;
      --limit) LIMIT="$2"; shift 2 ;;
      --workers) WORKERS="$2"; shift 2 ;;
      --force) FORCE="--force"; shift ;;
      --ids) IDS="$2"; shift 2 ;;
      *) EXTRA_ARGS+=("$1"); shift ;;
    esac
  done
  if [[ -z "$RELEASE" ]]; then
    RELEASE="$(sed -n 's/^release:[[:space:]]*\([A-Za-z0-9._-]*\).*/\1/p' configs/pipeline.yaml | head -1)"
  fi
  case "$ROWS" in test|oof|all) ;; *) echo "error: --rows must be test, oof or all" >&2; exit 2 ;; esac
  if [[ -n "$LIMIT" && ! "$LIMIT" =~ ^[1-9][0-9]*$ ]]; then echo "error: --limit must be a positive number" >&2; exit 2; fi
  if [[ -n "$LIMIT" && -z "${ROAD_RUN_DIR:-}" ]]; then
    # A bounded run is a smoke test: its own folder, so it can never replace complete outputs.
    export ROAD_RUN_DIR="$ROAD_ROOT/outputs/runs/${RELEASE}-limit${LIMIT}"
  fi
  if [[ -z "$GPUS_GIVEN" ]]; then
    if [[ -n "${CUDA_VISIBLE_DEVICES+set}" ]]; then
      GPUS="$CUDA_VISIBLE_DEVICES"            # the caller's choice, even an empty one (CPU only)
    elif command -v nvidia-smi >/dev/null 2>&1 && [[ "$(nvidia-smi -L 2>/dev/null || true)" == *"GPU "* ]]; then
      GPUS="0"
    fi
  fi
  export CUDA_DEVICE_ORDER=PCI_BUS_ID   # --gpus N means nvidia-smi's GPU N
  export CUDA_VISIBLE_DEVICES="$GPUS"
  export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
  export PYTHONPATH="$ROAD_ROOT${PYTHONPATH:+:$PYTHONPATH}"
  export PYTHONHASHSEED=0
}

# Steps that read every row refuse --ids instead of ignoring it.
no_ids() {
  if [[ -n "$IDS" ]]; then echo "error: --ids is not supported by this step (only by the reader steps 10-15)" >&2; exit 2; fi
}

# The Python of one installed stack (install/install.sh <stack>).
stack_python() {
  local py="$ROAD_ROOT/.venvs/$1/bin/python"
  if [[ ! -x "$py" ]]; then
    echo "error: environment '$1' is missing; run: bash install/install.sh $1" >&2
    exit 3
  fi
  echo "$py"
}

# Run a module of one stack with an append-only attempt log:
#   run_logged STEP STACK python-module [args...]
run_logged() {
  local step="$1" stack="$2"; shift 2
  local dir="${ROAD_RUN_DIR:-$ROAD_ROOT/outputs/runs/$RELEASE}/logs/$step"
  mkdir -p "$dir"
  local n=1
  while [[ -e "$dir/attempt-$(printf '%03d' "$n").log" ]]; do n=$((n + 1)); done
  export STEP_LOG_DIR="$dir" STEP_ATTEMPT="$n"
  local log="$dir/attempt-$(printf '%03d' "$n").log"
  local py; py="$(stack_python "$stack")"
  echo "step $step · release $RELEASE · attempt $n · log: tail -f $log"
  set +e
  # The step runs in its own process group (setsid), so that a stop request sent to this script (SIGTERM, or
  # Ctrl-C in the terminal) reaches the step and any process it started exactly once, as SIGTERM: the step
  # then stops cleanly (a trainer writes its checkpoint first) and its run.json records the interruption.
  # The log writer ignores stop requests, so it keeps writing until the step has finished.
  local fifo; fifo="$(mktemp -u "${TMPDIR:-/tmp}/road-step.XXXXXX")"
  mkfifo "$fifo"
  ( trap '' INT TERM; exec tee -a "$log" < "$fifo" ) &
  local writer=$!
  setsid "$py" -u -m "$@" > "$fifo" 2>&1 &
  local pid=$! status
  trap 'kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null' TERM INT
  wait "$pid"
  status=$?
  while kill -0 "$pid" 2>/dev/null; do wait "$pid"; status=$?; done
  trap - TERM INT
  wait "$writer"
  rm -f "$fifo"
  set -e
  if [[ $status -ne 0 ]]; then echo "step $step failed (exit $status); see $log" >&2; fi
  return "$status"
}

common_flags() {
  local out=(--release "$RELEASE" --folds "$FOLDS" --rows "$ROWS" --workers "$WORKERS")
  [[ -n "$LIMIT" ]] && out+=(--limit "$LIMIT")
  [[ -n "$FORCE" ]] && out+=("$FORCE")
  [[ -n "$IDS" ]] && out+=(--ids "$IDS")
  printf '%s\n' "${out[@]}"
}
