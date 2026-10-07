#!/usr/bin/env bash
# Create pinned environments:  bash install/install.sh <stack> [<stack> ...] | all
#
# Each stack is described by three files:
#   install/stacks/<stack>.env          PYTHON_VERSION, optional UV_INDEX_ARGS, CHECK_IMPORTS
#   install/requirements-<stack>.txt    direct requirements with exact versions
#   install/locks/<stack>.lock          fully resolved, hashed lock (the only file installed)
# and optionally install/stacks/<stack>.post.sh for native builds.
# Installing never downloads model weights and never trains.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ $# -eq 0 ]]; then echo "usage: bash install/install.sh <stack>... | all" >&2; exit 2; fi
if ! command -v uv >/dev/null 2>&1; then
  echo "uv not found; installing it for this user"
  # On Ubuntu 24.04 and Debian 12 the system owns its Python (PEP 668): pip refuses even a --user install and
  # names --break-system-packages as the way to allow it.
  if out="$(python3 -m pip install --user "uv==0.12.5" 2>&1)"; then
    echo "$out"
  elif [[ "$out" == *--break-system-packages* ]]; then
    echo "the system owns this Python (PEP 668); installing uv for this user with --break-system-packages"
    python3 -m pip install --user --break-system-packages "uv==0.12.5"
  else
    echo "$out" >&2; exit 1
  fi
  export PATH="$HOME/.local/bin:$PATH"
fi
# uv's defaults (many parallel downloads, 30 s timeout) time out on a slow link; the caller's values win.
export UV_CONCURRENT_DOWNLOADS="${UV_CONCURRENT_DOWNLOADS:-4}" UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-300}"

stacks=("$@")
if [[ "${stacks[0]}" == "all" ]]; then
  stacks=()
  for f in install/stacks/*.env; do stacks+=("$(basename "$f" .env)"); done
fi

for stack in "${stacks[@]}"; do
  env_file="install/stacks/$stack.env"
  lock="install/locks/$stack.lock"
  [[ -f "$env_file" && -f "$lock" ]] || { echo "error: unknown or unlocked stack '$stack'" >&2; exit 2; }
  PYTHON_VERSION="" UV_INDEX_ARGS="" CHECK_IMPORTS=""
  # shellcheck disable=SC1090
  source "$env_file"
  venv=".venvs/$stack"
  echo "== $stack: Python $PYTHON_VERSION -> $venv"
  [[ -x "$venv/bin/python" ]] || uv venv --quiet --python "$PYTHON_VERSION" "$venv"
  # shellcheck disable=SC2086
  for try in 1 2 3; do
    uv pip sync --quiet --python "$venv/bin/python" --require-hashes $UV_INDEX_ARGS "$lock" && break
    [[ $try -lt 3 ]] || { echo "error: could not download the $stack packages after 3 tries" >&2; exit 1; }
    echo "download failed (try $try of 3); retrying in 15 s"; sleep 15
  done
  if [[ -f "install/stacks/$stack.post.sh" ]]; then bash "install/stacks/$stack.post.sh" "$venv"; fi
  "$venv/bin/python" install/check_env.py "$stack" $CHECK_IMPORTS
done
