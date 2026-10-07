#!/usr/bin/env bash
# Install the six pinned environments into .venvs/ from hash-locked files. Never downloads weights or trains.
#
#   bash install.sh          # all six: core, seg, kraken, qwen3vl, qwen35, lighton
#   bash install.sh core     # only the ones named
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
[[ $# -gt 0 ]] || set -- all
exec bash install/install.sh "$@"
