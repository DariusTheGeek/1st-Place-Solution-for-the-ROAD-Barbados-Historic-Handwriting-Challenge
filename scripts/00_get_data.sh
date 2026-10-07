#!/usr/bin/env bash
# Step 00: acquire competition data using configs/data.yaml; verify every image by content.
# Requires the core environment and curl. No model is loaded.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
parse_args "$@"
no_ids
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
  echo "error: unknown flag(s): ${EXTRA_ARGS[*]}" >&2
  exit 2
fi
run_logged 00_get_data core common.fetch_data ${FORCE:+--force}
