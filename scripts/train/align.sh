#!/usr/bin/env bash
# Word boundaries of labelled rows by exact-reference forced alignment through the out-of-fold
# ConvNeXt-large readers (stack "seg").
#
#   bash scripts/train/align.sh --release <name> --gpus 0 [--folds 0-4] [--limit N] [--reader-dir PATTERN] [--force]
#
# Writes outputs/runs/<release>/align/oof.jsonl + oof.json (cut-file format). The readers default to
# weights/releases/<release>/convnext_large/f{fold}; --reader-dir takes another pattern with {fold}, for
# example 'outputs/runs/<name>/train/convnext_large_f{fold}/endpoint'. Each fold's reader must be shown to be
# held out on that fold (by the release manifest, or the endpoint's training.json); others are refused.
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
parse_args "$@"
mapfile -t flags < <(common_flags)
run_logged train_align seg models.segmenter.align "${flags[@]}" "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"
