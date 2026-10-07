# Character language models and fused CTC decoding

Two modules:

- `build.py` writes six character 6-gram language models (ARPA text) from `data/Train.csv`.
- `fusion.py` decodes CTC emissions with a prefix beam search fused with one of those models. The
  Kraken reader (step 17, `models/kraken/`) uses it to produce up to 25 alternatives per row.

## Language models (`build.py`)

| Model | Training lines | Decodes |
| --- | --- | --- |
| `char6_f0` … `char6_f4` | the 3,278–3,279 lines outside fold k | the held-out rows of fold k |
| `char6_all` | all 4,098 lines | test rows |

Characters are the units; a space becomes the token `▁`; order 6; interpolated modified
Kneser–Ney, estimated in pure Python. The six files ship in `artifacts/lm/`, where step 17 reads
them. Training rebuilds them with `bash scripts/train/lm_build.sh --release <release>`, which writes
`outputs/runs/<release>/lm/char6_*.arpa` and the stamp `models.json`. Every file must match the
SHA-256 listed in `configs/kenlm.yaml`, so the rebuild reproduces the shipped files byte for byte.

## Fused decoding (`fusion.py`)

Each hypothesis is a collapsed CTC label sequence. Its score, in natural-log units, is

```text
score = log P_ctc(prefix | frames)                                (blank and non-blank path sums)
      + alpha * ln(10) * sum_i log10 P_lm(char_i | previous chars)  (one term per character)
      + beta * number of characters                                 (length bonus)
      + alpha * ln(10) * log10 P_lm(</s> | all chars)               (added once, after the last frame)
```

Per frame, the `frame_topk` classes with the highest log-probability are expanded if they exceed
`prune`; the blank is added when it passes `prune` without being among them. After each frame the
`beam` prefixes with the best score survive. Classes without a character are never emitted. The
`nbest` best hypotheses are returned, best first. A row whose beam empties (no class passes `prune`
in some frame) has no hypothesis; the reader writes it as `"nbest": []` and lists it as a
no-answer row. An empty string, by contrast, is a valid hypothesis.

Settings used by the Kraken reader (`configs/recipes/kraken_medium.yaml`):

| Setting | Value |
| --- | --- |
| `beam` | 64 |
| `frame_topk` | 6 |
| `prune` | -11.0 |
| `alpha` (LM weight) | 0.8 |
| `beta` (length bonus) | 2.0 |
| `nbest` | 25 |
| language model | `char6_all` for test rows, `char6_f<k>` for the held-out rows of fold k |

With `alpha = 0` no language model is loaded and no length bonus is added (plain CTC prefix beam).

### Numerical behaviour

- Arithmetic is float64 Python; emissions are converted with `astype(numpy.float64)`.
- The per-frame candidates come from `numpy.argpartition`. Their order only matters for exactly
  equal scores, which keep their insertion order (Python's stable sort). If the k-th largest
  log-probability of a frame is tied with the next one, the chosen set follows numpy's selection
  algorithm; the pinned numpy is 2.4.6.
- A prefix the frames cannot produce (for example a repeated character with no blank frame left
  to separate the two) can stay in the beam with a score near -1e30; it always ranks last.
- Scores are written as Python floats (shortest exact representation in JSON).

### Query engine

The `kenlm` Python module, version 0.3.0, compiled from its PyPI source release with
`KENLM_MAX_ORDER=12` by `install/stacks/kraken.post.sh` (the kraken environment). It reads the ARPA
files directly; no KenLM command-line tools are needed.

### Checks

```bash
.venvs/kraken/bin/python -m pytest tests/test_fusion.py -q
```

- without a language model, the returned scores equal exact CTC likelihoods from exhaustive path
  enumeration;
- with a language model and no pruning, every score equals the formula above, computed
  independently from the ARPA tables;
- fixed expected top-25 lists (texts and scores, compared exactly) on a small deterministic fixture
  covering beam limits, frame top-k, pruning, characters outside the LM vocabulary, a class without
  a character and an emptied beam.
