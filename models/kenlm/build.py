"""Character 6-gram language models: interpolated modified Kneser-Ney, written as ARPA for KenLM.

    python -m models.kenlm.build --release <name>      # scripts/train/lm_build.sh

Builds `char6_f0` ... `char6_f4` (each from the training lines outside that fold, for decoding
the fold's held-out rows) and `char6_all` (all 4,098 training lines, for decoding test rows)
from data/Train.csv only. Lines are fed grouped by fold (0 to 4) and in Train.csv order within
a fold; spaces become the token `▁`. The estimate is pure Python, so no KenLM build tools are
needed; KenLM only reads the result. Every output is checked against configs/kenlm.yaml, so this
training step reproduces, byte for byte, the six files shipped in artifacts/lm/ that step 17 reads.
"""
from collections import defaultdict
import math
import sys

import yaml

from common import data, paths
from common.cli import step_parser
from common.io import atomic_write_text, read_json, sha256, write_json
from common.progress import StepLog, now

BOS, EOS, UNK = '<s>', '</s>', '<unk>'
NEG99 = -99.0


def _discounts(counts_of_counts, order, fallback=(0.5, 1.0, 1.5)):
    """Chen and Goodman modified Kneser-Ney discounts.

    Degenerate count-of-counts make the closed form non-positive or >= i, which would put zero (or
    negative) mass on the backoff; KenLM's own fallback discounts are used in that case instead of
    clamping, because a clamped 0 silently breaks normalisation.
    """
    t1, t2, t3, t4 = (counts_of_counts.get(k, 0) for k in (1, 2, 3, 4))
    if t1 <= 0 or t2 <= 0:
        return fallback
    y = t1 / (t1 + 2 * t2)
    try:
        d = (1 - 2 * y * t2 / t1, 2 - 3 * y * t3 / t2, 3 - 4 * y * t4 / t3)
    except ZeroDivisionError:
        return fallback
    if any(not (0.0 < d[i] < i + 1) for i in range(3)):
        return fallback
    return d


def estimate(sentences, order):
    """sentences: iterable of token lists. Returns ARPA text (log10 probabilities)."""
    raw = [defaultdict(int) for _ in range(order + 1)]  # raw[n][tuple] for n = 1..order
    for toks in sentences:
        seq = [BOS] + list(toks) + [EOS]
        length = len(seq)
        for n in range(1, order + 1):
            for i in range(0, length - n + 1):
                g = tuple(seq[i:i + n])
                if EOS in g[:-1]:
                    continue
                raw[n][g] += 1
    # Adjusted counts: lower orders use continuation counts, except n-grams that begin with BOS.
    adj = [None] * (order + 1)
    adj[order] = dict(raw[order])
    for n in range(order - 1, 0, -1):
        cont = defaultdict(int)
        for g in raw[n + 1]:
            cont[g[1:]] += 1
        a = {}
        for g in raw[n]:
            a[g] = raw[n][g] if g[0] == BOS else cont.get(g, 0)
        adj[n] = a

    vocab = sorted({g[0] for g in raw[1]} | {UNK})
    types = [w for w in vocab if w != BOS]
    v = len(types)

    discounts = {}
    for n in range(1, order + 1):
        coc = defaultdict(int)
        for c in adj[n].values():
            if c > 0:
                coc[min(c, 4)] += 1
        discounts[n] = _discounts(coc, n)

    def disc(n, c):
        d1, d2, d3 = discounts[n]
        return d1 if c == 1 else d2 if c == 2 else d3

    denom = [None] * (order + 1)
    gamma = [None] * (order + 1)
    for n in range(1, order + 1):
        den = defaultdict(int)
        n123 = defaultdict(lambda: [0, 0, 0])
        for g, c in adj[n].items():
            if c <= 0 or (n == 1 and g[0] == BOS):
                continue  # <s> is never predicted, so it is outside the unigram distribution
            ctx = g[:-1]
            den[ctx] += c
            n123[ctx][min(c, 3) - 1] += 1
        denom[n] = den
        gm = {}
        for ctx, d in den.items():
            n1, n2, n3 = n123[ctx]
            d1, d2, d3 = discounts[n]
            gm[ctx] = (d1 * n1 + d2 * n2 + d3 * n3) / d
        gamma[n] = gm

    prob = [None] * (order + 1)
    den0 = denom[1][()]
    g0 = gamma[1][()]
    p1 = {}
    for g, c in adj[1].items():
        w = g[0]
        if w == BOS:
            continue
        p1[w] = (c - disc(1, c)) / den0 + g0 / v
    p1[UNK] = g0 / v
    prob[1] = p1

    def lower_prob(g):
        n = len(g)
        if n == 1:
            return prob[1].get(g[0], prob[1][UNK])
        return prob[n][g]

    for n in range(2, order + 1):
        pn = {}
        for g, c in adj[n].items():
            if c <= 0 or (n == 1 and g[0] == BOS):
                continue
            ctx = g[:-1]
            pn[g] = (c - disc(n, c)) / denom[n][ctx] + gamma[n][ctx] * lower_prob(g[1:])
        prob[n] = pn

    lines = ['', '\\data\\']
    present = []
    for n in range(1, order + 1):
        keys = [g for g in prob[n]] if n > 1 else [(w,) for w in sorted(prob[1])] + [(BOS,)]
        present.append(keys)
        lines.append(f'ngram {n}={len(keys)}')
    for n in range(1, order + 1):
        lines.append('')
        lines.append(f'\\{n}-grams:')
        for g in present[n - 1]:
            if n == 1 and g[0] == BOS:
                p = NEG99
            else:
                p = math.log10(prob[n][g] if n > 1 else prob[1][g[0]])
            row = f'{p:.7f}\t' + ' '.join(g)
            if n < order:
                bo = gamma[n + 1].get(g)
                if bo is not None:
                    row += f'\t{math.log10(bo):.7f}' if bo > 0 else f'\t{NEG99:.7f}'
            lines.append(row)
    lines += ['', '\\end\\', '']
    return '\n'.join(lines)


def tokens(text, space):
    return [space if c == ' ' else c for c in text]


def training_lines(held_out):
    """Reference lines grouped by fold (0..4), Train.csv order within a fold; one fold left out if given."""
    folds = data.folds()
    rows = data.train_rows()
    return [t for f in data.FOLDS if f != held_out for k, t in rows if folds[k] == f]


def main():
    p = step_parser(__doc__)
    args = p.parse_args()
    cfg = yaml.safe_load((paths.CONFIGS / 'kenlm.yaml').read_text())
    out = paths.run_dir(args.release) / 'lm'
    with StepLog(args.release, 'lm_build', packages=('PyYAML',)) as log:
        log.begin('build', len(cfg['models']))
        stamp = dict(order=cfg['order'], unit=cfg['unit'], space_token=cfg['space_token'], models={}, created=now())
        for name, spec in cfg['models'].items():
            path = out / f'{name}.arpa'
            if path.exists() and sha256(path) == spec['sha256'] and not args.force:
                log.advance()
                stamp['models'][name] = dict(sha256=spec['sha256'], reused=True)
                continue
            lines = training_lines(spec['held_out_fold'])
            if len(lines) != spec['lines']:
                raise ValueError(f'{name}: {len(lines)} training lines, expected {spec["lines"]}')
            atomic_write_text(path, estimate([tokens(t, cfg['space_token']) for t in lines], cfg['order']))
            digest = sha256(path)
            if digest != spec['sha256']:
                raise ValueError(f'{name}: SHA-256 {digest} differs from configs/kenlm.yaml {spec["sha256"]}')
            stamp['models'][name] = dict(sha256=digest, lines=len(lines), characters=sum(map(len, lines)))
            log.output(path, digest)
            log.advance()
        previous = read_json(out / 'models.json') if (out / 'models.json').exists() else {}
        unchanged = all(m.get('reused') for m in stamp['models'].values()) and \
            all(previous.get(k) == stamp[k] for k in ('order', 'unit', 'space_token')) and \
            {n: m.get('sha256') for n, m in previous.get('models', {}).items()} == \
            {n: m['sha256'] for n, m in stamp['models'].items()}
        if not unchanged:   # an unchanged, verified set keeps its stamp as it is
            write_json(out / 'models.json', stamp)
    print(f'language models verified: {", ".join(cfg["models"])}', flush=True)


if __name__ == '__main__':
    sys.exit(main())
