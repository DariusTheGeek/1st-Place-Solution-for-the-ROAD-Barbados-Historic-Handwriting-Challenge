"""Conservative word-span rewrite of the consensus text.

Starting from the consensus, repeatedly try single local edits that some readers support (a
word or short word span replaced, inserted or deleted, as seen in a reader text). An edit is
eligible when its supporting readers hold at least `min_support` of the vote mass and come from
at least `min_groups` reader groups, and it stays within `max_word_edits` word edits of the
consensus. Each step accepts the eligible edit that most lowers the expected competition loss
against the weighted reader texts plus `penalty` per word edit; at most `steps` steps.
"""
from collections import defaultdict
from functools import lru_cache
import math
import re

from rapidfuzz.distance import Levenshtein

MAX_SPAN_WORDS = 3     # longest word span one edit may touch
MAX_SPAN_CHARS = 8     # largest character change one edit may make


def patch_options(base, text):
    """Character-coordinate edits of `base` taken from `text`, with correct spacing around words."""
    bm = list(re.finditer(r'\S+', base))
    tm = list(re.finditer(r'\S+', text))
    bw = [m.group() for m in bm]
    tw = [m.group() for m in tm]
    out = []
    for tag, a, b, c, d in Levenshtein.opcodes(bw, tw):
        if tag == 'equal':
            continue
        if b - a > MAX_SPAN_WORDS or d - c > MAX_SPAN_WORDS:
            continue
        if tag == 'replace' and b - a == d - c and b - a > 1:
            for i, j in zip(range(a, b), range(c, d)):
                if bw[i] != tw[j]:
                    out.append((bm[i].start(), bm[i].end(), tw[j]))
        if a < b and c < d:
            out.append((bm[a].start(), bm[b - 1].end(), text[tm[c].start():tm[d - 1].end()]))
        elif a == b and c < d:
            piece = text[tm[c].start():tm[d - 1].end()]
            if a < len(bm):
                out.append((bm[a].start(), bm[a].start(), piece + ' '))
            else:
                out.append((len(base), len(base), ' ' + piece if base else piece))
        elif a < b:
            if b < len(bm):
                out.append((bm[a].start(), bm[b].start(), ''))
            elif a > 0:
                out.append((bm[a - 1].end(), bm[b - 1].end(), ''))
            else:
                out.append((0, len(base), ''))
    return list(dict.fromkeys(p for p in out if 0 < Levenshtein.distance(base[p[0]:p[1]], p[2]) <= MAX_SPAN_CHARS))


def apply_patches(base, patches):
    last = -1
    for start, end, piece in sorted(patches):
        if start < last:
            raise ValueError('overlapping edits')
        last = end
    for start, end, piece in sorted(patches, reverse=True):
        base = base[:start] + piece + base[end:]
    return base


def rewrite(base, texts, weights, groups, penalty, min_groups, risk, steps, max_word_edits,
            min_support, group_floor):
    """Return the rewritten text for one row."""
    inputs = [(t, w, g) for t, w, g in zip(texts, weights, groups) if t is not None and w > 0]
    total = math.fsum(w for _, w, _ in inputs)
    agg = defaultdict(float)
    for t, w, g in inputs:
        agg[t] += w / total
    source = list(agg)
    wordsource = [t.split() for t in source]
    ws = [agg[t] for t in source]
    cw = [w * math.sqrt(max(len(t), 1)) for w, t in zip(ws, source)]
    ww = [w * math.sqrt(max(len(t), 1)) for w, t in zip(ws, wordsource)]
    cw = [w / math.fsum(cw) for w in cw]
    ww = [w / math.fsum(ww) for w in ww]
    if risk not in ('plain', 'sqrt'):
        raise ValueError(risk)
    char_w, word_w = (ws, ws) if risk == 'plain' else (cw, ww)

    @lru_cache(maxsize=4096)
    def expected_loss(text):
        chars = math.fsum(w * Levenshtein.distance(text, t) for w, t in zip(char_w, source)) / 55
        words = math.fsum(w * Levenshtein.distance(text.split(), t) for w, t in zip(word_w, wordsource)) / 12
        return .5 * (chars + words)

    @lru_cache(maxsize=512)
    def neighbors(text):
        support = defaultdict(lambda: defaultdict(float))
        for t, w, g in inputs:
            for p in patch_options(text, t):
                support[p][g] += w / total
        choices = []
        for p, sp in support.items():
            if math.fsum(sp.values()) < min_support:
                continue
            s = apply_patches(text, [p])
            if not s.strip() or '\n' in s or '\r' in s:
                continue
            edits = Levenshtein.distance(base.split(), s.split())
            if edits > max_word_edits:
                continue
            choices.append((s, sum(v >= group_floor for v in sp.values()), edits))
        return choices

    def objective(s):
        return expected_loss(s) + penalty * Levenshtein.distance(base.split(), s.split())

    cur = base
    curval = objective(cur)
    for _ in range(steps):
        best, bestval = cur, curval
        for t, n, _ in neighbors(cur):
            if n < min_groups:
                continue
            val = objective(t)
            if val < bestval - 1e-12:
                best, bestval = t, val
        if best == cur:
            break
        cur, curval = best, bestval
    return cur
