"""CTC prefix beam search fused with a character n-gram language model (KenLM).

Every hypothesis (a collapsed label sequence) carries a fused score in natural-log units:

    score = log P_ctc(prefix | frames)                              summed over blank/non-blank paths
          + alpha * ln(10) * sum_i log10 P_lm(char_i | history)     one term per emitted character
          + beta * len(prefix)                                       length bonus, one per character
          + alpha * ln(10) * log10 P_lm(</s> | history)             added once, after the last frame

Spaces are queried as the token `▁`. Per frame, only the `topk` highest classes whose
log-probability exceeds `prune` are expanded (the blank is added when it passes `prune` but is not
among them); the `beam` best prefixes by fused score survive each frame. Classes missing from
`index_to_char` are never emitted. Results are sorted best first; equal scores keep their
insertion order (Python's stable sort), so the order of the per-frame candidates from
`numpy.argpartition` only matters for exactly tied scores.

Only the KenLM query module is needed (no KenLM tools). `CharLM` imports it lazily, so `decode`
without a language model runs on numpy alone.
"""
import math

import numpy as np

NEG = -1e30
SPACE_TOKEN = '▁'


def _logsumexp2(a, b):
    if a < b:
        a, b = b, a
    if b <= NEG / 2:
        return a
    return a + math.log1p(math.exp(b - a))


class CharLM:
    """Character language model in an ARPA (or KenLM binary) file, scored with KenLM."""

    def __init__(self, path, alpha, beta, space_token=SPACE_TOKEN):
        import kenlm
        self._kenlm = kenlm
        self.m = kenlm.Model(str(path))
        self.alpha = alpha
        self.beta = beta
        self.space_token = space_token
        self.ln10 = math.log(10)

    def start(self):
        s = self._kenlm.State()
        self.m.BeginSentenceWrite(s)
        return s

    def step(self, state, ch):
        """Returns (new state, fused log-probability increment in nats) for one character."""
        out = self._kenlm.State()
        lp = self.m.BaseScore(state, self.space_token if ch == ' ' else ch, out) * self.ln10
        return out, self.alpha * lp + self.beta

    def final(self, state):
        out = self._kenlm.State()
        return self.alpha * self.m.BaseScore(state, '</s>', out) * self.ln10


def decode(log_probs, index_to_char, lm, beam, prune, topk):
    """CTC prefix beam search with optional language-model fusion.

    log_probs: (T, C) array of per-frame log-probabilities, class 0 = CTC blank (float64 is used
    as given; pass `emissions.astype(np.float64)`).
    index_to_char: {class index: character}.
    lm: a CharLM, or None for plain CTC prefix beam search.
    Returns [(fused score, text), ...] for every surviving prefix, best first.
    """
    T, C = log_probs.shape
    start = lm.start() if lm else None
    # prefix -> [log p ending in blank, log p ending in non-blank, lm state, lm score so far]
    beams = {(): [0.0, NEG, start, 0.0]}
    for t in range(T):
        row = log_probs[t]
        cand = np.argpartition(row, -topk)[-topk:]
        cand = [int(c) for c in cand if row[c] > prune]
        if 0 not in cand and row[0] > prune:
            cand.append(0)
        nxt = {}

        def touch(pref, st, lms):
            e = nxt.get(pref)
            if e is None:
                e = nxt[pref] = [NEG, NEG, st, lms]
            return e

        for pref, (pb, pnb, st, lms) in beams.items():
            total = _logsumexp2(pb, pnb)
            last = pref[-1] if pref else None
            for c in cand:
                p = float(row[c])
                if c == 0:
                    e = touch(pref, st, lms)
                    e[0] = _logsumexp2(e[0], total + p)
                    continue
                ch = index_to_char.get(c)
                if ch is None:
                    continue
                if c == last:
                    e = touch(pref, st, lms)
                    e[1] = _logsumexp2(e[1], pnb + p)          # repeated label collapses
                    new = pref + (c,)
                    if lm:
                        ns, inc = lm.step(st, ch)
                    else:
                        ns, inc = None, 0.0
                    e2 = touch(new, ns, lms + inc)
                    e2[1] = _logsumexp2(e2[1], pb + p)          # repeat separated by a blank
                else:
                    new = pref + (c,)
                    if lm:
                        ns, inc = lm.step(st, ch)
                    else:
                        ns, inc = None, 0.0
                    e2 = touch(new, ns, lms + inc)
                    e2[1] = _logsumexp2(e2[1], total + p)
        scored = sorted(nxt.items(), key=lambda kv: -(_logsumexp2(kv[1][0], kv[1][1]) + kv[1][3]))
        beams = dict(scored[:beam])
    out = []
    for pref, (pb, pnb, st, lms) in beams.items():
        fin = lm.final(st) if lm else 0.0
        out.append((_logsumexp2(pb, pnb) + lms + fin, ''.join(index_to_char[c] for c in pref)))
    out.sort(key=lambda x: -x[0])
    return out


def nbest(log_probs, index_to_char, lm, settings):
    """Top `settings['nbest']` alternatives as [{'text': ..., 'score': ...}], best first.

    settings: beam, prune, frame_topk, nbest (see configs/recipes/kraken_medium.yaml).
    """
    out = decode(np.asarray(log_probs).astype(np.float64), index_to_char, lm,
                 beam=settings['beam'], prune=settings['prune'], topk=settings['frame_topk'])
    return [dict(text=text, score=float(score)) for score, text in out[:settings['nbest']]]


# Worker-process helpers: one language model per process, loaded once by the pool initializer.
_WORKER = {}


def init_worker(lm_path, alpha, beta, index_to_char, settings, space_token=SPACE_TOKEN):
    _WORKER['lm'] = CharLM(lm_path, alpha, beta, space_token) if alpha > 0 else None
    _WORKER['i2c'] = index_to_char
    _WORKER['settings'] = settings


def worker_nbest(item):
    """item = (row ID, (T, C) float32 emissions) -> (row ID, n-best list)."""
    row_id, log_probs = item
    return row_id, nbest(log_probs, _WORKER['i2c'], _WORKER['lm'], _WORKER['settings'])
