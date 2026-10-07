"""Weighted character-level consensus over reader outputs ("multi-anchor" vote).

Each reader text carries a weight. Candidates are character votes anchored on the weighted medoid
first, then on every distinct reader text; the candidate with the lowest weighted competition-style
distance to all reader texts wins (ties: earliest candidate). Reader order therefore matters
for exact ties and is fixed by configs/ensemble.yaml.
"""
from collections import defaultdict
from functools import lru_cache
import math

from rapidfuzz.distance import Levenshtein


@lru_cache(maxsize=200000)
def distance(a, b):
    """Symmetric surrogate of the competition loss: character edits / 55 and word edits / 12."""
    return 0.5 * (Levenshtein.distance(a, b) / 55 + Levenshtein.distance(a.split(), b.split()) / 12)


def medoid(texts, weights):
    assert len(texts) == len(weights) and texts and sum(weights) > 0
    # Duplicate texts keep their summed vote mass; ties go to the earliest text.
    choices = list(dict.fromkeys(texts))
    return min(choices, key=lambda s: (round(sum(w * distance(s, t) for t, w in zip(texts, weights)), 14),
                                       choices.index(s)))


def align(anchor, candidate):
    """Map candidate tokens onto anchor positions: one slot per anchor token, gaps between them."""
    slots = [None] * len(anchor)
    gaps = [() for _ in range(len(anchor) + 1)]
    for tag, a, b, c, d in Levenshtein.opcodes(anchor, candidate):
        if tag == 'equal':
            slots[a:b] = candidate[c:d]
        elif tag == 'replace':
            paired = min(b - a, d - c)
            slots[a:a + paired] = candidate[c:c + paired]
            if d - c > paired:
                gaps[a + paired] = tuple(candidate[c + paired:d])
        elif tag == 'insert':
            gaps[a] = tuple(candidate[c:d])
        elif tag != 'delete':
            raise ValueError(tag)
    return slots, gaps


def weighted_choice(values, weights, default):
    counts = defaultdict(float)
    for value, weight in zip(values, weights):
        counts[value] += weight
    best = max(counts.values())
    if counts.get(default, -1) >= best - 1e-12:
        return default
    return next(v for v in values if counts[v] >= best - 1e-12)


def char_vote(texts, weights, anchor):
    """Character vote aligned on one anchor text."""
    tokens = list(anchor)
    aligned = [align(tokens, list(s)) for s in texts]
    output = []
    for i in range(len(tokens) + 1):
        gap = weighted_choice([g[i] for _, g in aligned], weights, ())
        output.extend(gap)
        if i < len(tokens):
            value = weighted_choice([s[i] for s, _ in aligned], weights, tokens[i])
            if value is not None:
                output.append(value)
    result = ''.join(output)
    return result if result.strip() else anchor


def combine(texts, weights):
    """Multi-anchor character consensus of weighted reader texts."""
    if len(texts) != len(weights) or any(not math.isfinite(w) or w < 0 for w in weights):
        raise ValueError('weights must match the texts and be finite and non-negative')
    keep = [(t, float(w)) for t, w in zip(texts, weights) if w > 0 and t is not None]
    if not keep:
        raise ValueError('no eligible prediction')
    texts, weights = map(list, zip(*keep))
    anchor = medoid(texts, weights)
    choices = [char_vote(texts, weights, anchor)]
    choices += [char_vote(texts, weights, s) for s in dict.fromkeys(texts)]
    choices = list(dict.fromkeys(choices))
    return min(choices, key=lambda s: (round(sum(w * distance(s, t) for t, w in zip(texts, weights)), 14),
                                       choices.index(s)))
