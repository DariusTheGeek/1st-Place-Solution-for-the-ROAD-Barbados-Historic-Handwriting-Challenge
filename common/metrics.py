"""Competition similarity.

similarity = 1 - (0.5 * C / 55 + 0.5 * W / 12), where C and W are the mean character and word
edit counts per row, each weighted by the square root of the reference length (characters for
C, whitespace-separated words for W; a length of zero counts as one). Text is compared exactly
as written. Corpus CER and WER (total edits / total reference units) are reported alongside.
"""
import math

from rapidfuzz.distance import Levenshtein

CHAR_DIVISOR = 55.0
WORD_DIVISOR = 12.0
CHAR_WEIGHT = 0.5
WORD_WEIGHT = 0.5
LENGTH_POWER = 0.5


def row_edits(reference, prediction):
    """(character edits, word edits, reference characters, reference words) for one row."""
    if not isinstance(reference, str) or not isinstance(prediction, str):
        raise TypeError('reference and prediction must be strings')
    ref_words, pred_words = tuple(reference.split()), tuple(prediction.split())
    return (int(Levenshtein.distance(reference, prediction)), int(Levenshtein.distance(ref_words, pred_words)),
            len(reference), len(ref_words))


def _component(edits, units, divisor):
    weights = [max(u, 1) ** LENGTH_POWER for u in units]
    raw = math.fsum(w * float(e) for w, e in zip(weights, edits)) / math.fsum(weights)
    return raw / divisor


def score(references, predictions):
    """Score aligned lists of reference and predicted texts."""
    if len(references) != len(predictions) or not references:
        raise ValueError('need equally long, non-empty lists')
    rows = [row_edits(r, p) for r, p in zip(references, predictions)]
    c_edits, w_edits, c_units, w_units = (list(x) for x in zip(*rows))
    cer_part = _component(c_edits, c_units, CHAR_DIVISOR)
    wer_part = _component(w_edits, w_units, WORD_DIVISOR)
    combined = CHAR_WEIGHT * cer_part + WORD_WEIGHT * wer_part
    # The weighted means are reported as component x divisor, the established reporting convention.
    return dict(rows=len(rows), exact_rows=sum(r == p for r, p in zip(references, predictions)),
                similarity=1.0 - combined, weighted_mean_character_edits=cer_part * CHAR_DIVISOR,
                weighted_mean_word_edits=wer_part * WORD_DIVISOR,
                corpus_cer=sum(c_edits) / sum(c_units), corpus_wer=sum(w_edits) / sum(w_units))


def score_ids(ids, references, predictions):
    """Score the rows `ids` of two {ID: text} mappings."""
    missing = [k for k in ids if k not in predictions]
    if missing:
        raise ValueError(f'{len(missing)} rows have no prediction, e.g. {missing[:3]}')
    return score([references[k] for k in ids], [predictions[k] for k in ids])
