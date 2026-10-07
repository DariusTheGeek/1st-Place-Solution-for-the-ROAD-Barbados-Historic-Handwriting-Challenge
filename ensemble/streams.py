"""Reader predictions -> weighted votes for one row, as configured in configs/ensemble.yaml."""
import math

from common.io import read_csv, read_jsonl

CLEANUPS = {
    'none': lambda t: t,
    'collapse_whitespace': lambda t: ' '.join(t.split()),
    'collapse_whitespace_if_line_break': lambda t: ' '.join(t.split()) if ('\n' in t or '\r' in t) else t,
}


def load_reader(path, nbest, no_answer=()):
    """{ID: text} for a text reader, or {ID: [(text, score), ...]} for an n-best reader.

    IDs in `no_answer` (from the file's sidecar) map to None: the reader gave no answer, which is
    not the same as an empty answer. Such rows are written with empty text.
    """
    if nbest:
        rows = read_jsonl(path)
        out = {r['ID']: [(a['text'], float(a['score'])) for a in r['nbest']] for r in rows}
        if len(out) != len(rows):
            raise ValueError(f'duplicate IDs in {path}')
    else:
        out = {r['ID']: r['text'] for r in read_csv(path)}
    for k in no_answer:
        if k not in out or out[k] not in ('', []):
            raise ValueError(f'{path}: no-answer row {k} must be present with empty text')
        out[k] = None
    return out


def votes(row_id, voting_folds, readers, cfg):
    """(texts, weights, groups) in the configured order.

    readers[(role, fold)] is the loaded prediction mapping of that reader.
    """
    n = len(voting_folds)
    d = cfg['denominator']
    roles = cfg['roles']
    texts, weights, groups = [], [], []

    def add(role, fold):
        spec = roles[role]
        found = readers[(role, fold)]
        if row_id not in found:
            raise KeyError(f'{role} fold {fold} has no row for {row_id}')
        value = found[row_id]
        if value is None:
            # The reader gave no answer: it keeps its weight slot but takes no part in the vote.
            texts.append(None)
            weights.append(spec['mass'] / d / n)
            groups.append(spec['group'])
            return
        if 'nbest' in spec:
            alternatives = value[:spec['nbest']['top']]
            if not alternatives or not all(math.isfinite(s) for _, s in alternatives):
                raise ValueError(f'{role} fold {fold}: invalid alternatives for {row_id}')
            top = max(s for _, s in alternatives)
            probs = [math.exp((s - top) / spec['nbest']['temperature']) for _, s in alternatives]
            z = math.fsum(probs)
            for (text, _), p in zip(alternatives, probs):
                texts.append(text)
                weights.append(spec['mass'] / d / n * p / z)
                groups.append(spec['group'])
        else:
            if not isinstance(value, str):
                raise ValueError(f'{role} fold {fold}: non-text prediction for {row_id}')
            texts.append(CLEANUPS[spec['cleanup']](value))
            weights.append(spec['mass'] / d / n)
            groups.append(spec['group'])

    for fold in voting_folds:
        for role in cfg['order']['per_fold']:
            add(role, fold)
    for role in cfg['order']['after_folds']:
        for fold in voting_folds:
            add(role, fold)
    if abs(math.fsum(weights) - 1) > 1e-12:
        raise ValueError(f'weights of {row_id} sum to {math.fsum(weights)}')
    return texts, weights, groups
