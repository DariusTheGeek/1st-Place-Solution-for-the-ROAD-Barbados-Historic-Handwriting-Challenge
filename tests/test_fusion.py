"""CPU checks of the language-model fused CTC beam search (models/kenlm/fusion.py) and codec helpers.

Runs in the kraken environment (needs numpy and the kenlm query module):
    .venvs/kraken/bin/python -m pytest tests/test_fusion.py -q
Independent references: exhaustive CTC path enumeration and a direct bigram back-off LM; plus fixed
expected outputs (texts and scores) of the decoder on a small deterministic fixture, which must be
reproduced exactly (regression values).
"""
import itertools
import math

import numpy as np
import pytest

kenlm = pytest.importorskip('kenlm')

from models.kenlm import fusion  # noqa: E402
from models.kraken import codec as codec_lib  # noqa: E402

ARPA_TEXT = """\\data\\
ngram 1=7
ngram 2=9

\\1-grams:
-1.0\t<unk>\t0
-99\t<s>\t-0.30103
-0.69897\t</s>\t0
-0.52288\ta\t-0.17609
-0.69897\tb\t-0.22185
-0.82391\tc\t-0.12494
-0.60206\t▁\t-0.30103

\\2-grams:
-0.30103\t<s> a
-0.47712\t<s> b
-0.22185\ta b
-0.39794\ta ▁
-0.39794\ta </s>
-0.1549\tb a
-0.52288\tb </s>
-0.30103\tc a
-0.69897\t▁ c

\\end\\
"""
INDEX_TO_CHAR = {1: 'a', 2: 'b', 3: 'c', 4: ' '}
# 8 classes: 'd' and 'e' are outside the LM vocabulary, class 7 has no character
INDEX_TO_CHAR_WIDE = {1: 'a', 2: 'b', 3: 'c', 4: ' ', 5: 'd', 6: 'e'}


def lcg_emissions(frames, classes, seed):
    """Deterministic (frames, classes) log-softmax rows, rounded through float32 like real emissions."""
    x = seed
    rows = []
    for _ in range(frames):
        logits = []
        for _ in range(classes):
            x = (1103515245 * x + 12345) % 2147483648
            logits.append(x / 2147483648 * 6.0 - 3.0)
        m = max(logits)
        z = m + math.log(sum(math.exp(v - m) for v in logits))
        rows.append([v - z for v in logits])
    return np.array(rows, dtype=np.float32).astype(np.float64)


@pytest.fixture(scope='module')
def arpa(tmp_path_factory):
    path = tmp_path_factory.mktemp('lm') / 'tiny.arpa'
    path.write_text(ARPA_TEXT, encoding='utf-8')
    return path


def _arpa_tables():
    uni, back, bi, section = {}, {}, {}, None
    for line in ARPA_TEXT.splitlines():
        if line.startswith('\\') and line.endswith('-grams:'):
            section = int(line[1])
            continue
        parts = line.split('\t')
        if section == 1 and len(parts) == 3:
            uni[parts[1]], back[parts[1]] = float(parts[0]), float(parts[2])
        elif section == 2 and len(parts) == 2:
            bi[tuple(parts[1].split(' '))] = float(parts[0])
    return uni, back, bi


def lm_log10(text):
    """Independent bigram back-off log10 P(text </s> | <s>), spaces as the space token."""
    uni, back, bi = _arpa_tables()
    prev, total = '<s>', 0.0
    for tok in ['▁' if ch == ' ' else ch for ch in text] + ['</s>']:
        total += bi[(prev, tok)] if (prev, tok) in bi else back.get(prev, 0.0) + uni[tok]
        prev = tok
    return total


def exhaustive_ctc(log_probs, index_to_char):
    """{text: log P(text)} by enumerating every frame path (class 0 = blank)."""
    T, C = log_probs.shape
    totals = {}
    for path in itertools.product(range(C), repeat=T):
        labels, last = [], None
        for c in path:
            if c and c != last:
                labels.append(c)
            last = c
        text = ''.join(index_to_char[c] for c in labels)
        totals[text] = totals.get(text, 0.0) + math.exp(sum(log_probs[t, c] for t, c in enumerate(path)))
    return {text: math.log(p) for text, p in totals.items()}


def test_without_lm_scores_are_exact_ctc_likelihoods():
    for seed in (1, 2, 3):
        lp = lcg_emissions(6, 5, seed)
        exact = exhaustive_ctc(lp, INDEX_TO_CHAR)
        assert abs(sum(math.exp(v) for v in exact.values()) - 1) < 1e-6  # float32-rounded rows
        got = {text: score for score, text in fusion.decode(lp, INDEX_TO_CHAR, None, beam=10 ** 6,
                                                            prune=-1e9, topk=5)}
        assert set(exact) <= set(got)
        for text, value in exact.items():
            assert abs(got[text] - value) < 1e-9, (text, got[text], value)
        # prefixes the frames cannot produce (e.g. a repeat without a separating blank) stay in the
        # beam at about -1e30: they are kept with that score, not removed
        assert all(score < -1e29 for text, score in got.items() if text not in exact)


def test_fused_score_definition(arpa):
    """score = log P_ctc + alpha ln10 log10 P_lm(chars + </s>) + beta * characters, without pruning."""
    alpha, beta = 0.8, 2.0
    lm = fusion.CharLM(arpa, alpha, beta)
    for seed in (4, 9):
        lp = lcg_emissions(6, 5, seed)
        exact = exhaustive_ctc(lp, INDEX_TO_CHAR)
        out = fusion.decode(lp, INDEX_TO_CHAR, lm, beam=10 ** 6, prune=-1e9, topk=5)
        assert set(exact) <= {text for _, text in out}
        for score, text in out:
            if text not in exact:
                assert score < -1e29
                continue
            expected = exact[text] + alpha * math.log(10) * lm_log10(text) + beta * len(text)
            assert abs(score - expected) < 1e-6, (text, score, expected)
        assert [s for s, _ in out] == sorted((s for s, _ in out), reverse=True)


def test_space_is_scored_as_the_space_token(arpa):
    lm = fusion.CharLM(arpa, 0.8, 2.0)
    state, inc = lm.step(lm.start(), 'a')
    _, inc_space = lm.step(state, ' ')
    assert inc == pytest.approx(0.8 * math.log(10) * -0.30103 + 2.0, abs=1e-6)
    assert inc_space == pytest.approx(0.8 * math.log(10) * -0.39794 + 2.0, abs=1e-6)
    assert lm.final(lm.start()) == pytest.approx(0.8 * math.log(10) * (-0.30103 - 0.69897), abs=1e-6)


def test_classes_without_a_character_are_never_emitted():
    lp = np.full((8, 5), math.log(1e-3))
    lp[:, 3] = math.log(1 - 4e-3)          # class 3 dominates every frame
    out = fusion.decode(lp, {1: 'a', 2: 'b', 4: ' '}, None, beam=16, prune=-11.0, topk=5)
    assert out and all('c' not in text for _, text in out)


def test_frame_candidates_topk_prune_and_blank():
    # frame: blank 3rd best; topk=2 keeps classes 1, 2; blank is appended because it passes prune
    lp = np.log(np.array([[0.2, 0.45, 0.3, 0.05, 0.0 + 1e-12]]))
    texts = {t for _, t in fusion.decode(lp, INDEX_TO_CHAR, None, beam=10, prune=-11.0, topk=2)}
    assert texts == {'a', 'b', ''}
    # a prune above the blank's log-probability drops it
    texts = {t for _, t in fusion.decode(lp, INDEX_TO_CHAR, None, beam=10, prune=math.log(0.25), topk=2)}
    assert texts == {'a', 'b'}
    # nothing passes the prune: the beam empties and no hypothesis remains (a no-answer row)
    assert fusion.decode(lp, INDEX_TO_CHAR, None, beam=10, prune=0.0, topk=2) == []


def test_nbest_format_and_limit(arpa):
    lp = lcg_emissions(30, 5, 7).astype(np.float32)
    lm = fusion.CharLM(arpa, 0.8, 2.0)
    settings = dict(beam=8, prune=-11.0, frame_topk=3, nbest=5)
    out = fusion.nbest(lp, INDEX_TO_CHAR, lm, settings)
    assert len(out) == 5 and all(set(x) == {'text', 'score'} for x in out)
    assert all(isinstance(x['score'], float) for x in out)
    assert [x['score'] for x in out] == sorted((x['score'] for x in out), reverse=True)


def test_worker_with_zero_alpha_uses_no_language_model(arpa):
    fusion.init_worker(str(arpa), 0.0, 2.0, INDEX_TO_CHAR, dict(beam=4, prune=-11.0, frame_topk=3, nbest=3))
    assert fusion._WORKER['lm'] is None
    rid, out = fusion.worker_nbest(('row', lcg_emissions(5, 5, 1)))
    assert rid == 'row' and out == fusion.nbest(lcg_emissions(5, 5, 1), INDEX_TO_CHAR, None,
                                                dict(beam=4, prune=-11.0, frame_topk=3, nbest=3))


# Fixed expected outputs of the decoder on these inputs (same fixture, same arguments), compared exactly;
# an empty list means the beam emptied (a no-answer row).
EXPECTED = {
    'beam8_top3': dict(classes=5, frames=30, seed=7, beam=8, topk=3, prune=-11.0, alpha=0.8, beta=2.0, expected=[
        (' abcab caacab abacab ac', 5.5670895231749),
        (' abcab caacab aabacab ac', 5.440969487975302),
        (' abcab caacab abacabac', 5.102867114618107),
        (' abcab caacab abacaba ac', 4.991142678674729),
        (' abcab caacab aabacabac', 4.976747079418509),
        (' abcab caacab aabacaba ac', 4.865022643475131),
        (' abcab caaca abacaba ac', 4.790243533876351),
        (' abcab caacac abacaba ac', 4.7476613141314505),
    ]),
    'beam64_top6_wide': dict(classes=8, frames=40, seed=11, beam=64, topk=6, prune=-11.0, alpha=0.8, beta=2.0, expected=[
        ('ababebababababababab cdceabab ca ab', -8.830793006626013),
        ('ababebababababababab edceabab ca ab', -8.848380382754147),
        ('eababebababababababab cdceabab ca ab', -8.874993889384466),
        ('ababebacabababababab cdceabab ca ab', -8.876281425570458),
        ('eababebababababababab edceabab ca ab', -8.8925812655126),
        ('ababebababababababab cdceabab c dab', -8.908648077620175),
        ('ababebababababababab edceabab c dab', -8.926235453748308),
        ('eababebababababababab cdceabab c dab', -8.952848960378628),
        ('ababebacabababababab cdceabab c dab', -8.954136496564619),
        ('eababebababababababab edceabab c dab', -8.970436336506761),
        ('ababebacabababababab edceabab c dab', -8.971723872692753),
        ('eababebacabababababab cdceabab c dab', -8.998337379323072),
        ('ababebababababababab cdceabab c a ab', -9.008109573987912),
        ('eababebacabababababab edceabab c dab', -9.015924755451206),
        ('ababebababababababab edceabab c a ab', -9.025696950116046),
        ('eababebababababababab cdceabab c a ab', -9.052310456746365),
        ('ababebacabababababab cdceabab c a ab', -9.053597992932357),
        ('ababebababababababab cdcedbab c dab', -9.06114547144944),
        ('eababebababababababab edceabab c a ab', -9.0698978328745),
        ('ababebacabababababab edceabab c a ab', -9.07118536906049),
        ('ababebababababababab edcedbab c dab', -9.078732847577573),
        ('eababebacabababababab cdceabab c a ab', -9.09779887569081),
        ('eababebababababababab cdcedbab c dab', -9.105346354207892),
        ('ababebacabababababab cdcedbab c dab', -9.106633890393883),
        ('eababebacabababababab edceabab c a ab', -9.115386251818943),
    ]),
    'prune_tight_wide': dict(classes=8, frames=25, seed=3, beam=16, topk=4, prune=-1.6, alpha=0.8, beta=2.0, expected=[
    ]),
    'prune_mid_wide': dict(classes=8, frames=25, seed=3, beam=16, topk=4, prune=-3.5, alpha=0.8, beta=2.0, expected=[
        ('adcabacbab cabdaba', -7.216257444482101),
        (' adcabacbab cabdaba', -7.3165028112735415),
        ('adcababab cabdaba', -7.403016747736896),
        (' adcababab cabdaba', -7.503262114528337),
        ('adbababab cabdaba', -7.723595588072961),
        ('adcabacbab cabdabab', -7.859775193047806),
        ('adcabacbab cabcaba', -7.946977554406449),
        (' adcabacbab cabdabab', -7.960020559839247),
        ('adcababab cabdabab', -8.046534496302602),
        (' adcabacbab cabcaba', -8.047222921197891),
        (' adcababab cabdabab', -8.146779863094043),
        ('adcabacbab cabdabda', -8.247023556399403),
        (' adcabacbab cabdabda', -8.347268923190844),
        ('adcababab cabdabda', -8.4337828596542),
        ('adcabacbab cabdabdb', -8.545674859274868),
        (' adcabacbab cabdabdb', -8.645920226066309),
    ]),
    'no_lm_wide': dict(classes=8, frames=20, seed=5, beam=16, topk=5, prune=-11.0, alpha=0.0, beta=0.0, expected=[
        ('cbada ebcbe ecb', -11.337342728666233),
        ('cbada ecbe ecb', -11.40159192295874),
        ('cbada ebcbe ecbd', -11.482036276573822),
        ('cbada ecbe ecbd', -11.54628547086633),
        ('cbada ebcbe ebd', -11.921117231623745),
        ('cbada ebcbe ec b', -11.99934709564122),
        ('cbada ebcbe eb', -12.02463291888546),
        ('cbada ecbe ec b', -12.063596289933727),
        ('cbada ebcbe ecba', -12.087016615892537),
        ('cbada ecbe eb', -12.088882113177968),
        ('cbada ecbe ecba', -12.151265810185045),
        ('cbada ebcbebecb', -12.17395032372006),
        ('cbada e cbe ecb', -12.226230034489713),
        ('cbada ecbebecb', -12.238199518012568),
        ('cbada ebcbe e b', -12.256198628489726),
        ('cbada ecbe e b', -12.320447822782233),
    ]),
}


@pytest.mark.parametrize('name', sorted(EXPECTED))
def test_matches_fixed_expected_outputs_exactly(arpa, name):
    case = EXPECTED[name]
    lp = lcg_emissions(case['frames'], case['classes'], case['seed'])
    i2c = INDEX_TO_CHAR if case['classes'] == 5 else INDEX_TO_CHAR_WIDE
    lm = fusion.CharLM(arpa, case['alpha'], case['beta']) if case['alpha'] > 0 else None
    out = fusion.decode(lp, i2c, lm, beam=case['beam'], prune=case['prune'], topk=case['topk'])
    assert [(t, s) for s, t in out[:25]] == case['expected']


def test_codec_helpers():
    c2l = {' ': [1], 'a': [2], 'b': [3]}
    assert codec_lib.index_to_char(c2l) == {1: ' ', 2: 'a', 3: 'b'}
    assert codec_lib.collapse([0, 2, 2, 0, 2, 3, 3, 0, 1]) == (2, 2, 3, 1)
    text = codec_lib.codec_file_text(c2l, 4)
    import json
    assert json.loads(text) == dict(format='kraken c2l: character -> [class index]', blank=0,
                                    num_classes=4, c2l=c2l)


def test_greedy_text_through_the_native_codec():
    pytest.importorskip('kraken')
    from kraken.lib.codec import PytorchCodec
    codec = PytorchCodec({' ': [1], 'a': [2], 'b': [3]})
    lp = np.log(np.array([[.1, .1, .7, .1], [.1, .1, .7, .1], [.7, .1, .1, .1], [.1, .1, .7, .1],
                          [.1, .7, .1, .1], [.1, .1, .1, .7]]))
    assert codec_lib.greedy_text(lp, codec) == 'aa b'
