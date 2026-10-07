"""The language-model builder reproduces the configured ARPA files byte for byte."""
import hashlib

import yaml

from common import paths
from models.kenlm.build import estimate, tokens, training_lines


def test_shipped_models_match_their_hashes():
    """Step 17 reads the six files in artifacts/lm/; they must be exactly the configured ones."""
    cfg = yaml.safe_load((paths.CONFIGS / 'kenlm.yaml').read_text())
    for name, spec in cfg['models'].items():
        data = (paths.ARTIFACTS / 'lm' / f'{name}.arpa').read_bytes()
        assert hashlib.sha256(data).hexdigest() == spec['sha256'], name


def test_all_six_models_match_their_hashes():
    cfg = yaml.safe_load((paths.CONFIGS / 'kenlm.yaml').read_text())
    for name, spec in cfg['models'].items():
        lines = training_lines(spec['held_out_fold'])
        assert len(lines) == spec['lines'], name
        arpa = estimate([tokens(t, cfg['space_token']) for t in lines], cfg['order'])
        assert hashlib.sha256(arpa.encode('utf-8')).hexdigest() == spec['sha256'], name


def test_tiny_example_header_and_sections():
    arpa = estimate([list('ab'), list('ab'), list('b')], 3)
    assert '\\data\\' in arpa and '\\3-grams:' in arpa and arpa.endswith('\\end\\\n')
