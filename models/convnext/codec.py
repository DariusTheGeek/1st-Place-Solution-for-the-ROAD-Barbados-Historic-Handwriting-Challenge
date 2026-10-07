"""Character codec of the CTC readers: blank is class 0 and symbol ``i`` is class ``i + 1``."""
from dataclasses import dataclass
import hashlib

import numpy as np

BLANK_ID = 0


@dataclass(frozen=True)
class Codec:
    symbols: tuple

    def __post_init__(self):
        if len(set(self.symbols)) != len(self.symbols):
            raise ValueError('codec symbols must be unique')
        if any(len(s) != 1 for s in self.symbols):
            raise ValueError('codec symbols must be single characters')

    @property
    def vocabulary_size(self):
        return len(self.symbols) + 1

    @property
    def space_id(self):
        try:
            return self.symbols.index(' ') + 1
        except ValueError as error:
            raise ValueError('codec lacks the space symbol') from error

    def sha256(self):
        return hashlib.sha256(''.join(self.symbols).encode('utf-8')).hexdigest()


def codec_from_config(config):
    """Codec from a model ``config.json`` mapping; checks the stored symbol hash."""
    spec = config['codec']
    if int(spec.get('blank_id', 0)) != BLANK_ID:
        raise ValueError('only blank class 0 is supported')
    codec = Codec(tuple(spec['symbols']))
    if spec.get('sha256') and codec.sha256() != spec['sha256']:
        raise ValueError('codec symbols do not match their stored hash')
    return codec


def greedy_decode(log_probs, codec, blank_id=BLANK_ID):
    """Best class per frame, merge repeats, drop blanks. Always returns a string (maybe empty)."""
    best = np.asarray(log_probs).argmax(axis=1)
    pieces = []
    previous = -1
    for index in best:
        index = int(index)
        if index != previous and index != blank_id:
            pieces.append(codec.symbols[index - 1])
        previous = index
    return ''.join(pieces)
