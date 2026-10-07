"""Character codec of the Kraken reader: CTC class index <-> character.

The codec is stored natively in the checkpoint metadata (`kraken_meta` -> recognition -> codec,
a {character: [class index]} map) and, for reading without the checkpoint, in codec.json next to
it. Class 0 is the CTC blank.
"""
import json
import struct
from pathlib import Path

BLANK = 0


def checkpoint_metadata(path):
    """The recognition entry of a Kraken safetensors file's `kraken_meta` header."""
    with open(path, 'rb') as f:
        size = struct.unpack('<Q', f.read(8))[0]
        header = json.loads(f.read(size))
    meta = json.loads((header.get('__metadata__') or {}).get('kraken_meta', 'null') or 'null')
    if not isinstance(meta, dict) or len(meta) != 1:
        raise ValueError(f'{path}: expected exactly one model in kraken_meta')
    return next(iter(meta.values()))


def read_codec_file(path):
    """codec.json -> (c2l map, number of classes)."""
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    if data.get('blank') != BLANK:
        raise ValueError(f'{path}: blank must be class {BLANK}')
    return data['c2l'], data['num_classes']


def codec_file_text(c2l, num_classes):
    """codec.json text: a small header, then one `"character": [class index]` entry per line."""
    head = json.dumps(dict(format='kraken c2l: character -> [class index]', blank=BLANK,
                           num_classes=num_classes), ensure_ascii=False)[:-1]
    entries = ',\n'.join(f'  {json.dumps(char, ensure_ascii=False)}: {json.dumps(labels)}'
                          for char, labels in c2l.items())
    return f'{head}, "c2l": {{\n{entries}\n}}}}\n'


def index_to_char(c2l):
    """{class index: character}, taking the first class of each entry; a later entry wins a clash."""
    return {labels[0]: char for char, labels in c2l.items()}


def collapse(labels, blank=BLANK):
    """CTC collapse: merge repeats, then drop blanks."""
    out, previous = [], None
    for label in labels:
        label = int(label)
        if label != previous and label != blank:
            out.append(label)
        previous = label
    return tuple(out)


def labels_to_text(codec, labels):
    """Text of a collapsed label sequence through the native Kraken codec."""
    return ''.join(entry[0] for entry in codec.decode([(int(label), i, i + 1, 1.0)
                                                       for i, label in enumerate(labels)]))


def greedy_text(log_probs, codec):
    """Best-path (greedy) CTC text of (T, C) emissions."""
    return labels_to_text(codec, collapse(log_probs.argmax(axis=1)))
