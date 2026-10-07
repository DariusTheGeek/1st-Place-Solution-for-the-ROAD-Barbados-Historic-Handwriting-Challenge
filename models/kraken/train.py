"""Training for the Kraken medium CTC line reader (role kraken_medium), one fold at a time.

    python -m models.kraken.train --release <name> --fold K [--max-steps N] [--resume] [--force]
                                  [--eval-rows N]
    (normally: bash scripts/train/kraken_medium.sh --release <name> --gpus 0 --fold K ...)

Fold K trains on the labelled rows of the other four folds plus the word crops cut from those rows
(preprocessing/crops.py: outputs/runs/<release>/crops/f<K>.jsonl) and is checked on fold K's
held-out rows. Training starts from the public PP-OCRv6 medium model,
weights/upstream/kraken--medium@zenodo-21788410/medium.safetensors (bytes and SHA-256 checked); no
other weights are loaded. Settings: configs/recipes/kraken_medium_train.yaml; the architecture and
image geometry are the `model` and `preprocess` sections of the inference recipe
configs/recipes/kraken_medium.yaml, so training and inference see the same inputs.

One run:
  * codec: the base codec plus every character of the training rows that it lacks; each new
    character gets a new output row (truncated normal, std 0.02, zero bias) drawn under seeds.init;
  * every layer trains; batch-norm layers stay in eval mode, so their running statistics never change;
  * data order, per epoch e: the training rows (Train.csv order) are shuffled with
    random.Random(seeds.data + e) and cut into updates of `batch` rows. Crop updates are spread evenly
    between them: the crop slots of an epoch (ceil(100 * crops / rows) / 100 * rows, rounded up)
    cycle over the parent rows shuffled with random.Random(seeds.data + 1000003 + e), each slot
    drawing one of that parent's crops with the same generator;
  * augmentation (training only), keyed by sha256("<seeds.data>:<epoch>:<row key>"): with
    probability 0.5 contrast x U(0.85, 1.15) then brightness x U(0.9, 1.1); with probability 0.25 a
    rotation of U(-1, 1) degrees (bicubic, canvas expanded, white fill);
  * each update: micro-batches of `micro_batch` rows, forward under bfloat16 autocast, CTC loss on
    the CPU (each row's loss divided by its label length, averaged; gradients scaled by the
    micro-batch's share of the update), gradient-norm clipping at 1.0, AdamW (weight decay on
    tensors with two or more dimensions only);
  * learning rate: linear warm-up over the first 5% of all updates, then cosine decay to 5% of peak.
Every image keeps all its rows: an input whose width cannot carry its label fails before training.

Outputs under outputs/runs/<release>/train/kraken_medium_f<K>/:
  checkpoints/step-<N>/   model, optimizer, RNG and trainer state + ready.json (SHA-256 of every
                          file); every `checkpoint_every` updates, at evaluations and at every stop;
                          the newest two are kept
  endpoints/step-<N>/     the inference package (model.safetensors, codec.json, config.json) plus
                          training.json and probe.npz (emissions of two held-out rows from the
                          in-memory model); written at the end of the schedule and at a --max-steps stop
  evaluation/step-<N>.*   greedy texts and scores of the held-out rows (every `evaluate_every_epochs`
                          epochs and at the end; at a --max-steps stop only with --eval-rows)
  telemetry.jsonl         one line per update; summary.json at every stop
--max-steps N stops after N updates of the full schedule (bounded tests); --resume continues from
the newest verified checkpoint of the same binding (recipe, base, data, crops, code, software);
SIGTERM finishes the update in progress, writes a checkpoint and exits with code 75; --force starts
over (the old folder is renamed, not deleted). Deterministic CUDA kernels are used, so a resumed
run continues exactly as an uninterrupted one. When the newest checkpoint is already at the
requested stop but the endpoint of that update is missing or does not verify (a stop between the
last checkpoint and the end of the export), --resume redoes only the end of the run from that
checkpoint: the held-out evaluation where one is due and the endpoint export. With a verified
endpoint it reports that there is nothing to do. The command never ends successfully without a
verified endpoint at the requested stop.
"""
import contextlib
from datetime import datetime
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import shutil
import signal
import sys
import time

import numpy as np
import yaml

from common import data, paths
from common.cli import step_parser
from common.io import atomic_write_bytes, atomic_write_text, read_json, sha256, write_json
from common.progress import StepLog, now
from common.provenance import canonical_hash
from models.kraken import codec as codec_lib

ROLE = 'kraken_medium'
RECIPE = paths.CONFIGS / 'recipes' / f'{ROLE}.yaml'
TRAIN_RECIPE = paths.CONFIGS / 'recipes' / f'{ROLE}_train.yaml'
CODE =[paths.ROOT / 'models' / 'kraken' / name for name in ('train.py', 'codec.py', 'model.py')]
PACKAGES = ('torch', 'kraken', 'numpy', 'pillow', 'safetensors', 'PyYAML', 'rapidfuzz')
COMPONENTS = ('backbone', 'neck', 'head')
INTERRUPTED = 75
PROBE_ROWS = 2


# ----------------------------------------------------------------------------------------------
# hashing and small helpers
# ----------------------------------------------------------------------------------------------


def tree_digest(value):
    """SHA-256 over a nested structure of tensors, arrays and plain values (device independent)."""
    import torch
    h = hashlib.sha256()

    def add(item):
        if isinstance(item, torch.Tensor):
            t = item.detach().cpu().contiguous()
            h.update(f'T{t.dtype}{tuple(t.shape)}'.encode())
            h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes() if t.numel() else b'')
        elif isinstance(item, np.ndarray):
            h.update(f'A{item.dtype}{item.shape}'.encode())
            h.update(np.ascontiguousarray(item).tobytes())
        elif isinstance(item, dict):
            h.update(b'{')
            for key in sorted(item, key=str):
                h.update(repr(key).encode())
                add(item[key])
            h.update(b'}')
        elif isinstance(item, (list, tuple)):
            h.update(b'[')
            for x in item:
                add(x)
            h.update(b']')
        else:
            h.update(repr(item).encode())
    add(value)
    return h.hexdigest()


def code_sha256():
    h = hashlib.sha256()
    for path in CODE:
        h.update(path.name.encode() + b'\0' + path.read_bytes() + b'\0')
    return h.hexdigest()


def rel(path):
    try:
        return str(Path(path).resolve().relative_to(paths.ROOT))
    except ValueError:
        return str(Path(path).resolve())


def fsync_dir(path):
    fd = os.open(path, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


# ----------------------------------------------------------------------------------------------
# recipe
# ----------------------------------------------------------------------------------------------


def load_training_recipe():
    """(inference recipe, training settings, hash of everything training depends on)."""
    t = yaml.safe_load(TRAIN_RECIPE.read_text(encoding='utf-8'))
    if t.get('role') != ROLE or paths.ROOT / t.get('inference_recipe', '') != RECIPE:
        raise ValueError(f'{rel(TRAIN_RECIPE)} is not the {ROLE} training recipe for {rel(RECIPE)}')
    t = {k: v for k, v in t.items() if k not in ('role', 'inference_recipe')}
    recipe = yaml.safe_load(RECIPE.read_text(encoding='utf-8'))
    if recipe.get('role') != ROLE:
        raise ValueError(f'{rel(RECIPE)} is not the {ROLE} recipe')
    fixed = dict(codec='union', trainable='all', freeze_batch_norm_statistics=True, optimizer='adamw',
                 precision='bf16')
    for key, value in fixed.items():
        if t.get(key) != value:
            raise ValueError(f'{rel(TRAIN_RECIPE)}: {key} must be {value!r} (the only implemented choice)')
    if t['ctc'] != dict(device='cpu', blank=0, zero_infinity=False):
        raise ValueError(f'{rel(TRAIN_RECIPE)}: ctc must be {{device: cpu, blank: 0, zero_infinity: false}}')
    if t['crops'].get('per_epoch') != 'whole_bank':
        raise ValueError(f"{rel(TRAIN_RECIPE)}: crops.per_epoch must be 'whole_bank'")
    if t['new_output_rows'] != dict(init='truncated_normal', std=0.02, bias=0.0):
        raise ValueError(f'{rel(TRAIN_RECIPE)}: new_output_rows must be truncated normal, std 0.02, zero bias')
    if not (1 <= t['micro_batch'] <= t['batch']) or t['epochs'] < 1:
        raise ValueError('invalid batch/micro_batch/epochs')
    view = dict(model={k: recipe['model'][k] for k in ('architecture', 'variant')},
                preprocess=recipe['preprocess'], inference=recipe['inference'], training=t)
    return recipe, t, canonical_hash(view)


def base_path(t, release='<name>'):
    base = t['base']
    path = paths.UPSTREAM / base['dir'] / base['file']
    if not path.is_file() or path.is_symlink():
        shipped = sorted(p.stem for p in (paths.ARTIFACTS / 'manifests').glob('*.json'))
        named = release if (paths.ARTIFACTS / 'manifests' / f'{release}.json').exists() or not shipped else shipped[0]
        raise FileNotFoundError(f'missing base weights {rel(path)}; run: bash scripts/01_get_weights.sh '
                                f'--release {named} --training')
    if path.stat().st_size != base['bytes'] or sha256(path) != base['sha256']:
        raise ValueError(f'{rel(path)} does not match `base` in {rel(TRAIN_RECIPE)}')
    return path


# ----------------------------------------------------------------------------------------------
# data: training rows, crops, data order, images
# ----------------------------------------------------------------------------------------------


def image_size(row_id):
    from PIL import Image
    with Image.open(paths.image_path(row_id)) as im:
        return im.size


def original_rows(fold):
    """Training rows of fold `fold` (every other fold), Train.csv order."""
    keep = set(data.training_ids(fold))
    rows = []
    for row_id, text in data.train_rows():
        if row_id in keep:
            width, height = image_size(row_id)
            rows.append(dict(ID=row_id, parent_id=row_id, text=text, kind='original', width=width, height=height))
    return rows


def crop_rows(release, fold, t, originals):
    """Verified word crops of fold `fold` (training partition only), crop-ID order."""
    from preprocessing import crops as crop_lib
    bank = crop_lib.load_bank(release, fold)
    stamp = read_json(crop_lib.bank_dir(release) / f'f{fold}.json')
    parents = {r['ID']: r for r in originals}
    rows = []
    for r in bank:
        if t['crops']['drop_duplicates'] and r.get('duplicate_of'):
            continue
        parent = parents.get(r['parent_id'])
        if parent is None:
            raise ValueError(f'{r["crop_id"]}: parent is not a training row of fold {fold}')
        if (r['parent_width'], r['parent_height']) != (parent['width'], parent['height']):
            raise ValueError(f'{r["crop_id"]}: parent size differs from its image')
        rows.append(dict(ID=r['crop_id'], parent_id=r['parent_id'], text=r['text'], kind='crop',
                         box=[int(v) for v in r['box']], width=parent['width'], height=parent['height']))
    rows.sort(key=lambda r: r['ID'])
    if len({r['ID'] for r in rows}) != len(rows):
        raise ValueError('duplicate crop IDs')
    return rows, dict(file=rel(crop_lib.bank_dir(release) / f'f{fold}.jsonl'), jsonl_sha256=stamp['jsonl_sha256'],
                      bank_rows=len(bank), used_rows=len(rows), parents=len({r['parent_id'] for r in rows}))


def crop_fraction(crops, originals):
    """Crop slots per epoch as a fraction of the training rows: ceil(100 * crops / rows) / 100."""
    return math.ceil(len(crops) / len(originals) * 100) / 100 if crops else 0.0


def epoch_batches(originals, crops, t, epoch, fraction):
    """Updates of one epoch: shuffled training rows, crop updates spread evenly between them."""
    seed, size = t['seeds']['data'], t['batch']
    rng = random.Random(seed + epoch)
    shuffled = list(originals)
    rng.shuffle(shuffled)
    core = [shuffled[i:i + size] for i in range(0, len(shuffled), size)]
    if not crops or fraction == 0:
        return core
    by_parent = {}
    for row in crops:
        by_parent.setdefault(row['parent_id'], []).append(row)
    extra_rng = random.Random(seed + 1000003 + epoch)
    parent_ids = sorted(by_parent)
    extra_rng.shuffle(parent_ids)
    extra = []
    for index in range(math.ceil(len(originals) * fraction)):
        parent = parent_ids[index % len(parent_ids)]
        chosen = by_parent[parent][extra_rng.randrange(len(by_parent[parent]))]
        extra.append(dict(chosen, augmentation_key=f"extra:{chosen['ID']}:{index}"))
    extra_batches = [extra[i:i + size] for i in range(0, len(extra), size)]
    result, emitted = [], 0
    for index, batch in enumerate(core):
        result.append(batch)
        desired = (index + 1) * len(extra_batches) // len(core)
        while emitted < desired:
            result.append(extra_batches[emitted])
            emitted += 1
    return result


def build_plan(originals, crops, t, fraction):
    plans = [epoch_batches(originals, crops, t, epoch, fraction) for epoch in range(t['epochs'])]
    digest = canonical_hash([[[row.get('augmentation_key', row['ID']) for row in batch] for batch in epoch]
                             for epoch in plans])
    return plans, digest


def open_image(row, t, epoch, training):
    """RGB image of a row (a crop is cut from its parent), augmented when training."""
    from PIL import Image, ImageEnhance
    with Image.open(paths.image_path(row['parent_id'])) as original:
        image = original.convert('RGB')
    if row['kind'] == 'crop':
        image = image.crop(tuple(row['box']))
    if training:
        a = t['augmentation']
        key = f"{t['seeds']['data']}:{epoch}:{row.get('augmentation_key', row['ID'])}"
        rng = random.Random(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'big'))
        cb, rot = a['contrast_brightness'], a['rotation']
        if rng.random() < cb['probability']:
            image = ImageEnhance.Contrast(image).enhance(rng.uniform(*cb['contrast']))
            image = ImageEnhance.Brightness(image).enhance(rng.uniform(*cb['brightness']))
        if rng.random() < rot['probability']:
            image = image.rotate(rng.uniform(*rot['degrees']), resample=Image.Resampling.BICUBIC,
                                 expand=True, fillcolor=(255, 255, 255))
    return image


def minimum_frames(labels):
    return len(labels) + sum(a == b for a, b in zip(labels, labels[1:]))


def capacity_report(rows, codec, pre, t):
    """Every row's narrowest possible input (largest rotation) must carry its label through CTC."""
    rotate = t['augmentation']['rotation']['probability'] > 0
    angle = math.radians(max(abs(d) for d in t['augmentation']['rotation']['degrees'])) if rotate else 0.0
    unit, failures, margins, widest = pre['width_multiple'], [], [], 0
    for row in rows:
        labels = codec_roundtrip(codec, row['text'])
        width = row['box'][2] - row['box'][0] if row['kind'] == 'crop' else row['width']
        height = row['height']
        lower_w = width * math.cos(angle)
        upper_h = height + width * math.sin(angle) + (2 if rotate else 0)
        content = max(1, math.floor(pre['height'] * lower_w / upper_h) - 1)
        available = math.ceil((content + 2 * pre['horizontal_pad']) / unit) * unit // unit
        margin = available - minimum_frames(labels)
        margins.append(margin)
        max_width = math.ceil((pre['height'] * (width + height * math.sin(angle)) / height
                               + 2 * pre['horizontal_pad'] + 2) / unit) * unit
        widest = max(widest, max_width)
        if margin < 0 or max_width > pre['max_width']:
            failures.append(dict(ID=row['ID'], required_frames=minimum_frames(labels), available_frames=available,
                                 max_width=max_width))
    return dict(rows=len(rows), passed=not failures, minimum_margin=min(margins), widest_input=widest,
                failures=failures[:20])


# ----------------------------------------------------------------------------------------------
# model, codec, optimizer, schedule
# ----------------------------------------------------------------------------------------------


@contextlib.contextmanager
def preserved_rng():
    """Python, numpy and torch (CPU and CUDA) generators are restored on exit."""
    state = capture_rng()
    try:
        yield
    finally:
        restore_rng(state)


def capture_rng():
    import torch
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(state):
    import torch
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if state['cuda']:
        torch.cuda.set_rng_state_all(state['cuda'])


def rng_to_file(state):
    """Generator state as plain lists and tensors (loadable with torch.load(weights_only=True))."""
    version, internal, gauss = state['python']
    name, keys, pos, has_gauss, cached = state['numpy']
    return dict(python=[version, list(internal), gauss], numpy=[name, keys.tolist(), int(pos), int(has_gauss),
                float(cached)], torch=state['torch'], cuda=list(state['cuda']))


def rng_from_file(saved):
    version, internal, gauss = saved['python']
    name, keys, pos, has_gauss, cached = saved['numpy']
    return dict(python=(version, tuple(internal), gauss),
                numpy=(name, np.array(keys, dtype=np.uint32), pos, has_gauss, cached),
                torch=saved['torch'], cuda=list(saved['cuda']))


def codec_roundtrip(codec, text):
    labels = codec.encode(text).long().tolist()
    if codec_lib.labels_to_text(codec, labels) != text:
        raise ValueError(f'the codec changes or drops characters of {text!r}')
    return labels


def union_codec(reader, texts, seed):
    """Base codec plus every character of `texts` it lacks, each with a new seeded output row."""
    import torch
    from kraken.lib.codec import PytorchCodec
    old = {char: list(labels) for char, labels in reader.codec.c2l.items()}
    base_classes = reader.num_classes
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        mapping = dict(old)
        next_label = max([reader.num_classes - 1] + [x for labels in mapping.values() for x in labels]) + 1
        new = []
        for char in sorted(set(''.join(texts))):
            if char not in mapping:
                mapping[char] = [next_label]
                next_label += 1
                new.append(char)
        if next_label != reader.num_classes:
            reader.resize_output(next_label)   # truncated normal (std 0.02) rows, zero bias
        reader.add_codec(PytorchCodec(mapping, strict=True))
    reader.codec.strict = True
    for text in texts:
        codec_roundtrip(reader.codec, text)
    return dict(policy='union', base_classes=base_classes, classes=reader.num_classes, new_characters=new)


def component(name):
    for part in COMPONENTS:
        if name.startswith(f'reader.nn.{part}.'):
            return part
    raise ValueError(f'parameter outside backbone/neck/head: {name}')


def trainee_class():
    from torch import nn

    class Trainee(nn.Module):
        """The kraken model under training; batch-norm layers stay in eval mode while training."""

        def __init__(self, reader, freeze_bn):
            super().__init__()
            self.reader = reader
            self.freeze_bn = freeze_bn
            for name, parameter in self.named_parameters():
                component(name)
                parameter.requires_grad_(True)
            self.train()

        def train(self, mode=True):
            super().train(mode)
            if mode and self.freeze_bn:
                for module in self.modules():
                    if isinstance(module, nn.modules.batchnorm._BatchNorm):
                        module.eval()
            return self

    return Trainee


def load_start(base, t, pre, texts, device):
    """The base model with the union codec at the training height, ready to train on `device`."""
    import torch
    from kraken.lib.dataset.utils import ImageInputTransforms
    from kraken.models.loaders import load_safetensors
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(t['seeds']['init'])
        readers = load_safetensors(str(base), tasks=['recognition'])
        if len(readers) != 1 or type(readers[0]).__name__ != 'PPOCRv6Model':
            raise RuntimeError(f'{rel(base)} did not load as exactly one PPOCRv6Model')
        reader = readers[0]
        if reader.variant != 'medium' or reader.input[1] != 3:
            raise RuntimeError(f'{rel(base)}: not the 3-channel medium variant')
        native_height = reader.input[2]
        codec_info = union_codec(reader, texts, t['seeds']['init'])
        reader.input = (1, 3, pre['height'], 0)
        reader.user_metadata['height'] = pre['height']
        model = trainee_class()(reader, t['freeze_batch_norm_statistics'])
    model.to(device=device, dtype=torch.float32)
    transform = ImageInputTransforms(batch=1, height=pre['height'], width=0, channels=3,
                                     pad=(pre['horizontal_pad'], 0), valid_norm=False, dtype=torch.float32)
    inventory = dict(native_height=native_height, training_height=pre['height'], codec=codec_info,
                     parameters=sum(p.numel() for p in model.parameters()),
                     trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                     components={c: sum(p.numel() for n, p in model.named_parameters() if component(n) == c)
                                 for c in COMPONENTS},
                     batch_norm_layers=sum(isinstance(m, torch.nn.modules.batchnorm._BatchNorm)
                                           for m in model.modules()))
    return model, transform, inventory


def make_optimizer(model, t):
    """AdamW, one group per (component, decay); no weight decay on tensors with fewer than 2 dims."""
    import torch
    grouped = {}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            grouped.setdefault((component(name), parameter.ndim >= 2), []).append((name, parameter))
    groups = []
    for (part, decay), members in sorted(grouped.items()):
        groups.append(dict(params=[p for _, p in members], param_names=[n for n, _ in members],
                           name=f"{part}_{'decay' if decay else 'no_decay'}", component=part,
                           lr=t['learning_rate'], initial_lr=t['learning_rate'],
                           weight_decay=t['weight_decay'] if decay else 0.0))
    included = [id(p) for g in groups for p in g['params']]
    if len(included) != len(set(included)) or set(included) != {id(p) for p in model.parameters() if p.requires_grad}:
        raise RuntimeError('optimizer omits or duplicates a trainable tensor')
    return torch.optim.AdamW(groups, foreach=False, fused=False)


def lr_factor(step, total, warmup, minimum):
    """Linear warm-up to 1 over `warmup` updates, then cosine decay to `minimum`."""
    if not 0 <= step < total:
        raise ValueError('step outside the schedule')
    if warmup and step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(total - warmup - 1, 1)
    return minimum + (1 - minimum) * 0.5 * (1 + math.cos(math.pi * progress))


def autocast(device):
    import torch
    if device.type != 'cuda' or not torch.cuda.is_bf16_supported():
        raise RuntimeError('bfloat16 training needs a bfloat16-capable CUDA GPU')
    return torch.autocast('cuda', dtype=torch.bfloat16)


def batch_tensors(rows, transform, t, pre, epoch, training, device):
    import torch
    from torch.nn import functional as F
    tensors, widths = [], []
    for row in rows:
        tensor = transform(open_image(row, t, epoch, training))
        if tensor.ndim != 3 or tensor.shape[0] != 3 or tensor.shape[1] != pre['height']:
            raise RuntimeError(f'{row["ID"]}: preprocessing returned shape {tuple(tensor.shape)}')
        width = math.ceil(tensor.shape[2] / pre['width_multiple']) * pre['width_multiple']
        if width > pre['max_width']:
            raise ValueError(f'{row["ID"]}: width {width} exceeds the {pre["max_width"]}-column limit')
        tensors.append(F.pad(tensor, (0, width - tensor.shape[2])))
        widths.append(width)
    padded = torch.stack([F.pad(x, (0, max(widths) - x.shape[2])) for x in tensors])
    return padded.to(device), torch.tensor(widths, dtype=torch.long, device=device)


def training_loss(model, images, widths, texts, t):
    import torch
    from torch.nn import functional as F
    encoded = [codec_roundtrip(model.reader.codec, text) for text in texts]
    target_lengths = torch.tensor([len(x) for x in encoded], dtype=torch.long)
    target = torch.tensor([v for x in encoded for v in x], dtype=torch.long)
    with autocast(images.device):
        logits, out_lengths, _ = model.reader.nn.forward_train(images, widths)
    needed = torch.tensor([minimum_frames(x) for x in encoded], device=out_lengths.device)
    if (out_lengths < needed).any():
        raise ValueError('an input has fewer CTC frames than its label needs')
    log_probs = logits.float().log_softmax(1).squeeze(2).permute(2, 0, 1).contiguous()
    loss_device = torch.device(t['ctc']['device'])
    raw = F.ctc_loss(log_probs.to(loss_device), target.to(loss_device), out_lengths.detach().cpu(),
                     target_lengths, blank=t['ctc']['blank'], reduction='none',
                     zero_infinity=t['ctc']['zero_infinity'])
    loss = (raw / target_lengths.clamp_min(1).to(loss_device)).mean().to(images.device)
    if not torch.isfinite(loss):
        raise FloatingPointError('non-finite training loss')
    return loss


def emissions(model, images, widths):
    import torch
    with torch.inference_mode(), autocast(images.device):
        logits, lengths = model.reader(images, widths)
    output = logits.float().log_softmax(1).squeeze(2)
    return [output[i, :, :n].T.contiguous().cpu().numpy() for i, n in enumerate(lengths.tolist())]


# ----------------------------------------------------------------------------------------------
# checkpoints and endpoints
# ----------------------------------------------------------------------------------------------

CHECKPOINT_FILES = ('model.safetensors', 'optimizer.pt', 'rng.pt', 'trainer.json')
ENDPOINT_FILES = ('model.safetensors', 'codec.json', 'config.json', 'probe.npz')


def checkpoint_dirs(run_dir):
    folder = run_dir / 'checkpoints'
    found = []
    for path in folder.glob('step-*') if folder.is_dir() else []:
        try:
            found.append((int(path.name.split('-', 1)[1]), path))
        except ValueError:
            continue
    return [p for _, p in sorted(found)]


def verify_checkpoint(path, binding_sha):
    ready = path / 'ready.json'
    if not ready.is_file():
        raise ValueError(f'{rel(path)}: no ready.json (incomplete)')
    info = read_json(ready)
    if info.get('binding_sha256') != binding_sha:
        raise ValueError(f'{rel(path)}: written by a different binding')
    for name in CHECKPOINT_FILES:
        if sha256(path / name) != info['files'][name]:
            raise ValueError(f'{rel(path)}/{name}: hash mismatch')
    return info


def save_checkpoint(run_dir, model, optimizer, trainer, binding_sha, keep=2):
    import torch
    from safetensors.torch import save_file
    folder = run_dir / 'checkpoints'
    final = folder / f"step-{trainer['cursor']['step']:06d}"
    tmp = folder / f".{final.name}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    save_file({k: v.detach().cpu().contiguous().clone() for k, v in model.state_dict().items()},
              str(tmp / 'model.safetensors'))
    buffer = io.BytesIO()
    torch.save(optimizer.state_dict(), buffer)
    atomic_write_bytes(tmp / 'optimizer.pt', buffer.getvalue())
    buffer = io.BytesIO()
    torch.save(rng_to_file(capture_rng()), buffer)
    atomic_write_bytes(tmp / 'rng.pt', buffer.getvalue())
    write_json(tmp / 'trainer.json', trainer)
    for name in CHECKPOINT_FILES:
        with open(tmp / name, 'rb') as f:
            os.fsync(f.fileno())
    write_json(tmp / 'ready.json', dict(binding_sha256=binding_sha, step=trainer['cursor']['step'], written=now(),
                                        files={n: sha256(tmp / n) for n in CHECKPOINT_FILES}))
    fsync_dir(tmp)
    if final.exists():
        shutil.rmtree(final)
    os.replace(tmp, final)
    fsync_dir(folder)
    for old in checkpoint_dirs(run_dir)[:-keep]:
        shutil.rmtree(old)
    return final


def load_checkpoint(path, model, optimizer, device):
    import torch
    from safetensors.torch import load_file
    state = load_file(str(path / 'model.safetensors'))
    model.load_state_dict({k: v.to(device) for k, v in state.items()}, strict=True)
    saved = torch.load(path / 'optimizer.pt', map_location='cpu', weights_only=True)
    optimizer.load_state_dict(saved)
    if tree_digest(optimizer.state_dict()) != tree_digest(saved):
        raise RuntimeError('the optimizer did not restore its exact state')
    saved_rng = torch.load(path / 'rng.pt', map_location='cpu', weights_only=True)
    restore_rng(rng_from_file(saved_rng))
    if tree_digest(rng_to_file(capture_rng())) != tree_digest(saved_rng):
        raise RuntimeError('the random generators did not restore their exact state')
    return read_json(path / 'trainer.json')


def package_config(reader, recipe, fold, tensors):
    import torch
    from importlib.metadata import version
    return dict(role=ROLE, fold=fold,
                format='kraken safetensors: complete checkpoint (every layer, batch-norm running statistics '
                       'included); codec in its kraken_meta header and in codec.json',
                files=dict(model='model.safetensors', codec='codec.json'),
                model=dict(architecture=type(reader).__name__, variant=reader.variant, classes=reader.num_classes),
                preprocess=recipe['preprocess'], inference=recipe['inference'], tensors=tensors,
                parameters_dtype='float32', requires=dict(kraken=version('kraken'), torch=torch.__version__),
                loader='models/kraken/model.py: Reader(model.safetensors, configs/recipes/kraken_medium.yaml)')


def endpoint_dir(run_dir, step):
    return run_dir / 'endpoints' / f'step-{step:06d}'


def endpoint_verified(run_dir, step, binding_sha, state_sha=None):
    """True when endpoints/step-<N>/ is complete for this binding: its training.json names the update and
    the binding, every package file matches its SHA-256 and, when given, the model-state digest."""
    folder = endpoint_dir(run_dir, step)
    try:
        info = read_json(folder / 'training.json')
        if info.get('binding_sha256') != binding_sha or info.get('step') != step:
            return False
        if sorted(info['files']) != sorted(ENDPOINT_FILES):
            return False
        if any(sha256(folder / name) != digest for name, digest in info['files'].items()):
            return False
        return state_sha is None or info.get('state_sha256') == state_sha
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def evaluation_verified(run_dir, step, rows):
    """The requested held-out evaluation and its predictions survived the previous attempt."""
    folder = run_dir / 'evaluation'
    try:
        info = read_json(folder / f'step-{step:06d}.json')
        return (info.get('step') == step and info.get('rows') == rows
                and sha256(folder / info['predictions']) == info['predictions_sha256'])
    except (OSError, ValueError, KeyError, TypeError):
        return False


def finished_outputs(run_dir, step, total, binding_sha, evaluation_rows=None):
    """An endpoint alone is insufficient: the orchestrator also needs the final run record."""
    try:
        summary = read_json(run_dir / 'summary.json')
    except (OSError, ValueError):
        return False
    return (summary.get('status') == ('completed' if step == total else 'stopped')
            and summary.get('step') == step and summary.get('updates') == total
            and summary.get('binding_sha256') == binding_sha
            and (evaluation_rows is None or evaluation_verified(run_dir, step, evaluation_rows)))


def export_endpoint(run_dir, step, model, transform, recipe, pre, fold, probe_rows, training_info, device):
    """endpoints/step-<N>/: the inference package, reloaded through kraken and compared tensor by tensor."""
    from safetensors.torch import save_file
    from kraken.models.loaders import load_safetensors
    reader = model.reader
    folder = endpoint_dir(run_dir, step)
    tmp = folder.with_name(f'.{folder.name}.tmp')
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    metadata = dict(reader.user_metadata)
    metadata.update(_model='PPOCRv6Model', _tasks=['recognition'], _kraken_min_version='7.1.0')
    state = {'recognition.' + k: v.detach().cpu().contiguous().clone() for k, v in reader.state_dict().items()}
    save_file(state, str(tmp / 'model.safetensors'),
              metadata=dict(kraken_meta=json.dumps(dict(recognition=metadata), ensure_ascii=False)))
    with preserved_rng():   # building a model draws from the generators
        reloaded = load_safetensors(str(tmp / 'model.safetensors'), tasks=['recognition'])
    if len(reloaded) != 1 or tree_digest(reloaded[0].state_dict()) != tree_digest(reader.state_dict()):
        raise RuntimeError('the exported checkpoint does not reload every tensor exactly')
    if reloaded[0].codec.c2l != reader.codec.c2l or reloaded[0].input != reader.input or \
            reloaded[0].variant != reader.variant:
        raise RuntimeError('export changed the codec or geometry metadata')
    atomic_write_text(tmp / 'codec.json', codec_lib.codec_file_text(reader.codec.c2l, reader.num_classes))
    write_json(tmp / 'config.json', package_config(reader, recipe, fold, len(state)))
    model.eval()
    try:
        probes = {}
        for row in probe_rows:
            images, widths = batch_tensors([row], transform, None, pre, 0, False, device)
            probes[row['ID']] = emissions(model, images, widths)[0]
    finally:
        model.train()
    np.savez(tmp / 'probe.npz', **probes)
    files = {n: sha256(tmp / n) for n in ENDPOINT_FILES}
    write_json(tmp / 'training.json', dict(training_info, step=step, files=files, probe_rows=list(probes),
                                           state_sha256=tree_digest(reader.state_dict()), written=now()))
    fsync_dir(tmp)
    if folder.exists():
        shutil.rmtree(folder)
    os.replace(tmp, folder)
    fsync_dir(folder.parent)
    return folder


# ----------------------------------------------------------------------------------------------
# evaluation
# ----------------------------------------------------------------------------------------------


def evaluate(run_dir, step, model, transform, pre, heldout, references, log):
    from common import metrics
    model.eval()
    started, texts = time.monotonic(), {}
    try:
        for row in heldout:
            images, widths = batch_tensors([row], transform, None, pre, 0, False, model_device(model))
            texts[row['ID']] = codec_lib.greedy_text(emissions(model, images, widths)[0], model.reader.codec)
    finally:
        model.train()
    folder = run_dir / 'evaluation'
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / f'step-{step:06d}.jsonl'
    atomic_write_text(out, ''.join(json.dumps(dict(ID=r['ID'], text=texts[r['ID']]), ensure_ascii=False) + '\n'
                                   for r in heldout))
    ids = [r['ID'] for r in heldout]
    scores = metrics.score_ids(ids, references, texts)
    result = dict(step=step, rows=len(ids), decode='greedy', scores=scores, predictions=out.name,
                  predictions_sha256=sha256(out), state_sha256=tree_digest(model.reader.state_dict()),
                  elapsed_s=round(time.monotonic() - started, 1), at=now())
    write_json(folder / f'step-{step:06d}.json', result)
    log.metric(**{f'similarity_step_{step}': scores['similarity']})
    print(f"evaluation at update {step}: {len(ids)} held-out rows, similarity {scores['similarity']:.6f} "
          f"(all scores in {rel(folder / f'step-{step:06d}.json')})", flush=True)
    return result


def model_device(model):
    return next(model.parameters()).device


# ----------------------------------------------------------------------------------------------
# the run
# ----------------------------------------------------------------------------------------------


class Stop(Exception):
    pass


def main(argv=None):
    parser = step_parser('Train one fold of the Kraken medium CTC reader from the public base model')
    parser.add_argument('--fold', type=int, required=True, choices=data.FOLDS)
    parser.add_argument('--max-steps', type=int, default=None, help='stop after N updates (bounded tests)')
    parser.add_argument('--resume', action='store_true', help='continue from the newest verified checkpoint')
    parser.add_argument('--eval-rows', type=int, default=None,
                        help='evaluate only the first N held-out rows (and do so at a --max-steps stop)')
    args = parser.parse_args(argv)
    if args.ids is not None:
        parser.error('--ids does not apply to training: a fold trains on all its training rows')
    if args.limit is not None:
        parser.error('--limit does not apply to training; use --max-steps')
    if args.max_steps is not None and args.max_steps < 1:
        parser.error('--max-steps must be at least 1')
    if args.resume and args.force:
        parser.error('--resume and --force exclude each other')

    import torch
    from models.kraken.model import configure_torch
    configure_torch()
    recipe, t, recipe_sha = load_training_recipe()
    pre = recipe['preprocess']
    seed = t['seeds']['runtime']
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    if not torch.cuda.is_available():
        raise RuntimeError('training needs a CUDA GPU: pass --gpus to scripts/train/kraken_medium.sh')
    torch.cuda.manual_seed_all(seed)
    device = torch.device('cuda:0')
    fold = args.fold
    run_dir = paths.run_dir(args.release) / 'train' / f'{ROLE}_f{fold}'

    data.verify_csvs()
    base = base_path(t, args.release)
    originals = original_rows(fold)
    crops, crop_info = crop_rows(args.release, fold, t, originals)
    fraction = crop_fraction(crops, originals)
    heldout_ids = data.fold_ids(fold)
    references = dict(data.train_rows())
    heldout = [dict(ID=i, parent_id=i, text=references[i], kind='original') for i in heldout_ids]
    probe_rows = heldout[:PROBE_ROWS]
    if args.eval_rows is not None:
        heldout = heldout[:args.eval_rows]
    if set(heldout_ids) & {r['ID'] for r in originals} or set(heldout_ids) & {r['parent_id'] for r in crops}:
        raise RuntimeError('a held-out row is in the training data')
    plans, plan_sha = build_plan(originals, crops, t, fraction)
    total = sum(len(epoch) for epoch in plans)
    warmup = round(total * t['warmup_fraction'])
    stop_at = min(args.max_steps or total, total)

    binding = dict(role=ROLE, fold=fold, recipe_sha256=recipe_sha, base_sha256=t['base']['sha256'],
                   train_csv_sha256=sha256(paths.csv_path('train')),
                   folds_sha256=sha256(paths.ROOT / paths.data_config()['folds']['file']), crops=crop_info,
                   crop_fraction=fraction, plan_sha256=plan_sha, updates=total, code_sha256=code_sha256(),
                   torch=torch.__version__, kraken=_version('kraken'), gpu=torch.cuda.get_device_name(0))
    binding_sha = canonical_hash(binding)

    if run_dir.exists() and any(run_dir.iterdir()) and not args.resume:
        if not args.force:
            raise FileExistsError(f'{rel(run_dir)} exists; use --resume to continue or --force to start over')
        moved = run_dir.with_name(f"{run_dir.name}.replaced-{datetime.now().strftime('%Y%m%dT%H%M%S')}")
        os.replace(run_dir, moved)
        print(f'--force: the previous run folder was renamed to {rel(moved)}', flush=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(run_dir / 'binding.json', binding)

    with StepLog(args.release, f'train_{ROLE}_f{fold}', packages=PACKAGES,
                 extra=dict(role=ROLE, fold=fold, binding_sha256=binding_sha, run_dir=rel(run_dir))) as log:
        model, transform, inventory = load_start(base, t, pre, [r['text'] for r in originals], device)
        capacity = capacity_report(originals + crops, model.reader.codec, pre, t)
        if not capacity['passed']:
            raise ValueError(f"inputs too narrow for their labels or too wide: {capacity['failures'][:5]}")
        optimizer = make_optimizer(model, t)
        cursor, trace_sha, attempt = dict(epoch=0, batch=0, step=0), canonical_hash([]), 1
        if args.resume:
            found = None
            for path in reversed(checkpoint_dirs(run_dir)):
                try:
                    verify_checkpoint(path, binding_sha)
                    found = path
                    break
                except (ValueError, KeyError, OSError) as error:
                    print(f'skipping checkpoint {rel(path)}: {error}', flush=True)
            if found is None:
                raise FileNotFoundError(f'--resume: no verified checkpoint of this binding in {rel(run_dir)}')
            trainer = load_checkpoint(found, model, optimizer, device)
            if trainer['plan_sha256'] != plan_sha or trainer['schedule'] != dict(total=total, warmup=warmup):
                raise ValueError('the checkpoint was written for another data order or schedule')
            cursor, trace_sha, attempt = trainer['cursor'], trainer['trace_sha256'], trainer['attempt'] + 1
            print(f'resumed from {rel(found)} at update {cursor["step"]} (attempt {attempt})', flush=True)
        if cursor['step'] >= stop_at:
            # Success only with a verified endpoint at the requested stop. A checkpoint at the stop without
            # one (a stop between the last checkpoint and the end of the export) gets the end redone below.
            state_sha = tree_digest(model.reader.state_dict()) if cursor['step'] == stop_at else None
            evaluation_rows = len(heldout) if stop_at == total or args.eval_rows else None
            if (endpoint_verified(run_dir, stop_at, binding_sha, state_sha)
                    and finished_outputs(run_dir, stop_at, total, binding_sha, evaluation_rows)):
                print(f'nothing to do: update {stop_at} already reached and its endpoint verifies '
                      f'({rel(endpoint_dir(run_dir, stop_at))})', flush=True)
                log.metric(status='already finished', step=cursor['step'])
                return 0
            if cursor['step'] > stop_at:
                raise SystemExit(f'error: the newest verified checkpoint is at update {cursor["step"]}, beyond '
                                 f'--max-steps {stop_at}, and update {stop_at} has no verified endpoint; '
                                 'resume with a larger --max-steps (or none)')
            print(f'update {stop_at} was reached but its endpoint is missing or does not verify: redoing the '
                  'end of the run (evaluation where due, endpoint export) from the checkpoint', flush=True)

        write_json(run_dir / 'inventory.json', dict(inventory, capacity=capacity, originals=len(originals),
                                                     crops=len(crops), crop_fraction=fraction,
                                                     updates_per_epoch=[len(e) for e in plans], updates=total,
                                                     warmup=warmup))
        print(f'fold {fold}: {len(originals)} training rows + {len(crops)} crops (fraction {fraction}), '
              f'{len(plans[0])} updates per epoch, {total} updates, warm-up {warmup}; '
              f'codec {inventory["codec"]["classes"]} classes ({len(inventory["codec"]["new_characters"])} new)',
              flush=True)

        stop = dict(signal=False)

        def on_sigterm(signum, frame):
            stop['signal'] = True
            print('SIGTERM: finishing the update in progress, then writing a checkpoint', flush=True)

        previous = signal.signal(signal.SIGTERM, on_sigterm)
        params = [p for p in model.parameters() if p.requires_grad]
        started = time.monotonic()
        log.begin('train', stop_at - cursor['step'])
        status = None

        def trainer_state():
            return dict(cursor=dict(cursor), trace_sha256=trace_sha, attempt=attempt, plan_sha256=plan_sha,
                        schedule=dict(total=total, warmup=warmup), binding_sha256=binding_sha)

        def fingerprint():
            return dict(step=cursor['step'], cursor=dict(cursor), trace_sha256=trace_sha,
                        model_state_sha256=tree_digest(model.state_dict()),
                        optimizer_state_sha256=tree_digest(optimizer.state_dict()),
                        rng_sha256=tree_digest(rng_to_file(capture_rng())))

        try:
            model.train()
            while cursor['step'] < stop_at:
                epoch, index = cursor['epoch'], cursor['batch']
                rows = plans[epoch][index]
                factor = lr_factor(cursor['step'], total, warmup, t['minimum_lr_ratio'])
                for group in optimizer.param_groups:
                    group['lr'] = group['initial_lr'] * factor
                optimizer.zero_grad(set_to_none=True)
                loss_sum = 0.0
                for offset in range(0, len(rows), t['micro_batch']):
                    micro = rows[offset:offset + t['micro_batch']]
                    images, widths = batch_tensors(micro, transform, t, pre, epoch, True, device)
                    loss = training_loss(model, images, widths, [r['text'] for r in micro], t)
                    share = len(micro) / len(rows)
                    (loss * share).backward()
                    loss_sum += float(loss.detach()) * share
                missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
                if missing:
                    raise RuntimeError(f'trainable tensors received no gradient: {missing[:5]}')
                norm = torch.nn.utils.clip_grad_norm_(params, t['clip_norm'], error_if_nonfinite=True, foreach=False)
                if not torch.isfinite(norm) or norm <= 0:
                    raise FloatingPointError('zero or non-finite gradient norm')
                optimizer.step()
                cursor = dict(epoch=epoch, batch=index + 1, step=cursor['step'] + 1)
                if cursor['batch'] == len(plans[epoch]):
                    cursor = dict(epoch=epoch + 1, batch=0, step=cursor['step'])
                record = dict(step=cursor['step'], epoch=epoch, batch=index, kind=rows[0]['kind'], loss=loss_sum,
                              grad_norm=float(norm), lr_factor=factor,
                              rows=[r.get('augmentation_key', r['ID']) for r in rows])
                trace_sha = canonical_hash([trace_sha, record])
                with open(run_dir / 'telemetry.jsonl', 'a', encoding='utf-8') as f:
                    f.write(json.dumps(dict(record, attempt=attempt, at=now(),
                                            elapsed_s=round(time.monotonic() - started, 2),
                                            peak_gpu_bytes=torch.cuda.max_memory_allocated()),
                                       ensure_ascii=False) + '\n')
                log.peak_gpu_memory = torch.cuda.max_memory_allocated()
                log.advance()
                at_boundary = cursor['batch'] == 0 and (
                    cursor['epoch'] % t['evaluate_every_epochs'] == 0 or cursor['step'] == total)
                stopping = stop['signal']   # one reading per update: a later signal stops after the next one
                if cursor['step'] % t['checkpoint_every'] == 0 or at_boundary or stopping or \
                        cursor['step'] >= stop_at:
                    save_checkpoint(run_dir, model, optimizer, trainer_state(), binding_sha)
                if at_boundary:
                    evaluate(run_dir, cursor['step'], model, transform, pre, heldout, references, log)
                if stopping and cursor['step'] < stop_at:
                    status = 'interrupted'
                    raise Stop()
            info = dict(binding_sha256=binding_sha, binding=binding, fold=fold, updates=total,
                        stopped_at=cursor['step'], complete=cursor['step'] == total)
            if cursor['step'] == total and not evaluation_verified(run_dir, total, len(heldout)):
                evaluate(run_dir, cursor['step'], model, transform, pre, heldout, references, log)
            elif cursor['step'] < total and args.eval_rows:
                evaluate(run_dir, cursor['step'], model, transform, pre, heldout, references, log)
            endpoint = export_endpoint(run_dir, cursor['step'], model, transform, recipe, pre, fold,
                                       probe_rows, info, device)
            log.output(endpoint / 'model.safetensors', sha256(endpoint / 'model.safetensors'))
            status = 'completed' if cursor['step'] == total else 'stopped'
            print(f'{status} at update {cursor["step"]} of {total}; endpoint {rel(endpoint)}', flush=True)
        except Stop:
            pass
        finally:
            signal.signal(signal.SIGTERM, previous)
            summary = dict(status=status or 'failed', at=now(), attempt=attempt, updates=total,
                           elapsed_s=round(time.monotonic() - started, 1),
                           peak_gpu_bytes=torch.cuda.max_memory_allocated(), binding_sha256=binding_sha)
            if status:
                summary.update(fingerprint())
            write_json(run_dir / 'summary.json', summary)
            log.metric(status=summary['status'], step=cursor['step'])
        if status == 'interrupted':   # the step log shows a non-zero exit
            print(f'interrupted: checkpoint at update {cursor["step"]}; continue with --resume', flush=True)
            raise SystemExit(INTERRUPTED)
    return 0


def _version(name):
    from importlib.metadata import version
    return version(name)


if __name__ == '__main__':
    sys.exit(main())
