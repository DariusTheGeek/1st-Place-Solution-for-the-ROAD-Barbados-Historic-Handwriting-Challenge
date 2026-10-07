"""Training for the Qwen3.5-9B readers (qwen35_strip, qwen35_nine): fresh adapters on the pinned public base.

    python -m models.qwen35.train --role qwen35_strip --release <name> --fold K [--max-steps N] [--resume] [--force]

Normally started through scripts/train/qwen35_strip.sh or scripts/train/qwen35_nine.sh, which set the GPU,
the deterministic environment and the log.

What a run does
  * Fold K trains on the labelled rows of the other four folds (Train.csv, in Train.csv order; no other data)
    and is evaluated on fold K's held-out rows at the end.
  * Every run starts from the pinned public base Qwen/Qwen3.5-9B (weights/upstream/Qwen--Qwen3.5-9B@c2022362/,
    verified by SHA-256) with freshly initialised LoRA layers (rank 32, alpha 32) on the vision blocks and the
    language layers, plus the visual merger trained in full: exactly the tensors an adapter package holds.
    Nothing is taken from another fold, view or run.
  * Rows are rendered as for inference (render.py; a nine-view row needs its six windows, built by
    preprocessing/views.py from the word boundaries of the aligner, align/oof.jsonl) and, from the second epoch
    on, lightly augmented (contrast, brightness, small rotation; keyed by seed, row, image and epoch).
  * The prompt is the inference prompt; the target is the exact Train.csv text, tokenized without the
    tokenizer's Unicode normalisation, followed by the end token. Only target tokens carry loss.
  * Settings: the `train` section of configs/recipes/<role>.yaml.

Outputs, under <run dir>/train/<role>_f<K>/ (run dir: outputs/runs/<release>/):
  checkpoint-<step>/          trainable tensors, optimizer moments, schedule, RNG streams, data cursor and the
                              per-step history; ready.json (written last) binds every file by size and SHA-256;
                              the newest two are kept
  endpoint/                   adaptation.safetensors + adaptation.json: the inference package format
  telemetry.jsonl             one line per optimizer update; health.json after the first updates; summary.json
  data_order_epoch<e>.json    the row order of each epoch
  heldout/                    the held-out decode: predictions/<role>/oof/f<K>.csv + sidecar (marked development),
                              work/ and logs/; the score goes to heldout_score.json
The held-out evaluation decodes fold K's rows from endpoint/ in a fresh process (models.qwen35.predict
--package-dir endpoint/ --output-dir heldout/); it never writes into the release's own predictions.

--max-steps N stops after N updates of the full schedule (bounded tests; the endpoint is exported, the held-out
evaluation runs only with --eval-limit). --resume continues from the newest verified checkpoint, and the same
updates follow as in an uninterrupted run; when that checkpoint is already at the end (the run stopped after
its last update but before the endpoint or held-out decode were finished), --resume redoes that end from it.
SIGTERM during the updates finishes the update in progress, writes a checkpoint and exits with code 75; at
other times it stops at once (exit 143) and the newest checkpoint stays valid. --force starts over (the old
folder is kept under a new name).
"""
import argparse
import gc
import hashlib
import json
import math
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime

from models.qwen35 import model as qwen_model  # sets the deterministic CUDA environment first

import numpy as np
import yaml

from models.qwen35.prompts import IMAGE_COUNT, prompt_text
from common import data, paths
from common.cli import step_parser
from common.io import read_csv, read_json, sha256, write_json
from common.progress import StepLog, now
from common.provenance import canonical_hash

ROLES = {'qwen35_strip': 'strip', 'qwen35_nine': 'nine'}
PACKAGES = ('torch', 'torchvision', 'transformers', 'tokenizers', 'peft', 'safetensors', 'flash-linear-attention',
            'causal-conv1d', 'triton', 'pillow', 'numpy')
CHECKPOINT_FILES = ('trainable.safetensors', 'optimizer.safetensors', 'rng.safetensors', 'state.json')
COMPONENTS = ('vision', 'merger', 'language')
EXIT_INTERRUPTED = 75   # stopped on request after writing a checkpoint; continue with --resume


# ----------------------------------------------------------------------------------------- small helpers

def canonical(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)
            + '\n').encode('utf-8')


def object_sha256(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def fsync_tree(folder):
    for name in os.listdir(folder):
        if (folder / name).is_file():
            with open(folder / name, 'rb') as handle:
                os.fsync(handle.fileno())
    descriptor = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _terminated(signum, frame):
    raise SystemExit(128 + signum)


# ----------------------------------------------------------------------------------------- recipe

def load_recipe(role):
    from models.qwen35 import predict
    path = paths.CONFIGS / 'recipes' / f'{role}.yaml'
    recipe = yaml.safe_load(path.read_text(encoding='utf-8'))
    predict.check_recipe(recipe, role)          # rendering, prompt and decoding are shared with inference
    check_train(recipe.get('train'), role)
    return recipe, path, canonical_hash(recipe)


def check_train(t, role):
    """The code implements one training method; refuse settings it does not implement."""
    if not isinstance(t, dict):
        raise ValueError(f'recipe {role}: the train section is missing')
    fixed = {
        ('start',): 'base', ('rows',): 'other_folds', ('targets',): 'exact', ('loss',): 'response_only',
        ('trainable', 'lora_rank'): 32, ('trainable', 'lora_alpha'): 32, ('trainable', 'lora_dropout'): 0.0,
        ('trainable', 'init_seed'): qwen_model.LORA_INIT_SEED, ('trainable', 'full_modules'): ['model.visual.merger'],
        ('trainable', 'dtype'): 'float32', ('optimizer', 'name'): 'adamw', ('schedule', 'micro_batch'): 1,
        ('schedule', 'shape'): 'warmup_cosine', ('precision',): 'bf16_autocast_fp32_adapter',
        ('gradient_checkpointing',): True, ('evaluate',): 'heldout',
        ('windows',): 'aligner' if ROLES[role] == 'nine' else None,
    }
    for keys, expected in fixed.items():
        value = t
        for key in keys:
            value = value.get(key) if isinstance(value, dict) else None
        if value != expected:
            raise ValueError(f"recipe {role}: train.{'.'.join(keys)} must be {expected!r}, found {value!r}")
    o, s, a = t['optimizer'], t['schedule'], t['augmentation']
    positive = {'learning_rate': o['learning_rate'], 'merger_learning_rate': o['merger_learning_rate'],
                'eps': o['eps'], 'clip_grad_norm': t['clip_grad_norm'], 'checkpoint_seconds': t['checkpoint_seconds']}
    for key, value in positive.items():
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f'recipe {role}: train {key} must be a positive number')
    if not (type(o['weight_decay']) in (int, float) and o['weight_decay'] >= 0 and len(o['betas']) == 2
            and all(0 <= b < 1 for b in o['betas'])):
        raise ValueError(f'recipe {role}: invalid optimizer settings')
    for key in ('epochs', 'effective_batch'):
        if type(s[key]) is not int or s[key] < 1:
            raise ValueError(f'recipe {role}: train schedule {key} must be a positive integer')
    if not 0 < s['warmup_fraction'] < 1:
        raise ValueError(f'recipe {role}: warmup_fraction must lie between 0 and 1')
    for key in ('data_seed', 'seed', 'checkpoint_every', 'keep_checkpoints', 'context_limit'):
        if type(t[key]) is not int or t[key] < (1 if key in ('checkpoint_every', 'keep_checkpoints') else 0):
            raise ValueError(f'recipe {role}: train {key} must be an integer')
    if t['context_limit'] > 16384:
        raise ValueError(f'recipe {role}: context_limit above the qualified 16384 tokens')
    if (type(a['from_epoch']) is not int or not 0 <= a['probability'] <= 1
            or any(len(a[k]) != 2 or a[k][0] > a[k][1] for k in ('contrast', 'brightness', 'rotate_degrees'))):
        raise ValueError(f'recipe {role}: invalid augmentation settings')


# ----------------------------------------------------------------------------------------- data and schedule

def training_rows(fold):
    """[(ID, Target)] of the labelled rows outside fold `fold`, in Train.csv order."""
    membership = data.folds()
    return [(i, t) for i, t in data.train_rows() if membership[i] != fold]


def schedule(rows, s):
    per_epoch = math.ceil(rows / s['effective_batch'])
    horizon = per_epoch * s['epochs']
    return {'horizon': horizon, 'warmup': math.ceil(horizon * s['warmup_fraction']), 'updates_per_epoch': per_epoch}


def lr_multiplier(step, horizon, warmup):
    """Linear warmup from 0, then cosine decay to 0 at the horizon (applied per optimizer update)."""
    if not 0 < warmup <= horizon or step < 0:
        raise ValueError('invalid schedule bounds')
    if step < warmup:
        return step / warmup
    progress = min(1., (step - warmup) / max(1, horizon - warmup))
    return 0.5 * (1. + math.cos(math.pi * progress))


def epoch_order(rows, seed, epoch):
    """Row order of one epoch: a permutation drawn from a generator seeded with data_seed + epoch."""
    import torch
    return torch.randperm(rows, generator=torch.Generator().manual_seed(seed + epoch)).tolist()


def training_windows(release, ids, align_from):
    """{ID: views record} for nine-view training rows, from the aligner's word boundaries, and a description
    of that source."""
    from preprocessing import cuts as contract
    from preprocessing import views
    directory = contract.align_source(release, align_from)
    raw = contract.load_alignment(release, ids, directory=directory)
    source = {'kind': 'aligner', 'path': os.path.relpath(directory / 'oof.jsonl', paths.ROOT),
              'sha256': sha256(directory / 'oof.jsonl'), 'stamp_sha256': sha256(directory / 'oof.json')}
    missing = [i for i in ids if i not in raw]
    if missing:
        raise KeyError(f'{len(missing)} training rows have no word boundaries in {source["path"]} (first: {missing[0]})')
    windows = {}
    for i in ids:
        record = views.row_views(raw[i])
        windows[i] = {'width': record['width'], 'height': record['height'],
                      'windows': [list(w) for w in record['windows']], 'dropped_cuts': record['dropped_cuts']}
    return windows, source


# ----------------------------------------------------------------------------------------- examples

def augment(image, key, epoch, seed, spec):
    """Light photometric and geometric jitter for epochs >= spec['from_epoch'] (identity before)."""
    from PIL import Image, ImageEnhance
    if epoch < spec['from_epoch']:
        return image
    rng = random.Random(int.from_bytes(hashlib.sha256(f'{seed}|{key}|{epoch}'.encode()).digest(), 'big'))
    p = spec['probability']
    if rng.random() < p:
        image = ImageEnhance.Contrast(image).enhance(rng.uniform(*spec['contrast']))
    if rng.random() < p:
        image = ImageEnhance.Brightness(image).enhance(rng.uniform(*spec['brightness']))
    if rng.random() < p:
        pixels = np.asarray(image)
        border = np.concatenate((pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]))
        colour = tuple(int(v) for v in np.median(border, axis=0))
        image = image.rotate(rng.uniform(*spec['rotate_degrees']), Image.Resampling.BICUBIC, expand=False,
                             fillcolor=colour)
    return image


def training_views(row_id, view, recipe, windows, epoch):
    """The row's images exactly as at inference, then the epoch's augmentation (image i keyed 'ID|i')."""
    from PIL import Image
    from models.qwen35.render import render
    path = paths.image_path(row_id)
    if not path.is_file():
        raise FileNotFoundError(f'image missing: {path} (run scripts/00_get_data.sh)')
    with Image.open(path) as im:
        image = im.convert('RGB')
    boxes = None
    if view == 'nine':
        w = windows[row_id]
        if [image.width, image.height] != [w['width'], w['height']]:
            raise ValueError(f'windows of row {row_id} were made for a {w["width"]}x{w["height"]} image')
        boxes = w['windows']
    t = recipe['train']
    views = render(image, view, recipe['render'], boxes)
    return [augment(im, f'{row_id}|{i}', epoch, t['seed'], t['augmentation']) for i, im in enumerate(views)]


_ENCODERS = {}


def encode_target(tokenizer, text):
    """Target token ids without the tokenizer's Unicode normalisation; must decode back to the exact text."""
    if not isinstance(text, str) or not text:
        raise ValueError('a target must be a non-empty string')
    encoder = _ENCODERS.get(id(tokenizer))
    if encoder is None:
        from tokenizers import Tokenizer
        encoder = Tokenizer.from_str(tokenizer.backend_tokenizer.to_str())
        encoder.normalizer = None
        _ENCODERS[id(tokenizer)] = encoder
    ids = encoder.encode(text, add_special_tokens=False).ids
    if tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False) != text:
        raise ValueError('the target cannot be tokenized without changing its characters')
    if set(ids) & set(tokenizer.all_special_ids):
        raise ValueError('the target contains model control tokens')
    return ids


def encode_example(processor, view, views, target, eos, image_token, merge, context_limit):
    """One training example: prompt + images, then target + end token; labels only on the target part."""
    import torch
    if len(views) != IMAGE_COUNT[view]:
        raise ValueError(f'{view} rows need {IMAGE_COUNT[view]} images, got {len(views)}')
    tokenizer = processor.tokenizer
    prompt = prompt_text(processor, view)
    previous = tokenizer.padding_side
    tokenizer.padding_side = 'right'
    try:
        encoded = processor(text=[prompt], images=list(views), padding=True, truncation=False, return_tensors='pt')
    finally:
        tokenizer.padding_side = previous
    if set(encoded) != {'input_ids', 'attention_mask', 'mm_token_type_ids', 'pixel_values', 'image_grid_thw'}:
        raise ValueError(f'processor fields changed: {sorted(encoded)}')
    grids = encoded['image_grid_thw']
    if len(grids) != len(views) or grids.tolist() != qwen_model.native_grids(views):
        raise ValueError('processor image grids differ from the expected geometry')
    mask = encoded['attention_mask'][0].bool()
    prefix = encoded['input_ids'][0][mask].tolist()
    mode = encoded['mm_token_type_ids'][0][mask].tolist()
    expected = sum(int(g.prod()) // merge ** 2 for g in grids)
    if prefix.count(image_token) != expected or [x == image_token for x in prefix] != [x == 1 for x in mode]:
        raise ValueError('image placeholder tokens do not match the processed images')
    suffix = encode_target(tokenizer, target) + [eos]
    ids = prefix + suffix
    if len(ids) > context_limit:
        raise ValueError('example exceeds the context limit; truncation is not allowed')
    input_ids = torch.tensor([ids], dtype=torch.long)
    return {'input_ids': input_ids, 'attention_mask': torch.ones_like(input_ids),
            'mm_token_type_ids': torch.tensor([mode + [0] * len(suffix)], dtype=torch.long),
            'pixel_values': encoded['pixel_values'], 'image_grid_thw': grids,
            'labels': torch.tensor([[-100] * len(prefix) + suffix], dtype=torch.long)}


# ----------------------------------------------------------------------------------------- model and update

def component(name):
    if name.startswith('model.visual.merger.'):
        return 'merger'
    if name.startswith('model.visual.'):
        return 'vision'
    if name.startswith(('model.language_model.', 'lm_head.')):
        return 'language'
    raise ValueError(f'unclassified parameter: {name}')


def seed_runtime(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed % 2 ** 32)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(base_dir, recipe, device):
    """Base in bfloat16 + fresh LoRA layers + float32 merger, on `device`; returns (model, processor, names)."""
    import torch
    t = recipe['train']
    qwen_model.configure_runtime(t['seed'], recipe['decode']['attention'])
    torch.manual_seed(t['trainable']['init_seed'])
    model, processor, names = qwen_model.load_base(base_dir, recipe['decode']['attention'])
    model = model.to(device)
    model.model.rope_deltas = None
    seed_runtime(t['seed'])
    for name, parameter in model.named_parameters():
        if parameter.device != torch.device(device):
            raise RuntimeError(f'parameter not on {device}: {name}')
        if (name in names) != parameter.requires_grad:
            raise RuntimeError(f'trainable scope differs from the package layout: {name}')
        if name in names and parameter.dtype != torch.float32:
            raise RuntimeError(f'trainable parameter is not float32: {name}')
    if not {component(n) for n in names} == set(COMPONENTS):
        raise RuntimeError('vision, merger and language parameters must all be trainable')
    return model, processor, names


def make_optimizer(model, names, o):
    import torch
    groups = {part: [] for part in COMPONENTS}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            if name not in names or parameter.dtype != torch.float32:
                raise ValueError(f'unexpected trainable parameter: {name}')
            groups[component(name)].append(parameter)
    optimizer = torch.optim.AdamW(
        [{'params': values, 'lr': o['merger_learning_rate'] if part == 'merger' else o['learning_rate'],
          'component': part} for part, values in groups.items() if values],
        betas=tuple(o['betas']), eps=o['eps'], weight_decay=o['weight_decay'], foreach=False, fused=False)
    listed = [id(p) for g in optimizer.param_groups for p in g['params']]
    if len(listed) != len(set(listed)) or set(listed) != {id(p) for p in model.parameters() if p.requires_grad}:
        raise ValueError('the optimizer omits or repeats trainable parameters')
    return optimizer


def loss_sum(model, batch):
    """Mean cross-entropy over the target tokens times their count (from the model's own loss)."""
    import torch
    model.model.rope_deltas = None
    count = int((batch['labels'][:, 1:] != -100).sum())
    if not count:
        raise ValueError('no target tokens')
    output = model(**batch, use_cache=False, logits_to_keep=0, return_dict=True)
    if output.loss is None or not torch.isfinite(output.loss):
        raise FloatingPointError('the loss is missing or not finite')
    return output.loss * count, count


def update(model, optimizer, scheduler, batches, clip, device):
    """One optimizer update over the micro-batches: target-token-weighted mean loss, clipped gradients."""
    import torch
    total_tokens = sum(int((b['labels'][:, 1:] != -100).sum()) for b in batches)
    if not total_tokens:
        raise ValueError('no target tokens in the update')
    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.
    for cpu_batch in batches:
        batch = {k: v.to(device) for k, v in cpu_batch.items()}
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            loss, _ = loss_sum(model, batch)
        if not torch.isfinite(loss):
            raise FloatingPointError('non-finite training loss')
        (loss / total_tokens).backward()
        total_loss += float(loss.detach())
        del batch, loss
    norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], clip,
                                          error_if_nonfinite=True)
    rates = [group['lr'] for group in optimizer.param_groups]
    optimizer.step()
    scheduler.step()
    for state in optimizer.state.values():
        if state['exp_avg'].dtype != torch.float32 or state['exp_avg_sq'].dtype != torch.float32:
            raise RuntimeError('optimizer moments are not float32')
    return {'loss': total_loss / total_tokens, 'target_tokens': total_tokens, 'gradient_norm': float(norm),
            'learning_rates': rates}


def trainable_state(model, names):
    parameters = dict(model.named_parameters())
    return {n: parameters[n].detach().cpu().contiguous().clone() for n in sorted(names)}


def component_digests(model, names):
    parts = {}
    for name, parameter in model.named_parameters():
        if name in names:
            parts.setdefault(component(name), {})[name] = parameter
    return {part: qwen_model.state_digest(values) for part, values in sorted(parts.items())}


def frozen_digest(model, names):
    """SHA-256 over every frozen base parameter (name, dtype, shape, bytes): proves the base is unchanged."""
    import torch
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if name in names:
            continue
        tensor = parameter.detach().cpu().contiguous()
        digest.update(f'{name}|{tensor.dtype}|{tuple(tensor.shape)}|'.encode())
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


# ----------------------------------------------------------------------------------------- checkpoints

def capture_rng():
    import torch
    py = random.getstate()
    kind, keys, pos, has_gauss, cached = np.random.get_state()
    state = {'python': [py[0], list(py[1]), py[2]],
             'numpy': [kind, keys.tolist(), int(pos), int(has_gauss), float(cached)]}
    tensors = {'torch_cpu': torch.get_rng_state()}
    if torch.cuda.is_available():
        tensors['torch_cuda'] = torch.cuda.get_rng_state()
    return state, tensors


def restore_rng(state, tensors):
    import torch
    py = state['python']
    random.setstate((py[0], tuple(py[1]), py[2]))
    kind, keys, pos, has_gauss, cached = state['numpy']
    np.random.set_state((kind, np.asarray(keys, dtype=np.uint32), pos, has_gauss, cached))
    torch.set_rng_state(tensors['torch_cpu'])
    if 'torch_cuda' in tensors and torch.cuda.is_available():
        torch.cuda.set_rng_state(tensors['torch_cuda'])


def parameter_names(model, optimizer):
    by_id = {id(p): n for n, p in model.named_parameters()}
    return [by_id[id(p)] for group in optimizer.param_groups for p in group['params']]


def save_checkpoint(train_dir, model, names, optimizer, scheduler, cursor, history, bindings):
    """Atomic checkpoint: staging folder -> fsync -> rename -> ready.json (written last, binds every file)."""
    from safetensors.torch import save_file
    step = cursor['step']
    final, staging = train_dir / f'checkpoint-{step}', train_dir / f'.checkpoint-{step}.staging'
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    save_file(trainable_state(model, names), str(staging / 'trainable.safetensors'))
    order = parameter_names(model, optimizer)
    sd = optimizer.state_dict()
    moments = {}
    for index, values in sd['state'].items():
        for key, value in values.items():
            moments[f'{order[index]}::{key}'] = value.detach().cpu().contiguous()
    save_file(moments, str(staging / 'optimizer.safetensors'))
    groups = []
    for group in sd['param_groups']:
        entry = {k: (list(v) if isinstance(v, tuple) else v) for k, v in group.items() if k != 'params'}
        entry['params'] = [order[i] for i in group['params']]
        groups.append(entry)
    rng_state, rng_tensors = capture_rng()
    save_file({k: v.contiguous() for k, v in rng_tensors.items()}, str(staging / 'rng.safetensors'))
    state = {'step': step, 'cursor': dict(cursor), 'history': list(history), 'scheduler': scheduler.state_dict(),
             'optimizer_groups': groups, 'rng': rng_state, 'bindings': bindings}
    (staging / 'state.json').write_bytes(canonical(state))
    fsync_tree(staging)
    if final.exists():
        shutil.rmtree(final)
    os.replace(staging, final)
    ready = {'step': step, 'bindings': bindings,
             'files': {n: {'bytes': (final / n).stat().st_size, 'sha256': sha256(final / n)} for n in CHECKPOINT_FILES}}
    write_json(final / 'ready.json', ready)
    fsync_tree(final)
    return final, ready


def checkpoint_valid(folder, bindings):
    try:
        ready = read_json(folder / 'ready.json')
    except (OSError, ValueError):
        return False
    if ready.get('bindings') != bindings or folder.name != f'checkpoint-{ready.get("step")}':
        return False
    if set(ready.get('files', {})) != set(CHECKPOINT_FILES):
        return False
    for name, spec in ready['files'].items():
        path = folder / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size != spec['bytes'] or sha256(path) != spec['sha256']:
            return False
    return True


def checkpoints(train_dir):
    found = []
    for folder in train_dir.glob('checkpoint-*'):
        try:
            found.append((int(folder.name.split('-', 1)[1]), folder))
        except ValueError:
            continue
    return sorted(found)


def latest_checkpoint(train_dir, bindings, max_step):
    """Newest checkpoint at or below `max_step` whose ready.json verifies; the rejected ones with reasons."""
    rejected = []
    for step, folder in reversed(checkpoints(train_dir)):
        if step > max_step:
            rejected.append({'checkpoint': folder.name, 'reason': 'beyond the requested stop'})
        elif checkpoint_valid(folder, bindings):
            return folder, rejected
        else:
            rejected.append({'checkpoint': folder.name, 'reason': 'not ready, changed bytes or other bindings'})
    return None, rejected


def checkpoint_ready(folder, bindings):
    """Cheap test used for pruning: ready.json carries these bindings and every file has its size."""
    try:
        ready = read_json(folder / 'ready.json')
    except (OSError, ValueError):
        return False
    return (ready.get('bindings') == bindings and set(ready.get('files', {})) == set(CHECKPOINT_FILES)
            and all((folder / n).is_file() and (folder / n).stat().st_size == f['bytes']
                    for n, f in ready['files'].items()))


def prune_checkpoints(train_dir, keep, bindings):
    valid = [(s, f) for s, f in checkpoints(train_dir) if checkpoint_ready(f, bindings)]
    removed = []
    for step, folder in valid[:-keep]:
        shutil.rmtree(folder)
        removed.append(folder.name)
    for staging in train_dir.glob('.checkpoint-*.staging'):
        shutil.rmtree(staging)
    return removed


def restore_checkpoint(folder, model, names, optimizer, scheduler):
    import torch
    from safetensors.torch import load_file
    state = json.loads((folder / 'state.json').read_text(encoding='utf-8'))
    weights = load_file(str(folder / 'trainable.safetensors'))
    if set(weights) != names:
        raise ValueError('checkpoint tensors differ from the trainable layout')
    parameters = dict(model.named_parameters())
    with torch.no_grad():
        for name, value in weights.items():
            if value.shape != parameters[name].shape or value.dtype != torch.float32:
                raise ValueError(f'checkpoint tensor has the wrong shape or dtype: {name}')
            parameters[name].copy_(value)
    order = parameter_names(model, optimizer)
    index = {n: i for i, n in enumerate(order)}
    moments = load_file(str(folder / 'optimizer.safetensors'))
    per_param = {}
    for key, value in moments.items():
        name, field = key.split('::', 1)
        per_param.setdefault(index[name], {})[field] = value
    groups = []
    for saved in state['optimizer_groups']:
        entry = {k: (tuple(v) if k == 'betas' else v) for k, v in saved.items() if k != 'params'}
        entry['params'] = [index[n] for n in saved['params']]
        groups.append(entry)
    if [n for g in state['optimizer_groups'] for n in g['params']] != order:
        raise ValueError('optimizer parameter order differs from the checkpoint')
    optimizer.load_state_dict({'state': per_param, 'param_groups': groups})
    scheduler.load_state_dict(state['scheduler'])
    restore_rng(state['rng'], load_file(str(folder / 'rng.safetensors')))
    return dict(state['cursor']), list(state['history'])


# ----------------------------------------------------------------------------------------- endpoint

def package_descriptor(state, size, digest):
    """adaptation.json in the format of the shipped adapter packages."""
    names = sorted(state)
    bases = sorted({n.split('.lora_')[0] for n in names if '.lora_' in n})
    vision = [b for b in bases if re.fullmatch(qwen_model.VISION_PATTERN, b)]
    language = [b for b in bases if re.fullmatch(qwen_model.LANGUAGE_PATTERN, b)]
    merger = [n for n in names if n.startswith('model.visual.merger.')]
    if 2 * (len(vision) + len(language)) + len(merger) != len(names):
        raise ValueError('unclassified tensors in the adapter state')
    return {
        'schema': 'qwen35_adaptation_v1',
        'format': 'lora_plus_full_merger',
        'base': {'repo': 'Qwen/Qwen3.5-9B', 'revision': 'c202236235762e1c871ad0ccb60c8ee5ba337b9a', 'dtype': 'bfloat16'},
        'weights': {'file': 'adaptation.safetensors', 'bytes': size, 'sha256': digest,
                    'state_sha256': qwen_model.state_digest(state), 'tensors': len(names), 'dtype': 'float32'},
        'lora': {'rank': 32, 'alpha': 32, 'dropout': 0.0, 'bias': 'none', 'use_rslora': False, 'use_dora': False,
                 'adapter_name': 'default',
                 'target_patterns': {'vision': qwen_model.VISION_PATTERN, 'language': qwen_model.LANGUAGE_PATTERN},
                 'target_modules': {'vision': vision, 'language': language}},
        'full_modules': ['model.visual.merger'],
        'tensors': {n: {'dtype': 'float32', 'shape': list(state[n].shape)} for n in names},
        'loading': ('Load the base in bfloat16; inject LoRA layers (rank 32, alpha 32) into the listed modules '
                    'with peft.inject_adapter_in_model (adapter name "default"; never merged); keep every LoRA '
                    'and merger parameter in float32; copy each tensor of adaptation.safetensors into the '
                    'parameter of the same name; run the forward passes under bfloat16 autocast.'),
    }


def export_endpoint(train_dir, model, names):
    """endpoint/ = adaptation.safetensors + adaptation.json, written atomically; returns its file list."""
    from safetensors.torch import save_file
    state = trainable_state(model, names)
    endpoint, staging = train_dir / 'endpoint', train_dir / '.endpoint.staging'
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    save_file(state, str(staging / 'adaptation.safetensors'))
    size, digest = (staging / 'adaptation.safetensors').stat().st_size, sha256(staging / 'adaptation.safetensors')
    descriptor = package_descriptor(state, size, digest)
    (staging / 'adaptation.json').write_text(json.dumps(descriptor, indent=1) + '\n', encoding='utf-8')
    fsync_tree(staging)
    if endpoint.exists():
        shutil.rmtree(endpoint)
    os.replace(staging, endpoint)
    files = [{'path': n, 'bytes': (endpoint / n).stat().st_size, 'sha256': sha256(endpoint / n)}
             for n in ('adaptation.safetensors', 'adaptation.json')]
    return files, descriptor['weights']['state_sha256']


def probe_logits(model, batch, device):
    """Logits of the target positions of one example (eval mode, bfloat16 autocast): the reload check."""
    import torch
    keep = int((batch['labels'] != -100).sum()) + 1
    inputs = {k: v.to(device) for k, v in batch.items() if k != 'labels'}
    with torch.inference_mode():
        model.model.rope_deltas = None
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            output = model(**inputs, use_cache=False, logits_to_keep=keep, return_dict=True)
    return output.logits.float().cpu()


# ----------------------------------------------------------------------------------------- evaluation

def heldout_dir(train_dir):
    """Folder of a run's held-out decode (predictions/, work/, logs/): inside the run, never the release's outputs."""
    return train_dir / 'heldout'


def evaluate(args, role, fold, endpoint, view, train_dir):
    """Decode fold `fold`'s held-out rows from endpoint/ in a fresh process (the inference loader) into the
    run's heldout/ folder; score them."""
    from common.metrics import score
    from models.qwen35 import predict
    out = heldout_dir(train_dir)
    argv = [sys.executable, '-u', '-m', 'models.qwen35.predict', '--role', role, '--release', args.release,
            '--folds', str(fold), '--rows', 'oof', '--package-dir', str(endpoint), '--output-dir', str(out)]
    if args.eval_limit:
        argv += ['--limit', str(args.eval_limit)]
    log_dir = os.environ.get('STEP_LOG_DIR') or str(train_dir / 'logs')
    env = {**os.environ, 'STEP_LOG_DIR': f'{log_dir}/heldout-f{fold}', 'STEP_ATTEMPT': '0'}
    print(f'{role} f{fold}: decoding the held-out rows from the endpoint in a fresh process', flush=True)
    child = subprocess.Popen(argv, cwd=paths.ROOT, env=env)
    try:
        code = child.wait()
    except BaseException:   # a stop request: the decode stops cleanly too; its finished rows stay in its work file
        child.terminate()
        try:
            child.wait(timeout=300)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
        raise
    if code:
        raise RuntimeError(f'held-out evaluation failed (exit {code})')
    csv_path, _ = predict.output_paths(args.release, role, 'oof', fold, out)
    rows = read_csv(csv_path)
    references = dict(data.train_rows())
    result = score([references[r['ID']] for r in rows], [r['text'] for r in rows])
    result.update(fold=fold, predictions=os.path.relpath(csv_path, paths.ROOT), csv_sha256=sha256(csv_path),
                  complete=len(rows) == len(data.fold_ids(fold)))
    write_json(train_dir / 'heldout_score.json', result)
    return result


# ----------------------------------------------------------------------------------------- one run

def prepare_train_dir(train_dir, *, resume, force):
    """Refuse to mix runs: a folder with checkpoints needs --resume or --force (the old folder is kept)."""
    if force and train_dir.exists():
        moved = train_dir.with_name(f'{train_dir.name}.replaced-{datetime.now().strftime("%Y%m%dT%H%M%S")}')
        os.replace(train_dir, moved)
        print(f'previous run folder kept as {moved.name}', flush=True)
    train_dir.mkdir(parents=True, exist_ok=True)
    if not resume and checkpoints(train_dir):
        raise SystemExit(f'error: {train_dir} already holds checkpoints; pass --resume to continue it or --force to '
                         'start a fresh run (the old folder is kept under a new name)')


def base_entry(recipe, role):
    """(base folder, base file list) of the pinned base, from the role's weights manifest fragment."""
    manifest = read_json(paths.ARTIFACTS / 'manifests' / 'parts' / f'{role}.json')
    base = manifest['upstream'][0]
    if (base['repo'], base['revision'], base['name']) != (recipe['base']['repo'], recipe['base']['revision'],
                                                          recipe['base']['name']):
        raise ValueError('the weights manifest names another base than the recipe')
    return paths.UPSTREAM / base['name'], base['files']


def check_eval_inputs(args, fold, view):
    """Fail before training when the held-out decode at the end could not run (nine-view windows missing)."""
    if view != 'nine':
        return
    from preprocessing import views
    ids = data.fold_ids(fold)[:args.eval_limit] if args.eval_limit else data.fold_ids(fold)
    try:
        views.load_views(args.release, 'oof', ids, allow_smoke=bool(args.eval_limit))
    except (views.ViewsError, OSError, ValueError, KeyError) as error:
        raise SystemExit(f"error: the held-out decode at the end needs the windows of fold {fold}'s rows ({error}); "
                         'run scripts/02_cuts.sh and scripts/03_views.sh with --rows oof first, or pass --no-eval') from None


def heldout_done(summary, args, fold):
    """True when the summary already holds the held-out score this request asks for."""
    held = summary.get('heldout')
    if not held:
        return False
    wanted = min(args.eval_limit, len(data.fold_ids(fold))) if args.eval_limit else len(data.fold_ids(fold))
    return held.get('rows') == wanted


def finished_run(train_dir, bindings, goal):
    """The summary of a run that already reached `goal` with an endpoint that still verifies, else None."""
    try:
        summary = read_json(train_dir / 'summary.json')
    except (OSError, ValueError):
        return None
    if summary.get('bindings') != bindings or summary.get('step') != goal or summary.get('status') not in ('complete', 'stopped'):
        return None
    for f in summary.get('endpoint', {}).get('files', []):
        path = train_dir / 'endpoint' / f['path']
        if not path.is_file() or path.stat().st_size != f['bytes'] or sha256(path) != f['sha256']:
            return None
    return summary


def train_fold(args, recipe, recipe_path, recipe_sha, log):
    import torch
    role, fold = args.role, args.fold
    view, t = ROLES[role], recipe['train']
    rows = training_rows(fold)
    ids = [i for i, _ in rows]
    windows, windows_source = training_windows(args.release, ids, args.align_from) \
        if view == 'nine' else ({}, None)
    sched = schedule(len(rows), t['schedule'])
    goal = sched['horizon'] if args.max_steps is None else args.max_steps
    if not 0 < goal <= sched['horizon']:
        raise SystemExit(f'error: --max-steps must lie between 1 and the schedule length {sched["horizon"]}')
    stop = args.stop_after if args.stop_after is not None else goal
    if not 0 < stop <= goal:
        raise SystemExit('error: --stop-after must lie between 1 and the run goal')
    base_dir, base_files = base_entry(recipe, role)
    bindings = {'role': role, 'fold': fold, 'view': view, 'recipe_sha256': recipe_sha,
                'base_files_sha256': object_sha256([[f['path'], f['bytes'], f['sha256']] for f in base_files]),
                'rows_sha256': object_sha256([[i, x] for i, x in rows]),
                'windows_sha256': object_sha256([[i, windows[i]['windows']] for i in ids]) if view == 'nine' else None,
                'schedule': sched}
    train_dir = paths.run_dir(args.release) / 'train' / f'{role}_f{fold}'
    evaluation = not args.no_eval and (goal == sched['horizon'] or bool(args.eval_limit))
    if evaluation:
        check_eval_inputs(args, fold, view)
    if not args.force:
        done = finished_run(train_dir, bindings, goal)
        if done is not None:
            print(f'{role} f{fold}: verified endpoint at update {goal} present; training skipped (use --force to '
                  'retrain)', flush=True)
            if evaluation and not heldout_done(done, args, fold):   # e.g. an earlier evaluation was interrupted
                done['heldout'] = evaluate(args, role, fold, train_dir / 'endpoint', view, train_dir)
                write_json(train_dir / 'summary.json', done)
                print(f'{role} f{fold}: held-out similarity {done["heldout"]["similarity"]:.6f} on '
                      f'{done["heldout"]["rows"]} rows', flush=True)
            return done
    prepare_train_dir(train_dir, resume=args.resume, force=args.force)
    device = 'cuda:0'
    started_at, started = now(), time.monotonic()
    from models.qwen35 import predict
    predict.require_files(base_dir, base_files, predict.fetch_command(role))   # an inference base: no --training
    qwen_model.verify_files(base_dir, base_files, check_hashes=True)
    kernels = qwen_model.kernel_report(require_fast=True)
    torch.cuda.reset_peak_memory_stats()
    model, processor, names = build_model(base_dir, recipe, device)
    dtypes = {n: p.dtype for n, p in model.named_parameters()}
    tokenizer = processor.tokenizer
    eos, image_token = tokenizer.eos_token_id, model.config.image_token_id
    merge = model.config.vision_config.spatial_merge_size
    if type(eos) is not int or eos < 0 or merge != processor.image_processor.merge_size:
        raise RuntimeError('tokenizer end token or processor merge size differs from the model')
    optimizer = make_optimizer(model, names, t['optimizer'])
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: lr_multiplier(step, sched['horizon'], sched['warmup']))
    cursor, history, resumed = {'step': 0, 'epoch': 0, 'offset': 0}, [], None
    if args.resume:
        folder, rejected = latest_checkpoint(train_dir, bindings, stop)
        if folder is None and checkpoints(train_dir):
            raise SystemExit(f'error: no checkpoint in {train_dir} verifies for this recipe and data: {rejected}')
        if folder is not None:
            cursor, history = restore_checkpoint(folder, model, names, optimizer, scheduler)
            resumed = {'checkpoint': folder.name, 'cursor': dict(cursor), 'rejected_newer': rejected, 'at': now()}
            write_json(train_dir / f'resume-{cursor["step"]}.json', resumed)
            print(f'{role} f{fold}: resumed from {folder.name} (epoch {cursor["epoch"]}, offset {cursor["offset"]})',
                  flush=True)
    write_json(train_dir / 'recipe.json', {
        'bindings': bindings, 'recipe': os.path.relpath(recipe_path, paths.ROOT), 'train': t, 'goal': goal,
        'stop_after': args.stop_after, 'windows': windows_source, 'kernels': kernels,
        'rows': len(rows), 'heldout_rows': len(data.fold_ids(fold)), 'created': now(),
        'trainable_parameters': int(sum(p.numel() for n, p in model.named_parameters() if n in names)),
        'parameters': int(sum(p.numel() for p in model.parameters()))})
    initial = component_digests(model, names) if cursor['step'] == 0 else None
    frozen_before = frozen_digest(model, names) if args.check_frozen else None
    start_step, last_save, orders = cursor['step'], time.monotonic(), {}
    if start_step < stop:
        log.begin('train', stop - start_step)
    else:   # stopped after its last update, before the end below was finished: redo that end from the checkpoint
        print(f'{role} f{fold}: checkpoint-{start_step} is already at update {stop}; no update left, finishing the '
              'run from it', flush=True)
    model.train()
    with open(train_dir / 'telemetry.jsonl', 'a', encoding='utf-8') as handle:
        handle.write(json.dumps({'at': now(), 'event': 'start', 'step': start_step, 'resumed': resumed is not None,
                                 'goal': goal, 'stop_after': args.stop_after}) + '\n')
    health = None
    request = {'stop': False}

    def on_sigterm(signum, frame):   # sets a flag only (no output here: the signal may arrive inside a print)
        if request['stop']:
            raise SystemExit(128 + signum)   # a second request stops at once; the newest checkpoint stays valid
        request['stop'] = True

    previous = signal.signal(signal.SIGTERM, on_sigterm)
    try:
        while cursor['step'] < stop:
            epoch = cursor['epoch']
            if epoch not in orders:
                orders = {epoch: epoch_order(len(rows), t['data_seed'], epoch)}
                record = {'epoch': epoch, 'data_seed': t['data_seed'], 'IDs': [ids[i] for i in orders[epoch]]}
                order_path = train_dir / f'data_order_epoch{epoch}.json'
                if order_path.exists() and read_json(order_path) != record:
                    raise RuntimeError(f'{order_path.name} differs from the order of this recipe and data')
                write_json(order_path, record)
            order = orders[epoch]
            indices = order[cursor['offset']:cursor['offset'] + t['schedule']['effective_batch']]
            if not indices:
                raise RuntimeError('invalid data cursor')
            tick = time.monotonic()
            batches = [encode_example(processor, view, training_views(ids[i], view, recipe, windows, epoch),
                                      rows[i][1], eos, image_token, merge, t['context_limit']) for i in indices]
            batch_seconds = time.monotonic() - tick
            tick = time.monotonic()
            values = update(model, optimizer, scheduler, batches, t['clip_grad_norm'], device)
            update_seconds = time.monotonic() - tick
            del batches
            cursor['step'] += 1
            cursor['offset'] += len(indices)
            if cursor['offset'] == len(rows):
                cursor['epoch'] += 1
                cursor['offset'] = 0
            values['consumed_ids_sha256'] = object_sha256([ids[i] for i in indices])
            history.append(values)
            stopping = request['stop']   # read once per update: a request after this point stops after the next one
            if stopping:
                print(f'{role} f{fold}: stop requested (SIGTERM); update {cursor["step"]} finished, writing '
                      f'checkpoint-{cursor["step"]}', flush=True)
            checkpoint_seconds, saved = 0.0, None
            if (cursor['step'] == stop or cursor['step'] % t['checkpoint_every'] == 0 or stopping
                    or time.monotonic() - last_save >= t['checkpoint_seconds']):
                tick = time.monotonic()
                saved, _ = save_checkpoint(train_dir, model, names, optimizer, scheduler, cursor, history, bindings)
                prune_checkpoints(train_dir, t['keep_checkpoints'], bindings)
                last_save = time.monotonic()
                checkpoint_seconds = last_save - tick
            peak = int(torch.cuda.max_memory_reserved())
            line = {'at': now(), 'step': cursor['step'], 'epoch': cursor['epoch'], 'offset': cursor['offset'],
                    'rows': len(indices), **values, 'batch_seconds': round(batch_seconds, 3),
                    'update_seconds': round(update_seconds, 3), 'checkpoint_seconds': round(checkpoint_seconds, 3),
                    'checkpoint': saved.name if saved else None, 'peak_gpu_memory_bytes': peak}
            with open(train_dir / 'telemetry.jsonl', 'a', encoding='utf-8') as handle:
                handle.write(json.dumps(line) + '\n')
            log.peak_gpu_memory = peak
            log.advance()
            if initial is not None and health is None and (cursor['step'] == min(stop, start_step + 3) or stopping):
                changed = {part: digest != initial[part] for part, digest in component_digests(model, names).items()}
                nonzero = sum(any(rate > 0 for rate in h['learning_rates']) for h in history)
                health = {'step': cursor['step'], 'losses': [h['loss'] for h in history],
                          'gradient_norms': [h['gradient_norm'] for h in history], 'nonzero_lr_updates': nonzero,
                          'component_changed': changed, 'finite': all(math.isfinite(h['loss']) for h in history)}
                write_json(train_dir / 'health.json', health)
                if nonzero and not all(changed.values()):
                    raise RuntimeError(f'an intended component did not change: {changed}')
            if stopping:
                break
    finally:
        signal.signal(signal.SIGTERM, previous)
    if any(p.dtype != dtypes[n] for n, p in model.named_parameters()):
        raise RuntimeError('a parameter changed dtype during training')
    summary = {'role': role, 'fold': fold, 'bindings': bindings, 'step': cursor['step'], 'goal': goal,
               'horizon': sched['horizon'], 'start_step': start_step, 'resumed': resumed, 'health': health,
               'started': started_at, 'seconds': None,
               'peak_gpu_memory_bytes': int(torch.cuda.max_memory_reserved()),
               'last_losses': [h['loss'] for h in history[-3:]]}
    if request['stop']:   # checkpoint-<step> exists: written after the last update, or the one this run resumed from
        summary.update(status='interrupted', seconds=round(time.monotonic() - started, 1), finished=now())
        write_json(train_dir / 'summary.json', summary)
        print(f'{role} f{fold}: stopped on request after update {cursor["step"]} (checkpoint-{cursor["step"]}); '
              'continue with --resume', flush=True)
        raise SystemExit(EXIT_INTERRUPTED)
    if args.check_frozen:
        frozen_after = frozen_digest(model, names)
        summary['base_frozen'] = {'before': frozen_before, 'after': frozen_after, 'unchanged': frozen_before == frozen_after}
        if frozen_before != frozen_after:
            raise RuntimeError('a frozen base parameter changed')
    if cursor['step'] < goal:
        summary.update(status='paused', seconds=round(time.monotonic() - started, 1), finished=now())
        write_json(train_dir / 'summary.json', summary)
        print(f'{role} f{fold}: paused after update {cursor["step"]} of {goal} (checkpoint-{cursor["step"]}); '
              'continue with --resume', flush=True)
        return summary
    files, state_sha = export_endpoint(train_dir, model, names)
    model.eval()
    first = rows[epoch_order(len(rows), t['data_seed'], 0)[0]]
    probe = encode_example(processor, view, training_views(first[0], view, recipe, windows, 0), first[1],
                           eos, image_token, merge, t['context_limit'])
    reference = probe_logits(model, probe, device)
    del model, optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()
    reader = qwen_model.Reader(base_dir, base_files, train_dir / 'endpoint', files, recipe, device=device)
    reloaded = probe_logits(reader.model, probe, device)
    identical = bool(torch.equal(reference, reloaded))
    del reader
    gc.collect()
    torch.cuda.empty_cache()
    if not identical:
        raise RuntimeError('the reloaded endpoint gives other logits than the trained weights')
    summary.update(status='complete' if goal == sched['horizon'] else 'stopped',
                   endpoint={'path': os.path.relpath(train_dir / 'endpoint', paths.ROOT), 'files': files,
                             'state_sha256': state_sha, 'reload_identical': identical,
                             'probe': {'row': first[0], 'logits_shape': list(reference.shape)}},
                   seconds=round(time.monotonic() - started, 1), finished=now())
    write_json(train_dir / 'summary.json', summary)
    print(f'{role} f{fold}: endpoint written after update {cursor["step"]} ({summary["status"]}); reloaded package '
          f'gives identical logits', flush=True)
    if evaluation:
        summary['heldout'] = evaluate(args, role, fold, train_dir / 'endpoint', view, train_dir)
        write_json(train_dir / 'summary.json', summary)
        print(f'{role} f{fold}: held-out similarity {summary["heldout"]["similarity"]:.6f} on '
              f'{summary["heldout"]["rows"]} rows', flush=True)
    return summary


def main(argv=None):
    p = step_parser('Train one fold of a Qwen3.5-9B reader (fresh adapters on the pinned base).')
    p.add_argument('--role', required=True, choices=sorted(ROLES))
    p.add_argument('--fold', type=int, required=True, help='held-out fold (0-4)')
    p.add_argument('--max-steps', type=int, default=None, help='stop after this many updates (bounded tests)')
    p.add_argument('--resume', action='store_true',
                   help='continue from the newest verified checkpoint (also finishes a run that stopped after its '
                        'last update, before its endpoint or held-out decode)')
    p.add_argument('--align-from', default=None,
                   help="nine-view: read the aligner's word boundaries of another release's run folder (a name)")
    p.add_argument('--eval-limit', type=int, default=None, help='evaluate only the first N held-out rows')
    p.add_argument('--no-eval', action='store_true', help='skip the held-out evaluation')
    p.add_argument('--stop-after', type=int, default=None, help=argparse.SUPPRESS)  # test: pause at a checkpoint
    p.add_argument('--check-frozen', action='store_true', help=argparse.SUPPRESS)   # test: hash the base before/after
    args = p.parse_args(argv)
    if args.limit is not None:
        raise SystemExit('error: --limit has no meaning for training; use --max-steps (and --eval-limit)')
    if args.fold not in data.FOLDS:
        raise SystemExit('error: --fold must be one of 0-4')
    if args.max_steps is not None and args.max_steps < 1:
        raise SystemExit('error: --max-steps must be at least 1')
    if args.align_from:
        from preprocessing.cuts import CutsError, align_source
        try:
            align_source(args.release, args.align_from)   # a release name only, never a folder path
        except CutsError as error:
            raise SystemExit(f'error: {error}') from None
    gpus = [g.strip() for g in os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',') if g.strip()]
    if len(gpus) != 1:
        raise SystemExit('error: training uses exactly one GPU (pass --gpus N to the script)')
    recipe, recipe_path, recipe_sha = load_recipe(args.role)
    # Outside the updates SIGTERM stops at once (exit 143; the newest checkpoint stays valid); during the updates
    # train_fold finishes the update in progress, writes a checkpoint and exits with EXIT_INTERRUPTED.
    signal.signal(signal.SIGTERM, _terminated)
    extra = {'role': args.role, 'fold': args.fold, 'recipe_sha256': recipe_sha, 'max_steps': args.max_steps,
             'resume': args.resume, 'align_from': args.align_from}
    with StepLog(args.release, f'train_{args.role}_f{args.fold}', packages=PACKAGES, extra=extra) as log:
        summary = train_fold(args, recipe, recipe_path, recipe_sha, log)
        log.metric(**{k: summary.get(k) for k in ('status', 'step', 'goal', 'seconds', 'peak_gpu_memory_bytes')})
    return 0


if __name__ == '__main__':
    sys.exit(main())
