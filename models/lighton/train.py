"""Training for the LightOnOCR-2 readers (strip and nine-view), one held-out fold at a time.

    python -m models.lighton.train --role lighton_strip --release <name> --fold K
        [--max-steps N] [--resume] [--force] [--eval-rows N] [--align-from NAME]

Normally started through scripts/train/lighton_strip.sh or scripts/train/lighton_nine.sh.

Start: the public base lightonai/LightOnOCR-2-1B-base (weights/upstream/<start>; files and SHA-256 in the
`start` block of artifacts/manifests/parts/<role>.json). Every fold and view starts from it on its own.
It is a training-only file set: fetch it with `bash scripts/01_get_weights.sh --release bundle-001 --training`.
Scope: full fine-tuning: vision encoder, vision projection and language model, float32 weights.

Rows (competition data only): fold K trains on the labelled rows of the other four folds (Train.csv
order), followed by the word crops of those rows (preprocessing/crops.py: outputs/runs/<release>/crops/
f<K>.jsonl, in bank order). A crop is always one image
rendered like a strip. Nine-view lines get their six windows from the aligner's word boundaries
(outputs/runs/<release>/align/oof.jsonl) through the shared preprocessing/views.py; the crop bank must
come from the same alignment. Rendering and prompts are the inference ones (render.py, prompts.py).

At the end of the schedule (or at --max-steps) the model is exported in the inference package format,
reloaded with the inference loader (model.Reader, which checks file hashes and the loaded-state digest),
and fold K's held-out rows (all, or the first --eval-rows) are decoded with the inference decoding
policy and scored. Held-out nine-view windows come from step 02's predicted cuts, as at inference; that
cut file is checked before the first update, so a missing or unverified one stops the run at once.

Settings: configs/recipes/<role>_train.yaml (kept apart from the inference recipe <role>.yaml so the
identity of inference outputs never changes when training settings are edited).

Outputs, under outputs/runs/<release>/train/<role>_f<K>/:
  checkpoint-<step>/       model.safetensors, optimizer.pt, scheduler.pt, rng.pt, trainer_state.json and
                           ready.json (SHA-256 of every file + the run binding); written to a temporary
                           folder and renamed; the newest two verified checkpoints are kept
  endpoints/step-<step>/   the inference package (three float32 shards, index, config, generation config,
                           processor and tokenizer files) + package.json (files, bytes, SHA-256, digests)
  heldout.csv, heldout.json  held-out decode (ID,text) and its score
  telemetry.jsonl          one line per optimizer update; summary.json at every stop
--resume continues from the newest verified checkpoint (same binding only). SIGTERM finishes the update
in progress, saves a checkpoint and exits with code 75; the step log (run.json) never records such a stop
as completed. --force starts over (the old folder is renamed).
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import fcntl
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import signal
import struct
import sys
import time

os.environ.setdefault('HF_HUB_OFFLINE', '1')

from models.lighton import model as lighton_model  # noqa: E402  (fixes the CUDA environment before torch starts)
from models.lighton import predict as lighton_predict  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.checkpoint import checkpoint as activation_checkpoint  # noqa: E402
import yaml  # noqa: E402

from common import data, paths  # noqa: E402
from common.io import read_json, sha256, write_csv, write_json  # noqa: E402
from common.progress import now  # noqa: E402
from common.provenance import canonical_hash  # noqa: E402
from models.lighton.prompts import conversation  # noqa: E402
from models.lighton.render import border_median, render  # noqa: E402

ROLES = {'lighton_strip': 'strip', 'lighton_nine': 'nine'}
PACKAGES = ('torch', 'torchvision', 'transformers', 'tokenizers', 'safetensors', 'pillow', 'numpy')
CHECKPOINT_FILES = ('model.safetensors', 'optimizer.pt', 'scheduler.pt', 'rng.pt', 'trainer_state.json')
EXIT_INTERRUPTED = 75
COMPONENTS = ('vision', 'projection', 'language')


def code_sha256():
    h = hashlib.sha256()
    for name in ('train.py', 'model.py', 'prompts.py', 'render.py'):
        h.update(name.encode() + b'\0' + (Path(__file__).parent / name).read_bytes() + b'\0')
    return h.hexdigest()


# ----------------------------------------------------------------------------------------------
# recipe, start and rows
# ----------------------------------------------------------------------------------------------


def load_training_recipe(role):
    """(training recipe, inference recipe, identity hash of both)."""
    path = paths.CONFIGS / 'recipes' / f'{role}_train.yaml'
    t = yaml.safe_load(path.read_text(encoding='utf-8'))
    inference, _, inference_sha = lighton_predict.load_recipe(role)
    fixed = {('role',): role, ('scope',): 'full', ('precision',): 'bf16_autocast_fp32_weights',
             ('attention',): 'eager', ('schedule', 'micro_batch'): 1, ('schedule', 'decay'): 'cosine',
             ('optimizer', 'name'): 'adamw', ('loss',): 'answer_tokens', ('gradient_checkpointing',): True,
             ('rows', 'windows'): 'aligner' if ROLES[role] == 'nine' else None}
    for keys, expected in fixed.items():
        value = t
        for key in keys:
            value = value.get(key) if isinstance(value, dict) else None
        if value != expected:
            raise ValueError(f"{path.name}: {'.'.join(keys)} must be {expected!r}, found {value!r}")
    if t['schedule']['effective_batch'] % t['schedule']['micro_batch']:
        raise ValueError('effective batch must be a multiple of the micro-batch')
    return t, inference, canonical_hash({'training': t, 'inference_sha256': inference_sha})


def start_package(role, t):
    """Directory and manifest block of the public base, after checking every file's size and SHA-256."""
    fragment = read_json(paths.ARTIFACTS / 'manifests' / 'parts' / f'{role}.json')
    start = fragment['start']
    if start.get('use') != 'training' or start.get('name') != t['start']:
        raise ValueError(f'the manifest start block does not describe {t["start"]}')
    directory = paths.UPSTREAM / start['name']
    # The base is a training-only starting point: the weights step fetches it only with --training.
    fetch = f'bash scripts/01_get_weights.sh --release {fragment.get("release") or "<name>"} --training'
    for name, info in start['files'].items():
        path = directory / name
        if path.is_symlink() or not path.is_file():
            raise SystemExit(f'error: {os.path.relpath(path, paths.ROOT)} is missing; fetch the training base '
                             f'with: {fetch}')
        if path.stat().st_size != info['bytes'] or sha256(path) != info['sha256']:
            raise SystemExit(f'error: {os.path.relpath(path, paths.ROOT)} does not match the manifest '
                             f'(bytes/SHA-256); fetch it again with: {fetch}')
    return directory, start


def training_rows(release, fold, t):
    """[{id, text, kind, image_id, box}]: training-partition lines (Train.csv order), then the fold's crops."""
    targets = dict(data.train_rows())
    rows = [dict(id=i, text=targets[i], kind='line', image_id=i, box=None) for i in data.training_ids(fold)]
    bank_source = None
    if t['rows']['crops']:
        from preprocessing import crops
        bank = crops.load_bank(release, fold)
        stamp = read_json(crops.bank_dir(release) / f'f{fold}.json')
        bank_source = dict(path=os.path.relpath(crops.bank_dir(release) / f'f{fold}.jsonl', paths.ROOT),
                           jsonl_sha256=stamp['jsonl_sha256'], alignment_sha256=stamp['alignment_sha256'],
                           rows=len(bank))
        rows += [dict(id=c['crop_id'], text=c['text'], kind='crop', image_id=c['parent_id'], box=list(c['box']))
                 for c in bank]
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError('duplicate training row IDs')
    return rows, bank_source


def line_windows(release, rows, align_from):
    """{ID: views record} for nine-view lines, from the aligner's word boundaries (shared geometry)."""
    from preprocessing import cuts as cut_files, views
    folder = cut_files.align_source(release, align_from)
    ids = [r['id'] for r in rows if r['kind'] == 'line']
    records = cut_files.load_alignment(release, ids, directory=folder)
    windows = {i: views.row_views(records[i]) for i in ids}
    source = dict(path=os.path.relpath(folder / 'oof.jsonl', paths.ROOT), jsonl_sha256=sha256(folder / 'oof.jsonl'),
                  method=views.METHOD)
    return windows, source


# ----------------------------------------------------------------------------------------------
# examples: pixels, augmentation, tokens
# ----------------------------------------------------------------------------------------------


def augment(image, key, epoch, seed, aug):
    """Second-epoch photometric/rotation jitter, keyed by (seed, row and image, epoch) only."""
    from PIL import Image, ImageEnhance
    if epoch not in aug['epochs']:
        return image.copy()
    salt = hashlib.sha256(f'{seed}|{key}|{epoch}'.encode()).digest()
    rng = random.Random(int.from_bytes(salt, 'big'))
    out = image.copy()
    p = aug['probability']
    if rng.random() < p:
        out = ImageEnhance.Contrast(out).enhance(rng.uniform(*aug['contrast']))
    if rng.random() < p:
        out = ImageEnhance.Brightness(out).enhance(rng.uniform(*aug['brightness']))
    if rng.random() < p:
        out = out.rotate(rng.uniform(*aug['rotation_degrees']), resample=Image.Resampling.BICUBIC, expand=False,
                         fillcolor=border_median(out))
    return out


def example_views(row, view, inference, t, epoch, windows):
    from PIL import Image
    with Image.open(paths.image_path(row['image_id'])) as im:
        image = im.convert('RGB')
    r = inference['render']
    if row['kind'] == 'crop':
        if row['box'][3] != image.height or row['box'][2] > image.width:
            raise ValueError(f'crop {row["id"]} does not fit its parent image')
        views, _ = render(image.crop(tuple(row['box'])), r, 'strip')
    elif view == 'strip':
        views, _ = render(image, r, 'strip')
    else:
        w = windows[row['id']]
        if [w['width'], w['height']] != [image.width, image.height]:
            raise ValueError(f'windows of {row["id"]} were made for another image size')
        views, _ = render(image, r, 'nine', w['windows'])
    seed, aug = t['seeds']['runtime'], t['augmentation']
    return [augment(v, f'{row["id"]}:view-{i}', epoch, seed, aug) for i, v in enumerate(views)]


def encode_example(processor, views, target, eos, context_limit, grid=28):
    """Prompt + answer tokens; the loss sees only the answer and the end token. Never truncates."""
    tokenizer = processor.tokenizer
    prompt = processor.apply_chat_template(conversation(len(views)), tokenize=False, add_generation_prompt=True)
    previous = tokenizer.padding_side
    tokenizer.padding_side = 'right'
    try:
        encoded = processor(images=list(views), text=[prompt], padding=True, truncation=False, return_tensors='pt')
    finally:
        tokenizer.padding_side = previous
    prefix = encoded['input_ids'][0][encoded['attention_mask'][0].bool()].tolist()
    if not isinstance(target, str) or not target:
        raise ValueError('empty or missing reference text')
    answer = tokenizer.encode(target, add_special_tokens=False)
    restored = tokenizer.decode(answer, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    if restored != target or set(answer) & set(tokenizer.all_special_ids):
        raise ValueError(f'the tokenizer does not reproduce the reference text exactly: {target!r}')
    suffix = answer + [eos]
    sequence = prefix + suffix
    if len(sequence) > context_limit:
        raise ValueError('prompt plus answer exceed the context limit; truncation is not allowed')
    sizes = encoded['image_sizes']
    if len(sizes) != len(views) or prefix.count(processor.image_token_id) != sum(
            (int(h) // grid) * (int(w) // grid) for h, w in sizes):
        raise ValueError('image placeholders do not match the processed image sizes')
    if [[int(h), int(w)] for h, w in sizes] != [[v.height, v.width] for v in views]:
        raise ValueError('the processor resized an image')
    ids = torch.tensor([sequence], dtype=torch.long)
    labels = torch.tensor([[-100] * len(prefix) + suffix], dtype=torch.long)
    return dict(pixel_values=encoded['pixel_values'], image_sizes=sizes, input_ids=ids,
                attention_mask=torch.ones_like(ids), labels=labels)


# ----------------------------------------------------------------------------------------------
# schedule and data order
# ----------------------------------------------------------------------------------------------


def make_schedule(rows, t):
    s = t['schedule']
    per_epoch = math.ceil(rows / s['effective_batch'])
    updates = per_epoch * s['epochs']
    return dict(rows=rows, epochs=s['epochs'], updates_per_epoch=per_epoch, updates=updates,
                warmup_updates=math.ceil(updates * s['warmup_ratio']), effective_batch=s['effective_batch'],
                micro_batch=s['micro_batch'])


def lr_multiplier(step, total, warmup):
    """Linear warmup from 0, then cosine decay to 0 at the last update."""
    if step < warmup:
        return step / warmup
    return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))


def epoch_order(count, seed, epoch):
    generator = torch.Generator()
    generator.manual_seed(seed + epoch)
    return torch.randperm(count, generator=generator).tolist()


def batch_rows(step, schedule, count, seed):
    """(epoch, row indices) of optimizer update `step` (0-based); the last batch of an epoch may be short."""
    per_epoch = schedule['updates_per_epoch']
    epoch, offset = step // per_epoch, (step % per_epoch) * schedule['effective_batch']
    indices = epoch_order(count, seed, epoch)[offset:offset + schedule['effective_batch']]
    if not indices:
        raise ValueError('empty update: schedule and rows disagree')
    return epoch, indices


# ----------------------------------------------------------------------------------------------
# model, loss and one update
# ----------------------------------------------------------------------------------------------


def component(name):
    if '.vision_encoder.' in name:
        return 'vision'
    if '.vision_projection.' in name:
        return 'projection'
    if '.language_model.' in name or name.endswith('lm_head.weight'):
        return 'language'
    raise ValueError(f'unclassified parameter: {name}')


def load_start_model(directory, inference, t, device='cuda:0'):
    from transformers import LightOnOcrConfig, LightOnOcrForConditionalGeneration
    cfg = LightOnOcrConfig.from_pretrained(str(directory), local_files_only=True)
    cfg.vision_config.image_size = inference['processor']['vision_image_size']
    model, info = LightOnOcrForConditionalGeneration.from_pretrained(
        str(directory), config=cfg, local_files_only=True, dtype=torch.float32,
        attn_implementation=t['attention'], output_loading_info=True)
    for key in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs'):
        if info.get(key):
            raise ValueError(f'incomplete start load: {key}={info[key]}')
    torch.manual_seed(t['seeds']['init'])  # nothing is newly initialised in a full fine-tune; kept for parity
    for name, p in model.named_parameters():
        component(name)
        p.requires_grad_(True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    if not model.is_gradient_checkpointing:
        raise RuntimeError('gradient checkpointing did not switch on')
    model = model.to(device)
    if any(p.device.type != 'cuda' or p.dtype != torch.float32 for p in model.parameters()):
        raise RuntimeError('expected float32 weights on the GPU')
    return model


def make_optimizer(model, t):
    o = t['optimizer']
    groups = {part: [] for part in COMPONENTS}
    for name, p in model.named_parameters():
        if p.requires_grad:
            groups[component(name)].append(p)
    rates = {'vision': o['learning_rate'], 'projection': o['projection_learning_rate'], 'language': o['learning_rate']}
    optimizer = torch.optim.AdamW([{'params': ps, 'lr': rates[part], 'component': part}
                                   for part, ps in groups.items() if ps],
                                  betas=tuple(o['betas']), eps=o['eps'], weight_decay=o['weight_decay'],
                                  foreach=False, fused=False)
    covered = {id(p) for g in optimizer.param_groups for p in g['params']}
    if covered != {id(p) for p in model.parameters() if p.requires_grad}:
        raise ValueError('the optimizer does not cover every trainable parameter exactly once')
    return optimizer


def to_device(batch, device='cuda:0'):
    return {k: v.to(device) if isinstance(v, torch.Tensor) and k != 'image_sizes' else v for k, v in batch.items()}


def input_embeddings(model, batch):
    """Token embeddings with the vision features placed at the image tokens; one checkpoint per image."""
    embeds = model.model.get_input_embeddings()(batch['input_ids'])
    features = []
    for index, size in enumerate(batch['image_sizes']):
        height, width = map(int, size)
        pixels = batch['pixel_values'][index:index + 1, :, :height, :width].contiguous()

        def encode(image, h=height, w=width):
            return model.model.get_image_features(pixel_values=image, image_sizes=[(h, w)],
                                                  return_dict=True).pooler_output[0]

        if model.training and torch.is_grad_enabled():
            features.append(activation_checkpoint(encode, pixels, use_reentrant=False, preserve_rng_state=True))
        else:
            features.append(encode(pixels))
    features = torch.cat(features, dim=0)
    mask = batch['input_ids'] == model.config.image_token_id
    if int(mask.sum()) != features.shape[0]:
        raise ValueError('vision features do not match the image placeholders')
    return embeds.masked_scatter(mask.unsqueeze(-1), features.to(embeds.dtype))


def answer_loss_sum(model, batch):
    """(summed cross-entropy over answer tokens, answer-token count)."""
    embeddings = input_embeddings(model, batch)
    hidden = model.model(inputs_embeds=embeddings, attention_mask=batch['attention_mask'], use_cache=False,
                         return_dict=True).last_hidden_state
    mask = batch['labels'][:, 1:] != -100
    count = int(mask.sum())
    if not count:
        raise ValueError('no answer tokens')
    logits = model.lm_head(hidden[:, :-1][mask]).float()
    return F.cross_entropy(logits, batch['labels'][:, 1:][mask], reduction='sum'), count


def optimizer_update(model, optimizer, scheduler, batches, t):
    tokens = sum(int((b['labels'][:, 1:] != -100).sum()) for b in batches)
    if not tokens:
        raise ValueError('no answer tokens in this update')
    optimizer.zero_grad(set_to_none=True)
    total = 0.0
    for cpu_batch in batches:
        batch = to_device(cpu_batch)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss, _ = answer_loss_sum(model, batch)
        if not torch.isfinite(loss):
            raise FloatingPointError('non-finite loss')
        (loss / tokens).backward()
        total += float(loss.detach())
        del batch, loss
    norms = {part: 0.0 for part in COMPONENTS}
    for name, p in model.named_parameters():
        if p.requires_grad and p.grad is not None:
            if not torch.isfinite(p.grad).all():
                raise FloatingPointError(f'non-finite gradient in {name}')
            norms[component(name)] += float(p.grad.detach().norm())
    grad_norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                                               t['optimizer']['gradient_clip'], error_if_nonfinite=True)
    rates = [g['lr'] for g in optimizer.param_groups]
    optimizer.step()
    scheduler.step()
    for state in optimizer.state.values():
        for key in ('exp_avg', 'exp_avg_sq'):
            if key in state and state[key].dtype != torch.float32:
                raise ValueError('optimizer moments are not float32')
    torch.cuda.synchronize()
    return dict(loss=total / tokens, answer_tokens=tokens, grad_norm=float(grad_norm), learning_rates=rates,
                gradient_norm_sum_by_component=norms, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved())


# ----------------------------------------------------------------------------------------------
# state digests, RNG and checkpoints
# ----------------------------------------------------------------------------------------------


def tensor_tree_digest(value):
    """SHA-256 over nested dicts/lists of tensors and plain values (tensor bytes, dtype and shape)."""
    h = hashlib.sha256()

    def add(item):
        if isinstance(item, torch.Tensor):
            x = item.detach().cpu().contiguous()
            h.update(f'tensor:{x.dtype}:{tuple(x.shape)}:'.encode())
            h.update(x.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(item, dict):
            h.update(b'{')
            for key in sorted(item, key=lambda k: (type(k).__name__, repr(k))):
                add(key)
                add(item[key])
            h.update(b'}')
        elif isinstance(item, (list, tuple)):
            h.update(type(item).__name__.encode() + b'[')
            for member in item:
                add(member)
            h.update(b']')
        else:
            h.update(repr(item).encode() + b';')

    add(value)
    return h.hexdigest()


def rng_state():
    s = np.random.get_state()
    return {'python': random.getstate(),
            'numpy': {'name': s[0], 'keys': torch.from_numpy(s[1].astype(np.int64)), 'position': int(s[2]),
                      'has_gauss': int(s[3]), 'cached_gaussian': float(s[4])},
            'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all()}


def restore_rng(state):
    python = state['python']
    random.setstate((python[0], tuple(python[1]), python[2]))
    n = state['numpy']
    np.random.set_state((n['name'], n['keys'].numpy().astype(np.uint32), n['position'], n['has_gauss'],
                         n['cached_gaussian']))
    torch.set_rng_state(state['torch'])
    torch.cuda.set_rng_state_all(state['cuda'])


def fsync_file(path):
    with open(path, 'rb') as f:
        os.fsync(f.fileno())


def fsync_dir(path):
    fd = os.open(path, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def checkpoint_dirs(run_dir):
    """checkpoint-<8 digits> folders, newest first (renamed or rejected folders never match)."""
    return sorted((p for p in run_dir.glob('checkpoint-*') if re.fullmatch(r'checkpoint-\d{8}', p.name)
                   and p.is_dir() and not p.is_symlink()), reverse=True)


def verify_checkpoint(path, binding_sha):
    """ready.json exists, names this run's binding, and every file matches its size and SHA-256."""
    ready = path / 'ready.json'
    if not ready.is_file():
        return None
    record = read_json(ready)
    if record.get('binding_sha256') != binding_sha or sorted(record.get('files', {})) != sorted(CHECKPOINT_FILES):
        return None
    for name, info in record['files'].items():
        f = path / name
        if f.is_symlink() or not f.is_file() or f.stat().st_size != info['bytes'] or sha256(f) != info['sha256']:
            return None
    return record


def save_checkpoint(run_dir, step, model, optimizer, scheduler, trainer_state, binding_sha, keep):
    from safetensors.torch import save_model
    final = run_dir / f'checkpoint-{step:08d}'
    if final.exists():
        if verify_checkpoint(final, binding_sha):
            return final
        os.replace(final, run_dir / f'{final.name}.rejected-{os.getpid()}-{time.time_ns()}')
    tmp = run_dir / f'.{final.name}.partial-{os.getpid()}'
    tmp.mkdir(parents=True)
    save_model(model, str(tmp / 'model.safetensors'))
    torch.save(optimizer.state_dict(), tmp / 'optimizer.pt')
    torch.save(scheduler.state_dict(), tmp / 'scheduler.pt')
    torch.save(rng_state(), tmp / 'rng.pt')
    write_json(tmp / 'trainer_state.json', trainer_state)
    files = {}
    for name in CHECKPOINT_FILES:
        fsync_file(tmp / name)
        files[name] = {'bytes': (tmp / name).stat().st_size, 'sha256': sha256(tmp / name)}
    write_json(tmp / 'ready.json', {'step': step, 'binding_sha256': binding_sha, 'files': files, 'written': now()})
    fsync_dir(tmp)
    os.replace(tmp, final)
    fsync_dir(run_dir)
    verified = [p for p in checkpoint_dirs(run_dir) if verify_checkpoint(p, binding_sha)]
    for old in verified[keep:]:
        for f in old.iterdir():
            f.unlink()
        old.rmdir()
    return final


def load_checkpoint(path, model, optimizer, scheduler):
    from safetensors.torch import load_model
    missing, unexpected = load_model(model, str(path / 'model.safetensors'), strict=True, device='cuda:0')
    if missing or unexpected:
        raise ValueError(f'checkpoint does not fit the model: {missing} {unexpected}')
    optimizer.load_state_dict(torch.load(path / 'optimizer.pt', map_location='cpu', weights_only=True))
    scheduler.load_state_dict(torch.load(path / 'scheduler.pt', map_location='cpu', weights_only=True))
    restore_rng(torch.load(path / 'rng.pt', map_location='cpu', weights_only=True))
    return read_json(path / 'trainer_state.json')


def fingerprint(model, optimizer, scheduler, step, losses):
    """Digests that must agree between an uninterrupted run and a stopped-and-resumed one."""
    out = dict(model=lighton_model.state_digest(model.state_dict()),
               optimizer=tensor_tree_digest(optimizer.state_dict()),
               scheduler=tensor_tree_digest(scheduler.state_dict()),
               rng=tensor_tree_digest(rng_state()), step=step,
               losses=canonical_hash([{k: v[k] for k in ('loss', 'answer_tokens', 'grad_norm', 'learning_rates', 'rows')}
                                      for v in losses]))
    out['all'] = canonical_hash(out)
    return out


# ----------------------------------------------------------------------------------------------
# endpoint export and held-out evaluation
# ----------------------------------------------------------------------------------------------


def safetensors_tensor_digest(directory):
    out = {}
    for shard in sorted(Path(directory).glob('*.safetensors')):
        with open(shard, 'rb') as f:
            n = struct.unpack('<Q', f.read(8))[0]
            header = json.loads(f.read(n))
            base = 8 + n
            for name, info in sorted(header.items()):
                if name == '__metadata__':
                    continue
                start, end = info['data_offsets']
                f.seek(base + start)
                remaining, h = end - start, hashlib.sha256()
                while remaining:
                    block = f.read(min(remaining, 8 << 20))
                    h.update(block)
                    remaining -= len(block)
                out[name] = [info['dtype'], info['shape'], h.hexdigest()]
    return len(out), hashlib.sha256(json.dumps(out, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def export_endpoint(run_dir, step, model, processor, schedule, binding_sha):
    """Write endpoints/step-<step>/ in the inference package format; returns (directory, package entry)."""
    final = run_dir / 'endpoints' / f'step-{step:08d}'
    state_sha = lighton_model.state_digest(model.state_dict())
    if final.exists():
        entry = read_json(final / 'package.json')
        if entry.get('state_sha256') == state_sha and entry.get('binding_sha256') == binding_sha:
            lighton_model.verify_package(final, entry)
            return final, entry
        os.replace(final, final.with_name(f'{final.name}.rejected-{os.getpid()}-{time.time_ns()}'))
    tmp = final.with_name(f'.{final.name}.partial-{os.getpid()}')
    tmp.mkdir(parents=True)
    training = model.training
    model.eval()
    try:
        model.save_pretrained(str(tmp), safe_serialization=True, max_shard_size='2GB')
        processor.save_pretrained(str(tmp))
    finally:
        model.train(training)
    files = {}
    for path in sorted(tmp.iterdir()):
        fsync_file(path)
        files[path.name] = {'bytes': path.stat().st_size, 'sha256': sha256(path)}
    tensors, tensor_sha = safetensors_tensor_digest(tmp)
    entry = dict(files=files, bytes=sum(f['bytes'] for f in files.values()), tensors=tensors, tensor_sha256=tensor_sha,
                 state_sha256=state_sha, step=step, schedule_updates=schedule['updates'],
                 complete_schedule=step == schedule['updates'], binding_sha256=binding_sha, written=now())
    write_json(tmp / 'package.json', entry)
    fsync_dir(tmp)
    os.replace(tmp, final)
    fsync_dir(final.parent)
    return final, entry


def reader_around(model, processor, recipe):
    """A Reader (inference decode code) that wraps an in-memory model instead of loading a package."""
    reader = lighton_model.Reader.__new__(lighton_model.Reader)
    reader.recipe, reader.device, reader.processor, reader.model = recipe, 'cuda:0', processor, model
    reader.eos = processor.tokenizer.convert_tokens_to_ids(lighton_model.END_OF_ANSWER)
    reader.state_checked, reader.load_seconds = False, 0.0
    return reader


def decode_heldout(reader, ids, view, inference, windows, label, log, work_path, binding, reuse):
    """Decode `ids` with the inference reader: beam pass, then the greedy repair for unfinished answers.

    Unlike the reader step (which refuses to write any output then), a row that is still unfinished after
    the repair is kept with its repair text and listed as unresolved, so a training run is never lost to
    one runaway answer. Finished rows go to a work file bound to `binding` (resumable)."""
    inputs_of = (lambda w: (lambda i: lighton_predict.row_input(view, i, w)))(windows)
    work = lighton_predict.WorkFile(work_path, force=not reuse)
    results, unresolved, seconds, decoded = {}, [], 0.0, 0
    log.begin(label, len(ids))
    for row_id in ids:
        row_binding = canonical_hash(dict(binding=binding, input=inputs_of(row_id)))
        result = work.get('row', row_id, row_binding)
        if result is None:
            started = time.monotonic()
            views = lighton_predict.views_for(row_id, view, inference, inputs_of(row_id))
            result = reader.read(views)
            if result['needs_repair']:
                fixed = reader.repair(views)
                result = dict(result, text=fixed['text'], repaired=True, repair_raw=fixed['raw'],
                              repair_generated_tokens=fixed['generated_tokens'], repair_capped=fixed['capped'],
                              repair_guard_changed=fixed['guard_changed'], unresolved=fixed['needs_repair'])
            result['seconds'] = round(time.monotonic() - started, 3)
            seconds += result['seconds']
            decoded += 1
            work.add('row', row_id, row_binding, result)
        results[row_id] = result
        if result.get('unresolved'):
            unresolved.append(row_id)
        log.peak_gpu_memory = torch.cuda.max_memory_reserved()
        log.advance()
    work.path.unlink(missing_ok=True)
    return results, unresolved, seconds, decoded


def teacher_forced_losses(model, processor, ids, view, inference, t, windows):
    """Mean answer-token loss per row (no augmentation, no gradients): an identity check between models."""
    targets = dict(data.train_rows())
    eos = processor.tokenizer.convert_tokens_to_ids(lighton_model.END_OF_ANSWER)
    out = {}
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        for i in ids:
            row = dict(id=i, text=targets[i], kind='line', image_id=i, box=None)
            views = example_views(row, view, inference, t, 0, windows)
            batch = to_device(encode_example(processor, views, targets[i], eos, inference['decode']['context_limit'],
                                             inference['render']['grid']))
            loss, count = answer_loss_sum(model, batch)
            out[i] = float(loss) / count
    return out


def heldout_ids(args):
    """Fold K's held-out rows decoded at the end of a run: all of them, or the first --eval-rows."""
    ids = data.fold_ids(args.fold)
    return ids if args.eval_rows is None else ids[:args.eval_rows]


def check_eval_inputs(args, view):
    """Fail before training when the held-out decode at the end could not run: nine-view rows need step 02's
    verified word cuts (cuts/oof.jsonl and its stamp), read with the loader and geometry evaluate() uses."""
    ids = heldout_ids(args)
    if view != 'nine' or not ids:
        return
    try:
        windows, _ = lighton_predict.load_windows(args.release, 'oof', smoke=False)
        for row_id in ids:
            lighton_predict.row_input(view, row_id, windows)
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(f"error: the held-out decode at the end needs step 02's word cuts of fold {args.fold}'s "
                         f"held-out rows ({error}); run bash scripts/02_cuts.sh --release {args.release} --gpus <id> "
                         '--rows oof first, or pass --eval-rows 0 to skip the held-out decode') from None


def evaluate(run_dir, endpoint_dir, entry, args, view, inference, t, in_memory, log):
    """Reload the package with the inference loader and check it against the in-memory model (decoded text,
    raw text, token counts and teacher-forced losses on the first two held-out rows), then decode fold K's
    held-out rows (all, or the first --eval-rows) with the inference policy and score them."""
    from common.metrics import score
    targets = dict(data.train_rows())
    ids = heldout_ids(args)
    if not ids:
        return None
    windows, source = {}, None
    if view == 'nine':
        windows, source = lighton_predict.load_windows(args.release, 'oof', smoke=False)
    compare_ids = ids[:2]
    binding = canonical_hash(dict(state_sha256=entry['state_sha256'], view=view, windows=source))
    before, _, _, _ = decode_heldout(in_memory, compare_ids, view, inference, windows, 'compare (in memory)', log,
                                     run_dir / 'work-compare.jsonl', binding, reuse=False)
    losses_before = teacher_forced_losses(in_memory.model, in_memory.processor, compare_ids, view, inference, t,
                                          windows)
    in_memory.model.cpu()
    in_memory.model = None
    gc.collect()
    torch.cuda.empty_cache()
    reader = lighton_model.Reader(endpoint_dir, entry, inference)
    losses_after = teacher_forced_losses(reader.model, reader.processor, compare_ids, view, inference, t, windows)
    results, unresolved, seconds, decoded = decode_heldout(reader, ids, view, inference, windows, 'held-out decode',
                                                           log, run_dir / 'work-heldout.jsonl', binding, reuse=True)
    keys = ('text', 'raw', 'generated_tokens', 'repair_raw', 'repair_generated_tokens')
    same_text = all(results[i].get(k) == before[i].get(k) for i in compare_ids for k in keys)
    same_loss = losses_before == losses_after
    write_csv(run_dir / 'heldout.csv', ['ID', 'text'], [[i, results[i]['text']] for i in ids])
    report = dict(rows=len(ids), complete=len(ids) == len(data.fold_ids(args.fold)), fold=args.fold,
                  endpoint=os.path.relpath(endpoint_dir, paths.ROOT), state_sha256=entry['state_sha256'],
                  state_checked_on_load=reader.state_checked, load_seconds=round(reader.load_seconds, 1),
                  rows_decoded_now=decoded, seconds_per_row=round(seconds / decoded, 3) if decoded else None,
                  reload_matches_in_memory=dict(rows=compare_ids, decode_equal=same_text, loss_equal=same_loss,
                                                losses_in_memory=losses_before, losses_reloaded=losses_after,
                                                texts=[before[i]['text'] for i in compare_ids]),
                  score=score([targets[i] for i in ids], [results[i]['text'] for i in ids]),
                  repaired_rows=[i for i in ids if results[i].get('repaired')], unresolved_rows=unresolved,
                  deployable=not unresolved, score_includes_unresolved_rows=bool(unresolved),
                  guarded_rows=[i for i in ids if results[i]['guard_changed']],
                  peak_gpu_memory_bytes=torch.cuda.max_memory_reserved(),
                  csv_sha256=sha256(run_dir / 'heldout.csv'), windows=source, written=now())
    write_json(run_dir / 'heldout.json', report)
    del reader
    gc.collect()
    torch.cuda.empty_cache()
    if not (same_text and same_loss):
        raise RuntimeError('the reloaded package does not reproduce the in-memory model exactly')
    return report


# ----------------------------------------------------------------------------------------------
# the run
# ----------------------------------------------------------------------------------------------


class Run:
    def __init__(self, args):
        self.args = args
        self.role, self.view = args.role, ROLES[args.role]
        self.t, self.inference, self.recipe_sha = load_training_recipe(args.role)
        self.start_dir, self.start = start_package(args.role, self.t)
        self.rows, self.bank_source = training_rows(args.release, args.fold, self.t)
        self.windows, self.window_source = {}, None
        if self.view == 'nine':
            self.windows, self.window_source = line_windows(args.release, self.rows, args.align_from)
            if self.bank_source and self.bank_source['alignment_sha256'] != self.window_source['jsonl_sha256']:
                raise SystemExit('error: the crop bank was made from another alignment than the nine-view windows')
        self.schedule = make_schedule(len(self.rows), self.t)
        self.binding = dict(role=self.role, fold=args.fold, recipe_sha256=self.recipe_sha,
                            start=dict(name=self.start['name'], tensor_sha256=self.start['tensor_sha256']),
                            rows_sha256=canonical_hash([[r['id'], r['text'], r['kind'], r['image_id'], r['box']]
                                                        for r in self.rows]),
                            crops=self.bank_source, windows=self.window_source, schedule=self.schedule,
                            code_sha256=code_sha256())
        self.binding_sha = canonical_hash(self.binding)
        self.run_dir = paths.run_dir(args.release) / 'train' / f'{self.role}_f{args.fold}'
        self.end_step = args.max_steps or self.schedule['updates']
        if not 1 <= self.end_step <= self.schedule['updates']:
            raise SystemExit(f'error: --max-steps must be between 1 and {self.schedule["updates"]}')
        self.stop_requested = False

    # -------------------------------------------------------------------- folders and telemetry
    def prepare_dir(self):
        self.run_dir.parent.mkdir(parents=True, exist_ok=True)
        self.lock = open(self.run_dir.parent / f'.{self.run_dir.name}.lock', 'a')
        try:
            fcntl.flock(self.lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f'error: another process is training into {self.run_dir}')
        if self.args.force and self.run_dir.exists():
            moved = self.run_dir.with_name(f'{self.run_dir.name}.replaced-{datetime.now().strftime("%Y%m%dT%H%M%S")}')
            os.replace(self.run_dir, moved)
            print(f'previous run folder kept as {moved.name}', flush=True)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        for stale in list(self.run_dir.glob('.checkpoint-*.partial-*')) + list(self.run_dir.glob('endpoints/.step-*.partial-*')):
            for f in stale.iterdir():  # an unfinished write of an earlier process (the folder lock is ours)
                f.unlink()
            stale.rmdir()
        existing = checkpoint_dirs(self.run_dir)
        if existing and not self.args.resume:
            raise SystemExit(f'error: {self.run_dir} already holds checkpoints; pass --resume to continue it '
                             'or --force to start over (the old folder is kept under a new name)')
        write_json(self.run_dir / 'binding.json', dict(self.binding, binding_sha256=self.binding_sha))

    def telemetry(self, record):
        with open(self.run_dir / 'telemetry.jsonl', 'a', encoding='utf-8') as f:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')
            f.flush()
            os.fsync(f.fileno())

    def summary(self, **fields):
        path = self.run_dir / 'summary.json'
        record = read_json(path) if path.exists() else {}
        record.update(fields, binding_sha256=self.binding_sha, updated=now())
        write_json(path, record)
        return record

    def completed(self):
        """True when an earlier process already finished this exact request (same binding and end step)."""
        path = self.run_dir / 'summary.json'
        if not path.exists() or self.args.force:
            return False
        s = read_json(path)
        if s.get('binding_sha256') != self.binding_sha or s.get('status') not in ('completed', 'stopped_at_max_steps'):
            return False
        if s.get('step') != self.end_step or not s.get('endpoint'):
            return False
        if s.get('evaluation_rows_requested') != self.args.eval_rows:
            return False
        try:
            entry = read_json(paths.ROOT / s['endpoint'] / 'package.json')
            lighton_model.verify_package(paths.ROOT / s['endpoint'], entry)
        except (OSError, ValueError, KeyError):
            return False
        return True

    # -------------------------------------------------------------------- batches
    def build_update(self, step):
        epoch, indices = batch_rows(step, self.schedule, len(self.rows), self.t['seeds']['data_order'])
        chosen = [self.rows[i] for i in indices]
        eos = self.processor.tokenizer.convert_tokens_to_ids(lighton_model.END_OF_ANSWER)
        batches = []
        for row in chosen:
            views = example_views(row, self.view, self.inference, self.t, epoch, self.windows)
            batches.append(encode_example(self.processor, views, row['text'], eos,
                                          self.inference['decode']['context_limit'],
                                          self.inference['render']['grid']))
        return epoch, [r['id'] for r in chosen], batches

    # -------------------------------------------------------------------- main loop
    def health(self, session, before):
        finite = all(math.isfinite(v['loss']) and math.isfinite(v['grad_norm']) for v in session)
        nonzero = [v for v in session if any(r > 0 for r in v['learning_rates'])]
        after = tensor_tree_digest({n: p for n, p in self.model.named_parameters() if p.requires_grad})
        changed = after != before
        record = dict(at=now(), updates_checked=len(session), finite_loss_and_grad=finite, nonzero_lr_updates=len(nonzero),
                      trainable_weights_changed=changed, losses=[v['loss'] for v in session],
                      grad_norms=[v['grad_norm'] for v in session])
        record['status'] = 'PASS' if finite and (changed or not nonzero) and (nonzero or self.step <= 1) else 'FAIL'
        write_json(self.run_dir / f'health-{os.getpid()}.json', record)
        print(f'health after {len(session)} updates of this process: {record["status"]} '
              f'(losses {[round(x, 4) for x in record["losses"]]}, weights changed {changed})', flush=True)
        if record['status'] != 'PASS':
            raise RuntimeError(f'early health check failed: {record}')
        return record

    def trainer_state(self, epoch):
        return dict(step=self.step, epoch=epoch, losses=self.losses, schedule=self.schedule, scaler=None,
                    scaler_note='bfloat16 autocast needs no loss scaling', binding_sha256=self.binding_sha,
                    written=now())

    def finish(self, status, report):
        """Commit verified completion before removing recovery checkpoints."""
        self.summary(status=status, step=self.step, ended=now(), checkpoints_removed_after_completion=[],
                     evaluation=report and dict(
            rows=report['rows'], complete=report['complete'], score=report['score'],
            unresolved_rows=len(report['unresolved_rows']), deployable=report['deployable'],
            reload_decode_equal=report['reload_matches_in_memory']['decode_equal'],
            reload_loss_equal=report['reload_matches_in_memory']['loss_equal']))
        removed = []
        if status == 'completed':
            for path in checkpoint_dirs(self.run_dir):
                size = sum(f.stat().st_size for f in path.iterdir())
                for f in path.iterdir():
                    f.unlink()
                path.rmdir()
                removed.append(dict(checkpoint=path.name, bytes=size))
        self.summary(checkpoints_removed_after_completion=removed)

    def run(self, log):
        args, t = self.args, self.t
        self.prepare_dir()
        lighton_model.configure_runtime(self.inference['determinism']['cpu_threads'])
        seed = t['seeds']['runtime']
        random.seed(seed)
        np.random.seed(seed % 2**32)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        self.processor = lighton_model.load_processor(self.start_dir, self.inference)
        self.model = load_start_model(self.start_dir, self.inference, t)
        self.optimizer = make_optimizer(self.model, t)
        total, warmup = self.schedule['updates'], self.schedule['warmup_updates']
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lambda s: lr_multiplier(s, total, warmup))
        self.step, self.losses, resumed_from = 0, [], None
        if args.resume:
            for path in checkpoint_dirs(self.run_dir):
                if verify_checkpoint(path, self.binding_sha):
                    state = load_checkpoint(path, self.model, self.optimizer, self.scheduler)
                    self.step, self.losses, resumed_from = state['step'], list(state['losses']), state['step']
                    print(f'resumed from {path.name} (update {self.step} of {total})', flush=True)
                    break
                print(f'skipping {path.name}: not a verified checkpoint of this run', flush=True)
            else:
                raise SystemExit(f'error: --resume found no verified checkpoint in {self.run_dir}')
        if self.step > self.end_step:
            raise SystemExit(f'error: the newest checkpoint is at update {self.step}, beyond --max-steps {self.end_step}')
        load_seconds = time.monotonic() - started
        self.summary(status='running', step=self.step, total_updates=total, end_step=self.end_step, pid=os.getpid(),
                     resumed_from=resumed_from, rows=len(self.rows), load_seconds=round(load_seconds, 1),
                     evaluation_rows_requested=args.eval_rows)
        print(f'{self.role} f{args.fold}: {len(self.rows)} training rows ({sum(r["kind"] == "crop" for r in self.rows)} crops), '
              f'{total} updates ({warmup} warmup), start update {self.step}, stop at {self.end_step}; '
              f'loaded in {load_seconds:.1f}s', flush=True)
        previous = signal.signal(signal.SIGTERM, self._on_sigterm)
        self.model.train()
        before = tensor_tree_digest({n: p for n, p in self.model.named_parameters() if p.requires_grad})
        session, epoch, start_step = [], 0, self.step
        log.begin(f'train f{args.fold}', self.end_step - self.step)
        pool = ThreadPoolExecutor(max_workers=1)
        pending = pool.submit(self.build_update, self.step) if self.step < self.end_step else None
        try:
            while self.step < self.end_step:
                epoch, row_ids, batches = pending.result()
                if self.step + 1 < self.end_step:
                    pending = pool.submit(self.build_update, self.step + 1)
                update_started = time.monotonic()
                values = optimizer_update(self.model, self.optimizer, self.scheduler, batches, t)
                self.step += 1
                values.update(step=self.step, epoch=epoch, rows=row_ids, seconds=round(time.monotonic() - update_started, 3))
                self.losses.append({k: values[k] for k in ('loss', 'answer_tokens', 'grad_norm', 'learning_rates', 'rows')})
                session.append(values)
                self.telemetry(dict(values, at=now()))
                log.peak_gpu_memory = torch.cuda.max_memory_reserved()
                log.advance()
                print(f'update {self.step}/{total} epoch {epoch} loss {values["loss"]:.4f} grad {values["grad_norm"]:.3f} '
                      f'lr {values["learning_rates"][0]:.3e} tokens {values["answer_tokens"]} {values["seconds"]:.1f}s', flush=True)
                del batches
                done = self.step - start_step
                if done == min(3, self.end_step - start_step) or (self.stop_requested and done < 3):
                    self.health(session, before)
                if (done == 3 or self.step % t['checkpoint_every'] == 0 or self.step == self.end_step
                        or self.stop_requested):
                    saved = save_checkpoint(self.run_dir, self.step, self.model, self.optimizer, self.scheduler,
                                            self.trainer_state(epoch), self.binding_sha, t['keep_checkpoints'])
                    print(f'checkpoint {saved.name} written and verified', flush=True)
                if self.stop_requested and self.step < self.end_step:
                    self.summary(status='interrupted', step=self.step, ended=now(),
                                 fingerprint=fingerprint(self.model, self.optimizer, self.scheduler, self.step, self.losses))
                    print(f'stopped on request after update {self.step}; resume with --resume', flush=True)
                    return EXIT_INTERRUPTED
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
            signal.signal(signal.SIGTERM, previous)
        self.model.zero_grad(set_to_none=True)
        prints = fingerprint(self.model, self.optimizer, self.scheduler, self.step, self.losses)
        train_seconds = time.monotonic() - started
        peak = dict(allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())
        status = 'completed' if self.step == total else 'stopped_at_max_steps'
        endpoint_dir, entry = export_endpoint(self.run_dir, self.step, self.model, self.processor, self.schedule,
                                              self.binding_sha)
        print(f'endpoint {os.path.relpath(endpoint_dir, paths.ROOT)} written ({entry["bytes"]:,} bytes, '
              f'{entry["tensors"]} tensors)', flush=True)
        self.summary(status='exported', step=self.step, fingerprint=prints, seconds=round(train_seconds, 1),
                     peak_training_gpu_memory=peak, endpoint=os.path.relpath(endpoint_dir, paths.ROOT),
                     package_state_sha256=entry['state_sha256'])
        self.model.zero_grad(set_to_none=True)
        del self.optimizer, self.scheduler
        self.model.eval()
        gc.collect()
        torch.cuda.empty_cache()
        in_memory = reader_around(self.model, self.processor, self.inference)
        self.model = None
        report = evaluate(self.run_dir, endpoint_dir, entry, args, self.view, self.inference, t, in_memory, log)
        # Commit completion while recovery state still exists. A stop during cleanup must never make a
        # verified completed run look unfinished after its last checkpoint has been removed.
        self.finish(status, report)
        print(f'{self.role} f{args.fold}: {status} at update {self.step}; held-out '
              f'{report and report["rows"]} rows, similarity {report and round(report["score"]["similarity"], 6)}',
              flush=True)
        return 0

    def _on_sigterm(self, signum, frame):
        if self.stop_requested:
            raise KeyboardInterrupt('second stop request')
        self.stop_requested = True
        print('stop requested: finishing the current update, then saving a checkpoint', flush=True)


def main(argv=None):
    from common.cli import step_parser
    from common.progress import StepLog
    p = step_parser('Train one fold of a LightOnOCR-2 reader from the public base.')
    p.add_argument('--role', required=True, choices=sorted(ROLES))
    p.add_argument('--fold', type=int, required=True, help='held-out fold (0-4)')
    p.add_argument('--max-steps', type=int, default=None, help='stop after this many updates (bounded tests)')
    p.add_argument('--resume', action='store_true', help='continue from the newest verified checkpoint')
    p.add_argument('--eval-rows', type=int, default=None, help='decode only the first N held-out rows at the end')
    p.add_argument('--align-from', default=None, help="aligner output of another release's run folder (a name)")
    args = p.parse_args(argv)
    if args.limit is not None:
        p.error('--limit has no meaning for training; use --max-steps for a bounded run')
    if args.ids is not None:
        p.error('--ids has no meaning for training')
    if args.fold not in data.FOLDS:
        p.error('--fold must be one of 0-4')
    if args.max_steps is not None and args.max_steps < 1:
        p.error('--max-steps must be at least 1')
    if args.eval_rows is not None and args.eval_rows < 0:
        p.error('--eval-rows must be 0 or more')
    if not torch.cuda.is_available():
        p.error('no GPU visible: pass --gpus to the training script')
    run = Run(args)
    if run.completed():
        print(f'{run.role} f{args.fold}: already finished at update {run.end_step} with this exact setup; '
              'nothing to do (use --force to start over)', flush=True)
        return 0
    extra = dict(role=run.role, fold=args.fold, run_dir=str(run.run_dir), binding_sha256=run.binding_sha,
                 schedule=run.schedule, max_steps=args.max_steps, resume=args.resume)
    with StepLog(args.release, f'train_{run.role}_f{args.fold}', packages=PACKAGES, extra=extra) as log:
        check_eval_inputs(args, run.view)  # before any update: the end of the run must not fail on a missing input
        code = run.run(log)
        log.metric(exit_code=code)
        if code == EXIT_INTERRUPTED:  # leave the step log through the exit, so it never records the stop as completed
            raise SystemExit(code)
    return code


if __name__ == '__main__':
    sys.exit(main())
