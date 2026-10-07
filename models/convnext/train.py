"""Training for the ConvNeXt-large CTC reader, and the training loop shared with the cut models.

    python -m models.convnext.train --release <name> --fold K [--max-steps N] [--resume] [--force]

Fold K trains on the labelled rows of the other four folds and is checked on fold K's rows at the
end. Training starts from the pinned public base ``timm/convnext_large.fb_in22k_ft_in1k``
(``weights/upstream/``); the stem is adapted to one input channel by timm and every head is
initialised by PyTorch's defaults under the recipe seed. Settings: ``training`` in
``configs/recipes/convnext_large.yaml``.

Outputs, under ``outputs/runs/<release>/train/convnext_large_f<K>/``:
  checkpoint-<step>/   full state (raw and EMA weights, optimizer, schedule, RNG, data order) +
                       ready.json binding every file by SHA-256; the newest two are kept
  endpoint/            model_ema.safetensors + config.json (loadable by load_reader) + training.json
  telemetry.jsonl      one line per optimizer step; summary.json at every stop

The loop (``run_training``) is deterministic for a given recipe: the batch order of epoch e is a
seeded permutation of width-sorted batches, augmentation is keyed by (seed, row, epoch), random draws
inside step s (dropout) are keyed by (seed, s), and checkpoints restore every other state, so
``--resume`` continues exactly as an uninterrupted run would. With ``deterministic: true`` in the
recipe, PyTorch's deterministic mode raises an error on any GPU operation without a deterministic
implementation instead of running it.
``--max-steps N`` stops after N optimizer steps of the full schedule (bounded tests). When the
newest verified checkpoint is already at the requested end but the end of the run did not finish
(no verified ``endpoint/`` for that checkpoint, or no ``summary-<step>.json``), ``--resume`` loads
that checkpoint and redoes only the end: endpoint export with its reload check, then the held-out
diagnostics of a complete run and the summary. When the end already finished it reports that
there is nothing to do.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import signal
import sys
import time

os.environ.setdefault('HF_HUB_OFFLINE', '1')

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
import yaml  # noqa: E402

from common import data, paths  # noqa: E402
from common.io import read_json, sha256, write_json  # noqa: E402
from common.progress import now  # noqa: E402
from models.convnext import model as lib  # noqa: E402
from models.convnext.codec import Codec, greedy_decode  # noqa: E402

RECIPE = paths.CONFIGS / 'recipes' / 'convnext_large.yaml'
PACKAGES = ('torch', 'torchvision', 'timm', 'numpy', 'pillow', 'safetensors', 'opencv-python-headless')
CHECKPOINT_FILES = ('model_raw.safetensors', 'model_ema.safetensors', 'optimizer.pt', 'rng.json',
                    'rng.safetensors', 'trainer_state.json')


# ----------------------------------------------------------------------------------------------
# small deterministic helpers
# ----------------------------------------------------------------------------------------------


def deterministic_key(seed, *parts):
    """64-bit integer from sha256('seed|part|part...'), the same in every process."""
    material = '|'.join([str(seed), *[str(p) for p in parts]]).encode('utf-8')
    return int(hashlib.sha256(material).hexdigest()[:16], 16)


def canonical_sha256(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(',', ':')).encode('utf-8')).hexdigest()


def build_width_batches(widths, width_budget, max_batch, quantum=4):
    """Width-sorted batches: close a batch when one more row would make ``widest * rows`` exceed
    the budget or the row cap; closed batches are cut to a multiple of ``quantum`` rows and the
    rest carries over."""
    order = sorted(range(len(widths)), key=lambda i: (int(widths[i]), i))
    batches, current = [], []
    for index in order:
        widest = max([int(widths[i]) for i in current] + [int(widths[index])])
        if current and (widest * (len(current) + 1) > width_budget or len(current) >= max_batch):
            close = len(current) if len(current) < quantum else (len(current) // quantum) * quantum
            batches.append(current[:close])
            current = current[close:]
        current.append(index)
    if current:
        batches.append(current)
    return batches


def plan_epoch(widths, *, seed, epoch, width_budget, max_batch, quantum=4):
    """``(batches, permutation_sha256)``: the width batches in a seeded order for this epoch."""
    batches = build_width_batches(widths, width_budget, max_batch, quantum)
    order = np.random.default_rng(deterministic_key(seed, 'epoch', epoch)).permutation(len(batches))
    batches = [batches[i] for i in order]
    return batches, canonical_sha256([[int(i) for i in b] for b in batches])


def warmup_steps(total_steps, rule):
    if rule == 'max(50, total_steps // 20)':
        return max(50, total_steps // 20)
    raise ValueError(f'unknown warmup rule {rule!r}')


def cosine_lr(step, total_steps, base_lr, warmup):
    if step < warmup:
        return base_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, total_steps - warmup)
    return 0.5 * base_lr * (1.0 + math.cos(math.pi * min(1.0, progress)))


class EmaShadow:
    """Float32 exponential moving average of the trainable parameters."""

    def __init__(self, model, decay):
        self.decay = float(decay)
        self.shadow = {n: p.detach().clone().float() for n, p in model.named_parameters() if p.requires_grad}

    def update(self, model):
        import torch

        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if name in self.shadow:
                    self.shadow[name].lerp_(parameter.detach().float(), 1.0 - self.decay)

    def state_dict(self, model):
        state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        for name, value in self.shadow.items():
            state[name] = value.to(state[name].dtype)
        return state

    def load(self, state):
        for name in self.shadow:
            self.shadow[name] = state[name].detach().clone().float().to(self.shadow[name].device)


def parameter_probe(model):
    return float(sum(p.detach().float().abs().sum().item() for p in model.parameters() if p.requires_grad))


def edit_distance(a, b):
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            current[j] = min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (x != y))
        previous = current
    return previous[-1]


# ----------------------------------------------------------------------------------------------
# images
# ----------------------------------------------------------------------------------------------


class StripCache:
    """uint8 strips at the model height (bicubic, aspect kept, squeezed to the width cap, never
    cropped), decoded once on first use; widths come from the image headers without decoding."""

    def __init__(self, ids, geometry, workers=4):
        self.height = int(geometry['target_height'])
        self.cap = int(geometry['width_cap'])
        self.sizes = {i: lib.image_size(paths.image_path(i)) for i in ids}
        self.widths = {i: lib.resized_width(w, h, self.height, self.cap) for i, (w, h) in self.sizes.items()}
        self._items, self._pending = {}, {}
        self._pool = ThreadPoolExecutor(max_workers=max(1, int(workers)))

    def decode(self, row_id):
        with Image.open(paths.image_path(row_id)) as image:
            image = image.convert('L')
            resized = image.resize((self.widths[row_id], self.height), Image.Resampling.BICUBIC)
            return np.asarray(resized, dtype=np.uint8)

    def prefetch(self, ids):
        for i in ids:
            if i not in self._items and i not in self._pending:
                self._pending[i] = self._pool.submit(self.decode, i)

    def get(self, row_id):
        if row_id not in self._items:
            future = self._pending.pop(row_id, None)
            self._items[row_id] = future.result() if future is not None else self.decode(row_id)
        return self._items[row_id]

    def source_size(self, row_id):
        return self.sizes[row_id]

    def close(self):
        self._pool.shutdown(wait=True)


def _roll(rng, spec):
    return spec is not None and rng.random() < float(spec.get('probability', 0.0))


def _uniform(rng, spec):
    return float(rng.uniform(float(spec['minimum']), float(spec['maximum'])))


AUGMENTATION_KEYS = ('first_epoch_unaugmented', 'stretch', 'contrast', 'brightness', 'gaussian_noise_std')


def augment_strip(image, *, seed, row_id, epoch, recipe):
    """Reader augmentation: horizontal stretch, then contrast, brightness and Gaussian noise.

    All draws come from one generator keyed by (seed, row, epoch), in this order: stretch roll and
    factor; contrast roll and factor; brightness roll and factor; noise roll, noise level, noise.
    Any other augmentation setting is refused.
    """
    import cv2

    unknown = sorted(set(recipe) - set(AUGMENTATION_KEYS))
    if unknown:
        raise ValueError(f'augmentation settings {unknown} are not implemented for readers '
                         f'(implemented: {", ".join(AUGMENTATION_KEYS)})')
    if epoch == 0 and recipe.get('first_epoch_unaugmented', True):
        return image
    rng = np.random.default_rng(deterministic_key(seed, row_id, epoch))
    if _roll(rng, recipe.get('stretch')):
        width = int(round(image.shape[1] * _uniform(rng, recipe['stretch'])))
        image = cv2.resize(image, (max(8, width), image.shape[0]), interpolation=cv2.INTER_LINEAR)
    array = image.astype(np.float32)
    if _roll(rng, recipe.get('contrast')):
        array = (array - 128.0) * _uniform(rng, recipe['contrast']) + 128.0
    if _roll(rng, recipe.get('brightness')):
        array = array * _uniform(rng, recipe['brightness'])
    noise = recipe.get('gaussian_noise_std')
    if _roll(rng, noise):
        array = array + rng.normal(0.0, rng.uniform(0.0, float(noise['maximum'])), size=array.shape)
    return np.ascontiguousarray(np.clip(array, 0, 255).astype(np.uint8))


# ----------------------------------------------------------------------------------------------
# checkpoints
# ----------------------------------------------------------------------------------------------


def capture_rng():
    import torch

    py = random.getstate()
    kind, keys, pos, has_gauss, cached = np.random.get_state()
    state = dict(python=[py[0], list(py[1]), py[2]], numpy=[kind, keys.tolist(), int(pos), int(has_gauss),
                                                          float(cached)])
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
    checks = dict(python=random.getstate()[1] == tuple(py[1]),
                  torch_cpu=bool(torch.equal(torch.get_rng_state(), tensors['torch_cpu'])))
    if 'torch_cuda' in tensors and torch.cuda.is_available():
        checks['torch_cuda'] = bool(torch.equal(torch.cuda.get_rng_state().cpu(), tensors['torch_cuda'].cpu()))
    return checks


def _fsync_tree(folder):
    for name in os.listdir(folder):
        with open(folder / name, 'rb') as handle:
            os.fsync(handle.fileno())
    descriptor = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def save_checkpoint(run_dir, step, model, ema, optimizer, trainer_state, bindings):
    """Atomic full-state checkpoint: staging folder -> rename -> ready.json (written last)."""
    import torch
    from safetensors.torch import save_file

    final = run_dir / f'checkpoint-{step}'
    staging = run_dir / f'.checkpoint-{step}.staging'
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()},
              str(staging / 'model_raw.safetensors'))
    save_file({k: v.detach().cpu().contiguous() for k, v in ema.state_dict(model).items()},
              str(staging / 'model_ema.safetensors'))
    torch.save(optimizer.state_dict(), staging / 'optimizer.pt')
    state, tensors = capture_rng()
    (staging / 'rng.json').write_text(json.dumps(state))
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(staging / 'rng.safetensors'))
    (staging / 'trainer_state.json').write_text(json.dumps(trainer_state, indent=2))
    _fsync_tree(staging)
    if final.exists():
        shutil.rmtree(final)
    os.replace(staging, final)
    ready = dict(step=int(step), bindings=bindings, created=now(),
                 files={n: dict(bytes=(final / n).stat().st_size, sha256=sha256(final / n)) for n in CHECKPOINT_FILES})
    write_json(final / 'ready.json', ready)
    return final, ready


def checkpoint_valid(folder, bindings):
    try:
        ready = read_json(folder / 'ready.json')
    except (OSError, ValueError):
        return False
    if ready.get('bindings') != bindings or folder.name != f'checkpoint-{ready.get("step")}':
        return False
    for name, spec in ready['files'].items():
        path = folder / name
        if not path.is_file() or path.stat().st_size != spec['bytes'] or sha256(path) != spec['sha256']:
            return False
    return True


def checkpoints(run_dir):
    found = []
    for folder in run_dir.glob('checkpoint-*'):
        try:
            found.append((int(folder.name.split('-', 1)[1]), folder))
        except ValueError:
            continue
    return sorted(found)


def finished_summary(run_dir, folder, ready, bindings):
    """The saved summary when the end of the run already finished for this checkpoint: ``endpoint/`` holds
    its EMA weights (SHA-256 checked) for these bindings and ``summary-<step>.json`` names that endpoint."""
    step = int(ready['step'])
    digest = ready['files']['model_ema.safetensors']['sha256']
    endpoint = run_dir / 'endpoint'
    try:
        info = read_json(endpoint / 'training.json')
        config = read_json(endpoint / 'config.json')
        summary = read_json(run_dir / f'summary-{step}.json')
    except (OSError, ValueError):
        return None
    if info.get('step') != step or info.get('checkpoint') != folder.name or info.get('bindings') != bindings:
        return None
    if (config.get('weights') or {}).get('sha256') != digest or summary.get('step') != step \
            or (summary.get('endpoint') or {}).get('sha256') != digest:
        return None
    weights = endpoint / 'model_ema.safetensors'
    if weights.is_symlink() or not weights.is_file() or sha256(weights) != digest:
        return None
    return summary


def latest_checkpoint(run_dir, bindings, max_step):
    """Newest checkpoint whose ready.json verifies (files, bindings) at or below ``max_step``."""
    rejected = []
    for step, folder in reversed(checkpoints(run_dir)):
        if step > max_step:
            rejected.append(dict(checkpoint=folder.name, reason='beyond requested stop'))
            continue
        if checkpoint_valid(folder, bindings):
            return folder, rejected
        rejected.append(dict(checkpoint=folder.name, reason='not ready or does not verify'))
    return None, rejected


def prune_checkpoints(run_dir, keep):
    kept = checkpoints(run_dir)[-int(keep):]
    removed = []
    for step, folder in checkpoints(run_dir):
        if (step, folder) not in kept:
            shutil.rmtree(folder)
            removed.append(folder.name)
    for staging in run_dir.glob('.checkpoint-*.staging'):
        shutil.rmtree(staging)
    return removed


# ----------------------------------------------------------------------------------------------
# the shared loop
# ----------------------------------------------------------------------------------------------


@dataclass
class LoopSettings:
    seed: int
    epochs: int
    base_lr: float
    backbone_lr_scale: float
    weight_decay: float
    warmup_rule: str
    ema_decay: float
    grad_clip_norm: float
    width_budget: int
    max_batch: int
    batch_quantum: int
    bf16: bool
    checkpoint_every: int
    keep_checkpoints: int
    divergence_epoch: int
    divergence_ratio: float
    total_steps: int = None              # fixed schedule length; default epochs x batches per epoch
    deterministic: bool = False          # deterministic GPU algorithms (cuDNN, cuBLAS workspace)

    @classmethod
    def from_recipe(cls, spec):
        abort = spec.get('divergence_abort', {})
        return cls(int(spec['seed']), int(spec['epochs']), float(spec['base_lr']), float(spec['backbone_lr_scale']),
                   float(spec['weight_decay']), str(spec['warmup_rule']), float(spec['ema_decay']),
                   float(spec['grad_clip_norm']), int(spec['width_budget']), int(spec['max_batch']),
                   int(spec.get('batch_quantum', 4)), bool(spec.get('bf16', True)), int(spec['checkpoint_every']),
                   int(spec.get('keep_checkpoints', 2)), int(abort.get('after_epoch', 5)),
                   float(abort.get('ratio', 1.5)),
                   int(spec['total_steps']) if spec.get('total_steps') is not None else None,
                   bool(spec.get('deterministic', False)))


def seed_everything(seed, deterministic=False):
    """Seed every generator; with ``deterministic`` also select deterministic GPU algorithms
    (PyTorch's deterministic mode: an operation without a deterministic version raises an error)."""
    if deterministic:
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import torch

    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=False)
        torch.backends.cudnn.deterministic = True


def prepare_run_dir(run_dir, *, resume, force):
    """Refuse to mix runs: a folder with checkpoints needs --resume (continue) or --force (the old
    folder is renamed, never deleted)."""
    if force and run_dir.exists():
        moved = run_dir.with_name(f'{run_dir.name}.replaced-{datetime.now().strftime("%Y%m%dT%H%M%S")}')
        os.replace(run_dir, moved)
        print(f'previous run folder kept as {moved.name}', flush=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    if not resume and checkpoints(run_dir):
        raise SystemExit(f'error: {run_dir} already holds checkpoints; pass --resume to continue it '
                         'or --force to start a fresh run (the old folder is kept under a new name)')


def run_training(task, settings, run_dir, *, bindings, end_step=None, resume=False, device='cuda', log=None,
                 diagnostics=True):
    """Train ``task`` until ``end_step`` (default: the full schedule). Returns the summary dict."""
    import torch

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    widths = task.widths()
    plan_kwargs = dict(width_budget=settings.width_budget, max_batch=settings.max_batch, quantum=settings.batch_quantum)
    first_plan, _ = plan_epoch(widths, seed=settings.seed, epoch=0, **plan_kwargs)
    steps_per_epoch = len(first_plan)
    total_steps = settings.total_steps or steps_per_epoch * settings.epochs
    end_step = total_steps if end_step is None else int(end_step)
    if not 0 < end_step <= total_steps:
        raise SystemExit(f'error: --max-steps must be between 1 and the schedule length {total_steps}')
    warmup = warmup_steps(total_steps, settings.warmup_rule)
    bindings = dict(bindings, total_steps=total_steps, steps_per_epoch=steps_per_epoch)

    folder, rejected = latest_checkpoint(run_dir, bindings, end_step) if resume else (None, [])
    if resume and folder is None and checkpoints(run_dir):
        raise SystemExit(f'error: no checkpoint in {run_dir} verifies for this recipe and data: {rejected}')
    if not resume and checkpoints(run_dir):
        raise SystemExit(f'error: {run_dir} already holds checkpoints; pass --resume')
    if folder is not None and folder.name == f'checkpoint-{end_step}':
        beyond = [s for s, _ in checkpoints(run_dir) if s > end_step]
        if beyond:
            raise SystemExit(f'error: the run already went beyond step {end_step} (checkpoint-{max(beyond)}); '
                             f'nothing to do below --max-steps {end_step}')
        done = finished_summary(run_dir, folder, read_json(folder / 'ready.json'), bindings)
        if done is not None:
            print(f'nothing to do: step {end_step} is finished and its endpoint verifies', flush=True)
            task.close()
            return done

    seed_everything(settings.seed, settings.deterministic)
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    model = task.build_model(device)
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    encoder = [p for n, p in named if n.startswith('encoder.')]
    others = [p for n, p in named if not n.startswith('encoder.')]
    encoder_lr = settings.base_lr * settings.backbone_lr_scale
    optimizer = torch.optim.AdamW([dict(params=encoder, lr=encoder_lr, base_lr=encoder_lr),
                                   dict(params=others, lr=settings.base_lr, base_lr=settings.base_lr)],
                                  weight_decay=settings.weight_decay)
    ema = EmaShadow(model, settings.ema_decay)
    use_bf16 = settings.bf16 and device == 'cuda'

    step, epoch, cursor = 0, 0, 0
    epoch_losses, running, best = [], [], float('inf')
    resumed = None
    last_ready = None
    if folder is not None:
        from safetensors.torch import load_file

        model.load_state_dict(load_file(str(folder / 'model_raw.safetensors'), device='cpu'), strict=True)
        model.to(device)
        ema.load(load_file(str(folder / 'model_ema.safetensors'), device='cpu'))
        optimizer.load_state_dict(torch.load(folder / 'optimizer.pt', map_location='cpu', weights_only=True))
        state = read_json(folder / 'trainer_state.json')
        step, epoch, cursor = int(state['step']), int(state['epoch']), int(state['cursor'])
        epoch_losses, running = list(state['epoch_losses']), list(state['running_epoch_loss'])
        best = float(state['best_epoch_loss']) if state['best_epoch_loss'] is not None else float('inf')
        checks = restore_rng(json.loads((folder / 'rng.json').read_text()), load_file(str(folder / 'rng.safetensors')))
        if not all(checks.values()):
            raise RuntimeError(f'RNG restore differs from the checkpoint: {checks}')
        _, digest = plan_epoch(widths, seed=settings.seed, epoch=epoch, **plan_kwargs)
        if digest != state['permutation_sha256']:
            raise RuntimeError('data order of the checkpoint differs from this recipe and data')
        resumed = dict(checkpoint=folder.name, step=step, epoch=epoch, cursor=cursor, rng_checks=checks,
                       permutation_sha256=digest, parameter_probe=parameter_probe(model),
                       rejected_newer=rejected, end_only=step == end_step)
        write_json(run_dir / f'resume-{step}.json', resumed)
        last_ready = (folder, read_json(folder / 'ready.json'))
        if step == end_step:
            print(f'step {end_step} was reached but the end of the run did not finish: redoing the endpoint '
                  f'export, checks and summary from {folder.name}', flush=True)
    if step > end_step:
        raise SystemExit(f'error: the run already reached step {step}; nothing to do below --max-steps {end_step}')

    write_json(run_dir / 'recipe.json', dict(bindings=bindings, settings=settings.__dict__, warmup_steps=warmup,
                                              end_step=end_step, device=device, created=now(),
                                              trainable_parameters=int(sum(p.numel() for _, p in named)),
                                              encoder_parameters=int(sum(p.numel() for p in encoder))))
    plan, digest = plan_epoch(widths, seed=settings.seed, epoch=epoch, **plan_kwargs)
    initial_probe = parameter_probe(model)
    health = None
    start_step, started = step, time.monotonic()
    if log is not None:
        log.begin('train', end_step - start_step)
    model.train()
    prefetcher = ThreadPoolExecutor(max_workers=1)
    upcoming = None
    stop = {'requested': False}

    def request_stop(signum, frame):
        if stop['requested']:
            raise SystemExit(128 + signum)
        stop['requested'] = True

    previous = signal.signal(signal.SIGTERM, request_stop)
    stopped = False
    try:
        while step < end_step:
            if cursor >= len(plan):
                if running:
                    epoch_loss = float(np.mean(running))
                    epoch_losses.append(epoch_loss)
                    if epoch > settings.divergence_epoch and epoch_loss > settings.divergence_ratio * best:
                        raise RuntimeError(f'divergence: epoch {epoch} loss {epoch_loss:.4f} > '
                                           f'{settings.divergence_ratio} x best {best:.4f}')
                    best = min(best, epoch_loss)
                    running = []
                epoch, cursor = epoch + 1, 0
                plan, digest = plan_epoch(widths, seed=settings.seed, epoch=epoch, **plan_kwargs)
                upcoming = None
            indices = plan[cursor]
            if upcoming is not None and upcoming[0] == (epoch, cursor):
                prepared = upcoming[1].result()
            else:
                task.prefetch(indices)
                prepared = task.prepare_batch(indices, epoch)
            upcoming = None
            if cursor + 1 < len(plan):
                following = plan[cursor + 1]
                task.prefetch(following)
                upcoming = ((epoch, cursor + 1), prefetcher.submit(task.prepare_batch, following, epoch))
            batch = task.to_device(prepared, device)
            # Random draws inside a step (dropout) come from generators seeded by (seed, step). Re-seeding
            # also makes cuDNN rebuild its LSTM dropout state, which lives outside any saveable RNG state;
            # so a resumed run repeats an uninterrupted run exactly.
            torch.manual_seed(deterministic_key(settings.seed, 'step', step) % (2 ** 63))
            lr = cosine_lr(step, total_steps, settings.base_lr, warmup)
            for group in optimizer.param_groups:
                group['lr'] = lr * (group['base_lr'] / settings.base_lr)
            tick = time.monotonic()
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
                loss, stats = task.loss(model, batch)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_([p for _, p in named], settings.grad_clip_norm))
            loss_value = float(loss.detach().float().item())
            if not (math.isfinite(loss_value) and math.isfinite(grad_norm)):
                raise RuntimeError(f'nonfinite loss or gradient at step {step + 1}: loss={loss_value} grad={grad_norm}')
            optimizer.step()
            ema.update(model)
            step, cursor = step + 1, cursor + 1
            running.append(loss_value)
            record = dict(at=now(), step=step, epoch=round(epoch + cursor / len(plan), 6), loss=loss_value, lr=lr,
                          group_lr=[g['lr'] for g in optimizer.param_groups], grad_norm=grad_norm,
                          rows=len(indices), batch_sha256=canonical_sha256([int(i) for i in indices]),
                          seconds=round(time.monotonic() - tick, 3),
                          peak_gpu_memory_bytes=int(torch.cuda.max_memory_allocated()) if device == 'cuda' else 'n/r',
                          **stats)
            with open(run_dir / 'telemetry.jsonl', 'a', encoding='utf-8') as handle:
                handle.write(json.dumps(record) + '\n')
            if health is None and step == start_step + 1:
                probe = parameter_probe(model)
                health = dict(step=step, loss=loss_value, grad_norm=grad_norm, probe_before=initial_probe,
                              probe_after=probe, parameters_changed=probe != initial_probe, resumed=resumed is not None)
                write_json(run_dir / f'health-{step}.json', health)
                if not health['parameters_changed']:
                    raise RuntimeError('the first optimizer update did not change the parameters')
            if log is not None:
                if device == 'cuda':
                    log.peak_gpu_memory = record['peak_gpu_memory_bytes']
                log.advance()
            stopped = stop['requested']
            if step % settings.checkpoint_every == 0 or step == end_step or stopped:
                state = dict(step=step, epoch=epoch, cursor=cursor, permutation_sha256=digest,
                             epoch_losses=epoch_losses, running_epoch_loss=running,
                             best_epoch_loss=best if math.isfinite(best) else None)
                folder, ready = save_checkpoint(run_dir, step, model, ema, optimizer, state, bindings)
                last_ready = (folder, ready)
                prune_checkpoints(run_dir, settings.keep_checkpoints)
            if stopped:
                break
    finally:
        signal.signal(signal.SIGTERM, previous)
        prefetcher.shutdown(wait=True)
    if stopped:
        summary = dict(status='interrupted', step=step, total_steps=total_steps,
                       steps_per_epoch=steps_per_epoch, checkpoint=last_ready[0].name,
                       seconds=round(time.monotonic() - started, 1), finished=now())
        task.close()
        write_json(run_dir / 'summary.json', summary)
        return summary
    complete = step == total_steps
    endpoint = export_endpoint(task, model, ema, last_ready, run_dir, device, complete=complete, bindings=bindings)
    summary = dict(status='complete' if complete else 'stopped', step=step, total_steps=total_steps,
                   steps_per_epoch=steps_per_epoch, start_step=start_step, resumed=resumed, health=health,
                   epoch_losses=epoch_losses, checkpoint=last_ready[0].name, endpoint=endpoint,
                   seconds=round(time.monotonic() - started, 1), finished=now(),
                   peak_gpu_memory_bytes=int(torch.cuda.max_memory_allocated()) if device == 'cuda' else 'n/r')
    if complete and diagnostics:
        summary['diagnostics'] = task.diagnostics(endpoint_model(task, run_dir, device), device)
    task.close()
    write_json(run_dir / f'summary-{step}.json', summary)
    write_json(run_dir / 'summary.json', summary)
    return summary


def endpoint_model(task, run_dir, device):
    return task.load_endpoint(run_dir / 'endpoint', device)


def export_endpoint(task, model, ema, last_ready, run_dir, device, *, complete, bindings):
    """Copy the final checkpoint's EMA weights to endpoint/, write config.json, then prove that a
    fresh model loaded from endpoint/ gives exactly the outputs of the in-memory EMA weights."""
    import torch

    folder, ready = last_ready
    endpoint = run_dir / 'endpoint'
    staging = run_dir / '.endpoint.staging'
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    shutil.copyfile(folder / 'model_ema.safetensors', staging / 'model_ema.safetensors')
    digest = sha256(staging / 'model_ema.safetensors')
    if digest != ready['files']['model_ema.safetensors']['sha256']:
        raise RuntimeError('endpoint copy differs from the checkpoint')
    size = (staging / 'model_ema.safetensors').stat().st_size
    write_json(staging / 'config.json', task.endpoint_config('model_ema.safetensors', digest, size))
    write_json(staging / 'training.json', dict(step=ready['step'], complete=complete, bindings=bindings,
                                               checkpoint=folder.name, weights_sha256=digest, created=now()))
    _fsync_tree(staging)
    if endpoint.exists():
        shutil.rmtree(endpoint)
    os.replace(staging, endpoint)
    loaded = task.load_endpoint(endpoint, device)
    probe = task.probe_input(device)
    backup = {n: p.detach().clone() for n, p in model.named_parameters() if n in ema.shadow}
    was_training = model.training
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name in ema.shadow:
                parameter.copy_(ema.shadow[name].to(parameter.dtype))
    model.eval()
    with torch.inference_mode():
        a = task.probe_output(model, probe)
        b = task.probe_output(loaded, probe)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name in backup:
                parameter.copy_(backup[name])
    model.train(was_training)
    identical = bool(torch.equal(a, b))
    del loaded, backup
    if device == 'cuda':
        torch.cuda.empty_cache()
    if not identical:
        raise RuntimeError('reloaded endpoint gives different outputs from the in-memory EMA weights')
    return dict(path=str(os.path.relpath(endpoint, paths.ROOT)), sha256=digest, bytes=size, step=ready['step'],
                reload_identical=identical, probe_shape=list(a.shape))


# ----------------------------------------------------------------------------------------------
# the reader task (also used by the word-count readers)
# ----------------------------------------------------------------------------------------------


def global_codec():
    """The sorted set of characters of every Train.csv reference (81 symbols)."""
    return Codec(tuple(sorted({c for _, text in data.train_rows() for c in text})))


def manifest_release(release):
    """A release whose manifest lists the training bases: the run's own when it has one, else a shipped one."""
    if (paths.ARTIFACTS / 'manifests' / f'{release}.json').exists():
        return release
    shipped = sorted(p.stem for p in (paths.ARTIFACTS / 'manifests').glob('*.json'))
    return shipped[0] if shipped else release


def verified_base(spec, release='<name>'):
    """Path of the pinned public base after checking its size and SHA-256."""
    path = paths.UPSTREAM / spec['name'] / spec['file']
    fetch = f'run: bash scripts/01_get_weights.sh --release {manifest_release(release)} --training'
    if path.is_symlink() or not path.is_file():
        raise SystemExit(f'error: {os.path.relpath(path, paths.ROOT)} is missing ({fetch})')
    if path.stat().st_size != int(spec['bytes']) or sha256(path) != spec['sha256']:
        raise SystemExit(f'error: {os.path.relpath(path, paths.ROOT)} does not match the recipe (bytes/SHA-256; {fetch})')
    return path


class ReaderTask:
    """CTC + word-count training of a ``CtcReader``: the ConvNeXt-large reader and the word-count readers."""

    family = 'ctc_reader'

    def __init__(self, *, rows, validation, codec, architecture, geometry, augmentation, seed, base_file,
                 count_loss_weight, infinite_row_fraction_max, workers=4, validation_note=None, ctc_device='cpu'):
        self.rows = list(rows)                          # [(ID, text)] in training order
        self.validation = list(validation)              # [(ID, text)]
        self.codec, self.architecture, self.geometry = codec, dict(architecture), dict(geometry)
        self.augmentation, self.seed, self.base_file = dict(augmentation), int(seed), base_file
        self.count_loss_weight = float(count_loss_weight)
        self.infinite_max = float(infinite_row_fraction_max)
        self.validation_note = validation_note
        if ctc_device not in ('cpu', 'model'):
            raise ValueError("ctc_device must be 'cpu' or 'model'")
        self.ctc_device = ctc_device
        if bool(self.architecture.get('count_head')) and self.count_loss_weight <= 0:
            raise ValueError('a count head needs a positive count loss weight')
        known = set(codec.symbols)
        self.char_to_id = {c: i + 1 for i, c in enumerate(codec.symbols)}
        for row_id, text in self.rows + self.validation:
            unknown = sorted(set(text) - known)
            if unknown:
                raise ValueError(f'{row_id} has characters outside the codec: {unknown[:5]}')
        self.cache = StripCache([r for r, _ in self.rows + self.validation], geometry, workers)

    # -- data --
    def widths(self):
        return [self.cache.widths[r] for r, _ in self.rows]

    def prefetch(self, indices):
        self.cache.prefetch([self.rows[i][0] for i in indices])

    def prepare_batch(self, indices, epoch):
        arrays, targets = [], []
        for index in indices:
            row_id, text = self.rows[index]
            strip = augment_strip(self.cache.get(row_id), seed=self.seed, row_id=row_id, epoch=epoch,
                                  recipe=self.augmentation)
            arrays.append((strip.astype(np.float32) / 127.5 - 1.0)[None])
            targets.append([self.char_to_id[c] for c in text])
        widths = [a.shape[2] for a in arrays]
        return dict(images=lib.pad_batch(arrays, int(self.geometry['width_multiple'])),
                    targets=[t for target in targets for t in target],
                    input_lengths=[lib.frame_count(w) for w in widths],
                    target_lengths=[len(t) for t in targets],
                    counts=[min(40, len(self.rows[i][1].split())) for i in indices])

    def to_device(self, prepared, device):
        import torch

        return dict(images=torch.from_numpy(prepared['images']).to(device, non_blocking=True),
                    targets=torch.tensor(prepared['targets'], dtype=torch.long, device=device),
                    input_lengths=torch.tensor(prepared['input_lengths'], dtype=torch.long),
                    target_lengths=torch.tensor(prepared['target_lengths'], dtype=torch.long),
                    counts=torch.tensor(prepared['counts'], dtype=torch.long, device=device))

    # -- model --
    def build_model(self, device):
        a = self.architecture
        return lib.CtcReader(a['backbone'], self.codec.vocabulary_size, in_chans=int(a['in_chans']),
                             out_indices=tuple(a['out_indices']), fused_dim=int(a['fused_dim']),
                             lstm_hidden=int(a['lstm_hidden']), lstm_layers=int(a['lstm_layers']),
                             lstm_dropout=float(a.get('lstm_dropout', 0.1)), count_head=bool(a.get('count_head')),
                             count_classes=int(a.get('count_classes', 41)), base_file=self.base_file).to(device)

    def loss(self, model, batch):
        import torch
        import torch.nn.functional as F

        log_probs, count_logits = model.forward_with_count(batch['images'], batch['input_lengths'])
        rows = int(log_probs.shape[0])
        # PyTorch's CUDA CTC gradient accumulates with atomic adds and differs from run to run; on the
        # CPU it is repeatable, so the recipe computes the CTC loss there ('cpu') by default.
        to_cpu = self.ctc_device == 'cpu' and log_probs.is_cuda
        frames = log_probs.float().transpose(0, 1)
        args = (frames.cpu() if to_cpu else frames, batch['targets'].cpu() if to_cpu else batch['targets'],
                batch['input_lengths'], batch['target_lengths'])
        per_row = F.ctc_loss(*args, blank=0, reduction='none', zero_infinity=False)
        finite = torch.isfinite(per_row)
        infinite = float((~finite).sum().item()) / rows
        if not bool(finite.all()):
            per_row = F.ctc_loss(*args, blank=0, reduction='none', zero_infinity=True)
        if infinite > self.infinite_max:
            raise RuntimeError(f'CTC-infeasible rows {infinite:.3f} exceed {self.infinite_max}')
        loss = (per_row[finite].sum() * (1.0 / rows)).to(log_probs.device)
        stats = dict(ctc_infeasible_fraction=infinite, frames=int(log_probs.shape[1]))
        if count_logits is not None:
            count_loss = F.cross_entropy(count_logits.float(), batch['counts'], reduction='sum') * (1.0 / rows)
            loss = loss + self.count_loss_weight * count_loss
            stats['count_loss'] = float(count_loss.item())
        return loss, stats

    # -- endpoint --
    def endpoint_config(self, weights_file, digest, size):
        a, g = self.architecture, self.geometry
        return dict(schema=1, kind='ctc_reader',
                    architecture=dict(backbone=a['backbone'], in_chans=int(a['in_chans']),
                                      out_indices=[int(x) for x in a['out_indices']], fused_dim=int(a['fused_dim']),
                                      lstm_hidden=int(a['lstm_hidden']), lstm_layers=int(a['lstm_layers']),
                                      lstm_dropout=float(a.get('lstm_dropout', 0.1)), pooling='mean',
                                      count_head=bool(a.get('count_head')), count_classes=int(a.get('count_classes', 41))),
                    geometry=dict(color='L', target_height=int(g['target_height']), width_cap=int(g['width_cap']),
                                  width_multiple=int(g['width_multiple']), frame_stride=4, resample='bicubic',
                                  scale='x / 127.5 - 1', pad_value=-1.0),
                    codec=dict(blank_id=0, symbols=list(self.codec.symbols), sha256=self.codec.sha256()),
                    weights=dict(file=weights_file, bytes=size, sha256=digest))

    def load_endpoint(self, folder, device):
        return lib.load_reader(folder, device).model.eval()

    def _probe_rows(self):
        return (self.validation or self.rows)[:2]

    def probe_input(self, device):
        import torch

        arrays = [(self.cache.get(r).astype(np.float32) / 127.5 - 1.0)[None] for r, _ in self._probe_rows()]
        return torch.from_numpy(lib.pad_batch(arrays, int(self.geometry['width_multiple']))).to(device)

    def probe_output(self, model, images):
        return model(images)

    def diagnostics(self, model, device):
        """Greedy CER/WER and word-count agreement on the validation rows (16 rows per pass)."""
        import torch

        if not self.validation:
            return {}
        references, hypotheses, head_counts = [], [], []
        multiple = int(self.geometry['width_multiple'])
        with torch.inference_mode():
            for start in range(0, len(self.validation), 16):
                rows = self.validation[start:start + 16]
                arrays = [(self.cache.get(r).astype(np.float32) / 127.5 - 1.0)[None] for r, _ in rows]
                lengths = torch.tensor([lib.frame_count(a.shape[2]) for a in arrays], dtype=torch.long)
                images = torch.from_numpy(lib.pad_batch(arrays, multiple)).to(device)
                log_probs, count_logits = model.forward_with_count(images, lengths)
                log_probs = log_probs.float().cpu().numpy()
                if count_logits is not None:
                    head_counts += count_logits.argmax(dim=-1).cpu().tolist()
                for row, (row_id, text) in enumerate(rows):
                    hypotheses.append(greedy_decode(log_probs[row, :int(lengths[row])], self.codec))
                    references.append(text)
        chars = sum(len(r) for r in references)
        words = sum(len(r.split()) for r in references)
        counts = [len(r.split()) for r in references]
        out = dict(rows=len(references), note=self.validation_note,
                   cer=sum(edit_distance(r, h) for r, h in zip(references, hypotheses)) / max(1, chars),
                   wer=sum(edit_distance(r.split(), h.split()) for r, h in zip(references, hypotheses)) / max(1, words),
                   exact_rows=sum(r == h for r, h in zip(references, hypotheses)),
                   greedy_word_count_exact=sum(len(h.split()) == c for h, c in zip(hypotheses, counts)) / len(counts))
        if head_counts:
            out['head_word_count_exact'] = sum(h == min(40, c) for h, c in zip(head_counts, counts)) / len(counts)
        return out

    def identity(self):
        return dict(rows_sha256=canonical_sha256([[r, t] for r, t in self.rows]),
                    validation_sha256=canonical_sha256([r for r, _ in self.validation]),
                    codec_sha256=self.codec.sha256(), geometry=self.geometry, architecture=self.architecture)

    def close(self):
        self.cache.close()


# ----------------------------------------------------------------------------------------------
# command line (shared pieces used by models.segmenter.train as well)
# ----------------------------------------------------------------------------------------------


def recipe_section(path, key):
    recipe = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    section = recipe[key]
    return section, canonical_sha256(section)


def training_parser(description):
    from common.cli import step_parser

    p = step_parser(description)
    p.add_argument('--fold', type=int, default=None, help='held-out fold (0-4)')
    p.add_argument('--max-steps', type=int, default=None, help='stop after this many optimizer steps (bounded tests)')
    p.add_argument('--resume', action='store_true', help='continue from the newest verified checkpoint')
    p.add_argument('--cpu', action='store_true', help='allow running without a GPU (tiny tests only)')
    return p


def check_training_args(args, needs_fold):
    if args.ids is not None:
        raise SystemExit('error: --ids has no meaning for training: a run trains on all its rows')
    if args.limit is not None:
        raise SystemExit('error: --limit has no meaning for training; use --max-steps for a bounded run')
    if needs_fold and (args.fold is None or args.fold not in data.FOLDS):
        raise SystemExit('error: --fold must be one of 0-4')
    if args.max_steps is not None and args.max_steps < 1:
        raise SystemExit('error: --max-steps must be at least 1')


def pick_device(args):
    import torch

    if torch.cuda.is_available():
        return 'cuda'
    if args.cpu:
        return 'cpu'
    raise SystemExit('error: no GPU visible; pass --gpus N')


def train_role(*, args, name, task, settings, recipe_sha, base_spec, extra=None):
    """Run one training job with telemetry; used by every training command."""
    from common.progress import StepLog

    import torch

    device = pick_device(args)
    torch.set_num_threads(min(4, max(1, args.workers)))
    run_dir = paths.run_dir(args.release) / 'train' / name
    prepare_run_dir(run_dir, resume=args.resume, force=args.force)
    bindings = dict(name=name, recipe_sha256=recipe_sha, base_sha256=base_spec['sha256'], **task.identity())
    info = dict(name=name, run_dir=os.path.relpath(run_dir, paths.ROOT), max_steps=args.max_steps,
                resume=args.resume, device=device,
                gpu=torch.cuda.get_device_name(0) if device == 'cuda' else 'n/r: CPU', **(extra or {}))
    with StepLog(args.release, f'train_{name}', packages=PACKAGES, extra=info) as log:
        summary = run_training(task, settings, run_dir, bindings=bindings, end_step=args.max_steps,
                               resume=args.resume, device=device, log=log)
        log.metric(**{k: v for k, v in summary.items() if k in ('status', 'step', 'total_steps', 'seconds',
                                                                  'peak_gpu_memory_bytes', 'diagnostics')})
        if summary['status'] == 'interrupted':
            from common.progress import INTERRUPTED_EXIT
            raise SystemExit(INTERRUPTED_EXIT)
        log.output(run_dir / 'endpoint' / 'model_ema.safetensors', summary['endpoint']['sha256'])
    print(json.dumps({k: summary[k] for k in ('status', 'step', 'total_steps', 'seconds', 'endpoint')}), flush=True)
    return summary


def fold_rows(fold):
    """``(training rows, held-out rows)`` of the reader for ``fold``: ``[(ID, reference)]`` in ID order, the
    labelled rows of the other folds and those of ``fold`` (the aligner checks endpoints against these)."""
    membership = data.folds()
    labelled = sorted(data.train_rows())
    return ([(i, t) for i, t in labelled if membership[i] != fold],
            [(i, t) for i, t in labelled if membership[i] == fold])


def main(argv=None):
    args = training_parser('Train one fold of the ConvNeXt-large CTC reader.').parse_args(argv)
    check_training_args(args, needs_fold=True)
    spec, recipe_sha = recipe_section(RECIPE, 'training')
    base = verified_base(spec['base'], args.release)
    rows, validation = fold_rows(args.fold)
    codec = global_codec()
    if spec.get('codec_sha256') and codec.sha256() != spec['codec_sha256']:
        raise SystemExit('error: the character set of Train.csv differs from the recipe codec')
    task = ReaderTask(rows=rows, validation=validation, codec=codec, architecture=spec['architecture'],
                      geometry=spec['geometry'], augmentation=spec['augmentation'], seed=spec['loop']['seed'],
                      base_file=base, count_loss_weight=spec['count_loss_weight'],
                      infinite_row_fraction_max=spec['ctc_infeasible_row_fraction_max'],
                      workers=min(4, max(1, args.workers)), validation_note=f'held-out fold {args.fold}',
                      ctc_device=spec.get('ctc_device', 'cpu'))
    train_role(args=args, name=f'convnext_large_f{args.fold}', task=task,
               settings=LoopSettings.from_recipe(spec['loop']), recipe_sha=recipe_sha, base_spec=spec['base'],
               extra=dict(fold=args.fold, training_rows=len(rows), validation_rows=len(validation)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
