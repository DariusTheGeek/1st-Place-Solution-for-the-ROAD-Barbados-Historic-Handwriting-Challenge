"""Training for the Qwen3-VL readers (qwen3vl_strip, qwen3vl_nine): fresh adapters on the pinned public base.

    python -m models.qwen3vl.train --role qwen3vl_strip --release <name> --fold K
           [--max-steps N] [--stop-after N] [--resume] [--force] [--eval-limit N | --no-eval] [--check-frozen]
           [--align-from NAME] [--crops-from NAME]

Normally started through scripts/train/qwen3vl_strip.sh or scripts/train/qwen3vl_nine.sh (one GPU per run).

What a run does
  * Fold K trains on the labelled rows of the other four folds (Train.csv, in Train.csv order) and on the word
    n-gram crops of those rows (outputs/runs/<release>/crops/f<K>.jsonl, preprocessing/crops.py: training rows
    only); fold K's held-out rows are only decoded at the end. No other data.
  * Start: the pinned public base of the inference recipe (weights/upstream/..., every file checked against its
    SHA-256 in artifacts/manifests/parts/<role>.json) with freshly initialised LoRA layers (rank 32, alpha 32, no
    dropout; seed adapter.init_seed) on the attention and MLP projections of the vision tower and the language
    model, plus the visual merger and the three deepstack mergers trained in full (bfloat16). Nothing is taken
    from another fold, view or run.
  * Examples: a training row is rendered as at inference (models/qwen3vl/render.py; a nine-view row's six windows
    come from its aligned word boundaries, align/oof.jsonl, through preprocessing/views.py) with the inference
    prompt; a crop is one strip-view image with the strip prompt. The target is the exact Train.csv text (a crop:
    its exact substring), followed by the end token; only target tokens carry loss. From the second epoch on,
    lines get contrast, brightness and small-rotation jitter and crops contrast and brightness jitter, keyed by
    the training seed, the example and the epoch.
  * Order: epoch e visits the examples (lines in Train.csv order, then crops in bank order) in the order
    torch.randperm(n, generator seeded data_seed + e); batches of 4 examples, 2 batches per optimizer update.
  * Optimizer: bitsandbytes AdamW8bit; LoRA learning rate 2e-4, full-module learning rate 1e-5, weight decay 0.01
    except full-module biases and norms; linear warm-up over ceil(horizon x warmup_ratio) updates from 0, then
    cosine decay to 0 at the horizon (all updates of all epochs); gradient norm clipped at 1; bfloat16 mixed
    precision; Unsloth gradient checkpointing. Settings: configs/recipes/<role>_train.yaml.

Outputs, under <run dir>/train/<role>_f<K>/ (run dir: outputs/runs/<release>/):
  config.json             the resolved run: recipes, inputs and their hashes, schedule, seeds, code hash
  data_order.json         example list and the order of every epoch
  checkpoints/checkpoint-<step>/   adapter, optimizer, schedule, RNG states, trainer state, consumed examples;
                          READY.json (written last) binds every file by size and SHA-256; the newest two and
                          every epoch end are kept
  consumption.jsonl       every consumed batch (update, example IDs, epoch): the data order actually trained
  telemetry.jsonl         one line per update (loss, gradient norm, learning rates); health.json (first updates)
  endpoint/               the adapter package (adapter_model.safetensors, adapter_config.json, README.md), the
                          format the inference loader reads; reloaded once and checked for identical logits
  heldout/f<K>.csv + .json   fold K's held-out rows decoded from endpoint/ by models/qwen3vl/predict.py (beam 4,
                          guard, fallback); heldout/score.json (scored with the core stack)
  summary.json

--max-steps N ends this run at update N of the full schedule (bounded tests; the schedule, learning rates and
data order stay those of the full run) and writes endpoint/ from that update. The end is not part of the run's
identity: a run that ended at update N continues with --resume and a larger --max-steps, or without --max-steps
to the end of the schedule, with the same updates as an uninterrupted run. --stop-after N pauses at update N
(checkpoint written; continue with --resume). --resume continues from the newest verified checkpoint with the
same updates as an uninterrupted run (a newest checkpoint beyond the requested end is refused). --force starts
over (the old folder is kept under a new name).

A stop request (SIGTERM; Ctrl-C through the step scripts) during training finishes the update in progress,
writes a checkpoint and exits with code 75 (run.json: interrupted); at other times (loading, export, held-out
decode) every finished update is already in a checkpoint and the run exits with code 75 at once; a second
request stops at once (code 143). --resume then continues from the newest checkpoint.

--check-frozen hashes every frozen base tensor before and after training and records which trainable tensors
changed; --eval-limit N decodes the first N held-out rows only; --no-eval skips the held-out decode. Unless
--no-eval is given, the run first checks that the held-out decode at the end can run (the rows' images and, for
the nine-view role, their windows in views/oof.jsonl, which step 03 builds from step 02's cuts of this run) and
stops at once when it cannot. --align-from applies to the nine-view role only. Each attempt starts with an empty
compile cache (<run dir>/train/<role>_f<K>/cache/, removed again at the end).
"""
import gc
import hashlib
import json
import math
import os
import random
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import yaml

from common import data, paths
from common.cli import step_parser
from common.io import read_json, sha256, write_json
from common.progress import now
from models.qwen3vl import model as reader_model

ROLES = {'qwen3vl_strip': 'strip', 'qwen3vl_nine': 'nine'}
PACKAGES = ('torch', 'torchvision', 'transformers', 'trl', 'unsloth', 'unsloth_zoo', 'peft', 'bitsandbytes',
            'accelerate', 'safetensors', 'tokenizers', 'triton', 'xformers', 'numpy', 'pillow')
HERE = Path(__file__).resolve().parent
CODE_FILES = [HERE / 'train.py', HERE / 'model.py', HERE / 'render.py', HERE / 'prompts.py',
              paths.ROOT / 'preprocessing' / 'views.py', paths.ROOT / 'preprocessing' / 'crops.py']
REQUIRED_CHECKPOINT_FILES = ('adapter_config.json', 'adapter_model.safetensors', 'optimizer.pt', 'scheduler.pt',
                             'rng_state.pth', 'trainer_state.json', 'position.json', 'consumption.jsonl')
LORA_B_TENSORS, VISUAL_LORA_B_TENSORS = 360, 108
INSTRUCTION, RESPONSE = '<|im_start|>user\n', '<|im_start|>assistant\n'
INTERRUPTED = 75          # stopped on request; every finished update is in a checkpoint: continue with --resume


# ----------------------------------------------------------------------------------------- small helpers

def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def canonical_sha256(value):
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(raw.encode('utf-8')).hexdigest()


def code_sha256():
    h = hashlib.sha256()
    for path in CODE_FILES:
        h.update(path.name.encode() + b'\0' + path.read_bytes() + b'\0')
    return h.hexdigest()


def append_jsonl(path, value):
    with open(path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')
        f.flush()
        os.fsync(f.fileno())


def fsync_dir(folder):
    descriptor = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def shown(path):
    try:
        return str(Path(path).resolve().relative_to(paths.ROOT))
    except ValueError:
        return str(path)


def _terminated(signum, frame):
    # Outside the update loop (loading, export, held-out decode) nothing unsaved is in progress: stop at once.
    raise SystemExit(INTERRUPTED)


# ----------------------------------------------------------------------------------------- recipes

def load_recipes(role):
    """(inference recipe, training recipe, their file hashes); refuses settings the code does not implement."""
    train_path = paths.CONFIGS / 'recipes' / f'{role}_train.yaml'
    t = yaml.safe_load(train_path.read_text(encoding='utf-8'))
    require(t.get('role') == role, f'{train_path.name}: role must be {role}')
    inference_path = paths.ROOT / t['inference_recipe']
    inference = yaml.safe_load(inference_path.read_text(encoding='utf-8'))
    require(inference.get('role') == role, f'{inference_path.name}: role must be {role}')
    check_train(t, inference, role)
    return inference, t, dict(inference=shown(inference_path), inference_sha256=sha256(inference_path),
                              train=shown(train_path), train_sha256=sha256(train_path))


def check_train(t, inference, role):
    fixed = {('start',): 'base', ('rows',): 'other_folds', ('crops',): 'bank', ('targets',): 'exact',
             ('loss',): 'response_only', ('windows',): 'aligner' if ROLES[role] == 'nine' else 'none',
             ('adapter', 'dropout'): 0, ('adapter', 'scope'): 'vision_and_language_attention_and_mlp',
             ('adapter', 'full_modules'): reader_model.MERGERS, ('optimizer', 'name'): 'adamw_8bit',
             ('schedule', 'shape'): 'warmup_cosine', ('precision',): 'bf16', ('gradient_checkpointing',): 'unsloth',
             ('evaluate',): 'heldout'}
    for keys, expected in fixed.items():
        value = t
        for key in keys:
            value = value.get(key) if isinstance(value, dict) else None
        require(value == expected, f"recipe {role}: training key {'.'.join(keys)} must be {expected!r}, found {value!r}")
    a, inf = t['adapter'], inference['adapter']
    require(a['rank'] == inf['rank'] and a['alpha'] == inf['alpha'] and a['full_modules'] == inf['full_modules'],
            f'recipe {role}: the adapter layout must equal the inference layout')
    require(ROLES[role] == inference['view'], f'recipe {role}: view mismatch')
    o, s = t['optimizer'], t['schedule']
    for name, value in (('lora_learning_rate', o['lora_learning_rate']), ('full_module_learning_rate',
                        o['full_module_learning_rate']), ('eps', o['eps']), ('clip_grad_norm', t['clip_grad_norm'])):
        require(type(value) in (int, float) and math.isfinite(value) and value > 0, f'recipe {role}: {name} must be positive')
    require(type(o['weight_decay']) in (int, float) and o['weight_decay'] >= 0, f'recipe {role}: invalid weight decay')
    require(len(o['betas']) == 2 and all(0 <= b < 1 for b in o['betas']), f'recipe {role}: invalid betas')
    for key in ('micro_batch', 'accumulation', 'epochs'):
        require(type(s[key]) is int and s[key] >= 1, f'recipe {role}: schedule {key} must be a positive integer')
    require(0 < s['warmup_ratio'] < 1, f'recipe {role}: warmup_ratio must lie between 0 and 1')
    for key in ('seed', 'data_seed', 'context', 'checkpoint_every', 'keep_checkpoints'):
        require(type(t[key]) is int and t[key] >= (1 if key != 'seed' else 0), f'recipe {role}: {key} must be an integer')
    require(t['context'] == inference['decode']['context'], f'recipe {role}: context must equal the inference context')


# ----------------------------------------------------------------------------------------- data

def other_source(release, given, folder_name):
    """This run's own folder or another release's run folder (a name); folder paths are not accepted."""
    if not given:
        return paths.run_dir(release) / folder_name
    if '/' in given or given in ('.', '..'):
        raise SystemExit(f'error: --{"crops" if folder_name == "crops" else "align"}-from takes a release name, '
                         f'not a path: {given!r}')
    return paths.RUNS / given / folder_name


def training_examples(release, fold, t, crops_from):
    """Lines (Train.csv order) then crops (bank order), each with its exact target; plus input descriptions."""
    from preprocessing import crops
    membership = data.folds()
    lines = [(i, text) for i, text in data.train_rows() if membership[i] != fold]
    examples = [dict(example_id=f'line:{i}', source_id=i, task='line', target=text) for i, text in lines]
    directory = other_source(release, crops_from, 'crops')
    bank = crops.load_bank(release, fold, directory=directory)       # stamp, fold safety, labels
    for r in bank:
        require(membership[r['parent_id']] != fold, f'crop {r["crop_id"]} comes from a held-out row')
        examples.append(dict(example_id=f'crop:{r["crop_id"]}', source_id=r['parent_id'], task='crop',
                             target=r['text'], box=list(r['box']), parent_width=r['parent_width'],
                             parent_height=r['parent_height']))
    require(len({e['example_id'] for e in examples}) == len(examples), 'duplicate example IDs')
    stamp = read_json(directory / f'f{fold}.json')
    source = dict(lines=len(lines), crops=len(bank), crop_bank=shown(directory / f'f{fold}.jsonl'),
                  crop_bank_sha256=stamp['jsonl_sha256'], crop_recipe_sha256=stamp.get('recipe_sha256'),
                  crop_alignment_sha256=stamp.get('alignment_sha256'),
                  train_csv_sha256=sha256(paths.csv_path('train')),
                  membership_sha256=sha256(paths.ROOT / paths.data_config()['folds']['file']))
    return examples, source


def training_windows(release, ids, align_from):
    """{ID: views record} of the training lines (nine view), from the aligner's word boundaries."""
    from preprocessing import cuts, views
    directory = cuts.align_source(release, align_from)
    records = cuts.load_alignment(release, ids, directory=directory)
    windows = {i: views.row_views(records[i]) for i in ids}
    source = dict(alignment=shown(directory / 'oof.jsonl'), alignment_sha256=sha256(directory / 'oof.jsonl'),
                  dropped_cuts=sum(w['dropped_cuts'] for w in windows.values()))
    return windows, source


def check_eval_inputs(args, fold, view):
    """Stop before training when the held-out decode at the end could not run: the held-out rows' images and,
    for the nine-view role, their windows from step 03 (views/oof.jsonl, built from step 02's cuts of this run)."""
    if args.no_eval:
        return
    from models.qwen3vl import predict
    ids = predict.rows_for('oof', fold, args.eval_limit)
    missing = [i for i in ids if not paths.image_path(i).is_file()]
    if missing:
        raise SystemExit(f"error: the held-out decode at the end needs the images of fold {fold}'s rows; "
                         f'{len(missing)} are missing (first {missing[0]}); run scripts/00_get_data.sh first')
    if view != 'nine':
        return
    from preprocessing import views
    try:
        views.load_views(args.release, 'oof', ids, allow_smoke=args.eval_limit is not None)
    except (views.ViewsError, OSError, ValueError, KeyError) as error:
        raise SystemExit(f"error: the held-out decode at the end needs the windows of fold {fold}'s rows ({error}); "
                         'run scripts/02_cuts.sh and scripts/03_views.sh with --rows oof for this release first, '
                         'or pass --no-eval') from None


def plan(n_examples, s):
    """Updates per epoch, endpoint, schedule horizon and warm-up updates."""
    micro = math.ceil(n_examples / s['micro_batch'])
    per_epoch = math.ceil(micro / s['accumulation'])
    horizon = per_epoch * s['epochs']
    return dict(examples=n_examples, micro_batches_per_epoch=micro, updates_per_epoch=per_epoch,
                endpoint=horizon, horizon=horizon, warmup=math.ceil(horizon * s['warmup_ratio']))


def epoch_orders(n, data_seed, epochs):
    import torch
    return [torch.randperm(n, generator=torch.Generator().manual_seed(data_seed + e)).tolist() for e in range(epochs)]


def jitter(image, key, epoch, seed, spec, rotate):
    """Training augmentation from spec['from_epoch'] on; identity before (rng keyed by seed, example, epoch)."""
    from PIL import Image, ImageEnhance
    from models.qwen3vl import render
    if epoch < spec['from_epoch']:
        return image
    rng = random.Random(int.from_bytes(hashlib.sha256(f'{seed}|{key}|{epoch}'.encode()).digest()[:8], 'big'))
    part = spec['lines'] if rotate else spec['crops']
    p = part['probability']
    if rng.random() < p:
        image = ImageEnhance.Contrast(image).enhance(rng.uniform(*part['contrast']))
    if rng.random() < p:
        image = ImageEnhance.Brightness(image).enhance(rng.uniform(*part['brightness']))
    if rotate and rng.random() < p:
        image = image.rotate(rng.uniform(*part['rotate_degrees']), resample=Image.Resampling.BICUBIC,
                             fillcolor=render.border_median(image))
    return image


def example_images(example, epoch, view, windows, t):
    """The images of one example exactly as at inference (plus the epoch's jitter)."""
    from models.qwen3vl import render
    image = render.load_rgb(paths.image_path(example['source_id']))
    if example['task'] == 'crop':
        require(list(image.size) == [example['parent_width'], example['parent_height']],
                f'{example["example_id"]}: parent image size changed')
        crop = jitter(image.crop(tuple(example['box'])), example['example_id'], epoch, t['seed'], t['augmentation'], False)
        return [render.render_strip(crop)]
    image = jitter(image, example['source_id'], epoch, t['seed'], t['augmentation'], True)
    if view == 'nine':
        return render.render_nine(image, windows[example['source_id']])
    return [render.render_strip(image)]


class Examples:
    """Training examples as chat messages; the epoch selects the jitter."""

    def __init__(self, examples, view, windows, t):
        self.examples, self.view, self.windows, self.t = examples, view, windows, t
        self.epoch = 0

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        from models.qwen3vl import prompts
        e = self.examples[index]
        images = example_images(e, self.epoch, self.view, self.windows, self.t)
        trace = dict(example_id=e['example_id'], task=e['task'], epoch=self.epoch,
                     target_sha256=hashlib.sha256(e['target'].encode('utf-8')).hexdigest())
        return {'messages': prompts.messages(images, target=e['target']), 'trace': trace}

    def set_epoch(self, epoch):
        self.epoch = int(epoch)


class OrderedSampler:
    """Visits the examples in the fixed order of the current epoch."""

    def __init__(self, dataset, orders):
        self.dataset, self.orders, self.epoch = dataset, orders, 0

    def __len__(self):
        return len(self.dataset)

    def set_epoch(self, epoch):
        self.epoch = int(epoch)
        self.dataset.set_epoch(epoch)

    def __iter__(self):
        return iter(self.orders[self.epoch])


def verify_consumption(records, examples, orders, s, committed_step=None):
    """The consumed batches must be exactly the planned batches, in order, for every update so far."""
    n, size, accumulation = len(examples), s['micro_batch'], s['accumulation']
    micro = math.ceil(n / size)
    updates = math.ceil(micro / accumulation)
    for index, record in enumerate(records):
        epoch, batch = divmod(index, micro)
        require(epoch < len(orders), 'more batches than the planned epochs')
        expected = [examples[i]['example_id'] for i in orders[epoch][batch * size:(batch + 1) * size]]
        require(record['optimizer_step'] == epoch * updates + batch // accumulation + 1, 'update/batch association drift')
        require([x['example_id'] for x in record['examples']] == expected and
                all(x['epoch'] == epoch for x in record['examples']), f'consumed batch {index} differs from the plan')
    if committed_step is not None:
        epochs, position = divmod(committed_step, updates)
        require(len(records) == epochs * micro + min(position * accumulation, micro),
                'consumed batches do not match the committed update')
    return dict(batches=len(records), examples=sum(len(r['examples']) for r in records))


# ----------------------------------------------------------------------------------------- model

def build_model(base_dir, inference, t):
    """Pinned base + fresh LoRA layout + full mergers in bfloat16, ready for training."""
    from unsloth import FastVisionModel
    import bitsandbytes
    import torch
    location = os.path.relpath(base_dir) if Path(base_dir).resolve().is_relative_to(Path.cwd()) else str(base_dir)
    model, processor = FastVisionModel.from_pretrained(location, max_seq_length=t['context'], load_in_4bit=True,
                                                       use_gradient_checkpointing='unsloth', device_map='sequential',
                                                       local_files_only=True)
    quantized = [n for n, m in model.named_modules() if isinstance(m, bitsandbytes.nn.Linear4bit)]
    require(len(quantized) == reader_model.QUANTIZED_LINEAR_LAYERS and all('.visual.' not in n for n in quantized),
            'the base does not have the expected 4-bit layout')
    a = t['adapter']
    model = FastVisionModel.get_peft_model(model, finetune_vision_layers=True, finetune_language_layers=True,
                                           finetune_attention_modules=True, finetune_mlp_modules=True, r=a['rank'],
                                           lora_alpha=a['alpha'], lora_dropout=0, bias='none',
                                           random_state=a['init_seed'], use_rslora=False,
                                           modules_to_save=reader_model.MERGERS, use_gradient_checkpointing='unsloth',
                                           ensure_weight_tying=False)
    for name, parameter in model.named_parameters():
        if parameter.requires_grad and '.modules_to_save.' in name:
            parameter.data = parameter.data.to(torch.bfloat16)
    trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
    full = {n: p for n, p in trainable.items() if '.modules_to_save.' in n}
    lora_b = {n: p for n, p in trainable.items() if '.lora_B.' in n}
    require(sum(p.numel() for p in full.values()) == reader_model.FULL_MODULE_PARAMETERS, 'full-module scope changed')
    require(sum(p.numel() for p in trainable.values()) == reader_model.TRAINABLE_PARAMETERS, 'trainable scope changed')
    require(len(lora_b) == LORA_B_TENSORS and sum('.visual.' in n for n in lora_b) == VISUAL_LORA_B_TENSORS,
            'LoRA target scope changed')
    require(all(not bool(torch.count_nonzero(p)) for p in lora_b.values()), 'fresh LoRA B tensors must start at zero')
    patch = [m for n, m in model.named_modules() if n.endswith('.visual.patch_embed')]
    require(len(patch) == 1, 'expected one visual patch embedding')
    # Gradient checkpointing needs a graph through the frozen patch embedding to reach the vision adapters.
    patch[0].register_forward_hook(lambda module, args, output: output.requires_grad_(True))
    processor.tokenizer.padding_side = 'left'
    processor.image_processor.size = {'shortest_edge': inference['processor']['shortest_edge'],
                                      'longest_edge': inference['processor']['longest_edge']}
    FastVisionModel.for_training(model)
    return model, processor, trainable, full, lora_b


def optimizer_groups(trainable, o):
    grouped = {}
    for name, parameter in trainable.items():
        if '.lora_A.' in name or '.lora_B.' in name:
            group = ('visual' if '.visual.' in name else 'language') + '_lora_decay'
        else:
            require('.modules_to_save.' in name, f'unexpected trainable parameter {name}')
            group = 'full_no_decay' if parameter.ndim == 1 or name.endswith('.bias') else 'full_decay'
        grouped.setdefault(group, []).append(parameter)
    groups = [{'params': ps, 'group_name': name,
               'lr': o['full_module_learning_rate'] if name.startswith('full_') else o['lora_learning_rate'],
               'weight_decay': 0.0 if name.endswith('no_decay') else o['weight_decay']}
              for name, ps in sorted(grouped.items())]
    require(len({id(p) for g in groups for p in g['params']}) == len(trainable), 'optimizer coverage error')
    return groups


def frozen_hashes(model):
    """SHA-256 of every frozen parameter and buffer (bytes as stored)."""
    import torch
    out = {}
    for kind, items in (('parameter', model.named_parameters()), ('buffer', model.named_buffers())):
        for name, tensor in items:
            if kind == 'parameter' and tensor.requires_grad:
                continue
            raw = tensor.detach().contiguous()
            out[f'{kind}:{name}'] = hashlib.sha256(raw.view(torch.uint8).cpu().numpy().tobytes()).hexdigest() \
                if raw.numel() else 'empty'
    return out


def region(name):
    if '.modules_to_save.' in name:
        return 'full_modules'
    return 'visual_lora' if '.visual.' in name else 'language_lora'


# ----------------------------------------------------------------------------------------- checkpoints and package

def checkpoint_dirs(folder):
    return sorted((p for p in folder.glob('checkpoint-*') if p.is_dir()), key=lambda p: int(p.name.split('-')[-1]))


def validate_checkpoint(path, binding):
    """READY.json, every file's size and SHA-256, the training binding and the progress files agree."""
    ready = read_json(path / 'READY.json')
    require(ready.get('binding') == binding, f'{path.name} belongs to another run configuration')
    files = ready['files']
    require(set(REQUIRED_CHECKPOINT_FILES) <= set(files), f'{path.name}: missing files')
    actual = {str(p.relative_to(path)) for p in path.rglob('*') if p.is_file()} - {'READY.json'}
    require(actual == set(files), f'{path.name}: unexpected or missing files')
    for name, record in files.items():
        require((path / name).stat().st_size == record['bytes'] and sha256(path / name) == record['sha256'],
                f'{path.name}: {name} does not match READY.json')
    state, position = read_json(path / 'trainer_state.json'), read_json(path / 'position.json')
    require(state['global_step'] == position['step'] == ready['step'], f'{path.name}: progress mismatch')
    return ready['step']


def restore_completed_checkpoint(trainer, checkpoint, expected_step):
    """Finish an endpoint export after all updates, without calling Trainer.train() again."""
    saved = read_json(checkpoint / 'trainer_state.json')
    require(saved['global_step'] == expected_step, 'completed checkpoint progress differs from the requested end')
    trainer._load_from_checkpoint(str(checkpoint))
    # Loading weights alone does not restore TrainerState when train() is skipped.
    trainer.state.global_step = saved['global_step']
    trainer.state.epoch = saved.get('epoch')


def export_endpoint(checkpoint, endpoint, inference, role, fold, step, train_rows):
    """The adapter package from a verified checkpoint: tensors byte for byte, a public base reference, a card."""
    staging = endpoint.with_name('.endpoint-staging')
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    shutil.copyfile(checkpoint / 'adapter_model.safetensors', staging / 'adapter_model.safetensors')
    config = read_json(checkpoint / 'adapter_config.json')
    config['base_model_name_or_path'] = inference['base']['repo']
    config['revision'] = inference['base']['revision']
    (staging / 'adapter_config.json').write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')
    (staging / 'README.md').write_text(
        f"# Qwen3-VL 8B line reader ({role}), fold {fold}\n\n"
        f"Adapter package for `{inference['base']['repo']}` at revision `{inference['base']['revision']}`: LoRA rank "
        f"{config['r']} (alpha {config['lora_alpha']}) on the vision and language attention and MLP projections, plus "
        f"the visual merger and the three deepstack mergers in full. Trained by `models/qwen3vl/train.py` with "
        f"`configs/recipes/{role}_train.yaml` on {train_rows} labelled rows (fold {fold} held out) and their word "
        f"crops; endpoint after update {step}. Load with `models/qwen3vl/model.py` (no merge).\n", encoding='utf-8')
    for name in os.listdir(staging):
        with open(staging / name, 'rb') as f:
            os.fsync(f.fileno())
    if endpoint.exists():
        shutil.rmtree(endpoint)
    os.replace(staging, endpoint)
    fsync_dir(endpoint.parent)
    reader_model.check_adapter_config(endpoint, inference)
    return [dict(name=n, bytes=(endpoint / n).stat().st_size, sha256=sha256(endpoint / n))
            for n in ('adapter_model.safetensors', 'adapter_config.json', 'README.md')]


def probe_inputs(processor, example, view, windows, t):
    """One training line at epoch 0 with the inference prompt and the generation prompt (no target)."""
    from models.qwen3vl import prompts
    images = example_images(example, 0, view, windows, t)
    text = processor.apply_chat_template(prompts.messages(images), tokenize=False, add_generation_prompt=True)
    return processor(text=[text], images=[images], padding=True, add_special_tokens=False, return_tensors='pt')


def probe_logits(model, inputs):
    import torch
    with torch.inference_mode():
        out = model(**{k: v.to('cuda') for k, v in inputs.items()}, logits_to_keep=1)
    return out.logits[:, -1, :].float().cpu()


# ----------------------------------------------------------------------------------------- held-out decode

def evaluate(args, role, fold, inference, inference_sha, base_dir, endpoint, train_dir):
    """Fold `fold`'s held-out rows decoded from endpoint/ through the inference code (fresh processes)."""
    from models.qwen3vl import predict
    ids = predict.rows_for('oof', fold, args.eval_limit)
    views, views_sha = None, None
    if inference['view'] == 'nine':
        from preprocessing.views import load_views
        stamp, views = load_views(args.release, 'oof', ids, allow_smoke=args.eval_limit is not None)
        views_sha = stamp['jsonl_sha256']
    out = train_dir / 'heldout'
    out.mkdir(exist_ok=True)

    class HeldoutJob(predict.Job):
        def worker_spec(self, phase, batch_starts=None):
            spec = super().worker_spec(phase, batch_starts)
            spec['cache'] = str(out / 'work' / f'cache-{phase}')
            return spec

    job = HeldoutJob(role, args.release, fold, 'oof', ids, views, base_dir, endpoint, inference, inference_sha,
                     sha256(endpoint / 'adapter_model.safetensors'), views_sha, args.eval_limit, out / f'f{fold}.csv')
    job.work = out / 'work'
    gpu = predict.visible_gpus()[0]
    started = now()
    beam = predict.run_worker_process(job, 'beam', gpu)
    size = inference['decode']['batch']
    starts = predict.batch_starts_for(ids, [r['ID'] for r in beam['rows'] if predict.unresolved(r)], size)
    fallback = predict.run_worker_process(job, 'fallback', gpu, starts) if starts else None
    side = predict.finish_job(job, beam, fallback, started)
    result = dict(rows=side['rows'], csv=shown(out / f'f{fold}.csv'), csv_sha256=side['csv_sha256'],
                  no_answer=side['no_answer'], seconds_per_row=side['timing']['beam']['per_row_s'])
    core = paths.ROOT / '.venvs' / 'core' / 'bin' / 'python'
    if core.is_file():
        code = ('import csv, json, sys\nfrom common import data, metrics\n'
                'refs = dict(data.train_rows())\n'
                'with open(sys.argv[1], newline="", encoding="utf-8") as f:\n'
                '    pred = {r["ID"]: r["text"] for r in csv.DictReader(f)}\n'
                'print(json.dumps(metrics.score_ids(list(pred), refs, pred)))\n')
        done = subprocess.run([str(core), '-c', code, str(out / f'f{fold}.csv')], cwd=paths.ROOT, capture_output=True,
                              text=True, env=dict(os.environ, PYTHONPATH=str(paths.ROOT), CUDA_VISIBLE_DEVICES=''))
        result['score'] = json.loads(done.stdout) if done.returncode == 0 else f'n/r: scoring failed ({done.stderr[-300:]})'
    else:
        result['score'] = 'n/r: core environment missing (bash install/install.sh core)'
    write_json(out / 'score.json', result)
    return result


# ----------------------------------------------------------------------------------------- run

def resolve_run(args, role, fold):
    """Everything a run depends on (equal configs mean an exact continuation is possible) and this attempt's end.

    The end (--max-steps) is kept out of the config: it changes where an attempt stops, never an update, so a run
    that ended early continues under the same config (and its checkpoints stay valid) with a later end."""
    from models.qwen3vl import predict
    inference, t, recipe_files = load_recipes(role)
    view = ROLES[role]
    examples, inputs = training_examples(args.release, fold, t, args.crops_from)
    windows = None
    if view == 'nine':
        windows, window_source = training_windows(args.release, sorted({e['source_id'] for e in examples
                                                                        if e['task'] == 'line'}), args.align_from)
        inputs.update(window_source)
    sched = plan(len(examples), t['schedule'])
    limit = sched['endpoint'] if args.max_steps is None else min(args.max_steps, sched['endpoint'])
    part = predict.manifest_part(role)
    require(part is not None, f'artifacts/manifests/parts/{role}.json is missing')
    base_dir = paths.UPSTREAM / inference['base']['dir']
    config = dict(role=role, fold=fold, release=args.release, recipes=recipe_files, training=t, view=view,
                  base=dict(repo=inference['base']['repo'], revision=inference['base']['revision'],
                            dir=shown(base_dir), files_sha256=canonical_sha256(part['base']['files'])),
                  inputs=inputs, schedule=sched, code_sha256=code_sha256())
    return inference, t, examples, windows, config, base_dir, part, limit


def main(argv=None):
    p = step_parser('Train one fold of a Qwen3-VL reader from the pinned base (fresh adapters).')
    p.add_argument('--role', choices=sorted(ROLES), required=True)
    p.add_argument('--fold', type=int, required=True, choices=data.FOLDS)
    p.add_argument('--max-steps', type=int, default=None,
                   help='end this run at update N (bounded tests; a later --resume may go further)')
    p.add_argument('--stop-after', type=int, default=None, help='pause at update N (checkpoint; continue with --resume)')
    p.add_argument('--resume', action='store_true', help='continue from the newest verified checkpoint')
    p.add_argument('--eval-limit', type=int, default=None, help='decode only the first N held-out rows')
    p.add_argument('--no-eval', action='store_true', help='skip the held-out decode')
    p.add_argument('--check-frozen', action='store_true', help='hash frozen tensors before and after; record changes')
    p.add_argument('--align-from', default=None, help="aligner output of another release's run folder (a name)")
    p.add_argument('--crops-from', default=None, help="crop bank of another release's run folder (a name)")
    args = p.parse_args(argv)
    if sys.flags.hash_randomization:
        raise SystemExit('error: PYTHONHASHSEED=0 is required (scripts/common.sh sets it)')
    if args.max_steps is not None and args.max_steps < 1:
        raise SystemExit('error: --max-steps must be at least 1')
    if args.stop_after is not None and args.stop_after < 1:
        raise SystemExit('error: --stop-after must be at least 1')
    if args.eval_limit is not None and (args.eval_limit < 1 or args.no_eval):
        raise SystemExit('error: --eval-limit must be at least 1 and cannot be combined with --no-eval')
    if args.limit is not None:
        raise SystemExit('error: --limit has no meaning for training; use --max-steps (and --eval-limit)')
    if args.ids is not None:
        raise SystemExit('error: --ids has no meaning for training')
    if args.align_from and ROLES[args.role] != 'nine':
        raise SystemExit('error: --align-from applies to the nine-view role only (the strip role reads no word '
                         'boundaries; its crops come from --crops-from)')
    if len([g for g in os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',') if g.strip()]) != 1:
        raise SystemExit('error: training uses exactly one GPU (CUDA_VISIBLE_DEVICES; the scripts take --gpus N)')
    role, fold = args.role, args.fold
    train_dir = paths.run_dir(args.release) / 'train' / f'{role}_f{fold}'
    signal.signal(signal.SIGTERM, _terminated)
    check_eval_inputs(args, fold, ROLES[role])          # fail now, not after hours of training

    inference, t, examples, windows, config, base_dir, part, limit = resolve_run(args, role, fold)
    s = t['schedule']
    if train_dir.exists() and args.force:
        moved = train_dir.with_name(f'{train_dir.name}.old-{datetime.now().strftime("%Y%m%dT%H%M%S")}')
        os.replace(train_dir, moved)
        print(f'--force: previous run folder kept as {shown(moved)}', flush=True)
    if (train_dir / 'config.json').exists():
        require(args.resume, f'{shown(train_dir)} already holds a run; use --resume to continue or --force to restart')
        previous = read_json(train_dir / 'config.json')
        require(previous == config, f'{shown(train_dir)} was started with other inputs, recipe or code; use --force')
    elif args.resume:
        print('--resume: no earlier run here; starting from the base', flush=True)
    train_dir.mkdir(parents=True, exist_ok=True)
    checkpoints = train_dir / 'checkpoints'
    checkpoints.mkdir(exist_ok=True)
    for stale in checkpoints.glob('.saving-*'):
        shutil.rmtree(stale)                            # an interrupted save never became a checkpoint

    # Every attempt compiles from an empty cache, as a fresh run does; a stopped attempt may have left one behind.
    shutil.rmtree(train_dir / 'cache', ignore_errors=True)
    os.environ.update(reader_model.process_environment(train_dir / 'cache'))
    from common.progress import StepLog
    with StepLog(args.release, f'train_{role}_f{fold}', packages=PACKAGES,
                 extra=dict(role=role, fold=fold, limit=limit)) as log:
        cache = {}
        from models.qwen3vl import predict
        predict.verify_files(base_dir, part['base']['files'], cache)        # the pinned base, byte for byte
        write_json(train_dir / 'config.json', config)
        orders = epoch_orders(len(examples), t['data_seed'], s['epochs'])
        order_record = dict(examples=[e['example_id'] for e in examples], orders=orders)
        if (train_dir / 'data_order.json').exists():
            require(read_json(train_dir / 'data_order.json') == order_record, 'data order changed; use --force')
        else:
            write_json(train_dir / 'data_order.json', order_record)
        binding = dict(config_sha256=canonical_sha256(config), order_sha256=canonical_sha256(order_record))
        summary = run_training(args, role, fold, inference, t, examples, windows, orders, config, base_dir,
                               train_dir, binding, log, limit)
        log.metric(status=summary['status'], step=summary['step'])
        if summary['status'] == 'interrupted':
            raise SystemExit(INTERRUPTED)           # run.json: interrupted; continue with --resume
    return 0


def run_training(args, role, fold, inference, t, examples, windows, orders, config, base_dir, train_dir, binding, log,
                 limit):
    from unsloth import FastVisionModel
    from unsloth.trainer import UnslothVisionDataCollator
    from trl import SFTConfig, SFTTrainer
    from transformers import TrainerCallback, enable_full_determinism
    from transformers.optimization import get_scheduler
    import bitsandbytes
    import numpy as np
    import torch
    from peft import get_peft_model_state_dict
    from safetensors import safe_open

    view, sched, s, o = ROLES[role], config['schedule'], t['schedule'], t['optimizer']
    per_epoch = sched['updates_per_epoch']
    checkpoints = train_dir / 'checkpoints'
    started, started_at = time.monotonic(), now()
    enable_full_determinism(t['seed'])
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    require(torch.cuda.device_count() == 1, 'exactly one visible GPU is required')

    # resume point: the newest checkpoint that verifies; others are set aside, never used
    checkpoint = None
    for candidate in reversed(checkpoint_dirs(checkpoints)):
        try:
            validate_checkpoint(candidate, binding)
            checkpoint = candidate
            break
        except Exception as error:  # noqa: BLE001 - every failure means "not usable"
            print(f'skipping checkpoint {candidate.name}: {error}', flush=True)
            candidate.rename(checkpoints / f'.rejected-{candidate.name}-{int(time.time())}')
    resume_step = int(checkpoint.name.split('-')[-1]) if checkpoint else 0
    require(resume_step == 0 or args.resume, 'checkpoints exist; use --resume')
    require(resume_step <= limit, f'the newest checkpoint (update {resume_step}) lies beyond the requested end '
                                  f'(update {limit}); pass a larger --max-steps (or none), or --force to restart')

    model, processor, trainable, full, lora_b = build_model(base_dir, inference, t)
    frozen_before = frozen_hashes(model) if args.check_frozen else None
    initial = ({n: p.detach().cpu().clone() for n, p in trainable.items()} if args.check_frozen else None)
    merger_start = {n: p.detach().clone() for n, p in full.items()}
    lora_b_start = {n: p.detach().clone() for n, p in lora_b.items()}

    dataset = Examples(examples, view, windows, t)
    sampler = OrderedSampler(dataset, orders)
    base_collator = UnslothVisionDataCollator(model, processor, max_seq_length=t['context'], resize='max',
                                              train_on_responses_only=True, instruction_part=INSTRUCTION,
                                              response_part=RESPONSE, completion_only_loss=True)
    base_collator.truncation = False
    marker = processor.tokenizer.encode(RESPONSE, add_special_tokens=False)
    specials = set(processor.tokenizer.all_special_ids)

    def collate(items):
        batch = base_collator([{'messages': x['messages']} for x in items])
        groups = [[c['image'] for c in x['messages'][0]['content'] if c['type'] == 'image'] for x in items]
        require(all(len(g) == (9 if (x['trace']['task'] == 'line' and view == 'nine') else 1)
                    for x, g in zip(items, groups)), 'wrong image count for an example')
        grids = batch['image_grid_thw'].tolist()
        require(grids == [[1, im.height // 16, im.width // 16] for g in groups for im in g],
                'the processor resized or reordered the images')
        require(int(batch['pixel_values'].shape[0]) == sum(a * b * c for a, b, c in grids), 'pixel/grid mismatch')
        require(batch['input_ids'].shape[1] <= t['context'], 'an example exceeds the context; refusing to truncate')
        trace = []
        for x, ids, labels, mask in zip(items, batch['input_ids'].tolist(), batch['labels'].tolist(),
                                        batch['attention_mask'].tolist()):
            starts = [i for i in range(len(ids) - len(marker) + 1) if ids[i:i + len(marker)] == marker]
            require(len(starts) == 1, 'expected exactly one assistant turn')
            boundary = starts[0] + len(marker)
            require(all(v == -100 for v in labels[:boundary]), 'prompt tokens entered the loss')
            require(all(labels[i] == -100 for i in range(len(ids)) if not mask[i]), 'padding entered the loss')
            require(all(labels[i] == ids[i] for i in range(boundary, len(ids)) if mask[i] and ids[i] not in specials),
                    'a target token was masked')
            response = [ids[i] for i in range(boundary, len(ids)) if mask[i]]
            text = processor.tokenizer.decode(response, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            require(text.strip() == x['messages'][-1]['content'][0]['text'].strip(),
                    f'{x["trace"]["example_id"]}: the supervised tokens do not spell the target')
            trace.append(dict(x['trace'], supervised_tokens=sum(v != -100 for v in labels)))
        batch['_trace'] = trace
        return batch

    probe = collate([dataset[sampler.orders[0][0]]])
    print(f'{role} f{fold}: first example supervises {int((probe["labels"] != -100).sum())} tokens', flush=True)
    del probe

    optimizer = bitsandbytes.optim.AdamW8bit(optimizer_groups(trainable, o), betas=tuple(o['betas']), eps=o['eps'])
    scheduler = get_scheduler('cosine', optimizer, num_warmup_steps=sched['warmup'], num_training_steps=sched['horizon'])

    consumption = train_dir / 'consumption.jsonl'
    consumed = []
    if checkpoint is not None:
        consumed = [json.loads(line) for line in (checkpoint / 'consumption.jsonl').read_text().splitlines() if line]
        verify_consumption(consumed, examples, orders, s, resume_step)
    with open(consumption.with_suffix('.tmp'), 'w', encoding='utf-8') as f:
        for record in consumed:
            f.write(json.dumps(record) + '\n')
    os.replace(consumption.with_suffix('.tmp'), consumption)
    restored = {}
    state = dict(regions=set(), health=None, used_lr=0.0, lrs={})
    keep_steps = {per_epoch * (e + 1) for e in range(s['epochs'])} | {limit}

    class ReaderTrainer(SFTTrainer):
        def training_step(self, model, inputs, num_items_in_batch=None):
            trace = inputs.pop('_trace')
            loss = super().training_step(model, inputs, num_items_in_batch)
            record = dict(optimizer_step=int(self.state.global_step) + 1, examples=trace)
            consumed.append(record)
            append_jsonl(consumption, record)
            return loss

        def _get_train_sampler(self, train_dataset=None):
            return sampler

        def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
            validate_checkpoint(Path(resume_from_checkpoint), binding)
            super()._load_from_checkpoint(resume_from_checkpoint, model=model)
            live = get_peft_model_state_dict(self.model)
            with safe_open(str(Path(resume_from_checkpoint) / 'adapter_model.safetensors'), framework='pt') as saved:
                require(set(saved.keys()) == set(live), 'restored adapter keys differ')
                require(all(torch.equal(saved.get_tensor(k), live[k].detach().cpu()) for k in saved.keys()),
                        'adapter restoration failed')
            for n, p in full.items():
                merger_start[n] = p.detach().clone()
            for n, p in lora_b.items():
                lora_b_start[n] = p.detach().clone()
            restored['adapter'] = True

        def _load_rng_state(self, checkpoint):
            saved = torch.load(Path(checkpoint) / 'rng_state.pth', map_location='cpu', weights_only=False)
            random.setstate(saved['python'])
            np.random.set_state(saved['numpy'])
            torch.random.set_rng_state(saved['cpu'])
            torch.cuda.set_rng_state(saved['cuda'])
            require(random.getstate() == saved['python'] and torch.equal(torch.random.get_rng_state(), saved['cpu'])
                    and torch.equal(torch.cuda.get_rng_state(), saved['cuda']), 'RNG restoration failed')
            restored['rng'] = True

        def _load_optimizer_and_scheduler(self, checkpoint):
            super()._load_optimizer_and_scheduler(checkpoint)
            if checkpoint:
                for filename, live in (('optimizer.pt', self.optimizer.state_dict()),
                                       ('scheduler.pt', self.lr_scheduler.state_dict())):
                    saved = torch.load(Path(checkpoint) / filename, map_location='cpu', weights_only=False)
                    require(same_state(saved, live), f'{filename} was not restored exactly')
                restored['optimizer_scheduler'] = True

        def _save_checkpoint(self, model, trial):
            step = int(self.state.global_step)
            destination = checkpoints / f'checkpoint-{step}'
            require(not destination.exists(), f'refusing to replace {destination.name}')
            staging = Path(tempfile.mkdtemp(prefix='.saving-', dir=checkpoints))
            previous = self.args.output_dir
            try:
                self.args.output_dir = str(staging)
                super()._save_checkpoint(model, trial)
            finally:
                self.args.output_dir = previous
            pending = staging / destination.name
            if (staging / 'README.md').is_file():
                os.remove(staging / 'README.md')
            write_json(pending / 'position.json', dict(step=step, epoch=float(self.state.epoch)))
            verify_consumption(consumed, examples, orders, s, step)
            shutil.copyfile(consumption, pending / 'consumption.jsonl')
            files = {}
            for path in sorted(pending.rglob('*')):
                if path.is_file():
                    with open(path, 'rb') as f:
                        os.fsync(f.fileno())
                    files[str(path.relative_to(pending))] = dict(bytes=path.stat().st_size, sha256=sha256(path))
            write_json(pending / 'READY.json', dict(step=step, binding=binding, files=files, written=now()))
            validate_checkpoint(pending, binding)
            os.replace(pending, destination)
            fsync_dir(checkpoints)
            staging.rmdir()
            complete = checkpoint_dirs(checkpoints)
            for old in complete[:-t['keep_checkpoints']]:
                if int(old.name.split('-')[-1]) not in keep_steps:
                    shutil.rmtree(old)

    def same_state(a, b):
        if isinstance(a, torch.Tensor):
            return isinstance(b, torch.Tensor) and a.dtype == b.dtype and torch.equal(a.cpu(), b.cpu())
        if isinstance(a, dict):
            return isinstance(b, dict) and a.keys() == b.keys() and all(same_state(a[k], b[k]) for k in a)
        if isinstance(a, (list, tuple)):
            return type(a) is type(b) and len(a) == len(b) and all(same_state(x, y) for x, y in zip(a, b))
        return a == b

    telemetry = train_dir / 'telemetry.jsonl'
    health_step = min(resume_step + 3, limit)
    stop = dict(requested=False)

    def request_stop(signum, frame):
        if stop['requested']:
            raise SystemExit(128 + signum)          # a second request: stop at once (the newest checkpoint stays)
        stop['requested'] = True                    # finish the update in progress, write a checkpoint, then stop

    class Progress(TrainerCallback):
        def on_epoch_begin(self, args_, state_, control, **kwargs):
            # Set the epoch on the sampler itself: a resumed epoch's batch-skipping wrapper may not forward it.
            sampler.set_epoch(int(state_.epoch or 0))

        def on_step_begin(self, args_, state_, control, **kwargs):
            state['lrs'] = {g['group_name']: float(g['lr']) for g in optimizer.param_groups}
            state['used_lr'] = max(state['used_lr'], max(state['lrs'].values()))

        def on_pre_optimizer_step(self, args_, state_, control, **kwargs):
            if state_.global_step < health_step:
                for name, parameter in trainable.items():
                    if parameter.grad is not None:
                        require(bool(torch.isfinite(parameter.grad).all()), f'non-finite gradient in {name}')
                        if bool(torch.count_nonzero(parameter.grad)):
                            state['regions'].add(region(name))

        def on_step_end(self, args_, state_, control, **kwargs):
            step = int(state_.global_step)
            control.should_save = (step % t['checkpoint_every'] == 0 or step in keep_steps
                                   or step == args.stop_after)
            if stop['requested']:
                control.should_save = control.should_training_stop = True
            if step == health_step:
                moved_b = [n for n, p in lora_b.items() if not torch.equal(lora_b_start[n], p.detach())]
                moved_full = {m for m in reader_model.MERGERS
                              if any(m in n and not torch.equal(merger_start[n], p.detach()) for n, p in full.items())}
                record = dict(step=step, from_step=resume_step, gradient_regions=sorted(state['regions']),
                              max_learning_rate_used=state['used_lr'], lora_b_moved=len(moved_b),
                              lora_b_total=len(lora_b), full_modules_moved=sorted(moved_full), at=now())
                require(state['regions'] == {'visual_lora', 'language_lora', 'full_modules'},
                        f'gradients did not reach every trained part: {sorted(state["regions"])}')
                if state['used_lr'] > 0:
                    require(len(moved_b) == len(lora_b), 'some LoRA B tensors did not move')
                    require(moved_full == set(reader_model.MERGERS), 'some full modules did not move')
                record['passed'] = True
                state['health'] = record
                write_json(train_dir / 'health.json', record)

        def on_log(self, args_, state_, control, logs=None, **kwargs):
            if resume_step and state_.global_step > resume_step:
                require(all(restored.get(k) for k in ('adapter', 'optimizer_scheduler', 'rng')),
                        'an update ran before the full state was restored')
            if logs and 'loss' in logs:
                loss, norm = float(logs['loss']), float(logs['grad_norm'])
                require(math.isfinite(loss) and math.isfinite(norm), 'non-finite loss or gradient norm')
                batches = [r for r in consumed if r['optimizer_step'] == state_.global_step]
                ids = [x['example_id'] for r in batches for x in r['examples']]
                append_jsonl(telemetry, dict(step=int(state_.global_step), epoch=float(state_.epoch), loss=loss,
                                             gradient_norm=norm, learning_rates=state['lrs'], examples=len(ids),
                                             examples_sha256=hashlib.sha256('\n'.join(ids).encode()).hexdigest(),
                                             peak_gpu_bytes=int(torch.cuda.max_memory_allocated()), at=now()))
                log.current = int(state_.global_step) - resume_step
                log.peak_gpu_memory = int(torch.cuda.max_memory_allocated())
                log.event()

        def on_save(self, args_, state_, control, **kwargs):
            if args.stop_after is not None and state_.global_step == args.stop_after < limit:
                control.should_training_stop = True

    trainer = ReaderTrainer(
        model=model, processing_class=processor, data_collator=collate, train_dataset=dataset,
        optimizers=(optimizer, scheduler), callbacks=[Progress()],
        args=SFTConfig(output_dir=str(checkpoints), per_device_train_batch_size=s['micro_batch'],
                       gradient_accumulation_steps=s['accumulation'], max_steps=limit,
                       learning_rate=o['lora_learning_rate'], optim='adamw_8bit', lr_scheduler_type='cosine',
                       warmup_steps=0, max_grad_norm=t['clip_grad_norm'], weight_decay=0.0, bf16=True, fp16=False,
                       tf32=False, full_determinism=True, seed=t['seed'], data_seed=t['data_seed'],
                       accelerator_config={'use_seedable_sampler': False}, dataloader_num_workers=0,
                       dataloader_drop_last=False, remove_unused_columns=False, max_length=t['context'],
                       dataset_text_field='', dataset_kwargs={'skip_prepare_dataset': True},
                       completion_only_loss=True, packing=False, report_to='none', eval_strategy='no',
                       save_strategy='no', save_only_model=False, save_total_limit=None, ignore_data_skip=False,
                       logging_steps=1, logging_first_step=True, logging_nan_inf_filter=False))
    require(trainer.optimizer is optimizer and trainer.lr_scheduler is scheduler, 'the optimizer or schedule was replaced')
    # Progress counts this attempt's updates, so its rate and ETA stay right after a resume.
    log.begin(f'train from update {resume_step}' if resume_step else 'train', limit - resume_step)
    if resume_step < limit:
        print(f'{role} f{fold}: {"resuming at update " + str(resume_step) if resume_step else "starting from the base"}; '
              f'{len(examples)} examples ({config["inputs"]["lines"]} lines, {config["inputs"]["crops"]} crops), '
              f'{sched["updates_per_epoch"]} updates per epoch, horizon {sched["horizon"]}, warm-up {sched["warmup"]}, '
              f'stop at {limit}', flush=True)
        previous = signal.signal(signal.SIGTERM, request_stop)
        try:
            trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
        finally:
            signal.signal(signal.SIGTERM, previous)
    else:
        restore_completed_checkpoint(trainer, checkpoint, resume_step)
    step = int(trainer.state.global_step)
    summary = dict(role=role, fold=fold, release=args.release, step=step, limit=limit, horizon=sched['horizon'],
                   resumed=dict(checkpoint=checkpoint.name, step=resume_step) if checkpoint else None,
                   health=state['health'], started=started_at, finished=None)
    if stop['requested']:
        validate_checkpoint(checkpoints / f'checkpoint-{step}', binding)
        summary.update(status='interrupted', seconds=round(time.monotonic() - started, 1), finished=now())
        write_json(train_dir / 'summary.json', summary)
        print(f'{role} f{fold}: stopped on request after update {step} (checkpoint-{step} written); continue with '
              '--resume', flush=True)
        return summary
    if step < limit:
        summary.update(status='paused', seconds=round(time.monotonic() - started, 1), finished=now())
        write_json(train_dir / 'summary.json', summary)
        print(f'{role} f{fold}: paused after update {step} of {limit} (checkpoint-{step}); continue with --resume',
              flush=True)
        return summary
    endpoint_checkpoint = checkpoints / f'checkpoint-{limit}'
    validate_checkpoint(endpoint_checkpoint, binding)
    verify_consumption(consumed, examples, orders, s, limit)

    if args.check_frozen:
        frozen_after = frozen_hashes(model)
        require(frozen_after == frozen_before, 'a frozen base tensor changed')
        changed = {}
        for name, parameter in trainable.items():
            changed.setdefault(region(name), [0, 0])
            changed[region(name)][1] += 1
            if not torch.equal(initial[name], parameter.detach().cpu()):
                changed[region(name)][0] += 1
        summary['frozen'] = dict(tensors=len(frozen_before), unchanged=True,
                                 frozen_sha256=canonical_sha256(frozen_before))
        summary['trainable_changed'] = {k: dict(changed=v[0], total=v[1]) for k, v in sorted(changed.items())}
        del initial

    files = export_endpoint(endpoint_checkpoint, train_dir / 'endpoint', inference, role, fold, limit,
                            config['inputs']['lines'])
    # Reload check: the package, loaded by the inference loader, must hold exactly the trained tensors and give
    # bit-identical logits. The trained model first loses the bf16-autocast wrapper that mixed-precision training
    # put around its forward, so both probes run the plain inference path; both run with torch.compile set to
    # eager, because the compiled graphs left in this process by training differ from those of a fresh load.
    model = trainer.accelerator.unwrap_model(trainer.model, keep_fp32_wrapper=False)
    require('_original_forward' not in model.__dict__, 'the mixed-precision forward wrapper is still in place')
    trained_state = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}
    first_line = next(e for e in (examples[i] for i in orders[0]) if e['task'] == 'line')
    inputs = probe_inputs(processor, first_line, view, windows, t)
    FastVisionModel.for_inference(model)
    processor.tokenizer.padding_side = 'left'
    with torch.compiler.set_stance('force_eager'):
        reference = probe_logits(model, inputs)
    del trainer, optimizer, scheduler, model, trainable, full, lora_b, merger_start, lora_b_start
    gc.collect()
    torch.cuda.empty_cache()
    reloaded_model, _, info = reader_model.load_reader(base_dir, train_dir / 'endpoint', inference,
                                                       inference['decode']['seed'])
    live = get_peft_model_state_dict(reloaded_model)
    tensors_identical = set(live) == set(trained_state) and all(
        live[k].dtype == trained_state[k].dtype and torch.equal(live[k].detach().cpu(), trained_state[k])
        for k in trained_state)
    with torch.compiler.set_stance('force_eager'):
        reloaded = probe_logits(reloaded_model, inputs)
    identical = bool(torch.equal(reference, reloaded))
    del reloaded_model, live
    gc.collect()
    torch.cuda.empty_cache()
    require(tensors_identical, 'the reloaded package does not hold exactly the trained tensors')
    require(identical, f'the reloaded package gives other logits (max difference '
                       f'{float((reference - reloaded).abs().max())})')
    summary.update(status='complete' if limit == sched['endpoint'] else 'stopped',
                   endpoint=dict(path=shown(train_dir / 'endpoint'), files=files, reload_identical=identical,
                                 tensors_identical=tensors_identical, tensors=len(trained_state),
                                 probe=dict(example=first_line['example_id'], logits_shape=list(reference.shape),
                                            compile_stance='force_eager')),
                   peak_gpu_bytes=int(torch.cuda.max_memory_allocated()), seconds=round(time.monotonic() - started, 1),
                   finished=now())
    write_json(train_dir / 'summary.json', summary)
    print(f'{role} f{fold}: endpoint written after update {limit} ({summary["status"]}); the reloaded package gives '
          f'identical logits', flush=True)
    if not args.no_eval:
        summary['heldout'] = evaluate(args, role, fold, inference, config['recipes']['inference_sha256'], base_dir,
                                      train_dir / 'endpoint', train_dir)
        write_json(train_dir / 'summary.json', summary)
        print(f'{role} f{fold}: held-out rows decoded: {summary["heldout"]["rows"]}; score '
              f'{summary["heldout"]["score"] if isinstance(summary["heldout"]["score"], str) else round(summary["heldout"]["score"]["similarity"], 6)}',
              flush=True)
    shutil.rmtree(train_dir / 'cache', ignore_errors=True)
    return summary


if __name__ == '__main__':
    sys.exit(main())
