"""Load the pinned Qwen3.5-9B base plus one fold's adapter package, and decode line images.

Package format (weights/releases/<release>/<role>/f<k>/):
  adaptation.safetensors  718 float32 tensors: LoRA A/B matrices (rank 32, alpha 32) for the vision
                          blocks' attention and MLP projections and the language model's attention,
                          linear-attention and MLP projections, plus the complete visual merger
                          (norm and two linear layers).
  adaptation.json         descriptor: base repository and revision, LoRA settings, target modules,
                          tensor names, dtypes and shapes, file and tensor hashes.
The base (weights/upstream/Qwen--Qwen3.5-9B@c2022362/) is the public Qwen/Qwen3.5-9B checkpoint at
revision c202236235762e1c871ad0ccb60c8ee5ba337b9a, loaded in bfloat16 with its own processor,
tokenizer and chat template. The adapter is injected with PEFT and never merged or converted.

Decoding policy (bound by configs/recipes/qwen35_*.yaml):
  * bfloat16 base weights, float32 LoRA and merger weights, bfloat16 autocast, SDPA attention with the
    flash kernel (memory-efficient and cuDNN attention kernels disabled), deterministic algorithms,
    no TF32, and the linear-attention layers on the flash-linear-attention and causal-conv1d kernels;
  * one row per generate call; beam search with 4 beams, no sampling, length penalty 1.0, no early
    stopping, at most 256 new tokens; the tokenizer's end token and the model's end-of-text token both
    stop a beam;
  * the answer is the decoded token text before the first stop token, special tokens kept, no
    clean-up of spaces;
  * a row that reaches 256 tokens without a stop token is passed through the repetition guard, which
    cuts a trailing cycle (period 1-60 characters, at least three repeats) back to one copy;
  * a capped row that the guard leaves unchanged is decoded again greedily (same cap and guard) in a
    fresh process; its result replaces the beam answer.
"""
import hashlib
import importlib.metadata
import inspect
import json
import math
import os
import random
import re
import time
from pathlib import Path

# Deterministic CUDA math must be configured before torch initialises CUDA.
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('NVIDIA_TF32_OVERRIDE', '0')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

import numpy as np  # noqa: E402
import torch  # noqa: E402

from common.io import sha256  # noqa: E402
from models.qwen35.prompts import IMAGE_COUNT, prompt_text  # noqa: E402

TRANSFORMERS_VERSION = '5.17.0'
VISION_PATTERN = r'model\.visual\.blocks\.\d+\.(attn\.(qkv|proj)|mlp\.linear_fc[12])'
LANGUAGE_PATTERN = (r'model\.language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|'
                    r'linear_attn\.(in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)|mlp\.(gate_proj|up_proj|down_proj))')
FULL_MODULES = ('model.visual.merger',)
LORA_INIT_SEED = 42           # initial LoRA values are overwritten by the package; kept for a fixed state
# Environment the decoding policy was qualified with; the step scripts export it before Python starts.
REQUIRED_ENV = {'PYTHONHASHSEED': '20260811', 'CUBLAS_WORKSPACE_CONFIG': ':4096:8', 'OMP_NUM_THREADS': '1'}
KERNEL_SYMBOLS = {'causal_conv1d_fn': 'causal_conv1d', 'causal_conv1d_update': 'causal_conv1d',
                  'torch_chunk_gated_delta_rule': 'fla', 'torch_recurrent_gated_delta_rule': 'fla'}


# ----------------------------------------------------------------------------------------- runtime

def check_environment():
    wrong = {k: os.environ.get(k) for k, v in REQUIRED_ENV.items() if os.environ.get(k) != v}
    if wrong:
        raise RuntimeError(f'environment must be set before Python starts: {REQUIRED_ENV}; found {wrong}. '
                           'Run through scripts/12_qwen35_strip.sh or scripts/13_qwen35_nine.sh')


def configure_runtime(seed, attention):
    """Deterministic kernels, no TF32 or reduced-precision reductions, one CPU thread, fixed SDPA set."""
    if attention not in ('sdpa', 'eager'):
        raise ValueError(f'unknown attention implementation: {attention}')
    check_environment()
    random.seed(seed)
    np.random.seed(seed % 2 ** 32)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.enable_flash_sdp(attention == 'sdpa')
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.backends.cuda.enable_cudnn_sdp(False)


def kernel_report(require_fast=True):
    """Which implementation transformers selected for the linear-attention and short-convolution calls."""
    import transformers.models.qwen3_5.modeling_qwen3_5 as module
    observed = {}
    for symbol, prefix in KERNEL_SYMBOLS.items():
        function, seen, selection = getattr(module, symbol), set(), None
        while callable(function) and id(function) not in seen:
            seen.add(id(function))
            try:
                closed = inspect.getclosurevars(function).nonlocals
            except (TypeError, ValueError):
                closed = {}
            if 'implementation' in closed and 'is_new_implementation' in closed:
                impl = closed['implementation']
                filename = inspect.getsourcefile(impl)
                name = getattr(impl, '__module__', '')
                selection = {'module': name, 'name': getattr(impl, '__name__', type(impl).__name__),
                             'optimized': bool(closed['is_new_implementation']) and name.startswith(prefix),
                             'source_sha256': hashlib.sha256(Path(filename).read_bytes()).hexdigest() if filename else None}
                break
            function = getattr(function, '__wrapped__', None)
        if selection is None:
            raise RuntimeError(f'unexpected kernel routing in transformers for {symbol}')
        observed[symbol] = selection
    fast = all(v['optimized'] for v in observed.values())
    if require_fast and not fast:
        raise RuntimeError('the linear-attention layers would run on the slow reference path; install the '
                           'pinned flash-linear-attention and causal-conv1d packages (bash install/install.sh qwen35)')
    versions = {}
    for name in ('transformers', 'torch', 'flash-linear-attention', 'causal-conv1d', 'triton', 'peft'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {'optimized': fast, 'symbols': observed, 'packages': versions}


def state_digest(state):
    """SHA-256 over a {name: tensor} state: names, dtypes, shapes and raw values, in sorted name order."""
    digest = hashlib.sha256()
    digest.update(b'dict{')
    for key in sorted(state, key=lambda k: (type(k).__name__, repr(k))):
        raw = (json.dumps(key, ensure_ascii=False, sort_keys=True, separators=(',', ':')) + '\n').encode('utf-8')
        digest.update(str(len(raw)).encode() + b':' + raw)
        tensor = state[key].detach().cpu().contiguous()
        digest.update(f'tensor:{tensor.dtype}:{tuple(tensor.shape)}:'.encode())
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    digest.update(b'}')
    return digest.hexdigest()


# ----------------------------------------------------------------------------------------- file checks

_VERIFIED = set()


def verify_files(directory, files, check_hashes=True):
    """Every listed file exists as a real file with the listed size (and SHA-256, once per process)."""
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f'weights missing: {directory} (run scripts/01_get_weights.sh)')
    for f in files:
        path = directory / Path(f['path']).name
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError(f'weight file missing or a link: {path}')
        stat = path.stat()
        if stat.st_size != f['bytes']:
            raise ValueError(f'weight file has the wrong size: {path}')
        key = (str(path.resolve()), stat.st_size, stat.st_mtime_ns, f['sha256'])
        if check_hashes and key not in _VERIFIED:
            if sha256(path) != f['sha256']:
                raise ValueError(f'weight file has the wrong SHA-256: {path}')
            _VERIFIED.add(key)


# ----------------------------------------------------------------------------------------- loading

def load_base(base_dir, attention):
    """Base model (bfloat16, CPU) with LoRA layers injected, plus the base's processor."""
    import transformers
    from transformers import AutoProcessor, Qwen3_5Config, Qwen3_5ForConditionalGeneration
    if transformers.__version__ != TRANSFORMERS_VERSION:
        raise RuntimeError(f'transformers {transformers.__version__} is not the pinned {TRANSFORMERS_VERSION}')
    base_dir = Path(base_dir)
    if (base_dir / 'generation_config.json').exists():
        raise RuntimeError('the base folder must not contain generation_config.json (decoding defaults come '
                           'from config.json only)')
    values = json.loads((base_dir / 'config.json').read_text())
    if values.get('model_type') != 'qwen3_5':
        raise ValueError('the base is not a Qwen3.5 checkpoint')
    config = Qwen3_5Config.from_dict(values)
    if config.vision_config.deepstack_visual_indexes:
        raise ValueError('unexpected DeepStack mergers in the base config')
    model, info = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(base_dir), config=config, local_files_only=True, trust_remote_code=False, dtype=torch.bfloat16,
        attn_implementation=attention, output_loading_info=True)
    for key in ('missing_keys', 'mismatched_keys', 'error_msgs'):
        if info.get(key):
            raise ValueError(f'incomplete base load: {key}={info[key]}')
    if any(not name.startswith('mtp.') for name in info.get('unexpected_keys', [])):
        raise ValueError(f'unexpected base tensors: {info["unexpected_keys"][:5]}')
    index = json.loads((base_dir / 'model.safetensors.index.json').read_text())['weight_map']
    if {k for k in index if not k.startswith('mtp.')} != set(model.state_dict()):
        raise ValueError('base tensor inventory differs from the model architecture')
    processor = AutoProcessor.from_pretrained(str(base_dir), local_files_only=True, trust_remote_code=False)
    names = inject_adapters(model)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    return model, processor, names


def inject_adapters(model, rank=32, alpha=32):
    """LoRA layers on the target modules (vision first, then language) and a float32 merger.

    Returns the set of adapter and merger parameter names, i.e. exactly the tensors a package holds."""
    from peft import LoraConfig, inject_adapter_in_model
    targets = {'vision': [], 'language': []}
    for name, module in model.named_modules():
        kind = 'vision' if re.fullmatch(VISION_PATTERN, name) else 'language' if re.fullmatch(LANGUAGE_PATTERN, name) else None
        if kind:
            if type(module) is not torch.nn.Linear:
                raise ValueError(f'adapter target is not a plain Linear layer: {name}')
            targets[kind].append(name)
    if not targets['vision'] or not targets['language']:
        raise ValueError('no adapter targets found; wrong architecture')
    model.requires_grad_(False)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(LORA_INIT_SEED)
        inject_adapter_in_model(LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=0., bias='none', use_rslora=False,
                                           use_dora=False, target_modules=targets['vision'] + targets['language']),
                                model)
    for name in FULL_MODULES:
        model.get_submodule(name).requires_grad_(True)
    names = set()
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if not (any(name.startswith(m + '.') for m in FULL_MODULES) or '.lora_A.' in name or '.lora_B.' in name):
            raise ValueError(f'unexpected adapter parameter: {name}')
        parameter.data = parameter.data.float()
        names.add(name)
    model._adapter_targets = targets
    return names


def restore_package(model, names, path):
    """Copy every tensor of the package into the parameter of the same name (float32, finite, same shape)."""
    from safetensors.torch import load_file
    state = load_file(str(path))
    if set(state) != names:
        missing, extra = sorted(names - set(state)), sorted(set(state) - names)
        raise ValueError(f'package tensors do not match the adapter layout: missing {missing[:3]}, extra {extra[:3]}')
    parameters = dict(model.named_parameters())
    for name, value in state.items():
        if value.shape != parameters[name].shape or value.dtype != torch.float32 or not torch.isfinite(value).all():
            raise ValueError(f'package tensor has the wrong shape, dtype or values: {name}')
    with torch.no_grad():
        for name, value in state.items():
            parameters[name].copy_(value)
    return state_digest(state)


def native_grids(images):
    """[[1, h/16, w/16], ...] the pinned processor must report for these rendered images."""
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
    out = []
    for im in images:
        h, w = smart_resize(im.height, im.width, factor=32, min_pixels=65536, max_pixels=16777216)
        out.append([1, h // 16, w // 16])
    return out


def encode(processor, view, views, image_token, merge, max_new_tokens, context_limit):
    """Prompt + images for one row (physical batch 1) as model inputs. Truncation is never allowed."""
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
    if len(grids) != len(views) or grids.tolist() != native_grids(views):
        raise ValueError('processor image grids differ from the expected geometry')
    mask = encoded['attention_mask'][0].bool()
    prefix = encoded['input_ids'][0][mask].tolist()
    mode = encoded['mm_token_type_ids'][0][mask].tolist()
    expected = sum(int(g.prod()) // merge ** 2 for g in grids)
    if prefix.count(image_token) != expected or [t == image_token for t in prefix] != [t == 1 for t in mode]:
        raise ValueError('image placeholder tokens do not match the processed images')
    if len(prefix) + max_new_tokens > context_limit:
        raise ValueError('prompt plus answer budget exceeds the context limit; truncation is not allowed')
    ids = torch.tensor([prefix], dtype=torch.long)
    return {'input_ids': ids, 'attention_mask': torch.ones_like(ids),
            'mm_token_type_ids': torch.tensor([mode], dtype=torch.long),
            'pixel_values': encoded['pixel_values'], 'image_grid_thw': grids}


def trailing_cycle(text):
    """Cut a trailing cycle (period 1-60 characters, repeated at least three times) back to one copy."""
    candidates = []
    for width in range(1, min(60, len(text) // 3) + 1):
        cycle = text[-width:]
        start, count = len(text) - width, 1
        while start >= width and text[start - width:start] == cycle:
            start -= width
            count += 1
        if count >= 3:
            candidates.append(((count - 1) * width, text[:start] + cycle))
    return max(candidates, default=(0, text))[1]


class Reader:
    """Pinned base + one fold's adapter package on one GPU, with the role's recipe."""

    def __init__(self, base_dir, base_files, package_dir, package_files, recipe, device='cuda:0',
                 check_base_hashes=True):
        d = recipe['decode']
        configure_runtime(recipe['determinism']['seed'], d['attention'])
        if not torch.cuda.is_available():
            raise RuntimeError('Qwen3.5 inference needs a CUDA GPU (pass --gpus)')
        started = time.monotonic()
        self.kernels = kernel_report(require_fast=True)
        verify_files(base_dir, base_files, check_hashes=check_base_hashes)
        verify_files(package_dir, package_files, check_hashes=True)
        descriptor = json.loads((Path(package_dir) / 'adaptation.json').read_text())
        if (descriptor['base']['repo'], descriptor['base']['revision']) != (recipe['base']['repo'], recipe['base']['revision']):
            raise ValueError('the adapter package was made for a different base')
        self.recipe, self.device, self.view = recipe, device, recipe['view']
        with torch.inference_mode():
            model, processor, names = load_base(base_dir, d['attention'])
            model = model.to(device)
            model.model.rope_deltas = None
            self.state_sha256 = restore_package(model, names, Path(package_dir) / descriptor['weights']['file'])
        if self.state_sha256 != descriptor['weights']['state_sha256']:
            raise ValueError('loaded adapter tensors differ from the package record')
        model.eval()
        self.model, self.processor = model, processor
        tokenizer = processor.tokenizer
        self.eos = tokenizer.eos_token_id
        if type(self.eos) is not int or self.eos < 0:
            raise ValueError('the tokenizer has no end token')
        native = model.generation_config.eos_token_id
        native = [] if native is None else [native] if isinstance(native, int) else list(native)
        self.stop_ids = sorted(set(native + [self.eos]))
        if tokenizer.pad_token_id is None:
            raise ValueError('the tokenizer must define a pad token')
        if d['context_limit'] > model.config.text_config.max_position_embeddings:
            raise ValueError('context limit exceeds the model')
        self.merge = model.config.vision_config.spatial_merge_size
        if self.merge != processor.image_processor.merge_size:
            raise ValueError('model and processor merge sizes differ')
        self.image_token = model.config.image_token_id
        self.load_seconds = time.monotonic() - started

    # ------------------------------------------------------------------ inputs
    def encode(self, views):
        d = self.recipe['decode']
        return encode(self.processor, self.view, views, self.image_token, self.merge, d['max_new_tokens'],
                      d['context_limit'])

    # ------------------------------------------------------------------ decoding
    @torch.inference_mode()
    def read(self, views, num_beams=None):
        """Decode one row; returns the answer and its diagnostics (beam pass by default, greedy with num_beams=1)."""
        d = self.recipe['decode']
        beams = d['num_beams'] if num_beams is None else num_beams
        batch = {k: v.to(self.device) for k, v in self.encode(views).items()}
        self.model.model.rope_deltas = None
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            generated = self.model.generate(
                **batch, do_sample=False, num_beams=beams, max_new_tokens=d['max_new_tokens'],
                length_penalty=d['length_penalty'], early_stopping=d['early_stopping'], use_cache=True,
                logits_to_keep=1, return_dict_in_generate=True, output_scores=True,
                pad_token_id=self.processor.tokenizer.pad_token_id, eos_token_id=self.stop_ids)
        start = batch['input_ids'].shape[1]
        tokens = generated.sequences[:, start:].cpu().tolist()[0]
        scores = self.model.compute_transition_scores(generated.sequences, generated.scores,
                                                      getattr(generated, 'beam_indices', None),
                                                      normalize_logits=True).float().cpu().tolist()[0]
        stop = next((i for i, t in enumerate(tokens) if t in self.stop_ids), len(tokens))
        capped = stop == len(tokens) and len(tokens) >= d['max_new_tokens']
        raw = self.processor.tokenizer.decode(tokens[:stop], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        text = trailing_cycle(raw) if capped else raw
        scored = stop + int(stop < len(tokens))
        logprobs = scores[:scored]
        if len(logprobs) < scored or not all(math.isfinite(v) for v in logprobs):
            raise ValueError('missing or non-finite token scores')
        del batch, generated
        return {'text': text, 'raw': raw, 'token_ids': tokens[:stop], 'generated_tokens': len(tokens),
                'sum_logprob': sum(logprobs), 'mean_logprob': sum(logprobs) / max(1, scored),
                'capped': capped, 'guard_changed': text != raw, 'needs_fallback': capped and text == raw,
                'num_beams': beams}
