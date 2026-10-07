"""Qwen3-VL 8B reader: the pinned public 4-bit base plus one fold's adapter package.

No merge and no conversion: the base loads as published, the same LoRA layout is built on top of
it, and every tensor of the package's ``adapter_model.safetensors`` is loaded into that layout
and checked bit for bit. The processor (tokenizer, chat template, image processor) is the base's.

Loading sequence (the order matters for exact decoding):
  1. ``FastVisionModel.from_pretrained(base, load_in_4bit=True, use_gradient_checkpointing='unsloth',
     device_map='sequential', max_seq_length=<recipe context>)``; the base must expose 245 4-bit
     linear layers, none in the vision tower.
  2. ``FastVisionModel.get_peft_model``: rank-32 LoRA (alpha 32, no dropout, no bias) on the
     attention and MLP layers of both the vision tower and the language model, with the visual
     merger and the three deepstack mergers as fully trained modules (``modules_to_save``).
  3. Those full modules are cast to bfloat16, then the package tensors are loaded
     (``set_peft_model_state_dict``) and compared with the file.
  4. A forward hook marks the patch-embedding output as requiring gradients (as during training),
     the tokenizer pads on the left, and the image processor keeps every rendered image at its size
     (shortest edge 1024 pixels, longest edge = the recipe's pixel budget).
  5. ``FastVisionModel.for_training`` switches the model to training mode, and the Unsloth vision
     data collator is built with the settings ``train.py`` uses (responses only, no truncation); the
     warm-up pass below runs through both.
  6. Warm-up: one forward pass (no gradient, no update, bfloat16 autocast) on a batch of four
     generated noise images rendered as this role's view, with a fixed short target text
     (``warm_up``). Unsloth's compiled model switches torch.compile to "eager on recompile" after
     its second inference call; this first pass gives the compiled functions a second set of
     shapes before that switch, so every later batch runs the same compiled code. Without it,
     batches whose shapes differ from the first batch run some functions eagerly and a few rows
     decode differently. The pass reads no data and leaves every weight unchanged (checked).
  7. ``FastVisionModel.for_inference``.

The process environment in ``process_environment`` (deterministic cuBLAS workspace, no TF32,
bitsandbytes CUDA 12.4 kernels, Unsloth's own generation disabled) must be applied before torch
is imported; ``predict.py`` runs every decode pass in a fresh process for that reason.
"""
import json
from pathlib import Path

MERGERS = ['model.visual.merger'] + [f'model.visual.deepstack_merger_list.{i}' for i in range(3)]
QUANTIZED_LINEAR_LAYERS = 245
FULL_MODULE_PARAMETERS = 160496896
TRAINABLE_PARAMETERS = 263190784


def process_environment(cache_dir):
    """Environment for one decode process (set before importing torch); caches under ``cache_dir``."""
    cache_dir = Path(cache_dir)
    return dict(BNB_CUDA_VERSION='124', CUBLAS_WORKSPACE_CONFIG=':16:8', CUDA_LAUNCH_BLOCKING='1',
                NVIDIA_TF32_OVERRIDE='0', FLASH_ATTENTION_DETERMINISTIC='1', UNSLOTH_DISABLE_FAST_GENERATION='1',
                TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1', HF_HUB_DISABLE_XET='1',
                UNSLOTH_COMPILE_LOCATION=str(cache_dir / 'compiled'), UNSLOTH_COMPILE_OVERWRITE='0',
                TORCHINDUCTOR_CACHE_DIR=str(cache_dir / 'inductor'), TRITON_CACHE_DIR=str(cache_dir / 'triton'),
                HF_HOME=str(cache_dir / 'hf_home'), CUDA_DEVICE_ORDER='PCI_BUS_ID', PYTHONHASHSEED='0')


def check_adapter_config(package_dir, recipe):
    """The package's adapter_config.json must describe the layout this loader builds."""
    cfg = json.loads((Path(package_dir) / 'adapter_config.json').read_text())
    lora = recipe['adapter']
    expected = dict(peft_type='LORA', r=lora['rank'], lora_alpha=lora['alpha'], lora_dropout=0, bias='none',
                    use_rslora=False, use_dora=False, modules_to_save=MERGERS, base_model_name_or_path=recipe['base']['repo'])
    wrong = {k: (cfg.get(k), v) for k, v in expected.items() if cfg.get(k) != v}
    if wrong or cfg.get('rank_pattern') or cfg.get('alpha_pattern'):
        raise ValueError(f'{package_dir}/adapter_config.json does not match the recipe: {wrong}')
    return cfg


def load_reader(base_dir, package_dir, recipe, seed):
    """``(model, processor, info)`` ready for ``generate``; see the module notes for the sequence."""
    from unsloth import FastVisionModel
    from unsloth.trainer import UnslothVisionDataCollator
    from transformers import enable_full_determinism
    import bitsandbytes
    import torch
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file

    enable_full_determinism(seed)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    if torch.cuda.device_count() != 1:
        raise RuntimeError('exactly one visible GPU is required per decode process')
    lora = recipe['adapter']
    context = recipe['decode']['context']
    model, processor = FastVisionModel.from_pretrained(str(base_dir), max_seq_length=context, load_in_4bit=True,
                                                       use_gradient_checkpointing='unsloth', device_map='sequential',
                                                       local_files_only=True)
    quantized = [n for n, m in model.named_modules() if isinstance(m, bitsandbytes.nn.Linear4bit)]
    if len(quantized) != QUANTIZED_LINEAR_LAYERS or any('.visual.' in n for n in quantized):
        raise RuntimeError('the base does not have the expected 4-bit layout')
    model = FastVisionModel.get_peft_model(model, finetune_vision_layers=True, finetune_language_layers=True,
                                           finetune_attention_modules=True, finetune_mlp_modules=True, r=lora['rank'],
                                           lora_alpha=lora['alpha'], lora_dropout=0, bias='none',
                                           random_state=lora['layout_seed'], use_rslora=False, modules_to_save=MERGERS,
                                           use_gradient_checkpointing='unsloth', ensure_weight_tying=False)
    for name, parameter in model.named_parameters():
        if parameter.requires_grad and '.modules_to_save.' in name:
            parameter.data = parameter.data.to(torch.bfloat16)
    trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
    full = sum(p.numel() for n, p in trainable.items() if '.modules_to_save.' in n)
    if full != FULL_MODULE_PARAMETERS or sum(p.numel() for p in trainable.values()) != TRAINABLE_PARAMETERS:
        raise RuntimeError('the adapter layout differs from the package layout')
    del trainable

    weights = Path(package_dir) / 'adapter_model.safetensors'
    report = set_peft_model_state_dict(model, load_file(str(weights)))
    if getattr(report, 'unexpected_keys', []):
        raise RuntimeError(f'unexpected adapter tensors: {report.unexpected_keys[:5]}')
    reference = load_file(str(weights))  # a fresh copy: the call above may rewrite the dict it receives
    loaded = get_peft_model_state_dict(model)
    if set(loaded) != set(reference) or not all(torch.equal(loaded[k].cpu(), reference[k].cpu()) for k in reference):
        raise RuntimeError('adapter tensors did not load bit for bit')
    tensors = len(reference)
    del loaded, reference

    patch = [m for n, m in model.named_modules() if n.endswith('.visual.patch_embed')]
    if len(patch) != 1:
        raise RuntimeError('expected one visual patch embedding')
    patch[0].register_forward_hook(lambda module, args, output: output.requires_grad_(True))
    processor.tokenizer.padding_side = 'left'
    processor.image_processor.size = {'shortest_edge': recipe['processor']['shortest_edge'],
                                      'longest_edge': recipe['processor']['longest_edge']}
    FastVisionModel.for_training(model)
    collator = UnslothVisionDataCollator(model, processor, max_seq_length=context, resize='max',
                                         train_on_responses_only=True, instruction_part='<|im_start|>user\n',
                                         response_part='<|im_start|>assistant\n', completion_only_loss=True)
    collator.truncation = False
    warm = warm_up(model, collator, recipe)
    check = get_peft_model_state_dict(model)
    reference = load_file(str(weights))
    if not all(torch.equal(check[k].cpu(), reference[k]) for k in reference):
        raise RuntimeError('the warm-up pass changed adapter weights')
    del check, reference
    FastVisionModel.for_inference(model)
    processor.tokenizer.padding_side = 'left'
    gpu = torch.cuda.get_device_properties(0)
    info = dict(adapter_tensors=tensors, quantized_layers=len(quantized), gpu_name=gpu.name, gpu_uuid=str(gpu.uuid),
                warmup=warm)
    return model, processor, info


def warmup_groups(recipe):
    """The warm-up images: generated noise lines (no data), rendered as the role's view."""
    import numpy as np
    from PIL import Image
    from models.qwen3vl import render
    from preprocessing.views import row_views
    spec = recipe['warmup']
    rng = np.random.default_rng(spec['seed'])
    low, high = spec['pixel_range']
    groups = []
    for i, (width, height) in enumerate(spec['sizes']):
        pixels = rng.integers(low, high, size=(height, width, 3), dtype=np.uint8)
        image = Image.fromarray(pixels, 'RGB')
        if recipe['view'] == 'nine':
            cuts = [round(width * f, 1) for f in spec['cut_fractions']]
            groups.append(render.render_nine(image, row_views(dict(ID=f'warmup{i}', width=width, height=height, cuts=cuts))))
        else:
            groups.append([render.render_strip(image)])
    return groups


def warm_up(model, collator, recipe):
    """One forward pass on the generated warm-up batch; returns its shapes and loss."""
    import torch
    from models.qwen3vl import prompts
    groups = warmup_groups(recipe)
    examples = [{'messages': prompts.messages(g, target=recipe['warmup']['target'])} for g in groups]
    batch = {k: v.to('cuda') for k, v in collator(examples).items()}
    grids = batch['image_grid_thw'].tolist()
    flat = [im for g in groups for im in g]
    if grids != [[1, im.height // 16, im.width // 16] for im in flat]:
        raise RuntimeError('the processor resized the warm-up images')
    shapes = {k: list(v.shape) for k, v in batch.items() if torch.is_tensor(v)}
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        output = model(**batch)
    loss = float(output.loss.detach())
    if not torch.isfinite(output.loss):
        raise RuntimeError('non-finite warm-up loss')
    del output, batch
    return dict(shapes=shapes, loss=loss)
