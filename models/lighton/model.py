"""Load one LightOnOCR-2 package and decode line images with the shipped decoding policy.

Package format: a complete checkpoint (vision encoder, vision projection and language model) stored as
float32 safetensors in three shards with their index, plus config, generation config, processor and
tokenizer files. Nothing else is downloaded: transformers builds the architecture from config.json.

Decoding policy (bound by configs/recipes/lighton_*.yaml):
  * float32 weights, bfloat16 autocast for the forward passes, eager attention;
  * one row per forward pass; vision features are computed once per image, before the beams expand;
  * beam search with 4 beams, no sampling, length penalty 1.0, no early stopping, at most 256 new tokens;
  * a row that reaches 256 tokens without the end-of-answer token is passed through the repetition guard,
    which cuts a trailing cycle (period 1-60 characters, at least three repeats) back to one copy;
  * a row that is still unfinished (cap reached, guard found no cycle) is decoded again greedily with a
    512-token cap; if that still does not finish, the run fails rather than emit a truncated answer.
"""
import hashlib
import json
import os
import time
from pathlib import Path

# Deterministic CUDA math must be configured before torch initialises CUDA.
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
os.environ['NVIDIA_TF32_OVERRIDE'] = '0'
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

import torch  # noqa: E402

from common.io import sha256  # noqa: E402
from models.lighton.prompts import conversation  # noqa: E402

END_OF_ANSWER = '<|im_end|>'
_RUNTIME_READY = False


def configure_runtime(cpu_threads=1):
    """Deterministic kernels, no TF32, fixed CPU thread count. Idempotent."""
    global _RUNTIME_READY
    if _RUNTIME_READY:
        return
    torch.set_num_threads(cpu_threads)
    try:
        torch.set_num_interop_threads(cpu_threads)
    except RuntimeError:  # already fixed earlier in this process
        pass
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    _RUNTIME_READY = True


# ----------------------------------------------------------------------------------------- package checks

def verify_package(directory, entry, check_hashes=True):
    """Every file the manifest lists must exist with the listed size (and SHA-256); nothing may be a link."""
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f'weight package missing: {directory} (run scripts/01_get_weights.sh)')
    for name, info in entry['files'].items():
        path = directory / name
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError(f'weight file missing or a link: {path}')
        if path.stat().st_size != info['bytes']:
            raise ValueError(f'weight file has the wrong size: {path}')
        if check_hashes and sha256(path) != info['sha256']:
            raise ValueError(f'weight file has the wrong SHA-256: {path}')


def _canonical(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)
            + '\n').encode('utf-8')


def state_digest(state):
    """SHA-256 over a {name: tensor} state: names, dtypes, shapes and raw values, in sorted name order."""
    digest = hashlib.sha256()
    digest.update(b'dict{')
    for key in sorted(state, key=lambda k: (type(k).__name__, repr(k))):
        raw = _canonical(key)
        digest.update(str(len(raw)).encode() + b':' + raw)
        tensor = state[key].detach().cpu().contiguous()
        digest.update(f'tensor:{tensor.dtype}:{tuple(tensor.shape)}:'.encode())
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    digest.update(b'}')
    return digest.hexdigest()


# ----------------------------------------------------------------------------------------- loading

def load_processor(directory, recipe):
    from transformers import LightOnOcrProcessor
    processor = LightOnOcrProcessor.from_pretrained(str(directory), local_files_only=True, fix_mistral_regex=False)
    processor.image_processor.size = {'longest_edge': recipe['processor']['longest_edge']}
    if processor.tokenizer.pad_token_id is None:
        raise ValueError('the tokenizer must define a pad token')
    eos = processor.tokenizer.convert_tokens_to_ids(END_OF_ANSWER)
    if eos is None or eos == processor.tokenizer.unk_token_id:
        raise ValueError('the end-of-answer token is missing from the tokenizer')
    return processor


def load_model(directory, recipe, device='cuda:0'):
    from transformers import LightOnOcrConfig, LightOnOcrForConditionalGeneration
    cfg = LightOnOcrConfig.from_pretrained(str(directory), local_files_only=True)
    cfg.vision_config.image_size = recipe['processor']['vision_image_size']
    model, info = LightOnOcrForConditionalGeneration.from_pretrained(
        str(directory), config=cfg, local_files_only=True, dtype=torch.float32,
        attn_implementation=recipe['decode']['attention'], output_loading_info=True)
    for key in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs'):
        if info.get(key):
            raise ValueError(f'incomplete checkpoint load: {key}={info[key]}')
    for part in ('vision_encoder', 'vision_projection', 'language_model'):
        if not hasattr(model.model, part):
            raise ValueError(f'model is missing its {part}')
    model.requires_grad_(False)
    model = model.to(device)
    model.eval()
    if any(p.device.type != 'cuda' or p.dtype != torch.float32 for p in model.parameters()):
        raise RuntimeError('expected float32 weights on the GPU')
    return model


class Reader:
    """One loaded package: processor + model + recipe."""

    def __init__(self, directory, entry, recipe, device='cuda:0', check_hashes=True, check_state=True):
        configure_runtime(recipe['determinism']['cpu_threads'])
        if not torch.cuda.is_available():
            raise RuntimeError('LightOn inference needs a CUDA GPU (pass --gpus)')
        started = time.monotonic()
        verify_package(directory, entry, check_hashes=check_hashes)
        self.recipe = recipe
        self.device = device
        self.processor = load_processor(directory, recipe)
        self.model = load_model(directory, recipe, device)
        self.state_checked = False
        if check_state:
            actual = state_digest(self.model.state_dict())
            if actual != entry['state_sha256']:
                raise ValueError(f'loaded weights differ from the package record ({actual})')
            self.state_checked = True
        self.eos = self.processor.tokenizer.convert_tokens_to_ids(END_OF_ANSWER)
        self.load_seconds = time.monotonic() - started

    # ------------------------------------------------------------------ inputs
    def encode(self, views, max_new_tokens):
        """Prompt + images for one row (physical batch 1). Truncation is never allowed."""
        processor = self.processor
        tokenizer = processor.tokenizer
        prompt = processor.apply_chat_template(conversation(len(views)), tokenize=False, add_generation_prompt=True)
        previous = tokenizer.padding_side
        tokenizer.padding_side = 'right'
        try:
            encoded = processor(images=list(views), text=[prompt], padding=True, truncation=False, return_tensors='pt')
        finally:
            tokenizer.padding_side = previous
        ids, mask = encoded['input_ids'], encoded['attention_mask']
        prefix = ids[0][mask[0].bool()].tolist()
        if len(prefix) + max_new_tokens > self.recipe['decode']['context_limit']:
            raise ValueError('prompt plus answer budget exceeds the context limit; truncation is not allowed')
        sizes = encoded['image_sizes']
        if len(sizes) != len(views):
            raise ValueError('the processor returned a different number of images')
        grid = self.recipe['render']['grid']
        expected = sum((int(h) // grid) * (int(w) // grid) for h, w in sizes)
        if prefix.count(processor.image_token_id) != expected:
            raise ValueError('image placeholder count does not match the processed image sizes')
        if [[int(h), int(w)] for h, w in sizes] != [[v.height, v.width] for v in views]:
            raise ValueError('the processor resized an image; rendered sizes must already fit its grid')
        input_ids = torch.tensor([prefix], dtype=torch.long)
        return {'pixel_values': encoded['pixel_values'], 'image_sizes': sizes, 'input_ids': input_ids,
                'attention_mask': torch.ones_like(input_ids)}

    def _to_device(self, batch):
        return {k: v.to(self.device) if isinstance(v, torch.Tensor) and k != 'image_sizes' else v
                for k, v in batch.items()}

    def _vision_embeddings(self, batch):
        core = self.model
        embeds = core.model.get_input_embeddings()(batch['input_ids'])
        features = []
        for index, size in enumerate(batch['image_sizes']):
            height, width = map(int, size)
            pixels = batch['pixel_values'][index:index + 1, :, :height, :width].contiguous()
            features.append(core.model.get_image_features(pixel_values=pixels, image_sizes=[(height, width)],
                                                          return_dict=True).pooler_output[0])
        features = torch.cat(features, dim=0)
        mask = batch['input_ids'] == core.config.image_token_id
        if int(mask.sum()) != features.shape[0]:
            raise ValueError('vision features do not match the image placeholders')
        return embeds.masked_scatter(mask.unsqueeze(-1), features.to(embeds.dtype))

    # ------------------------------------------------------------------ decoding
    @torch.no_grad()
    def generate(self, batch, beams, cap):
        d = self.recipe['decode']
        if batch['input_ids'].shape[1] + cap > d['context_limit']:
            raise ValueError('the generation cap exceeds the context limit')
        batch = self._to_device(batch)
        self.model.eval()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            embeddings = self._vision_embeddings(batch)
            return self.model.generate(
                input_ids=batch['input_ids'], inputs_embeds=embeddings, attention_mask=batch['attention_mask'],
                do_sample=False, num_beams=beams, num_return_sequences=1, max_new_tokens=cap,
                length_penalty=d['length_penalty'], early_stopping=d['early_stopping'], use_cache=True,
                pad_token_id=self.model.generation_config.pad_token_id, return_dict_in_generate=True,
                output_scores=False, logits_to_keep=1)

    def decode_tokens(self, generated, prefix_length, cap):
        tokens = generated.sequences[0, prefix_length:].tolist()
        finished = self.eos in tokens
        if finished:
            tokens = tokens[:tokens.index(self.eos)]
        capped = not finished and len(tokens) >= cap
        raw = self.processor.tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        g = self.recipe['decode']['repetition_guard']
        text, changed = repetition_guard(raw, capped, g['max_period'], g['min_repeats'])
        return {'text': text, 'raw': raw, 'capped': capped, 'guard_changed': changed,
                'needs_repair': capped and not changed, 'generated_tokens': len(tokens)}

    def read(self, views, beams=None, cap=None):
        """Decode one row; returns the text and its decode facts."""
        d = self.recipe['decode']
        beams = beams or d['num_beams']
        cap = cap or d['max_new_tokens']
        batch = self.encode(views, cap)
        generated = self.generate(batch, beams, cap)
        out = self.decode_tokens(generated, batch['input_ids'].shape[1], cap)
        out['input_tokens'] = int(batch['input_ids'].shape[1])
        del generated, batch
        return out

    def repair(self, views):
        """Greedy decode with the larger cap, for rows the beam pass left unfinished."""
        r = self.recipe['decode']['repair']
        return self.read(views, beams=r['num_beams'], cap=r['max_new_tokens'])


def repetition_guard(text, capped, max_period=60, min_repeats=3):
    """For an unfinished (capped) answer, collapse the longest trailing repeated cycle to one copy."""
    if not capped:
        return text, False
    best = None
    for size in range(1, min(max_period, len(text) // 3) + 1):
        cycle = text[-size:]
        start = len(text) - size
        repeats = 1
        while start >= size and text[start - size:start] == cycle:
            start -= size
            repeats += 1
        if repeats >= min_repeats:
            removed = (repeats - 1) * size
            if best is None or removed > best[0]:
                best = (removed, text[:start] + cycle)
    return (best[1], True) if best else (text, False)
