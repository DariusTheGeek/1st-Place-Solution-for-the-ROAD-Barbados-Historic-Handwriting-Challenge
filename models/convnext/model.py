"""ConvNeXt-Large CTC reader: network, image preparation, width batching and loading.

Network (``CtcReader``): a timm ConvNeXt-Large feature encoder giving stride-8 and stride-32
maps; each map is mean-pooled over height, projected to ``fused_dim`` channels, the stride-32
sequence is linearly resampled to the stride-8 length and the two are added; the sum is
linearly resampled to one frame per 4 input columns, layer-normalised and read by a two-layer
bidirectional LSTM and a linear CTC head (blank = class 0), followed by log-softmax. The saved
state also holds a small word-count head (``count_head.*``); decoding does not use it, it is
only built so the complete state loads strictly.

Images: 8-bit grayscale, bicubic resize to the model height keeping the aspect ratio
(squeezed horizontally to the width cap, never cropped), scaled ``x / 127.5 - 1``, right-padded
with -1 to a multiple of 224 columns. ``frames = ceil(resized_width / 4)``.

Loading builds the architecture from the folder's ``config.json`` (no base weights are
downloaded) and loads ``model_ema.safetensors`` strictly after checking its SHA-256.
"""
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import struct

import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F

from common.io import sha256
from models.convnext.codec import codec_from_config

FRAME_STRIDE = 4
FEATURE_REDUCTIONS = (8, 32)


# ----------------------------------------------------------------------------------------------
# images
# ----------------------------------------------------------------------------------------------


def load_gray(path):
    with Image.open(path) as image:
        return np.asarray(image.convert('L'), dtype=np.uint8)


def image_size(path):
    """``(width, height)`` from the image header (no pixel decode)."""
    with Image.open(path) as image:
        return image.size


def resized_width(width, height, target_height, width_cap):
    normalized = max(1, int(round(width * (target_height / height))))
    return max(1, min(int(normalized), int(width_cap)))


def padded_width(width, multiple):
    return int(math.ceil(width / multiple) * multiple)


def frame_count(width):
    return int(math.ceil(width / FRAME_STRIDE))


def prepare_strip(gray, geometry, band_rows=None):
    """``(array [C, H, W'], W')`` scaled to [-1, 1]; ``band_rows`` (y0, y1 already in model rows)
    adds a second channel that is 1 inside the band and 0 elsewhere."""
    height, width = gray.shape[:2]
    target_height = int(geometry['target_height'])
    new_width = resized_width(width, height, target_height, geometry['width_cap'])
    resized = Image.fromarray(gray).resize((new_width, target_height), Image.Resampling.BICUBIC)
    values = np.asarray(resized, dtype=np.float32) / 127.5 - 1.0
    image = values[None]
    if band_rows is not None:
        mask = np.zeros((1, target_height, new_width), dtype=np.float32)
        mask[0, band_rows[0]:band_rows[1], :] = 1.0
        image = np.concatenate([image, mask], axis=0)
    return image, new_width


def width_batches(widths, width_budget, max_batch):
    """Width-sorted batches (stable): add rows while ``widest * rows <= width_budget``."""
    order = sorted(range(len(widths)), key=lambda i: widths[i])
    batches, current = [], []
    for index in order:
        widest = max([widths[i] for i in current] + [widths[index]])
        if current and (widest * (len(current) + 1) > width_budget or len(current) >= max_batch):
            batches.append(current)
            current = []
        current.append(index)
    if current:
        batches.append(current)
    return batches


def pad_batch(arrays, width_multiple, band_channel=False):
    """Stack ``[C, H, W_i]`` arrays into ``[B, C, H, W_pad]``: image channels padded with -1,
    the band channel (last channel, when present) with 0."""
    channels, height = arrays[0].shape[0], arrays[0].shape[1]
    widest = padded_width(max(a.shape[2] for a in arrays), width_multiple)
    batch = np.zeros((len(arrays), channels, height, widest), dtype=np.float32)
    batch[:, :channels - 1 if band_channel else channels] = -1.0
    for row, array in enumerate(arrays):
        batch[row, :, :, :array.shape[2]] = array
    return batch


# ----------------------------------------------------------------------------------------------
# network
# ----------------------------------------------------------------------------------------------


def create_encoder(backbone, in_chans, out_indices, base_file=None):
    """timm ``features_only`` encoder exposing stride-8 and stride-32 maps.

    Without ``base_file`` only the structure is built (inference loads a full state afterwards).
    With ``base_file`` (a local copy of the pinned public base, used for training) timm loads it and
    adapts the stem to ``in_chans`` channels with its standard rule: one channel = the sum of the RGB
    filters; two channels = the first two RGB filters scaled by 3/2. Nothing is downloaded.
    """
    import timm

    options = dict(features_only=True, out_indices=tuple(out_indices), in_chans=in_chans)
    if base_file is not None:
        # timm's own argument names for loading weights from a local file
        options.update(pretrained=True, pretrained_cfg_overlay=dict(file=str(base_file)))
    encoder = timm.create_model(backbone, **options)
    reductions = tuple(int(r) for r in encoder.feature_info.reduction())
    if reductions != FEATURE_REDUCTIONS:
        raise ValueError(f'{backbone} out_indices {tuple(out_indices)} give strides {reductions}, '
                         f'expected {FEATURE_REDUCTIONS}')
    return encoder


_RESAMPLE_MATRICES = {}


def resample_matrix(in_length, out_length, device, dtype):
    """``[out, in]`` weights of linear resampling with ``align_corners=False`` (torch's rule: source
    position ``(j + 0.5) * in / out - 0.5``, clamped at 0, split between its two neighbours), computed
    like torch at float64 for float64 values and at float32 otherwise."""
    precision = torch.float64 if dtype == torch.float64 else torch.float32
    key = (int(in_length), int(out_length), str(device), precision)
    if key not in _RESAMPLE_MATRICES:
        scale = torch.tensor(float(in_length), dtype=precision) / torch.tensor(float(out_length), dtype=precision)
        source = ((torch.arange(out_length, dtype=precision) + 0.5) * scale - 0.5).clamp_min(0.0)
        low = source.floor().long().clamp_max(in_length - 1)
        high = (low + 1).clamp_max(in_length - 1)
        upper = source - low.to(precision)
        matrix = torch.zeros(out_length, in_length, dtype=precision)
        rows = torch.arange(out_length)
        matrix.index_put_((rows, low), 1.0 - upper, accumulate=True)
        matrix.index_put_((rows, high), upper, accumulate=True)
        _RESAMPLE_MATRICES[key] = matrix.to(device=device)
    return _RESAMPLE_MATRICES[key]


class _LinearResample(torch.autograd.Function):
    """``F.interpolate(mode='linear')`` forward; backward as a fixed matrix product. torch's own CUDA
    backward accumulates with atomic adds and differs from run to run; this one repeats exactly."""

    @staticmethod
    def forward(ctx, values, size):
        ctx.in_length, ctx.dtype = int(values.shape[-1]), values.dtype
        return F.interpolate(values, size=size, mode='linear', align_corners=False)

    @staticmethod
    def backward(ctx, grad):
        matrix = resample_matrix(ctx.in_length, grad.shape[-1], grad.device, ctx.dtype)
        return torch.matmul(grad.to(matrix.dtype), matrix).to(ctx.dtype), None


def resample_linear(values, size):
    """Linear resampling of ``[B, C, L]`` to length ``size`` (``align_corners=False``). Prediction runs
    without gradients and calls ``F.interpolate`` directly; training uses the same forward with a
    repeatable backward."""
    if torch.is_grad_enabled() and values.requires_grad:
        return _LinearResample.apply(values, int(size))
    return F.interpolate(values, size=size, mode='linear', align_corners=False)


def fuse_scales(feature_8, feature_32, project_8, project_32):
    """Height-mean both maps, resample stride 32 to the stride-8 length, project and add."""
    sequence_8 = feature_8.mean(dim=2)
    sequence_32 = feature_32.mean(dim=2)
    sequence_32 = resample_linear(sequence_32, sequence_8.shape[-1])
    return project_8(sequence_8) + project_32(sequence_32)


class CtcReader(nn.Module):
    def __init__(self, backbone, vocabulary_size, *, in_chans=1, out_indices=(1, 3), fused_dim=512,
                 lstm_hidden=512, lstm_layers=2, lstm_dropout=0.1, count_head=False, count_classes=41,
                 base_file=None):
        super().__init__()
        self.encoder = create_encoder(backbone, in_chans, out_indices, base_file)
        channels = [int(c) for c in self.encoder.feature_info.channels()]
        self.project_8 = nn.Conv1d(channels[0], fused_dim, kernel_size=1)
        self.project_32 = nn.Conv1d(channels[1], fused_dim, kernel_size=1)
        self.fuse_norm = nn.LayerNorm(fused_dim)
        self.lstm = nn.LSTM(fused_dim, lstm_hidden, num_layers=lstm_layers, batch_first=True, bidirectional=True,
                            dropout=lstm_dropout if lstm_layers > 1 else 0.0)
        self.head = nn.Linear(2 * lstm_hidden, vocabulary_size)
        self.count_head = None
        if count_head:
            self.count_head = nn.Sequential(nn.Linear(4 * lstm_hidden, lstm_hidden), nn.GELU(), nn.Dropout(0.1),
                                            nn.Linear(lstm_hidden, int(count_classes)))

    def sequence(self, images):
        feature_8, feature_32 = self.encoder(images)
        fused = fuse_scales(feature_8, feature_32, self.project_8, self.project_32)
        fused = resample_linear(fused, frame_count(images.shape[-1]))
        sequence = self.fuse_norm(fused.transpose(1, 2))
        sequence, _ = self.lstm(sequence)
        return sequence

    def forward(self, images):
        """``[B, C, H, W]`` in [-1, 1] -> log-softmax ``[B, ceil(W / 4), V]``."""
        return F.log_softmax(self.head(self.sequence(images)), dim=-1)

    def forward_with_count(self, images, input_lengths):
        """Log-softmax as ``forward`` plus word-count logits ``[B, count_classes]`` (``None`` without
        the head): mean and max of the BiLSTM output over each row's valid frames -> MLP."""
        sequence = self.sequence(images)
        log_probs = F.log_softmax(self.head(sequence), dim=-1)
        if self.count_head is None:
            return log_probs, None
        frames = torch.arange(sequence.shape[1], device=sequence.device)[None, :]
        valid = (frames < input_lengths.to(sequence.device)[:, None]).to(sequence.dtype)[:, :, None]
        mean = (sequence * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
        maximum = torch.where(valid > 0, sequence, torch.full_like(sequence, -1e4)).max(dim=1).values
        return log_probs, self.count_head(torch.cat([mean, maximum], dim=-1))


# ----------------------------------------------------------------------------------------------
# loading
# ----------------------------------------------------------------------------------------------


def read_config(folder):
    return json.loads((Path(folder) / 'config.json').read_text(encoding='utf-8'))


def checked_weights(folder, config, check_hash=True):
    """Path of the folder's weight file after checking it is a regular file with the expected
    size and (optionally) SHA-256."""
    spec = config['weights']
    path = Path(folder) / spec['file']
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(f'{path} is missing or not a regular file (run scripts/01_get_weights.sh)')
    if path.stat().st_size != int(spec['bytes']):
        raise ValueError(f'{path} has {path.stat().st_size} bytes, expected {spec["bytes"]}')
    if check_hash and sha256(path) != spec['sha256']:
        raise ValueError(f'{path} does not match its expected SHA-256')
    return path


def tensor_digest(path):
    """``(tensor count, digest)`` of a safetensors file, as listed in the manifest fragments:
    SHA-256 over the lines ``name<TAB>dtype<TAB>[shape]<TAB>sha256(raw tensor bytes)`` sorted by name."""
    lines = []
    with open(path, 'rb') as f:
        size = struct.unpack('<Q', f.read(8))[0]
        header = json.loads(f.read(size))
        header.pop('__metadata__', None)
        for name, spec in header.items():
            start, end = spec['data_offsets']
            f.seek(8 + size + start)
            digest = hashlib.sha256()
            remaining = end - start
            while remaining:
                block = f.read(min(8 << 20, remaining))
                if not block:
                    raise ValueError(f'{path}: tensor {name} is truncated')
                digest.update(block)
                remaining -= len(block)
            lines.append(f'{name}\t{spec["dtype"]}\t{list(spec["shape"])}\t{digest.hexdigest()}\n')
    return len(lines), hashlib.sha256(''.join(sorted(lines)).encode('utf-8')).hexdigest()


def load_state(model, path):
    from safetensors.torch import load_file

    model.load_state_dict(load_file(str(path), device='cpu'), strict=True)
    return model


@dataclass
class LoadedReader:
    name: str
    model: CtcReader
    codec: object
    geometry: dict
    weights_sha256: str
    config_sha256: str
    device: str


def load_reader(folder, device='cuda', *, check_hash=True, name=None):
    folder = Path(folder)
    config = read_config(folder)
    if config.get('kind') != 'ctc_reader':
        raise ValueError(f'{folder} is not a CTC reader')
    arch = config['architecture']
    if arch.get('pooling', 'mean') != 'mean':
        raise ValueError('only mean height pooling is supported')
    codec = codec_from_config(config)
    path = checked_weights(folder, config, check_hash)
    model = CtcReader(arch['backbone'], codec.vocabulary_size, in_chans=int(arch['in_chans']),
                      out_indices=tuple(arch['out_indices']), fused_dim=int(arch['fused_dim']),
                      lstm_hidden=int(arch['lstm_hidden']), lstm_layers=int(arch['lstm_layers']),
                      lstm_dropout=float(arch.get('lstm_dropout', 0.1)), count_head=bool(arch.get('count_head')),
                      count_classes=int(arch.get('count_classes', 41)))
    load_state(model, path)
    model.eval().to(device)
    return LoadedReader(name or folder.name, model, codec, dict(config['geometry']), config['weights']['sha256'],
                        sha256(folder / 'config.json'), device)


def reader_log_probs(reader, arrays_and_widths):
    """One forward pass for a list of prepared ``(array, width)``; returns ``[frames, V]`` per row."""
    arrays = [a for a, _ in arrays_and_widths]
    batch = pad_batch(arrays, int(reader.geometry['width_multiple']))
    with torch.inference_mode():
        log_probs = reader.model(torch.from_numpy(batch).to(reader.device)).float().cpu().numpy()
    return [log_probs[row, :frame_count(width)] for row, (_, width) in enumerate(arrays_and_widths)]
