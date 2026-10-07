"""Cut models: the gap finder network, loading of the seven cut models, and per-row cutting.

Seven models live in ``weights/releases/<release>/segmenter/<name>/`` (``config.json`` +
``model_ema.safetensors``):

* two CTC word-count readers (``models.convnext.model.CtcReader``); the recipe picks one per
  row from the source image height;
* five gap finders (``GapFinder``) whose gap profiles are averaged.

``GapFinder``: a timm ConvNeXt-Large feature encoder on two input channels (the grayscale strip
and a band mask that is 1 on the main text-line rows), the same two-scale fusion as the reader,
and a small 1-D convolution head giving one gap logit per 4-pixel column.

Every row runs as its own forward pass (batch of one, right-padded to a multiple of 224
columns), so a row's cuts never depend on which other rows are in the run.
"""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn

from common.io import sha256
from models.convnext import model as reader_lib
from models.convnext.codec import greedy_decode
from preprocessing import cuts as policy


class GapFinder(nn.Module):
    def __init__(self, backbone, *, in_chans=2, out_indices=(1, 3), fused_dim=384, base_file=None):
        super().__init__()
        self.encoder = reader_lib.create_encoder(backbone, in_chans, out_indices, base_file)
        channels = [int(c) for c in self.encoder.feature_info.channels()]
        self.project_8 = nn.Conv1d(channels[0], fused_dim, kernel_size=1)
        self.project_32 = nn.Conv1d(channels[1], fused_dim, kernel_size=1)
        self.head = nn.Sequential(
            nn.Conv1d(fused_dim, fused_dim, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(fused_dim, fused_dim // 2, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(fused_dim // 2, 1, kernel_size=3, padding=1),
        )

    def forward(self, images):
        """``[B, 2, H, W]`` -> gap logits ``[B, ceil(W / 4)]``."""
        feature_8, feature_32 = self.encoder(images)
        fused = reader_lib.fuse_scales(feature_8, feature_32, self.project_8, self.project_32)
        fused = reader_lib.resample_linear(fused, reader_lib.frame_count(images.shape[-1]))
        return self.head(fused).squeeze(1)


@dataclass
class LoadedGapFinder:
    name: str
    model: GapFinder
    geometry: dict
    weights_sha256: str
    config_sha256: str
    device: str


def load_gap_finder(folder, device='cuda', *, check_hash=True, name=None):
    folder = Path(folder)
    config = reader_lib.read_config(folder)
    if config.get('kind') != 'gap_finder':
        raise ValueError(f'{folder} is not a gap finder')
    arch = config['architecture']
    if arch.get('pooling', 'mean') != 'mean' or arch.get('band_input', 'channel') != 'channel':
        raise ValueError('only mean height pooling with the band as an input channel is supported')
    path = reader_lib.checked_weights(folder, config, check_hash)
    model = GapFinder(arch['backbone'], in_chans=int(arch['in_chans']), out_indices=tuple(arch['out_indices']),
                      fused_dim=int(arch['fused_dim']))
    reader_lib.load_state(model, path)
    model.eval().to(device)
    return LoadedGapFinder(name or folder.name, model, dict(config['geometry']), config['weights']['sha256'],
                           sha256(folder / 'config.json'), device)


@dataclass
class CutModels:
    readers: dict                       # name -> LoadedReader
    gates: list                         # [(name, min_height or None, max_height or None)]
    gap_finders: list                   # [LoadedGapFinder]
    gap_weights: list
    policy: dict
    band: dict
    decimals: int = 1
    device: str = 'cuda'
    hashes: dict = field(default_factory=dict)

    def reader_for(self, height):
        names = [n for n, lo, hi in self.gates if (lo is None or height >= lo) and (hi is None or height <= hi)]
        if len(names) != 1:
            raise ValueError(f'expected exactly one count reader for height {height}, found {names}')
        return self.readers[names[0]]


def load_cut_models(release_dir, recipe, device='cuda', *, check_hash=True):
    """The seven cut models named by the recipe, from ``<release_dir>/segmenter/``."""
    root = Path(release_dir) / 'segmenter'
    readers, gates = {}, []
    for spec in recipe['count_readers']:
        readers[spec['name']] = reader_lib.load_reader(root / spec['name'], device, check_hash=check_hash,
                                                        name=spec['name'])
        gates.append((spec['name'], spec.get('min_source_height'), spec.get('max_source_height')))
    gap_finders = [load_gap_finder(root / spec['name'], device, check_hash=check_hash, name=spec['name'])
                   for spec in recipe['gap_finders']]
    geometries = {repr(sorted(g.geometry.items())) for g in gap_finders}
    if len(geometries) != 1:
        raise ValueError('all gap finders must share one input geometry')
    hashes = {m.name: dict(weights_sha256=m.weights_sha256, config_sha256=m.config_sha256)
              for m in [*readers.values(), *gap_finders]}
    return CutModels(readers, gates, gap_finders, [float(s.get('weight', 1.0)) for s in recipe['gap_finders']],
                     dict(recipe['policy']), dict(recipe['band']), int(recipe['output']['round_cuts']), device,
                     dict(sorted(hashes.items())))


def prepare_row(models, row_id, image_path):
    """CPU part of one row: decode, band, and the model inputs."""
    gray = reader_lib.load_gray(image_path)
    height, width = gray.shape
    band_spec = models.band
    ink = policy.ink_profile(gray)
    band = policy.select_band(gray, ink=ink, smoothing_window=band_spec['smoothing_window'],
                              threshold_fraction=band_spec['threshold_fraction'],
                              margin_fraction=band_spec['margin_fraction'])
    band_conf = policy.band_confidence(gray, band, ink=ink)
    gap_geometry = models.gap_finders[0].geometry
    band_rows = policy.scale_band(band, height, int(gap_geometry['target_height']))
    gap_input = reader_lib.prepare_strip(gray, gap_geometry, band_rows)
    reader = models.reader_for(height)
    reader_input = reader_lib.prepare_strip(gray, reader.geometry)
    return dict(ID=row_id, width=width, height=height, band=band, band_conf=band_conf, gap_input=gap_input,
                reader=reader.name, reader_input=reader_input)


def cut_row(models, prepared):
    """GPU part of one row: gap profiles, word count, boundaries -> cut-file record."""
    array, gap_width = prepared['gap_input']
    batch = reader_lib.pad_batch([array], int(models.gap_finders[0].geometry['width_multiple']), band_channel=True)
    frames = reader_lib.frame_count(gap_width)
    profiles = []
    with torch.inference_mode():
        tensor = torch.from_numpy(batch).to(models.device)
        for finder in models.gap_finders:
            logits = finder.model(tensor)
            profiles.append(torch.sigmoid(logits.float()).cpu().numpy()[0, :frames].astype(np.float32))
    profile = policy.fuse_profiles(profiles, models.gap_weights)
    reader = models.readers[prepared['reader']]
    log_probs = reader_lib.reader_log_probs(reader, [prepared['reader_input']])[0]
    text = greedy_decode(log_probs, reader.codec)
    count, posterior, entropy, member_counts = policy.estimate_count(
        [log_probs], [reader.codec.space_id], [text], rule=models.policy['count'],
        over_cost=float(models.policy['over_cost']), max_words=int(models.policy['max_words']))
    boundaries = policy.place_boundaries(profile, count, source_width=float(prepared['width']),
                                         min_distance=int(models.policy['min_distance']))
    return policy.row_record(prepared['ID'], prepared['width'], prepared['height'], prepared['band'],
                             prepared['band_conf'], profile, boundaries, count, posterior, entropy, member_counts,
                             reader.name, abstain_entropy=float(models.policy['abstain_entropy']),
                             decimals=models.decimals)
