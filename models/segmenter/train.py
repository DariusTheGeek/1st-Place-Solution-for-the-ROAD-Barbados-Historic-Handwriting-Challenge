"""Training for the cut models: the two word-count readers and the five gap finders.

    python -m models.segmenter.train --release <name> --model count_short|count_tall [--max-steps N] [--resume]
    python -m models.segmenter.train --release <name> --model gap --fold K [--align-from <name>] [--max-steps N] [--resume]

Every model starts from the pinned public base ``timm/convnext_large.fb_in22k_ft_in1k``
(``weights/upstream/``); heads are initialised by PyTorch's defaults under the recipe seed. The
loop, checkpoints, resume and endpoint export are those of ``models.convnext.train``. Settings:
``training`` in ``configs/recipes/segmenter.yaml``.

* ``count_short``: all 4,098 labelled rows, height 128; the CTC reader recipe with its word-count head.
* ``count_tall``: the labelled rows whose image is at least 200 px tall (1,031 rows), height 192.
  Both report their fit on fold 0's rows at the end; those rows are part of their training data.
* ``gap`` (fold K): rows of the other folds whose word boundaries the out-of-fold aligner produced
  (``outputs/runs/<release>/align/oof.jsonl``, usable rows only; ``--align-from`` reads another
  release's file). Input: the grayscale strip at height 192 plus a band channel (1 on the main
  text-line rows from the pixels-only selector, jittered during training). Target: a Gaussian bump
  (sigma 1.5 columns) at every word boundary on the 4-pixel column grid; loss: binary
  cross-entropy with positive weight 8 over the valid columns. Fold K's aligned rows are scored at
  the end (threshold peaks vs aligned boundaries).

Outputs go to ``outputs/runs/<release>/train/<count_short|count_tall|gap_f<K>>/`` (see
``models.convnext.train``); ``endpoint/`` loads with ``load_reader`` / ``load_gap_finder``.
"""
import os
import random
import sys

import numpy as np

from common import data, paths
from common.io import sha256
from models.convnext import model as lib
from models.convnext import train as trainer
from preprocessing import cuts as contract

RECIPE = paths.CONFIGS / 'recipes' / 'segmenter.yaml'
MODELS = ('count_short', 'count_tall', 'gap')


# ----------------------------------------------------------------------------------------------
# span metrics (validation of gap finders)
# ----------------------------------------------------------------------------------------------


def span_iou(a, b):
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    if inter == 0.0:
        return 0.0
    return inter / ((a[1] - a[0]) + (b[1] - b[0]) - inter)


def evaluate_spans(predicted, reference, iou_threshold=0.5, over_cut_containment=0.5):
    """One-to-one greedy matching by descending IoU; returns per-row counts for pooling."""
    pairs = sorted(((span_iou(p, r), i, j) for i, p in enumerate(predicted) for j, r in enumerate(reference)
                    if span_iou(p, r) >= iou_threshold), key=lambda t: (-t[0], t[1], t[2]))
    used_p, used_r, matches = set(), set(), []
    for iou, i, j in pairs:
        if i not in used_p and j not in used_r:
            used_p.add(i)
            used_r.add(j)
            matches.append((i, j))
    error = sum(abs(predicted[i][0] - reference[j][0]) + abs(predicted[i][1] - reference[j][1]) for i, j in matches)
    over = 0
    for i, span in enumerate(predicted):
        if i in used_p:
            continue
        length = span[1] - span[0]
        if max((max(0.0, min(span[1], r[1]) - max(span[0], r[0])) / length for r in reference), default=0.0) \
                > over_cut_containment:
            over += 1
    return dict(tp=len(matches), predicted=len(predicted), reference=len(reference), boundary_error=error,
                over_cut=over)


def pool_spans(rows):
    tp = sum(r['tp'] for r in rows)
    predicted = sum(r['predicted'] for r in rows)
    reference = sum(r['reference'] for r in rows)
    precision = tp / predicted if predicted else 0.0
    recall = tp / reference if reference else 0.0
    return dict(rows=len(rows), span_f1=2 * precision * recall / (precision + recall) if precision + recall else 0.0,
                precision=precision, recall=recall,
                boundary_mae=sum(r['boundary_error'] for r in rows) / (2 * tp) if tp else float('nan'),
                count_mae=sum(abs(r['predicted'] - r['reference']) for r in rows) / len(rows) if rows else 0.0,
                over_cut_rate=sum(r['over_cut'] for r in rows) / predicted if predicted else 0.0)


def spans_from_edges(edges, width):
    points = [0.0, *sorted(float(e) for e in edges), float(width)]
    return [(a, b) for a, b in zip(points, points[1:]) if b > a]


# ----------------------------------------------------------------------------------------------
# gap-finder task
# ----------------------------------------------------------------------------------------------


def bump_target(width, centres_px, sigma_columns):
    """Per 4-pixel column: max over boundaries of exp(-0.5 * ((column - centre) / sigma)^2)."""
    columns = -(-int(width) // lib.FRAME_STRIDE)
    target = np.zeros(columns, dtype=np.float32)
    if centres_px:
        grid = np.arange(columns, dtype=np.float32)
        for centre in centres_px:
            target = np.maximum(target, np.exp(-0.5 * ((grid - centre / lib.FRAME_STRIDE) / sigma_columns) ** 2))
    return target


class GapFinderTask:
    family = 'gap_finder'

    def __init__(self, *, rows, validation, architecture, geometry, augmentation, sigma_columns, pos_weight, seed,
                 base_file, label_sha256, workers=4):
        self.rows, self.validation = list(rows), list(validation)   # aligner records
        self.architecture, self.geometry = dict(architecture), dict(geometry)
        self.augmentation, self.sigma, self.pos_weight = dict(augmentation), float(sigma_columns), float(pos_weight)
        self.seed, self.base_file, self.label_sha256 = int(seed), base_file, label_sha256
        self.cache = trainer.StripCache([r['ID'] for r in self.rows + self.validation], geometry, workers)
        self.height = int(geometry['target_height'])

    def widths(self):
        return [self.cache.widths[r['ID']] for r in self.rows]

    def prefetch(self, indices):
        self.cache.prefetch([self.rows[i]['ID'] for i in indices])

    def sample(self, record, augment, epoch=0):
        """``(image [2, H, W] float32, target [ceil(W / 4)] float32)``; image = strip + band mask.

        Augmentation (training only), keyed by (seed, row) - and the epoch when ``per_epoch`` is set:
        contrast and brightness factors and band jitter from one generator, Gaussian noise from a
        second one."""
        row_id = record['ID']
        pixels = self.cache.get(row_id).astype(np.float32)
        height, width = pixels.shape
        source_width, source_height = self.cache.source_size(row_id)
        y0, y1 = contract.scale_band(record['band_px'], source_height, height)
        if augment:
            spec = self.augmentation
            parts = (row_id, 'cutter') + ((epoch,) if spec.get('per_epoch') else ())
            rng = random.Random(trainer.deterministic_key(self.seed, *parts))
            pixels = pixels * (1.0 + rng.uniform(-1, 1) * float(spec['contrast']))
            pixels = pixels + rng.uniform(-1, 1) * float(spec['brightness']) * 255.0
            noise = np.random.default_rng(trainer.deterministic_key(self.seed, *(parts[:1] + ('noise',) + parts[2:])))
            pixels = pixels + noise.normal(0.0, float(spec['noise_std']), pixels.shape)
            jitter = float(spec['band_jitter_fraction']) * (y1 - y0)
            y0 = max(0, y0 + int(rng.uniform(-1, 1) * jitter))
            y1 = min(height, y1 + int(rng.uniform(-1, 1) * jitter))
            y1 = max(y1, y0 + 1)
        pixels = np.clip(pixels, 0.0, 255.0) / 127.5 - 1.0
        mask = np.zeros_like(pixels)
        mask[y0:y1, :] = 1.0
        scale = width / float(source_width)
        target = bump_target(width, [b * scale for b in record['boundaries']], self.sigma)
        return np.stack([pixels, mask]).astype(np.float32), target

    def collate(self, samples):
        images = lib.pad_batch([s[0] for s in samples], int(self.geometry['width_multiple']), band_channel=True)
        columns = -(-images.shape[-1] // lib.FRAME_STRIDE)
        targets = np.zeros((len(samples), columns), dtype=np.float32)
        mask = np.zeros((len(samples), columns), dtype=np.float32)
        for row, (_, target) in enumerate(samples):
            targets[row, :target.shape[0]] = target
            mask[row, :target.shape[0]] = 1.0
        return dict(images=images, targets=targets, mask=mask)

    def prepare_batch(self, indices, epoch):
        return self.collate([self.sample(self.rows[i], augment=True, epoch=epoch) for i in indices])

    def to_device(self, prepared, device):
        import torch

        return {k: torch.from_numpy(v).to(device, non_blocking=True) for k, v in prepared.items()}

    def build_model(self, device):
        from models.segmenter.model import GapFinder

        a = self.architecture
        return GapFinder(a['backbone'], in_chans=int(a['in_chans']), out_indices=tuple(a['out_indices']),
                         fused_dim=int(a['fused_dim']), base_file=self.base_file).to(device)

    def loss(self, model, batch):
        import torch

        logits = model(batch['images'])
        weight = torch.tensor(self.pos_weight, device=logits.device)
        per_column = torch.nn.functional.binary_cross_entropy_with_logits(logits.float(), batch['targets'],
                                                                          reduction='none', pos_weight=weight)
        loss = (per_column * batch['mask']).sum() / batch['mask'].sum()
        return loss, dict(columns=int(batch['mask'].sum().item()))

    def endpoint_config(self, weights_file, digest, size):
        a, g = self.architecture, self.geometry
        return dict(schema=1, kind='gap_finder',
                    architecture=dict(backbone=a['backbone'], in_chans=int(a['in_chans']),
                                      out_indices=[int(x) for x in a['out_indices']], fused_dim=int(a['fused_dim']),
                                      pooling='mean', band_input='channel'),
                    geometry=dict(color='L', target_height=int(g['target_height']), width_cap=int(g['width_cap']),
                                  width_multiple=int(g['width_multiple']), frame_stride=4, resample='bicubic',
                                  scale='x / 127.5 - 1', pad_value=-1.0, band_pad_value=0.0),
                    output='sigmoid gap score per 4-pixel column',
                    weights=dict(file=weights_file, bytes=size, sha256=digest))

    def load_endpoint(self, folder, device):
        from models.segmenter.model import load_gap_finder

        return load_gap_finder(folder, device).model.eval()

    def _probe_rows(self):
        return (self.validation or self.rows)[:2]

    def probe_input(self, device):
        import torch

        samples = [self.sample(r, augment=False) for r in self._probe_rows()]
        return torch.from_numpy(self.collate(samples)['images']).to(device)

    def probe_output(self, model, images):
        return model(images)

    def diagnostics(self, model, device, threshold=0.5, min_distance=4):
        """Threshold peaks (one forward pass per row, float32) against the aligned boundaries."""
        import torch

        rows = []
        with torch.inference_mode():
            for record in self.validation:
                image, _ = self.sample(record, augment=False)
                width = image.shape[2]
                batch = lib.pad_batch([image], int(self.geometry['width_multiple']), band_channel=True)
                profile = torch.sigmoid(model(torch.from_numpy(batch).to(device)).float()).cpu().numpy()[0]
                columns = -(-width // lib.FRAME_STRIDE)
                profile = profile[:columns]
                candidates = [i for i in contract.local_maxima(profile.tolist()) if profile[i] >= threshold]
                peaks = contract.suppress(profile.tolist(), candidates, min_distance)
                predicted = [(a * lib.FRAME_STRIDE, b * lib.FRAME_STRIDE) for a, b in spans_from_edges(peaks, columns)]
                scale = width / float(self.cache.source_size(record['ID'])[0])
                reference = spans_from_edges([b * scale for b in record['boundaries']], width)
                rows.append(evaluate_spans(predicted, reference))
        return dict(pool_spans(rows), threshold=threshold, min_distance_columns=min_distance)

    def identity(self):
        return dict(rows_sha256=trainer.canonical_sha256([r['ID'] for r in self.rows]),
                    validation_sha256=trainer.canonical_sha256([r['ID'] for r in self.validation]),
                    labels_sha256=self.label_sha256, geometry=self.geometry, architecture=self.architecture,
                    augmentation=self.augmentation)

    def close(self):
        self.cache.close()


# ----------------------------------------------------------------------------------------------
# populations and command line
# ----------------------------------------------------------------------------------------------


def count_reader_rows(spec):
    """Rows (ID order) for a word-count reader, and its fit-monitor rows (fold 0, also trained on)."""
    labelled = sorted(data.train_rows())
    minimum = spec['rows'].get('min_source_height')
    if minimum is not None:
        labelled = [(i, t) for i, t in labelled if lib.image_size(paths.image_path(i))[1] >= int(minimum)]
    membership = data.folds()
    monitor = [(i, t) for i, t in labelled if membership[i] == int(spec['monitor_fold'])]
    return labelled, monitor


def gap_rows(release, fold, align_from=None):
    """Training rows (usable aligned rows of the other folds, Train.csv order) and fold rows."""
    folder = contract.align_source(release, align_from)
    records = contract.load_alignment(release, directory=folder)
    membership = data.folds()
    order = [row_id for row_id, _ in data.train_rows()]
    missing = [i for i in order if i not in records]
    if missing:
        raise SystemExit(f'error: the alignment in {folder} lacks {len(missing)} labelled rows '
                         f'(first: {missing[0]}); run scripts/train/align.sh for all folds')
    rows = [records[i] for i in order if membership[i] != fold and records[i]['usable']]
    validation = [records[i] for i in order if membership[i] == fold and not records[i]['abstain']]
    excluded = sum(1 for i in order if membership[i] != fold and not records[i]['usable'])
    return rows, validation, excluded, sha256(folder / 'oof.jsonl'), folder


def main(argv=None):
    p = trainer.training_parser('Train one cut model (word-count reader or gap finder).')
    p.add_argument('--model', required=True, choices=MODELS)
    p.add_argument('--align-from', default=None, metavar='RELEASE',
                   help="word boundaries from another release's run folder (a release name; outputs/runs/<name>/align/)")
    args = p.parse_args(argv)
    trainer.check_training_args(args, needs_fold=args.model == 'gap')
    if args.model != 'gap' and args.fold is not None:
        raise SystemExit('error: word-count readers train on every fold; drop --fold')
    if args.model == 'gap':
        spec, recipe_sha = trainer.recipe_section(RECIPE, 'training')
        spec = spec['gap_finder']
        recipe_sha = trainer.canonical_sha256(spec)
        base = trainer.verified_base(spec['base'], args.release)
        rows, validation, excluded, label_sha, folder = gap_rows(args.release, args.fold, args.align_from)
        task = GapFinderTask(rows=rows, validation=validation, architecture=spec['architecture'],
                             geometry=spec['geometry'], augmentation=spec['augmentation'],
                             sigma_columns=spec['target']['sigma_columns'], pos_weight=spec['pos_weight'],
                             seed=spec['loop']['seed'], base_file=base, label_sha256=label_sha,
                             workers=min(4, max(1, args.workers)))
        name = f'gap_f{args.fold}'
        extra = dict(fold=args.fold, training_rows=len(rows), validation_rows=len(validation),
                     excluded_unusable_rows=excluded, labels=os.path.relpath(folder / 'oof.jsonl', paths.ROOT))
    else:
        spec, _ = trainer.recipe_section(RECIPE, 'training')
        spec = spec[args.model]
        recipe_sha = trainer.canonical_sha256(spec)
        base = trainer.verified_base(spec['base'], args.release)
        rows, monitor = count_reader_rows(spec)
        codec = trainer.global_codec()
        if codec.sha256() != spec['codec_sha256']:
            raise SystemExit('error: the character set of Train.csv differs from the recipe codec')
        task = trainer.ReaderTask(rows=rows, validation=monitor, codec=codec, architecture=spec['architecture'],
                                  geometry=spec['geometry'], augmentation=spec['augmentation'],
                                  seed=spec['loop']['seed'], base_file=base,
                                  count_loss_weight=spec['count_loss_weight'],
                                  infinite_row_fraction_max=spec['ctc_infeasible_row_fraction_max'],
                                  workers=min(4, max(1, args.workers)),
                                  validation_note=f'fold {spec["monitor_fold"]} rows, also used for training',
                                  ctc_device=spec.get('ctc_device', 'cpu'))
        name = args.model
        extra = dict(training_rows=len(rows), monitor_rows=len(monitor))
    trainer.train_role(args=args, name=name, task=task, settings=trainer.LoopSettings.from_recipe(spec['loop']),
                       recipe_sha=recipe_sha, base_spec=spec['base'], extra=extra)
    return 0


if __name__ == '__main__':
    sys.exit(main())
