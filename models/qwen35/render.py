"""Pixels for the Qwen3.5-9B readers (rendered with PIL before the pinned Qwen processor sees them).

Every image handed to the processor is resized with its aspect ratio kept (Lanczos) to a target height,
or to a width cap if that is smaller, and pasted centred on a canvas whose sides are multiples of 32
pixels (16-pixel patches merged 2 x 2). The canvas colour is the per-channel median of the source
image's border pixels. The processor then applies its own area bounds (65,536 to 16,777,216 pixels).

strip  one image: the full line image at height 160 (width cap 5120).
nine   nine images, in this order:
         1     the full line image at height 160 (width cap 5120),
         2-7   six overlapping full-height windows at height 448 (width cap 1792), left to right,
         8     an illumination-flattened copy of the full line at height 160 (width cap 5120),
         9     an ink-residual copy of the full line at height 160 (width cap 5120).
       The window extents come from the shared nine-view geometry (preprocessing/views.py, rule
       "balanced6" on the row's word cuts); windows always keep the full image height.

All sizes come from the role's recipe (configs/recipes/qwen35_*.yaml).
"""
import math

import numpy as np
from PIL import Image, ImageChops, ImageEnhance, ImageFilter, ImageOps

GRID = 32          # 16-pixel patches x 2 x 2 spatial merge
WINDOW_COUNT = 6


def resize_pad(image, height, cap):
    """Aspect-kept Lanczos resize to `height` (or width `cap`), centred on a 32-multiple canvas."""
    image = image.convert('RGB')
    scale = min(height / image.height, cap / image.width)
    w, h = max(1, round(image.width * scale)), max(1, round(image.height * scale))
    pw, ph = math.ceil(w / GRID) * GRID, math.ceil(h / GRID) * GRID
    pw = max(pw, math.ceil(1024 / ph / GRID) * GRID)
    pixels = np.asarray(image)
    border = np.concatenate((pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]))
    colour = tuple(int(v) for v in np.median(border, axis=0))
    canvas = Image.new('RGB', (pw, ph), colour)
    canvas.paste(image.resize((w, h), Image.Resampling.LANCZOS), ((pw - w) // 2, (ph - h) // 2))
    return canvas


def illumination_flat(image):
    """Grey image minus a heavily blurred copy of itself (offset 224): removes slow shading."""
    gray = ImageOps.grayscale(image)
    background = gray.filter(ImageFilter.GaussianBlur(max(2., .08 * gray.height)))
    return ImageChops.subtract(gray, background, scale=1., offset=224).convert('RGB')


def ink_residual(image):
    """The flattened image, auto-contrasted (1 % cut-off) and contrast-boosted 1.8x, so faint ink stands out."""
    flat = ImageOps.grayscale(illumination_flat(image))
    return ImageEnhance.Contrast(ImageOps.autocontrast(flat, cutoff=1)).enhance(1.8).convert('RGB')


def render(image, view, r, windows=None):
    """Images for one line image; `r` is the recipe's render block, `windows` the six [left, right]
    window extents of a nine-view row (preprocessing/views.py, built from the row's word cuts)."""
    image = image.convert('RGB')
    views = [resize_pad(image, r['height'], r['width_cap'])]
    if view == 'strip':
        return views
    if view != 'nine':
        raise ValueError(f'unknown view: {view}')
    if windows is None or len(windows) != WINDOW_COUNT:
        raise ValueError('nine-view rendering needs the six windows of the row')
    from preprocessing.views import check_coverage
    check_coverage([tuple(w) for w in windows], image.width)
    views += [resize_pad(image.crop((a, 0, b, image.height)), r['detail_height'], r['detail_width_cap'])
              for a, b in windows]
    views += [resize_pad(fn(image), r['height'], r['width_cap']) for fn in (illumination_flat, ink_residual)]
    return views
