"""Pixels for the LightOnOCR-2 readers, on LightOn's own processor grid.

LightOn's vision encoder uses 14-pixel patches merged 2 x 2, so every image handed to the processor is
resized with its aspect ratio kept and then padded (never stretched) up to a multiple of 28 pixels. The
padding colour is the median colour of the resized image's border.

strip  one image: the full line image at height 160 (width capped at 5120).
nine   nine images, in this order:
         1     the full line image at height 160 (width cap 5120),
         2-7   six overlapping full-height windows at height 320 (width cap 1280), ordered left to right,
         8     an illumination-flattened copy of the full line at height 160,
         9     an ink-residual copy of the full line at height 160.
       The six windows' horizontal extents come from the shared nine-view geometry
       (preprocessing/views.py, rule "balanced6": every window starts and ends on a word boundary or an
       image edge, equal target widths, about 35 % overlap, full coverage); they always use the full
       image height. This module only turns them into pixels.

All numbers come from the role's recipe (configs/recipes/lighton_*.yaml); the defaults below equal them.
"""
import math

import numpy as np
from PIL import Image, ImageChops, ImageEnhance, ImageFilter, ImageOps

GRID = 28  # 14-pixel patches x 2 x 2 spatial merge


def border_median(image):
    a = np.asarray(image.convert('RGB'))
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]], axis=0)
    return tuple(int(x) for x in np.median(border, axis=0))


def aspect_image(image, height, cap):
    """Resize to `height` (or to width `cap` if that is smaller), keep the aspect ratio, pad to the grid."""
    if min(image.size) <= 0 or min(height, cap) <= 0:
        raise ValueError('invalid image geometry')
    scale = min(height / image.height, cap / image.width)
    w, h = max(1, round(image.width * scale)), max(1, round(image.height * scale))
    im = image.convert('RGB').resize((w, h), Image.Resampling.LANCZOS)
    pw, ph = math.ceil(w / GRID) * GRID, math.ceil(h / GRID) * GRID
    canvas = Image.new('RGB', (pw, ph), border_median(im))
    canvas.paste(im, (0, 0))
    return canvas


def illumination_flat(image):
    """Grey image minus a heavily blurred copy of itself: removes slow shading across the line."""
    gray = ImageOps.grayscale(image)
    background = gray.filter(ImageFilter.GaussianBlur(max(2.0, 0.08 * gray.height)))
    return ImageChops.subtract(gray, background, scale=1.0, offset=224).convert('RGB')


def ink_residual(image):
    """The flattened image with its contrast stretched, so faint ink stands out."""
    gray = ImageOps.autocontrast(ImageOps.grayscale(illumination_flat(image)), cutoff=1)
    return ImageEnhance.Contrast(gray).enhance(1.8).convert('RGB')


def render(image, recipe_render, view, windows=None):
    """(images, layout) for one line image. `layout` records each image's role, source box and size."""
    image = image.convert('RGB')
    r = recipe_render
    if view == 'strip':
        out = aspect_image(image, r['height'], r['width_cap'])
        return [out], [{'role': 'strip', 'box': [0, 0, image.width, image.height], 'size': list(out.size)}]
    if view != 'nine':
        raise ValueError(f'unknown view: {view}')
    w = r['windows']
    if windows is None or len(windows) != w['count']:
        raise ValueError('nine-view rendering needs the six windows of the row')
    if (windows[0][0] != 0 or windows[-1][1] != image.width
            or any(not 0 <= a < b <= image.width for a, b in windows)
            or any(p[1] < q[0] for p, q in zip(windows, windows[1:]))):
        raise ValueError(f'windows {windows} do not cover a {image.width}-pixel line')
    views = [aspect_image(image, r['height'], r['width_cap'])]
    layout = [{'role': 'overview', 'box': [0, 0, image.width, image.height]}]
    for i, (left, right) in enumerate(windows):
        views.append(aspect_image(image.crop((left, 0, right, image.height)), w['height'], w['width_cap']))
        layout.append({'role': f'window{i + 1}', 'box': [left, 0, right, image.height]})
    views.extend([aspect_image(illumination_flat(image), r['height'], r['width_cap']),
                  aspect_image(ink_residual(image), r['height'], r['width_cap'])])
    layout.extend([{'role': 'illumination_flat', 'box': [0, 0, image.width, image.height]},
                   {'role': 'ink_residual', 'box': [0, 0, image.width, image.height]}])
    for v, item in zip(views, layout):
        item['size'] = list(v.size)
    return views, layout
