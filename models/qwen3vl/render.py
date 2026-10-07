"""Pixels for the Qwen3-VL readers.

Strip view (qwen3vl_strip): the whole line scaled to height 160 (width capped at 5120, aspect
kept, Lanczos), then padded to multiples of 32 pixels with the median colour of the image's
outer border, content centred.

Nine views (qwen3vl_nine), in this order:
  1     the strip view above (overview);
  2-7   the six windows of ``preprocessing/views.py``: full-height crops of the original image,
        each scaled to height 320 (width capped at 1280), padded to multiples of 32 with the
        median of the crop's border pixels;
  8     illumination-flat line (grey minus a Gaussian-blurred background, offset 224) as a strip view;
  9     ink-residual line (autocontrast 1 %, contrast x1.8 of image 8) as a strip view.

The processor must receive these sizes unchanged (one 16-pixel patch grid per image; the
reader checks ``image_grid_thw``). Every function here is deterministic.
"""
import math

import numpy as np
from PIL import Image, ImageChops, ImageEnhance, ImageFilter, ImageOps, ImageStat

GRID = 32
STRIP = dict(height=160, width_cap=5120, interpolation='LANCZOS', padding=0, phase=0)


def strip_geometry(width, height, view=STRIP):
    """Content size, padded canvas size and paste offset of the strip view."""
    if width <= 0 or height <= 0:
        raise ValueError('invalid image size')
    target, cap = view['height'], view['width_cap']
    scale = min(target / height, cap / width)
    cw, ch = max(1, min(cap, round(width * scale))), max(1, min(target, round(height * scale)))
    ow, oh = max(GRID, math.ceil(cw / GRID) * GRID), max(GRID, math.ceil(ch / GRID) * GRID)
    x, y = (ow - cw) // 2, (oh - ch) // 2
    border = view['padding']
    ow, oh = ow + border, oh + border
    x, y = x + border // 2 + view['phase'], y + border // 2 + view['phase']
    if not (0 <= x <= ow - cw and 0 <= y <= oh - ch and ow % GRID == oh % GRID == 0):
        raise ValueError('invalid strip geometry')
    return dict(content_width=cw, content_height=ch, width=ow, height=oh, pad_x=x, pad_y=y)


def border_median(image):
    """Median colour of the outer one-pixel border (side columns resampled to the row length)."""
    w, h = image.size
    border = Image.new('RGB', (2 * w + 2 * h, 1))
    at = 0
    for strip in (image.crop((0, 0, w, 1)), image.crop((0, h - 1, w, h)),
                  image.crop((0, 0, 1, h)).resize((h, 1)), image.crop((w - 1, 0, w, h)).resize((h, 1))):
        border.paste(strip, (at, 0))
        at += strip.width
    return tuple(int(x) for x in ImageStat.Stat(border).median)


def render_strip(image, view=STRIP):
    geo = strip_geometry(*image.size, view)
    content = image.resize((geo['content_width'], geo['content_height']), getattr(Image.Resampling, view['interpolation']))
    if (geo['width'], geo['height']) == content.size and geo['pad_x'] == geo['pad_y'] == 0:
        return content
    canvas = Image.new('RGB', (geo['width'], geo['height']), border_median(image))
    canvas.paste(content, (geo['pad_x'], geo['pad_y']))
    return canvas


def illumination_flat(image):
    gray = ImageOps.grayscale(image)
    background = gray.filter(ImageFilter.GaussianBlur(max(2., .08 * gray.height)))
    return ImageChops.subtract(gray, background, scale=1., offset=224).convert('RGB')


def ink_residual(image):
    return ImageEnhance.Contrast(ImageOps.autocontrast(ImageOps.grayscale(illumination_flat(image)), cutoff=1)).enhance(1.8).convert('RGB')


def window_view(image, height, cap):
    """Uniform scaling (never width alone), then padding to multiples of 32 with the border median."""
    scale = min(height / image.height, cap / image.width)
    w, h = max(1, round(image.width * scale)), max(1, round(image.height * scale))
    resized = image.resize((w, h), Image.Resampling.LANCZOS)
    a = np.asarray(image)
    border = np.concatenate((a[0], a[-1], a[:, 0], a[:, -1]))
    color = tuple(int(x) for x in np.median(border, axis=0))
    canvas = Image.new('RGB', (math.ceil(w / GRID) * GRID, math.ceil(h / GRID) * GRID), color)
    canvas.paste(resized, ((canvas.width - w) // 2, (canvas.height - h) // 2))
    return canvas


def render_nine(image, views, window_height=320, window_cap=1280):
    """Nine images from the original line image and its views record (``preprocessing/views.py``)."""
    if image.size != (views['width'], views['height']):
        raise ValueError(f"{views['ID']}: image size {image.size} differs from the views record")
    windows = views['windows']
    if len(windows) != 6 or windows[0][0] != 0 or windows[-1][1] != image.width:
        raise ValueError(f"{views['ID']}: invalid windows")
    flat, ink = illumination_flat(image), ink_residual(image)
    images = [render_strip(image)]
    images += [window_view(image.crop((left, 0, right, image.height)), window_height, window_cap) for left, right in windows]
    images += [render_strip(flat), render_strip(ink)]
    return images


def load_rgb(path):
    with Image.open(path) as source:
        return source.convert('RGB')
