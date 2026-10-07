"""Exact prompt text and chat structure for the LightOnOCR-2 readers.

The strings below are part of the numerical recipe: the shipped checkpoints were fitted with them, and any
change (even whitespace) changes the token sequence the model sees.
"""

LINE_PROMPT = ("Transcribe exactly the main central handwritten line in this historical Barbados record. "
               "Preserve the original spelling, capitalization, punctuation, spacing, abbreviations, numbers, and symbols. "
               "Ignore fragments of neighboring lines. Output only the transcription, with no quotation marks or commentary.")

NINE_VIEW_INTRO = ("These 9 images show the same handwritten line. Image 1 is the full RGB overview. "
                   "Images 2 through 7 are overlapping RGB crops ordered left to right."
                   " Images 8 and 9 are illumination-flat and ink-residual versions of the full strip."
                   " Use the overview for reading order and the other views for detail. Stitch overlapping text exactly once. ")

VIEW_COUNTS = {'strip': 1, 'nine': 9}


def instruction(image_count):
    """User text for one image (strip) or nine images (nine-view)."""
    if image_count == 1:
        return LINE_PROMPT
    if image_count == 9:
        return NINE_VIEW_INTRO + LINE_PROMPT
    raise ValueError(f'unsupported number of images: {image_count}')


def conversation(image_count):
    """One user turn: the image placeholders first, then the instruction text."""
    content = [{'type': 'image'} for _ in range(image_count)]
    content.append({'type': 'text', 'text': instruction(image_count)})
    return [{'role': 'user', 'content': content}]
