"""Exact prompt text and chat messages for the Qwen3-VL readers (user turn only at inference)."""

STRIP_PROMPT = ('Transcribe exactly the main central handwritten line in this historical Barbados record. '
                'Preserve the original spelling, capitalization, punctuation, spacing, abbreviations, '
                'numbers, and symbols. Ignore fragments of neighboring lines. Output only the '
                'transcription, with no quotation marks or commentary.')


def nine_prompt(windows=6):
    """Prompt for one overview, ``windows`` crops and two filtered strips (image count = windows + 3)."""
    n = windows
    roles = (f'These {n + 3} images show the same handwritten line. Image 1 is the full RGB overview. '
             f'Images 2 through {n + 1} are overlapping RGB crops ordered left to right. '
             f'Image {n + 2} is an illumination-flat version of the full strip. Image {n + 3} is an ink-residual version of the full strip. '
             'The filtered images are alternate renderings of the same text. ')
    return roles + ('Use the overview for line identity and reading order, and the crops and alternate renderings for character detail. '
                    'Stitch overlapping text exactly once. Transcribe the handwritten line exactly, preserving original spelling, capitalization, '
                    'punctuation, spacing, abbreviations, numbers and symbols. Output only the transcription, with no quotation marks or commentary.')


def messages(images, target=None):
    """Chat messages: one user turn with the images then the prompt (strip: 1 image; nine: 9 images)."""
    if len(images) == 1:
        text = STRIP_PROMPT
    elif len(images) == 9:
        text = nine_prompt(len(images) - 3)
    else:
        raise ValueError(f'expected 1 or 9 images, got {len(images)}')
    result = [{'role': 'user', 'content': [{'type': 'image', 'image': im} for im in images] + [{'type': 'text', 'text': text}]}]
    if target is not None:
        result.append({'role': 'assistant', 'content': [{'type': 'text', 'text': target}]})
    return result
