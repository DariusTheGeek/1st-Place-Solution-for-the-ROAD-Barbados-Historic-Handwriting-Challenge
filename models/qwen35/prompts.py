"""Exact prompt text of the Qwen3.5-9B readers and the chat message that carries the images.

The prompt is rendered with the base model's own chat template (chat_template.jinja of the pinned
base) with add_generation_prompt=True and enable_thinking=False; the images come first in the user
turn, the instruction text last.
"""

STRIP_PROMPT = ('Transcribe exactly the main central handwritten line in this historical Barbados record. '
                'Preserve spelling, capitalization, punctuation, spaces, abbreviations and numbers. '
                'Ignore neighboring-line fragments. Output only the transcription.')

NINE_PROMPT = ('These nine images show the same line. Image 1 is the RGB overview; '
               'images 2 through 7 are overlapping RGB windows in reading order; images 8 and 9 are '
               'illumination-flat and ink-residual versions of the full strip. Stitch overlaps only once. '
               'Transcribe the main line exactly, preserving spelling, case, punctuation and spacing. '
               'Output one transcription only.')

PROMPTS = {'strip': STRIP_PROMPT, 'nine': NINE_PROMPT}
IMAGE_COUNT = {'strip': 1, 'nine': 9}


def messages(view):
    """One user turn: one image placeholder per view image, then the instruction."""
    content = [{'type': 'image'} for _ in range(IMAGE_COUNT[view])]
    content.append({'type': 'text', 'text': PROMPTS[view]})
    return [{'role': 'user', 'content': content}]


def prompt_text(processor, view):
    return processor.apply_chat_template(messages(view), tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)
