"""Kraken PP-OCRv6 medium line reader: native loading, preprocessing and CTC emissions.

The checkpoint is a complete Kraken safetensors file (every layer plus the codec in its
`kraken_meta` header) loaded with kraken's own `load_safetensors`; no base weights are fetched.
Inference uses the network in eval mode, so batch-norm layers apply their running statistics as
saved. One line image at a time:

  1. open the JPEG, convert to RGB;
  2. kraken's ImageInputTransforms: aspect-preserving Lanczos resize to height 160, 16 white
     columns on both sides, scale to [0, 1], invert (ink high, paper 0);
  3. zero-pad on the right to a multiple of 8 columns (the network's sequence length unit);
  4. forward pass under bfloat16 autocast on CUDA (weights stay float32), then
     log-softmax over the checkpoint's classes in float32 -> (frames, classes) emissions, blank = 0.

`configure_torch()` makes the CUDA math deterministic (no TF32, deterministic kernels), which the
exactness checks rely on; call it before the first CUDA operation.
"""
import contextlib
import math
import os

from models.kraken import codec as codec_lib


def configure_torch():
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    os.environ.setdefault('NVIDIA_TF32_OVERRIDE', '0')
    import torch
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:  # can only be set once per process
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


class Reader:
    """One fold's checkpoint on one device.

    recipe: the parsed configs/recipes/kraken_medium.yaml (sections model, preprocess, inference).
    """

    def __init__(self, checkpoint, recipe, device='cuda:0'):
        import torch
        from kraken.lib.dataset.utils import ImageInputTransforms
        from kraken.models.loaders import load_safetensors

        model, pre = recipe['model'], recipe['preprocess']
        readers = load_safetensors(str(checkpoint), tasks=['recognition'])
        if len(readers) != 1 or type(readers[0]).__name__ != model['architecture']:
            raise RuntimeError(f'{checkpoint} did not load as exactly one {model["architecture"]}')
        reader = readers[0]
        if reader.variant != model['variant'] or reader.input[1] != 3:
            raise RuntimeError(f'{checkpoint}: variant/channels differ from the recipe')
        if reader.codec is None or reader.codec.max_label != reader.num_classes - 1:
            raise RuntimeError(f'{checkpoint}: codec does not cover classes 1..{reader.num_classes - 1}')
        reader.input = (1, 3, pre['height'], 0)
        reader.user_metadata['height'] = pre['height']
        self.device = torch.device(device)
        reader.to(device=self.device, dtype=torch.float32)
        reader.eval()
        self.reader = reader
        self.codec = reader.codec
        self.index_to_char = codec_lib.index_to_char(reader.codec.c2l)
        self.height = pre['height']
        self.width_multiple = pre['width_multiple']
        self.max_width = pre['max_width']
        self.precision = recipe['inference']['precision']
        if self.precision not in ('bf16', 'fp32'):
            raise ValueError(f'unknown precision {self.precision!r}')
        self.transform = ImageInputTransforms(batch=1, height=pre['height'], width=0, channels=3,
                                              pad=(pre['horizontal_pad'], 0), valid_norm=False,
                                              dtype=torch.float32)

    def _autocast(self):
        import torch
        if self.precision == 'bf16':
            if self.device.type != 'cuda' or not torch.cuda.is_bf16_supported():
                raise RuntimeError('bfloat16 inference needs a bfloat16-capable CUDA GPU')
            return torch.autocast('cuda', dtype=torch.bfloat16)
        return contextlib.nullcontext()

    def image_tensor(self, path):
        """(3, height, width) float tensor, width padded to the multiple; and that width."""
        from PIL import Image
        from torch.nn import functional as F
        with Image.open(path) as original:
            image = original.convert('RGB')
        tensor = self.transform(image)
        if tensor.ndim != 3 or tensor.shape[0] != 3 or tensor.shape[1] != self.height:
            raise RuntimeError(f'{path}: preprocessing returned shape {tuple(tensor.shape)}')
        width = math.ceil(tensor.shape[2] / self.width_multiple) * self.width_multiple
        if width > self.max_width:
            raise ValueError(f'{path}: width {width} exceeds the {self.max_width}-column limit')
        return F.pad(tensor, (0, width - tensor.shape[2])), width

    def emissions(self, path):
        """(frames, classes) float32 numpy log-probabilities for one line image."""
        import torch
        tensor, width = self.image_tensor(path)
        images = torch.stack([tensor]).to(self.device)
        widths = torch.tensor([width], dtype=torch.long, device=self.device)
        with torch.inference_mode():
            with self._autocast():
                logits, lengths = self.reader(images, widths)
            output = logits.float().log_softmax(1).squeeze(2)
            return output[0, :, :int(lengths[0])].T.contiguous().cpu().numpy()

    def greedy(self, log_probs):
        return codec_lib.greedy_text(log_probs, self.codec)
