# Third-party notices

## Models

The adapter packages and full checkpoints in the weight repository are modified versions of the
models below. The public bases are downloaded from their own repositories at the pinned revisions.

| Model | Source and revision | Licence | Used as |
|---|---|---|---|
| Qwen3-VL-8B-Instruct, Unsloth 4-bit quantization | `unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit` @ `b5b904c3fcdc7541adf2a2bb219b0ed95288c794` (quantization of `Qwen/Qwen3-VL-8B-Instruct`, Qwen team, Alibaba Cloud) | Apache-2.0 | base of the Qwen3-VL adapter packages |
| Qwen3.5-9B | `Qwen/Qwen3.5-9B` @ `c202236235762e1c871ad0ccb60c8ee5ba337b9a` (Qwen team, Alibaba Cloud; its licence file states "Copyright 2026 Alibaba Cloud") | Apache-2.0 | base of the Qwen3.5 adapter packages |
| LightOnOCR-2-1B-base | `lightonai/LightOnOCR-2-1B-base` @ `c1bc8eb6625be7b34178ff53481b242f7b8ffcb8` (LightOn) | Apache-2.0 | architecture of the LightOn checkpoints; training start |
| ConvNeXt-large (ImageNet-22k, fine-tuned on ImageNet-1k) | `timm/convnext_large.fb_in22k_ft_in1k` @ `dc2e53fad264aa1fb4e5940e0d1c9b79ac6e0854`; Liu et al., "A ConvNet for the 2020s" (2022). The original weights were released by Meta (facebookresearch/ConvNeXt) under the MIT licence, "Copyright (c) Meta Platforms, Inc. and affiliates." (text: `LICENSES/MIT-ConvNeXt.txt`) | Apache-2.0 (timm); MIT (original weights) | architecture of the ConvNeXt reader and cut models; training start |
| PP-OCRv6 (medium) multilingual handwritten and printed text recognition model | Zenodo record [10.5281/zenodo.21788410](https://doi.org/10.5281/zenodo.21788410), Benjamin Kiessling (ALMAnaCH, Inria Paris); byte-identical copy in the weight repository under `upstream/` | Apache-2.0 | architecture of the Kraken checkpoints; training start. Its record asks users to cite kraken (https://kraken.re) and, where possible, to credit the dataset providers it lists |

Apache License 2.0: full text in `LICENSES/Apache-2.0.txt` (https://www.apache.org/licenses/LICENSE-2.0).
MIT licence of the original ConvNeXt weights: full text in `LICENSES/MIT-ConvNeXt.txt`.

## Libraries

Installed from the pinned locks in `install/locks/`; licences as declared by each package.

| Library | Licence |
|---|---|
| PyTorch, torchvision | BSD-3-Clause / BSD |
| Transformers, PEFT, Accelerate, TRL, tokenizers, safetensors, huggingface_hub | Apache-2.0 |
| Unsloth | Apache-2.0 (package licence); the package also ships the AGPL-3.0 text, which applies to some of its files |
| unsloth_zoo | LGPL-3.0-or-later (package licence); the package also ships the AGPL-3.0 text, which applies to some of its files |
| bitsandbytes | MIT |
| xformers | BSD |
| flash-linear-attention, fla-core | MIT |
| causal-conv1d | BSD |
| Triton | MIT |
| timm | Apache-2.0 |
| kraken | Apache-2.0 |
| KenLM (Python module, built locally from the PyPI source; not redistributed) | LGPL-2.1-or-later; a few bundled files are under BSD-3-Clause or MIT-style terms, listed in its `LICENSE` |
| OpenCV (opencv-python-headless) | Apache-2.0 |
| NumPy | BSD-3-Clause and bundled permissive licences |
| pandas, scikit-learn | BSD-3-Clause |
| SciPy | BSD-3-Clause and bundled permissive licences |
| ImageHash | BSD-2-Clause |
| PyWavelets | MIT and BSD-3-Clause |
| Pillow | MIT-CMU |
| RapidFuzz | MIT |
| PyYAML | MIT |

## Data

`data/Train.csv`, `data/Test.csv` and `data/SampleSubmission.csv` are the official competition files;
the images are downloaded from the organizer's URL by `scripts/00_get_data.sh`. They are used under the
competition's terms. The six character language models in `artifacts/lm/` are counted from
`data/Train.csv` (`configs/kenlm.yaml`) and fall under the same terms.
