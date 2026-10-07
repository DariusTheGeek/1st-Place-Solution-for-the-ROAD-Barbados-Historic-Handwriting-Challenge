"""Export public source files into a new folder, without competition content or Git history.

    .venvs/core/bin/python -m scripts.export_public --output outputs/delivery/road-public

Run this in the complete working repository. The output is never pushed automatically.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil

from common import paths
from common.io import sha256
from scripts.package_delivery import collect

# Only this reviewed illustration contains no competition images or transcriptions.
PUBLIC_ASSETS = {'assets/scoreboard.png'}
PUBLIC_DIRS = {'common', 'configs', 'models', 'preprocessing', 'ensemble', 'scripts', 'install',
               'tests', 'LICENSES'}
PUBLIC_ARTIFACTS = ('artifacts/folds/', 'artifacts/manifests/')
PUBLIC_ROOT = {'README.md', 'SOLUTION.md', 'NOTICE.md', 'install.sh', 'run_training.sh',
               'run_inference.sh', 'download_weights.py', 'pytest.ini', '.gitignore'}

PUBLIC_SETUP = '''## 1 · Quick start

This public source export omits competition CSVs, images, transcript-derived language models,
frozen predictions and the submitted answer. Obtain the data through the
[Zindi competition data page](https://zindi.world/competitions/road-barbados-historic-handwriting-challenge/data)
under its terms. Place `Train.csv`, `Test.csv` and `SampleSubmission.csv` in `data/`.
Their original bytes are checked against `data/SHA256SUMS`.

Use Linux with Python, pip, curl, unzip, g++, zlib headers and an NVIDIA CUDA 12.8 driver.
Inference needs one 48 GB GPU, about 140 GB disk and 64 GB RAM; training needs about 350 GB disk
and 128 GB RAM. Installation and first acquisition need internet access.

```bash
bash install.sh
.venvs/core/bin/python -m scripts.setup_public
bash run_inference.sh --no-reference --limit 20   # GPU smoke test
bash run_inference.sh --no-reference              # full test set
```

Setup rebuilds all six character language models from the official training CSV on CPU and verifies
their hashes. It runs no GPU training. Inference acquires the organizer's images and the pinned public
weights automatically, then writes `outputs/submission/final_submission.csv` with all 1,374 test IDs.
Keep locally acquired data and generated outputs out of Git; the supplied `.gitignore` covers them.

`--no-reference` validates output hashes, schema, IDs, ordering and the final submission copy without
the private frozen predictions. Held-out runs still score against the locally provided training labels.
`--quick` and `--strict-reference` require the private handover reference files and are not public setup commands.

```bash
bash run_training.sh --release my-run --gpus 0,1,2,3
bash run_inference.sh --release my-run --no-reference --rows all --gpus 0,1,2,3
```

Training uses the same model code and recipes as the Zindi handover. More GPUs distribute folds;
rerunning a stopped command checks and reuses completed work. Logs stay under `outputs/runs/`.

<br>

'''


def public_file(name):
    path = Path(name)
    if name.startswith('assets/'):
        return name in PUBLIC_ASSETS
    return (name in PUBLIC_ROOT or path.parts[0] in PUBLIC_DIRS or name.startswith(PUBLIC_ARTIFACTS)
            or name in {'data/SHA256SUMS', 'artifacts/images.sha256'})


def without_private_figures(text):
    text = re.sub(r'^!\[[^\n]*\]\(assets/[^\n]*\)\s*$', '', text, flags=re.MULTILINE)
    text = re.sub(r'^<img[^\n]*src="assets/(?!scoreboard\.png)[^\n]*\n?', '', text, flags=re.MULTILINE)
    text = re.sub(r'^<p[^\n]*Figure 1\.[^\n]*\n?', '', text, flags=re.MULTILINE)
    return text


def public_readme(text):
    before, rest = text.split('## 1 · Quick start', 1)
    _, after = rest.split('## 2 · Pipeline at a glance', 1)
    text = without_private_figures(before + PUBLIC_SETUP + '## 2 · Pipeline at a glance' + after)
    text = text.replace('Every step, with its own picture:', 'Every step explained:')
    text = text.replace('Each step, with its own picture:', 'Each step explained:')
    text = text.replace('six character models, equal to the shipped `artifacts/lm/`',
                        'six character models, verified against `configs/kenlm.yaml`')
    # Inline runnable examples also need the public check mode, including bounded new releases.
    def public_command(match):
        command = match.group(1)
        if not any(flag in command.split() for flag in ('--no-reference', '--quick', '--strict-reference')):
            command = command.replace('bash run_inference.sh', 'bash run_inference.sh --no-reference', 1)
        return f'`{command}`'

    text = re.sub(r'`(bash run_inference\.sh[^`\n]*)`', public_command, text)
    text = text.replace('| `data/Train.csv` |', '| `data/Train.csv` (obtain locally) |')
    text = text.replace('| `data/Test.csv` |', '| `data/Test.csv` (obtain locally) |')
    text = text.replace('| `data/SampleSubmission.csv` |', '| `data/SampleSubmission.csv` (obtain locally) |')
    text = text.replace('# competition CSVs and SHA256SUMS; images/ is downloaded',
                        '# SHA256SUMS; add the official CSVs locally')
    text = text.replace('# folds, character language models, release manifests',
                        '# folds, release manifests; language models rebuilt locally')
    text = text.replace('# the write-up: why each step, with pictures', '# the solution write-up')
    text = text.replace('# pictures', '# aggregate scoreboard')
    # Replace the whole handover-only bullet, including its wrapped lines.
    text = re.sub(r'^- \*\*Shipped in this repository, no download:\*\*[^\n]*(?:\n[ \t]+[^\n]*)*',
                  '- **Prepared locally:** setup rebuilds the six character language models in `artifacts/lm/`\n'
                  '  from the official `Train.csv` and checks their hashes against `configs/kenlm.yaml`.\n'
                  '  Frozen predictions and the submitted answer are omitted from this public export.',
                  text, flags=re.MULTILINE)
    text = re.sub(r'^.*outputs/reference/.*\n', '', text, flags=re.MULTILINE)
    text = re.sub(r'<details>\n<summary>Tests</summary>.*?</details>',
                  '<details>\n<summary>Tests</summary>\n\n```bash\n'
                  'bash install.sh core\n.venvs/core/bin/python -m pytest tests/test_metrics.py tests/test_public_workflow.py tests/test_public_export.py\n'
                  '```\n\nThe complete review suite also uses private reference artifacts.\n</details>', text, flags=re.DOTALL)
    return text


def public_model_readme(name, text):
    """Keep handover evidence as history while making public setup/test prerequisites explicit."""
    if name == 'models/kenlm/README.md':
        text = text.replace('The six files ship in `artifacts/lm/`, where step 17 reads\nthem.',
                            'Public setup (`.venvs/core/bin/python -m scripts.setup_public`) rebuilds the six files\n'
                            'from locally obtained official CSVs into `artifacts/lm/`, where step 17 reads them.')
        text = text.replace('so the rebuild reproduces the shipped files byte for byte.',
                            'so the rebuild reproduces the handover language models byte for byte.')
    if name == 'models/kraken/README.md':
        text = text.replace('with the shipped\nlanguage models', 'with the locally rebuilt\nlanguage models')
        text = text.replace('CUDA_VISIBLE_DEVICES=0 .venvs/kraken/bin/python -m pytest tests/gpu/test_kraken_smoke.py -q\n', '')
    if name in {'models/kraken/README.md', 'models/lighton/README.md', 'models/qwen3vl/README.md'}:
        title, rest = text.split('\n', 1)
        text = (title + '\n\nThe reference-comparison GPU tests described below require private handover '
                'artifacts omitted from this public export. After public setup, use '
                '`bash run_inference.sh --no-reference --limit 20` for a GPU smoke run.\n' + rest)
    return text


def export(output):
    output = output.resolve()
    if output.exists():
        raise ValueError(f'output already exists: {output}')
    release, files = collect()
    output.mkdir(parents=True)
    inventory, source = {}, {}
    for file in files:
        name = file.relative_to(paths.ROOT).as_posix()
        if not public_file(name):
            continue
        target = output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(file, target)
        source[name] = sha256(file)
        if name == 'README.md':
            target.write_text(public_readme(file.read_text()))
        elif name == 'SOLUTION.md':
            target.write_text(without_private_figures(file.read_text()))
        elif name.startswith('models/') and name.endswith('/README.md'):
            target.write_text(public_model_readme(name, file.read_text()))
        elif name == '.gitignore':
            target.write_text(file.read_text() + '\n# Local competition content and generated artifacts\n'
                              '/data/*\n!/data/SHA256SUMS\n/artifacts/lm/\n/outputs/\n')
        inventory[name] = sha256(target)
    # Refuse accidental inclusion of full competition transcripts in public text/code.
    from common import data
    transcripts = [text for _, text in data.train_rows() if len(text) >= 40]
    for name in inventory:
        if Path(name).suffix in {'.png', '.jpg'}:
            continue
        text = (output / name).read_text()
        if any(transcript in text for transcript in transcripts):
            raise ValueError(f'competition transcript found in public export: {name}')
    (output / 'EXPORT.sha256').write_text(''.join(f'{digest}  {name}\n' for name, digest in sorted(inventory.items())))
    record = dict(profile='public', release=release, files=len(inventory), inventory='EXPORT.sha256',
                  source_sha256=source, exported_sha256=inventory,
                  source_inventory_sha256=hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest())
    (output / 'EXPORT.json').write_text(json.dumps(record, indent=2) + '\n')
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    record = export(args.output)
    print(f'{args.output}: {record["files"]} public files; no Git history copied')


if __name__ == '__main__':
    main()
