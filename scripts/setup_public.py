"""Verify locally obtained competition CSVs and rebuild the six language models for inference.

    .venvs/core/bin/python -m scripts.setup_public

Obtain Train.csv, Test.csv and SampleSubmission.csv from Zindi under the competition terms,
and place them in data/ first. This command never downloads competition CSVs or trains GPU models.
"""
import os
import shutil
import subprocess
import sys

import yaml

from common import data, paths
from common.io import sha256


def main():
    missing = [str(paths.csv_path(part).relative_to(paths.ROOT)) for part in ('train', 'test', 'sample')
               if not paths.csv_path(part).is_file()]
    if missing:
        raise SystemExit('Obtain the official files from the Zindi competition data page and place them at: '
                         + ', '.join(missing))
    data.verify_csvs()
    data.folds()
    cfg = yaml.safe_load((paths.CONFIGS / 'kenlm.yaml').read_text())
    destination = paths.ARTIFACTS / 'lm'
    if all((destination / f'{name}.arpa').is_file() and
           sha256(destination / f'{name}.arpa') == spec['sha256'] for name, spec in cfg['models'].items()):
        print('Official CSVs, folds and all six language models verified; setup already complete.')
        return
    env = dict(os.environ)
    env.pop('ROAD_RUN_DIR', None)
    env.pop('STEP_LOG_DIR', None)
    subprocess.run([sys.executable, '-m', 'models.kenlm.build', '--release', 'public-setup'],
                   cwd=paths.ROOT, env=env, check=True)
    source = paths.RUNS / 'public-setup' / 'lm'
    destination.mkdir(parents=True, exist_ok=True)
    for name, spec in cfg['models'].items():
        src = source / f'{name}.arpa'
        if sha256(src) != spec['sha256']:
            raise ValueError(f'language-model checksum mismatch: {name}')
        pending = destination / f'{name}.arpa.tmp'
        shutil.copyfile(src, pending)
        pending.replace(destination / f'{name}.arpa')
    print('Public setup complete. Run bash run_inference.sh --no-reference (GPU), or run_training.sh.')


if __name__ == '__main__':
    main()
