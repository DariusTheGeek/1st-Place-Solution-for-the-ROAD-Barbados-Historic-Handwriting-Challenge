"""Every inference step keeps an attempt log in outputs/runs/<release>/logs/<step>/: it runs its Python only
through run_logged (scripts/common.sh), never directly."""
import re

import pytest

from common import paths


@pytest.mark.parametrize('script', sorted((paths.ROOT / 'scripts').glob('[0-9][0-9]_*.sh')), ids=lambda p: p.name)
def test_step_runs_its_python_through_run_logged(script):
    text = script.read_text()
    assert re.search(rf'^\s*run_logged {script.stem} ', text, flags=re.MULTILINE), 'no attempt log'
    assert not re.search(r'stack_python|python3? -m', text), 'a direct Python call writes no attempt log'
