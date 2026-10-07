"""install/install.sh on a slow link and on a Python that refuses pip installs (PEP 668). It runs on a copy, with stub
uv, python3 and sleep alone on PATH: nothing is downloaded and no real environment is touched."""
from pathlib import Path
import shutil
import subprocess

import pytest

from common import paths

# Records each call with the download settings it saw; "pip sync" fails $UV_FAILS times, then succeeds.
UV = r'''echo "$*|${UV_CONCURRENT_DOWNLOADS-}|${UV_HTTP_TIMEOUT-}" >> "$CALLS/uv"
if [[ $1 == venv ]]; then
  mkdir -p "${!#}/bin"
  printf '#!/usr/bin/env bash\necho "$*" >> "$CALLS/python"\n' > "${!#}/bin/python"
  chmod +x "${!#}/bin/python"
  exit 0
fi
[[ $(grep -c '^pip sync' "$CALLS/uv") -gt $UV_FAILS ]]
'''
# A pip that prints $PIP_ERROR and fails unless given --break-system-packages, which installs the stub uv.
PYTHON3 = r'''echo "$*" >> "$CALLS/python3"
if [[ " $* " != *" --break-system-packages "* ]]; then echo "$PIP_ERROR" >&2; exit 1; fi
mkdir -p "$HOME/.local/bin" && cp "$STUB_UV" "$HOME/.local/bin/uv"
'''
# The end of pip's PEP 668 refusal (pip 23 and later), as on Ubuntu 24.04 and Debian 12
PEP668 = ('note: If you believe this is a mistake, please contact your Python installation or OS distribution '
          'provider. You can override this, at the risk of breaking your Python installation or OS, by passing\n'
          '--break-system-packages.\nhint: See PEP 668 for the detailed specification.')


def stub(path, body):
    path.write_text('#!/usr/bin/env bash\n' + body)
    path.chmod(0o755)


def setup(tmp_path, with_uv=True):
    root = tmp_path / 'repo'
    for folder in ('install/stacks', 'install/locks'):
        (root / folder).mkdir(parents=True)
    shutil.copy(paths.ROOT / 'install' / 'install.sh', root / 'install' / 'install.sh')
    (root / 'install' / 'stacks' / 'unit.env').write_text('PYTHON_VERSION=3.10.12\nCHECK_IMPORTS=""\n')
    (root / 'install' / 'locks' / 'unit.lock').write_text('')
    tools = tmp_path / 'bin'
    tools.mkdir()
    for name in ('bash', 'dirname', 'grep', 'mkdir', 'chmod', 'cp'):
        if not shutil.which(name):
            pytest.skip(f'{name} not installed')
        (tools / name).symlink_to(shutil.which(name))
    stub(tools / 'sleep', 'echo "$*" >> "$CALLS/sleep"\n')
    stub(tools / 'python3', PYTHON3)
    stub(tmp_path / 'uv', UV)
    if with_uv:
        shutil.copy(tmp_path / 'uv', tools / 'uv')
    (tmp_path / 'calls').mkdir()
    env = dict(PATH=str(tools), HOME=str(tmp_path / 'home'), CALLS=str(tmp_path / 'calls'), UV_FAILS='0',
               STUB_UV=str(tmp_path / 'uv'), PIP_ERROR='')
    return root, env


def install(root, env, **settings):
    return subprocess.run([shutil.which('bash'), str(root / 'install' / 'install.sh'), 'unit'],
                          env=dict(env, **settings), capture_output=True, text=True, timeout=60)


def calls(env, tool):
    record = Path(env['CALLS']) / tool
    return record.read_text().splitlines() if record.exists() else []


def syncs(env):
    return [call for call in calls(env, 'uv') if call.startswith('pip sync')]


def test_slow_link_gets_few_downloads_a_long_timeout_and_three_tries(tmp_path):
    root, env = setup(tmp_path)
    result = install(root, env, UV_FAILS='2')
    assert result.returncode == 0, result.stderr
    assert len(syncs(env)) == 3 and all(call.endswith('|4|300') for call in calls(env, 'uv'))
    assert calls(env, 'sleep') == ['15', '15']
    for attempt in (1, 2):
        assert f'download failed (try {attempt} of 3); retrying in 15 s' in result.stdout
    assert calls(env, 'python') == ['install/check_env.py unit']   # the environment is checked once, at the end


def test_caller_download_settings_win(tmp_path):
    root, env = setup(tmp_path)
    result = install(root, env, UV_CONCURRENT_DOWNLOADS='1', UV_HTTP_TIMEOUT='900')
    assert result.returncode == 0, result.stderr
    assert len(syncs(env)) == 1 and all(call.endswith('|1|900') for call in calls(env, 'uv'))
    assert calls(env, 'sleep') == []


def test_third_failed_download_stops_with_one_line(tmp_path):
    root, env = setup(tmp_path)
    result = install(root, env, UV_FAILS='9')
    assert result.returncode == 1
    assert result.stderr.splitlines() == ['error: could not download the unit packages after 3 tries']
    assert len(syncs(env)) == 3 and calls(env, 'sleep') == ['15', '15']
    assert calls(env, 'python') == []


def test_uv_install_on_a_python_the_system_owns(tmp_path):
    root, env = setup(tmp_path, with_uv=False)
    result = install(root, env, PIP_ERROR=PEP668)
    assert result.returncode == 0, result.stderr
    assert calls(env, 'python3') == ['-m pip install --user uv==0.12.5',
                                     '-m pip install --user --break-system-packages uv==0.12.5']
    assert 'the system owns this Python (PEP 668)' in result.stdout
    assert len(syncs(env)) == 1   # the uv just installed builds the environment


def test_other_uv_install_failure_is_not_retried(tmp_path):
    root, env = setup(tmp_path, with_uv=False)
    result = install(root, env, PIP_ERROR='ERROR: No matching distribution found for uv==0.12.5')
    assert result.returncode == 1
    assert calls(env, 'python3') == ['-m pip install --user uv==0.12.5']
    assert 'No matching distribution found' in result.stderr and calls(env, 'uv') == []
