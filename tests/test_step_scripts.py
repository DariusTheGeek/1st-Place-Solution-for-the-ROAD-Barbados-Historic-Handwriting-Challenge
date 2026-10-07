"""The shared step-script helpers (scripts/common.sh): GPU default, bounded-run folder, stop requests."""
import json
import os
import signal
import subprocess
import time

import pytest

from common import paths

COMMON = paths.ROOT / 'scripts' / 'common.sh'


def _shell(script, env=None):
    full = dict(os.environ, **(env or {}))
    return subprocess.run(['bash', '-c', script], env=full, capture_output=True, text=True, cwd=paths.ROOT)


def _fake_nvidia_smi(folder, listing):
    tool = folder / 'nvidia-smi'
    tool.write_text(f'#!/usr/bin/env bash\nprintf "%s" "{listing}"\n')
    tool.chmod(0o755)
    return f'{folder}:{os.environ["PATH"]}'


@pytest.mark.parametrize('given,preset,listing,expected', [
    ('--gpus 2', '', 'GPU 0: card\\n', '2'),        # an explicit choice wins
    ('', '1', 'GPU 0: card\\n', '1'),               # else the caller's CUDA_VISIBLE_DEVICES
    ('', '', 'GPU 0: card\\n', '0'),                # else GPU 0 when a GPU is present
    ('', '', '', ''),                               # else CPU
])
def test_gpu_default(tmp_path, given, preset, listing, expected):
    env = {'PATH': _fake_nvidia_smi(tmp_path, listing)}
    script = f'{"export CUDA_VISIBLE_DEVICES=" + preset + ";" if preset else "unset CUDA_VISIBLE_DEVICES;"} ' \
             f'source {COMMON}; parse_args --release unit {given}; echo "[$CUDA_VISIBLE_DEVICES]"'
    result = _shell(script, env)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().splitlines()[-1] == f'[{expected}]'


def test_bounded_runs_get_their_own_folder():
    result = _shell(f'unset ROAD_RUN_DIR; source {COMMON}; parse_args --release unit --limit 7; echo "$ROAD_RUN_DIR"')
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().endswith('outputs/runs/unit-limit7')
    kept = _shell(f'source {COMMON}; parse_args --release unit --limit 7; echo "$ROAD_RUN_DIR"', {'ROAD_RUN_DIR': '/x'})
    assert kept.stdout.strip() == '/x'


def test_stop_request_reaches_the_step(tmp_path):
    """SIGTERM sent to the step script stops the Python step through its log, which records the interruption."""
    if not (paths.ROOT / '.venvs' / 'core' / 'bin' / 'python').exists():
        pytest.skip('core environment not installed')
    module = tmp_path / 'sleepy_step.py'
    module.write_text(
        'import time\n'
        'from common.progress import StepLog\n'
        "with StepLog('unit', 'sleepy', packages=()) as log:\n"
        "    print('ready', flush=True)\n"
        '    time.sleep(60)\n')
    run_dir = tmp_path / 'run'
    script = (f'source {COMMON}; parse_args --release unit; export PYTHONPATH="{tmp_path}:$PYTHONPATH"; '
              'run_logged sleepy core sleepy_step')
    child = subprocess.Popen(['bash', '-c', script], env=dict(os.environ, ROAD_RUN_DIR=str(run_dir)),
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=paths.ROOT)
    started = time.monotonic()
    for line in child.stdout:
        if line.strip() == 'ready':
            break
        assert time.monotonic() - started < 60, 'the step never started'
    child.send_signal(signal.SIGTERM)
    rest = child.communicate(timeout=60)[0]
    assert child.returncode == 143, rest
    run = json.loads((run_dir / 'logs' / 'sleepy' / 'run.json').read_text())
    assert run['status'] == 'interrupted' and run['exit_reason'].startswith('Interrupted')


def test_ctrl_c_stops_a_trainer_cleanly(tmp_path):
    """Ctrl-C reaches the whole foreground process group. The trainer must still get one SIGTERM, keep its log
    writer while it saves, and exit with 75; its run.json says interrupted."""
    if not (paths.ROOT / '.venvs' / 'core' / 'bin' / 'python').exists():
        pytest.skip('core environment not installed')
    module = tmp_path / 'fake_trainer.py'
    module.write_text(
        'import signal, sys, time\n'
        'from common.progress import StepLog\n'
        'stop = []\n'
        "with StepLog('unit', 'fake_train', packages=()) as log:\n"
        '    signal.signal(signal.SIGTERM, lambda *a: stop.append(1))\n'
        "    print('ready', flush=True)\n"
        '    while not stop:\n'
        '        time.sleep(0.05)\n'
        "    print('stop requested; writing a checkpoint', flush=True)\n"
        '    time.sleep(0.5)\n'
        "    print('checkpoint written', flush=True)\n"
        '    raise SystemExit(75)\n')
    run_dir = tmp_path / 'run'
    script = (f'source {COMMON}; parse_args --release unit; export PYTHONPATH="{tmp_path}:$PYTHONPATH"; '
              'run_logged fake_train core fake_trainer')
    child = subprocess.Popen(['bash', '-c', script], env=dict(os.environ, ROAD_RUN_DIR=str(run_dir)),
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=paths.ROOT,
                             start_new_session=True)
    started = time.monotonic()
    for line in child.stdout:
        if line.strip() == 'ready':
            break
        assert time.monotonic() - started < 60, 'the step never started'
    os.killpg(child.pid, signal.SIGINT)                 # what the terminal does on Ctrl-C
    rest = child.communicate(timeout=60)[0]
    assert child.returncode == 75, rest
    log = next((run_dir / 'logs' / 'fake_train').glob('attempt-*.log')).read_text()
    assert 'checkpoint written' in log, log
    run = json.loads((run_dir / 'logs' / 'fake_train' / 'run.json').read_text())
    assert run['status'] == 'interrupted', run


def test_explicitly_empty_cuda_devices_means_cpu(tmp_path):
    env = {'PATH': _fake_nvidia_smi(tmp_path, 'GPU 0: card\\nGPU 1: card\\n'), 'CUDA_VISIBLE_DEVICES': ''}
    result = _shell(f'source {COMMON}; parse_args --release unit; echo "[$CUDA_VISIBLE_DEVICES]"', env)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1] == '[]', result.stdout + result.stderr


def test_limit_must_be_positive():
    result = _shell(f'source {COMMON}; parse_args --release unit --limit 0')
    assert result.returncode == 2 and 'positive' in result.stderr


def test_stop_reaches_the_steps_child_processes(tmp_path):
    """A step that spreads work over child processes (one per GPU): a stop request reaches every one."""
    if not (paths.ROOT / '.venvs' / 'core' / 'bin' / 'python').exists():
        pytest.skip('core environment not installed')
    marker = tmp_path / 'child-stopped'
    module = tmp_path / 'spreading_step.py'
    module.write_text(
        'import signal, subprocess, sys, time\n'
        f'child = subprocess.Popen([sys.executable, "-c", "import signal, time, pathlib\\n'
        f'signal.signal(signal.SIGTERM, lambda *a: (pathlib.Path({str(marker)!r}).write_text(\'x\'), exit(0)))\\n'
        'while True: time.sleep(0.05)"])\n'
        "print('ready', flush=True)\n"
        'try:\n'
        '    child.wait()\n'
        'finally:\n'
        '    child.wait(timeout=20)\n')
    script = (f'source {COMMON}; parse_args --release unit; export PYTHONPATH="{tmp_path}:$PYTHONPATH"; '
              'run_logged spreading core spreading_step')
    child = subprocess.Popen(['bash', '-c', script], env=dict(os.environ, ROAD_RUN_DIR=str(tmp_path / 'run')),
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=paths.ROOT)
    started = time.monotonic()
    for line in child.stdout:
        if line.strip() == 'ready':
            break
        assert time.monotonic() - started < 60, 'the step never started'
    time.sleep(0.3)
    child.send_signal(signal.SIGTERM)
    child.communicate(timeout=60)
    assert marker.exists(), 'the child process never received the stop request'
