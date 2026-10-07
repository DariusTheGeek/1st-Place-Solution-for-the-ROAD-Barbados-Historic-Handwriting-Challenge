"""Durable run telemetry: run.json, progress.jsonl, heartbeat.json and plain progress lines.

scripts/common.sh creates outputs/runs/<release>/logs/<step>/attempt-NNN.log and exports
STEP_LOG_DIR and STEP_ATTEMPT; the log captures stdout and stderr from process start.
"""
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import signal
import socket
import subprocess
import sys
import threading
import time

from common import paths
from common.io import write_json


def now():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def git_commit():
    try:
        out = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=paths.ROOT, capture_output=True, text=True, timeout=10)
        dirty = subprocess.run(['git', 'status', '--porcelain', '--untracked-files=no'], cwd=paths.ROOT,
                               capture_output=True, text=True, timeout=10).stdout.strip()
        return dict(commit=out.stdout.strip() or 'n/r: no commit', tracked_changes=bool(dirty))
    except (OSError, subprocess.SubprocessError):
        return dict(commit='n/r: git unavailable', tracked_changes=None)


def package_versions(names):
    out = {}
    for name in names:
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = 'n/r: not installed'
    return out


class StepLog:
    """One step attempt. Use as a context manager; a failure is written to run.json before re-raising."""

    def __init__(self, release, step, packages=(), extra=None):
        default = paths.run_dir(release) / 'logs' / step
        self.dir = Path(os.environ.get('STEP_LOG_DIR') or default)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.attempt = int(os.environ.get('STEP_ATTEMPT') or 0)
        self.start = time.monotonic()
        self.total = None
        self.current = 0
        self.phase = 'start'
        self.failures = 0
        self.peak_gpu_memory = 'n/r: CPU step'
        self.run = dict(step=step, release=release, attempt=self.attempt, argv=sys.argv, start=now(),
                        end=None, status='running', exit_reason=None, host=socket.gethostname(),
                        pid=os.getpid(), python=platform.python_version(),
                        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES', 'n/r: unset'),
                        packages=package_versions(packages), repository=git_commit(),
                        outputs={}, metrics={}, **(extra or {}))
        self._write_run()
        self._last_print = 0.0

    def _write_run(self):
        # One record per attempt (never overwritten by a later attempt) plus run.json for the latest.
        write_json(self.dir / f'run-{self.attempt:03d}.json', self.run)
        write_json(self.dir / 'run.json', self.run)

    def begin(self, phase, total):
        self.phase, self.total, self.current = phase, total, 0
        self._phase_start = time.monotonic()
        self.event(force=True)

    def advance(self, n=1):
        self.current += n
        self.event()

    def event(self, force=False):
        elapsed = time.monotonic() - self.start
        phase_elapsed = time.monotonic() - getattr(self, '_phase_start', self.start)
        rate = self.current / phase_elapsed if self.current and phase_elapsed > 0 else 0.0
        total = self.total or 0
        done = total and self.current >= total
        if not force and not done and time.monotonic() - self._last_print < 10:
            return
        self._last_print = time.monotonic()
        eta = (total - self.current) / rate if rate and total else 'unknown'
        e = dict(at=now(), step=self.run['step'], phase=self.phase, current=self.current, total=total,
                 percent=round(100 * self.current / total, 2) if total else 0.0, elapsed_s=round(elapsed, 1),
                 rate_per_s=round(rate, 3), eta_s=round(eta, 1) if isinstance(eta, float) else eta,
                 failures=self.failures, peak_gpu_memory=self.peak_gpu_memory)
        with open(self.dir / 'progress.jsonl', 'a', encoding='utf-8') as f:
            f.write(json.dumps(e) + '\n')
        write_json(self.dir / 'heartbeat.json', e)
        eta_text = f"{e['eta_s']}s" if e['eta_s'] != 'unknown' else 'unknown'
        print(f"[{e['percent']:5.1f}%] {e['step']} {e['phase']} {self.current}/{total} "
              f"elapsed {e['elapsed_s']}s rate {e['rate_per_s']}/s ETA {eta_text}", flush=True)

    def output(self, path, digest):
        self.run['outputs'][os.path.relpath(Path(path).resolve(), paths.ROOT)] = digest
        self._write_run()

    def metric(self, **values):
        self.run['metrics'].update(values)
        self._write_run()

    def __enter__(self):
        # A step without its own SIGTERM handler stops through an exception, so that this log records the
        # interruption (status "interrupted", exit code 143) instead of the process vanishing.
        self._previous_sigterm = None
        if threading.current_thread() is threading.main_thread() and \
                signal.getsignal(signal.SIGTERM) is signal.SIG_DFL:
            self._previous_sigterm = signal.signal(signal.SIGTERM, _raise_interrupted)
        return self

    def __exit__(self, kind, value, tb):
        self.run['end'] = now()
        self.run['elapsed_s'] = round(time.monotonic() - self.start, 1)
        is_exit = kind is not None and issubclass(kind, SystemExit)
        code = getattr(value, 'code', None) if is_exit else None
        if kind is None or (is_exit and code in (0, None)):
            self.run['status'], self.run['exit_reason'] = 'completed', 'ok'
        elif issubclass(kind, KeyboardInterrupt) or (is_exit and code in (INTERRUPTED_EXIT, 130, 143)):
            self.run['status'], self.run['exit_reason'] = 'interrupted', f'{kind.__name__}: {value}'
        else:
            self.run['status'], self.run['exit_reason'] = 'failed', f'{kind.__name__}: {value}'
        self._write_run()
        if self._previous_sigterm is not None:
            signal.signal(signal.SIGTERM, self._previous_sigterm)
        return False


INTERRUPTED_EXIT = 75   # trainers: stopped on request after writing a checkpoint; continue with --resume


class Interrupted(SystemExit):
    """SIGTERM received by a step that has no handler of its own (exit code 143)."""


def _raise_interrupted(signum, frame):
    raise Interrupted(128 + signum)
