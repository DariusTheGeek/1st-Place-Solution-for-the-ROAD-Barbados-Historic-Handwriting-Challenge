"""Bounded environment check: imports, versions, CUDA visibility. Downloads nothing.

    python install/check_env.py <stack> [module ...]
"""
import importlib
import json
import platform
import sys


def main():
    stack, modules = sys.argv[1], sys.argv[2:]
    report = dict(stack=stack, python=platform.python_version(), modules={})
    for name in modules:
        mod = importlib.import_module(name)
        report['modules'][name] = getattr(mod, '__version__', 'imported')
    if 'torch' in sys.modules:
        import torch
        report['cuda_build'] = torch.version.cuda
        report['cuda_available'] = torch.cuda.is_available()
        report['visible_gpus'] = torch.cuda.device_count()
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
