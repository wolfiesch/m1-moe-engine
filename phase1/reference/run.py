#!/usr/bin/env python3
"""Entry point that works from a flattened worker tree (no parent package): `python reference/run.py --source ...`.

The reference modules use relative imports, so this file registers the directory it sits in as the package `m1ref`
before importing the CLI.
"""
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load_package():
    spec = importlib.util.spec_from_file_location('m1ref', HERE / '__init__.py', submodule_search_locations=[str(HERE)])
    mod = importlib.util.module_from_spec(spec)
    sys.modules['m1ref'] = mod
    spec.loader.exec_module(mod)


if __name__ == '__main__':
    _load_package()
    from m1ref.cli import main
    sys.exit(main())
