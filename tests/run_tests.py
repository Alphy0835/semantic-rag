#!/usr/bin/env python3
"""Zero-dependency test runner (works without pytest).

    python tests/run_tests.py        # from the skill root

Discovers test_*.py in this folder, runs every test_* function, prints a summary
and exits non-zero on any failure.
"""
from __future__ import annotations

import importlib
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, HERE)


def main() -> int:
    modules = sorted(f[:-3] for f in os.listdir(HERE)
                     if f.startswith("test_") and f.endswith(".py"))
    passed = failed = 0
    failures = []
    for modname in modules:
        mod = importlib.import_module(modname)
        for name in sorted(dir(mod)):
            if not name.startswith("test_"):
                continue
            fn = getattr(mod, name)
            if not callable(fn):
                continue
            try:
                fn()
                passed += 1
            except Exception as e:  # noqa: BLE001
                failed += 1
                failures.append(f"{modname}.{name}: {e}\n{traceback.format_exc()}")

    print(f"\n{'='*50}\nPASSED {passed} | FAILED {failed}")
    for f in failures:
        print("\nFAIL:", f)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
