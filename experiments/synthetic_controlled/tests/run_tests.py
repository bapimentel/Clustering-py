"""Run the test files without pytest installed (pytest is not a project dependency).

Provides a minimal `pytest` shim (approx, raises, mark.parametrize) so that the test
files stay pytest-compatible. Usage: python -P experiments/synthetic_controlled/tests/run_tests.py
"""
import importlib.util
import math
import sys
import traceback
import types
from pathlib import Path

import numpy as np


class _Approx:
    def __init__(self, expected, rel=None, abs=None):
        self.e, self.rel, self.abs = expected, rel, abs

    def __eq__(self, other):
        rel = 1e-6 if self.rel is None and self.abs is None else (self.rel or 0.0)
        ab = 1e-12 if self.abs is None else self.abs
        return bool(np.all(np.abs(np.asarray(other, float) - np.asarray(self.e, float))
                           <= np.maximum(ab, rel * np.abs(np.asarray(self.e, float)))))

    def __ne__(self, other):
        return not self.__eq__(other)

    def __repr__(self):
        return f"approx({self.e})"


class _Raises:
    def __init__(self, exc):
        self.exc = exc

    def __enter__(self):
        return self

    def __exit__(self, et, ev, tb):
        if et is None:
            raise AssertionError(f"did not raise {self.exc}")
        return issubclass(et, self.exc)


def _parametrize(name, values):
    def deco(fn):
        fn._params = (name, values)
        return fn
    return deco


shim = types.ModuleType("pytest")
shim.approx = lambda e, rel=None, abs=None: _Approx(e, rel, abs)
shim.raises = _Raises
shim.mark = types.SimpleNamespace(parametrize=_parametrize)
sys.modules["pytest"] = shim


def main():
    here = Path(__file__).resolve().parent
    failed = passed = 0
    for f in sorted(here.glob("test_*.py")):
        spec = importlib.util.spec_from_file_location(f.stem, f)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        for name in sorted(n for n in dir(mod) if n.startswith("test_")):
            fn = getattr(mod, name)
            cases = [((), {})]
            if hasattr(fn, "_params"):
                pname, vals = fn._params
                cases = [((), {pname: v}) for v in vals]
            for args, kw in cases:
                label = f"{f.stem}::{name}{kw if kw else ''}"
                try:
                    fn(*args, **kw)
                    passed += 1
                    print("PASS", label)
                except Exception:  # noqa: BLE001
                    failed += 1
                    print("FAIL", label)
                    traceback.print_exc(limit=3)
    print(f"\n{passed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
