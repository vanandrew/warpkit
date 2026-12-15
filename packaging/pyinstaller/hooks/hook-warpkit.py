import importlib.util

# PyInstaller's static analysis usually picks up `_core.cpython-*.so` via the
# import graph (`from ._core import *` in warpkit/__init__.py), but only when
# the resolved warpkit package directory has the .so right next to
# __init__.py, which holds for a wheel install (site-packages/warpkit/) and
# for an editable install (setuptools-rust builds the .so into
# python/warpkit/). Resolve the .so explicitly via importlib.util so the hook
# works regardless of install layout.
binaries = []
spec = importlib.util.find_spec("warpkit._core")
if spec is not None and spec.origin:
    binaries.append((spec.origin, "warpkit"))

hiddenimports = ["warpkit._core"]
