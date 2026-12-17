"""Neuroimaging transforms and Multi-Echo DIstortion Correction (MEDIC).

The top-level package exposes the package version as ``__version__`` and
re-exports the compiled ``warpkit._core`` extension functions (ROMEO phase
unwrapping, displacement-map inversion, resampling, Jacobian determinant,
Hausdorff distance, binary morphology on 3D masks, and MEDIC's per-frame
field-map fit and temporal-consistency correction). The main entry points are
:func:`warpkit.distortion.medic`, the helpers in :mod:`warpkit.utilities`, and
the typed CLI-mirroring functions in :mod:`warpkit.api`.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("warpkit")
except PackageNotFoundError:
    __version__ = "0.0.0+unknown"

from ._core import *  # noqa: F403  # pyright: ignore[reportMissingModuleSource]
