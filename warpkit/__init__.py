"""Neuroimaging transforms and Multi-Echo DIstortion Correction (MEDIC).

The top-level package exposes the package version as ``__version__`` and
re-exports the compiled ``warpkit_cpp`` extension functions (ROMEO phase
unwrapping, displacement-map inversion, resampling, Jacobian determinant and
Hausdorff distance). The main entry points are
:func:`warpkit.distortion.medic`, the helpers in :mod:`warpkit.utilities`, and
the typed CLI-mirroring functions in :mod:`warpkit.api`.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("warpkit")
except PackageNotFoundError:
    __version__ = "0.0.0+unknown"

from .warpkit_cpp import *  # noqa: F403  # pyright: ignore[reportMissingModuleSource]
