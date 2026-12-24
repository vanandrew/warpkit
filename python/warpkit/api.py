"""Typed Python entry points for the eight warpkit command-line operations.

Every ``wk-*`` CLI tool is mirrored here as a typed Python function, so library
callers (for example nipype interfaces) can drive warpkit without shelling out
or building an ``argv`` list. Each function takes keyword-only arguments,
raises :class:`ValueError` on validation problems, writes its outputs to disk,
and returns a frozen dataclass holding the absolute paths of the written files.

Mapping from CLI tool to Python function and result type:

* ``wk-medic``              -> :func:`medic` -> :class:`MedicResult`
* ``wk-unwrap-phase``       -> :func:`unwrap_phase` -> :class:`UnwrapPhaseResult`
* ``wk-compute-fieldmap``   -> :func:`compute_fieldmap` -> :class:`ComputeFieldmapResult`
* ``wk-apply-warp``         -> :func:`apply_warp` -> :class:`ApplyWarpResult`
* ``wk-convert-warp``       -> :func:`convert_warp` -> :class:`ConvertWarpResult`
* ``wk-convert-affine``     -> :func:`convert_affine` -> :class:`ConvertAffineResult`
* ``wk-convert-fieldmap``   -> :func:`convert_fieldmap` -> :class:`ConvertFieldmapResult`
* ``wk-compute-jacobian``   -> :func:`compute_jacobian` -> :class:`ComputeJacobianResult`

Keyword arguments are named after the CLI flags with dashes replaced by
underscores (``--total-readout-time`` -> ``total_readout_time``), except:

* ``--TEs`` -> ``tes``
* ``--from`` and ``--to`` -> ``from_type`` and ``to_type``
* ``--step`` -> ``steps``
* ``--noiseframes`` -> ``noise_frames``
* ``--no-decompress`` -> ``decompress=False``
* the ``--debug`` options -> ``debug``, which takes a :class:`DebugOptions`
"""

from .debug import DebugOptions
from .scripts._transform_chain import TransformStep
from .scripts.apply_warp import ApplyWarpResult, apply_warp
from .scripts.compute_fieldmap import ComputeFieldmapResult, compute_fieldmap
from .scripts.compute_jacobian import ComputeJacobianResult, compute_jacobian
from .scripts.convert_affine import ConvertAffineResult, convert_affine
from .scripts.convert_fieldmap import ConvertFieldmapResult, convert_fieldmap
from .scripts.convert_warp import ConvertWarpResult, convert_warp
from .scripts.medic import MedicResult, medic
from .scripts.unwrap_phase import UnwrapPhaseResult, unwrap_phase

__all__ = [
    "ApplyWarpResult",
    "ComputeFieldmapResult",
    "ComputeJacobianResult",
    "ConvertAffineResult",
    "ConvertFieldmapResult",
    "ConvertWarpResult",
    "DebugOptions",
    "MedicResult",
    "TransformStep",
    "UnwrapPhaseResult",
    "apply_warp",
    "compute_fieldmap",
    "compute_jacobian",
    "convert_affine",
    "convert_fieldmap",
    "convert_warp",
    "medic",
    "unwrap_phase",
]
