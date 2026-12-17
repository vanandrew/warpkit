"""Shared output handling for the MEDIC field-map scripts.

``wk-medic`` and ``wk-compute-fieldmap`` write the same three NIfTI files from
an output prefix (native-space field maps, displacement maps and
undistorted-space field maps) and return their absolute paths. This module
provides the result type and the writer they share.
"""

from __future__ import annotations

from dataclasses import dataclass
from os import PathLike
from pathlib import Path

import nibabel as nib


@dataclass(frozen=True, slots=True)
class MedicResult:
    """Absolute paths of the three NIfTI files written by the MEDIC field-map scripts.

    Parameters
    ----------
    fieldmap_native : pathlib.Path
        Path to the field maps in Hz in native (distorted) space
        (``<prefix>_fieldmaps_native.nii``).
    displacement_map : pathlib.Path
        Path to the displacement maps in mm in undistorted space
        (``<prefix>_displacementmaps.nii``).
    fieldmap : pathlib.Path
        Path to the field maps in Hz in undistorted space
        (``<prefix>_fieldmaps.nii``).

    Attributes
    ----------
    fieldmap_native : pathlib.Path
        Path to the native-space field maps (Hz).
    displacement_map : pathlib.Path
        Path to the undistorted-space displacement maps (mm).
    fieldmap : pathlib.Path
        Path to the undistorted-space field maps (Hz).
    """

    fieldmap_native: Path
    displacement_map: Path
    fieldmap: Path


def write_medic_outputs(
    out_prefix: PathLike[str] | str,
    fieldmap_native: nib.Nifti1Image,
    displacement_map: nib.Nifti1Image,
    fieldmap: nib.Nifti1Image,
) -> MedicResult:
    """Write the three MEDIC output images to disk under an output prefix.

    Writes ``<prefix>_fieldmaps_native.nii``, ``<prefix>_displacementmaps.nii``
    and ``<prefix>_fieldmaps.nii``, overwriting existing files, and prints
    progress messages to standard output.

    Parameters
    ----------
    out_prefix : os.PathLike[str] or str
        Output path prefix; the file suffixes above are appended to it
        directly. Relative prefixes are resolved against the current working
        directory.
    fieldmap_native : nibabel.Nifti1Image
        Field maps in Hz in native (distorted) space.
    displacement_map : nibabel.Nifti1Image
        Displacement maps in mm in undistorted space.
    fieldmap : nibabel.Nifti1Image
        Field maps in Hz in undistorted space.

    Returns
    -------
    MedicResult
        Absolute paths of the three written files.
    """
    out_prefix_str = str(out_prefix)
    print("Saving field maps and displacement maps to file...")
    fmap_native_path = Path(f"{out_prefix_str}_fieldmaps_native.nii").resolve()
    dmap_path = Path(f"{out_prefix_str}_displacementmaps.nii").resolve()
    fmap_path = Path(f"{out_prefix_str}_fieldmaps.nii").resolve()
    fieldmap_native.to_filename(str(fmap_native_path))
    displacement_map.to_filename(str(dmap_path))
    fieldmap.to_filename(str(fmap_path))
    print("Done.")
    return MedicResult(
        fieldmap_native=fmap_native_path,
        displacement_map=dmap_path,
        fieldmap=fmap_path,
    )
