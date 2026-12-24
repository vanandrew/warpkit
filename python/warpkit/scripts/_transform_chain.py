"""Turn the transforms given to ``wk-apply-warp`` into displacement fields.

``--transform`` is one displacement map or field. ``--step``, repeated, is a chain
of maps, fields and affines from different tools, in the order the data went
through them. Either way ``wk-apply-warp`` needs one displacement field per input
frame, read when that frame is resampled, on any of several threads.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import numpy.typing as npt

from warpkit._dataobj import FrameReader, _check_gzip, _read_slice
from warpkit._warp_formats import _map_to_vectors
from warpkit.transforms import AFFINE_FORMATS, field_to_itk, read_affines, same_grid
from warpkit.utilities import (
    AXIS_MAP,
    WARP_ITK_FLIPS,
    compose_transforms,
    displacement_map_to_field,
)

from ._metadata import ensure_image, ensure_images

ImageSource = PathLike[str] | str | nib.Nifti1Image

# read_affines returns LPS matrices; the warp kernels work in RAS
_LPS_TO_RAS = np.diag([-1.0, -1.0, 1.0, 1.0])

STEP_KINDS = ("map", "field", "affine")


@dataclass(frozen=True, slots=True)
class TransformStep:
    """One transform in a chain given to :func:`warpkit.api.apply_warp`.

    Parameters
    ----------
    kind : str
        ``"map"`` for a 1-channel displacement map, ``"field"`` for a 3-channel
        displacement field or ``"affine"`` for affine matrices.
    source : PathLike[str] or str or nib.Nifti1Image, or a sequence of them
        The transform: files, or loaded images for a map or field. Several fields
        or affine files are one per input frame, as is a map or field series, an
        AFNI ``.aff12.1D`` file with several rows or an ``mcflirt -mats`` folder.
    format : str or None, optional
        Convention of a field (``"itk"``, ``"fsl"``, ``"ants"`` or ``"afni"``) or of
        an affine file (``"afni"``, ``"fsl"`` or ``"ants"``). Required for both.
        An FSL field must hold relative displacements in mm, not absolute ones or
        FNIRT coefficients; this is not checked.
    axis : str or None, optional
        Axis a displacement map is along, as ``phase_encoding_axis`` of
        ``apply_warp``. Required for a map.
    ref : PathLike[str] or str or nib.Nifti1Image or None, optional
        For an affine, the image whose space it leads to: the one that was
        registered to. Only its grid is used. Affines given one per frame (motion
        correction) default to the grid they start from. A single AFNI or FSL
        affine needs it.
    invert : bool, default False
        Apply an affine backwards. The file then describes a registration *from*
        ``ref`` *to* the space this step starts from.

    Raises
    ------
    ValueError
        If ``kind`` is unknown, or an option is missing or does not apply to it.
    """

    kind: str
    source: ImageSource | Sequence[ImageSource]
    format: str | None = None
    axis: str | None = None
    ref: ImageSource | None = None
    invert: bool = False

    def __post_init__(self) -> None:
        if self.kind not in STEP_KINDS:
            raise ValueError(
                f"a step must be one of {', '.join(STEP_KINDS)}; got {self.kind!r}"
            )
        if not self.sources:
            raise ValueError(f"{self.kind} step has no files")
        formats = {"field": tuple(WARP_ITK_FLIPS), "affine": AFFINE_FORMATS}
        if self.kind in formats:
            if self.format not in formats[self.kind]:
                raise ValueError(
                    f"{self.kind} step needs format= one of "
                    f"{', '.join(formats[self.kind])}; got {self.format!r}"
                )
        elif self.axis not in AXIS_MAP:
            raise ValueError(
                f"map step needs axis= one of {', '.join(AXIS_MAP)}; got {self.axis!r}"
            )
        unused = {
            "format": self.kind == "map" and self.format is not None,
            "axis": self.kind != "map" and self.axis is not None,
            "ref": self.kind != "affine" and self.ref is not None,
            "invert": self.kind != "affine" and self.invert,
        }
        for option, given in unused.items():
            if given:
                raise ValueError(f"{option}= does not apply to a {self.kind} step")

    @property
    def sources(self) -> list[ImageSource]:
        """``source`` as a list."""
        if isinstance(self.source, str | PathLike | nib.Nifti1Image):
            return [self.source]
        return list(self.source)

    @classmethod
    def parse(cls, words: Sequence[str]) -> TransformStep:
        """Make a step from the words after ``--step`` on the command line.

        Parameters
        ----------
        words : Sequence[str]
            The kind, then files and ``name=value`` options in any order.

        Raises
        ------
        ValueError
            If an option is unknown, repeated or has a bad value, or the step is
            not valid.
        """
        kind, *rest = words
        files: list[ImageSource] = []
        options: dict[str, str] = {}
        for word in rest:
            name, equals, value = word.partition("=")
            if equals and name in ("format", "axis", "ref", "invert"):
                if name in options:
                    raise ValueError(f"{name}= is given twice")
                options[name] = value
            elif equals and name.isidentifier() and not Path(word).exists():
                raise ValueError(
                    f"{word!r} is neither a file nor an option; the options are "
                    "format=, axis=, ref= and invert="
                )
            else:
                files.append(word)
        invert = options.get("invert", "false").lower()
        if invert not in ("true", "false"):
            raise ValueError(f"invert= must be true or false; got {invert!r}")
        return cls(
            kind=kind,
            source=files,
            format=options.get("format"),
            axis=options.get("axis"),
            ref=options.get("ref"),
            invert=invert == "true",
        )


@dataclass(frozen=True, slots=True)
class _Link:
    """A step of a chain, ready to use: its transform for each frame."""

    n_frames: int
    get: Callable[[int], npt.NDArray[np.floating[Any]] | nib.Nifti1Image]
    description: str


@dataclass(frozen=True, slots=True)
class _FieldLink(_Link):
    """A step whose transforms are displacement fields, not affines."""

    get: Callable[[int], nib.Nifti1Image]


class TransformChain:
    """The steps of a chain, checked against each other and the input image.

    Parameters
    ----------
    steps : Sequence[TransformStep]
        The steps in processing order, from the input image to the output.
    input_img : nib.Nifti1Image
        The image the chain is applied to.
    n_input : int
        Its number of frames. Every step has one transform, or this many.
    resources : contextlib.ExitStack or None, optional
        As in :func:`build_transform_getter`.

    Attributes
    ----------
    n_frames : int
        Number of different displacements: 1, or ``n_input``.
    grid : nib.Nifti1Image or None
        An image on the grid the last step leads to, or None if unknown.

    Raises
    ------
    ValueError
        If a step cannot be read, has the wrong number of frames, or needs a grid
        that no step before it says.
    """

    def __init__(
        self,
        steps: Sequence[TransformStep],
        input_img: nib.Nifti1Image,
        n_input: int,
        resources: ExitStack | None = None,
    ) -> None:
        if not steps:
            raise ValueError("no steps given")
        self._links: list[_Link] = []
        self.grid: nib.Nifti1Image | None = input_img
        for number, step in enumerate(steps, start=1):
            try:
                link, self.grid = _resolve(step, self.grid, resources)
                if link.n_frames not in (1, n_input):
                    raise ValueError(
                        f"has {link.n_frames} transforms but the input has {n_input} "
                        "frame(s); give one, or one per frame"
                    )
            except ValueError as error:
                raise ValueError(f"step {number} ({step.kind}): {error}") from error
            self._links.append(link)
        self.n_frames = max(link.n_frames for link in self._links)

    def describe(self) -> str:
        """The chain in processing order, one numbered line per step."""
        return "\n".join(
            f"    {number}. {link.description}, "
            + ("same for every frame" if link.n_frames == 1 else "one per frame")
            for number, link in enumerate(self._links, start=1)
        )

    def displacements(
        self, reference: nib.Nifti1Image
    ) -> Callable[[int], nib.Nifti1Image]:
        """Return a function giving each frame's total displacement field.

        Parameters
        ----------
        reference : nib.Nifti1Image
            Image that defines the output grid.

        Returns
        -------
        Callable[[int], nib.Nifti1Image]
            Takes a frame index and returns an ITK-format field for
            :func:`warpkit.utilities.resample_image`.
        """
        # points are followed from the output back to the input
        links = self._links[::-1]
        if len(links) == 1 and isinstance(links[0], _FieldLink):
            # nothing to combine: the same as giving it as --transform
            return links[0].get
        # Combine the steps on the output side that are the same for every frame
        # once. This loses nothing: the result is only used at output voxels.
        n_static = next(
            (i for i, link in enumerate(links) if link.n_frames > 1), len(links)
        )
        varying = links[n_static:]
        static: list[nib.Nifti1Image] = []
        if n_static:
            combined = compose_transforms(
                reference, [k.get(0) for k in links[:n_static]]
            )
            if not varying:
                return lambda _i: combined
            static = [combined]
        return lambda i: compose_transforms(
            reference,
            [*static, *(k.get(i if k.n_frames > 1 else 0) for k in varying)],
        )


def _resolve(
    step: TransformStep,
    moving: nib.Nifti1Image | None,
    resources: ExitStack | None,
) -> tuple[_Link, nib.Nifti1Image | None]:
    """Read a step that starts from the grid of ``moving``.

    Returns the step's transforms, and an image on the grid it leads to (None if
    that is unknown).
    """
    names = [str(s) if isinstance(s, str | PathLike) else "image" for s in step.sources]
    name = names[0] if len(names) == 1 else f"{names[0]} ... ({len(names)} files)"
    if step.kind == "affine":
        return _resolve_affine(step, moving, name)
    if moving is None and step.format in ("afni", "fsl"):
        raise ValueError(_unknown_grid(step))
    first = ensure_image(step.sources[0])
    for source, name_i in zip(step.sources[1:], names[1:], strict=True):
        # the next step starts from this step's grid, so there can be only one
        if not same_grid(ensure_image(source), first):
            raise ValueError(f"{name_i} is not on the same grid as {names[0]}")
    n_frames, _, get = build_transform_getter(
        step.sources,
        transform_type=step.kind,
        phase_encoding_axis=step.axis,
        in_format=step.format or "itk",
        # not used where it is unknown: checked above
        moving=first if moving is None else moving,
        resources=resources,
    )
    how = f"axis {step.axis}" if step.kind == "map" else step.format
    return _FieldLink(n_frames, get, f"{step.kind} {name} ({how})"), first


def _resolve_affine(
    step: TransformStep, moving: nib.Nifti1Image | None, name: str
) -> tuple[_Link, nib.Nifti1Image | None]:
    """:func:`_resolve` for affine files."""
    assert step.format is not None  # TransformStep requires it
    files: list[PathLike[str] | str] = []
    for source in step.sources:
        if isinstance(source, nib.Nifti1Image):
            raise ValueError("affines must be given as files")
        files.append(source)
    needs_grids = step.format in ("afni", "fsl")
    if needs_grids and moving is None:
        raise ValueError(_unknown_grid(step))
    ref = None if step.ref is None else ensure_image(step.ref)
    # without ref=, taken as motion correction: checked below
    leads_to = moving if ref is None else ref
    from_img, to_img = (leads_to, moving) if step.invert else (moving, leads_to)
    matrices = read_affines(
        files[0] if len(files) == 1 else files,
        step.format,
        moving=from_img,
        reference=to_img,
        invert=step.invert,
    )
    if ref is None and len(matrices) == 1:
        if needs_grids:
            raise ValueError(
                f"{step.format} affines depend on the image grids: add ref= with "
                "the image this one leads to"
            )
        leads_to = None
    matrices = _LPS_TO_RAS @ matrices @ _LPS_TO_RAS
    details = [step.format]
    if step.invert:
        details.append("inverted")
    if ref is not None:
        details.append(
            f"to {step.ref}" if isinstance(step.ref, str | PathLike) else "to image"
        )
    elif leads_to is not None:
        details.append("grid unchanged")
    return (
        _Link(
            len(matrices),
            lambda i: matrices[i],
            f"affine {name} ({', '.join(details)})",
        ),
        leads_to,
    )


def _unknown_grid(step: TransformStep) -> str:
    return (
        f"{step.format} transforms depend on the grid of the image they start from, "
        "which the step before does not say; add ref= to that step"
    )


def build_transform_getter(
    sources: Sequence[PathLike[str] | str | nib.Nifti1Image],
    transform_type: str,
    phase_encoding_axis: str | None,
    in_format: str,
    moving: nib.Nifti1Image,
    resources: ExitStack | None = None,
) -> tuple[int, str, Callable[[int], nib.Nifti1Image]]:
    """Validate the transforms and return a per-frame accessor for them.

    Parameters
    ----------
    sources : Sequence[PathLike[str] or str or nib.Nifti1Image]
        Transforms, as file paths or loaded images. More than one is a per-frame
        series of 4D ``(X, Y, Z, 3)`` displacement fields.
    transform_type : str
        ``"map"`` for a 1-channel displacement map or ``"field"`` for a
        3-channel displacement field.
    phase_encoding_axis : str or None
        Axis a displacement map is along (a key of
        :data:`warpkit.utilities.AXIS_MAP`). Required when
        ``transform_type`` is ``"map"``.
    in_format : str
        Convention of 3-channel fields: ``"itk"``, ``"fsl"``, ``"ants"`` or
        ``"afni"``.
    moving : nib.Nifti1Image
        Image the transform is applied to. FSL and AFNI fields depend on its grid
        as well as their own.
    resources : contextlib.ExitStack or None, optional
        Closes the files that the accessor reads from when it exits. By default they
        are closed once every frame is read.

    Returns
    -------
    n_frames : int
        Number of transform frames. 1 means a single transform to apply to
        every input frame.
    transform_type : str
        ``"map"`` or ``"field"``, describing the input transform.
    get_transform : Callable[[int], nib.Nifti1Image]
        Function that takes a 0-based frame index and returns that frame as an
        ITK-format displacement field ready for
        :func:`warpkit.utilities.resample_image`.

    Raises
    ------
    ValueError
        If several transform files are given with ``transform_type="map"`` or
        any of them is not 4D with 3 channels; if ``phase_encoding_axis`` is
        missing for a map; or if a map is not 3D/4D or a field is not
        ``(X, Y, Z, 3)`` or ``(X, Y, Z, T, 3)``.
    gzip.BadGzipFile
        If a gzipped transform is damaged or cut short. A map series is checked as
        its frames are read.
    """
    transforms = ensure_images(sources)
    # Single-frame transforms are converted to ITK once, up front. The frames of
    # a series are read and converted on each call, and not kept.
    if len(transforms) > 1:
        if transform_type != "field":
            raise ValueError(
                "displacement maps must be in a single file, 3D or 4D; only "
                f"3-channel fields can have one file per frame (got {len(transforms)} "
                "files)"
            )
        for t in transforms:
            # (X,Y,Z,1,3) is a single field in the ANTs and AFNI conventions
            if t.shape[3:] not in ((3,), (1, 3)):
                raise ValueError(
                    "when transform is a series, each file must be a 4D "
                    f"3-channel field (X,Y,Z,3); got shape {t.shape}"
                )

        for t in transforms:
            _check_gzip(t.dataobj)

        def get_series(i: int) -> nib.Nifti1Image:
            # Load the file again rather than reading through transforms[i],
            # which would keep hold of its data and, for a compressed file, of
            # a buffer of several MB.
            t = ensure_image(sources[i])
            frame_img = nib.Nifti1Image(np.asarray(t.dataobj), t.affine, t.header)
            return field_to_itk(frame_img, in_format, moving)

        return len(transforms), "field", get_series

    t = transforms[0]

    if transform_type == "map":
        if not phase_encoding_axis:
            raise ValueError(
                "phase_encoding_axis is required when the transform is a "
                "1-channel displacement map."
            )
        axis = phase_encoding_axis
        if t.shape[3:] in ((), (1,)):
            _check_gzip(t.dataobj)
        if t.ndim == 3:
            cached = displacement_map_to_field(t, axis=axis, format="itk", frame=0)
            return 1, "map", lambda _i: cached
        if t.ndim == 4:
            n = t.shape[-1]
            if n == 1:
                cached = displacement_map_to_field(t, axis=axis, format="itk", frame=0)
                return 1, "map", lambda _i: cached

            frames = FrameReader(t.dataobj)
            if resources is not None:
                resources.enter_context(frames)

            def get_map_frame(i: int) -> nib.Nifti1Image:
                # displacement_map_to_field without the work on the header
                data = frames.read(i)
                return nib.Nifti1Image(_map_to_vectors(data, t, axis, "itk"), t.affine)

            return n, "map", get_map_frame
        raise ValueError(
            f"displacement map must be 3D or 4D; got {t.ndim}D shape {t.shape}"
        )

    # field
    if t.ndim in (4, 5) and t.shape[-1] == 3:
        _check_gzip(t.dataobj)
    if t.ndim == 4 and t.shape[-1] == 3:
        cached = field_to_itk(t, in_format, moving)
        return 1, "field", lambda _i: cached
    if t.ndim == 5 and t.shape[-1] == 3:
        if t.shape[3] == 1:
            # ANTs / AFNI single-field convention (X,Y,Z,1,3)
            cached = field_to_itk(t, in_format, moving)
            return 1, "field", lambda _i: cached
        n = t.shape[3]

        def get_5d_frame(i: int) -> nib.Nifti1Image:
            frame_data = np.asarray(_read_slice(t.dataobj, (..., i, slice(None))))
            frame_img = nib.Nifti1Image(frame_data, t.affine, t.header)
            return field_to_itk(frame_img, in_format, moving)

        return n, "field", get_5d_frame
    raise ValueError(
        "displacement field must be 4D (X,Y,Z,3) or 5D (X,Y,Z,T,3); "
        f"got shape {t.shape}"
    )
