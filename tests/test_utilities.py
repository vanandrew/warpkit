import itertools
import logging
import subprocess
import sys

import nibabel as nib
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.ndimage import (
    binary_fill_holes,
    generate_binary_structure,
    map_coordinates,
)

from warpkit import _core as wk
from warpkit._masks import _otsu_threshold
from warpkit._warp_formats import _reorient, _split_affine
from warpkit.transforms import write_affines
from warpkit.utilities import (
    AXIS_MAP,
    WARP_ITK_FLIPS,
    compute_hausdorff_distance,
    compute_jacobian_determinant,
    convert_warp,
    create_brain_mask,
    displacement_field_to_map,
    displacement_map_to_field,
    displacement_maps_to_field_maps,
    field_maps_to_displacement_maps,
    fill_holes,
    get_largest_connected_component,
    get_ras_orient_transform,
    get_x_orient_transform,
    invert_displacement_field,
    invert_displacement_maps,
    reconstruct_displacement_and_field_maps,
    rescale_phase,
    setup_logging,
)

# ---------------------------------------------------------------------------
# rescale_phase
# ---------------------------------------------------------------------------


def test_rescale_phase_default_range():
    # default min=-4096, max=4096 maps midpoint (0) to 0 rad, edges to ±π.
    assert rescale_phase(np.array([0.0])) == pytest.approx(0.0, abs=1e-6)
    assert rescale_phase(np.array([-4096.0])) == pytest.approx(-np.pi)
    assert rescale_phase(np.array([4096.0])) == pytest.approx(np.pi)


def test_rescale_phase_wide_int16_range_does_not_overflow():
    """int16 phase spanning more than 32767 must be rescaled in float, not in
    the input dtype (where data - min and max - min overflow)."""
    data = np.array([-32000, -16000, 0, 16000, 32000], dtype=np.int16)
    low, high = float(data.min()), float(data.max())
    out = rescale_phase(data, min=low, max=high)
    assert_allclose(out, [-np.pi, -np.pi / 2, 0.0, np.pi / 2, np.pi], atol=1e-12)


def test_rescale_phase_rejects_empty_range():
    with pytest.raises(ValueError, match="phase range is empty"):
        rescale_phase(np.zeros(3), min=5, max=5)


# ---------------------------------------------------------------------------
# masking helpers
# ---------------------------------------------------------------------------


def test_get_largest_connected_component():
    # two blobs: one big (8 voxels), one small (1 voxel). Largest wins.
    mask = np.zeros((6, 6, 6), dtype=bool)
    mask[1:3, 1:3, 1:3] = True  # 2x2x2 = 8 voxels
    mask[5, 5, 5] = True  # isolated singleton
    out = get_largest_connected_component(mask)
    assert out.sum() == 8
    assert not out[5, 5, 5]
    assert out[1, 1, 1]


def test_get_largest_connected_component_empty_mask():
    out = get_largest_connected_component(np.zeros((4, 4, 4), dtype=bool))
    assert out.shape == (4, 4, 4)
    assert not out.any()


@pytest.mark.parametrize("speck", [False, True])
def test_create_brain_mask_falls_back_to_all_true(speck):
    """When nothing survives thresholding and erosion, the documented all-True
    fallback is returned instead of raising."""
    mag = np.zeros((12, 12, 12), dtype=np.float32)
    if speck:
        mag[5:7, 5:7, 5:7] = 1.0  # eroded away entirely
    mask = create_brain_mask(mag)
    assert mask.dtype == np.bool_
    assert mask.all()


def test_create_brain_mask_basic():
    # construct a synthetic gaussian-ish "brain" centered in volume.
    rng = np.random.default_rng(0)
    shape = (16, 16, 16)
    coords = np.indices(shape).astype(np.float32)
    center = np.array([7.5, 7.5, 7.5])
    r2 = sum((coords[i] - center[i]) ** 2 for i in range(3))
    mag = np.exp(-r2 / 30.0).astype(np.float32) + rng.normal(0, 0.01, shape).astype(
        np.float32
    )
    mask = create_brain_mask(mag)
    # mask must be bool, non-empty, and concentrated around the center.
    assert mask.dtype == np.bool_
    assert mask.any()
    assert mask[7, 7, 7]
    # outermost corner should not be in mask
    assert not mask[0, 0, 0]


# ---------------------------------------------------------------------------
# orientation transforms
# ---------------------------------------------------------------------------


def _ras_image(shape=(4, 4, 4)) -> nib.Nifti1Image:
    return nib.Nifti1Image(np.zeros(shape, dtype=np.float32), np.eye(4))


def test_get_ras_orient_transform_identity_on_ras_image():
    img = _ras_image()
    to_canonical, from_canonical = get_ras_orient_transform(img)
    # nibabel's ornt_transform returns ndarray at runtime even though our
    # signature says Sequence[Sequence[int]].
    to_arr = np.asarray(to_canonical)
    from_arr = np.asarray(from_canonical)
    expected = np.array([[0, 1], [1, 1], [2, 1]])
    assert_allclose(to_arr, expected)
    assert_allclose(from_arr, expected)


def test_get_x_orient_transform_roundtrip_lps():
    # LPS is RAS with x and y axes flipped. Round trip should land back.
    affine = np.diag([-1.0, -1.0, 1.0, 1.0])
    img = nib.Nifti1Image(np.zeros((3, 3, 3), dtype=np.float32), affine)
    to_canonical, from_canonical = get_x_orient_transform(img, "RAS")
    reoriented = _reorient(_reorient(img, to_canonical), from_canonical)
    # nibabel types affine as Optional[ndarray]; we know both inputs are real.
    assert reoriented.affine is not None and img.affine is not None
    assert_allclose(reoriented.affine, img.affine)
    assert reoriented.shape == img.shape


# ---------------------------------------------------------------------------
# logging
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("verbose", [False, True])
def test_setup_logging_with_file(tmp_path, clean_logging, verbose):
    with clean_logging():
        log_file = tmp_path / "subdir" / "warpkit.log"
        setup_logging(str(log_file), verbose=verbose)
        logging.getLogger("warpkit.unwrap").info("about the run")
        logging.getLogger("warpkit.unwrap").debug("about a frame")
        logging.getLogger("other").debug("from another library")
        text = log_file.read_text()
        assert "INFO: about the run" in text
        assert ("DEBUG: about a frame" in text) == verbose
        assert "another library" not in text


def test_setup_logging_leaves_existing_handlers_alone(clean_logging):
    with clean_logging():
        handler = logging.NullHandler()
        logging.getLogger().addHandler(handler)
        setup_logging(verbose=True)
        assert logging.getLogger().handlers == [handler]
        assert logging.getLogger("warpkit").level == logging.NOTSET


# ---------------------------------------------------------------------------
# field map / displacement map round trips
# ---------------------------------------------------------------------------


def _synthetic_4d_image(shape=(4, 4, 4, 2), seed=42, scale=5.0):
    rng = np.random.default_rng(seed)
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    affine[:3, 3] = [-3.0, -3.0, -3.0]
    data = (rng.standard_normal(shape) * scale).astype(np.float32)
    return nib.Nifti1Image(data, affine)


@pytest.mark.parametrize("pe_dir", ["i", "j", "k", "i-", "j-", "k-"])
def test_field_displacement_round_trip(pe_dir):
    """fmap → dmap → fmap recovers the original (no flip_sign)."""
    fmap = _synthetic_4d_image()
    total_readout_time = 0.05
    dmap = field_maps_to_displacement_maps(fmap, total_readout_time, pe_dir)
    fmap2 = displacement_maps_to_field_maps(dmap, total_readout_time, pe_dir)
    assert_allclose(fmap2.get_fdata(), fmap.get_fdata(), rtol=1e-4)


def test_displacement_maps_to_field_maps_flip_sign():
    fmap = _synthetic_4d_image()
    dmap = field_maps_to_displacement_maps(fmap, 0.05, "j")
    fmap_flipped = displacement_maps_to_field_maps(dmap, 0.05, "j", flip_sign=True)
    assert_allclose(fmap_flipped.get_fdata(), -fmap.get_fdata(), rtol=1e-4)


def test_displacement_map_to_field_inserts_along_axis():
    """A scalar displacement map at axis="y" must end up entirely in the y
    component of the resulting 3-vector field, negated by the NIfTI-RAS ->
    ITK-LPS y flip that displacement_map_to_field applies at the field boundary."""
    rng = np.random.default_rng(0)
    affine = np.eye(4)
    data = rng.standard_normal((4, 4, 4, 2)).astype(np.float32)
    dmap = nib.Nifti1Image(data, affine)
    field = displacement_map_to_field(dmap, axis="y", format="itk", frame=0)
    field_data = field.get_fdata().squeeze()
    # y (RAS axis 1) picks up the RAS->LPS flip → negated source frame; x and z
    # are zero.
    assert_allclose(field_data[..., AXIS_MAP["y"]], -data[..., 0])
    assert_allclose(field_data[..., AXIS_MAP["x"]], 0.0)
    assert_allclose(field_data[..., AXIS_MAP["z"]], 0.0)


# ---------------------------------------------------------------------------
# displacement field / map inversion (exercises the Rust path)
# ---------------------------------------------------------------------------


def _zero_3vec_field(shape=(8, 8, 8)) -> nib.Nifti1Image:
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    return nib.Nifti1Image(np.zeros((*shape, 3), dtype=np.float32), affine)


@pytest.mark.parametrize("ignore_rotation", [False, True])
def test_invert_displacement_field_zero(ignore_rotation):
    """Inverting a zero field gives back zero (within numerical noise) and
    preserves the 3-channel last axis. Covers both the physical-space and the
    ignore_rotation (voxel-grid frame) inversion paths."""
    field = _zero_3vec_field()
    inverted = invert_displacement_field(field, ignore_rotation=ignore_rotation)
    assert inverted.shape == field.shape
    assert_allclose(inverted.get_fdata(), 0.0, atol=1e-5)


@pytest.mark.parametrize("ignore_rotation", [False, True])
def test_invert_displacement_maps_zero(ignore_rotation):
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    dmap = nib.Nifti1Image(np.zeros((6, 6, 6, 2), dtype=np.float32), affine)
    inverted = invert_displacement_maps(dmap, axis="y", ignore_rotation=ignore_rotation)
    assert inverted.shape == dmap.shape
    assert_allclose(inverted.get_fdata(), 0.0, atol=1e-5)


def test_invert_displacement_maps_rejects_3d():
    """A 3D map gets a clear error instead of failing inside the binding."""
    dmap = nib.Nifti1Image(np.zeros((6, 6, 6), dtype=np.float32), np.eye(4))
    with pytest.raises(ValueError, match="must be 4D"):
        invert_displacement_maps(dmap, axis="y")


def test_invert_displacement_maps_parallel_matches_serial():
    """Inverting frames on several threads gives exactly the serial result."""
    rng = np.random.default_rng(0)
    data = rng.normal(0.0, 1.5, (10, 12, 8, 6)).astype(np.float32)
    dmap = nib.Nifti1Image(data, np.diag([2.0, 2.0, 2.0, 1.0]))
    serial = invert_displacement_maps(dmap, axis="y", ignore_rotation=True)
    parallel = invert_displacement_maps(dmap, axis="y", ignore_rotation=True, n_cpus=4)
    np.testing.assert_array_equal(
        np.asarray(parallel.dataobj), np.asarray(serial.dataobj)
    )
    assert np.any(np.asarray(serial.dataobj) != 0)


def _misaligned(values: np.ndarray) -> np.ndarray:
    """A Fortran-ordered copy of `values` whose data is deliberately misaligned."""
    buf = bytearray(values.nbytes + 1)
    out = np.frombuffer(buf, dtype=values.dtype, offset=1).reshape(
        values.shape, order="F"
    )
    out[...] = values
    assert not out.flags.aligned and out.flags.f_contiguous
    return out


def test_kernels_accept_misaligned_arrays():
    """Misaligned but Fortran-contiguous input is copied, not rejected, and
    gives the same result as an aligned array."""
    from warpkit import invert_displacement_map, romeo_unwrap3d

    rng = np.random.default_rng(2)
    geometry = (np.zeros(3), np.eye(3), np.ones(3))
    dmap = np.asfortranarray(rng.normal(0.0, 0.1, (6, 5, 4)))
    np.testing.assert_array_equal(
        invert_displacement_map(_misaligned(dmap), *geometry, axis=1),
        invert_displacement_map(dmap, *geometry, axis=1),
    )

    phase = np.asfortranarray(rng.uniform(-np.pi, np.pi, (6, 5, 4)).astype(np.float32))
    mag = np.asfortranarray(rng.uniform(0.5, 1.0, (6, 5, 4)).astype(np.float32))
    mask = np.ones((6, 5, 4), dtype=bool)
    np.testing.assert_array_equal(
        romeo_unwrap3d(_misaligned(phase), "romeo", _misaligned(mag), mask),
        romeo_unwrap3d(phase, "romeo", mag, mask),
    )


_TILT = np.array([[0.8, -0.6, 0.0], [0.6, 0.8, 0.0], [0.0, 0.0, 1.0]])


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize(
    "direction",
    [
        np.eye(3),
        np.diag([-1.0, -1.0, 1.0]),
        np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        _TILT,
    ],
    ids=["identity", "flipped", "permuted", "tilted"],
)
@pytest.mark.parametrize("shape", [(13, 11, 9), (9, 12, 3), (7, 1, 8), (2, 8, 9)])
@pytest.mark.parametrize("kind", ["noise", "smooth"])
def test_map_inversion_matches_field_inversion(axis, direction, shape, kind):
    """A displacement map is inverted as the field with that one component is,
    also where points leave the grid.

    Noise folds over itself, so it has no inverse and rounding errors grow with
    every step: it is compared after a few. The smooth map converges."""
    from warpkit import invert_displacement_field, invert_displacement_map

    rng = np.random.default_rng(3)
    geometry = (np.array([3.0, -7.0, 11.0]), direction, np.array([2.0, 1.5, 3.0]))
    if kind == "noise":
        dmap = rng.normal(0.0, 6.0, shape)
        dmap[:, :, : shape[2] // 3] = 0.0
        steps = (0, 1, 2)
    else:
        i, j, k = np.indices(shape)
        dmap = 4.0 + np.sin(0.4 * i) * np.cos(0.3 * j) * np.cos(0.35 * k)
        steps = (5, 50)
    field = np.zeros((*shape, 3))
    field[..., axis] = dmap
    for iterations in steps:
        inverse = invert_displacement_map(
            dmap, *geometry, axis=axis, iterations=iterations
        )
        expected = invert_displacement_field(field, *geometry, iterations=iterations)
        np.testing.assert_allclose(inverse, expected[..., axis], rtol=0, atol=1e-10)
        if iterations and min(shape) > 2:
            assert np.abs(inverse).max() > 1.0


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize(
    ("spacing", "origin"),
    [
        ((1.0, 1.0, 1.0), (0.0, 0.0, 0.0)),
        ((1.0, 0.6, 1.0), (0.0, 0.0, 0.0)),
        ((2.8, 2.4, 1.8), (-96.17, -105.53, -98.11)),
    ],
)
def test_map_inversion_matches_field_inversion_at_its_limits(axis, spacing, origin):
    """Constant maps can put points exactly at the edge of the grid, or an error
    exactly at a tolerance. Rounding must not send the two inversions different
    ways there."""
    from warpkit import invert_displacement_field, invert_displacement_map

    geometry = (np.array(origin), np.eye(3), np.array(spacing))
    shape = (9, 9, 9)
    # in voxels: the tolerances, simple fractions, and 8/3, whose first step
    # moves the points by exactly two
    shifts = [0.001, 0.1, 8 / 3, *(n / d for n in range(1, 9) for d in (1, 2, 3, 4))]
    for shift in [*shifts, *(-s for s in shifts)]:
        dmap = np.full(shape, shift * spacing[axis])
        field = np.zeros((*shape, 3))
        field[..., axis] = dmap
        inverse = invert_displacement_map(dmap, *geometry, axis=axis)
        expected = invert_displacement_field(field, *geometry)[..., axis]
        np.testing.assert_allclose(
            inverse, expected, rtol=0, atol=1e-10, err_msg=f"{shift} voxels"
        )


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize(
    "spacing", [(1, 1, 1), (2.8, 1, 1), (2, 2.5, 3), (0.7, 1.3, 2.8)]
)
def test_map_inversion_treats_non_finite_values_as_field_inversion(spacing, axis, bad):
    from warpkit import invert_displacement_field, invert_displacement_map

    geometry = (np.zeros(3), np.eye(3), np.array(spacing, dtype=np.float64))
    noise = np.random.default_rng(4).normal(0.0, 0.5, (9, 8, 7))
    for dmap in (noise, np.ones((9, 9, 9))):
        for voxel in ((4, 4, 3), (2, 4, 4)):
            dmap = dmap.copy()
            dmap[voxel] = bad
            field = np.zeros((*dmap.shape, 3))
            field[..., axis] = dmap
            inverse = invert_displacement_map(dmap, *geometry, axis=axis)
            expected = invert_displacement_field(field, *geometry)[..., axis]
            np.testing.assert_array_equal(inverse, expected)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("kind", ["map", "field"])
@pytest.mark.parametrize("angle", [0.0, 0.3])
def test_a_voxel_that_is_not_finite_does_not_spoil_an_inversion(angle, kind, bad):
    from warpkit import invert_displacement_field, invert_displacement_map

    c, s = np.cos(angle), np.sin(angle)
    direction = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    geometry = (np.zeros(3), direction, np.full(3, 2.5))
    grid = np.indices((20, 24, 20), dtype=np.float64) - 11
    dmap = 12 * np.exp(-(grid**2).sum(axis=0) / 40)

    def invert(dmap):
        if kind == "map":
            return invert_displacement_map(dmap, *geometry, axis=1)
        field = np.zeros((*dmap.shape, 3))
        field[..., 1] = dmap
        return invert_displacement_field(field, *geometry)[..., 1]

    clean = invert(dmap)
    dmap[2, 2, 2] = bad
    inverse = invert(dmap)
    finite = np.isfinite(inverse)
    assert np.count_nonzero(~finite) <= 8
    assert_allclose(inverse[finite], clean[finite], rtol=0, atol=1e-10)


@pytest.mark.parametrize("kind", ["map", "field"])
@pytest.mark.parametrize("peak", [0.05, 0.3, 0.8, 2.0])
def test_inversion_is_accurate_wherever_there_is_displacement(kind, peak):
    """A small bump in a large empty volume is inverted to 0.01 voxel.

    The mean error over such a volume is tiny from the start.
    """
    shape = (24, 40, 24)
    grid = np.indices(shape, dtype=np.float64)
    center = np.array(shape).reshape(3, 1, 1, 1) / 2
    bump = peak * np.exp(-((grid - center) ** 2).sum(axis=0) / (2 * 3.0**2))
    geometry = np.zeros(3), np.eye(3), np.ones(3)
    if kind == "map":
        inverse = wk.invert_displacement_map(bump, *geometry, axis=1)
    else:
        field = np.zeros((*shape, 3))
        field[..., 1] = bump
        inverse = wk.invert_displacement_field(field, *geometry)[..., 1]
    grid[1] += inverse
    residual = inverse + map_coordinates(bump, grid, order=1)
    assert np.abs(residual).max() <= 0.01 + 1e-9


def test_cpp_inverters_leave_input_unchanged():
    """The Rust inverters return a new array instead of writing into the input."""
    from warpkit import invert_displacement_field as invert_field_cpp
    from warpkit import invert_displacement_map as invert_map_cpp

    rng = np.random.default_rng(1)
    origin, direction, spacing = np.zeros(3), np.eye(3), np.ones(3)

    dmap = np.asfortranarray(rng.normal(0.0, 1.0, (8, 9, 10)))
    dmap_before = dmap.copy()
    out = invert_map_cpp(dmap, origin, direction, spacing, axis=1, verbose=False)
    np.testing.assert_array_equal(dmap, dmap_before)
    assert not np.shares_memory(out, dmap)

    field = np.asfortranarray(rng.normal(0.0, 1.0, (8, 9, 10, 3)))
    field_before = field.copy()
    out = invert_field_cpp(field, origin, direction, spacing, verbose=False)
    np.testing.assert_array_equal(field, field_before)
    assert not np.shares_memory(out, field)


def test_cpp_inverters_reject_bad_shapes():
    from warpkit import invert_displacement_field as invert_field_cpp
    from warpkit import invert_displacement_map as invert_map_cpp

    origin, direction, spacing = np.zeros(3), np.eye(3), np.ones(3)
    with pytest.raises(ValueError, match="must be 3D"):
        invert_map_cpp(
            np.zeros((4, 4)), origin, direction, spacing, axis=1, verbose=False
        )
    with pytest.raises(ValueError, match=r"\(x, y, z, 3\)"):
        invert_field_cpp(
            np.zeros((4, 4, 4, 2)), origin, direction, spacing, verbose=False
        )


def test_compute_jacobian_determinant_zero_field():
    """The Jacobian determinant of a zero displacement field is identically 1
    (the identity transform doesn't change volume). Exercises the
    compute_jacobian_determinant_cpp binding."""
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    field = nib.Nifti1Image(np.zeros((6, 6, 6, 3), dtype=np.float32), affine)
    jdet = compute_jacobian_determinant(field)
    assert jdet.shape == (6, 6, 6)
    assert_allclose(jdet.get_fdata(), 1.0, atol=1e-5)


# ---------------------------------------------------------------------------
# Hausdorff distance
# ---------------------------------------------------------------------------


def test_compute_hausdorff_distance_identical_is_zero():
    """Hausdorff(image, image) == 0."""
    affine = np.diag([1.0, 1.0, 1.0, 1.0])
    img = nib.Nifti1Image(np.ones((6, 6, 6), dtype=np.float64), affine)
    d = compute_hausdorff_distance(img, img)
    assert d == pytest.approx(0.0, abs=1e-6)


def test_compute_hausdorff_distance_symmetric():
    """Hausdorff(a, b) should equal Hausdorff(b, a)."""
    rng = np.random.default_rng(0)
    affine = np.diag([1.0, 1.0, 1.0, 1.0])
    a_data = (rng.random((6, 6, 6)) > 0.5).astype(np.float64)
    b_data = (rng.random((6, 6, 6)) > 0.5).astype(np.float64)
    a = nib.Nifti1Image(a_data, affine)
    b = nib.Nifti1Image(b_data, affine)
    d_ab = compute_hausdorff_distance(a, b)
    d_ba = compute_hausdorff_distance(b, a)
    assert d_ab == pytest.approx(d_ba, abs=1e-6)


def test_compute_hausdorff_distance_ignores_storage_order():
    """The same mask stored with a flipped first axis (LAS instead of RAS) is
    the same object in space, so its distance to the RAS copy is zero."""
    data = np.zeros((8, 6, 6), dtype=np.float64)
    data[1:4, 2:5, 2:5] = 1.0  # off-centre along x, so a flip moves it
    ras = nib.Nifti1Image(data, np.diag([2.0, 2.0, 2.0, 1.0]))
    las = ras.as_reoriented([[0, -1], [1, 1], [2, 1]])
    assert not np.array_equal(las.get_fdata(), data)
    assert compute_hausdorff_distance(ras, las) == pytest.approx(0.0, abs=1e-6)
    assert compute_hausdorff_distance(las, ras) == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------------------
# convert_warp
# ---------------------------------------------------------------------------


def test_convert_warp_itk_to_itk_is_identity():
    """itk → itk applies the same flip array twice = identity (modulo dim shape)."""
    affine = np.eye(4)
    rng = np.random.default_rng(0)
    data = rng.standard_normal((4, 4, 4, 3)).astype(np.float32)
    warp = nib.Nifti1Image(data, affine)
    out = convert_warp(warp, in_type="itk", out_type="itk")
    assert_allclose(out.get_fdata(), data, atol=1e-5)


def test_convert_warp_fsl_to_itk_flips_x():
    """fsl → itk flips x sign (WARP_ITK_FLIPS['fsl'] = [-1, 1, 1])."""
    affine = np.eye(4)
    rng = np.random.default_rng(1)
    data = rng.standard_normal((4, 4, 4, 3)).astype(np.float32)
    fsl_warp = nib.Nifti1Image(data, affine)
    out = convert_warp(fsl_warp, in_type="fsl", out_type="itk")
    out_data = out.get_fdata()
    flips = WARP_ITK_FLIPS["fsl"]
    expected = data.copy()
    for ax in range(3):
        expected[..., ax] *= flips[ax]
    assert_allclose(out_data, expected, atol=1e-5)


def test_convert_warp_rejects_bad_shape():
    affine = np.eye(4)
    bad = nib.Nifti1Image(np.zeros((4, 4, 4), dtype=np.float32), affine)
    with pytest.raises(ValueError, match="must be 4D or 5D"):
        convert_warp(bad, "itk", "itk")


def test_convert_warp_rejects_bad_last_axis():
    affine = np.eye(4)
    bad = nib.Nifti1Image(np.zeros((4, 4, 4, 2), dtype=np.float32), affine)
    with pytest.raises(ValueError, match="size 3 in last axis"):
        convert_warp(bad, "itk", "itk")


def test_convert_warp_rejects_unknown_type():
    affine = np.eye(4)
    warp = nib.Nifti1Image(np.zeros((4, 4, 4, 3), dtype=np.float32), affine)
    with pytest.raises(ValueError, match="not recognized"):
        convert_warp(warp, in_type="bogus", out_type="itk")


def test_convert_warp_accepts_5d_ants_layout():
    """ANTs/AFNI single warps are 5D with shape (X, Y, Z, 1, 3); convert_warp
    must accept that layout."""
    affine = np.eye(4)
    rng = np.random.default_rng(0)
    data_5d = rng.standard_normal((4, 4, 4, 1, 3)).astype(np.float32)
    warp = nib.Nifti1Image(data_5d, affine)
    out = convert_warp(warp, in_type="ants", out_type="itk")
    # ants -> itk flips x and y (WARP_ITK_FLIPS["ants"] = [-1, -1, 1])
    expected = data_5d[..., 0, :].copy()
    expected[..., 0] *= -1
    expected[..., 1] *= -1
    assert_allclose(out.get_fdata().squeeze(), expected, atol=1e-5)


@pytest.mark.parametrize(
    ("in_type", "shape", "out_type", "expected"),
    [
        ("itk", (4, 5, 1, 3), "fsl", (4, 5, 1, 3)),
        ("itk", (4, 5, 1, 3), "ants", (4, 5, 1, 1, 3)),
        ("ants", (4, 5, 1, 1, 3), "itk", (4, 5, 1, 3)),
    ],
)
def test_convert_warp_keeps_single_slice(in_type, shape, out_type, expected):
    """A spatial axis of size 1 survives conversion; only the 5D frame axis
    is dropped or added."""
    rng = np.random.default_rng(0)
    data = rng.random(shape).astype(np.float32)
    warp = nib.Nifti1Image(data, np.eye(4))
    out = convert_warp(warp, in_type=in_type, out_type=out_type)
    assert out.shape == expected
    flips = np.asarray(WARP_ITK_FLIPS[in_type]) * np.asarray(WARP_ITK_FLIPS[out_type])
    assert_allclose(
        out.get_fdata().reshape(-1, 3), data.reshape(-1, 3) * flips, atol=1e-6
    )


@pytest.mark.parametrize("file_backed", [False, True])
def test_convert_warp_does_not_modify_input(file_backed, tmp_path):
    """convert_warp must not flip the caller's array (or nibabel's cache of a
    file-backed image) in place, so repeated calls agree."""
    data = np.zeros((3, 3, 3, 3), dtype=np.float64)
    data[..., 0], data[..., 1], data[..., 2] = 1.0, 2.0, 3.0
    warp = nib.Nifti1Image(data.copy(), np.eye(4))
    if file_backed:
        warp.to_filename(tmp_path / "warp.nii")
        warp = nib.Nifti1Image.from_filename(tmp_path / "warp.nii")
        warp.get_fdata()  # populate nibabel's cache
    first = convert_warp(warp, in_type="fsl", out_type="itk").get_fdata().copy()
    assert_allclose(warp.get_fdata(), data)  # input untouched after one call
    second = convert_warp(warp, in_type="fsl", out_type="itk").get_fdata().copy()
    assert_allclose(first, second)
    assert_allclose(first[..., 0], -1.0)  # fsl -> itk flips x


def test_convert_warp_rejects_bad_5d_shape():
    """A 5D warp without the (X,Y,Z,1,3) layout (e.g. multi-frame 5D series)
    must be rejected — the per-frame split should have happened upstream."""
    affine = np.eye(4)
    bad = nib.Nifti1Image(np.zeros((4, 4, 4, 2, 3), dtype=np.float32), affine)
    with pytest.raises(ValueError, match="singleton 4th axis"):
        convert_warp(bad, "itk", "itk")


@pytest.mark.parametrize("fmt", ["itk", "fsl", "ants", "afni"])
@pytest.mark.parametrize("axis", ["x", "y", "z", "x-", "y-", "z-"])
def test_displacement_map_field_roundtrip_all_formats(axis, fmt):
    """displacement_map_to_field followed by displacement_field_to_map must
    recover the original 1-channel map, for every (axis, format) pair —
    including the ants/afni formats whose intermediate field is 5D."""
    rng = np.random.default_rng(7)
    data = rng.standard_normal((4, 4, 4)).astype(np.float32)
    dmap = nib.Nifti1Image(data, np.eye(4))
    field = displacement_map_to_field(dmap, axis=axis, format=fmt, frame=0)
    back = displacement_field_to_map(field, axis=axis, format=fmt)
    assert_allclose(back.get_fdata(), data, atol=1e-5)


def test_displacement_field_to_map_clears_vector_intent():
    """The 1-channel result must not carry the input field's vector intent,
    or downstream type checks may mistake it for a field."""
    affine = np.eye(4)
    data = np.zeros((4, 4, 4), dtype=np.float32)
    dmap = nib.Nifti1Image(data, affine)
    field = displacement_map_to_field(dmap, axis="y", format="itk", frame=0)
    # The intermediate field carries the vector intent (set by convert_warp).
    assert field.header.get_intent()[0] == "vector"
    back = displacement_field_to_map(field, axis="y", format="itk")
    assert back.header.get_intent()[0] != "vector"


# ---------------------------------------------------------------------------
# Quantitative Hz <-> mm tests with hand-computed expected values.
# Formula: displacement = fieldmap * total_readout_time * voxel_size, where
# voxel_size carries the LPS-x/y sign flip (axes 0/1) and the negative-PE flip.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "pe_dir, expected_sign",
    [
        # Data-space convention: displacement = fmap * trt * |voxel|, signed only
        # by the PE polarity ("-"). The NIfTI-RAS -> ITK-LPS x/y flip is applied
        # later, at the ITK boundary (invert_displacement_maps /
        # displacement_map_to_field), so this conversion is orientation-free.
        ("i", +1.0),  # positive polarity
        ("i-", -1.0),  # "-" polarity
        ("j", +1.0),
        ("j-", -1.0),
        ("k", +1.0),
        ("k-", -1.0),
    ],
)
def test_field_maps_to_displacement_maps_known_value(pe_dir, expected_sign):
    """For a constant fmap with isotropic voxels, the displacement equals
    fmap * trt * voxel * (sign per PE convention)."""
    voxel = 2.0
    affine = np.diag([voxel, voxel, voxel, 1.0])
    fmap_value = 10.0  # Hz
    trt = 0.05  # s
    fmap_data = np.full((4, 4, 4), fmap_value, dtype=np.float32)
    fmap = nib.Nifti1Image(fmap_data, affine)
    dmap = field_maps_to_displacement_maps(fmap, trt, pe_dir)
    expected = fmap_value * trt * voxel * expected_sign
    assert_allclose(dmap.get_fdata(), expected, atol=1e-5)


def test_reconstruct_displacement_and_field_maps_rejects_3d():
    """The reconstruction tail iterates the trailing axis as frames, so a 3D
    field map must be rejected up front rather than silently treated as a
    stack of 2D slices."""
    fmap_3d = nib.Nifti1Image(np.zeros((4, 4, 4), dtype=np.float32), np.eye(4))
    with pytest.raises(ValueError, match="must be 4D"):
        reconstruct_displacement_and_field_maps(fmap_3d, 0.05, "j")


@pytest.mark.parametrize(
    ("ped", "trt", "match"),
    [("AP", 0.05, "phase encoding direction"), ("j", 0.0, "total readout time")],
)
def test_reconstruct_displacement_and_field_maps_validates_acquisition(ped, trt, match):
    fmap = nib.Nifti1Image(np.zeros((4, 4, 4, 1), dtype=np.float32), np.eye(4))
    with pytest.raises(ValueError, match=match):
        reconstruct_displacement_and_field_maps(fmap, trt, ped)


@pytest.mark.parametrize("first_frame", ["constant", "zeros", "nan"])
def test_reconstruct_field_maps_sign_without_frame0_correlation(first_frame):
    """When frame 0's correlation is undefined, the sign still follows the
    native field maps (NaN < 0 is False)."""
    rng = np.random.default_rng(0)
    g = np.indices((12, 12, 12)).astype(np.float32)
    smooth = 10.0 * np.exp(-(((g - 6) / 4) ** 2).sum(axis=0))
    data = np.stack([smooth, smooth + rng.normal(0, 0.1, smooth.shape)], axis=-1)
    if first_frame == "constant":
        data[..., 0] = 20.0
    elif first_frame == "zeros":
        data[..., 0] = 0.0
    else:
        data[0, 0, 0, 0] = np.nan
        data[..., 0] = np.where(np.isnan(data[..., 0]), np.nan, 20.0)
    native = nib.Nifti1Image(data.astype(np.float32), np.diag([2.0, 2.0, 2.0, 1.0]))
    _, field_maps = reconstruct_displacement_and_field_maps(native, 0.05, "j")
    undistorted = field_maps.get_fdata()[..., 1]
    assert np.corrcoef(undistorted.ravel(), data[..., 1].ravel())[0, 1] > 0.9


@pytest.mark.parametrize("direction", ["j", "j-"])
@pytest.mark.parametrize("field", [-25.0, 25.0])
def test_a_nearly_uniform_field_keeps_its_sign(field, direction):
    """Noise alone does not correlate before and after the inversion."""
    for seed in range(8):
        noise = np.random.default_rng(seed).normal(0, 0.05, (10, 12, 8, 2))
        native = nib.Nifti1Image((field + noise).astype(np.float32), np.eye(4))
        _, field_maps = reconstruct_displacement_and_field_maps(native, 0.05, direction)
        inside = np.asarray(field_maps.dataobj)[3:-3, 3:-3, 3:-3]
        assert_allclose(inside, field, atol=0.5)


def test_reconstruct_field_maps_sign_constant_field():
    """A constant field keeps its sign (correlation is undefined everywhere)."""
    native = nib.Nifti1Image(
        np.full((10, 10, 10, 2), 20.0, dtype=np.float32), np.diag([2.0, 2.0, 2.0, 1.0])
    )
    _, field_maps = reconstruct_displacement_and_field_maps(native, 0.05, "j")
    assert np.median(field_maps.get_fdata()) > 0


@pytest.mark.parametrize("axis", ["i", "j", "k"])
def test_field_maps_to_displacement_maps_anisotropic_voxels(axis):
    """The voxel size used for scaling must come from the PE-axis dimension,
    not a different axis."""
    voxels = (1.0, 2.0, 3.0)
    affine = np.diag([*voxels, 1.0])
    fmap = nib.Nifti1Image(np.full((4, 4, 4), 10.0, dtype=np.float32), affine)
    dmap = field_maps_to_displacement_maps(fmap, 0.05, axis)
    axis_idx = AXIS_MAP[axis]
    expected_mag = 10.0 * 0.05 * voxels[axis_idx]
    assert_allclose(np.abs(dmap.get_fdata()), expected_mag, atol=1e-5)


@pytest.mark.parametrize("axis", ["i", "j", "k"])
def test_field_maps_to_displacement_maps_pe_sign_negation(axis):
    """For the same fmap and voxels, '<axis>' and '<axis>-' produce results
    that are exact negations of each other."""
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    rng = np.random.default_rng(0)
    fmap = nib.Nifti1Image(rng.standard_normal((4, 4, 4)).astype(np.float32), affine)
    pos = field_maps_to_displacement_maps(fmap, 0.05, axis)
    neg = field_maps_to_displacement_maps(fmap, 0.05, f"{axis}-")
    assert_allclose(pos.get_fdata(), -neg.get_fdata(), atol=1e-6)


# ---------------------------------------------------------------------------
# displacement_map_to_field frame selection
# ---------------------------------------------------------------------------


def test_displacement_map_to_field_frame_selects_correct_frame():
    """A 4D displacement map series + frame=N yields a 4D field whose
    PE-axis channel matches frame N of the source."""
    affine = np.eye(4)
    rng = np.random.default_rng(0)
    map_data = rng.standard_normal((3, 3, 3, 4)).astype(np.float32)
    dmap = nib.Nifti1Image(map_data, affine)
    for frame in range(map_data.shape[-1]):
        field = displacement_map_to_field(dmap, axis="z", format="itk", frame=frame)
        # itk format with axis=z: channel 2 holds the source frame, negated
        # from the map's content-shift to the field's sampling convention
        assert_allclose(field.get_fdata()[..., 2], -map_data[..., frame], atol=1e-6)


# ---------------------------------------------------------------------------
# displacement_field_to_map drops off-axis channels (documented behavior)
# ---------------------------------------------------------------------------


def test_displacement_field_to_map_drops_off_axis_channels():
    """For an EPI distortion warp all displacement is along the PE axis, so
    extracting one channel is exact. Confirm that a field with non-zero values
    on every channel has the off-axis values dropped."""
    affine = np.eye(4)
    rng = np.random.default_rng(0)
    field_data = rng.standard_normal((4, 4, 4, 3)).astype(np.float32)
    field = nib.Nifti1Image(field_data, affine)
    # displacement_field_to_map undoes the RAS->LPS y flip, so the extracted map
    # is the negated y channel (x and z channels are dropped).
    extracted_y = displacement_field_to_map(field, axis="y", format="itk").get_fdata()
    assert_allclose(extracted_y, -field_data[..., 1], atol=1e-6)


# ---------------------------------------------------------------------------
# convert_warp roundtrip across non-canonical orientations
# ---------------------------------------------------------------------------


def test_convert_warp_lps_affine_itk_roundtrip():
    """itk -> itk on an image with an LPS affine must preserve data exactly
    (the as_reoriented round trip should land back on the original grid)."""
    # LPS affine: x and y axes flipped vs RAS
    affine = np.diag([-2.0, -2.0, 2.0, 1.0])
    affine[:3, 3] = [10.0, 20.0, -5.0]
    rng = np.random.default_rng(0)
    data = rng.standard_normal((4, 4, 4, 3)).astype(np.float32)
    warp = nib.Nifti1Image(data, affine)
    out = convert_warp(warp, in_type="itk", out_type="itk")
    assert_allclose(out.get_fdata(), data, atol=1e-5)
    # Affine and shape must be preserved on the round trip.
    assert out.affine is not None and warp.affine is not None
    assert_allclose(out.affine, warp.affine)
    assert out.shape == warp.shape


# ---------------------------------------------------------------------------
# compute_jacobian_determinant on a non-zero translation field
# ---------------------------------------------------------------------------


def test_convert_warp_rejects_unknown_output_type():
    """A bogus out_type triggers the post-flip ValueError (separate from the
    in_type unknown branch)."""
    affine = np.eye(4)
    warp = nib.Nifti1Image(np.zeros((4, 4, 4, 3), dtype=np.float32), affine)
    with pytest.raises(ValueError, match="not recognized"):
        convert_warp(warp, in_type="itk", out_type="bogus")


def test_resample_image_rejects_transform_with_wrong_last_axis():
    """resample_image checks the transform data has size 3 in the last axis
    after the optional 5D squeeze."""
    from warpkit.utilities import resample_image

    affine = np.eye(4)
    ref = nib.Nifti1Image(np.zeros((4, 4, 4), dtype=np.float32), affine)
    inp = nib.Nifti1Image(np.zeros((4, 4, 4), dtype=np.float32), affine)
    bad_transform = nib.Nifti1Image(np.zeros((4, 4, 4, 7), dtype=np.float32), affine)
    with pytest.raises(ValueError, match="size 3 in last axis"):
        resample_image(ref, inp, bad_transform)


def test_resample_image_squeezes_5d_transform():
    """A 5D ANTs/AFNI transform (X,Y,Z,1,3) is squeezed to 4D before resample.
    Identity transform → output equals input."""
    from warpkit.utilities import resample_image

    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    rng = np.random.default_rng(0)
    img_data = rng.random((6, 6, 6), dtype=np.float32)
    inp = nib.Nifti1Image(img_data, affine)
    ref = nib.Nifti1Image(np.zeros((6, 6, 6), dtype=np.float32), affine)
    transform = nib.Nifti1Image(np.zeros((6, 6, 6, 1, 3), dtype=np.float32), affine)
    out = resample_image(ref, inp, transform)
    assert_allclose(out.get_fdata().squeeze(), img_data, atol=1e-3)


def test_resample_image_keeps_single_slice_with_5d_transform():
    """Dropping the frame axis of a 5D transform must not also drop a spatial
    axis of size 1."""
    from warpkit.utilities import resample_image

    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    rng = np.random.default_rng(0)
    img_data = rng.random((6, 6, 1), dtype=np.float32)
    inp = nib.Nifti1Image(img_data, affine)
    ref = nib.Nifti1Image(np.zeros((6, 6, 1), dtype=np.float32), affine)
    transform = nib.Nifti1Image(np.zeros((6, 6, 1, 1, 3), dtype=np.float32), affine)
    out = resample_image(ref, inp, transform)
    assert out.shape == (6, 6, 1)


def test_create_brain_mask_negative_extra_dilation_erodes():
    """A negative extra_dilation triggers the erosion branch in
    create_brain_mask."""
    rng = np.random.default_rng(0)
    shape = (16, 16, 16)
    coords = np.indices(shape).astype(np.float32)
    center = np.array([7.5, 7.5, 7.5])
    r2 = sum((coords[i] - center[i]) ** 2 for i in range(3))
    mag = np.exp(-r2 / 30.0).astype(np.float32) + rng.normal(0, 0.01, shape).astype(
        np.float32
    )
    mask_default = create_brain_mask(mag)
    mask_eroded = create_brain_mask(mag, extra_dilation=-2)
    # Erosion strictly shrinks the mask.
    assert mask_eroded.sum() < mask_default.sum()


def test_create_brain_mask_extra_dilation_grows_mask():
    """A positive extra_dilation strictly grows the mask."""
    rng = np.random.default_rng(0)
    shape = (16, 16, 16)
    coords = np.indices(shape).astype(np.float32)
    center = np.array([7.5, 7.5, 7.5])
    r2 = sum((coords[i] - center[i]) ** 2 for i in range(3))
    mag = np.exp(-r2 / 30.0).astype(np.float32) + rng.normal(0, 0.01, shape).astype(
        np.float32
    )
    mask_default = create_brain_mask(mag)
    mask_dilated = create_brain_mask(mag, extra_dilation=3)
    assert mask_dilated.sum() > mask_default.sum()


def test_compute_jacobian_determinant_constant_translation_is_one():
    """A spatially constant displacement is a pure translation and has unit
    Jacobian determinant. Complements the all-zero test by exercising the
    non-zero code path."""
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    field = np.zeros((8, 8, 8, 3), dtype=np.float32)
    field[..., 0] = 3.5  # constant x-shift
    field[..., 1] = -1.0  # constant y-shift
    field[..., 2] = 0.5  # constant z-shift
    img = nib.Nifti1Image(field, affine)
    jdet = compute_jacobian_determinant(img)
    # Trim a 1-voxel border to skip any boundary differencing artifacts.
    interior = jdet.get_fdata()[1:-1, 1:-1, 1:-1]
    assert_allclose(interior, 1.0, atol=1e-4)


# ---------------------------------------------------------------------------
# compute_jacobian_determinant on non-trivial (linear) fields
# ---------------------------------------------------------------------------

# A small, general (non-symmetric) displacement gradient du/dx.
_JACOBIAN_GRADIENT = np.array(
    [[0.08, 0.02, -0.01], [0.01, -0.05, 0.03], [-0.02, 0.01, 0.06]]
)


def _linear_field_image(
    shape: tuple[int, int, int],
    zooms: tuple[float, float, float],
    euler_deg: tuple[float, float, float],
    flips: tuple[int, int, int],
) -> tuple[nib.Nifti1Image, np.ndarray]:
    """Field u(x) = G (x - c) in world (mm) coordinates on an arbitrary grid.

    Returns the itk-format field image and the world coordinates of each voxel.
    """
    from nibabel.affines import apply_affine
    from scipy.spatial.transform import Rotation

    rotation = Rotation.from_euler("xyz", euler_deg, degrees=True).as_matrix()
    rotation = rotation @ np.diag(flips)
    affine = np.eye(4)
    affine[:3, :3] = rotation @ np.diag(zooms)
    affine[:3, 3] = [-30.0, 20.0, -10.0]
    ijk = np.stack(np.meshgrid(*map(np.arange, shape), indexing="ij"), axis=-1)
    xyz = apply_affine(affine, ijk.reshape(-1, 3))
    field = (xyz - xyz.mean(axis=0)) @ _JACOBIAN_GRADIENT.T
    return nib.Nifti1Image(field.reshape(*shape, 3), affine), xyz


def test_compute_jacobian_determinant_cpp_uses_voxel_size():
    """Regression: derivatives must be per mm, not per voxel. On a 2 mm grid,
    u_x = 0.1 * x (mm) has Jacobian 1.1; per-voxel differencing gave 1.2."""
    from warpkit._core import (
        compute_jacobian_determinant as compute_jacobian_determinant_cpp,
    )

    n, spacing = 12, 2.0
    field = np.zeros((n, n, n, 3))
    field[..., 0] = 0.1 * spacing * np.arange(n)[:, None, None]
    jdet = compute_jacobian_determinant_cpp(
        field, np.zeros(3), np.eye(3), np.full(3, spacing)
    )
    assert_allclose(jdet[1:-1, 1:-1, 1:-1], 1.1, rtol=1e-10)


@pytest.mark.parametrize(
    ("zooms", "euler_deg", "flips"),
    [
        ((1.0, 1.0, 1.0), (0, 0, 0), (1, 1, 1)),  # RAS, 1 mm isotropic
        ((2.0, 2.0, 2.0), (0, 0, 0), (1, 1, 1)),  # RAS, 2 mm isotropic
        ((1.5, 2.0, 3.0), (12, -8, 25), (-1, -1, -1)),  # oblique, anisotropic, LPI
        ((2.5, 1.2, 2.0), (-20, 15, 5), (1, -1, 1)),  # oblique, anisotropic, mixed
    ],
)
def test_compute_jacobian_determinant_linear_field_any_grid(zooms, euler_deg, flips):
    """For u(x) = G x the Jacobian determinant is det(I + G) everywhere,
    independent of voxel size, orientation, and voxel ordering."""
    field, _ = _linear_field_image((14, 16, 12), zooms, euler_deg, flips)
    jdet = compute_jacobian_determinant(field).get_fdata()
    expected = np.linalg.det(np.eye(3) + _JACOBIAN_GRADIENT)
    assert_allclose(jdet[1:-1, 1:-1, 1:-1], expected, rtol=1e-8)


def test_compute_jacobian_determinant_matches_resample_volume_change():
    """The Jacobian describes the mapping resample_image applies: resampling
    through the field scales total intensity by 1 / det(J). Uses an oblique,
    anisotropic, non-RAS grid so frame mix-ups would show."""
    from warpkit.utilities import resample_image

    shape = (40, 44, 36)
    field, xyz = _linear_field_image(shape, (1.5, 2.0, 3.0), (12, -8, 25), (-1, -1, -1))
    r2 = ((xyz - xyz.mean(axis=0)) ** 2).sum(axis=1)
    blob = np.exp(-r2 / 100.0).reshape(shape)  # Gaussian, sigma ~7 mm
    image = nib.Nifti1Image(blob, field.affine)

    resampled = resample_image(image, image, field).get_fdata()
    jdet = compute_jacobian_determinant(field).get_fdata()[1:-1, 1:-1, 1:-1]
    assert_allclose(blob.sum() / resampled.sum(), jdet.mean(), rtol=5e-3)


@pytest.mark.parametrize("connectivity", [1, 2, 3])
def test_fill_holes_matches_scipy(connectivity):
    """fill_holes gives exactly scipy's binary_fill_holes on random masks."""
    rng = np.random.default_rng(connectivity)
    structure = generate_binary_structure(3, connectivity)
    for _ in range(200):
        shape = tuple(int(n) for n in rng.integers(1, 10, 3))
        mask = rng.random(shape) < rng.choice([0.1, 0.5, 0.9])
        np.testing.assert_array_equal(
            fill_holes(mask, structure), binary_fill_holes(mask, structure)
        )


def test_fill_holes_respects_structure_across_faces():
    """A background voxel on a face is only exterior if the structure connects
    across that face; one that is not is a hole, as scipy has it."""
    mask = np.ones((3, 3), dtype=bool)
    mask[0, 1] = False
    structure = np.zeros((3, 3), dtype=bool)
    structure[1] = True  # connects along axis 1 only
    filled = fill_holes(mask, structure)
    np.testing.assert_array_equal(filled, binary_fill_holes(mask, structure))
    assert filled[0, 1]


def test_fill_holes_matches_scipy_for_arbitrary_structures():
    rng = np.random.default_rng(11)
    for _ in range(400):
        ndim = int(rng.choice([1, 2, 3]))
        structure = rng.random((3,) * ndim) < rng.choice([0.0, 0.3, 0.6])
        if rng.random() < 0.8:
            structure = structure | np.flip(structure)  # symmetric: fast path
        shape = tuple(int(n) for n in rng.integers(1, 9, ndim))
        if rng.random() < 0.1:
            # not 3-wide: handed to scipy. Keep the mask at least as large as
            # the structure: scipy's binary_fill_holes writes out of bounds
            # when the structure is larger than the mask along an axis.
            structure = rng.random((5,) * ndim) < 0.3
            shape = tuple(max(n, 5) for n in shape)
        mask = rng.random(shape) < rng.choice([0.1, 0.5, 0.9])
        np.testing.assert_array_equal(
            fill_holes(mask, structure), binary_fill_holes(mask, structure)
        )


def test_fill_holes_fills_enclosed_cavity_only():
    mask = np.zeros((7, 7, 7), dtype=bool)
    mask[1:6, 1:6, 1:6] = True
    mask[3, 3, 3] = False  # enclosed: filled
    mask[3, 0:3, 1] = False  # channel to the edge, apart from the cavity: kept open
    structure = generate_binary_structure(3, 2)
    filled = fill_holes(mask, structure)
    np.testing.assert_array_equal(filled, binary_fill_holes(mask, structure))
    assert filled[3, 3, 3]
    assert not filled[3, 1, 1]
    assert not filled[0, 0, 0]


def test_get_largest_connected_component_ties_take_lowest_label():
    mask = np.zeros((9, 3, 3), dtype=bool)
    mask[0:2] = True  # first component, 18 voxels
    mask[5:7] = True  # second component, same size
    largest = get_largest_connected_component(mask)
    np.testing.assert_array_equal(largest[0:2], True)
    assert not largest[5:7].any()
    assert not get_largest_connected_component(np.zeros((3, 3, 3), bool)).any()


# ---------------------------------------------------------------------------
# compiled binary morphology
# ---------------------------------------------------------------------------


def _random_masks(seed, count=150):
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(seed)
    for i in range(count):
        shape = tuple(int(n) for n in rng.integers(1, 11, 3))
        if i % 3 == 0:
            # blobby masks, with holes and several components
            mask = gaussian_filter(rng.random(shape), 1.0) > 0.5
        else:
            mask = rng.random(shape) < rng.uniform(0.1, 0.9)
        yield np.asfortranarray(mask) if i % 2 else mask


@pytest.mark.parametrize("connectivity", [1, 2, 3])
def test_binary_erosion_and_dilation_match_scipy(connectivity):
    from scipy.ndimage import binary_dilation, binary_erosion

    from warpkit._masks import _binary_dilation, _binary_erosion

    structure = generate_binary_structure(3, connectivity)
    for mask in _random_masks(connectivity):
        for iterations in (1, 2, 3):
            for border_value in (0, 1):
                np.testing.assert_array_equal(
                    _binary_erosion(mask, structure, iterations, border_value),
                    binary_erosion(
                        mask,
                        structure,
                        iterations=iterations,
                        border_value=border_value,
                    ),
                )
            np.testing.assert_array_equal(
                _binary_dilation(mask, structure, iterations),
                binary_dilation(mask, structure, iterations=iterations),
            )


@pytest.mark.parametrize("connectivity", [1, 2, 3])
def test_largest_connected_component_matches_skimage(connectivity):
    """Same component as skimage's labelling, including the lowest-label
    choice among equally large components."""
    label = pytest.importorskip("skimage.measure").label

    from warpkit._core import largest_connected_component

    def reference(mask):
        labels = np.asarray(label(mask, connectivity=connectivity))
        areas = np.bincount(labels.ravel())
        if areas.size <= 1:
            return np.zeros(mask.shape, dtype=bool)
        return labels == np.argmax(areas[1:]) + 1

    for mask in _random_masks(10 + connectivity):
        np.testing.assert_array_equal(
            largest_connected_component(mask, connectivity), reference(mask)
        )
    # ties between single voxels and between equal blocks
    rng = np.random.default_rng(connectivity)
    for _ in range(100):
        mask = np.zeros(tuple(int(n) for n in rng.integers(2, 9, 3)), dtype=bool)
        mask.flat[rng.choice(mask.size, int(rng.integers(1, 6)), replace=False)] = True
        np.testing.assert_array_equal(
            largest_connected_component(mask, connectivity), reference(mask)
        )


def test_get_largest_connected_component_2d():
    mask = np.zeros((5, 5), dtype=bool)
    mask[0, 0] = True
    mask[2:4, 2:4] = True
    out = get_largest_connected_component(mask)
    assert out.sum() == 4 and not out[0, 0]
    empty = get_largest_connected_component(np.zeros((3, 4), dtype=bool))
    assert empty.shape == (3, 4) and not empty.any()


@pytest.mark.parametrize("shape", [(0, 3, 3), (3, 0, 3), (3, 3, 0), (0, 0, 0)])
def test_morphology_handles_zero_size_axes(shape):
    """An empty 3D mask comes back empty, as from scipy and skimage, rather
    than panicking."""
    from scipy.ndimage import binary_dilation, binary_erosion

    from warpkit._masks import _binary_dilation, _binary_erosion

    mask = np.zeros(shape, dtype=bool)
    structure = generate_binary_structure(3, 1)
    for got, want in [
        (_binary_erosion(mask, structure, 2, 1), binary_erosion(mask, structure, 2)),
        (_binary_dilation(mask, structure, 2), binary_dilation(mask, structure, 2)),
        (fill_holes(mask, structure), binary_fill_holes(mask, structure)),
        (get_largest_connected_component(mask), mask),
    ]:
        assert got.shape == shape and got.dtype == np.bool_
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("dtype", [bool, np.int16])
@pytest.mark.parametrize("shape", [(0,), (0, 5), (0, 3, 4)])
def test_get_largest_connected_component_of_an_array_without_elements(shape, dtype):
    out = get_largest_connected_component(np.zeros(shape, dtype=dtype))
    assert out.shape == shape and out.dtype == np.bool_


def test_get_largest_connected_component_keeps_labels_apart():
    """In non-boolean input, touching voxels with different nonzero values are
    in separate components."""
    labels = np.zeros((1, 1, 5), dtype=np.int8)
    labels[0, 0] = [2, 2, 1, 1, 1]
    out = get_largest_connected_component(labels)
    np.testing.assert_array_equal(out[0, 0], [False, False, True, True, True])


@pytest.mark.parametrize("dtype", [np.bool_, np.uint8, np.int16, np.float32])
@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_get_largest_connected_component_matches_skimage(dtype, ndim):
    """Same component as skimage's labelling for every kind of input, including
    label maps, negative and fractional values, and ties."""
    label = pytest.importorskip("skimage.measure").label

    rng = np.random.default_rng(ndim)
    for _ in range(60):
        # no axis of length 1: skimage then swaps axes, and breaks ties in
        # another order than C
        shape = tuple(int(n) for n in rng.integers(2, 9, ndim))
        values = rng.integers(-2 if dtype in (np.int16, np.float32) else 0, 4, shape)
        mask = (values * (rng.random(shape) < rng.random())).astype(dtype)
        if dtype == np.float32:
            mask += rng.random(shape).astype(dtype) - 0.5
        labels = np.asarray(label(mask))
        areas = np.bincount(labels.ravel())
        want = labels == np.argmax(areas[1:]) + 1 if areas.size > 1 else labels > 0
        got = get_largest_connected_component(mask)
        assert got.dtype == np.bool_
        np.testing.assert_array_equal(got, want)


def _otsu_images():
    """Images of the kinds masks are made from: skewed, two classes, any scale."""
    rng = np.random.default_rng(0)
    for _ in range(20):
        shape = tuple(int(n) for n in rng.integers(5, 30, 3))
        image = rng.gamma(1 + 4 * rng.random(), 100, shape)
        image += (rng.random(shape) > 0.6) * rng.random() * 2000
        yield image
        yield image / image.max()  # the range of a voxel quality map
        yield image - 500


@pytest.mark.parametrize(
    "dtype", [np.float32, np.float64, np.uint8, np.int16, np.uint16, np.int32]
)
@pytest.mark.filterwarnings("ignore:.*(grayscale|color image)")
def test_otsu_threshold_matches_skimage(dtype):
    """Exactly skimage's threshold, for floating-point and integer images."""
    threshold_otsu = pytest.importorskip("skimage.filters").threshold_otsu

    info = np.iinfo(dtype) if np.issubdtype(dtype, np.integer) else None
    for image in _otsu_images():
        image = image if info is None else np.clip(image, info.min, info.max)
        image = image.astype(dtype)
        got, want = _otsu_threshold(image), threshold_otsu(image)
        assert got == want and got.dtype == want.dtype


def test_otsu_threshold_of_a_constant_image_is_its_value():
    assert _otsu_threshold(np.full((4, 4, 4), 3, np.float32)) == 3


def test_split_affine_matches_transforms3d():
    """Exactly transforms3d's decomposition, minus the shears, for grids with
    any rotation, reflection, voxel size and shear."""
    from scipy.spatial.transform import Rotation

    decompose44 = pytest.importorskip("transforms3d.affines").decompose44
    rng = np.random.default_rng(0)
    for i in range(500):
        affine = np.eye(4)
        rotation = (
            np.eye(3)
            if i % 5 == 0
            else Rotation.from_quat(rng.normal(size=4)).as_matrix()
        )
        flips = np.diag(rng.choice([-1.0, 1.0], 3))
        shears = np.eye(3)
        if i % 2:
            shears[np.triu_indices(3, 1)] = rng.normal(0, 0.05, 3)
        affine[:3, :3] = rotation @ flips @ np.diag(rng.uniform(0.5, 5, 3)) @ shears
        affine[:3, 3] = rng.normal(0, 100, 3)
        before = affine.copy()
        for got, want in zip(
            _split_affine(affine), decompose44(affine)[:3], strict=True
        ):
            np.testing.assert_array_equal(got, want)
        np.testing.assert_array_equal(affine, before)


def test_split_affine_needs_an_affine():
    with pytest.raises(ValueError, match="no affine"):
        _split_affine(None)


@pytest.mark.parametrize(
    "function",
    [compute_jacobian_determinant, invert_displacement_field, get_ras_orient_transform],
)
def test_warp_functions_need_an_affine(function):
    field = nib.Nifti1Image(np.zeros((4, 4, 4, 3), dtype=np.float32), None)
    with pytest.raises(ValueError, match="no affine"):
        function(field)


def test_warpkit_does_not_import_test_dependencies():
    """scikit-image and transforms3d are only references for the tests."""
    code = (
        "import sys; sys.modules.update(skimage=None, transforms3d=None)\n"
        "import warpkit.api, warpkit.distortion, warpkit.utilities"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_morphology_falls_back_to_scipy():
    """Masks that are not 3D, other structures and iterations < 1 go to scipy."""
    from scipy.ndimage import binary_dilation, binary_erosion

    from warpkit._masks import _binary_dilation, _binary_erosion

    rng = np.random.default_rng(0)
    mask2d = rng.random((9, 8)) < 0.6
    s2d = generate_binary_structure(2, 1)
    np.testing.assert_array_equal(
        _binary_erosion(mask2d, s2d, 2), binary_erosion(mask2d, s2d, iterations=2)
    )
    np.testing.assert_array_equal(
        _binary_dilation(mask2d, s2d, 2), binary_dilation(mask2d, s2d, iterations=2)
    )
    mask3d = rng.random((7, 6, 5)) < 0.6
    cross = np.zeros((3, 3, 3), dtype=bool)
    cross[1, 1, :] = True
    np.testing.assert_array_equal(
        _binary_erosion(mask3d, cross), binary_erosion(mask3d, cross)
    )
    s3d = generate_binary_structure(3, 1)
    np.testing.assert_array_equal(
        _binary_dilation(mask3d, s3d, 0), binary_dilation(mask3d, s3d, iterations=0)
    )


def test_morphology_bindings_reject_bad_arguments():
    from warpkit import _core

    mask = np.ones((3, 3, 3), dtype=bool)
    with pytest.raises(ValueError, match="mask must be 3D"):
        _core.binary_erosion(mask[0])
    with pytest.raises(ValueError, match="connectivity must be 1, 2, or 3"):
        _core.binary_dilation(mask, connectivity=4)
    with pytest.raises(ValueError, match="iterations must be at least 1"):
        _core.binary_erosion(mask, iterations=0)
    with pytest.raises(ValueError, match="connectivity must be 1, 2, or 3"):
        _core.binary_fill_holes(mask, connectivity=0)
    with pytest.raises(ValueError, match="connectivity must be 1, 2, or 3"):
        _core.largest_connected_component(mask, connectivity=5)


# ---------------------------------------------------------------------------
# arguments of the compiled functions
# ---------------------------------------------------------------------------


def test_any_byte_but_zero_is_true():
    """A view can give a bool array bytes other than 0 and 1."""
    mask = np.zeros((9, 9, 9), dtype=np.uint8, order="F")
    mask[1:8, 1:8, 1:8] = 2
    mask[4, 4, 4] = 0
    odd = mask.view(bool)
    even = mask != 0
    for function in (
        wk.binary_erosion,
        wk.binary_dilation,
        wk.binary_fill_holes,
        wk.largest_connected_component,
    ):
        np.testing.assert_array_equal(function(odd), function(even))


def test_connectivity_must_exist():
    for connectivity in (-1, 0, 4):
        with pytest.raises(ValueError, match="connectivity must be 1, 2, or 3"):
            wk.binary_fill_holes(np.ones((3, 3, 3), bool), connectivity)


def test_inversion_refuses_a_negative_number_of_iterations():
    geometry = (np.zeros(3), np.eye(3), np.ones(3))
    with pytest.raises(ValueError, match="must not be negative"):
        wk.invert_displacement_map(np.ones((5, 5, 5)), *geometry, iterations=-1)
    with pytest.raises(ValueError, match="must not be negative"):
        wk.invert_displacement_field(np.ones((5, 5, 5, 3)), *geometry, iterations=-1)


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("kind", ["map", "field"])
@pytest.mark.parametrize("tilt", [0, 15, 30, 44, 60])
def test_inversion_is_accurate_on_uneven_grids_with_swapped_axes(kind, axis, tilt):
    """The residual is in voxels of the axis it is along."""
    shape, spacing = (30, 32, 28), np.array([10.0, 1.0, 1.0])
    # voxel axis 0 runs along physical axis 1, and the other way round
    direction = np.array([[0.0, 1, 0], [1, 0, 0], [0, 0, 1]])
    c, s = np.cos(np.radians(tilt)), np.sin(np.radians(tilt))
    direction = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ direction
    offset = np.moveaxis(np.indices(shape), 0, -1) - np.array(shape) / 2
    field = np.zeros((*shape, 3))
    # up to two voxels
    size = 1 / np.abs(direction[axis] / spacing).max()
    field[..., axis] = 2 * size * np.exp(-(offset**2).sum(-1) / 50)
    geometry = (np.zeros(3), direction, spacing)
    if kind == "map":
        inverse = np.zeros_like(field)
        inverse[..., axis] = wk.invert_displacement_map(
            field[..., axis], *geometry, axis=axis
        )
    else:
        inverse = wk.invert_displacement_field(field, *geometry)
    there_and_back = wk.compose_transforms(
        shape, *geometry, [(inverse, *geometry), (field, *geometry)]
    )
    error = np.abs(there_and_back @ direction / spacing)
    assert error[2:-2, 2:-2, 2:-2].max() < 0.0101


def test_verbose_inversion_prints_through_python(capsys, monkeypatch):
    geometry = (np.zeros(3), np.eye(3), np.ones(3))
    dmap = np.full((7, 7, 7), 0.3)
    wk.invert_displacement_map(dmap, *geometry, verbose=True)
    assert "Iteration 0: mean error norm" in capsys.readouterr().out

    class Closed:
        def write(self, _text):
            raise BrokenPipeError("closed")

        def flush(self):
            pass

    monkeypatch.setattr(sys, "stdout", Closed())
    with pytest.raises(BrokenPipeError):
        wk.invert_displacement_map(dmap, *geometry, verbose=True)


@pytest.mark.parametrize(
    ("shape", "error", "match"),
    [
        ([2.9, 3, 3], ValueError, "whole numbers"),
        ([np.nan, 3, 3], ValueError, "whole numbers"),
        ([-1, 3, 3], ValueError, "non-negative"),
        ([1e6, 1e6, 1e6], MemoryError, "does not fit"),
        ([1e30, 1, 1], MemoryError, "does not fit"),
    ],
)
def test_output_shapes_must_be_possible(shape, error, match):
    geometry = (np.zeros(3), np.eye(3), np.ones(3))
    with pytest.raises(error, match=match):
        wk.compose_transforms(shape, *geometry, [])


def test_a_batch_beyond_the_last_frame_is_an_error():
    frames = np.zeros((2, 2, 2, 3), np.float32)
    for first in (3, 2**64 - 1):
        with pytest.raises(ValueError, match="past the last frame"):
            wk.correlated_frames(frames, first, np.ones((2, 2, 2, 1), bool))


@pytest.mark.parametrize("signs", list(itertools.product([1, -1], repeat=3)))
def test_hausdorff_distance_does_not_depend_on_the_sign_of_a_voxel_size(signs):
    rng = np.random.default_rng(3)
    a, b = (np.asfortranarray(rng.random((9, 8, 7)) > 0.95, float) for _ in "ab")
    size = np.array([1.0, 2.0, 3.5])

    def distance(spacing):
        geometry = (np.zeros(3), np.eye(3), spacing)
        return wk.compute_hausdorff_distance(a, *geometry, b, *geometry)

    points_a, points_b = (np.argwhere(mask) * size for mask in (a, b))
    apart = np.linalg.norm(points_a[:, None] - points_b, axis=-1)
    expected = (apart.min(axis=1).mean() + apart.min(axis=0).mean()) / 2
    assert distance(size * signs) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("spread", [0, 1, 20])
def test_a_brain_mask_of_an_almost_constant_image(spread):
    """Its values are too close together for the bins of a histogram."""
    data = np.full((8, 8, 8), 100, np.float32)
    for i in range(spread):
        data[i % 8, i // 8, 0] += (i + 1) * np.spacing(np.float32(100))
    assert create_brain_mask(data).all()


def test_affines_are_not_written_if_a_folder_is_missing(tmp_path):
    paths = [tmp_path / "a.txt", tmp_path / "missing" / "b.txt"]
    with pytest.raises(FileNotFoundError, match="folder does not exist"):
        write_affines(paths, np.stack([np.eye(4)] * 2), "ants")
    assert list(tmp_path.iterdir()) == []
