"""MEDIC on long runs: what is held in memory, and that saving it is exact."""

import tracemalloc

import nibabel as nib
import numpy as np
import pytest

from warpkit import _svd_filter
from warpkit.concurrency import cpu_limit
from warpkit.debug import DebugOptions
from warpkit.distortion import medic
from warpkit.unwrap import (
    compute_field_maps,
    unwrap_and_compute_field_maps,
    unwrap_phases,
)
from warpkit.utilities import (
    displacement_maps_to_field_maps,
    field_maps_to_displacement_maps,
    invert_displacement_maps,
    reconstruct_displacement_and_field_maps,
)


def _repeated(images, repeats):
    """Return smaller images in memory with the frames repeated."""
    return [
        nib.Nifti1Image(
            np.tile(np.asarray(img.dataobj)[::2, ::2], (1, 1, 1, repeats)), img.affine
        )
        for img in images
    ]


def test_medic_holds_little_more_than_the_unwrapped_phase(test_data):
    """Each frame adds one float32 volume per echo and its mask to the peak."""
    peaks, sizes = [], []
    for repeats in (1, 3):
        phase = _repeated(test_data["phase"], repeats)
        mag = _repeated(test_data["mag"], repeats)
        tracemalloc.start()
        try:
            medic(phase, mag, test_data["tes"], 0.05, "j", n_cpus=1)
            peaks.append(tracemalloc.get_traced_memory()[1])
        finally:
            tracemalloc.stop()
        sizes.append(4 * np.prod(phase[0].shape))
    volumes_per_frame = (peaks[1] - peaks[0]) / (sizes[1] - sizes[0])
    assert volumes_per_frame < len(test_data["phase"]) + 0.75


@pytest.mark.parametrize("skip", [(), ("temporal",)])
@pytest.mark.parametrize("order", [[0, 1, 2], [2, 0, 1]])
def test_one_pass_gives_the_same_field_maps_as_two_steps(test_data, order, skip):
    phase, mag = ([test_data[k][i] for i in order] for k in ("phase", "mag"))
    tes = [test_data["tes"][i] for i in order]
    frames, options = [4, 1, 7], DebugOptions(save=(), skip=skip)

    unwrapped, masks = unwrap_phases(phase, mag, tes, frames=frames, debug=options)
    chosen = [
        nib.Nifti1Image(np.asarray(m.dataobj)[..., frames], m.affine, m.header)
        for m in mag
    ]
    expected = compute_field_maps(
        unwrapped, masks, chosen, tes, border_filt=(1, 2), svd_filt=3
    )
    result = unwrap_and_compute_field_maps(
        phase, mag, tes, border_filt=(1, 2), svd_filt=3, frames=frames, debug=options
    )

    np.testing.assert_array_equal(result.dataobj, expected.dataobj)
    np.testing.assert_array_equal(result.affine, expected.affine)
    assert result.header == expected.header


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("ped", ["j", "i-"])
def test_reconstruction_equals_its_separate_steps(dtype, ped):
    """Converting frame by frame changes nothing but the output's float32."""
    grid = np.indices((12, 11, 10)) - 5.0
    field = 30 * np.exp(-(grid**2).sum(0) / 12)
    data = np.stack([field, 0.5 * field, 0.8 * field + 3], axis=-1).astype(dtype)
    native = nib.Nifti1Image(data.copy(), np.diag([-2.0, 2.5, 3.0, 1.0]))

    displacement_maps, field_maps = reconstruct_displacement_and_field_maps(
        native, 0.05, ped
    )

    to_invert = field_maps_to_displacement_maps(native, 0.05, ped)
    expected = invert_displacement_maps(to_invert, ped, ignore_rotation=True)
    np.testing.assert_array_equal(displacement_maps.dataobj, expected.dataobj)
    expected = displacement_maps_to_field_maps(expected, 0.05, ped, flip_sign=True)
    np.testing.assert_array_equal(
        field_maps.dataobj, np.asarray(expected.dataobj).astype(np.float32)
    )
    assert np.asarray(field_maps.dataobj).dtype == np.float32
    np.testing.assert_array_equal(native.dataobj, data)


def test_filtering_does_not_depend_on_the_block_size(monkeypatch):
    rng = np.random.default_rng(1)
    shape = (9, 8, 7, 12)
    data = rng.normal(0.0, 20.0, shape).astype(np.float32)
    masks = rng.choice(np.array([0, 1, 2], dtype=np.int8), size=shape)
    results = []
    for size in (1, 100, 1 << 22):
        monkeypatch.setattr(_svd_filter, "_BLOCK_SIZE", size)
        results.append(data.copy())
        _svd_filter.svd_filtering(results[-1], masks, 2.0, 12, (1, 5), 10)
    assert not np.array_equal(results[0], data)
    np.testing.assert_array_equal(results[0][masks == 0], data[masks == 0])
    for result in results[:-1]:
        np.testing.assert_allclose(result, results[-1], rtol=0, atol=1e-5)


def test_filtering_does_not_depend_on_the_thread_count():
    rng = np.random.default_rng(1)
    shape = (14, 13, 12, 12)
    data = rng.normal(0.0, 20.0, shape).astype(np.float32)
    masks = rng.choice(np.array([0, 1, 2], dtype=np.int8), size=shape)
    results = []
    for n_cpus in (1, 4):
        results.append(data.copy())
        with cpu_limit(n_cpus):
            _svd_filter.svd_filtering(results[-1], masks, 2.0, 12, (1, 5), 10)
    np.testing.assert_allclose(results[1], results[0], rtol=0, atol=1e-5)


def test_compute_field_maps_needs_4d_images():
    volume = nib.Nifti1Image(np.ones((4, 4, 4), dtype=np.float32), np.eye(4))
    with pytest.raises(ValueError, match="masks must have shape"):
        compute_field_maps([volume] * 2, volume, [volume] * 2, [10.0, 20.0])
