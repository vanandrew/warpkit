"""What output files say about themselves, and what odd input headers lead to."""

import logging

import nibabel as nib
import numpy as np
import pytest
from nibabel.nifti1 import Nifti1Extension

from warpkit._warp_formats import _warn_if_sheared
from warpkit.scripts.apply_warp import apply_warp
from warpkit.scripts.compute_jacobian import compute_jacobian
from warpkit.scripts.convert_fieldmap import convert_fieldmap
from warpkit.scripts.convert_warp import convert_warp
from warpkit.unwrap import compute_field_maps
from warpkit.utilities import (
    compose_transforms,
    compute_hausdorff_distance,
    compute_jacobian_determinant,
    displacement_map_to_field,
    invert_displacement_field,
    invert_displacement_maps,
    resample_image,
)
from warpkit.utilities import convert_warp as convert_field

SHAPE = (8, 9, 7)
AFFINE = np.diag([2.0, 2.0, 2.0, 1.0])
AFNI, COMMENT = 4, 6
MAP = np.random.default_rng(0).normal(0, 0.2, SHAPE).astype(np.float32)


def _save(path, data, affine=AFFINE, **fields):
    """Save an image whose header describes its values in every way there is."""
    img = nib.Nifti1Image(data, affine)
    img.header.set_xyzt_units("mm", "sec")
    img.header.extensions.append(Nifti1Extension(AFNI, b"<AFNI_attributes/>"))
    img.header.extensions.append(Nifti1Extension(COMMENT, b"a comment"))
    described = {
        **{"cal_min": 3000, "cal_max": 8000, "descrip": b"mine", "aux_file": b"aux"},
        **{"toffset": 5, "slice_duration": 3, "slice_code": 1, "slice_end": 2},
    }
    for name, value in {**described, **fields}.items():
        img.header[name] = value
    img.to_filename(path)
    return path


def _codes(img):
    return [extension.get_code() for extension in img.header.extensions]


@pytest.mark.parametrize("interpolation", ["linear", "nearest"])
def test_resampled_images_describe_the_input_not_the_reference(tmp_path, interpolation):
    data = np.arange(np.prod(SHAPE) * 2, dtype=np.int16).reshape(*SHAPE, 2)
    bold = _save(
        tmp_path / "bold.nii", data, descrip=b"bold", cal_min=1, cal_max=2, toffset=7
    )
    reference = _save(tmp_path / "ref.nii", MAP, intent_code=5)
    still = _save(tmp_path / "map.nii", MAP)
    result = apply_warp(
        input=bold,
        transform=[still],
        transform_type="map",
        phase_encoding_axis="j",
        reference=reference,
        output=tmp_path / "out.nii",
        interpolation=interpolation,
    )
    img = nib.Nifti1Image.from_filename(result.output)
    header = img.header
    assert _codes(img) == []
    assert (header["cal_min"], header["cal_max"], header["toffset"]) == (1, 2, 7)
    assert header["descrip"] == b"bold"
    assert header["intent_code"] == 0
    assert header["slice_duration"] == header["slice_code"] == header["slice_end"] == 0


def test_resampled_images_keep_what_their_own_header_says(tmp_path):
    bold = _save(tmp_path / "bold.nii", MAP, intent_code=1002)
    apply_warp(
        input=bold,
        transform=[bold],
        transform_type="map",
        phase_encoding_axis="j",
        output=tmp_path / "out.nii",
    )
    img = nib.Nifti1Image.from_filename(tmp_path / "out.nii")
    # AFNI's extension holds the range of the values, which is another one now
    assert _codes(img) == [COMMENT]
    assert img.header["intent_code"] == 1002
    assert img.header["descrip"] == b"mine"


@pytest.mark.parametrize("n_frames", [1, 2])
@pytest.mark.parametrize("command", ["jacobian", "field", "invert", "fieldmap"])
def test_converted_images_do_not_describe_the_input(tmp_path, command, n_frames):
    source = [_save(tmp_path / f"map{i}.nii", MAP) for i in range(n_frames)]
    output = [tmp_path / "out.nii"]
    if command == "jacobian":
        compute_jacobian(input=source, output=output, from_type="map", axis="j")
    elif command == "fieldmap":
        convert_fieldmap(
            input=source,
            output=output,
            from_type="map",
            to_type="fieldmap",
            total_readout_time=0.05,
            phase_encoding_direction="j",
        )
    else:
        convert_warp(
            input=source,
            output=output,
            from_type="map",
            to_type="field" if command == "field" else None,
            axis="j",
            invert=command == "invert",
        )
    img = nib.Nifti1Image.from_filename(output[0])
    assert _codes(img) == []
    assert img.header["cal_max"] == img.header["cal_min"] == 0
    assert img.header["descrip"] == b""
    assert nib.Nifti1Image.from_filename(source[0]).header["cal_max"] == 8000


def test_library_results_do_not_describe_the_input(tmp_path):
    img = nib.Nifti1Image.from_filename(_save(tmp_path / "map.nii", MAP))
    still = displacement_map_to_field(img)
    labels = nib.Nifti1Image(np.ones(SHAPE, np.int16), AFFINE)
    series = nib.Nifti1Image(MAP[..., None], AFFINE, img.header)
    masks = nib.Nifti1Image(np.ones(series.shape, np.int8), AFFINE)
    results = [
        still,
        resample_image(img, img, still),
        resample_image(img, labels, still, "nearest"),
        compute_field_maps([series] * 2, masks, [series] * 2, [1.0, 2.0]),
    ]
    for result in results:
        assert _codes(result) == []
        assert result.header["cal_max"] == 0
    # the caller's own image stays as it was
    assert _codes(img) == [AFNI, COMMENT]


@pytest.mark.parametrize(
    ("offset", "value", "tr", "unit"),
    [
        (92, np.float32(-1), 0, "sec"),  # pixdim[4]
        (123, np.uint8(7), 1, "unknown"),  # xyzt_units: no such unit of length
        (123, np.uint8(255), 1, "unknown"),
    ],
)
def test_odd_time_steps_and_units_are_unknown(tmp_path, offset, value, tr, unit):
    path = _save(tmp_path / "bold.nii", np.stack([MAP, MAP], -1))
    with open(path, "r+b") as file:
        file.seek(offset)
        file.write(value.tobytes())
    apply_warp(
        input=path,
        transform=[path],
        transform_type="map",
        phase_encoding_axis="j",
        output=tmp_path / "resampled.nii",
    )
    convert_warp(input=[path], output=[tmp_path / "field.nii"], from_type="map")
    for name in ("resampled.nii", "field.nii"):
        header = nib.Nifti1Image.from_filename(tmp_path / name).header
        assert header["pixdim"][4] == tr
    header = nib.Nifti1Image.from_filename(tmp_path / "resampled.nii").header
    assert header.get_xyzt_units()[1] == unit


def test_a_sheared_affine_gives_a_warning(caplog):
    still = nib.Nifti1Image(np.zeros((*SHAPE, 3), np.float32), AFFINE)
    straight = nib.Nifti1Image(MAP, AFFINE)

    def warnings(affine):
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            resample_image(straight, nib.Nifti1Image(MAP, affine), still)
        return [r.getMessage() for r in caplog.records]

    sheared = AFFINE.copy()
    sheared[0, 1] = 0.2
    (message,) = warnings(sheared)
    assert "sheared" in message and str(SHAPE) in message
    # rotated, flipped and rounded affines are not sheared
    turn = np.array([[0.8, -0.6, 0, 1], [0.6, 0.8, 0, 2], [0, 0, 1, 3], [0, 0, 0, 1]])
    for affine in (turn @ AFFINE, turn @ np.diag([-2, 2, 3, 1]), AFFINE):
        assert not warnings(affine.astype(np.float32))


@pytest.mark.parametrize(
    ("shape", "warns"), [((200, 20, 9), True), ((20, 200, 9), False)]
)
def test_the_shear_warning_is_about_the_grid_used(caplog, shape, warns):
    """The first voxel axis leads anterior: which voxels move depends on the order."""
    affine = np.array([[0, 2, 0, 0], [2, 0.004, 0, 0], [0, 0, 2, 0], [0, 0, 0, 1.0]])
    img = nib.Nifti1Image(np.zeros(shape, np.float32), affine)
    still = nib.Nifti1Image(np.zeros((*shape, 3), np.float32), affine)
    # an image of x positions shows where the voxels are taken to be
    x = np.arange(-20.0, 440, 2)
    corner = np.diag([2.0, 2, 2, 1])
    corner[:3, 3] = -20
    ramp = np.broadcast_to(x[:, None, None], (230, 230, 30)).astype(np.float32)
    _warn_if_sheared.cache_clear()
    with caplog.at_level(logging.WARNING):
        sampled = resample_image(img, nib.Nifti1Image(ramp, corner), still, "linear")
    moved = np.abs(sampled.get_fdata() - 2 * np.arange(shape[1])[:, None]).max()
    # the limit is 0.05 voxel
    assert (moved > 0.1) == warns
    assert bool(caplog.records) == warns


@pytest.mark.parametrize(
    "use",
    [
        lambda field, img: invert_displacement_maps(field, "j"),
        lambda field, img: invert_displacement_field(field),
        lambda field, img: compute_jacobian_determinant(field),
        lambda field, img: compose_transforms(img, [np.eye(4)]),
        lambda field, img: compute_hausdorff_distance(img, img),
    ],
)
def test_all_kernels_warn_about_shear_once(caplog, use):
    affine = AFFINE.copy()
    affine[0, 1] = 0.4
    field = nib.Nifti1Image(np.zeros((*SHAPE, 3), np.float32), affine)
    img = nib.Nifti1Image(np.ones(SHAPE, np.float32), affine)
    _warn_if_sheared.cache_clear()
    with caplog.at_level(logging.WARNING):
        use(field, img)
        use(field, img)
    assert ["sheared" in r.getMessage() for r in caplog.records] == [True]


def test_fsl_fields_do_not_need_a_valid_unused_qform():
    img = nib.Nifti1Image(MAP, AFFINE)
    img.header["qform_code"] = 1
    img.header["quatern_b"] = img.header["quatern_c"] = 0.8
    displacement_map_to_field(img, format="fsl")
    img.header["pixdim"][0] = -1
    with pytest.raises(ValueError, match="disagree about left and right"):
        displacement_map_to_field(img, format="fsl")


@pytest.mark.parametrize("to_field", [True, False])
def test_fsl_fields_need_an_unambiguous_header(to_field):
    """FSL's coordinates depend on whether left is on the left."""
    data = MAP if to_field else np.zeros((*SHAPE, 3), np.float32)
    img = nib.Nifti1Image(data, AFFINE)
    img.set_sform(np.diag([-2.0, 2, 2, 1]), 1)
    img.set_qform(AFFINE, 1)
    with pytest.raises(ValueError, match="disagree about left and right"):
        if to_field:
            displacement_map_to_field(img, format="fsl")
        else:
            convert_field(img, "itk", "fsl")
    if to_field:
        displacement_map_to_field(img, format="ants")
    else:
        convert_field(img, "itk", "ants")
