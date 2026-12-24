"""``FrameReader`` gives the frames nibabel does, decompressing a file only once."""

import gzip
from concurrent.futures import ThreadPoolExecutor
from gzip import BadGzipFile

import nibabel as nib
import numpy as np
import pytest
from numpy.testing import assert_array_equal

from warpkit import _dataobj
from warpkit._dataobj import FrameReader

N_FRAMES = 9


def _save(path, scaled=False, shape=(7, 6, 5, N_FRAMES)) -> nib.Nifti1Image:
    data = np.random.default_rng(0).integers(0, 3000, shape).astype(np.int16)
    img = nib.Nifti1Image(data, np.eye(4))
    if scaled:
        img.header.set_slope_inter(0.25, -3)
    img.to_filename(path)
    return nib.Nifti1Image.from_filename(path)


@pytest.fixture
def opened(monkeypatch):
    """The gzipped files opened by the reader."""
    files = []

    class Recorded(gzip.GzipFile):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            files.append(self)

    monkeypatch.setattr(_dataobj.gzip, "GzipFile", Recorded)
    return files


@pytest.mark.parametrize("order", ["forward", "shuffled", "backward"])
@pytest.mark.parametrize("scaled", [False, True])
@pytest.mark.parametrize("extension", [".nii", ".nii.gz", ".nii.GZ"])
def test_frames_are_the_ones_nibabel_reads(extension, scaled, order, tmp_path, opened):
    img = _save(tmp_path / f"a{extension}", scaled)
    frames = list(range(N_FRAMES))
    if order == "shuffled":
        np.random.default_rng(1).shuffle(frames)
    elif order == "backward":
        frames.reverse()
    reader = FrameReader(img.dataobj)
    for i in frames:
        expected = np.asarray(img.dataobj[..., i])
        frame = reader.read(i)
        assert frame.dtype == expected.dtype
        assert_array_equal(frame, expected)
    # once, whatever the order, and closed after the last frame
    assert [file.closed for file in opened] == [True] * (extension != ".nii")
    assert not reader._passed


def test_threads_share_a_file(tmp_path, opened):
    img = _save(tmp_path / "a.nii.gz", shape=(7, 6, 5, 200))
    reader = FrameReader(img.dataobj)
    with ThreadPoolExecutor(8) as pool:
        frames = list(pool.map(reader.read, range(200)))
    assert_array_equal(np.stack(frames, axis=-1), np.asarray(img.dataobj))
    assert len(opened) == 1


def test_frame_can_be_read_again(tmp_path):
    img = _save(tmp_path / "a.nii.gz")
    reader = FrameReader(img.dataobj)
    for i in (0, 1, 0, 5, 5, 8, 8, 2, 3, 8):
        assert_array_equal(reader.read(i), np.asarray(img.dataobj[..., i]))


def test_3d_image_is_one_frame(tmp_path, opened):
    img = _save(tmp_path / "a.nii.gz", shape=(7, 6, 5))
    assert_array_equal(FrameReader(img.dataobj).read(0), np.asarray(img.dataobj))
    assert [file.closed for file in opened] == [True]


@pytest.mark.parametrize("fault", ["no checksum", "wrong checksum"])
def test_damaged_end_is_an_error(fault, tmp_path):
    """Every voxel can be read, and only the end of the file tells."""
    path = tmp_path / "a.nii.gz"
    img = _save(path)
    data = bytearray(path.read_bytes())
    if fault == "no checksum":
        del data[-8:]
    else:
        data[-6] ^= 1
    path.write_bytes(data)
    reader = FrameReader(img.dataobj)
    for i in range(N_FRAMES - 1):
        reader.read(i)
    with pytest.raises(BadGzipFile, match=r"a\.nii\.gz is damaged"):
        reader.read(N_FRAMES - 1)


def test_file_is_closed_before_the_last_frame(tmp_path, opened):
    img = _save(tmp_path / "a.nii.gz")
    with FrameReader(img.dataobj) as reader:
        reader.read(2)
        assert [file.closed for file in opened] == [False]
    assert [file.closed for file in opened] == [True]
    assert not reader._passed
    # and can be opened again
    assert_array_equal(reader.read(4), np.asarray(img.dataobj[..., 4]))
    reader.close()


def test_loaded_image():
    data = np.random.default_rng(0).normal(size=(4, 3, 2, 5))
    reader = FrameReader(nib.Nifti1Image(data, np.eye(4)).dataobj)
    assert_array_equal(reader.read(3), data[..., 3])


def test_damaged_middle_is_an_error(tmp_path):
    path = tmp_path / "a.nii.gz"
    img = _save(path)
    data = bytearray(path.read_bytes())
    middle = len(data) // 2
    data[middle : middle + 50] = bytes(50)
    path.write_bytes(data)
    reader = FrameReader(img.dataobj)
    with pytest.raises(BadGzipFile, match=r"a\.nii\.gz is damaged"):
        for i in range(N_FRAMES):
            reader.read(i)


def test_truncated_file_is_an_error(tmp_path):
    path = tmp_path / "a.nii.gz"
    img = _save(path)
    path.write_bytes(path.read_bytes()[:-400])
    reader = FrameReader(img.dataobj)
    with pytest.raises(BadGzipFile, match=r"a\.nii\.gz is damaged"):
        for i in range(N_FRAMES):
            reader.read(i)


@pytest.mark.parametrize("shape", [(7, 6, 5), (7, 6, 5, N_FRAMES)])
def test_truncated_uncompressed_file_is_named(tmp_path, shape):
    path = tmp_path / "a.nii"
    img = _save(path, shape=shape)
    path.write_bytes(path.read_bytes()[:-400])
    with pytest.raises(ValueError, match=r"cannot read .*a\.nii: "):
        FrameReader(img.dataobj).read(N_FRAMES - 1 if len(shape) > 3 else 0)


def test_system_error_is_not_reworded(tmp_path):
    path = tmp_path / "a.nii"
    img = _save(path)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        FrameReader(img.dataobj).read(0)
