"""Raw-CT chunk reader, content inventory and normal-direction sampling."""

from __future__ import annotations

import json

import numpy as np
import pytest
from synthetic import array_volume, cylinder_mesh, radial_volume

from vesuvius_lab import ct_sampling as cs
from vesuvius_lab import tifxyz

GOOD_ZARRAY = {
    "zarr_format": 2,
    "shape": [20974, 6621, 6621],
    "chunks": [128, 128, 128],
    "dtype": "|u1",
    "fill_value": 0,
    "order": "C",
    "filters": None,
    "dimension_separator": "/",
    "compressor": None,
}


def test_parse_zarray_accepts_the_published_ct_layout():
    spec = cs.parse_zarray(json.dumps(GOOD_ZARRAY))
    assert spec == cs.ArraySpec((20974, 6621, 6621), (128, 128, 128))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"compressor": {"id": "blosc"}}, "compressor"),
        ({"filters": [{"id": "delta"}]}, "compressor/filters"),
        ({"dtype": "<u2"}, "dtype"),
        ({"order": "F"}, "order"),
        ({"dimension_separator": "."}, "dimension_separator"),
        ({"zarr_format": 3}, "zarr_format"),
        ({"shape": [10, 10]}, "3D"),
    ],
)
def test_parse_zarray_rejects_layouts_it_cannot_read_raw(change, message):
    with pytest.raises(cs.VolumeError, match=message):
        cs.parse_zarray(json.dumps({**GOOD_ZARRAY, **change}))


def test_read_box_matches_the_array_across_chunks_and_pads_outside_with_zeros():
    rng = np.random.default_rng(1)
    array = rng.integers(1, 255, size=(70, 50, 90), dtype=np.uint8)
    volume = array_volume(array, chunks=(32, 32, 32))
    assert np.array_equal(volume.read_box((5, 3, 20), (69, 47, 88)), array[5:69, 3:47, 20:88])
    box = volume.read_box((-4, -2, 80), (6, 5, 100))
    assert box.shape == (10, 7, 20)
    assert np.array_equal(box[4:, 2:, :10], array[:6, :5, 80:90])
    assert not box[:4].any() and not box[:, :2].any() and not box[:, :, 10:].any()
    assert not volume.read_box((200, 0, 0), (204, 4, 4)).any()
    with pytest.raises(ValueError, match="empty box"):
        volume.read_box((0, 0, 0), (0, 4, 4))


def test_absent_chunks_read_as_zeros_and_are_listed_in_the_inventory():
    array = np.full((64, 64, 64), 9, dtype=np.uint8)
    volume = array_volume(array, chunks=(32, 32, 32), absent={(0, 1, 0)})
    box = volume.read_box((0, 0, 0), (32, 64, 32))
    assert (box[:, :32] == 9).all() and not box[:, 32:].any()
    rows = volume.inventory()
    assert rows == [
        ["0/0/0", 32**3, rows[0][2]],
        ["0/1/0", 0, cs.ABSENT],
    ]
    digest = volume.inventory_digest()
    assert digest["chunks_read"] == 2 and digest["chunks_absent"] == 1 and digest["total_bytes"] == 32**3
    assert len(digest["sha256"]) == 64


def test_inventory_digest_depends_only_on_content_not_read_order():
    array = np.random.default_rng(2).integers(0, 255, size=(64, 64, 64), dtype=np.uint8)
    first, second = array_volume(array), array_volume(array)
    first.read_box((0, 0, 0), (64, 64, 64))
    second.read_box((32, 32, 32), (64, 64, 64))
    second.read_box((0, 0, 0), (64, 64, 64))
    assert first.inventory_digest() == second.inventory_digest()
    changed = array.copy()
    changed[1, 1, 1] ^= 1
    third = array_volume(changed)
    third.read_box((0, 0, 0), (64, 64, 64))
    assert third.inventory_digest()["sha256"] != first.inventory_digest()["sha256"]


def test_short_chunk_and_content_change_are_errors():
    spec = cs.ArraySpec((32, 32, 32), (32, 32, 32))
    with pytest.raises(cs.VolumeError, match="always full size"):
        cs.ChunkedVolume(spec, lambda index: b"\x00" * 100).read_box((0, 0, 0), (4, 4, 4))

    payloads = iter([bytes(32**3), bytes([1]) * 32**3])
    flaky = cs.ChunkedVolume(spec, lambda index: next(payloads), max_cached_chunks=1)
    flaky.read_box((0, 0, 0), (4, 4, 4))
    flaky._cache.clear()  # force a second fetch of the same chunk
    with pytest.raises(cs.VolumeError, match="changed between two reads"):
        flaky.read_box((0, 0, 0), (4, 4, 4))


def test_cache_is_bounded_and_refetched_chunks_must_match():
    array = np.random.default_rng(3).integers(0, 255, size=(32, 32, 128), dtype=np.uint8)
    volume = array_volume(array, chunks=(32, 32, 32), max_cached_chunks=2)
    for x0 in (0, 32, 64, 96, 0):
        assert np.array_equal(volume.read_box((0, 0, x0), (32, 32, x0 + 32)), array[:, :, x0 : x0 + 32])
    assert len(volume._cache) <= 2
    assert volume.calls.count((0, 0, 0)) == 2  # evicted, then fetched again and found identical
    with pytest.raises(cs.VolumeError, match="cache holds 2"):
        volume.read_box((0, 0, 0), (32, 32, 128))


def test_disk_cache_serves_repeat_reads_without_fetching(tmp_path):
    calls = []

    def fetch(index):
        calls.append(index)
        return None if index == (0, 0, 1) else bytes([7]) * 8

    cached = cs.disk_cached(fetch, tmp_path, array_uri="s3://bucket/a/0", zarray_sha256="a" * 64)
    assert cached((0, 0, 0)) == bytes([7]) * 8 and cached((0, 0, 1)) is None
    assert cached((0, 0, 0)) == bytes([7]) * 8 and cached((0, 0, 1)) is None
    assert calls == [(0, 0, 0), (0, 0, 1)]
    cache = next(tmp_path.iterdir())
    assert (cache / "0" / "0" / "0").read_bytes() == bytes([7]) * 8
    assert (cache / "0" / "0" / "1.absent").is_file()


def test_trilinear_is_exact_on_a_linear_field():
    z, y, x = np.meshgrid(np.arange(40), np.arange(40), np.arange(40), indexing="ij")
    volume = array_volume((x + 2 * y + 3 * z).astype(np.uint8), chunks=(16, 16, 16))
    rng = np.random.default_rng(4)
    px, py, pz = rng.uniform(0, 38.99, size=(3, 500))
    assert np.allclose(cs.sample_trilinear(volume, px, py, pz), px + 2 * py + 3 * pz, atol=1e-4)
    # integer coordinates return the voxel itself: voxel centres sit at integer coordinates
    assert cs.sample_trilinear(volume, np.array([5.0]), np.array([6.0]), np.array([7.0]))[0] == 5 + 12 + 21
    with pytest.raises(ValueError, match="finite"):
        cs.sample_trilinear(volume, np.array([np.nan]), np.array([0.0]), np.array([0.0]))
    assert cs.sample_trilinear(volume, np.zeros((0,)), np.zeros((0,)), np.zeros((0,))).shape == (0,)


def test_sample_layers_reads_the_sheet_profile_along_the_normal():
    volume = array_volume(radial_volume(sheets=(200.0,), half_thickness=3.0), chunks=(32, 32, 32))
    mesh = cylinder_mesh(200.0, 16, 4, 8)
    patch = tifxyz.pixel_surface(
        mesh, (0, 40), (0, 100), normal_convention="row_cross_col", pixel_convention="node"
    )
    offsets = np.arange(-8, 9)
    layers = cs.sample_layers(volume, patch.points, patch.normals, patch.valid, offsets, tile=32)
    assert layers.shape == (17, 40, 100) and layers.dtype == np.uint8
    profile = layers.reshape(17, -1).mean(axis=1)
    # on the sheet (|offset| <= 2) the value is tissue; well off it (|offset| >= 5) it is air
    assert (profile[np.abs(offsets) <= 2] > 125).all() and (profile[np.abs(offsets) >= 5] < 60).all()
    # layer order follows the offsets: reversing them reverses the stack exactly
    flipped = cs.sample_layers(volume, patch.points, patch.normals, patch.valid, offsets[::-1], tile=32)
    assert np.array_equal(flipped, layers[::-1])
    # tiling does not change the result
    assert np.array_equal(
        cs.sample_layers(volume, patch.points, patch.normals, patch.valid, offsets, tile=7), layers
    )


def test_sample_layers_leaves_invalid_pixels_zero_and_checks_shapes():
    volume = array_volume(np.full((40, 40, 40), 200, dtype=np.uint8), chunks=(16, 16, 16))
    points = np.full((3, 6, 6), 20.0, dtype=np.float32)
    normals = np.zeros((3, 6, 6), dtype=np.float32)
    normals[2] = 1.0
    valid = np.ones((6, 6), dtype=bool)
    valid[2:4, 2:4] = False
    layers = cs.sample_layers(volume, points, normals, valid, [-1.0, 0.0, 1.0])
    assert (layers[:, valid] == 200).all() and not layers[:, ~valid].any()
    assert not cs.sample_layers(volume, points, normals, np.zeros((6, 6), dtype=bool), [0.0]).any()
    with pytest.raises(ValueError, match="expected points/normals"):
        cs.sample_layers(volume, points, normals[:, :5], valid, [0.0])
    with pytest.raises(ValueError, match="offsets"):
        cs.sample_layers(volume, points, normals, valid, [])


def test_a_sparse_lattice_over_a_large_surface_is_read_in_small_boxes(monkeypatch):
    """Profiles on a coarse lattice put neighbouring samples many voxels apart. One read box
    around a whole lattice tile would be most of the scan; the sampler must split instead."""
    array = np.full((96, 600, 600), 77, dtype=np.uint8)
    volume = array_volume(array, chunks=(32, 32, 32), max_cached_chunks=40)
    boxes = []
    real = volume.read_box

    def spy(low, high):
        boxes.append(int(np.prod([b - a for a, b in zip(low, high)])))
        return real(low, high)

    monkeypatch.setattr(volume, "read_box", spy)
    monkeypatch.setattr(cs, "BLOCK_VOXEL_BUDGET", 64 * 64 * 64)
    # a 12 x 12 lattice of columns 48 voxels apart: 528 x 528 voxels of surface in one "tile"
    rows, cols = np.meshgrid(np.arange(12) * 48.0 + 20, np.arange(12) * 48.0 + 20, indexing="ij")
    points = np.stack([cols, rows, np.full(rows.shape, 48.0)]).astype(np.float32)
    normals = np.zeros_like(points)
    normals[2] = 1.0
    offsets = np.arange(-30, 31)
    layers = cs.sample_layers(volume, points, normals, np.ones(rows.shape, dtype=bool), offsets, tile=64)
    assert layers.shape == (61, 12, 12) and (layers == 77).all()
    assert len(boxes) > 1 and max(boxes) <= 64 * 64 * 64  # never the 530 x 530 x 62 box of the whole tile
    # splitting does not change values: the same samples in one box agree
    monkeypatch.setattr(cs, "BLOCK_VOXEL_BUDGET", 10**12)
    whole = array_volume(array, chunks=(32, 32, 32), max_cached_chunks=4096)
    assert np.array_equal(cs.sample_layers(whole, points, normals, np.ones(rows.shape, dtype=bool), offsets, tile=64), layers)


def test_cache_separates_volume_level_metadata_and_absence(tmp_path):
    def cached(uri, digest, value):
        return cs.disk_cached(lambda index: value, tmp_path, array_uri=uri, zarray_sha256=digest)(
            (0, 0, 0)
        )

    assert cached("s3://bucket/A/0", "a" * 64, None) is None
    assert cached("s3://bucket/B/0", "a" * 64, b"B") == b"B"
    assert cached("s3://bucket/A/0", "b" * 64, b"C") == b"C"
    assert cached("s3://bucket/A/0", "a" * 64, b"wrong") is None


def test_measured_support_requires_every_positive_weight_corner():
    vol = array_volume(np.zeros((4, 4, 4), np.uint8), chunks=(2, 2, 2), absent={(0, 0, 1)})
    x = np.array([1.0, 1.000001, 0.0, -0.000001, 3.0])
    _, supported = cs.sample_trilinear(
        vol, x, np.array([0.0, 0.0, 0.0, 0.0, 3.0]), np.zeros(5), with_support=True
    )
    assert supported.tolist() == [True, False, True, False, True]
