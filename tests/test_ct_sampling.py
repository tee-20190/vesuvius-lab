"""Raw-CT chunk reader, content inventory and normal-direction sampling."""

from __future__ import annotations

import hashlib
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from types import SimpleNamespace

import httpx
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


def test_sample_layers_prefetch_workers_bit_identical_and_disk_cached(tmp_path):
    rng = np.random.default_rng(42)
    array = rng.integers(1, 255, size=(128, 256, 256), dtype=np.uint8)
    absent = {(0, 1, 2), (2, 3, 1), (1, 0, 3), (3, 2, 2)}
    mesh = cylinder_mesh(90.0, 16, 6, 8, centre=(128.0, 128.0), z0=16.0)
    patch = tifxyz.pixel_surface(
        mesh, (0, 64), (0, 96), normal_convention="row_cross_col", pixel_convention="node"
    )
    offsets = np.arange(-6, 7, dtype=np.float64)

    vol1 = array_volume(array, chunks=(32, 32, 32), absent=absent, workers=1)
    vol8 = array_volume(array, chunks=(32, 32, 32), absent=absent, workers=8)
    vol16 = array_volume(array, chunks=(32, 32, 32), absent=absent, workers=16)

    s1, m1 = cs.sample_layers(
        vol1, patch.points, patch.normals, patch.valid, offsets, tile=19, with_support=True, prefetch_workers=1
    )
    s8, m8 = cs.sample_layers(
        vol8, patch.points, patch.normals, patch.valid, offsets, tile=19, with_support=True, prefetch_workers=8
    )
    s16, m16 = cs.sample_layers(
        vol16, patch.points, patch.normals, patch.valid, offsets, tile=19, with_support=True, prefetch_workers=16
    )

    assert s1.max() > 0 and m1.any()
    assert np.array_equal(s1, s8) and np.array_equal(s1, s16)
    assert np.array_equal(m1, m8) and np.array_equal(m1, m16)
    assert vol1.inventory_digest() == vol8.inventory_digest() == vol16.inventory_digest()

    req = cs.required_chunks_for_surface(vol1.spec, patch.points, patch.normals, patch.valid, offsets, tile=19)
    inv_keys = {tuple(int(p) for p in row[0].split("/")) for row in vol1.inventory()}
    assert len(req) >= 8 and set(req) == inv_keys and len(req) == len(inv_keys)

    # Repeat sampling on warm RAM cache achieves 100% cache hit rate with 0 remote fetches
    before = vol16.stats()
    s16_again, m16_again = cs.sample_layers(
        vol16, patch.points, patch.normals, patch.valid, offsets, tile=19, with_support=True, prefetch_workers=16
    )
    delta_ram = vol16.stats_delta(before)
    assert np.array_equal(s16_again, s1) and np.array_equal(m16_again, m1)
    assert delta_ram["remote_fetches"] == 0 and delta_ram["cache_hit_rate"] == 1.0
    assert delta_ram["prefetch_ram_hits"] == len(req)

    # Cold RAM + warm disk cache serves 100% from disk with bit-identical output
    base_cold = array_volume(array, chunks=(32, 32, 32), absent=absent)
    cached_fetch_1 = cs.disk_cached(
        base_cold._fetch, tmp_path / "cache", array_uri="s3://bucket/scroll/0", zarray_sha256="b" * 64
    )
    vol_disk_fill = cs.ChunkedVolume(base_cold.spec, cached_fetch_1, workers=8)
    sd1, md1 = cs.sample_layers(
        vol_disk_fill, patch.points, patch.normals, patch.valid, offsets, tile=19, with_support=True, prefetch_workers=8
    )
    assert np.array_equal(sd1, s1) and np.array_equal(md1, m1)
    assert vol_disk_fill.stats()["remote_fetches"] == len(req)
    assert vol_disk_fill.stats()["disk_hits"] == 0

    def fail_remote(_index):
        raise AssertionError("warm disk cache must not call upstream fetcher")

    cached_fetch_2 = cs.disk_cached(
        fail_remote, tmp_path / "cache", array_uri="s3://bucket/scroll/0", zarray_sha256="b" * 64
    )
    vol_disk_hit = cs.ChunkedVolume(base_cold.spec, cached_fetch_2, workers=8)
    sd2, md2 = cs.sample_layers(
        vol_disk_hit, patch.points, patch.normals, patch.valid, offsets, tile=19, with_support=True, prefetch_workers=8
    )
    assert np.array_equal(sd2, s1) and np.array_equal(md2, m1)
    assert vol_disk_hit.inventory_digest() == vol1.inventory_digest()
    disk_stats = vol_disk_hit.stats()
    assert disk_stats["remote_fetches"] == 0 and disk_stats["disk_hits"] == len(req)
    assert disk_stats["cache_hit_rate"] == 1.0


def test_sample_layers_wave_prefetch_under_tight_ram_capacity_is_bit_identical():
    rng = np.random.default_rng(7)
    array = rng.integers(0, 255, size=(64, 160, 160), dtype=np.uint8)
    yy, xx = np.meshgrid(np.arange(16, 144, dtype=np.float32), np.arange(16, 144, dtype=np.float32), indexing="ij")
    points = np.stack([xx, yy, np.full_like(xx, 32.0)], axis=0)
    normals = np.zeros_like(points)
    normals[2] = 1.0
    valid = np.ones(xx.shape, dtype=bool)
    offsets = np.array([-4.0, 0.0, 4.0])

    # Surface touches 2*4*4 = 32 chunks total, while RAM cache holds only 10 chunks at a time.
    vol1 = array_volume(array, chunks=(32, 32, 32), max_cached_chunks=10, workers=1)
    vol8 = array_volume(array, chunks=(32, 32, 32), max_cached_chunks=10, workers=8)
    s1 = cs.sample_layers(vol1, points, normals, valid, offsets, tile=16, prefetch_workers=1)
    s8 = cs.sample_layers(vol8, points, normals, valid, offsets, tile=16, prefetch_workers=8)
    assert np.array_equal(s1, s8)
    assert vol1.inventory_digest() == vol8.inventory_digest()
    assert len(vol8._cache) <= 10
    assert vol8.stats()["prefetch_batches"] > 1


def test_prefetch_chunks_warms_disk_cache_when_exceeding_ram_capacity(tmp_path):
    array = np.random.default_rng(11).integers(1, 255, size=(32, 32, 192), dtype=np.uint8)
    base = array_volume(array, chunks=(32, 32, 32))
    cached_fetch = cs.disk_cached(
        base._fetch, tmp_path / "overflow_cache", array_uri="s3://bucket/x/0", zarray_sha256="c" * 64
    )
    vol = cs.ChunkedVolume(base.spec, cached_fetch, max_cached_chunks=2, workers=4)
    all_six = [(0, 0, cx) for cx in range(6)]
    res = vol.prefetch_chunks(all_six, workers=4)
    assert res["requested"] == 6 and res["loaded"] == 2 and res["disk_warmed"] == 4
    assert len(vol._cache) <= 2
    assert len(base.calls) == 6  # all 6 fetched concurrently, 4 warmed directly to disk

    # Subsequent reads hit RAM or disk cache with ZERO additional upstream calls
    for cx in range(6):
        box = vol.read_box((0, 0, cx * 32), (32, 32, (cx + 1) * 32))
        assert np.array_equal(box, array[:, :, cx * 32 : (cx + 1) * 32])
    assert len(base.calls) == 6


def test_disk_cached_concurrent_atomic_writes_and_single_flight(tmp_path):
    calls: list[cs.ChunkIndex] = []
    calls_lock = threading.Lock()
    payloads = {
        (0, 0, i): (None if i % 3 == 0 else bytes([i + 1]) * 64)
        for i in range(8)
    }

    def slow_fetch(index: cs.ChunkIndex) -> bytes | None:
        time.sleep(0.01)
        with calls_lock:
            calls.append(index)
        return payloads[index]

    cached = cs.disk_cached(
        slow_fetch, tmp_path / "atomic", array_uri="s3://bucket/z/0", zarray_sha256="d" * 64
    )
    work = [(0, 0, i % 8) for i in range(128)]
    with ThreadPoolExecutor(max_workers=16) as pool:
        results = list(pool.map(cached, work))

    for index, got in zip(work, results):
        assert got == payloads[index]
    # Single-flight per-key lock coalesces all 16 colliding requests per key into 1 upstream fetch
    assert sorted(calls) == sorted(payloads.keys())
    # No leftover temporary files remain anywhere inside cache_dir
    leftovers = [p for p in (tmp_path / "atomic").rglob("*.tmp.*")]
    assert leftovers == []


def test_http_s3_chunk_fetcher_retries_maps_404_rejects_403_and_handles_concurrency():
    assert (
        cs._s3_uri_to_https_base(
            "s3://vesuvius-challenge-open-data/PHerc0846A/volumes/v.zarr/0",
            {"anon": True, "client_kwargs": {"region_name": "us-east-1"}},
        )
        == "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0846A/volumes/v.zarr/0"
    )
    assert (
        cs._s3_uri_to_https_base(
            "s3://bucket.with.dots/prefix/0",
            {"anon": True, "client_kwargs": {"region_name": "us-east-1"}},
        )
        == "https://s3.us-east-1.amazonaws.com/bucket.with.dots/prefix/0"
    )
    assert cs._s3_uri_to_https_base("s3://bucket/prefix/0", {"anon": False}) is None
    assert (
        cs._s3_uri_to_https_base(
            "s3://bucket/prefix/0",
            {"anon": True, "client_kwargs": {"endpoint_url": "http://localhost:9000"}},
        )
        is None
    )

    attempts: dict[str, int] = {}
    attempts_lock = threading.Lock()
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        key = "/".join(request.url.path.split("/")[-3:])
        with attempts_lock:
            n = attempts.get(key, 0) + 1
            attempts[key] = n
        if key == "0/1/2":
            if n == 1:
                return httpx.Response(503, headers={"Retry-After": "0.5"})
            if n == 2:
                return httpx.Response(500)
            return httpx.Response(200, content=b"ok-after-503")
        if key == "0/1/3":
            if n == 1:
                raise httpx.ReadTimeout("simulated timeout", request=request)
            return httpx.Response(200, content=b"ok-after-timeout")
        if key == "9/9/9":
            return httpx.Response(404)
        if key == "0/0/0":
            return httpx.Response(403)
        if key == "1/1/1":
            return httpx.Response(503)
        return httpx.Response(200, content=f"chunk:{key}".encode("ascii"))

    client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        fetcher = cs.http_s3_chunk_fetcher(
            "s3://vesuvius-challenge-open-data/test/0",
            {"anon": True, "client_kwargs": {"region_name": "us-east-1"}},
            max_retries=3,
            backoff_base=0.1,
            client=client,
            sleep=sleeps.append,
        )
        assert fetcher((0, 1, 2)) == b"ok-after-503"
        assert sleeps[0] == pytest.approx(0.5) and len(sleeps) == 2

        assert fetcher((0, 1, 3)) == b"ok-after-timeout"
        assert fetcher((9, 9, 9)) is None
        assert attempts["9/9/9"] == 1

        with pytest.raises(cs.VolumeError, match="HTTP 403"):
            fetcher((0, 0, 0))
        assert attempts["0/0/0"] == 1

        with pytest.raises(cs.VolumeError, match="HTTP 503.*after 4 attempts"):
            fetcher((1, 1, 1))
        assert attempts["1/1/1"] == 4

        # Concurrent multi-threaded reads over pooled client return exact bytes with zero deadlocks
        indices = [(2, i // 8, i % 8) for i in range(32)]
        with ThreadPoolExecutor(max_workers=16) as pool:
            out = list(pool.map(fetcher, indices))
        for idx, data in zip(indices, out):
            assert data == f"chunk:{idx[0]}/{idx[1]}/{idx[2]}".encode("ascii")
    finally:
        client.close()


def test_open_s3_volume_http_wires_prefetch_workers_and_validates_zarray(monkeypatch, tmp_path):
    zarray_bytes = json.dumps(
        {
            **GOOD_ZARRAY,
            "shape": [16, 16, 16],
            "chunks": [8, 8, 8],
        }
    ).encode("utf-8")
    zarray_sha = hashlib.sha256(zarray_bytes).hexdigest()
    chunk_payload = bytes([99]) * (8**3)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/.zarray"):
            return httpx.Response(200, content=zarray_bytes)
        if request.url.path.endswith("/0/0/0"):
            return httpx.Response(200, content=chunk_payload)
        return httpx.Response(404)

    real_client_cls = httpx.Client
    monkeypatch.setattr(
        httpx,
        "Client",
        lambda *args, **kwargs: real_client_cls(transport=httpx.MockTransport(handler)),
    )

    with cs.open_s3_volume(
        "s3://vesuvius-challenge-open-data/demo/0",
        {"anon": True, "client_kwargs": {"region_name": "us-east-1"}},
        expected=cs.ArraySpec((16, 16, 16), (8, 8, 8)),
        expected_zarray_sha256=zarray_sha,
        cache_dir=tmp_path / "s3_cache",
        prefetch_workers=12,
    ) as vol:
        assert vol._workers == 12
        box = vol.read_box((0, 0, 0), (8, 8, 16))
        assert (box[:, :, :8] == 99).all() and not box[:, :, 8:].any()
        st = vol.stats()
        assert st["remote_fetches"] == 2 and st["remote_absent"] == 1 and st["remote_bytes"] == 8**3
        # Rates are rounded to 0.001. The mock chunk is 512 bytes, so its MB/s reads 0.0 once the
        # fetch takes a second, as it can with the chunk cache on a slow scratch disk. Check the
        # rate against the wall time it was computed from, not against the speed of the disk.
        assert st["remote_chunks_per_sec"] > 0 and st["fetch_wall_seconds"] > 0
        assert st["remote_mb_per_sec"] == round(8**3 / 1e6 / st["fetch_wall_seconds"], 3)
    slow = cs._derive_io_rates({**st, "fetch_wall_seconds": 1.1})
    assert slow["remote_mb_per_sec"] == 0.0 and slow["remote_chunks_per_sec"] == round(2 / 1.1, 3)

    with pytest.raises(ValueError, match="prefetch_workers"):
        cs.open_s3_volume(
            "s3://vesuvius-challenge-open-data/demo/0",
            {"anon": True, "client_kwargs": {"region_name": "us-east-1"}},
            prefetch_workers=0,
        )
    with pytest.raises(ValueError, match="Conflicting"):
        cs.open_s3_volume(
            "s3://vesuvius-challenge-open-data/demo/0",
            {"anon": True, "client_kwargs": {"region_name": "us-east-1"}},
            workers=4,
            prefetch_workers=8,
        )


def _reference_trilinear_f64(
    volume: cs.ChunkedVolume, x: np.ndarray, y: np.ndarray, z: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Independent pure-NumPy float64 8-corner trilinear reference."""
    x, y, z = (np.asarray(v, dtype=np.float64) for v in (x, y, z))
    whole = [np.floor(v).astype(np.int64) for v in (z, y, x)]
    part = [v - w for v, w in zip((z, y, x), whole)]
    low = [int(w.min()) for w in whole]
    high = [int(w.max()) + 2 for w in whole]
    box, measured = volume.read_box(low, high, with_support=True)
    measured_flat = measured.ravel()
    support = np.ones(x.shape, dtype=bool)
    _, ny, nx = box.shape
    flat = box.reshape(-1)
    base = ((whole[0] - low[0]) * ny + (whole[1] - low[1])) * nx + (whole[2] - low[2])
    out = np.zeros(x.shape, dtype=np.float64)
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                w = (
                    (part[0] if dz else 1.0 - part[0])
                    * (part[1] if dy else 1.0 - part[1])
                    * (part[2] if dx else 1.0 - part[2])
                )
                corner = base + (dz * ny + dy) * nx + dx
                out += w * flat[corner]
                support &= (w == 0) | measured_flat[corner]
    return out.astype(np.float32), support


def test_fast_cpu_trilinear_and_sample_layers_match_float64_reference_exact():
    rng = np.random.default_rng(2026)
    array = rng.integers(0, 256, size=(96, 128, 128), dtype=np.uint8)
    absent = {(0, 1, 2), (1, 2, 1), (2, 0, 3)}
    vol_ref = array_volume(array, chunks=(32, 32, 32), absent=absent)
    vol_fast = array_volume(array, chunks=(32, 32, 32), absent=absent)

    # Fractional coords including exact integers, near-boundary epsilons, and out-of-bounds
    x = np.concatenate([rng.uniform(-2.0, 129.0, size=5000), np.array([31.0, 31.000001, 31.999999, 64.0])])
    y = np.concatenate([rng.uniform(-2.0, 129.0, size=5000), np.array([32.0, 32.0, 63.999999, 32.000001])])
    z = np.concatenate([rng.uniform(-2.0, 97.0, size=5000), np.array([0.0, 31.5, 63.0, 32.0])])

    ref_v, ref_s = _reference_trilinear_f64(vol_ref, x, y, z)
    got_v, got_s = cs.sample_trilinear(vol_fast, x, y, z, with_support=True, device="cpu")
    assert "torch" not in sys.modules
    assert float(np.abs(got_v - ref_v).max()) <= 1e-6
    assert np.array_equal(got_s, ref_s)
    assert vol_fast.inventory_digest() == vol_ref.inventory_digest()

    # Multi-threaded CPU sample_layers matches single-threaded bit-for-bit
    mesh = cylinder_mesh(45.0, 8, 8, 10, centre=(64.0, 64.0), z0=16.0)
    patch = tifxyz.pixel_surface(
        mesh, (0, 56), (0, 72), normal_convention="row_cross_col", pixel_convention="node"
    )
    offsets = np.arange(-5, 6, dtype=np.float64)
    v1 = array_volume(array, chunks=(32, 32, 32), absent=absent)
    v4 = array_volume(array, chunks=(32, 32, 32), absent=absent)
    s1, m1 = cs.sample_layers(v1, patch.points, patch.normals, patch.valid, offsets, tile=16, with_support=True, compute_workers=1)
    s4, m4 = cs.sample_layers(v4, patch.points, patch.normals, patch.valid, offsets, tile=16, with_support=True, compute_workers=4)
    assert np.array_equal(s1, s4) and np.array_equal(m1, m4)
    assert v1.inventory_digest() == v4.inventory_digest()


def _make_fake_torch_module(*, cuda_available: bool = True):
    """Minimal NumPy-backed torch shim to test the optional CUDA trilinear code path on CPU."""

    class _FakeDevice:
        def __init__(self, spec):
            text = str(spec).lower()
            self.type = "cuda" if text.startswith("cuda") else text

        def __str__(self) -> str:
            return self.type

    class _FakeTensor:
        def __init__(self, arr: np.ndarray):
            self._arr = np.asarray(arr)

        @property
        def shape(self):
            return self._arr.shape

        def reshape(self, *shape):
            return _FakeTensor(self._arr.reshape(*shape))

        def unsqueeze(self, dim: int):
            return _FakeTensor(np.expand_dims(self._arr, axis=dim))

        def to(self, dtype):
            return _FakeTensor(self._arr.astype(dtype))

        def clamp(self, lo: float, hi: float):
            return _FakeTensor(np.clip(self._arr, lo, hi))

        def clone(self):
            return _FakeTensor(self._arr.copy())

        def cpu(self):
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

        def _unwrap(self, other):
            return other._arr if isinstance(other, _FakeTensor) else other

        def __getitem__(self, key):
            return _FakeTensor(self._arr[self._unwrap(key)])

        def __add__(self, other):
            return _FakeTensor(self._arr + self._unwrap(other))

        def __sub__(self, other):
            return _FakeTensor(self._arr - self._unwrap(other))

        def __mul__(self, other):
            return _FakeTensor(self._arr * self._unwrap(other))

        def __gt__(self, other):
            return _FakeTensor(self._arr > self._unwrap(other))

        def __invert__(self):
            return _FakeTensor(~self._arr)

        def __and__(self, other):
            return _FakeTensor(self._arr & self._unwrap(other))

        def __or__(self, other):
            return _FakeTensor(self._arr | self._unwrap(other))

    return SimpleNamespace(
        float32=np.float32,
        float64=np.float64,
        int64=np.int64,
        uint8=np.uint8,
        bool=np.bool_,
        device=_FakeDevice,
        cuda=SimpleNamespace(is_available=lambda: cuda_available),
        inference_mode=lambda: nullcontext(),
        as_tensor=lambda data, dtype=None, device=None: _FakeTensor(
            np.asarray(data, dtype=dtype) if dtype is not None else np.asarray(data)
        ),
        floor=lambda t: _FakeTensor(np.floor(t._arr)),
        round=lambda t: _FakeTensor(np.rint(t._arr)),
    )


def test_optional_cuda_trilinear_path_matches_float64_reference_and_validates_device(monkeypatch):
    rng = np.random.default_rng(99)
    array = rng.integers(0, 256, size=(96, 128, 128), dtype=np.uint8)
    absent = {(0, 1, 2), (1, 0, 1)}
    vol_cpu = array_volume(array, chunks=(32, 32, 32), absent=absent)
    vol_gpu = array_volume(array, chunks=(32, 32, 32), absent=absent)

    with pytest.raises(ValueError, match="Unsupported sampling device"):
        cs.sample_trilinear(vol_cpu, np.array([1.0]), np.array([1.0]), np.array([1.0]), device="tpu")

    monkeypatch.setitem(sys.modules, "torch", _make_fake_torch_module(cuda_available=False))
    with pytest.raises(RuntimeError, match="CUDA is unavailable"):
        cs.sample_trilinear(vol_gpu, np.array([1.0]), np.array([1.0]), np.array([1.0]), device="cuda")

    monkeypatch.setitem(sys.modules, "torch", _make_fake_torch_module(cuda_available=True))

    # 1. Direct sample_trilinear accuracy (<= 1e-4) and exact support parity
    x = rng.uniform(0.0, 126.999, size=(12, 200))
    y = rng.uniform(0.0, 126.999, size=(12, 200))
    z = rng.uniform(0.0, 94.999, size=(12, 200))
    ref_v, ref_s = _reference_trilinear_f64(vol_cpu, x, y, z)
    gpu_v, gpu_s = cs.sample_trilinear(vol_gpu, x, y, z, with_support=True, device="cuda")
    assert float(np.abs(gpu_v - ref_v).max()) <= 1e-4
    assert np.array_equal(gpu_s, ref_s)
    assert vol_gpu.inventory_digest() == vol_cpu.inventory_digest()

    # 2. Full sample_layers on curved mesh (both with absent chunks and all-present fast path)
    mesh = cylinder_mesh(45.0, 8, 8, 10, centre=(64.0, 64.0), z0=16.0)
    patch = tifxyz.pixel_surface(
        mesh, (0, 56), (0, 72), normal_convention="row_cross_col", pixel_convention="node"
    )
    offsets = np.arange(-5, 6, dtype=np.float64)
    for abs_set in (absent, ()):
        vc = array_volume(array, chunks=(32, 32, 32), absent=abs_set)
        vg = array_volume(array, chunks=(32, 32, 32), absent=abs_set)
        sc, mc = cs.sample_layers(vc, patch.points, patch.normals, patch.valid, offsets, tile=16, with_support=True, device="cpu")
        sg, mg = cs.sample_layers(vg, patch.points, patch.normals, patch.valid, offsets, tile=16, with_support=True, device="cuda")
        assert int(np.abs(sc.astype(np.int16) - sg.astype(np.int16)).max()) <= 1
        assert float((sc == sg).mean()) > 0.999
        assert np.array_equal(mc, mg)
        assert vc.inventory_digest() == vg.inventory_digest()


def test_sample_layers_matches_independent_rint_oracle_and_rejects_truncation(monkeypatch):
    """Independent reference oracle catches truncate-instead-of-round (m3) on BOTH CPU & CUDA."""
    # 1. Exact non-tie fractional test: linear Z ramp (val = 10 + 4*z) at z=20.7 -> 92.8 -> rint=93 (floor=92!)
    ramp = np.broadcast_to((10 + 4 * np.arange(64, dtype=np.uint8))[:, None, None], (64, 64, 64)).copy()
    yy, xx = np.meshgrid(np.arange(16, 48, dtype=np.float64), np.arange(16, 48, dtype=np.float64), indexing="ij")
    pts_ramp = np.stack([xx, yy, np.full_like(xx, 20.7)], axis=0)
    nrm = np.zeros_like(pts_ramp)
    nrm[2] = 1.0
    valid = np.ones((32, 32), dtype=bool)
    offs_ramp = np.array([-2.0, 0.0, 2.0], dtype=np.float64)
    # Exact expected values: z=18.7 -> 84.8->85, z=20.7 -> 92.8->93, z=22.7 -> 100.8->101 (floor gives 84,92,100!)
    expected_ramp = np.stack([np.full((32, 32), v, dtype=np.uint8) for v in (85, 93, 101)], axis=0)
    assert np.array_equal(
        cs.sample_layers(array_volume(ramp, chunks=(32, 32, 32)), pts_ramp, nrm, valid, offs_ramp, tile=16, device="cpu"),
        expected_ramp,
    )

    # 2. Random 3D volume against independent pure-NumPy 8-corner float64 + rint oracle
    rng = np.random.default_rng(1234)
    array = rng.integers(0, 256, size=(64, 64, 64), dtype=np.uint8)
    yy2, xx2 = np.meshgrid(
        np.linspace(12.2, 48.8, 32, dtype=np.float64),
        np.linspace(12.3, 48.7, 32, dtype=np.float64),
        indexing="ij",
    )
    pts = np.stack([xx2, yy2, np.full_like(xx2, 30.65)], axis=0)
    offsets = np.array([-3.7, -1.6, 0.0, 1.8, 3.9], dtype=np.float64)

    oracle = np.zeros((len(offsets), 32, 32), dtype=np.uint8)
    for li, off in enumerate(offsets):
        px = pts[0] + off * nrm[0]
        py = pts[1] + off * nrm[1]
        pz = pts[2] + off * nrm[2]
        iz, iy, ix = np.floor(pz).astype(int), np.floor(py).astype(int), np.floor(px).astype(int)
        fz, fy, fx = pz - iz, py - iy, px - ix
        acc = np.zeros((32, 32), dtype=np.float64)
        for dz in (0, 1):
            for dy in (0, 1):
                for dx in (0, 1):
                    w = (fz if dz else 1.0 - fz) * (fy if dy else 1.0 - fy) * (fx if dx else 1.0 - fx)
                    acc += w * array[iz + dz, iy + dy, ix + dx].astype(np.float64)
        oracle[li] = np.clip(np.rint(acc), 0, 255).astype(np.uint8)

    got_cpu = cs.sample_layers(array_volume(array, chunks=(32, 32, 32)), pts, nrm, valid, offsets, tile=16, device="cpu")
    assert int(np.abs(got_cpu.astype(np.int16) - oracle.astype(np.int16)).max()) <= 1
    assert float((got_cpu == oracle).mean()) > 0.999
    assert abs(float(np.mean(got_cpu.astype(np.float64) - oracle.astype(np.float64)))) < 0.01

    monkeypatch.setitem(sys.modules, "torch", _make_fake_torch_module(cuda_available=True))
    assert np.array_equal(
        cs.sample_layers(array_volume(ramp, chunks=(32, 32, 32)), pts_ramp, nrm, valid, offs_ramp, tile=16, device="cuda"),
        expected_ramp,
    )
    got_gpu = cs.sample_layers(array_volume(array, chunks=(32, 32, 32)), pts, nrm, valid, offsets, tile=16, device="cuda")
    assert int(np.abs(got_gpu.astype(np.int16) - oracle.astype(np.int16)).max()) <= 1
    assert float((got_gpu == oracle).mean()) > 0.999
    assert abs(float(np.mean(got_gpu.astype(np.float64) - oracle.astype(np.float64)))) < 0.01


def test_disk_cache_integrity_absent_ttl_fill_value_and_transport_error(tmp_path):
    import httpx

    # 1. parse_zarray rejects non-zero fill_value
    bad_meta = {
        "zarr_format": 2,
        "shape": [64, 64, 64],
        "chunks": [32, 32, 32],
        "dtype": "|u1",
        "fill_value": 255,
        "order": "C",
        "filters": None,
        "dimension_separator": "/",
        "compressor": None,
    }
    with pytest.raises(cs.VolumeError, match="fill_value"):
        cs.parse_zarray(json.dumps(bad_meta))

    # 2. Wrong-size HTTP 200 payload is NEVER written to disk cache and recovers on healthy retry
    spec = cs.ArraySpec((32, 32, 64), (32, 32, 32))
    nbytes = 32**3
    good = bytes([7]) * nbytes
    calls = {"n": 0}

    def flaky_upstream(_index):
        calls["n"] += 1
        return b"<html>captive portal</html>" if calls["n"] == 1 else good

    cache_a = tmp_path / "cache_a"
    v1 = cs.ChunkedVolume(
        spec,
        cs.disk_cached(flaky_upstream, cache_a, array_uri="s3://b/a/0", zarray_sha256="a" * 64),
    )
    with pytest.raises(cs.VolumeError, match="refusing to cache"):
        v1.read_box((0, 0, 0), (4, 4, 4))
    v2 = cs.ChunkedVolume(
        spec,
        cs.disk_cached(flaky_upstream, cache_a, array_uri="s3://b/a/0", zarray_sha256="a" * 64),
    )
    assert int(v2.read_box((0, 0, 0), (4, 4, 4)).max()) == 7 and calls["n"] == 2

    # 3. Same-size silent bit-rot/zeroing of a cached chunk is caught by .sha256 and re-fetched
    victim = next(p for p in cache_a.rglob("*") if p.is_file() and p.name == "0")
    victim_sha = victim.with_name(victim.name + ".sha256")
    victim.write_bytes(bytes(nbytes))  # corrupted to all zeros, exact same byte length!
    v3 = cs.ChunkedVolume(
        spec,
        cs.disk_cached(flaky_upstream, cache_a, array_uri="s3://b/a/0", zarray_sha256="a" * 64),
    )
    assert int(v3.read_box((0, 0, 0), (4, 4, 4)).max()) == 7 and calls["n"] == 3

    # 3b. Codex 65c2f48 regression: truncated/non-hex .sha256 AND missing .sha256 MUST reject
    #     corrupt same-length payloads and refresh from upstream when verify_sha256=True!
    disk_f = cs.disk_cached(
        flaky_upstream, cache_a, array_uri="s3://b/a/0", zarray_sha256="a" * 64, expected_chunk_bytes=nbytes
    )
    victim.write_bytes(bytes([9]) * nbytes)
    victim_sha.write_text("truncated", encoding="ascii")
    payload_bad_sha, src_bad_sha = disk_f.fetch_with_source((0, 0, 0))
    assert src_bad_sha == "remote" and payload_bad_sha == good and calls["n"] == 4

    victim.write_bytes(bytes([9]) * nbytes)
    victim_sha.write_text("z" * 64, encoding="ascii")  # 64 chars but non-hex!
    payload_nonhex, src_nonhex = disk_f.fetch_with_source((0, 0, 0))
    assert src_nonhex == "remote" and payload_nonhex == good and calls["n"] == 5

    victim.write_bytes(bytes([9]) * nbytes)
    victim_sha.unlink()  # missing sidecar (legacy/unverifiable chunk)
    payload_missing, src_missing = disk_f.fetch_with_source((0, 0, 0))
    assert src_missing == "remote" and payload_missing == good and calls["n"] == 6
    assert victim_sha.is_file()  # refreshed with valid SHA-256 sidecar!

    # 4. Configurable absent_ttl_seconds=0.0 rechecks .absent instead of permanently caching 404
    uploaded = {"ok": False}

    def toggle_404(_index):
        return good if uploaded["ok"] else None

    cache_b = tmp_path / "cache_b"
    f_recheck = cs.disk_cached(
        toggle_404,
        cache_b,
        array_uri="s3://b/b/0",
        zarray_sha256="b" * 64,
        absent_ttl_seconds=0.0,
    )
    assert f_recheck((0, 0, 0)) is None
    uploaded["ok"] = True
    assert f_recheck((0, 0, 0)) == good

    # 5. Transport failure after retries MUST raise VolumeError (never silently return None/absent!)
    def fail_transport(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("simulated timeout", request=request)

    client = httpx.Client(transport=httpx.MockTransport(fail_transport))
    http_f = cs.http_s3_chunk_fetcher(
        "s3://bucket/a/0", {"anon": True}, client=client, max_retries=1, sleep=lambda _s: None
    )
    with pytest.raises(cs.VolumeError, match="S3 transport error"):
        http_f((0, 0, 0))
    client.close()
