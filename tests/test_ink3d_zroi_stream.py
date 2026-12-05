"""Streaming z-ROI predictor without torch: chunked readers (Zarr v2, sharded Zarr v3, HTTP), OME metadata and
pitch, writer, tile plan, and the `predict_z_roi.py` CLI up to the model (`--plan-only`). The torch tests are in
`test_torch_zroi_stream.py`."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

from vesuvius_lab import ink3d_firewall as fw
from vesuvius_lab import ink3d_zroi_stream as zs

REPO = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------------------------------------
# fixtures written by hand, independent of the reader
# ---------------------------------------------------------------------------------------------------------


def _rand_volume(shape: tuple[int, int, int], seed: int = 11) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=shape, dtype=np.uint8)


def _write_v3_sharded(
    root: Path,
    arr: np.ndarray,
    *,
    shard: tuple[int, int, int],
    inner: tuple[int, int, int],
    index_location: str = "end",
    crc: bool = True,
    empty_inner: frozenset[tuple[int, int, int]] = frozenset(),
    drop_shards: frozenset[tuple[int, int, int]] = frozenset(),
) -> None:
    import numcodecs

    gz = numcodecs.GZip(level=1)
    root.mkdir(parents=True)
    meta = {
        "zarr_format": 3,
        "node_type": "array",
        "shape": list(arr.shape),
        "data_type": "uint8",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": list(shard)}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": 0,
        "codecs": [
            {
                "name": "sharding_indexed",
                "configuration": {
                    "chunk_shape": list(inner),
                    "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}, {"name": "gzip"}],
                    "index_codecs": [{"name": "bytes", "configuration": {"endian": "little"}}]
                    + ([{"name": "crc32c"}] if crc else []),
                    "index_location": index_location,
                },
            }
        ],
        "attributes": {},
    }
    (root / "zarr.json").write_text(json.dumps(meta), encoding="utf-8")
    per = tuple(s // i for s, i in zip(shard, inner))
    n = int(np.prod(per))
    head = n * 16 + (4 if crc else 0) if index_location == "start" else 0
    for sidx in np.ndindex(*[-(-d // s) for d, s in zip(arr.shape, shard)]):
        if tuple(sidx) in drop_shards:
            continue
        index = np.full((n, 2), zs.EMPTY_SHARD_ENTRY, dtype="<u8")
        payload = bytearray()
        locals_ = list(np.ndindex(*per))
        for flat in reversed(range(n)):  # store chunks out of index order: the reader must follow offsets
            g = tuple(sidx[a] * per[a] + locals_[flat][a] for a in range(3))
            lo = [g[a] * inner[a] for a in range(3)]
            if g in empty_inner or any(lo[a] >= arr.shape[a] for a in range(3)):
                continue
            block = np.zeros(inner, dtype=np.uint8)
            hi = [min(arr.shape[a], lo[a] + inner[a]) for a in range(3)]
            block[: hi[0] - lo[0], : hi[1] - lo[1], : hi[2] - lo[2]] = arr[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]]
            enc = gz.encode(block.tobytes())
            index[flat] = (head + len(payload), len(enc))
            payload += enc
        idx = index.tobytes()
        if crc:
            idx += zs.crc32c(idx).to_bytes(4, "little")
        data = idx + bytes(payload) if index_location == "start" else bytes(payload) + idx
        p = root / "c" / str(sidx[0]) / str(sidx[1]) / str(sidx[2])
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)


def _write_v3_plain_zstd_v2keys(root: Path, arr: np.ndarray, chunks: tuple[int, int, int]) -> None:
    import numcodecs

    zstd = numcodecs.Zstd(level=1)
    root.mkdir(parents=True)
    meta = {
        "zarr_format": 3,
        "node_type": "array",
        "shape": list(arr.shape),
        "data_type": "uint8",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": list(chunks)}},
        "chunk_key_encoding": {"name": "v2", "configuration": {"separator": "."}},
        "fill_value": 7,
        "codecs": [{"name": "bytes"}, {"name": "zstd", "configuration": {"level": 1}}],
    }
    (root / "zarr.json").write_text(json.dumps(meta), encoding="utf-8")
    for cidx in np.ndindex(*[-(-d // c) for d, c in zip(arr.shape, chunks)]):
        if cidx == (0, 0, 0):
            continue  # absent chunk -> fill value 7
        lo = [cidx[a] * chunks[a] for a in range(3)]
        hi = [min(arr.shape[a], lo[a] + chunks[a]) for a in range(3)]
        block = np.full(chunks, 7, dtype=np.uint8)
        block[: hi[0] - lo[0], : hi[1] - lo[1], : hi[2] - lo[2]] = arr[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]]
        (root / ".".join(str(i) for i in cidx)).write_bytes(zstd.encode(block.tobytes()))


def _boxes(shape: tuple[int, int, int]) -> list[tuple[tuple[int, int, int], tuple[int, int, int]]]:
    return [
        ((0, 0, 0), shape),
        ((3, 5, 7), (shape[0] - 2, shape[1] - 1, shape[2] - 4)),
        ((15, 15, 15), (17, 18, 33)),
        ((shape[0] - 1, shape[1] - 1, shape[2] - 1), shape),
    ]


# ---------------------------------------------------------------------------------------------------------
# readers and helpers (no torch)
# ---------------------------------------------------------------------------------------------------------


def test_crc32c_known_answer() -> None:
    assert zs.crc32c(b"123456789") == 0xE3069283
    assert zs.crc32c(b"") == 0


def test_locations_scroll_ids_and_gp_volume_match() -> None:
    https = "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0125/volumes/x.zarr"
    assert zs.s3_to_https("s3://vesuvius-challenge-open-data/PHerc0125/volumes/x.zarr") == https
    same = {
        zs.canonical_location(u)
        for u in (
            "s3://vesuvius-challenge-open-data/PHerc0125/volumes/x.zarr/",
            https + "/.zarray",
            "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0125/volumes/x.zarr",
            "https://s3.amazonaws.com/vesuvius-challenge-open-data/PHerc0125/volumes/x.zarr",
        )
    }
    assert same == {"s3://vesuvius-challenge-open-data/PHerc0125/volumes/x.zarr"}
    assert zs.infer_scroll_id("s3://bucket/PHercParis4/volumes/v.zarr/0") == "PHercParis4"
    assert zs.infer_scroll_id("D:\\cubes\\PHerc0846B\\cube.zarr") == "PHerc0846B"
    assert zs.infer_scroll_id("/tmp/volume.zarr") is None

    firewall = fw.HoldoutFirewall()
    v2 = "s3://vesuvius-challenge-open-data/PHerc0125/volumes/20250821151825-9.362um-1.2m-113keV-masked.zarr/0"
    gp = zs.match_gp_volume(v2, firewall)
    assert gp is not None and gp["scroll_id"] == "PHerc0125" and gp["z_holdout_min"] == 13893
    vcd = (
        "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0125/volumes/"
        "20250821151825-9.362um-1.2m-113keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr"
    )
    assert zs.match_gp_volume(vcd, firewall)["pitch_um"] == pytest.approx(9.362)
    assert zs.match_gp_volume("s3://vesuvius-challenge-open-data/PHerc0139/volumes/x.zarr", firewall) is None
    over = zs.reserved_third_overlap(gp, 13800, 14000)
    assert over["roi_slices_in_reserved_top_third"] == 107


def test_zarr_v2_raw_compressed_and_filtered_reads_match(tmp_path: Path) -> None:
    import numcodecs
    import zarr

    arr = _rand_volume((37, 41, 50))
    stores = {
        "raw": {"compressor": None},
        "blosc": {"compressor": numcodecs.Blosc(cname="zstd", clevel=1)},
        "delta_zlib": {"compressor": numcodecs.Zlib(level=1), "filters": [numcodecs.Delta(dtype="u1")]},
    }
    for name, kw in stores.items():
        z = zarr.open(
            str(tmp_path / f"{name}.zarr"), mode="w", shape=arr.shape, chunks=(16, 16, 16), dtype="u1",
            fill_value=0, dimension_separator="/", **kw,
        )
        z[:] = arr
        with zs.open_volume(str(tmp_path / f"{name}.zarr"), cache_bytes=1 << 22, workers=4) as vol:
            assert vol.shape == arr.shape and vol.zarr_format == 2
            for lo, hi in _boxes(arr.shape):
                got = vol.read_box(lo, hi)
                assert np.array_equal(got, arr[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]]), (name, lo, hi)
            assert vol.stats()["cache_hits"] > 0
            with pytest.raises(ValueError, match="outside"):
                vol.read_box((0, 0, 0), (38, 1, 1))


def test_ome_group_level_zero_and_missing_chunks_read_as_fill(tmp_path: Path) -> None:
    import zarr

    arr = _rand_volume((20, 30, 40), seed=5)
    root = zarr.open_group(str(tmp_path / "ome.zarr"), mode="w")
    lvl = root.create_dataset("0", shape=arr.shape, chunks=(8, 8, 8), dtype="u1", fill_value=0, dimension_separator="/")
    lvl[:] = arr
    lvl[0:8, 0:8, 0:8] = 0  # an all-zero chunk is not stored (write_empty_chunks default False in zarr 2.11+)
    with zs.open_volume(str(tmp_path / "ome.zarr")) as vol:
        assert vol.array_path == "0" and vol.metadata_key == "0/.zarray"
        want = arr.copy()
        want[0:8, 0:8, 0:8] = 0
        assert np.array_equal(vol.read_box((0, 0, 0), arr.shape), want)
    with pytest.raises(zs.VolumeFormatError, match="no Zarr"):
        zs.open_volume(str(tmp_path / "nothing_here"))


@pytest.mark.parametrize("index_location", ["end", "start"])
def test_zarr_v3_sharded_reader_follows_index_offsets(tmp_path: Path, index_location: str) -> None:
    arr = _rand_volume((40, 50, 36), seed=3)
    empty = frozenset({(0, 0, 0), (1, 2, 1)})
    _write_v3_sharded(
        tmp_path / "v3.zarr", arr, shard=(32, 32, 32), inner=(16, 16, 16), index_location=index_location,
        empty_inner=empty, drop_shards=frozenset({(1, 1, 1)}),
    )
    want = arr.copy()
    for g in empty:
        want[g[0] * 16 : g[0] * 16 + 16, g[1] * 16 : g[1] * 16 + 16, g[2] * 16 : g[2] * 16 + 16] = 0
    want[32:, 32:, 32:] = 0  # the dropped shard
    with zs.open_volume(str(tmp_path / "v3.zarr"), cache_bytes=1 << 22, workers=4) as vol:
        assert vol.sharded and vol.chunks == (16, 16, 16) and vol.shard_shape == (32, 32, 32)
        assert vol.codec_chain == ["sharding_indexed", "bytes", "gzip", "index:crc32c"]
        for lo, hi in _boxes(arr.shape):
            got = vol.read_box(lo, hi)
            assert np.array_equal(got, want[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]]), (lo, hi)
        st = vol.stats()
        assert st["shards_absent"] == 1 and st["chunks_absent"] >= 2 and st["shard_indexes_read"] == 8


def test_zarr_v3_bad_index_crc_and_plain_zstd_with_v2_keys(tmp_path: Path) -> None:
    arr = _rand_volume((20, 20, 20), seed=9)
    _write_v3_sharded(tmp_path / "bad.zarr", arr, shard=(16, 16, 16), inner=(8, 8, 8))
    shard0 = tmp_path / "bad.zarr" / "c" / "0" / "0" / "0"
    data = bytearray(shard0.read_bytes())
    data[-5] ^= 0xFF  # flip a byte of the index body
    shard0.write_bytes(bytes(data))
    with zs.open_volume(str(tmp_path / "bad.zarr")) as vol, pytest.raises(zs.VolumeFormatError, match="CRC32C"):
        vol.read_box((0, 0, 0), (4, 4, 4))

    _write_v3_plain_zstd_v2keys(tmp_path / "plain.zarr", arr, (8, 8, 8))
    want = arr.copy()
    want[0:8, 0:8, 0:8] = 7
    with zs.open_volume(str(tmp_path / "plain.zarr")) as vol:
        assert not vol.sharded and vol.fill_value == 7 and vol.codec_chain == ["bytes", "zstd"]
        assert np.array_equal(vol.read_box((0, 0, 0), arr.shape), want)


def test_vc_delta3d_volume_opens_and_explains_a_missing_codec(tmp_path: Path) -> None:
    root = tmp_path / "x.vcd3d.zarr" / "0"
    root.mkdir(parents=True)
    meta = {
        "zarr_format": 3,
        "node_type": "array",
        "shape": [64, 64, 64],
        "data_type": "uint8",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [64, 64, 64]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": 0,
        "codecs": [
            {
                "name": "sharding_indexed",
                "configuration": {
                    "chunk_shape": [32, 32, 32],
                    "codecs": [{"name": "bytes"}, {"name": "vc-delta3d", "configuration": {"predictor": "fast"}}],
                    "index_codecs": [{"name": "bytes", "configuration": {"endian": "little"}}, {"name": "crc32c"}],
                    "index_location": "end",
                },
            }
        ],
    }
    (root / "zarr.json").write_text(json.dumps(meta), encoding="utf-8")
    with zs.open_volume(str(tmp_path / "x.vcd3d.zarr")) as vol:
        assert vol.sharded and vol.shape == (64, 64, 64)
        # no shard files: every chunk is fill, so reading needs no decoder at all
        assert int(vol.read_box((0, 0, 0), (64, 64, 64)).max()) == 0
        if not zs.vc_delta3d_available():
            assert "vc-delta3d(package missing)" in vol.codec_chain
            with pytest.raises(zs.VolumeFormatError, match="pip install vc-delta3d"):
                vol._decode((0, 0, 0), b"\x00" * 10)


def test_plan_partitions_axes_and_writer_quantizes_without_overwrite(tmp_path: Path) -> None:
    plan = zs.plan_zroi((70, 20, 257), crop_size=32, core_size=16, stride=12, pitch_um=9.362)
    assert plan["work"] == (70, 32, 257) and plan["tiles_total"] == len(plan["starts"][0]) * 1 * len(plan["starts"][2])
    assert zs.estimate_tiles((70, 20, 257), 32, 12) == plan["tiles_total"]
    with pytest.raises(fw.HoldoutViolationError, match="CROP LIMIT"):
        zs.plan_zroi((300, 300, 300), crop_size=272, core_size=192, stride=192, pitch_um=9.362)
    with pytest.raises(ValueError, match="stride"):
        zs.plan_zroi((64, 64, 64), crop_size=32, core_size=16, stride=20, pitch_um=9.362)

    u8, bad = zs.quantize_u8(np.array([0.0, 0.5, 1.0, 1.7, -0.2, np.nan, np.inf], dtype=np.float32))
    assert u8.tolist() == [0, 128, 255, 255, 0, 0, 0] and bad == 2

    w = zs.OmeZarrU8Writer(tmp_path / "out.zarr", (10, 12, 14), chunks=(4, 4, 4), attrs={"k": 1})
    w.write((2, 3, 4), (5, 6, 7), np.full((3, 3, 3), 0.25, dtype=np.float32))
    import zarr

    z = zarr.open_group(str(tmp_path / "out.zarr"), mode="r")
    assert z.attrs["multiscales"][0]["datasets"][0]["path"] == "0" and z.attrs["vesuvius_lab_zroi"] == {"k": 1}
    got = z["0"][:]
    assert got.shape == (10, 12, 14) and int(got.sum()) == 27 * 64 and got[2:5, 3:6, 4:7].min() == 64
    assert w.describe()["voxels_written"] == 27
    with pytest.raises(FileExistsError):
        zs.OmeZarrU8Writer(tmp_path / "out.zarr", (10, 12, 14))


def stage_release_cli(root: Path, weights: dict | None = None):
    """The public CLI as the release lays it out, loaded as a module: `scripts/predict_z_roi.py` copied under
    `root`, with `root/WEIGHTS.json` when `weights` is given and nothing else beside it."""
    script = root / "scripts" / "predict_z_roi.py"
    script.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(REPO / "scripts" / "predict_z_roi.py", script)
    if weights is not None:
        (root / "WEIGHTS.json").write_text(json.dumps(weights), encoding="utf-8")
    name = f"predict_z_roi_release_{hashlib.sha256(str(script.resolve()).encode()).hexdigest()[:16]}"
    spec = importlib.util.spec_from_file_location(name, script)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_cli(tmp_path: Path):
    return stage_release_cli(tmp_path / "release")


# ---------------------------------------------------------------------------------------------------------
# review round 1: HTTP range checks, shard index checks, OME levels, pitch, identity, plan before output
# ---------------------------------------------------------------------------------------------------------

DATA = bytes(range(256)) * 4  # a 1024-byte object


def _http_store(handler, **kw):
    import httpx

    client = httpx.Client(transport=httpx.MockTransport(handler))
    return zs._HttpStore("https://example.test/vol.zarr", client=client, sleep=lambda _s: None, **kw)


def _streamed(status: int, body: bytes, headers: dict | None = None, *, content_length: int | None = None):
    """A response whose body streams (it is not loaded when built), as from a real server."""
    import httpx

    h = {"Content-Length": str(len(body) if content_length is None else content_length), **(headers or {})}
    return httpx.Response(status, headers=h, stream=httpx.ByteStream(body))


def _range_handler(data: bytes = DATA, *, calls: list | None = None, mode: str = "ok", fail_first: int = 0):
    import httpx

    state = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        state["n"] += 1
        if calls is not None:
            calls.append(dict(request.headers))
        if state["n"] <= fail_first:
            if mode == "truncate":
                return _streamed(206, data[:10], {"Content-Range": f"bytes 0-99/{len(data)}"}, content_length=100)
            return httpx.Response(503)
        if request.url.path.endswith("missing"):
            return httpx.Response(404)
        if request.url.path.endswith("forbidden"):
            return httpx.Response(403)
        rng = request.headers.get("range")
        if rng is None or mode == "ignore_range":
            return _streamed(200, data)
        spec = rng.split("=", 1)[1]
        if spec.startswith("-"):
            first, last = max(0, len(data) - int(spec[1:])), len(data) - 1
        else:
            a, b = spec.split("-")
            first, last = int(a), min(int(b), len(data) - 1)
        if mode == "shifted":
            first += 1
        headers = {} if mode == "no_content_range" else {"Content-Range": f"bytes {first}-{last}/{len(data)}"}
        if mode == "truncate_always":
            return _streamed(206, data[first : first + 3], headers, content_length=last - first + 1)
        return _streamed(206, data[first : last + 1], headers)

    return handler


def test_http_store_checks_content_range_and_sends_identity_coding() -> None:
    calls: list = []
    st = _http_store(_range_handler(calls=calls))
    assert st.get_range("a", 100, 50) == DATA[100:150]
    assert calls[-1]["range"] == "bytes=100-149" and calls[-1]["accept-encoding"] == "identity"
    assert st.get_suffix("a", 16) == DATA[-16:]
    assert st.read_shard_index("a", 16, at_end=True) == (DATA[-16:], 1024)
    assert st.read_shard_index("a", 16, at_end=False) == (DATA[:16], 1024)
    assert st.get("a") == DATA and st.requests == 5
    assert st.get("missing") is None and st.get("forbidden", probe=True) is None
    with pytest.raises(zs.VolumeReadError, match="HTTP 403"):
        st.get("forbidden")
    with pytest.raises(zs.VolumeReadError, match="fewer than"):
        st.get_suffix("a", 2048)

    for mode, match in (("shifted", "asked for bytes"), ("no_content_range", "Content-Range")):
        with pytest.raises(zs.VolumeReadError, match=match):
            _http_store(_range_handler(mode=mode)).get_range("a", 10, 20)


def test_http_store_retries_truncated_and_503_bodies_then_gives_up() -> None:
    calls: list = []
    st = _http_store(_range_handler(calls=calls, mode="truncate", fail_first=1))
    assert st.get_range("a", 0, 100) == DATA[:100] and len(calls) == 2
    calls.clear()
    st = _http_store(_range_handler(calls=calls, fail_first=2))
    assert st.get_range("a", 5, 5) == DATA[5:10] and len(calls) == 3
    with pytest.raises(zs.VolumeReadError, match="failed after 3 attempts"):
        _http_store(_range_handler(mode="truncate_always"), max_retries=2).get_range("a", 0, 100)


def test_http_store_whole_object_answers_to_a_range_are_cut_or_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    st = _http_store(_range_handler(mode="ignore_range"))
    assert st.get_range("a", 1000, 24) == DATA[1000:]
    assert st.read_shard_index("a", 8, at_end=True) == (DATA[-8:], 1024)
    with pytest.raises(zs.VolumeReadError, match="beyond"):
        st.get_range("a", 1000, 25)
    monkeypatch.setattr(zs, "MAX_IGNORED_RANGE_BYTES", 512)
    with pytest.raises(zs.VolumeReadError, match="ignored the Range header"):
        st.get_range("a", 0, 10)


def _rewrite_index(shard: Path, n: int, edit) -> None:
    data = bytearray(shard.read_bytes())
    body_len = 16 * n
    idx = np.frombuffer(bytes(data[-(body_len + 4) : -4]), dtype="<u8").reshape(n, 2).copy()
    edit(idx)
    raw = idx.tobytes()
    data[-(body_len + 4) :] = raw + zs.crc32c(raw).to_bytes(4, "little")
    shard.write_bytes(bytes(data))


@pytest.mark.parametrize(
    ("edit", "match"),
    [
        (lambda idx: idx.__setitem__((0, 1), zs.EMPTY_SHARD_ENTRY), "mixes the empty marker"),
        (lambda idx: idx.__setitem__((0, 0), 10**9), "outside the shard's chunk bytes"),
        (lambda idx: idx.__setitem__((0, 1), 0), "outside the shard's chunk bytes"),
    ],
)
def test_shard_index_entries_must_point_inside_the_chunk_bytes(tmp_path: Path, edit, match: str) -> None:
    arr = _rand_volume((16, 16, 16), seed=4)
    _write_v3_sharded(tmp_path / "v.zarr", arr, shard=(16, 16, 16), inner=(8, 8, 8))
    _rewrite_index(tmp_path / "v.zarr" / "c" / "0" / "0" / "0", 8, edit)
    with zs.open_volume(str(tmp_path / "v.zarr")) as vol, pytest.raises(zs.VolumeFormatError, match=match):
        vol.read_box((0, 0, 0), (16, 16, 16))


def test_shard_index_at_start_may_not_point_into_the_index(tmp_path: Path) -> None:
    arr = _rand_volume((16, 16, 16), seed=6)
    _write_v3_sharded(tmp_path / "s.zarr", arr, shard=(16, 16, 16), inner=(8, 8, 8), index_location="start")
    shard = tmp_path / "s.zarr" / "c" / "0" / "0" / "0"
    data = bytearray(shard.read_bytes())
    idx = np.frombuffer(bytes(data[:128]), dtype="<u8").reshape(8, 2).copy()
    idx[3, 0] = 4  # inside the 132-byte index itself
    raw = idx.tobytes()
    data[:132] = raw + zs.crc32c(raw).to_bytes(4, "little")
    shard.write_bytes(bytes(data))
    with zs.open_volume(str(tmp_path / "s.zarr")) as vol, pytest.raises(zs.VolumeFormatError, match="outside"):
        vol.read_box((0, 0, 0), (16, 16, 16))


def _ome_group(path: Path, arr: np.ndarray, *, paths=("0", "1"), axes=("z", "y", "x"), unit=None, scale0=1.0):
    import zarr

    root = zarr.open_group(str(path), mode="w")
    datasets = []
    for i, p in enumerate(paths):
        a = arr[:: 2**i, :: 2**i, :: 2**i]
        z = root.create_dataset(p, shape=a.shape, chunks=(8, 8, 8), dtype="u1", dimension_separator="/")
        z[:] = a
        s = scale0 * 2**i
        datasets.append({"path": p, "coordinateTransformations": [{"type": "scale", "scale": [s, s, s]}]})
    ax = [{"name": a, "type": "space", **({"unit": unit} if unit else {})} for a in axes]
    root.attrs["multiscales"] = [{"version": "0.4", "axes": ax, "datasets": datasets}]
    return root


def test_ome_group_default_level_is_its_first_dataset_and_axes_must_be_zyx(tmp_path: Path) -> None:
    arr = _rand_volume((16, 16, 16), seed=8)
    _ome_group(tmp_path / "g.zarr", arr, paths=("s0", "s1"))
    with zs.open_volume(str(tmp_path / "g.zarr")) as vol:
        assert vol.level == "s0" and vol.shape == (16, 16, 16) and vol.multiscales["level_index"] == 0
        assert vol.describe()["level"] == "s0" and vol.describe()["multiscales"]["axes"] == ["z", "y", "x"]
    with zs.open_volume(str(tmp_path / "g.zarr"), level="s1") as vol:
        assert vol.level == "s1" and vol.shape == (8, 8, 8)
        assert np.array_equal(vol.read_box((0, 0, 0), (8, 8, 8)), arr[::2, ::2, ::2])
    _ome_group(tmp_path / "xyz.zarr", arr, axes=("x", "y", "z"))
    with pytest.raises(zs.VolumeFormatError, match="not \\[z, y, x\\]"):
        zs.open_volume(str(tmp_path / "xyz.zarr"))


def test_pitch_comes_from_the_volume_name_or_micrometre_ome_scale(tmp_path: Path) -> None:
    assert zs.pitch_from_name("s3://b/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr") == 9.362
    assert zs.pitch_from_name("/data/scan-7.91um.zarr/0") == 7.91
    assert zs.pitch_from_name("/data/volume-1.2m-113keV.zarr") is None
    arr = _rand_volume((16, 16, 16), seed=2)
    named = tmp_path / "20250101000000-9.362um-1.2m-test.zarr"
    _ome_group(named, arr)
    with zs.open_volume(str(named)) as vol:
        got = zs.volume_pitch_from_metadata(vol)
        assert got["pitch_um"] == pytest.approx(9.362) and got["source"] == "volume name"
    with zs.open_volume(str(named), level="1") as vol:
        got = zs.volume_pitch_from_metadata(vol)
        assert got["pitch_um"] == pytest.approx(18.724) and "OME level scale 2" in got["source"]
    with zs.open_volume(str(named / "0")) as vol:  # the full-resolution array itself
        assert vol.level == "0" and vol.multiscales["level_index"] == 0
        assert zs.volume_pitch_from_metadata(vol)["pitch_um"] == pytest.approx(9.362)
    with zs.open_volume(str(named / "1")) as vol:  # a lower level opened by its own path: the group above says 2x
        assert vol.level == "1" and vol.multiscales["level_index"] == 1
        assert zs.volume_pitch_from_metadata(vol)["pitch_um"] == pytest.approx(18.724)
    with pytest.raises(zs.VolumeFormatError, match="does not apply"):
        zs.open_volume(str(named / "0"), level="1")
    um = tmp_path / "plain.zarr"
    _ome_group(um, arr, unit="micrometer", scale0=7.91)
    with zs.open_volume(str(um), level="1") as vol:
        got = zs.volume_pitch_from_metadata(vol)
        assert got["pitch_um"] == pytest.approx(15.82) and got["source"] == "OME multiscales scale in micrometer"
    nm = tmp_path / "nano.zarr"
    _ome_group(nm, arr, unit="nanometer", scale0=7910.0)
    with zs.open_volume(str(nm)) as vol:
        got = zs.volume_pitch_from_metadata(vol)
        assert got["pitch_um"] == pytest.approx(7.91) and "in micrometres" in got["source"]
    _ome_group(tmp_path / "anon.zarr", arr)
    with zs.open_volume(str(tmp_path / "anon.zarr")) as vol:
        assert zs.volume_pitch_from_metadata(vol) is None


def test_gp_shape_match_writer_scale_overlap_bound_and_bad_pitch(tmp_path: Path) -> None:
    firewall = fw.HoldoutFirewall()
    entry = firewall.raw_manifest["volumes"][0]
    hits = zs.match_gp_shape(entry["shape_zyx_L0"], firewall)
    assert [h["listed_volume_id"] for h in hits] == [str(entry["listed_volume_id"])] and hits[0]["matched_by"] == "shape"
    assert zs.match_gp_shape((10, 10, 10), firewall) == []

    import zarr

    w = zs.OmeZarrU8Writer(tmp_path / "o.zarr", (8, 8, 8), chunks=(4, 4, 4), pitch_um=9.362)
    ms = zarr.open_group(str(tmp_path / "o.zarr"), mode="r").attrs["multiscales"][0]
    assert ms["axes"][0]["unit"] == "micrometer"
    assert ms["datasets"][0]["coordinateTransformations"][0]["scale"] == [9.362] * 3
    assert w.describe()["ome_scale"] == "9.362 micrometer per voxel" and w.describe()["pitch_um"] == 9.362
    assert zarr.open_group(str(tmp_path / "o.zarr"), mode="r").attrs["vesuvius_lab_zroi"]["pitch_um"] == 9.362
    with pytest.raises(ValueError, match="positive finite"):
        zs.OmeZarrU8Writer(tmp_path / "bad.zarr", (8, 8, 8), pitch_um=float("nan"))

    strict = zs.plan_zroi((70, 20, 257), crop_size=32, core_size=16, stride=12, pitch_um=9.362)
    assert strict["max_crops_per_voxel"] == 1
    blend = zs.plan_zroi(
        (70, 20, 257), crop_size=32, core_size=16, stride=12, pitch_um=9.362, strict_single_crop=False
    )
    brute = 1
    for wl, st, pl in zip(blend["work"], blend["starts"], blend["plans"]):
        cover = np.zeros(wl, dtype=np.int64)
        for s0, (r0, r1, _w) in zip(st, pl):
            cover[s0 + r0 : s0 + r1] += 1
        brute *= int(cover.max())
    assert blend["max_crops_per_voxel"] == brute > 1

    for bad in (float("nan"), float("inf"), 0.0, -9.362):
        with pytest.raises(fw.HoldoutViolationError, match="UNCHECKABLE"):
            firewall.assert_inference_crop_legal((256, 256, 256), bad)


def _metadata_only_array(path: Path, shape) -> None:
    path.mkdir(parents=True)
    meta = {
        "zarr_format": 2, "shape": [int(v) for v in shape], "chunks": [128, 128, 128], "dtype": "|u1",
        "compressor": None, "fill_value": 0, "order": "C", "filters": None, "dimension_separator": "/",
    }
    (path / ".zarray").write_text(json.dumps(meta), encoding="utf-8")


def test_cli_plan_only_reads_pitch_from_the_name_and_refuses_conflicts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cli = _load_cli(tmp_path)
    arr = _rand_volume((40, 40, 40), seed=21)
    named = tmp_path / "PHercTEST" / "20250101000000-9.362um-1.2m-test.zarr"
    _ome_group(named, arr)
    assert cli.main(["--volume", str(named), "--plan-only"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["pitch_um"] == pytest.approx(9.362) and out["pitch_source"] == "volume name"
    assert out["tiling_from"] == "defaults (no --checkpoint)" and out["tiles_total"] == 1
    assert out["volume"]["level"] == "0" and out["max_crops_per_voxel"] == 1
    assert out["scroll_id"] == "PHercTEST" and out["scroll_id_source"] == "volume path"
    assert out["submission_check"] is None and out["frozen_config_sha256"] is None and out["volume_policy"] is None

    with pytest.raises(SystemExit, match="disagrees with the 9.362"):
        cli.main(["--volume", str(named), "--plan-only", "--pitch-um", "7.91"])
    # --scroll-id only names the scroll: it is recorded over the path's name, never refused
    assert cli.main(["--volume", str(named), "--plan-only", "--scroll-id", "PHerc0139"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["scroll_id"] == "PHerc0139" and out["scroll_id_source"] == "--scroll-id"
    assert out["scroll_id_in_path"] == "PHercTEST" and out["other_scroll_names"] == ["PHercTEST"]
    anon = tmp_path / "PHercTEST" / "anon.zarr"
    _ome_group(anon, arr)
    with pytest.raises(SystemExit, match="pass --pitch-um"):
        cli.main(["--volume", str(anon), "--plan-only"])
    # 256 voxels x 10 um is 2.56 mm: refused before anything is written
    with pytest.raises(fw.HoldoutViolationError, match="CROP LIMIT"):
        cli.main(["--volume", str(anon), "--plan-only", "--pitch-um", "10"])
    with pytest.raises(SystemExit, match="tile plan refused"):
        cli.main(["--volume", str(anon), "--plan-only", "--pitch-um", "9.362", "--stride", "200"])


def test_cli_runs_an_unnamed_volume_and_only_notes_a_gp_shape(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cli = _load_cli(tmp_path)
    entry = fw.HoldoutFirewall().raw_manifest["volumes"][0]
    copy = tmp_path / "mirror" / "volume.zarr"
    _metadata_only_array(copy, entry["shape_zyx_L0"])
    zmin = int(entry["z_holdout_min"])
    roi = ["--z-start", str(zmin - 100), "--z-end", str(zmin + 100), "--y-end", "300", "--x-end", "300"]
    # no scroll is needed, only the pitch the volume does not state
    with pytest.raises(SystemExit, match="pass --pitch-um"):
        cli.main(["--volume", str(copy), "--plan-only", *roi])
    assert cli.main(["--volume", str(copy), "--plan-only", "--pitch-um", "9.362", *roi]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["scroll_id"] is None and out["scroll_id_source"] is None and out["gp_volume"] is None
    assert [g["listed_volume_id"] for g in out["gp_volume_shape_match"]] == [str(entry["listed_volume_id"])]
    assert out["reserved_third"] is None and out["pitch_source"] == "--pitch-um"
    # naming another scroll describes the volume; it is not checked against the shape
    other = next(v["scroll_id"] for v in fw.HoldoutFirewall().raw_manifest["volumes"][1:])
    assert cli.main(["--volume", str(copy), "--plan-only", "--pitch-um", "9.362", "--scroll-id", other, *roi]) == 0
    assert json.loads(capsys.readouterr().out)["scroll_id"] == other


def test_submitted_config_check_needs_the_listed_checkpoint_and_config_hash(tmp_path: Path) -> None:
    w, c = "a" * 64, "b" * 64
    entry = {"name": "ema", "sha256": w.upper(), "frozen_inference_config_sha256": c}
    cli = stage_release_cli(tmp_path / "release", {"weights": [entry]})
    repo_weights = tmp_path / "release" / "WEIGHTS.json"
    assert cli.default_weights_json() == repo_weights.resolve()

    def check(path, *, repository: bool, allow: bool = False, **kw):
        kw = {"weights_sha256": w, "frozen_config_sha256": c, **kw}
        return cli.check_submitted_config(cli.read_weights_json(path, repository=repository), allow=allow, **kw)

    # only the repository's own WEIGHTS.json, by default or named by another spelling of its path, verifies a run
    for given in (None, tmp_path / "release" / "scripts" / ".." / "WEIGHTS.json"):
        path, repository = cli.weights_json_for_run(given)
        assert path == repo_weights.resolve() and repository is True
        rec = check(path, repository=repository)
        assert rec["status"] == cli.VERIFIED and rec["listed_as"] == ["ema"] and rec["problem"] is None
        assert rec["submitted_frozen_config_sha256"] == [c] and rec["checked_against"] == "the repository's WEIGHTS.json"
    # the bytes that were checked are the bytes whose hash is recorded, whatever the file holds later
    manifest = cli.read_weights_json(repo_weights, repository=True)
    first = hashlib.sha256(repo_weights.read_bytes()).hexdigest()
    repo_weights.write_text(json.dumps({"weights": []}), encoding="utf-8")
    rec = cli.check_submitted_config(manifest, weights_sha256=w, frozen_config_sha256=c, allow=False)
    assert rec["status"] == cli.VERIFIED and rec["weights_json_sha256"] == manifest["sha256"] == first
    repo_weights.write_text(json.dumps({"weights": [entry]}), encoding="utf-8")

    # another file never makes a run `verified`, even one that lists a config the repository's does not
    other_config = {"name": "ema", "sha256": w, "frozen_inference_config_sha256": "d" * 64}
    given = tmp_path / "elsewhere" / "WEIGHTS.json"
    given.parent.mkdir()
    given.write_text(json.dumps({"weights": [other_config]}), encoding="utf-8")
    path, repository = cli.weights_json_for_run(given)
    assert path == given and repository is False
    rec = check(path, repository=False, frozen_config_sha256="d" * 64)
    assert rec["status"] == cli.GIVEN_WEIGHTS_JSON_ONLY and rec["checked_against"] == "--weights-json"
    with pytest.raises(SystemExit, match="hashes to"):
        check(repo_weights, repository=True, frozen_config_sha256="d" * 64)

    for kw, match in (
        ({"frozen_config_sha256": "d" * 64}, "hashes to"),
        ({"weights_sha256": "e" * 64}, "not one of the weights"),
        ({"weights_sha256": "e" * 64, "frozen_config_sha256": None}, "not one of the weights"),
    ):
        with pytest.raises(SystemExit, match=match):
            check(repo_weights, repository=True, **kw)
        rec = check(repo_weights, repository=True, allow=True, **kw)
        assert rec["status"] == cli.NOT_SUBMITTED and rec["run_anyway_flag"] is True and match in rec["problem"]
    # before the checkpoint loads, only its listing is checked, and the status says so
    assert check(repo_weights, repository=True, frozen_config_sha256=None)["status"] == cli.LISTED_ONLY

    placeholder = tmp_path / "placeholder.json"
    placeholder.write_text(
        json.dumps({"weights": [{"sha256": w, "frozen_inference_config_sha256": "[[PLACEHOLDER: hash]]"}]}),
        encoding="utf-8",
    )
    no_list = tmp_path / "no_list.json"
    no_list.write_text("{}", encoding="utf-8")
    not_json = tmp_path / "not_json.json"
    not_json.write_bytes(b"\xff\xfe{")
    for path, match in (
        (placeholder, "without a frozen_inference_config_sha256"),
        (no_list, "no 'weights' list"),
        (not_json, "cannot be read as JSON"),
        (tmp_path / "missing.json", "cannot be read"),
        (None, "no WEIGHTS.json"),
    ):
        for repository in (True, False):
            with pytest.raises(SystemExit, match=match):
                check(path, repository=repository)
    # a release without WEIGHTS.json verifies nothing
    bare = stage_release_cli(tmp_path / "bare")
    assert bare.default_weights_json() is None and bare.weights_json_for_run(None) == (None, False)


# ---------------------------------------------------------------------------------------------------------
# review round 2: response heads checked before bodies, store-name pitch, stated pitch authoritative,
# levels opened by path, output transforms, staged publication
# ---------------------------------------------------------------------------------------------------------


def test_http_store_checks_the_head_before_reading_the_body(monkeypatch: pytest.MonkeyPatch) -> None:
    import gzip

    import httpx

    class Recording(httpx.SyncByteStream):
        def __init__(self, body: bytes) -> None:
            self.body, self.read = body, False

        def __iter__(self):
            self.read = True
            yield self.body

    def store_for(status: int, headers: dict, body: bytes = b"", *, stream=None):
        sent = stream or httpx.ByteStream(body)
        return _http_store(lambda _r: httpx.Response(status, headers=headers, stream=sent))

    # a range that ends past the object's own declared end, and an object size no store can have
    with pytest.raises(zs.VolumeReadError, match="impossible Content-Range"):
        store_for(206, {"Content-Range": "bytes 16-19/16"}, DATA[:4]).get_range("a", 16, 4)
    with pytest.raises(zs.VolumeReadError, match="impossible Content-Range"):
        store_for(206, {"Content-Range": f"bytes 0-19/{2**64}"}, DATA[:20]).read_shard_index("a", 20, at_end=False)
    # a 1 GiB range declared for a 4-byte request is refused before any of its body is read
    big = Recording(b"x" * 4)
    with pytest.raises(zs.VolumeReadError, match="asked for bytes 0-3"):
        store_for(206, {"Content-Range": "bytes 0-1073741823/1073741824"}, stream=big).get_range("a", 0, 4)
    assert big.read is False
    # an unsolicited 206 to a whole-object GET, and a coded body when identity was asked for
    with pytest.raises(zs.VolumeReadError, match="partial response"):
        store_for(206, {"Content-Range": "bytes 0-3/1024"}, DATA[:4]).get("a")
    coded = gzip.compress(DATA[:8])
    with pytest.raises(zs.VolumeReadError, match="Content-Encoding"):
        store_for(206, {"Content-Range": "bytes 0-7/1024", "Content-Encoding": "gzip"}, coded).get_range("a", 0, 8)
    # a body longer than its Content-Range is cut off while it streams
    with pytest.raises(zs.VolumeReadError, match="grew past"):
        store_for(206, {"Content-Range": "bytes 0-3/1024"}, DATA[:100]).get_range("a", 0, 4)
    # whole objects: over the limit by Content-Length (not read), or by growing past it while streaming
    monkeypatch.setattr(zs, "MAX_WHOLE_OBJECT_BYTES", 512)
    huge = Recording(DATA)
    with pytest.raises(zs.VolumeReadError, match="over the 512"):
        store_for(200, {"Content-Length": "1024"}, stream=huge).get("a")
    assert huge.read is False
    with pytest.raises(zs.VolumeReadError, match="grew past"):
        store_for(200, {}, DATA).get("a")
    # a body shorter than its Content-Length is retried, then refused
    with pytest.raises(zs.VolumeReadError, match="promised 300 bytes"):
        _http_store(lambda _r: _streamed(200, DATA[:100], content_length=300), max_retries=1).get("a")
    # an in-memory response whose body was loaded when it was built still reads
    assert _http_store(lambda _r: httpx.Response(200, content=DATA[:256])).get("a") == DATA[:256]


def test_shard_sizes_no_store_can_have_are_refused(tmp_path: Path) -> None:
    arr = _rand_volume((16, 16, 16), seed=13)
    _write_v3_sharded(tmp_path / "v.zarr", arr, shard=(16, 16, 16), inner=(8, 8, 8))
    with zs.open_volume(str(tmp_path / "v.zarr")) as vol:
        index = np.array([[0, 10]] * 8, dtype=np.uint64)
        with pytest.raises(zs.VolumeFormatError, match="not plausible"):
            vol._check_shard_index("c/0/0/0", index, 2**64 + 132, 132)


def test_pitch_comes_only_from_the_store_name_and_unusable_scales_are_refused(tmp_path: Path) -> None:
    import zarr

    assert zs.pitch_from_name("/archive-9um-run/PHercTEST/scan.zarr") is None
    assert zs.pitch_from_name("/archive-9um-run/PHercTEST/scan-7.91um.zarr/0") == 7.91
    assert zs.pitch_from_name("https://h.test/b-8um-x/vol-9.362um-1.2m.zarr/s1") == 9.362
    assert zs.pitch_from_name("/data/scan-9.362um-test/0") is None  # no .zarr store name
    arr = _rand_volume((16, 16, 16), seed=5)
    plain = tmp_path / "PHercTEST" / "scan-9.362um-test.zarr"  # a group without OME multiscales
    root = zarr.open_group(str(plain), mode="w")
    for name in ("0", "s1"):
        root.create_dataset(name, shape=arr.shape, chunks=(8, 8, 8), dtype="u1", dimension_separator="/")[:] = arr
    with zs.open_volume(str(plain)) as vol:
        assert zs.volume_pitch_from_metadata(vol)["pitch_um"] == pytest.approx(9.362)
    with zs.open_volume(str(plain / "0")) as vol:
        assert zs.volume_pitch_from_metadata(vol)["pitch_um"] == pytest.approx(9.362)
    for level_path, level in ((plain / "s1", None), (plain, "s1")):  # any other level: its scale is unknown
        with zs.open_volume(str(level_path), level=level) as vol:
            assert vol.multiscales is None and zs.volume_pitch_from_metadata(vol) is None

    def ome(name: str, *, axes: list, scale0: list, extra: list | None = None) -> Path:
        g = _ome_group(tmp_path / name, arr)
        ms = g.attrs["multiscales"][0]
        ms["axes"] = axes
        ms["datasets"][0]["coordinateTransformations"] = [{"type": "scale", "scale": scale0}, *(extra or [])]
        g.attrs["multiscales"] = [ms]
        return tmp_path / name

    um = [{"name": a, "type": "space", "unit": "micrometer"} for a in "zyx"]
    for path, match in (
        (ome("aniso.zarr", axes=um, scale0=[12.0, 9.0, 9.0]), "isotropic"),
        (ome("zero.zarr", axes=um, scale0=[0.0, 0.0, 0.0]), "isotropic"),
        (ome("partial.zarr", axes=[um[0], {"name": "y"}, {"name": "x"}], scale0=[9.0] * 3), "some axes only"),
        (ome("time.zarr", axes=[{"name": a, "unit": "second"} for a in "zyx"], scale0=[9.0] * 3), "not lengths"),
    ):
        with zs.open_volume(str(path)) as vol, pytest.raises(zs.VolumeFormatError, match=match):
            zs.volume_pitch_from_metadata(vol)
    px = ome("vx-9.362um-x.zarr", axes=[{"name": a, "unit": "pixel"} for a in "zyx"], scale0=[1.0] * 3)
    with zs.open_volume(str(px)) as vol:  # voxel units state no physical scale: the store name does
        assert zs.volume_pitch_from_metadata(vol)["source"] == "volume name"
    bad = ome("affine.zarr", axes=um, scale0=[9.0] * 3, extra=[{"type": "affine", "affine": [[1, 0, 0, 0]] * 3}])
    with pytest.raises(zs.VolumeFormatError, match="unsupported coordinate transformation"):
        zs.open_volume(str(bad))


def test_writer_carries_the_input_levels_axes_and_transforms(tmp_path: Path) -> None:
    import zarr

    arr = _rand_volume((16, 16, 16), seed=9)
    g = _ome_group(tmp_path / "t.zarr", arr, unit="micrometer", scale0=9.0)
    ms = g.attrs["multiscales"][0]
    ms["datasets"][0]["coordinateTransformations"].append({"type": "translation", "translation": [100, 200, 300]})
    ms["coordinateTransformations"] = [{"type": "scale", "scale": [1, 1, 1]}]
    g.attrs["multiscales"] = [ms]
    with zs.open_volume(str(tmp_path / "t.zarr")) as vol:
        w = zs.OmeZarrU8Writer(
            tmp_path / "o.zarr", vol.shape, chunks=(8, 8, 8), pitch_um=9.0, source_multiscales=vol.multiscales
        )
    out = zarr.open_group(str(tmp_path / "o.zarr"), mode="r").attrs["multiscales"][0]
    assert out["datasets"][0]["coordinateTransformations"] == [
        {"type": "scale", "scale": [9.0, 9.0, 9.0]},
        {"type": "translation", "translation": [100.0, 200.0, 300.0]},
    ]
    assert out["coordinateTransformations"] == [{"type": "scale", "scale": [1.0, 1.0, 1.0]}]
    assert [a["unit"] for a in out["axes"]] == ["micrometer"] * 3 and "copied" in w.describe()["ome_scale"]
    assert w.describe()["format"].endswith("voxel-aligned with the input array")


def test_cli_uses_the_pitch_the_volume_states_and_reads_only_full_resolution(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cli = _load_cli(tmp_path)
    arr = _rand_volume((40, 40, 40), seed=23)
    g = tmp_path / "PHercTEST" / "ome.zarr"
    _ome_group(g, arr, unit="micrometer", scale0=9.77)
    # 256 x 9.77 um is 2.501 mm: a --pitch-um that agrees within tolerance cannot shrink the crop under the limit
    with pytest.raises(fw.HoldoutViolationError, match="CROP LIMIT"):
        cli.main(["--volume", str(g), "--plan-only", "--pitch-um", "9.765"])
    with pytest.raises(SystemExit, match="disagrees with the 9.77"):
        cli.main(["--volume", str(g), "--plan-only", "--pitch-um", "9.0"])
    ok = tmp_path / "PHercTEST" / "ok.zarr"
    _ome_group(ok, arr, unit="micrometer", scale0=9.362)
    assert cli.main(["--volume", str(ok), "--plan-only", "--pitch-um", "9.36"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["pitch_um"] == pytest.approx(9.362) and out["pitch_source"] == "OME multiscales scale in micrometer"
    for argv in (["--volume", str(ok), "--level", "1"], ["--volume", str(ok / "1")]):
        with pytest.raises(SystemExit, match="downsampled level"):
            cli.main([*argv, "--plan-only", "--pitch-um", "18.724"])
    assert cli.main(["--volume", str(ok / "0"), "--plan-only"]) == 0  # level 0 by its own path
    assert json.loads(capsys.readouterr().out)["pitch_um"] == pytest.approx(9.362)
    aniso = tmp_path / "PHercTEST" / "aniso.zarr"
    a = _ome_group(aniso, arr, unit="micrometer", scale0=9.0)
    ms = a.attrs["multiscales"][0]
    ms["datasets"][0]["coordinateTransformations"] = [{"type": "scale", "scale": [12.0, 9.0, 9.0]}]
    a.attrs["multiscales"] = [ms]
    with pytest.raises(SystemExit, match="cannot be used"):
        cli.main(["--volume", str(aniso), "--plan-only", "--pitch-um", "9.0"])


