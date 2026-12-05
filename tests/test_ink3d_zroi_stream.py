"""Streaming z-ROI predictor: chunked readers (Zarr v2, sharded Zarr v3), writer, tile plan, and parity with
`predict_z_roi_paired_face`, air skipping and the `predict_z_roi.py` CLI."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from vesuvius_lab import ink3d_firewall as fw
from vesuvius_lab import ink3d_paired_face as pf
from vesuvius_lab import ink3d_zroi_stream as zs

HAS_TORCH = importlib.util.find_spec("torch") is not None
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


# ---------------------------------------------------------------------------------------------------------
# streaming predictor (torch)
# ---------------------------------------------------------------------------------------------------------


def _small_model(seed: int = 7):
    import torch

    torch.manual_seed(seed)
    model = pf.build_paired_face_student_3d(widths=(8, 16, 16, 24, 32))
    model.eval()
    return model


@pytest.mark.skipif(not HAS_TORCH, reason="torch required")
@pytest.mark.parametrize(
    ("strict", "core", "stride", "roi"),
    [
        (True, 16, 16, ((5, 3, 2), (70, 60, 47))),
        (True, 24, 12, ((0, 0, 0), (52, 47, 64))),
        (True, 16, 16, ((10, 30, 4), (30, 50, 60))),  # ROI thinner than a crop on two axes: edge padding
        (False, 16, 12, ((5, 3, 2), (70, 60, 47))),
    ],
)
def test_streamed_roi_equals_in_memory_predictor(tmp_path: Path, strict: bool, core: int, stride: int, roi) -> None:
    import zarr

    model = _small_model()
    arr = _rand_volume((80, 64, 64), seed=21)
    z = zarr.open(str(tmp_path / "v.zarr"), mode="w", shape=arr.shape, chunks=(16, 16, 16), dtype="u1", compressor=None)
    z[:] = arr
    lo, hi = roi
    want = pf.predict_z_roi_paired_face(
        model, arr[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]], crop_size=32, core_size=core, stride=stride,
        taper_vx=4, pitch_um=9.362, strict_single_crop=strict,
    )
    for vol in (zs.ArrayVolume(arr), zs.open_volume(str(tmp_path / "v.zarr"), cache_bytes=1 << 22, workers=4)):
        mem = zs.MemoryWriter(lo, hi)
        stats = zs.stream_predict_zroi(
            model, vol, mem, roi_low=lo, roi_high=hi, pitch_um=9.362, crop_size=32, core_size=core, stride=stride,
            taper_vx=4, strict_single_crop=strict, air_max_u8=None,
        )
        vol.close()
        assert stats["tiles_inferred"] == stats["tiles_total"] and stats["tiles_skipped_air"] == 0
        assert mem.array.shape == want.shape
        if strict:
            assert np.array_equal(mem.array, want)
        else:
            np.testing.assert_allclose(mem.array, want, rtol=0, atol=1e-6)


@pytest.mark.skipif(not HAS_TORCH, reason="torch required")
def test_air_tiles_skip_the_forward_pass_and_stay_zero() -> None:
    model = _small_model(seed=3)
    rng = np.random.default_rng(4)
    arr = rng.integers(0, 12, size=(64, 64, 96), dtype=np.uint8)  # air: max <= 16
    arr[:, :, 60:] = rng.integers(90, 220, size=(64, 64, 36), dtype=np.uint8)  # papyrus on the far x side
    lo, hi = (0, 0, 0), arr.shape
    full = pf.predict_z_roi_paired_face(model, arr, crop_size=32, core_size=16, stride=16, pitch_um=9.362)
    plan = zs.plan_zroi(arr.shape, crop_size=32, core_size=16, stride=16, pitch_um=9.362)
    want = full.copy()
    n_air = 0
    zs_, ys_, xs_ = plan["starts"]
    for zi, z0 in enumerate(zs_):
        for yi, y0 in enumerate(ys_):
            for xi, x0 in enumerate(xs_):
                if int(arr[z0 : z0 + 32, y0 : y0 + 32, x0 : x0 + 32].max()) <= 16:
                    n_air += 1
                    (rz0, rz1, _), (ry0, ry1, _), (rx0, rx1, _) = (
                        plan["plans"][0][zi], plan["plans"][1][yi], plan["plans"][2][xi],
                    )
                    want[z0 + rz0 : z0 + rz1, y0 + ry0 : y0 + ry1, x0 + rx0 : x0 + rx1] = 0.0
    assert 0 < n_air < plan["tiles_total"]
    mem = zs.MemoryWriter(lo, hi)
    stats = zs.stream_predict_zroi(
        model, zs.ArrayVolume(arr), mem, roi_low=lo, roi_high=hi, pitch_um=9.362, crop_size=32, core_size=16,
        stride=16, air_max_u8=16,
    )
    assert stats["tiles_skipped_air"] == n_air and stats["tiles_inferred"] == plan["tiles_total"] - n_air
    assert np.array_equal(mem.array, want)
    # blend mode treats a skipped tile as predicting 0 and still normalizes by every tile's weight
    mem_b = zs.MemoryWriter(lo, hi)
    zs.stream_predict_zroi(
        model, zs.ArrayVolume(arr), mem_b, roi_low=lo, roi_high=hi, pitch_um=9.362, crop_size=32, core_size=16,
        stride=12, taper_vx=4, strict_single_crop=False, air_max_u8=16,
    )
    assert np.isfinite(mem_b.array).all() and float(mem_b.array[:, :, :8].max()) == 0.0
    with pytest.raises(ValueError, match="in memory"):
        zs.stream_predict_zroi(
            model, zs.ArrayVolume(arr), mem_b, roi_low=lo, roi_high=hi, pitch_um=9.362, crop_size=32,
            core_size=16, stride=12, strict_single_crop=False, max_blend_bytes=1024,
        )


def _save_checkpoint(path: Path, model, *, crop: int = 32, core: int = 16, stride: int = 16) -> str:
    import torch

    from vesuvius_lab import ink3d_stage1_trainer as st1

    torch.save(
        {
            "schema": st1.STAGE1_CHECKPOINT_SCHEMA,
            "variant": "ema",
            "step": 3,
            "model_kwargs": st1.paired_face_model_kwargs(model),
            "state_dict": model.state_dict(),
            "config": {"crop_size_infer": crop, "core_size_infer": core, "stride_infer": stride, "soft_gate_eval": False},
        },
        path,
    )
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_cli():
    spec = importlib.util.spec_from_file_location("predict_z_roi_cli", REPO / "scripts" / "predict_z_roi.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["predict_z_roi_cli"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.skipif(not HAS_TORCH, reason="torch required")
def test_predict_z_roi_cli_writes_aligned_uint8_zarr_and_receipt(tmp_path: Path) -> None:
    import zarr

    cli = _load_cli()
    model = _small_model(seed=12)
    ckpt = tmp_path / "paired_face_ema.pth"
    sha = _save_checkpoint(ckpt, model)
    arr = _rand_volume((60, 48, 50), seed=31)
    arr[:, :, :40] = 3  # an air slab: the tiles starting at x=0 see only air
    vol_path = tmp_path / "PHercTEST" / "volume.zarr"
    root = zarr.open_group(str(vol_path), mode="w")
    lvl = root.create_dataset("0", shape=arr.shape, chunks=(16, 16, 16), dtype="u1", dimension_separator="/")
    lvl[:] = arr
    out = tmp_path / "run"
    rc = cli.main(
        ["--volume", str(vol_path), "--checkpoint", str(ckpt), "--checkpoint-sha256", sha, "--out-dir", str(out),
         "--pitch-um", "9.362", "--z-start", "4", "--z-end", "56", "--device", "cpu", "--workers", "2",
         "--progress-every", "0"]
    )
    assert rc == 0
    rec = json.loads((out / zs.ZROI_RECEIPT_NAME).read_text(encoding="utf-8"))
    for key in ("tiles_total", "tiles_skipped_air", "tiles_inferred", "ms_per_inferred_tile", "weights_sha256"):
        assert key in rec, key
    assert rec["weights_sha256"] == sha and rec["scroll_id"] == "PHercTEST" and rec["gp_volume"] is None
    assert rec["inputs"]["meshes"] == [] and rec["inputs"]["transforms"] == []
    assert rec["tiles_inferred"] + rec["tiles_skipped_air"] == rec["tiles_total"] and rec["tiles_skipped_air"] > 0
    assert rec["frozen_config"]["stride"] == 16 and rec["frozen_config"]["tiling"] == "strict_single_crop"
    assert len(rec["frozen_config_sha256"]) == 64

    want = np.zeros(arr.shape, dtype=np.float32)
    full = pf.predict_z_roi_paired_face(model, arr[4:56], crop_size=32, core_size=16, stride=16, pitch_um=9.362)
    plan = zs.plan_zroi((52, 48, 50), crop_size=32, core_size=16, stride=16, pitch_um=9.362)
    sub = arr[4:56]
    for zi, z0 in enumerate(plan["starts"][0]):
        for yi, y0 in enumerate(plan["starts"][1]):
            for xi, x0 in enumerate(plan["starts"][2]):
                if int(sub[z0 : z0 + 32, y0 : y0 + 32, x0 : x0 + 32].max()) <= 16:
                    (rz0, rz1, _), (ry0, ry1, _), (rx0, rx1, _) = (
                        plan["plans"][0][zi], plan["plans"][1][yi], plan["plans"][2][xi],
                    )
                    full[z0 + rz0 : z0 + rz1, y0 + ry0 : y0 + ry1, x0 + rx0 : x0 + rx1] = 0.0
    want[4:56] = full
    got = zarr.open_group(str(out / zs.ZROI_OUTPUT_NAME), mode="r")["0"][:]
    assert got.shape == arr.shape and got.dtype == np.uint8
    assert np.array_equal(got, zs.quantize_u8(want)[0])

    # a second run into the same directory is refused, and PHerc0841 stays sealed before anything loads
    with pytest.raises(SystemExit, match="not empty"):
        cli.main(["--volume", str(vol_path), "--checkpoint", str(ckpt), "--out-dir", str(out), "--pitch-um", "9.362"])
    with pytest.raises(fw.HoldoutViolationError, match="SEALED"):
        cli.main(
            ["--volume", str(vol_path), "--checkpoint", str(ckpt), "--out-dir", str(tmp_path / "x"),
             "--pitch-um", "9.362", "--scroll-id", "PHerc0841"]
        )
    assert not (tmp_path / "x").exists()
    plan_rc = cli.main(["--volume", str(vol_path), "--pitch-um", "9.362", "--plan-only"])
    assert plan_rc == 0
