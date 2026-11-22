"""HerculeX isolation: the guard outside and the driver inside, against a stand-in HerculeX.

The stand-in mimics exactly the parts of ``adambetka2/HerculeX@9f59e96`` the driver calls
(``storage.data_roots``, ``runner.stage_queue``, ``detect_nodes``, ``run_levels``, the sampler),
so the four verified pitfalls are exercised without a GPU, a network or the real checkout.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from vesuvius_lab import herculex_driver as driver
from vesuvius_lab import herculex_guard as guard
from vesuvius_lab import tifxyz

SAMPLE, VOLUME, UNIT = "PHerc0139", "20250728140407", "rows-0011-0023"
OTHER_VOLUME = "20250820105138"  # one of the six finer PHerc0139 scans the default selector prefers
SOURCE = (
    "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
    "PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/1"
)
CONSTANTS = {
    "unit_rows": 12, "cell": 8, "detect_floor_gib": 30, "sampling_floor_bytes": 22 * 2**30,
    "sampling_room_bytes": 25 * 2**30, "mesh_smoothing_cells": 1.5, "bridge_cells": 8,
    "sampling": "mesh-bridged-8-smoothed-1.5", "sheet_level": 1,
}
UNIT_SPEC = {
    "name": UNIT,
    "rows": [11, 23],
    "level": 1,
    "cell_planes": [184, 360],
    "level_shape_zyx": [64, 4, 4],
}


class FakeStore:
    """A brick store with three bricks fetched, one masked out and none unknown."""

    def __init__(self, folder):
        meta = json.loads((Path(folder) / "meta.json").read_text())
        self.source, self.shape, self.brick, self.size = meta["source"], (64, 4, 4), (2, 2, 2), 8
        self.offsets = np.full((32, 2, 2), -2, dtype=np.int64)
        for slot, index in enumerate([(11, 0, 0), (11, 0, 1), (22, 1, 1)]):
            self.offsets[index] = slot * 8
        self.offsets[5, 0, 0] = -1  # outside the unit's rows: never asked for
        self._data = np.arange(24, dtype=np.uint8)

    def read_brick(self, index):
        offset = int(self.offsets[index])
        return self._data[offset : offset + 8].reshape(2, 2, 2)


def make_hx(root: Path, *, free_gib=200.0, volume=VOLUME, extra_env_root=None):
    """A stand-in for the HerculeX modules, writing into ``root`` like the real ones."""
    data = Path(extra_env_root or root)
    outputs = data / "outputs" / "unwrapping"
    log: list[str] = []
    record_name = "record.json"

    def scan_folder(sample, vol, *, route):
        return Path(route) / sample / vol

    def done(folder, method=None, same_output=()):
        path = Path(folder) / record_name
        if not path.is_file():
            return False
        return method is None or json.loads(path.read_text()).get("method") in (method, *same_output)

    roots = SimpleNamespace(
        DATA=data, LIBRARY=data / "library", OUTPUTS=data / "outputs",
        SCAN_CATALOG=data / "library" / "catalog", RAW_SCANS=data / "library" / "raw",
        CT_CHUNKS=data / "outputs" / "cache" / "chunks", NODE_ROUTE=outputs / "nodes",
        DETECTION_WORK=outputs / "detection-work", LEVEL_ROUTE=outputs / "level",
        KERNELS=root / "runtime" / "kernels", SCRATCH=root / "runtime" / "scratch",
        ct_bricks=lambda sample, store: data / "library" / "cache" / "bricks" / sample / store,
        scan_folder=scan_folder, stage_folder=lambda scan, stage: Path(scan) / stage,
    )
    row = {
        "sample": SAMPLE, "volume": volume, "voxel_um": 9.362,
        "products": {"ome-zarr": "PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/"},
        "roots": {"ome-zarr": "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"},
    }
    nodes_folder = roots.NODE_ROUTE / SAMPLE / volume / "nodes"

    def jobs(samples, band, volume_arg=None):
        log.append(f"jobs band={band} volume={volume_arg}")
        nodes_folder.mkdir(parents=True, exist_ok=True)
        planned = [(0, 12, 2, 184), (11, 23, 184, 360), (22, 34, 360, 536)]
        for first, last, low, high in planned:
            folder = nodes_folder / f"{'band' if band else 'rows'}-{first:04d}-{last:04d}"
            if not done(folder, "sheets-method"):
                yield {
                    "row": row,
                    "level": 1,
                    "shape": [64, 4, 4],
                    "rows": (first, last),
                    "planes": (low, high),
                    "out": folder,
                }

    def fetch_chunk(job):
        log.append(f"fetch {job['out'].name}")
        work = roots.DETECTION_WORK / SAMPLE / job["row"]["volume"] / f"L1-{job['rows'][0]:04d}-{job['rows'][1]:04d}"
        work.mkdir(parents=True, exist_ok=True)
        (work / "meta.json").write_text(
            json.dumps(
                {"source": "PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr//1"}
            )
        )
        return work

    def detect_chunk(job, fetched):
        log.append(f"detect {job['out'].name} from {fetched.result().name}")
        job["out"].mkdir(parents=True, exist_ok=True)
        (job["out"] / record_name).write_text(json.dumps({
            "sample": job["row"]["sample"], "volume": job["row"]["volume"], "level": job["level"],
            "rows": list(job["rows"]), "unit_rows": 12, "cell_planes": list(job["planes"]),
            "method": "sheets-method",
        }))
        (job["out"] / "nodes.zst").write_bytes(b"detected nodes")
        (job["out"] / "cells.zst").write_bytes(b"detected cells")
        return 0

    def units(samples, band=False, volume_arg=None):
        for nodes in sorted(nodes_folder.glob("*")):
            out = roots.LEVEL_ROUTE / SAMPLE / volume / "pieces" / nodes.name
            if not done(out, "pieces-method"):
                yield nodes, out

    def run(samples, band=False, *, volume=None):
        log.append(f"levels band={band} volume={volume}")
        for nodes, out in units(set(samples), band, volume):
            out.mkdir(parents=True, exist_ok=True)
            (out / record_name).write_text(json.dumps({
                "sample": SAMPLE, "volume": volume, "level": 1, "nodes": 10, "pieces": [{}, {}],
                "area_cm2": 3.0, "method": "pieces-method",
            }))

    lock = SimpleNamespace(close=lambda: log.append("unlock"))
    hx = SimpleNamespace(
        roots=roots,
        stage_queue=SimpleNamespace(
            done=done, RECORD=record_name, record_of=lambda folder: json.loads((Path(folder) / record_name).read_text()),
            stage_lock=lambda path: (log.append("lock"), lock)[1],
        ),
        detect_nodes=SimpleNamespace(
            CHUNK_ROWS=12, FLOOR_GIB=30, PASSES=3, METHOD="sheets-method", SAME_OUTPUT=[],
            jobs=jobs, fetch_chunk=fetch_chunk, detect_chunk=detect_chunk,
        ),
        gpu_nodes=SimpleNamespace(gpu_library=lambda: log.append("gpu_library")),
        kernel_bindings=SimpleNamespace(CELL=8),
        run_levels=SimpleNamespace(METHOD="pieces-method", SAME_OUTPUT=[], units=units, run=run),
        sampler=SimpleNamespace(
            FLOOR_BYTES=22 * 2**30, ROOM_BYTES=25 * 2**30, MESH_SMOOTHING_CELLS=1.5, BRIDGE_CELLS=8,
            SAMPLING="mesh-bridged-8-smoothed-1.5",
        ),
        catalog=SimpleNamespace(load=dict, survey_volumes=lambda samples: [row]),
        scan_choice=SimpleNamespace(sheet_level=lambda voxel_um: 1),
        brick_store=SimpleNamespace(BrickStore=FakeStore),
        parallel_fetch=SimpleNamespace(FETCHER="curl"),
        fetch_urls=SimpleNamespace(library=lambda: log.append("build fetch_urls")),
        piece_kernels=SimpleNamespace(library=lambda: log.append("build piece_kernels")),
        level_kernels=SimpleNamespace(library=lambda: log.append("build level_kernels")),
        tifffile=SimpleNamespace(imwrite=lambda path, array: tifxyz.write_float_tiff(Path(path), array)),
        log=log,
    )
    return hx


META = {
    "shape": [64, 4, 4],
    "chunks": [2, 2, 2],
    "dtype": "|u1",
    "fill_value": 0,
    "order": "C",
    "filters": None,
    "dimension_separator": "/",
    "compressor": None,
    "zarr_format": 2,
}
META_BYTES = json.dumps(META).encode()
BRICK_BYTES = {
    key: bytes(range(i * 8, i * 8 + 8)) for i, key in enumerate(("11/0/0", "11/0/1", "22/1/1"))
}
INVENTORY = driver.canonical_hash(
    [
        [key, len(data), hashlib.md5(data, usedforsecurity=False).hexdigest()]
        for key, data in BRICK_BYTES.items()
    ]
)
CONTENT_DIGEST = hashlib.sha256(
    b"".join(key.encode() + b":" + data for key, data in BRICK_BYTES.items())
).hexdigest()


@pytest.fixture(autouse=True)
def level_metadata(monkeypatch):
    monkeypatch.setattr(driver, "read_level_metadata", lambda source: META_BYTES)


def request(root: Path, **extra):
    return {
        "sample": SAMPLE,
        "volume": VOLUME,
        "voxel_um": 9.362,
        "data_root": str(root),
        "stage_id": "stage-v2",
        "freeze_digest": "d" * 64,
        "brick_inventory": {
            "present": 3,
            "absent": 45,
            "sha256": INVENTORY,
            "content_sha256": CONTENT_DIGEST,
        },
        "level_1": {
            "shape_zyx": META["shape"],
            "chunks": META["chunks"],
            "zarray_sha256": hashlib.sha256(META_BYTES).hexdigest(),
        },
        "unit": UNIT_SPEC,
        "expected_constants": CONSTANTS,
        "expected_raw_source": SOURCE,
        **extra,
    }


@pytest.fixture
def free_space(monkeypatch):
    def set_free(gib):
        monkeypatch.setattr(driver, "free_gib", lambda path: gib)

    set_free(200.0)
    return set_free


# ---------------------------------------------------------------- pitfall 1: isolated root


def test_preflight_reports_every_root_inside_the_isolated_directory(tmp_path, free_space, monkeypatch):
    monkeypatch.setattr(driver, "nvrtc_libraries", lambda: {
        "libcuda": "libcuda.so.1", "libnvrtc": "/w/libnvrtc.so.13", "libnvrtc_from_wheel": True,
        "libnvrtc_builtins": ["/w/libnvrtc-builtins.so.13.2"],
    })
    hx = make_hx(tmp_path)
    report = driver.preflight(request(tmp_path), hx)
    assert set(report["roots"]) == {
        "DATA", "LIBRARY", "OUTPUTS", "SCAN_CATALOG", "RAW_SCANS", "CT_CHUNKS", "CT_BRICKS",
        "NODE_ROUTE", "DETECTION_WORK", "LEVEL_ROUTE",
    }
    assert all(Path(p) == tmp_path or tmp_path in Path(p).parents for p in report["roots"].values())
    assert report["constants"] == CONSTANTS and report["nvrtc"]["kernel_compiled"] is True
    # the GPU kernel first, then every C kernel HerculeX would otherwise build mid-run
    assert hx.log == ["gpu_library", "build fetch_urls", "build piece_kernels", "build level_kernels"]
    assert report["c_kernels_built"] == ["fetch_urls", "piece_kernels", "level_kernels"] and report["fetcher"] == "curl"
    assert report["scratch_free_gib"] == 200.0


def test_a_redirected_data_folder_is_refused(tmp_path):
    # What HERCULEX_OUTPUTS / HERCULEX_CHUNKS / HERCULEX_BRICKS (or the legacy DISC names) do.
    hx = make_hx(tmp_path / "isolated")
    hx.roots.CT_CHUNKS = tmp_path / "shared-cache" / "chunks"
    with pytest.raises(driver.DriverError, match="outside the isolated root.*CT_CHUNKS"):
        driver.preflight(request(tmp_path / "isolated"), hx)
    hx = make_hx(tmp_path / "isolated")
    hx.roots.ct_bricks = lambda sample, store: tmp_path / "bricks" / sample / "ct_bricks" / store
    with pytest.raises(driver.DriverError, match="CT_BRICKS"):
        driver.preflight(request(tmp_path / "isolated"), hx)


def test_preflight_refuses_changed_upstream_constants(tmp_path, monkeypatch):
    monkeypatch.setattr(driver, "nvrtc_libraries", lambda: {"libnvrtc": "x", "libnvrtc_builtins": ["y"]})
    hx = make_hx(tmp_path)
    hx.detect_nodes.CHUNK_ROWS = 6  # HERCULEX_UNIT_ROWS=6 would cut differently named, overlapping units
    with pytest.raises(driver.DriverError, match="unit_rows"):
        driver.preflight(request(tmp_path), hx)


def test_a_foreign_scan_in_the_root_is_refused(tmp_path, free_space, monkeypatch):
    monkeypatch.setattr(driver, "nvrtc_libraries", lambda: {"libnvrtc": "x", "libnvrtc_builtins": ["y"]})
    hx = make_hx(tmp_path)
    (hx.roots.NODE_ROUTE / SAMPLE / OTHER_VOLUME / "nodes").mkdir(parents=True)
    with pytest.raises(driver.DriverError, match="scans other than PHerc0139:20250728140407"):
        driver.preflight(request(tmp_path), hx)


# ---------------------------------------------------------------- pitfall 3: NVRTC first


def test_preflight_stops_without_nvrtc_builtins(tmp_path, monkeypatch):
    monkeypatch.setattr(driver, "nvrtc_libraries", lambda: {"libnvrtc": "libnvrtc.so", "libnvrtc_builtins": []})
    hx = make_hx(tmp_path)
    with pytest.raises(driver.DriverError, match="libnvrtc-builtins"):
        driver.preflight(request(tmp_path), hx)
    assert hx.log == []  # the kernel was not even attempted


def test_preflight_surfaces_a_kernel_that_does_not_compile(tmp_path, monkeypatch):
    monkeypatch.setattr(driver, "nvrtc_libraries", lambda: {"libnvrtc": "x", "libnvrtc_builtins": ["y"]})
    hx = make_hx(tmp_path)

    def broken():
        raise RuntimeError("NVRTC could not compile kernel.cu")

    hx.gpu_nodes.gpu_library = broken
    with pytest.raises(RuntimeError, match="NVRTC could not compile"):
        driver.preflight(request(tmp_path), hx)


def test_preflight_surfaces_a_c_kernel_that_does_not_build(tmp_path, monkeypatch):
    # e.g. no libcurl headers for the brick fetcher: found here, not after the S3 listing
    monkeypatch.setattr(driver, "nvrtc_libraries", lambda: {"libnvrtc": "x", "libnvrtc_builtins": ["y"]})
    hx = make_hx(tmp_path)

    def no_headers():
        raise subprocess.CalledProcessError(1, ["cc", "fetch_urls.c", "-lcurl"])

    hx.fetch_urls.library = no_headers
    with pytest.raises(subprocess.CalledProcessError):
        driver.preflight(request(tmp_path), hx)
    assert hx.log == ["gpu_library"]


# ---------------------------------------------------------------- pitfall 2: exactly one unit


def test_detect_fetches_only_the_declared_unit_after_the_gpu_check(tmp_path, free_space):
    hx = make_hx(tmp_path)
    report = driver.detect(request(tmp_path), hx)
    assert hx.log == [
        "jobs band=False volume=20250728140407",
        "gpu_library",
        "lock",
        f"fetch {UNIT}",
        f"detect {UNIT} from L1-0011-0023",
        "unlock",
    ]
    assert report["pending_units_not_fetched"] == ["rows-0000-0012", "rows-0022-0034"]
    assert report["units_present"] == [UNIT] and report["raw_source"] == SOURCE
    assert report["record"]["volume"] == VOLUME and report["record"]["rows"] == [11, 23]
    bricks = report["ct_bricks"]
    assert (bricks["bricks_present"], bricks["bricks_unknown"], bricks["z_rows"]) == (3, 0, [11, 23])
    assert bricks["bricks_absent_masked"] == 12 * 4 - 3 and len(bricks["content_sha256"]) == 64
    # the work store is removed once its nodes are written, as upstream does
    assert not (hx.roots.DETECTION_WORK / SAMPLE / VOLUME / "L1-0011-0023").exists()

    again = make_hx(tmp_path)
    resumed = driver.detect(request(tmp_path), again)
    assert resumed["resumed_finished_unit"] is True and again.log == []
    # the bricks are gone by now; their digest was kept beside the fit and comes back with the resumed report
    assert resumed["ct_bricks"] == bricks
    kept = Path(request(tmp_path)["data_root"]) / f"stage1_ct_bricks_{UNIT}.json"
    assert json.loads(kept.read_text())["ct_bricks"] == bricks
    guard.check_units(
        resumed, sample=SAMPLE, volume=VOLUME, unit=UNIT, stage="nodes", request=request(tmp_path)
    )
    kept.unlink()
    with pytest.raises(driver.DriverError, match="cannot be tied to the CT bricks"):
        driver.detect(request(tmp_path), make_hx(tmp_path))


def test_detect_refuses_a_unit_that_is_not_the_declared_one(tmp_path, free_space):
    hx = make_hx(tmp_path)
    wrong_rows = request(tmp_path, unit={**UNIT_SPEC, "rows": [35, 47]})
    with pytest.raises(driver.DriverError, match="the pre-declared unit is"):
        driver.detect(wrong_rows, hx)
    assert not any(line.startswith("fetch") for line in hx.log)

    missing = request(tmp_path, unit={**UNIT_SPEC, "name": "rows-0035-0047"})
    with pytest.raises(driver.DriverError, match="exactly one pending job named rows-0035-0047"):
        driver.detect(missing, make_hx(tmp_path))


def test_the_default_band_can_never_be_selected(tmp_path):
    band_job = {
        "row": {"sample": SAMPLE, "volume": VOLUME},
        "rows": (11, 23),
        "level": 1,
        "planes": (184, 360),
        "shape": [64, 4, 4],
        "out": tmp_path / "band-0011-0023",
    }
    band_request = request(tmp_path, unit={**UNIT_SPEC, "name": "band-0011-0023"})
    with pytest.raises(driver.DriverError, match="band-"):
        driver.select_job([band_job], band_request)


def test_detect_refuses_a_catalog_that_resolves_elsewhere(tmp_path, free_space):
    hx = make_hx(tmp_path)
    with pytest.raises(driver.DriverError, match="pre-declared source"):
        driver.detect(request(tmp_path, expected_raw_source=SOURCE.replace("/1", "/0")), hx)
    hx = make_hx(tmp_path)
    hx.catalog.survey_volumes = lambda samples: []
    with pytest.raises(driver.DriverError, match="exactly one catalog volume"):
        driver.detect(request(tmp_path), hx)
    assert not any(line.startswith("fetch") for line in hx.log)


def test_a_published_scroll_axis_is_not_allowed_into_the_fit(tmp_path, free_space):
    # level_pieces.axis_of fetches a published umbilicus when the catalog lists one for the scan.
    hx = make_hx(tmp_path)
    row = hx.catalog.survey_volumes({})[0]
    row["products"]["umbilicus"] = "PHerc0139/volumes/x/umbilicus.json"
    with pytest.raises(driver.DriverError, match="published umbilicus"):
        driver.detect(request(tmp_path), hx)
    assert hx.log == []  # before the unit list, the GPU check or any fetch

    hx = make_hx(tmp_path)
    driver.detect(request(tmp_path), hx)
    report = driver.pieces(request(tmp_path), hx)
    assert report["scroll_axis"] == {"published_umbilicus_used": False, "centres": {}, "segments": 0}
    axis = hx.roots.LEVEL_ROUTE / SAMPLE / VOLUME / "sheet" / "axis.json"
    axis.parent.mkdir(parents=True)
    axis.write_text("[]")
    with pytest.raises(driver.DriverError, match="published scroll axis"):
        driver.pieces(request(tmp_path), hx)


def test_detect_respects_herculex_disk_floor(tmp_path, free_space):
    free_space(29.0)
    hx = make_hx(tmp_path)
    with pytest.raises(driver.DriverError, match="under HerculeX's 30 GiB floor"):
        driver.detect(request(tmp_path), hx)
    assert hx.log == []


def test_detect_refuses_unfetched_bricks_and_a_failed_detection(tmp_path, free_space, monkeypatch):
    hx = make_hx(tmp_path)

    class Holey(FakeStore):
        def __init__(self, folder):
            super().__init__(folder)
            self.offsets[12, 0, 0] = -1  # inside the unit's rows

    hx.brick_store.BrickStore = Holey
    with pytest.raises(driver.DriverError, match="never fetched"):
        driver.detect(request(tmp_path), hx)
    assert hx.log[-1] == "unlock"

    hx = make_hx(tmp_path)
    hx.detect_nodes.detect_chunk = lambda job, fetched: 1
    with pytest.raises(driver.DriverError, match="sheet detection failed"):
        driver.detect(request(tmp_path), hx)


def test_fetch_is_retried_like_upstream_then_gives_up(tmp_path):
    hx = make_hx(tmp_path)
    attempts = []

    def flaky(job):
        attempts.append(1)
        if len(attempts) < 3:
            raise OSError("12 bricks still unknown")
        return tmp_path

    hx.detect_nodes.fetch_chunk = flaky
    assert driver.fetch_with_retries(hx, {}) == tmp_path and len(attempts) == 3
    hx.detect_nodes.fetch_chunk = lambda job: (_ for _ in ()).throw(OSError("offline"))
    with pytest.raises(OSError, match="offline"):
        driver.fetch_with_retries(hx, {})
    # an interrupted read is retried too, as upstream's own pass does; a failed compile is not
    import http.client

    for error in (http.client.IncompleteRead(b""), RuntimeError("no answer"), ValueError("unsupported array")):
        tries = []

        def once(job, error=error, tries=tries):
            tries.append(1)
            if len(tries) == 1:
                raise error
            return tmp_path

        hx.detect_nodes.fetch_chunk = once
        assert driver.fetch_with_retries(hx, {}) == tmp_path and len(tries) == 2
    calls = []

    def broken_build(job):
        calls.append(1)
        raise subprocess.CalledProcessError(1, ["cc"])

    hx.detect_nodes.fetch_chunk = broken_build
    with pytest.raises(subprocess.CalledProcessError):
        driver.fetch_with_retries(hx, {})
    assert len(calls) == 1


def test_a_unit_bound_to_another_scan_is_refused(tmp_path, free_space):
    hx = make_hx(tmp_path)
    real = hx.detect_nodes.detect_chunk

    def wrong_volume(job, fetched):
        real(job, fetched)
        path = job["out"] / "record.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), "volume": OTHER_VOLUME}))
        return 0

    hx.detect_nodes.detect_chunk = wrong_volume
    with pytest.raises(driver.DriverError, match="bound to 'PHerc0139':'20250820105138'"):
        driver.detect(request(tmp_path), hx)


def test_pieces_runs_the_scan_pinned_route_on_the_single_unit(tmp_path, free_space):
    hx = make_hx(tmp_path)
    driver.detect(request(tmp_path), hx)
    hx.log.clear()
    report = driver.pieces(request(tmp_path), hx)
    assert hx.log == ["levels band=False volume=20250728140407"]
    assert report["record_summary"]["volume"] == VOLUME and report["pieces_in_record"] == 2
    assert Path(report["unit_folder"]).parts[-4:] == (SAMPLE, VOLUME, "pieces", UNIT)
    hx.log.clear()
    assert driver.pieces(request(tmp_path), hx)["resumed_finished_unit"] is True and hx.log == []


@pytest.mark.parametrize("stray", ["rows-0000-0012", "band-0035-0047"])
def test_pieces_refuses_to_fit_with_a_second_unit_present(tmp_path, free_space, stray):
    hx = make_hx(tmp_path)
    driver.detect(request(tmp_path), hx)
    (hx.roots.NODE_ROUTE / SAMPLE / VOLUME / "nodes" / stray).mkdir()
    hx.log.clear()
    with pytest.raises(driver.DriverError, match="exactly \\['rows-0011-0023'\\] is allowed"):
        driver.pieces(request(tmp_path), hx)
    assert hx.log == []


def test_pieces_respects_herculex_sampling_floor(tmp_path, free_space):
    hx = make_hx(tmp_path)
    driver.detect(request(tmp_path), hx)
    free_space(21.5)
    with pytest.raises(driver.DriverError, match="22 GiB floor"):
        driver.pieces(request(tmp_path), hx)
    # a declared floor above HerculeX's own is the one that holds, for the fit and for the export
    free_space(39.0)
    with pytest.raises(driver.DriverError, match="under the 40 GiB floor"):
        driver.pieces(request(tmp_path, min_free_gib=40), hx)
    with pytest.raises(driver.DriverError, match="under the 40 GiB floor"):
        driver.export(
            request(tmp_path, out_dir=str(tmp_path / "sampling"), sampling_mesh={"cells": 1.5, "reach": 8},
                    box_low_xyz=[0, 0, 0], box_high_xyz=[1, 1, 1], min_free_gib=40),
            hx,
        )
    assert not any(entry.startswith("levels") for entry in hx.log)  # nothing was fitted
    driver.pieces(request(tmp_path, min_free_gib=30), hx)
    assert hx.log[-1].startswith("levels")


# ---------------------------------------------------------------- inventory and export


def write_piece(unit_folder: Path, name: str, *, scan=VOLUME, bbox=None, hole=True):
    """A fitted piece as HerculeX's ``write_piece`` lays it out."""
    folder = unit_folder / name
    folder.mkdir(parents=True)
    rows, cols = np.meshgrid(np.arange(6), np.arange(8), indexing="ij")
    xyz = np.stack([100.0 + cols * 16, np.full(rows.shape, 200.0), 300.0 + rows * 16]).astype(np.float32)
    quality = np.full((6, 8), driver.LOCKED, dtype=np.uint8)
    quality[1, 1] = driver.INTERPOLATED
    if hole:
        quality[3, 4] = driver.UNKNOWN
    xyz[:, quality == driver.UNKNOWN] = -1
    for axis, letter in enumerate("xyz"):
        tifxyz.write_float_tiff(folder / f"{letter}.tif", xyz[axis])
    np.save(folder / "quality.npy", quality)
    box = bbox or [[100.0, 200.0, 300.0], [212.0, 200.0, 380.0]]
    (folder / "meta.json").write_text(json.dumps({
        "sample": SAMPLE, "scan": scan, "format": "tifxyz", "scale": [0.0625, 0.0625], "stride": 16,
        "bbox": box, "cells": 46, "piece": 7, "voxel_um": 9.362,
    }))
    return folder, xyz, quality


def fitted_unit(tmp_path, free_space):
    hx = make_hx(tmp_path)
    driver.detect(request(tmp_path), hx)
    driver.pieces(request(tmp_path), hx)
    return hx, hx.roots.LEVEL_ROUTE / SAMPLE / VOLUME / "pieces" / UNIT


def test_inventory_hashes_every_piece_and_checks_its_binding(tmp_path, free_space):
    hx, unit_folder = fitted_unit(tmp_path, free_space)
    write_piece(unit_folder, "piece-0007")
    write_piece(unit_folder, "piece-0008")
    out = tmp_path / "report" / "fitted_inventory.json"
    report = driver.inventory(request(tmp_path, inventory_path=str(out)), hx)
    listed = json.loads(out.read_text())
    assert report["pieces"] == 2 and [p["piece"] for p in listed["pieces"]] == ["piece-0007", "piece-0008"]
    assert set(listed["pieces"][0]["sha256"]) == set(driver.PIECE_FILES)
    assert listed["pieces"][0]["sha256"]["x.tif"] == driver.sha256_file(unit_folder / "piece-0007" / "x.tif")
    assert "record.json" in report["unit_files"] and report["inventory_sha256"] == driver.sha256_file(out)

    write_piece(unit_folder, "piece-0009", scan=OTHER_VOLUME)
    with pytest.raises(driver.DriverError, match="piece piece-0009 is bound to"):
        driver.inventory(request(tmp_path, inventory_path=str(out)), hx)


def test_export_writes_the_mesh_actually_sampled_and_keeps_locked_apart(tmp_path, free_space):
    hx, unit_folder = fitted_unit(tmp_path, free_space)
    folder, xyz, quality = write_piece(unit_folder, "piece-0007")
    write_piece(unit_folder, "piece-0008", bbox=[[5000.0, 5000.0, 5000.0], [5100.0, 5100.0, 5100.0]])

    def load_surface(path):
        return np.stack([tifxyz.read_float_tiff(Path(path) / f"{a}.tif") for a in "xyz"]), json.loads(
            (Path(path) / "meta.json").read_text()
        )

    def readable_mesh(grid, stride, cells, reach):
        # stands in for bridge + smooth: fills the hole and moves every point a little
        filled = grid.copy()
        filled[:, 3, 4] = 0.5 * (grid[:, 3, 3] + grid[:, 3, 5])
        return (filled + np.array([0.0, 0.25, 0.0], dtype=np.float32)[:, None, None]).astype(np.float32)

    hx.sampler.load_surface, hx.sampler.readable_mesh = load_surface, readable_mesh
    out = tmp_path / "sampling"
    report = driver.export(
        request(tmp_path, out_dir=str(out), sampling_mesh={"cells": 1.5, "reach": 8},
                box_low_xyz=[0.0, 0.0, 0.0], box_high_xyz=[1000.0, 1000.0, 1000.0]),
        hx,
    )
    assert report["pieces_considered"] == 2 and report["pieces_exported"] == 1
    entry = report["exported"][0]
    assert entry["cells"] == {"locked": 46, "interpolated_by_fit": 1, "bridged_for_sampling": 1}

    # The exported mesh reloads through the project's own reader and matches its receipt.
    verified = tifxyz.load_verified(out / "piece-0007", entry["sampling_sha256"])
    mesh = verified.mesh
    assert mesh.valid.all() and mesh.stride == 16.0
    assert mesh.quality[3, 4] == tifxyz.QUALITY_INTERPOLATED  # bridged at sampling time
    assert mesh.quality[1, 1] == tifxyz.QUALITY_INTERPOLATED  # filled by the fit
    assert (mesh.quality == tifxyz.QUALITY_LOCKED).sum() == 46
    assert np.allclose(mesh.xyz[1], 200.25)  # the moved positions are what is on disk
    assert mesh.meta["derived_from_sha256"] == entry["fitted_sha256"]
    assert mesh.meta["margin_extension"] == "none" and mesh.meta["scan"] == VOLUME
    # the fitted piece itself is untouched
    assert np.array_equal(tifxyz.read_float_tiff(folder / "y.tif")[quality > 0], xyz[1][quality > 0])

    with pytest.raises(driver.DriverError, match="pre-declared mesh"):
        driver.export(
            request(tmp_path, out_dir=str(out), sampling_mesh={"cells": 0.0, "reach": 8},
                    box_low_xyz=[0, 0, 0], box_high_xyz=[1, 1, 1]),
            hx,
        )


def test_export_refuses_a_sampler_that_drops_fitted_cells(tmp_path, free_space):
    hx, unit_folder = fitted_unit(tmp_path, free_space)
    write_piece(unit_folder, "piece-0007", hole=False)
    hx.sampler.load_surface = lambda path: (
        np.stack([tifxyz.read_float_tiff(Path(path) / f"{a}.tif") for a in "xyz"]),
        json.loads((Path(path) / "meta.json").read_text()),
    )

    def dropping(grid, stride, cells, reach):
        out = grid.copy()
        out[:, 0, 0] = -1
        return out

    hx.sampler.readable_mesh = dropping
    with pytest.raises(driver.DriverError, match="dropped fitted cells"):
        driver.export(
            request(tmp_path, out_dir=str(tmp_path / "s"), sampling_mesh={"cells": 1.5, "reach": 8},
                    box_low_xyz=[0, 0, 0], box_high_xyz=[1000, 1000, 1000]),
            hx,
        )


def test_driver_main_writes_a_report_even_when_a_guard_trips(tmp_path, monkeypatch):
    monkeypatch.setitem(driver.COMMANDS, "boom", lambda request: (_ for _ in ()).throw(driver.DriverError("tripped")))
    monkeypatch.setitem(driver.COMMANDS, "fine", lambda request: {"answer": 42})
    for command, code in (("boom", 1), ("fine", 0)):
        req = tmp_path / f"{command}.request.json"
        out = tmp_path / f"{command}.json"
        req.write_text(json.dumps({"command": command, "report_path": str(out)}))
        assert driver.main(["-c", str(req)]) == code
        report = json.loads(out.read_text())
        assert report["ok"] is (code == 0) and report["command"] == command
    assert "DriverError: tripped" in json.loads((tmp_path / "boom.json").read_text())["error"]


def test_driver_is_standalone_and_never_edits_the_import_path():
    """It runs inside HerculeX's interpreter: no project imports, no relative imports, and the
    import path is only ever read (to find NVRTC the way upstream does), never changed."""
    import ast

    tree = ast.parse(Path(driver.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert not any(alias.name.split(".")[0] == "vesuvius_lab" for alias in node.names)
        if isinstance(node, ast.ImportFrom):
            assert node.level == 0 and (node.module or "").split(".")[0] != "vesuvius_lab"
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Attribute):
            path = node.value
            if isinstance(path.value, ast.Name) and (path.value.id, path.attr) == ("sys", "path"):
                assert node.attr not in {"insert", "append", "extend", "remove", "pop", "clear"}
        if isinstance(node, (ast.Assign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                assert not (isinstance(target, ast.Attribute) and ast.unparse(target) == "sys.path")


# ---------------------------------------------------------------- the guard, outside


def test_isolated_environment_drops_every_herculex_and_python_variable(tmp_path):
    base = {
        "PATH": "/usr/bin", "HOME": "/root", "LD_LIBRARY_PATH": "/usr/lib64-nvidia",
        "HERCULEX_LIBRARY": "/shared/library", "HERCULEX_OUTPUTS": "/shared/outputs",
        "HERCULEX_CHUNKS": "/shared/chunks", "HERCULEX_BRICKS": "/shared/bricks",
        "HERCULEX_DISC_PCIE": "/old/a", "HERCULEX_DISC_PCLE3": "/old/b", "HERCULEX_UNIT_ROWS": "6",
        "HERCULEX_EVENTS": "/tmp/events", "PYTHONPATH": "/env/python", "PYTHONHOME": "/x",
    }
    declared = {"HERCULEX_LANE": "cuda", "HERCULEX_UNIT_ROWS": "12", "HERCULEX_LIST_CT_BRICKS": "1"}
    env, dropped = guard.isolated_environment(base, tmp_path / "root", declared, tmp_path / "HerculeX")
    herculex = {k: v for k, v in env.items() if k.startswith("HERCULEX_")}
    assert herculex == {**declared, "HERCULEX_DATA": str(tmp_path / "root")}
    assert not any(name in env for name in guard.REDIRECTING_VARIABLES)
    assert "PYTHONPATH" not in env and "PYTHONHOME" not in env and env["PYTHONDONTWRITEBYTECODE"] == "1"
    assert env["PATH"] == "/usr/bin" and env["LD_LIBRARY_PATH"] == "/usr/lib64-nvidia"
    assert env["TMPDIR"] == str(tmp_path / "HerculeX" / "runtime" / "scratch")
    assert dropped["HERCULEX_UNIT_ROWS"] == "6" and "PYTHONPATH" in dropped and len(dropped) == 10
    shown = guard.child_environment_report(env, dropped)
    assert shown["dropped_herculex_variables"]["HERCULEX_BRICKS"] == "/shared/bricks"
    assert shown["dropped_python_variables"] == ["PYTHONHOME", "PYTHONPATH"]


@pytest.mark.parametrize("name", ["HERCULEX_DATA", "HERCULEX_LIBRARY", "HERCULEX_BRICKS", "HERCULEX_DISC_PCLE3"])
def test_the_config_may_not_move_a_data_folder(tmp_path, name):
    with pytest.raises(guard.GuardError, match="may not set"):
        guard.isolated_environment({}, tmp_path, {name: "/elsewhere"}, tmp_path)
    with pytest.raises(guard.GuardError, match="only HERCULEX_"):
        guard.isolated_environment({}, tmp_path, {"LD_PRELOAD": "x"}, tmp_path)


def test_data_root_must_be_fresh_or_this_runs_own(tmp_path):
    binding = {"commit": "9f59e96", "sample": SAMPLE, "volume": VOLUME, "unit": UNIT, "config": "abc"}
    fresh = guard.prepare_data_root(tmp_path / "root", binding)
    assert fresh["resumed"] is False and (tmp_path / "root" / guard.ROOT_MARKER).is_file()
    (tmp_path / "root" / "outputs").mkdir()
    assert guard.prepare_data_root(tmp_path / "root", binding)["resumed"] is True
    with pytest.raises(guard.GuardError, match="belongs to a different run"):
        guard.prepare_data_root(tmp_path / "root", {**binding, "volume": OTHER_VOLUME})

    used = tmp_path / "used"
    (used / "outputs" / "unwrapping").mkdir(parents=True)
    with pytest.raises(guard.GuardError, match="not empty and carries no"):
        guard.prepare_data_root(used, binding)
    empty = tmp_path / "empty"
    empty.mkdir()
    assert guard.prepare_data_root(empty, binding)["resumed"] is False


def git(root: Path, *args: str) -> str:
    done = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=True)
    return done.stdout.strip()


@pytest.fixture
def checkout(tmp_path):
    root = tmp_path / "HerculeX"
    (root / "storage").mkdir(parents=True)
    (root / "storage" / "data_roots.py").write_text("DATA = 1\n", encoding="utf-8", newline="\n")
    (root / "uv.lock").write_bytes(b"version = 1\nrequires-python = \"==3.11.*\"\n")
    (root / ".gitignore").write_text("/runtime/\n", encoding="utf-8", newline="\n")
    git(root, "init", "-q")
    git(root, "-c", "user.email=t@example.com", "-c", "user.name=t", "-c", "core.autocrlf=false", "add", "-A")
    git(root, "-c", "user.email=t@example.com", "-c", "user.name=t", "commit", "-q", "-m", "pin")
    pinned = {"commit": git(root, "rev-parse", "HEAD"), "uv_lock_sha256": guard.lf_sha256(root / "uv.lock")}
    return root, pinned


def test_checkout_must_be_the_pinned_commit_clean_with_the_pinned_lock(checkout):
    root, pinned = checkout
    assert guard.verify_checkout(root, pinned)["clean"] is True
    (root / "runtime" / "kernels").mkdir(parents=True)  # ignored build output does not dirty the tree
    (root / "runtime" / "kernels" / "k.so").write_bytes(b"x")
    assert guard.verify_checkout(root, pinned)["head"] == pinned["commit"]

    with pytest.raises(guard.GuardError, match="pinned commit"):
        guard.verify_checkout(root, {**pinned, "commit": "0" * 40})
    with pytest.raises(guard.GuardError, match="pinned lock"):
        guard.verify_checkout(root, {**pinned, "uv_lock_sha256": "0" * 64})
    (root / "storage" / "data_roots.py").write_text("DATA = 2\n", encoding="utf-8", newline="\n")
    with pytest.raises(guard.GuardError, match="local changes"):
        guard.verify_checkout(root, pinned)
    with pytest.raises(guard.GuardError, match="not a HerculeX checkout"):
        guard.verify_checkout(root.parent, pinned)


def test_lock_hash_ignores_line_endings(tmp_path):
    (tmp_path / "lf").write_bytes(b"a\nb\n")
    (tmp_path / "crlf").write_bytes(b"a\r\nb\r\n")
    assert guard.lf_sha256(tmp_path / "lf") == guard.lf_sha256(tmp_path / "crlf")


def test_interpreter_must_be_herculex_own(tmp_path):
    with pytest.raises(guard.GuardError, match="uv sync --locked --extra cuda"):
        guard.interpreter_of(tmp_path)
    python = tmp_path / "runtime" / "python" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_bytes(b"")
    assert guard.interpreter_of(tmp_path) == python


def test_run_driver_executes_the_driver_source_in_the_checkout(tmp_path, monkeypatch):
    # A real child process: this interpreter stands in for HerculeX's, a temp folder for its checkout.
    root = tmp_path / "HerculeX"
    root.mkdir()
    env, _ = guard.isolated_environment(dict(__import__("os").environ), tmp_path / "data", {}, root)
    with pytest.raises(guard.GuardError, match="HerculeX preflight failed"):
        # No HerculeX modules exist in the stand-in checkout, so the driver reports the import error.
        guard.run_driver(
            "preflight", request(tmp_path / "data"), herculex_root=root, python=Path(sys.executable),
            env=env, work_dir=tmp_path / "work",
        )
    report = json.loads((tmp_path / "work" / "preflight.json").read_text())
    assert report["ok"] is False and "No module named" in report["error"]
    assert Path(report["cwd"]).resolve() == root.resolve()
    assert Path(report["executable"]).resolve() == Path(sys.executable).resolve()
    assert (tmp_path / "work" / "preflight.log").is_file()


def test_reports_must_come_from_the_pinned_checkout_and_interpreter(tmp_path):
    pinned = {"commit": "9f59e9669a2273e3bed6bbc39b519604f2a675b3"}
    python = tmp_path / "runtime" / "python" / "bin" / "python"
    good = {"herculex_head": pinned["commit"], "cwd": str(tmp_path), "executable": str(python)}
    guard.check_report(good, pinned=pinned, herculex_root=tmp_path, python=python)
    for change, message in (
        ({"herculex_head": "abc"}, "not 9f59e96"),
        ({"cwd": str(tmp_path / "elsewhere")}, "not the pinned checkout"),
        ({"executable": "/usr/bin/python3"}, "not "),
    ):
        with pytest.raises(guard.GuardError, match=message):
            guard.check_report({**good, **change}, pinned=pinned, herculex_root=tmp_path, python=python)


def test_preflight_report_is_checked_from_the_outside_too(tmp_path):
    declared = {"HERCULEX_LANE": "cuda"}
    report = {
        "roots": {"DATA": str(tmp_path), "CT_CHUNKS": str(tmp_path / "outputs" / "cache" / "chunks")},
        "herculex_environment": {"HERCULEX_LANE": "cuda", "HERCULEX_DATA": str(tmp_path)},
        "nvrtc": {"kernel_compiled": True, "libnvrtc": "/w/libnvrtc.so.13", "libnvrtc_builtins": ["/w/b.so"]},
        "c_kernels_built": ["fetch_urls", "piece_kernels", "level_kernels"],
        "scans_present": {"nodes": []},
        "free_gib": 120.0,
        "scratch_free_gib": 90.0,
    }
    guard.check_preflight(report, data_root=tmp_path, declared=declared)
    guard.check_floors(report, min_free_gib=30)
    with pytest.raises(guard.GuardError, match="data disc, under the 150 GiB floor"):
        guard.check_floors(report, min_free_gib=150)
    with pytest.raises(guard.GuardError, match="scratch disc, under the 100 GiB floor"):
        guard.check_floors(report, min_free_gib=100)
    with pytest.raises(guard.GuardError, match="C kernels were not all built"):
        guard.check_preflight({**report, "c_kernels_built": ["fetch_urls"]}, data_root=tmp_path, declared=declared)
    with pytest.raises(guard.GuardError, match="resolve outside"):
        guard.check_preflight({**report, "roots": {"CT_CHUNKS": "/shared/chunks"}}, data_root=tmp_path, declared=declared)
    leaked = {**report["herculex_environment"], "HERCULEX_BRICKS": "/shared"}
    with pytest.raises(guard.GuardError, match="expected exactly"):
        guard.check_preflight({**report, "herculex_environment": leaked}, data_root=tmp_path, declared=declared)
    with pytest.raises(guard.GuardError, match="NVRTC preflight did not complete"):
        guard.check_preflight(
            {**report, "nvrtc": {"kernel_compiled": True, "libnvrtc": "x", "libnvrtc_builtins": []}},
            data_root=tmp_path, declared=declared,
        )


def test_unit_reports_must_be_bound_to_the_pinned_scan_and_unit(tmp_path, free_space):
    report = driver.detect(request(tmp_path), make_hx(tmp_path))
    kwargs = {
        "sample": SAMPLE,
        "volume": VOLUME,
        "unit": UNIT,
        "stage": "nodes",
        "request": request(tmp_path),
    }
    guard.check_units(report, **kwargs)
    for change, message in (
        ({"scans_present": {"nodes": [[SAMPLE, VOLUME], [SAMPLE, OTHER_VOLUME]]}}, "scans other than"),
        ({"record": {"sample": SAMPLE, "volume": OTHER_VOLUME}}, "bound to"),
        ({"units_present": [UNIT, "rows-0000-0012"]}, "expected only"),
        ({"unit_folder": str(tmp_path / SAMPLE / OTHER_VOLUME / "nodes" / UNIT)}, "is not"),
    ):
        with pytest.raises(guard.GuardError, match=message):
            guard.check_units({**report, **change}, **kwargs)
    with pytest.raises(guard.GuardError, match="is not"):
        guard.check_units(report, **{**kwargs, "stage": "pieces"})


@pytest.mark.parametrize("change", ["empty", "node", "brick_hash", "stage", "layout"])
def test_resume_verifies_completed_ct_and_node_receipt(tmp_path, free_space, change):
    req, hx = request(tmp_path), make_hx(tmp_path)
    report = driver.detect(req, hx)
    path = Path(report["node_receipt_path"])
    receipt = json.loads(path.read_bytes())
    if change == "node":
        (Path(report["unit_folder"]) / "nodes.zst").write_bytes(b"altered nodes")
    else:
        if change == "empty":
            receipt = {}
        elif change == "brick_hash":
            receipt["ct_bricks"]["content_sha256"] = "0" * 64
        elif change == "stage":
            receipt["stage_id"] += "-different"
        else:
            receipt["level_1"]["layout"]["chunks"] = [1, 2, 3]
        path.write_text(json.dumps(receipt))
        if change in ("stage", "layout", "empty", "brick_hash"):
            path.with_suffix(".sha256").write_text(driver.sha256_file(path))
    with pytest.raises(driver.DriverError):
        driver.detect(req, hx)
    with pytest.raises(guard.GuardError):
        guard.check_units(
            report, sample=SAMPLE, volume=VOLUME, unit=UNIT, stage="nodes", request=req
        )


@pytest.mark.parametrize("bad", ["source", "shape", "chunks", "metadata", "rows", "inventory", "content", "count"])
def test_wrong_level_one_never_reaches_detection(tmp_path, free_space, monkeypatch, bad):
    req, hx = request(tmp_path), make_hx(tmp_path)
    if bad == "metadata":
        req["level_1"]["zarray_sha256"] = "0" * 64
    elif bad == "rows":
        req["unit"] = {**req["unit"], "rows": [10, 22]}
    elif bad in ("inventory", "content"):
        key = "sha256" if bad == "inventory" else "content_sha256"
        req["brick_inventory"][key] = "0" * 64
    elif bad == "count":
        req["brick_inventory"]["present"] += 1
    else:

        def bad_store(folder):
            store = FakeStore(folder)
            setattr(
                store,
                {"chunks": "brick"}.get(bad, bad),
                {"source": "PHerc0139/volumes/x.zarr//1", "shape": (63, 4, 4), "chunks": (1, 2, 2)}[
                    bad
                ],
            )
            return store

        hx.brick_store.BrickStore = bad_store
    with pytest.raises(driver.DriverError):
        driver.detect(req, hx)
    assert not any(event.startswith("detect ") for event in hx.log)


def test_preexisting_axis_prevents_first_fit_dispatch(tmp_path, free_space):
    hx = make_hx(tmp_path)
    driver.detect(request(tmp_path), hx)
    axis = hx.roots.LEVEL_ROUTE / SAMPLE / VOLUME / "sheet" / "axis.json"
    axis.parent.mkdir(parents=True)
    axis.write_text("[]")
    with pytest.raises(driver.DriverError, match="published scroll axis"):
        driver.pieces(request(tmp_path), hx)
    assert not any(event.startswith("levels ") for event in hx.log)


def test_post_dispatch_rejects_axis_written_during_fit(tmp_path, free_space):
    hx = make_hx(tmp_path)
    spec = request(tmp_path)
    driver.detect(spec, hx)
    original = hx.run_levels.run

    def contaminated_fit(*args, **kwargs):
        original(*args, **kwargs)
        axis = hx.roots.LEVEL_ROUTE / SAMPLE / VOLUME / "sheet" / "axis.json"
        axis.parent.mkdir(parents=True)
        axis.write_text("[]")

    hx.run_levels.run = contaminated_fit
    with pytest.raises(driver.DriverError, match="published scroll axis"):
        driver.pieces(spec, hx)
    assert sum(event.startswith("levels ") for event in hx.log) == 1


def test_cached_published_segments_cannot_enter_the_fit(tmp_path, free_space):
    hx = make_hx(tmp_path)
    spec = request(tmp_path)
    driver.detect(spec, hx)
    imported = hx.roots.LEVEL_ROUTE / SAMPLE / VOLUME / "segments"
    imported.mkdir(parents=True)
    with pytest.raises(driver.DriverError, match="non-CT"):
        driver.pieces(spec, hx)
    assert not any(event.startswith("levels ") for event in hx.log)


def test_bridge_cap_and_smoothed_locked_coordinate_report(tmp_path, free_space):
    hx, unit_folder = fitted_unit(tmp_path, free_space)
    folder, _, _ = write_piece(unit_folder, "piece-0007", hole=False)
    r, c = np.mgrid[:25, :25]
    surface = np.array([100 + 16 * c, 200 + 0 * r, 300 + 16 * r], np.float32)
    quality = np.ones(r.shape, np.uint8)
    quality[1:-1, 1:-1] = driver.UNKNOWN
    np.save(folder / "quality.npy", quality)
    fitted = np.where(quality[None] != driver.UNKNOWN, surface, -1)
    hx.sampler.load_surface = lambda path: (fitted, {})
    hx.sampler.readable_mesh = lambda *args: (
        surface + np.array([0, 17.75, 0], np.float32)[:, None, None]
    )
    out = tmp_path / "export"
    report = driver.export(
        request(
            tmp_path,
            out_dir=str(out),
            sampling_mesh={"cells": 1.5, "reach": 8},
            box_low_xyz=[0, 0, 0],
            box_high_xyz=[1000, 1000, 1000],
        ),
        hx,
    )
    entry = report["exported"][0]
    mesh = tifxyz.load_verified(out / "piece-0007", entry["sampling_sha256"]).mesh
    support = mesh.meta["sampling_support"]
    assert support["bridge_nodes_over_cap_removed"] == 49 and not mesh.valid[9:16, 9:16].any()
    assert entry["cells"]["bridged_for_sampling"] == 529 - 49
    assert support["max_retained_bridge_distance"] == 8
    assert support["locked_coordinate_displacement_vox_max"] == 17.75
