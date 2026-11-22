"""The code that runs INSIDE the pinned HerculeX interpreter (standard library + NumPy only).

``herculex_guard`` passes this file's source to HerculeX's own Python on stdin, with the
HerculeX checkout as working directory, so ``import unwrapping...`` resolves exactly as
``./run.sh MODULE`` resolves it. Nothing from ``vesuvius_lab`` is importable there and nothing
here may import it; no ``sys.path`` is touched on either side.

One request file in, one report file out. Each command guards one of the pitfalls verified in
``adambetka2/HerculeX@9f59e96``:

* ``preflight`` resolves every active data root (``storage/data_roots.py`` falls back to six
  different environment variables), checks upstream's constants, and makes
  ``gpu_nodes.gpu_library()`` load libcuda + libnvrtc + libnvrtc-builtins and compile
  ``kernel.cu`` before a single CT brick is fetched.
* ``detect`` narrows ``detect_nodes.jobs(..., band=False, volume=...)`` to the one declared
  ``rows-*`` unit before ``fetch_chunk`` / ``detect_chunk``, so the scroll is never downloaded
  whole and the default band (wrong Z range) can never be taken.
* ``pieces`` runs ``run_levels.run(..., band=False, volume=...)``, never the per-unit
  subprocess route that drops the volume, and only with a single unit present.
* ``inventory`` reads every unit record and piece ``meta.json`` back and reports what each is
  bound to, with file hashes.
* ``export`` writes the mesh HerculeX would sample (``readable_mesh``: bridged, then smoothed)
  to disk as its own tifxyz, so that the render downstream is made from files, not from a mesh
  mutated in memory.

Every HerculeX module arrives through ``load_modules`` so the tests can stand in fakes.
"""

from __future__ import annotations

import ctypes.util
import hashlib
import http.client
import importlib
import importlib.metadata
import json
import math
import os
import shutil
import subprocess
import sys
import traceback
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlsplit
from urllib.request import urlopen

GIB = 2**30
PIECE_FILES = ("x.tif", "y.tif", "z.tif", "quality.npy", "meta.json")
UNKNOWN, LOCKED, INTERPOLATED = 0, 1, 2


class DriverError(RuntimeError):
    """A guard tripped: the run must stop before doing anything further."""


def load_modules() -> SimpleNamespace:
    """The HerculeX modules this driver calls, imported from the working directory."""
    names = {
        "roots": "storage.data_roots",
        "stage_queue": "runner.stage_queue",
        "detect_nodes": "unwrapping.detection.detect_nodes",
        "gpu_nodes": "unwrapping.detection.gpu_nodes",
        "kernel_bindings": "unwrapping.detection.kernel_bindings",
        "cuda_library": "unwrapping.detection.nodes_cuda.library",
        "run_levels": "unwrapping.level.run_levels",
        "sampler": "sampling.column_sampling",
        "catalog": "scans.catalog.scan_catalog",
        "scan_choice": "scans.catalog.scan_choice",
        "brick_store": "storage.brick_store",
        "parallel_fetch": "scans.transfer.parallel_fetch",
        "fetch_urls": "scans.chunks.fetch_urls",
        "piece_kernels": "unwrapping.level.piece_kernel_bindings",
        "level_kernels": "unwrapping.level.kernel_bindings",
        "tifffile": "tifffile",
    }
    return SimpleNamespace(**{key: importlib.import_module(name) for key, name in names.items()})


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git_head(folder: Path) -> str | None:
    done = subprocess.run(
        ["git", "-C", str(folder), "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    return done.stdout.strip() if done.returncode == 0 else None


def free_gib(path: Path) -> float:
    probe = Path(path)
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    return shutil.disk_usage(probe).free / GIB


# ------------------------------------------------------------------------------------------
# Pitfall 1: one isolated single-volume root
# ------------------------------------------------------------------------------------------


def active_roots(hx: SimpleNamespace, sample: str) -> dict[str, str]:
    """Every folder HerculeX will read or write data in, as it resolved them."""
    roots = hx.roots
    return {
        "DATA": str(roots.DATA),
        "LIBRARY": str(roots.LIBRARY),
        "OUTPUTS": str(roots.OUTPUTS),
        "SCAN_CATALOG": str(roots.SCAN_CATALOG),
        "RAW_SCANS": str(roots.RAW_SCANS),
        "CT_CHUNKS": str(roots.CT_CHUNKS),
        "CT_BRICKS": str(roots.ct_bricks(sample, "probe").parent),
        "NODE_ROUTE": str(roots.NODE_ROUTE),
        "DETECTION_WORK": str(roots.DETECTION_WORK),
        "LEVEL_ROUTE": str(roots.LEVEL_ROUTE),
    }


def check_roots(resolved: dict[str, str], data_root: str) -> None:
    """Every active data folder must sit inside the one declared root."""
    root = Path(data_root).resolve()
    outside = {
        name: path
        for name, path in resolved.items()
        if Path(path).resolve() != root and root not in Path(path).resolve().parents
    }
    if outside:
        raise DriverError(
            f"HerculeX data folders resolve outside the isolated root {root}: {outside}. "
            "A HERCULEX_* variable is redirecting them."
        )


def herculex_environment() -> dict[str, str]:
    return {key: value for key, value in sorted(os.environ.items()) if key.startswith("HERCULEX_")}


def scans_present(route: Path) -> list[list[str]]:
    """``[sample, volume]`` of every scan folder under one HerculeX route."""
    route = Path(route)
    if not route.is_dir():
        return []
    return sorted([scan.parent.name, scan.name] for scan in route.glob("*/*") if scan.is_dir())


def check_single_volume(hx: SimpleNamespace, sample: str, volume: str) -> dict[str, Any]:
    found = {
        "nodes": scans_present(hx.roots.NODE_ROUTE),
        "level": scans_present(hx.roots.LEVEL_ROUTE),
        "detection_work": scans_present(hx.roots.DETECTION_WORK),
    }
    foreign = {name: [s for s in scans if s != [sample, volume]] for name, scans in found.items()}
    if any(foreign.values()):
        raise DriverError(f"the data root holds scans other than {sample}:{volume}: {foreign}")
    return found


def check_binding(what: str, record: dict[str, Any], sample: str, volume: str, volume_key: str) -> None:
    if record.get("sample") != sample or record.get(volume_key) != volume:
        raise DriverError(
            f"{what} is bound to {record.get('sample')!r}:{record.get(volume_key)!r}, "
            f"not {sample}:{volume}"
        )


# ------------------------------------------------------------------------------------------
# Pitfall 3: CUDA + NVRTC before any download
# ------------------------------------------------------------------------------------------


def nvrtc_libraries() -> dict[str, Any]:
    """The libraries ``nodes_cuda/library.py::runtime`` will load, found the way it finds them."""
    wheels = [
        found for entry in sys.path for found in sorted(Path(entry).glob("nvidia/*/lib/libnvrtc.so.*"))
    ]
    nvrtc = wheels[-1] if wheels else Path(ctypes.util.find_library("nvrtc") or "libnvrtc.so")
    builtins = sorted(nvrtc.parent.glob("libnvrtc-builtins.so.*"))
    return {
        "libcuda": "libcuda.so.1",
        "libnvrtc": str(nvrtc),
        "libnvrtc_from_wheel": bool(wheels),
        "libnvrtc_builtins": [str(path) for path in builtins],
    }


def preflight(request: dict[str, Any], hx: SimpleNamespace | None = None) -> dict[str, Any]:
    hx = hx or load_modules()
    sample, volume = request["sample"], request["volume"]
    resolved = active_roots(hx, sample)
    check_roots(resolved, request["data_root"])
    constants = {
        "unit_rows": hx.detect_nodes.CHUNK_ROWS,
        "cell": hx.kernel_bindings.CELL,
        "detect_floor_gib": hx.detect_nodes.FLOOR_GIB,
        "sampling_floor_bytes": hx.sampler.FLOOR_BYTES,
        "sampling_room_bytes": hx.sampler.ROOM_BYTES,
        "mesh_smoothing_cells": hx.sampler.MESH_SMOOTHING_CELLS,
        "bridge_cells": hx.sampler.BRIDGE_CELLS,
        "sampling": hx.sampler.SAMPLING,
        "sheet_level": hx.scan_choice.sheet_level(request["voxel_um"]),
    }
    wrong = {
        key: (constants.get(key), expected)
        for key, expected in request["expected_constants"].items()
        if constants.get(key) != expected
    }
    if wrong:
        raise DriverError(f"HerculeX constants differ from the pre-declared ones (found, expected): {wrong}")
    libraries = nvrtc_libraries()
    if not libraries["libnvrtc_builtins"]:
        raise DriverError(
            f"no libnvrtc-builtins beside {libraries['libnvrtc']}: NVRTC opens its builtins by name and "
            "kernel.cu would fail to compile. Install the PyTorch CUDA wheels in this environment."
        )
    # Loads libcuda, libnvrtc-builtins and libnvrtc, builds host.c, compiles kernel.cu with NVRTC
    # and hands the PTX to the driver. Raises with upstream's own message if any step fails.
    hx.gpu_nodes.gpu_library()
    # HerculeX builds its other C kernels on first use: the libcurl brick fetcher inside the fetch
    # (it needs libcurl's headers) and the two level-fit kernels only after the bricks are down.
    # Building them here turns a missing header or compiler into a failure before any download.
    built = []
    for key in ("fetch_urls", "piece_kernels", "level_kernels"):
        getattr(hx, key).library()
        built.append(key)
    kernels = Path(hx.roots.KERNELS)
    return {
        "roots": resolved,
        "herculex_environment": herculex_environment(),
        "constants": constants,
        "nvrtc": {**libraries, "kernel_compiled": True},
        "c_kernels_built": built,
        "fetcher": hx.parallel_fetch.FETCHER,
        "compiled_kernels": sorted(path.name for path in kernels.glob("*")) if kernels.is_dir() else [],
        "methods": {"sheets": hx.detect_nodes.METHOD, "pieces": hx.run_levels.METHOD},
        "scans_present": check_single_volume(hx, sample, volume),
        "free_gib": round(free_gib(Path(request["data_root"])), 1),
        # the level fit keeps its working arrays under the checkout's runtime/scratch
        "scratch_free_gib": round(free_gib(Path(hx.roots.SCRATCH)), 1),
    }


# ------------------------------------------------------------------------------------------
# Pitfall 2: exactly one unit
# ------------------------------------------------------------------------------------------


class Fetched:
    """What ``detect_chunk`` expects of its fetch: a finished future."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder

    def result(self) -> Path:
        return self.folder


def catalog_row(hx: SimpleNamespace, sample: str, volume: str) -> dict[str, Any]:
    rows = [
        row
        for row in hx.catalog.survey_volumes(hx.catalog.load())
        if row["sample"] == sample and row["volume"] == volume
    ]
    if len(rows) != 1:
        raise DriverError(f"expected exactly one catalog volume {sample}:{volume}, found {len(rows)}")
    return rows[0]


def check_raw_ct_only(row: dict[str, Any], sample: str, volume: str) -> None:
    """The fit may read raw CT and nothing else.

    ``level_pieces.axis_of`` quietly fetches a published umbilicus (a hand-checked scroll axis)
    when the catalog lists one for the scan, and falls back to its own axis from the nodes when
    it does not. The pinned scan has none; if one ever appears, the fit would no longer be
    CT-only, so the run stops.
    """
    if "umbilicus" in row["products"]:
        raise DriverError(
            f"the catalog now lists a published umbilicus for {sample}:{volume}; the level fit would "
            "read it, and Stage 1 feeds the fit raw CT only"
        )


def raw_source(row: dict[str, Any], level: int) -> str:
    return f"{row['roots']['ome-zarr']}/{row['products']['ome-zarr'].strip('/')}/{level}"


def select_job(jobs: list[dict[str, Any]], request: dict[str, Any]) -> dict[str, Any]:
    """The one job of the declared unit, checked against everything declared about it."""
    unit = request["unit"]
    chosen = [job for job in jobs if job["out"].name == unit["name"]]
    if len(chosen) != 1:
        raise DriverError(
            f"expected exactly one pending job named {unit['name']}, found {len(chosen)} among "
            f"{sorted(job['out'].name for job in jobs)[:6]}..."
        )
    job = chosen[0]
    observed = {
        "sample": job["row"]["sample"],
        "volume": job["row"]["volume"],
        "rows": [int(v) for v in job["rows"]],
        "level": int(job["level"]),
        "cell_planes": [int(v) for v in job["planes"]],
        "level_shape_zyx": [int(v) for v in job["shape"]],
    }
    expected = {
        "sample": request["sample"],
        "volume": request["volume"],
        "rows": unit["rows"],
        "level": unit["level"],
        "cell_planes": unit["cell_planes"],
        "level_shape_zyx": unit["level_shape_zyx"],
    }
    if observed != expected:
        raise DriverError(f"unit {unit['name']} is {observed}, the pre-declared unit is {expected}")
    if job["out"].name.startswith("band-"):
        raise DriverError("a band-* unit was selected; Stage 1 runs the declared rows-* unit only")
    return job


def read_level_metadata(source):
    with urlopen(source + "/.zarray", timeout=60) as response:
        return response.read()


def level_metadata(request):
    source = request["expected_raw_source"]
    body = read_level_metadata(source)
    pin = request["level_1"]
    digest = hashlib.sha256(body).hexdigest()
    expected = {
        "shape": pin["shape_zyx"],
        "chunks": pin["chunks"],
        "dtype": "|u1",
        "fill_value": 0,
        "order": "C",
        "filters": None,
        "dimension_separator": "/",
        "compressor": None,
        "zarr_format": 2,
    }
    if (
        digest != pin["zarray_sha256"]
        or json.loads(body) != expected
        or request["unit"]["level_shape_zyx"] != expected["shape"]
    ):
        raise DriverError("level-1 .zarray digest or layout differs from the freeze")
    return {"source": source, "zarray_sha256": digest, "layout": expected}


def canonical_hash(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def node_hashes(out):
    names = {"record.json", "nodes.zst", "cells.zst"}
    if {p.name for p in out.iterdir()} != names or any((out / n).is_symlink() for n in names):
        raise DriverError(f"{out}: expected exactly the packed node payloads and record")
    return {name: sha256_file(out / name) for name in sorted(names)}


def store_identity(store, request):
    """Verify the brick bytes against the frozen SHA-256 inventory of key/size/S3 ETag."""
    rows, pin = request["unit"]["rows"], request["level_1"]
    shape, chunks = pin["shape_zyx"], pin["chunks"]
    grid = tuple(-(-n // c) for n, c in zip(shape, chunks))
    expected_key = urlsplit(request["expected_raw_source"]).path.strip("/")
    # Pinned HerculeX stores a bucket-relative product path with a double slash before the level.
    if (
        not isinstance(store.source, str)
        or "/".join(filter(None, store.source.split("/"))) != expected_key
        or list(store.shape) != shape
        or list(store.brick) != chunks
        or store.offsets.shape != grid
        or store.size != math.prod(chunks)
        or not (0 <= rows[0] < rows[1] <= grid[0])
    ):
        raise DriverError(
            "brick source, shape, chunks, offset grid or row range differs from frozen level-1 layout"
        )
    digest = hashlib.sha256()
    entries = []
    absent = 0
    for z in range(*rows):
        for y in range(grid[1]):
            for x in range(grid[2]):
                offset = int(store.offsets[z, y, x])
                if offset == -2:
                    absent += 1
                    continue
                if offset < 0:
                    raise DriverError(f"CT brick {z}/{y}/{x} was never fetched")
                key = f"{z}/{y}/{x}"
                raw = store.read_brick((z, y, x)).tobytes()
                if len(raw) != store.size:
                    raise DriverError(f"short brick {key}")
                entries.append([key, len(raw), hashlib.md5(raw, usedforsecurity=False).hexdigest()])
                digest.update((key + ":").encode())
                digest.update(raw)
    return {
        "source": request["expected_raw_source"],
        "shape_zyx": shape,
        "brick": chunks,
        "z_rows": rows,
        "bricks_present": len(entries),
        "bricks_absent_masked": absent,
        "bricks_unknown": 0,
        "bytes_present": len(entries) * store.size,
        "inventory_sha256": canonical_hash(sorted(entries)),
        "content_sha256": digest.hexdigest(),
    }


def check_bricks(bricks, request):
    pin, counts = request["level_1"], request["brick_inventory"]
    rows = request["unit"]["rows"]
    expected = {
        "source": request["expected_raw_source"],
        "shape_zyx": pin["shape_zyx"],
        "brick": pin["chunks"],
        "z_rows": rows,
        "bricks_present": counts["present"],
        "bricks_absent_masked": counts["absent"],
        "bricks_unknown": 0,
        "bytes_present": counts["present"] * math.prod(pin["chunks"]),
        "inventory_sha256": counts["sha256"],
        "content_sha256": counts["content_sha256"],
    }
    slots = (rows[1] - rows[0]) * math.prod(
        -(-s // c) for s, c in zip(pin["shape_zyx"][1:], pin["chunks"][1:])
    )
    if (
        counts["present"] <= 0
        or counts["present"] + counts["absent"] != slots
        or not isinstance(bricks, dict)
        or set(bricks) != set(expected)
        or canonical_hash(bricks) != canonical_hash(expected)
    ):
        raise DriverError(
            "CT brick counts, digest or layout do not match the frozen brick inventory"
        )


def node_receipt(request, metadata, bricks, out):
    check_bricks(bricks, request)
    return {
        "schema": 2,
        "stage_id": request["stage_id"],
        "freeze_digest": request["freeze_digest"],
        "sample": request["sample"],
        "volume": request["volume"],
        "unit": request["unit"],
        "level_1": metadata,
        "ct_bricks": bricks,
        "node_sha256": node_hashes(out),
    }


def durable_write(path, data):
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    if os.name == "posix":
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)


def verify_node_receipt(path, request, metadata, out):
    try:
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if path.with_suffix(".sha256").read_text() != digest:
            raise DriverError("CT/node receipt digest differs from the completed detection")
        receipt = json.loads(raw)
        if not isinstance(receipt, dict):
            raise DriverError("invalid CT/node receipt schema")
        expected = node_receipt(request, metadata, receipt.get("ct_bricks"), out)
        if raw != json.dumps(expected, sort_keys=True, indent=1).encode():
            raise DriverError("invalid CT/node receipt encoding, schema or node payload hashes")
    except (OSError, ValueError) as exc:
        raise DriverError(f"{out} cannot be tied to the CT bricks: {exc}") from exc
    return receipt, digest


def check_fit_inputs(hx, sample, volume):
    check_raw_ct_only(catalog_row(hx, sample, volume), sample, volume)
    scan = Path(hx.roots.LEVEL_ROUTE) / sample / volume
    axis = scan / "sheet" / "axis.json"
    if axis.exists() or axis.is_symlink():
        raise DriverError(f"prohibited cached published scroll axis: {axis}")
    # This single-unit route never needs an imported scan-wide curl or another node route.
    nodes = scan / "nodes"
    expected = Path(hx.roots.NODE_ROUTE) / sample / volume / "nodes"
    if (scan / "curl.json").exists() or (
        (nodes.exists() or nodes.is_symlink()) and nodes.resolve() != expected.resolve()
    ):
        raise DriverError("prohibited cached scan-wide curl or foreign node inputs")
    # The pinned single-unit fit produces only its nodes link and its pieces subtree.
    if scan.is_dir():
        extra = [p.name for p in scan.iterdir() if p.name not in {"sheet", "nodes", "pieces"}]
        sheet = scan / "sheet"
        if (
            extra
            or sheet.is_symlink()
            or (sheet.exists() and (not sheet.is_dir() or any(sheet.iterdir())))
        ):
            raise DriverError(f"prohibited cached non-CT inputs in the isolated fit route: {scan}")


def fetch_with_retries(hx: SimpleNamespace, job: dict[str, Any]) -> Path:
    """Fetch the unit's bricks; a brick store resumes, so a failed pass is simply run again.

    Upstream's own loop (``detect_nodes.run``) makes ``PASSES`` passes for the same reason.
    """
    passes = int(hx.detect_nodes.PASSES)
    for attempt in range(1, passes + 1):
        try:
            return hx.detect_nodes.fetch_chunk(job)
        except (OSError, ValueError, RuntimeError, http.client.HTTPException) as error:  # as detect_chunk retries
            print(f"fetch pass {attempt} of {passes} failed: {error}", flush=True)
            if attempt == passes:
                raise
    raise DriverError("unreachable")


def detect(request: dict[str, Any], hx: SimpleNamespace | None = None) -> dict[str, Any]:
    hx = hx or load_modules()
    sample, volume, unit = request["sample"], request["volume"], request["unit"]
    check_roots(active_roots(hx, sample), request["data_root"])
    row = catalog_row(hx, sample, volume)
    check_raw_ct_only(row, sample, volume)
    source = raw_source(row, unit["level"])
    if source != request["expected_raw_source"] or row["voxel_um"] != request["voxel_um"]:
        raise DriverError(
            f"catalog resolves {sample}:{volume} to {source} at {row['voxel_um']} um, the pre-declared "
            f"source is {request['expected_raw_source']} at {request['voxel_um']} um"
        )
    metadata = level_metadata(request)
    check_fit_inputs(hx, sample, volume)
    catalog_file = Path(hx.roots.SCAN_CATALOG) / "metadata.json"
    nodes = hx.roots.stage_folder(
        hx.roots.scan_folder(sample, volume, route=hx.roots.NODE_ROUTE), "nodes"
    )
    out = nodes / unit["name"]
    report: dict[str, Any] = {
        "raw_source": source,
        "catalog_sha256": sha256_file(catalog_file) if catalog_file.is_file() else None,
        "unit_folder": str(out),
    }
    # The digest of the level-1 bricks the unit was detected from is kept in the data root beside
    # the fit it describes: a resumed run reads it back, because by then the bricks are deleted.
    identity_path = Path(request["data_root"]) / f"stage1_ct_bricks_{unit['name']}.json"
    done = hx.stage_queue.done(out, hx.detect_nodes.METHOD, hx.detect_nodes.SAME_OUTPUT)
    if done:
        receipt, receipt_hash = verify_node_receipt(identity_path, request, metadata, out)
    else:
        free = free_gib(Path(hx.roots.NODE_ROUTE))
        if free < hx.detect_nodes.FLOOR_GIB:
            raise DriverError(
                f"{free:.1f} GiB free on the data disc, under HerculeX's {hx.detect_nodes.FLOOR_GIB} GiB floor"
            )
        # jobs() yields every unit of the scan still to do: 8 of them for this volume. Only the
        # declared one is ever fetched.
        pending = list(hx.detect_nodes.jobs([sample], False, volume))
        job = select_job(pending, request)
        report["pending_units_not_fetched"] = sorted(j["out"].name for j in pending if j is not job)
        hx.gpu_nodes.gpu_library()
        lock = hx.stage_queue.stage_lock(Path(hx.roots.NODE_ROUTE) / "sheet-detector.lock")
        try:
            folder = fetch_with_retries(hx, job)
            store = hx.brick_store.BrickStore(folder)
            bricks = store_identity(store, request)
            check_bricks(bricks, request)
            if hx.detect_nodes.detect_chunk(job, Fetched(folder)):
                raise DriverError(f"sheet detection failed on {unit['name']} (see the log above)")
            if not hx.stage_queue.done(out, hx.detect_nodes.METHOD, hx.detect_nodes.SAME_OUTPUT):
                raise DriverError(f"{out} has no finished record after detection")
            receipt = node_receipt(request, metadata, bricks, out)
            encoded = json.dumps(receipt, sort_keys=True, indent=1).encode()
            receipt_hash = hashlib.sha256(encoded).hexdigest()
            durable_write(identity_path, encoded)
            durable_write(identity_path.with_suffix(".sha256"), receipt_hash.encode())
            if not request.get("keep_bricks"):
                shutil.rmtree(folder, ignore_errors=True)
        finally:
            lock.close()
        if not hx.stage_queue.done(out, hx.detect_nodes.METHOD, hx.detect_nodes.SAME_OUTPUT):
            raise DriverError(f"{out} has no finished record after detection")
    record = hx.stage_queue.record_of(out)
    check_binding(f"nodes unit {out.name}", record, sample, volume, "volume")
    declared = {"level": unit["level"], "rows": unit["rows"], "cell_planes": unit["cell_planes"]}
    observed = {key: record.get(key) for key in declared}
    if observed != declared or record.get("unit_rows") != request["expected_constants"]["unit_rows"]:
        raise DriverError(f"nodes record {observed} does not match the pre-declared unit {declared}")
    units = sorted(p.name for p in nodes.iterdir() if p.is_dir() and not p.name.endswith(".building"))
    if units != [unit["name"]]:
        raise DriverError(f"the scan holds units {units}; exactly [{unit['name']!r}] is allowed")
    report.update(
        {
            "ct_bricks": receipt["ct_bricks"],
            "node_receipt": receipt,
            "node_receipt_sha256": receipt_hash,
            "node_receipt_path": str(identity_path),
            "resumed_finished_unit": bool(done),
            "record": record,
            "record_sha256": sha256_file(out / hx.stage_queue.RECORD),
            "units_present": units,
            "scans_present": check_single_volume(hx, sample, volume),
        }
    )
    return report


def check_free(hx: SimpleNamespace, request: dict[str, Any]) -> None:
    """HerculeX's own floor for the level stage, or the declared one if that is higher."""
    floor = max(hx.sampler.FLOOR_BYTES / GIB, float(request.get("min_free_gib", 0.0)))
    free = free_gib(Path(hx.roots.LEVEL_ROUTE))
    if free < floor:
        raise DriverError(f"{free:.1f} GiB free on the data disc, under the {floor:.0f} GiB floor")


def pieces(request: dict[str, Any], hx: SimpleNamespace | None = None) -> dict[str, Any]:
    hx = hx or load_modules()
    sample, volume, unit = request["sample"], request["volume"], request["unit"]
    check_roots(active_roots(hx, sample), request["data_root"])
    check_single_volume(hx, sample, volume)
    nodes = hx.roots.stage_folder(
        hx.roots.scan_folder(sample, volume, route=hx.roots.NODE_ROUTE), "nodes"
    )
    units = sorted(p.name for p in nodes.iterdir() if p.is_dir() and not p.name.endswith(".building"))
    if units != [unit["name"]]:
        # With a second rows-* unit run_levels would take one curl from the scan-wide rows, and
        # a band-* unit would change which units it skips.
        raise DriverError(f"the scan holds units {units}; exactly [{unit['name']!r}] is allowed")
    out = Path(hx.roots.LEVEL_ROUTE) / sample / volume / "pieces" / unit["name"]
    check_fit_inputs(hx, sample, volume)
    receipt_path = Path(request["data_root"]) / f"stage1_ct_bricks_{unit['name']}.json"
    verify_node_receipt(receipt_path, request, level_metadata(request), nodes / unit["name"])
    done = hx.stage_queue.done(out, hx.run_levels.METHOD, hx.run_levels.SAME_OUTPUT)
    if not done:
        check_free(hx, request)
        todo = [(str(n), str(o)) for n, o in hx.run_levels.units({sample}, False, volume)]
        if todo != [(str(nodes / unit["name"]), str(out))]:
            raise DriverError(f"run_levels would fit {todo}, not only {unit['name']}")
        hx.run_levels.run([sample], band=False, volume=volume)
        if not hx.stage_queue.done(out, hx.run_levels.METHOD, hx.run_levels.SAME_OUTPUT):
            raise DriverError(f"{out} has no finished record after the level fit")
    record = hx.stage_queue.record_of(out)
    check_binding(f"pieces unit {out.name}", record, sample, volume, "volume")
    check_fit_inputs(hx, sample, volume)
    centres = record.get("centres") or {}
    summary = {key: record.get(key) for key in (
        "sample", "volume", "voxel_um", "level", "chunks", "cell_planes", "nodes", "placed",
        "area_cm2", "area_in_1cm2_pieces", "pieces_1cm2", "pieces_4cm2", "largest_mm2", "isometry",
        "stretch_p5_p50_p95", "chirality", "gap_um", "seconds", "method",
    )}
    return {
        "resumed_finished_unit": bool(done),
        "unit_folder": str(out),
        "record_summary": summary,
        "scroll_axis": {
            "published_umbilicus_used": False,
            "centres": {key: value for key, value in centres.items() if key != "segments"},
            "segments": len(centres.get("segments") or []),
        },
        "pieces_in_record": len(record.get("pieces") or []),
        "record_sha256": sha256_file(out / hx.stage_queue.RECORD),
        "scans_present": check_single_volume(hx, sample, volume),
    }


# ------------------------------------------------------------------------------------------
# Inventory and export
# ------------------------------------------------------------------------------------------


def piece_folders(unit_folder: Path) -> list[Path]:
    return sorted(p for p in Path(unit_folder).glob("piece-*") if p.is_dir())


def read_meta(folder: Path, sample: str, volume: str) -> dict[str, Any]:
    meta = json.loads((folder / "meta.json").read_text())
    check_binding(f"piece {folder.name}", meta, sample, volume, "scan")
    return meta


def inventory(request: dict[str, Any], hx: SimpleNamespace | None = None) -> dict[str, Any]:
    """Every fitted piece with what it is bound to and the SHA-256 of each of its files."""
    hx = hx or load_modules()
    sample, volume, unit = request["sample"], request["volume"], request["unit"]
    check_roots(active_roots(hx, sample), request["data_root"])
    unit_folder = Path(hx.roots.LEVEL_ROUTE) / sample / volume / "pieces" / unit["name"]
    rows = []
    for folder in piece_folders(unit_folder):
        meta = read_meta(folder, sample, volume)
        missing = [name for name in PIECE_FILES if not (folder / name).is_file()]
        if missing:
            raise DriverError(f"piece {folder.name} lacks {missing}")
        rows.append(
            {
                "piece": folder.name,
                "sample": meta["sample"],
                "scan": meta["scan"],
                "bbox": meta.get("bbox"),
                "cells": meta.get("cells"),
                "source": meta.get("source", meta.get("piece")),
                "sha256": {name: sha256_file(folder / name) for name in PIECE_FILES},
            }
        )
    unit_files = {
        path.name: sha256_file(path) for path in sorted(unit_folder.iterdir()) if path.is_file()
    }
    payload = {"sample": sample, "volume": volume, "unit": unit["name"], "unit_files": unit_files, "pieces": rows}
    out = Path(request["inventory_path"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1, sort_keys=True))
    return {
        "inventory_path": str(out),
        "inventory_sha256": sha256_file(out),
        "pieces": len(rows),
        "unit_files": unit_files,
        "scans_present": check_single_volume(hx, sample, volume),
    }


def boxes_overlap(bbox: Any, low: list[float], high: list[float]) -> bool:
    return bool(bbox) and all(bbox[0][axis] <= high[axis] and bbox[1][axis] >= low[axis] for axis in range(3))


def export(request: dict[str, Any], hx: SimpleNamespace | None = None) -> dict[str, Any]:
    """Write, for every piece near a box, the mesh HerculeX would sample, as files.

    The box is plain coordinates; this process never sees a reference mesh, stack or label.
    ``readable_mesh`` only adds cells (bridged gaps) and moves positions (smoothing), so the
    exported quality keeps LOCKED where the fit locked a cell and marks everything else that is
    valid as INTERPOLATED. HerculeX's two-cell margin extension is deliberately not applied:
    extrapolated cells are not written.
    """
    import numpy as np

    hx = hx or load_modules()
    sample, volume, unit = request["sample"], request["volume"], request["unit"]
    check_roots(active_roots(hx, sample), request["data_root"])
    settings = {"cells": hx.sampler.MESH_SMOOTHING_CELLS, "reach": hx.sampler.BRIDGE_CELLS}
    if settings != request["sampling_mesh"]:
        raise DriverError(f"HerculeX samples with {settings}, the pre-declared mesh is {request['sampling_mesh']}")
    check_free(hx, request)
    unit_folder = Path(hx.roots.LEVEL_ROUTE) / sample / volume / "pieces" / unit["name"]
    out_root = Path(request["out_dir"])
    low, high = request["box_low_xyz"], request["box_high_xyz"]
    exported, considered = [], 0
    for folder in piece_folders(unit_folder):
        considered += 1
        meta = read_meta(folder, sample, volume)
        if not boxes_overlap(meta.get("bbox"), low, high):
            continue
        xyz, _ = hx.sampler.load_surface(folder)
        fitted_quality = np.load(folder / "quality.npy")
        fitted_valid = xyz[0] > 0
        if not np.array_equal(fitted_quality != UNKNOWN, fitted_valid):
            raise DriverError(f"piece {folder.name}: quality.npy disagrees with its grid")
        readable = hx.sampler.readable_mesh(xyz, meta["stride"], settings["cells"], settings["reach"])
        valid = readable[0] > 0
        if (fitted_valid & ~valid).any():
            raise DriverError(f"piece {folder.name}: readable_mesh dropped fitted cells")
        from scipy.ndimage import distance_transform_edt

        locked = fitted_quality == LOCKED
        distance = distance_transform_edt(~locked) if locked.any() else np.full(valid.shape, np.inf)
        bridged = valid & ~fitted_valid
        rejected = bridged & (distance > settings["reach"])
        valid = valid & ~rejected
        displacements = np.linalg.norm(readable[:, locked] - xyz[:, locked], axis=0)
        support = {
            "max_bridge_distance_grid_steps": settings["reach"],
            "bridge_nodes_over_cap_removed": int(rejected.sum()),
            "max_retained_bridge_distance": float(distance[bridged & valid].max(initial=0)),
            "locked_coordinate_displacement_vox_max": float(displacements.max(initial=0)),
            "locked_coordinate_displacement_vox_mean": float(displacements.mean())
            if locked.any()
            else None,
        }
        quality = np.where(valid, np.where(fitted_quality == LOCKED, LOCKED, INTERPOLATED), UNKNOWN).astype(np.uint8)
        target = out_root / folder.name
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True)
        for axis, letter in enumerate("xyz"):
            hx.tifffile.imwrite(target / f"{letter}.tif", np.where(valid, readable[axis], -1).astype(np.float32))
        np.save(target / "quality.npy", quality)
        np.save(target / "valid.npy", valid)
        fitted_sha256 = {name: sha256_file(folder / name) for name in PIECE_FILES}
        (target / "meta.json").write_text(
            json.dumps(
                {
                    **meta,
                    "sampling_mesh": hx.sampler.SAMPLING,
                    "margin_extension": "none",
                    "sampling_support": support,
                    "derived_from_piece": folder.name,
                    "derived_from_sha256": fitted_sha256,
                },
                indent=1,
                sort_keys=True,
            )
        )
        exported.append(
            {
                "piece": folder.name,
                "fitted_folder": str(folder),
                "fitted_sha256": fitted_sha256,
                "sampling_folder": str(target),
                "sampling_sha256": {p.name: sha256_file(p) for p in sorted(target.iterdir())},
                "cells": {
                    "locked": int((quality == LOCKED).sum()),
                    "interpolated_by_fit": int((fitted_quality == INTERPOLATED).sum()),
                    "bridged_for_sampling": int((valid & ~fitted_valid).sum()),
                },
            }
        )
    return {
        "sampling_mesh": hx.sampler.SAMPLING,
        "box_low_xyz": low,
        "box_high_xyz": high,
        "pieces_considered": considered,
        "pieces_exported": len(exported),
        "exported": exported,
    }


COMMANDS = {"preflight": preflight, "detect": detect, "pieces": pieces, "inventory": inventory, "export": export}


def versions() -> dict[str, str | None]:
    found: dict[str, str | None] = {"python": sys.version.split()[0]}
    for name in ("numpy", "scipy", "tifffile", "torch", "nvidia-cuda-nvrtc", "nvidia-cuda-nvrtc-cu12", "zstandard"):
        try:
            found[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            found[name] = None
    return found


def main(argv: list[str]) -> int:
    request = json.loads(Path(argv[1]).read_text())
    report: dict[str, Any] = {
        "command": request.get("command"),
        "cwd": os.getcwd(),
        "executable": sys.executable,
        "herculex_head": git_head(Path.cwd()),
        "versions": versions(),
    }
    try:
        report.update(COMMANDS[request["command"]](request))
        report["ok"] = True
    except Exception as error:  # noqa: BLE001 - every failure must reach the report
        report.update({"ok": False, "error": f"{type(error).__name__}: {error}", "traceback": traceback.format_exc()})
    Path(request["report_path"]).write_text(json.dumps(report, indent=1, sort_keys=True, default=str))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
