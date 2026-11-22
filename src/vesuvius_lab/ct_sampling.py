"""Raw-CT access and normal-direction sampling for surface renders (NumPy only).

:class:`ChunkedVolume` reads an uncompressed, C-order, uint8 Zarr v2 array chunk by chunk
through a ``fetch(index) -> bytes | None`` callable (``None`` is an absent, masked-out chunk,
read as zeros). It records the SHA-256 of every chunk it reads, so a run can publish an
input-content inventory of exactly the CT it sampled.

:func:`sample_layers` turns per-pixel surface points and unit normals into a ``[L, h, w]`` uint8
layer stack: layer ``l`` is the CT at ``point + offsets[l] * normal``, trilinear between voxel
centres at integer coordinates (the convention of both VC3D and HerculeX's ``column_kernels.c``).
"""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np

ChunkIndex = tuple[int, int, int]
ChunkFetcher = Callable[[ChunkIndex], "bytes | None"]
ABSENT = "absent"
MAX_BOX_VOXELS = 768 * 1024 * 1024
BLOCK_VOXEL_BUDGET = 48 * 1024 * 1024


class VolumeError(RuntimeError):
    """The CT array is not in the layout this reader supports, or its content changed."""


@dataclass(frozen=True)
class ArraySpec:
    shape: tuple[int, int, int]
    chunks: tuple[int, int, int]


def parse_zarray(text: str | bytes) -> ArraySpec:
    """Validate a Zarr v2 ``.zarray`` as raw uint8, C order, ``/``-separated 3D chunks."""
    meta = json.loads(text)
    problems = []
    if meta.get("zarr_format") != 2:
        problems.append(f"zarr_format {meta.get('zarr_format')!r} != 2")
    if meta.get("dtype") != "|u1":
        problems.append(f"dtype {meta.get('dtype')!r} != '|u1'")
    if meta.get("compressor") is not None or meta.get("filters") is not None:
        problems.append("compressor/filters must be null (raw chunks)")
    if meta.get("order") != "C":
        problems.append(f"order {meta.get('order')!r} != 'C'")
    if meta.get("dimension_separator") != "/":
        problems.append(f"dimension_separator {meta.get('dimension_separator')!r} != '/'")
    shape, chunks = meta.get("shape"), meta.get("chunks")
    if not (isinstance(shape, list) and isinstance(chunks, list) and len(shape) == len(chunks) == 3):
        problems.append(f"shape {shape!r} / chunks {chunks!r} must both be 3D")
    if problems:
        raise VolumeError("unsupported .zarray: " + "; ".join(problems))
    return ArraySpec(tuple(int(v) for v in shape), tuple(int(v) for v in chunks))


class ChunkedVolume:
    """Lazy ``[z, y, x]`` reader with an LRU chunk cache and a content inventory."""

    def __init__(
        self,
        spec: ArraySpec,
        fetch: ChunkFetcher,
        *,
        max_cached_chunks: int = 4096,
        workers: int = 16,
    ) -> None:
        if max_cached_chunks < 1 or workers < 1:
            raise ValueError("max_cached_chunks and workers must be >= 1")
        self.spec = spec
        self._fetch = fetch
        self._max = int(max_cached_chunks)
        self._workers = int(workers)
        self._cache: OrderedDict[ChunkIndex, np.ndarray | None] = OrderedDict()
        self._seen: dict[ChunkIndex, tuple[int, str]] = {}
        self._chunk_bytes = int(np.prod(spec.chunks))
        self._grid = tuple(-(-s // c) for s, c in zip(spec.shape, spec.chunks))

    def _load(self, index: ChunkIndex) -> np.ndarray | None:
        raw = self._fetch(index)
        if raw is None:
            record = (0, ABSENT)
            chunk = None
        else:
            if len(raw) != self._chunk_bytes:
                raise VolumeError(
                    f"chunk {index} holds {len(raw)} bytes, expected {self._chunk_bytes} "
                    "(a raw chunk is always full size)"
                )
            record = (len(raw), hashlib.sha256(raw).hexdigest())
            chunk = np.frombuffer(raw, dtype=np.uint8).reshape(self.spec.chunks)
        earlier = self._seen.setdefault(index, record)
        if earlier != record:
            raise VolumeError(f"chunk {index} changed between two reads of the same run")
        return chunk

    def _ensure(self, indices: Sequence[ChunkIndex]) -> None:
        if len(indices) > self._max:
            raise VolumeError(
                f"one read needs {len(indices)} chunks but the cache holds {self._max}; "
                "read a smaller box"
            )
        missing = [index for index in indices if index not in self._cache]
        if missing:
            with ThreadPoolExecutor(max_workers=min(self._workers, len(missing))) as pool:
                loaded = list(pool.map(self._load, missing))
            for index, chunk in zip(missing, loaded):
                self._cache[index] = chunk
        for index in indices:
            self._cache.move_to_end(index)
        while len(self._cache) > self._max:
            self._cache.popitem(last=False)

    def read_box(self, low: Sequence[int], high: Sequence[int], *, with_support: bool = False):
        """The half-open box ``[low, high)`` in ``(z, y, x)``; zeros outside the array."""
        low = [int(v) for v in low]
        high = [int(v) for v in high]
        size = [b - a for a, b in zip(low, high)]
        if any(s <= 0 for s in size):
            raise ValueError(f"empty box {low} .. {high}")
        if int(np.prod(size, dtype=np.int64)) > MAX_BOX_VOXELS:
            raise VolumeError(f"box {size} exceeds {MAX_BOX_VOXELS} voxels; read it in tiles")
        out = np.zeros(size, dtype=np.uint8)
        measured = np.zeros(size, dtype=bool) if with_support else None
        spans = [
            range(max(a, 0) // c, min(-(-min(b, s) // c), g)) if min(b, s) > max(a, 0) else range(0)
            for a, b, s, c, g in zip(low, high, self.spec.shape, self.spec.chunks, self._grid)
        ]
        indices = [(cz, cy, cx) for cz in spans[0] for cy in spans[1] for cx in spans[2]]
        self._ensure(indices)
        for index in indices:
            chunk = self._cache[index]
            if chunk is None:
                continue
            target, source = [], []
            for i, c, a, b, s in zip(index, self.spec.chunks, low, high, self.spec.shape):
                first, last = max(a, i * c), min(b, (i + 1) * c, s)
                target.append(slice(first - a, last - a))
                source.append(slice(first - i * c, last - i * c))
            out[tuple(target)] = chunk[tuple(source)]
            if measured is not None:
                measured[tuple(target)] = True
        return (out, measured) if with_support else out

    def inventory(self) -> list[list[Any]]:
        """``[key, size_bytes, sha256 | "absent"]`` of every chunk read so far, sorted by key."""
        return sorted(
            [f"{cz}/{cy}/{cx}", size, digest] for (cz, cy, cx), (size, digest) in self._seen.items()
        )

    def inventory_digest(self) -> dict[str, Any]:
        rows = self.inventory()
        payload = json.dumps(rows, separators=(",", ":"), ensure_ascii=True).encode("ascii")
        return {
            "chunks_read": len(rows),
            "chunks_absent": sum(1 for row in rows if row[2] == ABSENT),
            "total_bytes": sum(row[1] for row in rows),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }


def disk_cached(
    fetch: ChunkFetcher, cache_dir: Path, *, array_uri: str, zarray_sha256: str
) -> ChunkFetcher:
    """A level's URI and raw metadata digest namespace both present and absent chunk records."""
    identity = json.dumps([array_uri.rstrip("/"), zarray_sha256], separators=(",", ":")).encode()
    cache_dir = Path(cache_dir) / hashlib.sha256(identity).hexdigest()

    def cached(index: ChunkIndex) -> bytes | None:
        path = cache_dir / str(index[0]) / str(index[1]) / str(index[2])
        marker = path.with_name(path.name + ".absent")
        if path.is_file():
            return path.read_bytes()
        if marker.is_file():
            return None
        raw = fetch(index)
        path.parent.mkdir(parents=True, exist_ok=True)
        if raw is None:
            marker.touch()
        else:
            with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
                partial = Path(stream.name)
                stream.write(raw)
            partial.replace(path)
        return raw

    return cached


def s3_chunk_fetcher(array_uri: str, storage_options: dict[str, Any]) -> ChunkFetcher:
    """Fetch ``<array_uri>/<cz>/<cy>/<cx>`` from S3; a missing key is an absent chunk."""
    import s3fs

    fs = s3fs.S3FileSystem(**storage_options)
    prefix = array_uri.removeprefix("s3://").rstrip("/")

    def fetch(index: ChunkIndex) -> bytes | None:
        try:
            return fs.cat_file(f"{prefix}/{index[0]}/{index[1]}/{index[2]}")
        except FileNotFoundError:
            return None

    return fetch


def open_s3_volume(
    array_uri: str,
    storage_options: dict[str, Any],
    *,
    expected: ArraySpec | None = None,
    cache_dir: Path | None = None,
    expected_zarray_sha256: str | None = None,
    **volume_options: Any,
) -> ChunkedVolume:
    """Open one array level, checking its ``.zarray`` against the pre-declared shape."""
    import s3fs

    fs = s3fs.S3FileSystem(**storage_options)
    metadata = fs.cat_file(array_uri.removeprefix("s3://").rstrip("/") + "/.zarray")
    digest = hashlib.sha256(metadata).hexdigest()
    if expected_zarray_sha256 is not None and digest != expected_zarray_sha256:
        raise VolumeError(f"{array_uri}: .zarray SHA-256 {digest} differs from the freeze")
    spec = parse_zarray(metadata)
    if expected is not None and spec != expected:
        raise VolumeError(f"{array_uri}: array is {spec}, the pre-declared layout is {expected}")
    fetch = s3_chunk_fetcher(array_uri, storage_options)
    if cache_dir is not None:
        fetch = disk_cached(fetch, cache_dir, array_uri=array_uri, zarray_sha256=digest)
    return ChunkedVolume(spec, fetch, **volume_options)


# ------------------------------------------------------------------------------------------
# Sampling
# ------------------------------------------------------------------------------------------


def sample_trilinear(
    volume: ChunkedVolume, x: np.ndarray, y: np.ndarray, z: np.ndarray, *, with_support=False
):
    """CT at float voxel coordinates (any shape, one read box); float32 in ``[0, 255]``."""
    x, y, z = (np.asarray(v, dtype=np.float64) for v in (x, y, z))
    if not (x.shape == y.shape == z.shape):
        raise ValueError(f"coordinate shapes differ: {x.shape}, {y.shape}, {z.shape}")
    if x.size == 0:
        empty = np.zeros(x.shape, dtype=np.float32)
        return (empty, empty.astype(bool)) if with_support else empty
    if not (np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(z).all()):
        raise ValueError("sample coordinates must be finite")
    whole = [np.floor(v).astype(np.int64) for v in (z, y, x)]
    part = [v - w for v, w in zip((z, y, x), whole)]
    low = [int(w.min()) for w in whole]
    high = [int(w.max()) + 2 for w in whole]
    measured = None
    if with_support:
        box, measured = volume.read_box(low, high, with_support=True)
        measured = measured.ravel()
    else:
        box = volume.read_box(low, high)
    support = np.ones(x.shape, dtype=bool) if with_support else None
    _, ny, nx = box.shape
    flat = box.reshape(-1)
    base = ((whole[0] - low[0]) * ny + (whole[1] - low[1])) * nx + (whole[2] - low[2])
    out = np.zeros(x.shape, dtype=np.float64)
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                weight = (
                    (part[0] if dz else 1 - part[0])
                    * (part[1] if dy else 1 - part[1])
                    * (part[2] if dx else 1 - part[2])
                )
                corner = base + (dz * ny + dy) * nx + dx
                out += weight * flat[corner]
                if with_support:
                    support &= (weight == 0) | measured[corner]
    values = out.astype(np.float32)
    return (values, support) if with_support else values


def sample_layers(
    volume: ChunkedVolume,
    points: np.ndarray,
    normals: np.ndarray,
    valid: np.ndarray,
    offsets: Sequence[float],
    *,
    tile: int = 256,
    with_support: bool = False,
):
    """``[L, h, w]`` uint8 stack: layer ``l`` is the CT at ``points + offsets[l] * normals``.

    Values are rounded to nearest, as HerculeX's sampler does. Invalid pixels stay 0. The
    surface is processed in ``tile``-pixel squares, and a square whose samples span more than
    ``BLOCK_VOXEL_BUDGET`` voxels of CT is halved until it does not: neighbouring pixels may be
    a voxel apart (a render) or many voxels apart (a coarse lattice of profiles), and the read
    box has to stay small either way.
    """
    if points.shape != normals.shape or points.shape[0] != 3 or points.shape[1:] != valid.shape:
        raise ValueError(
            f"expected points/normals [3, h, w] and valid [h, w], got {points.shape}, "
            f"{normals.shape}, {valid.shape}"
        )
    steps = np.asarray(list(offsets), dtype=np.float64)
    if steps.ndim != 1 or steps.size == 0 or not np.isfinite(steps).all():
        raise ValueError("offsets must be a non-empty list of finite numbers")
    height, width = valid.shape
    stack = np.zeros((steps.size, height, width), dtype=np.uint8)
    measured = np.zeros(stack.shape, dtype=bool) if with_support else None
    extremes = np.array([steps.min(), steps.max()])

    def block(y0: int, y1: int, x0: int, x1: int) -> None:
        window = (slice(y0, y1), slice(x0, x1))
        keep = valid[window]
        if not keep.any():
            return
        origin = points[(slice(None), *window)][:, keep].astype(np.float64)
        direction = normals[(slice(None), *window)][:, keep].astype(np.float64)
        # A sample position is linear in its offset, so the two extreme offsets bound the box.
        ends = origin[:, None, :] + extremes[None, :, None] * direction[:, None, :]
        extent = np.floor(ends.max(axis=(1, 2))) - np.floor(ends.min(axis=(1, 2))) + 2
        if float(np.prod(extent)) > BLOCK_VOXEL_BUDGET and (y1 - y0 > 1 or x1 - x0 > 1):
            if y1 - y0 >= x1 - x0:
                middle = (y0 + y1) // 2
                block(y0, middle, x0, x1)
                block(middle, y1, x0, x1)
            else:
                middle = (x0 + x1) // 2
                block(y0, y1, x0, middle)
                block(y0, y1, middle, x1)
            return
        position = origin[:, None, :] + steps[None, :, None] * direction[:, None, :]
        values = sample_trilinear(volume, *position, with_support=with_support)
        if with_support:
            values, support = values
            measured[(slice(None), *window)][:, keep] = support
        sampled = np.zeros((steps.size, *keep.shape), dtype=np.uint8)
        sampled[:, keep] = np.clip(np.rint(values), 0, 255).astype(np.uint8)
        stack[(slice(None), *window)] = sampled

    for y0 in range(0, height, tile):
        for x0 in range(0, width, tile):
            block(y0, min(y0 + tile, height), x0, min(x0 + tile, width))
    return (stack, measured) if with_support else stack
