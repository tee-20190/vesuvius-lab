"""Raw-CT access and normal-direction sampling for surface renders (NumPy only).

:class:`ChunkedVolume` reads an uncompressed, C-order, uint8 Zarr v2 array chunk by chunk
through a ``fetch(index) -> bytes | None`` callable (``None`` is an absent, masked-out chunk,
read as zeros). It records the SHA-256 of every chunk it reads, so a run can publish an
input-content inventory of exactly the CT it sampled.

For anonymous public S3 OME-Zarr buckets (``s3://vesuvius-challenge-open-data/...``),
:func:`http_s3_chunk_fetcher` issues thread-safe pooled HTTPS GET requests via ``httpx.Client``
with keep-alive reuse and exponential retry/backoff on transient 5xx/429/network errors,
avoiding ``s3fs``/``aiohttp`` single-event-loop contention.

:func:`sample_layers` turns per-pixel surface points and unit normals into a ``[L, h, w]`` uint8
layer stack: layer ``l`` is the CT at ``point + offsets[l] * normal``, trilinear between voxel
centres at integer coordinates (the convention of both VC3D and HerculeX's ``column_kernels.c``).
Before sampling each bounded wave of tiles, it computes all unique required ``(cz, cy, cx)``
chunks up front and prefetches missing chunks concurrently, producing bit-identical outputs to
``prefetch_workers=1``.
"""

from __future__ import annotations

import hashlib
import json
import random
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Self

import numpy as np

ChunkIndex = tuple[int, int, int]
ChunkFetcher = Callable[[ChunkIndex], "bytes | None"]
ABSENT = "absent"
MAX_BOX_VOXELS = 768 * 1024 * 1024
BLOCK_VOXEL_BUDGET = 48 * 1024 * 1024
DEFAULT_PREFETCH_WORKERS = 16
RETRYABLE_HTTP_STATUS = frozenset({408, 429, 500, 502, 503, 504})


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


def _spec_grid(spec: ArraySpec) -> tuple[int, int, int]:
    return tuple(-(-s // c) for s, c in zip(spec.shape, spec.chunks))


def _box_chunk_indices(
    spec: ArraySpec, low: Sequence[int], high: Sequence[int]
) -> list[ChunkIndex]:
    grid = _spec_grid(spec)
    spans = [
        range(max(a, 0) // c, min(-(-min(b, s) // c), g)) if min(b, s) > max(a, 0) else range(0)
        for a, b, s, c, g in zip(low, high, spec.shape, spec.chunks, grid)
    ]
    return [(cz, cy, cx) for cz in spans[0] for cy in spans[1] for cx in spans[2]]


def _derive_io_rates(raw: dict[str, Any]) -> dict[str, Any]:
    out = dict(raw)
    wall = float(out["fetch_wall_seconds"])
    disk_hits = int(out["disk_hits"])
    remote_fetches = int(out["remote_fetches"])
    remote_bytes = int(out["remote_bytes"])
    disk_bytes = int(out["disk_bytes"])
    prefetch_batches = int(out["prefetch_batches"])
    ram_for_rate = int(out["prefetch_ram_hits"]) if prefetch_batches > 0 else int(out["ram_hits"])
    cache_hits = ram_for_rate + disk_hits
    unique_total = cache_hits + remote_fetches
    chunks_loaded = disk_hits + remote_fetches
    out["cache_hits"] = cache_hits
    out["cache_hit_rate"] = round(cache_hits / unique_total, 6) if unique_total > 0 else 0.0
    out["chunks_loaded"] = chunks_loaded
    out["chunks_per_sec"] = round(chunks_loaded / wall, 3) if wall > 0 else 0.0
    out["remote_chunks_per_sec"] = round(remote_fetches / wall, 3) if wall > 0 else 0.0
    out["remote_mb_per_sec"] = round((remote_bytes / 1e6) / wall, 3) if wall > 0 else 0.0
    out["total_mb_per_sec"] = round(((remote_bytes + disk_bytes) / 1e6) / wall, 3) if wall > 0 else 0.0
    return out


class ChunkedVolume:
    """Lazy ``[z, y, x]`` reader with an LRU chunk cache, parallel prefetch, and content inventory."""

    def __init__(
        self,
        spec: ArraySpec,
        fetch: ChunkFetcher,
        *,
        max_cached_chunks: int = 4096,
        workers: int = DEFAULT_PREFETCH_WORKERS,
    ) -> None:
        if max_cached_chunks < 1 or workers < 1:
            raise ValueError("max_cached_chunks and workers must be >= 1")
        self.spec = spec
        self._fetch = fetch
        self._max = int(max_cached_chunks)
        self._workers = int(workers)
        self._cache: OrderedDict[ChunkIndex, np.ndarray | None] = OrderedDict()
        self._seen: dict[ChunkIndex, tuple[int, str]] = {}
        self._lock = threading.Lock()
        self._chunk_bytes = int(np.prod(spec.chunks))
        self._grid = _spec_grid(spec)
        self._ram_hits = 0
        self._prefetch_ram_hits = 0
        self._prefetch_misses = 0
        self._prefetch_batches = 0
        self._disk_hits = 0
        self._disk_absent = 0
        self._disk_bytes = 0
        self._remote_fetches = 0
        self._remote_absent = 0
        self._remote_bytes = 0
        self._fetch_wall_seconds = 0.0

    def close(self) -> None:
        close_fn = getattr(self._fetch, "close", None)
        if callable(close_fn):
            close_fn()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def box_chunk_indices(self, low: Sequence[int], high: Sequence[int]) -> list[ChunkIndex]:
        """Exact in-bounds chunk coordinates touched by half-open box ``[low, high)``."""
        return _box_chunk_indices(self.spec, low, high)

    def _load(self, index: ChunkIndex) -> np.ndarray | None:
        fetch_with_source = getattr(self._fetch, "fetch_with_source", None)
        if callable(fetch_with_source):
            raw, source = fetch_with_source(index)
        else:
            raw = self._fetch(index)
            source = "remote"
        if raw is None:
            record = (0, ABSENT)
            chunk = None
            nbytes = 0
        else:
            if len(raw) != self._chunk_bytes:
                raise VolumeError(
                    f"chunk {index} holds {len(raw)} bytes, expected {self._chunk_bytes} "
                    "(a raw chunk is always full size)"
                )
            nbytes = len(raw)
            record = (nbytes, hashlib.sha256(raw).hexdigest())
            chunk = np.frombuffer(raw, dtype=np.uint8).reshape(self.spec.chunks)
        with self._lock:
            earlier = self._seen.setdefault(index, record)
            if earlier != record:
                raise VolumeError(f"chunk {index} changed between two reads of the same run")
            if source == "disk":
                self._disk_hits += 1
                if raw is None:
                    self._disk_absent += 1
                else:
                    self._disk_bytes += nbytes
            else:
                self._remote_fetches += 1
                if raw is None:
                    self._remote_absent += 1
                else:
                    self._remote_bytes += nbytes
        return chunk

    def _load_batch(
        self, missing: Sequence[ChunkIndex], *, workers: int | None = None
    ) -> list[np.ndarray | None]:
        if not missing:
            return []
        eff_workers = self._workers if workers is None else int(workers)
        if eff_workers < 1:
            raise ValueError("workers must be >= 1")
        t0 = time.perf_counter()
        if eff_workers == 1 or len(missing) == 1:
            loaded = [self._load(index) for index in missing]
        else:
            with ThreadPoolExecutor(max_workers=min(eff_workers, len(missing))) as pool:
                loaded = list(pool.map(self._load, missing))
        dt = time.perf_counter() - t0
        with self._lock:
            self._fetch_wall_seconds += dt
        return loaded

    def prefetch_chunks(
        self, indices: Sequence[ChunkIndex], *, workers: int | None = None
    ) -> dict[str, int]:
        """Concurrently warm unique in-bounds chunks into RAM (and disk cache when over capacity)."""
        eff_workers = self._workers if workers is None else int(workers)
        if eff_workers < 1:
            raise ValueError("workers must be >= 1")
        g0, g1, g2 = self._grid
        unique: list[ChunkIndex] = []
        seen_local: set[ChunkIndex] = set()
        for index in indices:
            cz, cy, cx = int(index[0]), int(index[1]), int(index[2])
            key = (cz, cy, cx)
            if key in seen_local:
                continue
            if 0 <= cz < g0 and 0 <= cy < g1 and 0 <= cx < g2:
                seen_local.add(key)
                unique.append(key)
        if not unique:
            return {"requested": 0, "ram_hits": 0, "loaded": 0, "disk_warmed": 0}

        disk_warmed = 0
        ram_target = unique
        if len(unique) > self._max:
            overflow = unique[self._max :]
            ram_target = unique[: self._max]
            warm_disk = getattr(self._fetch, "warm_to_disk", None)
            if callable(warm_disk):
                to_warm = [idx for idx in overflow if idx not in self._cache]
                if to_warm:
                    t0 = time.perf_counter()
                    if eff_workers == 1 or len(to_warm) == 1:
                        results = [warm_disk(idx) for idx in to_warm]
                    else:
                        with ThreadPoolExecutor(max_workers=min(eff_workers, len(to_warm))) as pool:
                            results = list(pool.map(warm_disk, to_warm))
                    dt = time.perf_counter() - t0
                    with self._lock:
                        self._fetch_wall_seconds += dt
                        for source, nbytes, is_absent in results:
                            if source == "disk":
                                self._disk_hits += 1
                                if is_absent:
                                    self._disk_absent += 1
                                else:
                                    self._disk_bytes += nbytes
                            else:
                                self._remote_fetches += 1
                                if is_absent:
                                    self._remote_absent += 1
                                else:
                                    self._remote_bytes += nbytes
                    disk_warmed = len(to_warm)

        hits = [index for index in ram_target if index in self._cache]
        missing = [index for index in ram_target if index not in self._cache]
        for index in hits:
            self._cache.move_to_end(index)
        if missing:
            loaded = self._load_batch(missing, workers=eff_workers)
            for index, chunk in zip(missing, loaded):
                self._cache[index] = chunk
                self._cache.move_to_end(index)
        while len(self._cache) > self._max:
            self._cache.popitem(last=False)
        with self._lock:
            self._prefetch_ram_hits += len(hits)
            self._prefetch_misses += len(missing)
            self._prefetch_batches += 1
        return {
            "requested": len(unique),
            "ram_hits": len(hits),
            "loaded": len(missing),
            "disk_warmed": disk_warmed,
        }

    def _ensure(self, indices: Sequence[ChunkIndex]) -> None:
        unique = list(dict.fromkeys(indices))
        if len(unique) > self._max:
            raise VolumeError(
                f"one read needs {len(unique)} chunks but the cache holds {self._max}; "
                "read a smaller box"
            )
        hits = [index for index in unique if index in self._cache]
        missing = [index for index in unique if index not in self._cache]
        for index in hits:
            self._cache.move_to_end(index)
        if missing:
            loaded = self._load_batch(missing, workers=self._workers)
            for index, chunk in zip(missing, loaded):
                self._cache[index] = chunk
        for index in unique:
            self._cache.move_to_end(index)
        while len(self._cache) > self._max:
            self._cache.popitem(last=False)
        if hits:
            with self._lock:
                self._ram_hits += len(hits)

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
        indices = self.box_chunk_indices(low, high)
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

    def stats(self) -> dict[str, Any]:
        """Cumulative cache-hit and chunk-throughput telemetry for this volume."""
        with self._lock:
            raw = {
                "ram_hits": self._ram_hits,
                "prefetch_ram_hits": self._prefetch_ram_hits,
                "prefetch_misses": self._prefetch_misses,
                "prefetch_batches": self._prefetch_batches,
                "disk_hits": self._disk_hits,
                "disk_absent": self._disk_absent,
                "disk_bytes": self._disk_bytes,
                "remote_fetches": self._remote_fetches,
                "remote_absent": self._remote_absent,
                "remote_bytes": self._remote_bytes,
                "fetch_wall_seconds": round(self._fetch_wall_seconds, 6),
            }
        return _derive_io_rates(raw)

    def stats_delta(self, before: dict[str, Any]) -> dict[str, Any]:
        """Per-piece / per-stage telemetry delta against an earlier :meth:`stats` snapshot."""
        now = self.stats()
        keys = (
            "ram_hits",
            "prefetch_ram_hits",
            "prefetch_misses",
            "prefetch_batches",
            "disk_hits",
            "disk_absent",
            "disk_bytes",
            "remote_fetches",
            "remote_absent",
            "remote_bytes",
        )
        raw: dict[str, Any] = {k: max(0, int(now[k]) - int(before.get(k, 0))) for k in keys}
        raw["fetch_wall_seconds"] = round(
            max(0.0, float(now["fetch_wall_seconds"]) - float(before.get("fetch_wall_seconds", 0.0))),
            6,
        )
        return _derive_io_rates(raw)

    def inventory(self) -> list[list[Any]]:
        """``[key, size_bytes, sha256 | "absent"]`` of every chunk read so far, sorted by key."""
        with self._lock:
            items = list(self._seen.items())
        return sorted(
            [f"{cz}/{cy}/{cx}", size, digest] for (cz, cy, cx), (size, digest) in items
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


class _DiskCachedFetcher:
    """Thread-safe atomic on-disk chunk cache with single-flight per-key locking."""

    def __init__(
        self, fetch: ChunkFetcher, cache_dir: Path, *, array_uri: str, zarray_sha256: str
    ) -> None:
        identity = json.dumps([array_uri.rstrip("/"), zarray_sha256], separators=(",", ":")).encode()
        self._fetch = fetch
        self.cache_dir = Path(cache_dir) / hashlib.sha256(identity).hexdigest()
        self._locks_guard = threading.Lock()
        self._key_locks: dict[ChunkIndex, list[Any]] = {}

    def _acquire_key_lock(self, index: ChunkIndex) -> threading.Lock:
        with self._locks_guard:
            entry = self._key_locks.get(index)
            if entry is None:
                entry = [threading.Lock(), 0]
                self._key_locks[index] = entry
            entry[1] += 1
            lock: threading.Lock = entry[0]
        lock.acquire()
        return lock

    def _release_key_lock(self, index: ChunkIndex, lock: threading.Lock) -> None:
        lock.release()
        with self._locks_guard:
            entry = self._key_locks.get(index)
            if entry is not None:
                entry[1] -= 1
                if entry[1] <= 0:
                    del self._key_locks[index]

    def _paths(self, index: ChunkIndex) -> tuple[Path, Path]:
        path = self.cache_dir / str(index[0]) / str(index[1]) / str(index[2])
        marker = path.with_name(path.name + ".absent")
        return path, marker

    def is_cached(self, index: ChunkIndex) -> bool:
        path, marker = self._paths(index)
        return path.is_file() or marker.is_file()

    def _atomic_write_bytes(self, target: Path, data: bytes, *, prefix: str) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        partial: Path | None = None
        try:
            with NamedTemporaryFile(dir=target.parent, prefix=prefix, delete=False) as stream:
                partial = Path(stream.name)
                if data:
                    stream.write(data)
            try:
                partial.replace(target)
            except PermissionError:
                if target.is_file():
                    partial.unlink(missing_ok=True)
                else:
                    raise
        except BaseException:
            if partial is not None:
                partial.unlink(missing_ok=True)
            raise

    def fetch_with_source(self, index: ChunkIndex) -> tuple[bytes | None, str]:
        path, marker = self._paths(index)
        if path.is_file():
            return path.read_bytes(), "disk"
        if marker.is_file():
            return None, "disk"

        lock = self._acquire_key_lock(index)
        try:
            if path.is_file():
                return path.read_bytes(), "disk"
            if marker.is_file():
                return None, "disk"
            raw = self._fetch(index)
            if raw is None:
                self._atomic_write_bytes(marker, b"", prefix=f".{index[2]}.absent.tmp.")
            else:
                self._atomic_write_bytes(path, raw, prefix=f".{index[2]}.tmp.")
            return raw, "remote"
        finally:
            self._release_key_lock(index, lock)

    def warm_to_disk(self, index: ChunkIndex) -> tuple[str, int, bool]:
        """Ensure chunk is cached on disk without retaining its payload in RAM."""
        path, marker = self._paths(index)
        if path.is_file():
            return "disk", path.stat().st_size, False
        if marker.is_file():
            return "disk", 0, True
        raw, source = self.fetch_with_source(index)
        if raw is None:
            return source, 0, True
        return source, len(raw), False

    def __call__(self, index: ChunkIndex) -> bytes | None:
        raw, _ = self.fetch_with_source(index)
        return raw

    def close(self) -> None:
        close_fn = getattr(self._fetch, "close", None)
        if callable(close_fn):
            close_fn()


def disk_cached(
    fetch: ChunkFetcher, cache_dir: Path, *, array_uri: str, zarray_sha256: str
) -> ChunkFetcher:
    """A level's URI and raw metadata digest namespace both present and absent chunk records."""
    return _DiskCachedFetcher(fetch, cache_dir, array_uri=array_uri, zarray_sha256=zarray_sha256)


def _s3_uri_to_https_base(array_uri: str, storage_options: dict[str, Any]) -> str | None:
    """Map an anonymous public AWS ``s3://bucket/prefix`` URI to its direct HTTPS base URL."""
    if not array_uri.startswith("s3://"):
        return None
    if not storage_options.get("anon"):
        return None
    client_kwargs = storage_options.get("client_kwargs") or {}
    if storage_options.get("endpoint_url") or client_kwargs.get("endpoint_url"):
        return None
    if any(storage_options.get(k) for k in ("key", "secret", "token", "profile")):
        return None
    remainder = array_uri.removeprefix("s3://").rstrip("/")
    if not remainder:
        return None
    bucket, sep, prefix = remainder.partition("/")
    if not bucket:
        return None
    region = client_kwargs.get("region_name") or storage_options.get("region_name")
    if "." in bucket:
        host = f"s3.{region}.amazonaws.com" if region else "s3.amazonaws.com"
        base = f"https://{host}/{bucket}"
    else:
        host = f"{bucket}.s3.{region}.amazonaws.com" if region else f"{bucket}.s3.amazonaws.com"
        base = f"https://{host}"
    return f"{base}/{prefix}" if sep and prefix else base


def _parse_retry_after(header_value: str | None) -> float | None:
    if not header_value:
        return None
    try:
        delay = float(header_value.strip())
    except ValueError:
        return None
    if not np.isfinite(delay) or delay < 0:
        return None
    return min(delay, 30.0)


def _http_get_with_retry(
    client: Any,
    url: str,
    *,
    allow_404: bool,
    max_retries: int,
    backoff_base: float,
    sleep: Callable[[float], None],
) -> bytes | None:
    import httpx

    for attempt in range(max_retries + 1):
        try:
            resp = client.get(url)
        except httpx.TransportError as exc:
            if attempt < max_retries:
                delay = min(30.0, backoff_base * (2**attempt) * (0.75 + 0.5 * random.random()))
                sleep(delay)
                continue
            raise VolumeError(
                f"S3 transport error fetching {url} after {max_retries + 1} attempts: {exc}"
            ) from exc

        status = int(resp.status_code)
        if status == 200:
            return bytes(resp.content)
        if status == 404:
            if allow_404:
                return None
            raise VolumeError(f"S3 HTTP 404 fetching {url}")
        if status in RETRYABLE_HTTP_STATUS:
            if attempt < max_retries:
                retry_after = _parse_retry_after(resp.headers.get("retry-after"))
                delay = (
                    retry_after
                    if retry_after is not None
                    else min(30.0, backoff_base * (2**attempt) * (0.75 + 0.5 * random.random()))
                )
                sleep(delay)
                continue
            raise VolumeError(
                f"S3 HTTP {status} fetching {url} after {max_retries + 1} attempts"
            )
        raise VolumeError(f"S3 HTTP {status} fetching {url}")
    raise VolumeError(f"S3 request failed unexpectedly for {url}")  # pragma: no cover


class _HttpS3ChunkFetcher:
    """Thread-safe pooled HTTPS chunk fetcher for anonymous public S3 Zarr arrays."""

    def __init__(
        self,
        base_url: str,
        *,
        max_connections: int = 32,
        max_retries: int = 4,
        backoff_base: float = 0.25,
        timeout_s: float = 30.0,
        client: Any | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        import httpx

        if max_connections < 1:
            raise ValueError("max_connections must be >= 1")
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        self.base_url = base_url.rstrip("/")
        self._max_retries = int(max_retries)
        self._backoff_base = float(backoff_base)
        self._sleep = sleep
        self._owns_client = client is None
        if client is None:
            pool_cap = max(32, int(max_connections))
            self._client = httpx.Client(
                limits=httpx.Limits(
                    max_connections=pool_cap,
                    max_keepalive_connections=pool_cap,
                    keepalive_expiry=60.0,
                ),
                timeout=httpx.Timeout(
                    connect=min(10.0, timeout_s),
                    read=timeout_s,
                    write=min(10.0, timeout_s),
                    pool=max(60.0, timeout_s * 2.0),
                ),
                follow_redirects=True,
                headers={"User-Agent": "vesuvius-lab/ct-sampling"},
            )
        else:
            self._client = client
        self._closed = False

    def fetch_relative(self, rel_path: str, *, allow_404: bool = False) -> bytes | None:
        url = f"{self.base_url}/{rel_path.lstrip('/')}"
        return _http_get_with_retry(
            self._client,
            url,
            allow_404=allow_404,
            max_retries=self._max_retries,
            backoff_base=self._backoff_base,
            sleep=self._sleep,
        )

    def __call__(self, index: ChunkIndex) -> bytes | None:
        return self.fetch_relative(f"{index[0]}/{index[1]}/{index[2]}", allow_404=True)

    def close(self) -> None:
        if self._owns_client and not self._closed:
            self._closed = True
            self._client.close()


def http_s3_chunk_fetcher(
    array_uri: str,
    storage_options: dict[str, Any],
    *,
    max_connections: int = 32,
    max_retries: int = 4,
    backoff_base: float = 0.25,
    timeout_s: float = 30.0,
    client: Any | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> _HttpS3ChunkFetcher:
    """Direct pooled HTTPS fetcher for anonymous public S3 Zarr arrays (thread-safe, no s3fs)."""
    base_url = _s3_uri_to_https_base(array_uri, storage_options)
    if base_url is None:
        raise ValueError(
            f"Direct anonymous HTTPS fetcher requires anon=True standard s3:// URI, got {array_uri!r}"
        )
    return _HttpS3ChunkFetcher(
        base_url,
        max_connections=max_connections,
        max_retries=max_retries,
        backoff_base=backoff_base,
        timeout_s=timeout_s,
        client=client,
        sleep=sleep,
    )


def s3_chunk_fetcher(
    array_uri: str,
    storage_options: dict[str, Any],
    *,
    use_http: bool = True,
    max_connections: int = 32,
    max_retries: int = 4,
    backoff_base: float = 0.25,
) -> ChunkFetcher:
    """Fetch ``<array_uri>/<cz>/<cy>/<cx>`` from S3; a missing key is an absent chunk.

    Uses thread-safe pooled HTTPS via :func:`http_s3_chunk_fetcher` for anonymous public AWS S3
    buckets by default, falling back to ``s3fs`` for authenticated or custom-endpoint configs.
    """
    if use_http and _s3_uri_to_https_base(array_uri, storage_options) is not None:
        return http_s3_chunk_fetcher(
            array_uri,
            storage_options,
            max_connections=max_connections,
            max_retries=max_retries,
            backoff_base=backoff_base,
        )

    import s3fs

    fs = s3fs.S3FileSystem(**storage_options)
    prefix = array_uri.removeprefix("s3://").rstrip("/")

    def fetch(index: ChunkIndex) -> bytes | None:
        key = f"{prefix}/{index[0]}/{index[1]}/{index[2]}"
        for attempt in range(max_retries + 1):
            try:
                return fs.cat_file(key)
            except FileNotFoundError:
                return None
            except (TimeoutError, OSError):
                if attempt < max_retries:
                    time.sleep(min(30.0, backoff_base * (2**attempt)))
                    continue
                raise
        return None  # pragma: no cover

    return fetch


def open_s3_volume(
    array_uri: str,
    storage_options: dict[str, Any],
    *,
    expected: ArraySpec | None = None,
    cache_dir: Path | None = None,
    expected_zarray_sha256: str | None = None,
    prefetch_workers: int | None = None,
    use_http: bool = True,
    **volume_options: Any,
) -> ChunkedVolume:
    """Open one array level, checking its ``.zarray`` against the pre-declared shape."""
    opts = dict(volume_options)
    if prefetch_workers is not None:
        pw = int(prefetch_workers)
        if pw < 1:
            raise ValueError("prefetch_workers must be >= 1")
        if "workers" in opts and int(opts["workers"]) != pw:
            raise ValueError(
                f"Conflicting workers={opts['workers']} and prefetch_workers={pw}"
            )
        opts["workers"] = pw
    effective_workers = int(opts.get("workers", DEFAULT_PREFETCH_WORKERS))
    if effective_workers < 1:
        raise ValueError("workers must be >= 1")

    https_base = _s3_uri_to_https_base(array_uri, storage_options) if use_http else None
    fetch: ChunkFetcher
    if https_base is not None:
        http_fetch = _HttpS3ChunkFetcher(
            https_base,
            max_connections=max(32, effective_workers * 2),
        )
        try:
            metadata = http_fetch.fetch_relative(".zarray", allow_404=False)
            assert metadata is not None
        except BaseException:
            http_fetch.close()
            raise
        fetch = http_fetch
    else:
        import s3fs

        fs = s3fs.S3FileSystem(**storage_options)
        metadata = fs.cat_file(array_uri.removeprefix("s3://").rstrip("/") + "/.zarray")
        fetch = s3_chunk_fetcher(array_uri, storage_options, use_http=False)

    digest = hashlib.sha256(metadata).hexdigest()
    if expected_zarray_sha256 is not None and digest != expected_zarray_sha256:
        close_fn = getattr(fetch, "close", None)
        if callable(close_fn):
            close_fn()
        raise VolumeError(f"{array_uri}: .zarray SHA-256 {digest} differs from the freeze")
    spec = parse_zarray(metadata)
    if expected is not None and spec != expected:
        close_fn = getattr(fetch, "close", None)
        if callable(close_fn):
            close_fn()
        raise VolumeError(f"{array_uri}: array is {spec}, the pre-declared layout is {expected}")
    if cache_dir is not None:
        fetch = disk_cached(fetch, cache_dir, array_uri=array_uri, zarray_sha256=digest)
    return ChunkedVolume(spec, fetch, **opts)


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


def _plan_surface_blocks(
    spec: ArraySpec,
    points: np.ndarray,
    normals: np.ndarray,
    valid: np.ndarray,
    steps: np.ndarray,
    tile: int,
) -> list[tuple[int, int, int, int, list[ChunkIndex]]]:
    """Partition a surface into voxel-budgeted leaf blocks and their exact required CT chunks."""
    height, width = valid.shape
    extremes = np.array([steps.min(), steps.max()], dtype=np.float64)
    blocks: list[tuple[int, int, int, int, list[ChunkIndex]]] = []

    def plan_block(y0: int, y1: int, x0: int, x1: int) -> None:
        window = (slice(y0, y1), slice(x0, x1))
        keep = valid[window]
        if not keep.any():
            return
        origin = points[(slice(None), *window)][:, keep].astype(np.float64)
        direction = normals[(slice(None), *window)][:, keep].astype(np.float64)
        # A sample position is linear in its offset, so the two extreme offsets bound the box.
        ends = origin[:, None, :] + extremes[None, :, None] * direction[:, None, :]
        if not np.isfinite(ends).all():
            raise ValueError("sample coordinates must be finite")
        ends_min = np.floor(ends.min(axis=(1, 2)))
        ends_max = np.floor(ends.max(axis=(1, 2)))
        extent = ends_max - ends_min + 2
        if float(np.prod(extent)) > BLOCK_VOXEL_BUDGET and (y1 - y0 > 1 or x1 - x0 > 1):
            if y1 - y0 >= x1 - x0:
                middle = (y0 + y1) // 2
                plan_block(y0, middle, x0, x1)
                plan_block(middle, y1, x0, x1)
            else:
                middle = (x0 + x1) // 2
                plan_block(y0, y1, x0, middle)
                plan_block(y0, y1, middle, x1)
            return
        # points/normals are (x, y, z); ChunkedVolume indices are (z, y, x).
        low_zyx = [int(ends_min[2]), int(ends_min[1]), int(ends_min[0])]
        high_zyx = [int(ends_max[2]) + 2, int(ends_max[1]) + 2, int(ends_max[0]) + 2]
        chunks = _box_chunk_indices(spec, low_zyx, high_zyx)
        blocks.append((y0, y1, x0, x1, chunks))

    for y0 in range(0, height, tile):
        for x0 in range(0, width, tile):
            plan_block(y0, min(y0 + tile, height), x0, min(x0 + tile, width))
    return blocks


def required_chunks_for_surface(
    spec: ArraySpec,
    points: np.ndarray,
    normals: np.ndarray,
    valid: np.ndarray,
    offsets: Sequence[float],
    *,
    tile: int = 256,
) -> list[ChunkIndex]:
    """Return all unique in-bounds ``(cz, cy, cx)`` chunks required to sample a surface slab."""
    if points.shape != normals.shape or points.shape[0] != 3 or points.shape[1:] != valid.shape:
        raise ValueError(
            f"expected points/normals [3, h, w] and valid [h, w], got {points.shape}, "
            f"{normals.shape}, {valid.shape}"
        )
    steps = np.asarray(list(offsets), dtype=np.float64)
    if steps.ndim != 1 or steps.size == 0 or not np.isfinite(steps).all():
        raise ValueError("offsets must be a non-empty list of finite numbers")
    blocks = _plan_surface_blocks(spec, points, normals, valid, steps, tile)
    unique: dict[ChunkIndex, None] = {}
    for _, _, _, _, chunks in blocks:
        for index in chunks:
            unique[index] = None
    return list(unique)


def sample_layers(
    volume: ChunkedVolume,
    points: np.ndarray,
    normals: np.ndarray,
    valid: np.ndarray,
    offsets: Sequence[float],
    *,
    tile: int = 256,
    with_support: bool = False,
    prefetch_workers: int | None = None,
):
    """``[L, h, w]`` uint8 stack: layer ``l`` is the CT at ``points + offsets[l] * normals``.

    Values are rounded to nearest, as HerculeX's sampler does. Invalid pixels stay 0. The
    surface is processed in ``tile``-pixel squares, and a square whose samples span more than
    ``BLOCK_VOXEL_BUDGET`` voxels of CT is halved until it does not: neighbouring pixels may be
    a voxel apart (a render) or many voxels apart (a coarse lattice of profiles), and the read
    box has to stay small either way.

    Before sampling each cache-bounded wave of blocks, all unique required CT chunks for the wave
    are prefetched concurrently using ``prefetch_workers`` (defaults to ``volume._workers``).
    Output arrays and support masks are bit-identical regardless of ``prefetch_workers``.
    """
    if points.shape != normals.shape or points.shape[0] != 3 or points.shape[1:] != valid.shape:
        raise ValueError(
            f"expected points/normals [3, h, w] and valid [h, w], got {points.shape}, "
            f"{normals.shape}, {valid.shape}"
        )
    steps = np.asarray(list(offsets), dtype=np.float64)
    if steps.ndim != 1 or steps.size == 0 or not np.isfinite(steps).all():
        raise ValueError("offsets must be a non-empty list of finite numbers")
    if prefetch_workers is not None and int(prefetch_workers) < 1:
        raise ValueError("prefetch_workers must be >= 1")

    height, width = valid.shape
    stack = np.zeros((steps.size, height, width), dtype=np.uint8)
    measured = np.zeros(stack.shape, dtype=bool) if with_support else None
    blocks = _plan_surface_blocks(volume.spec, points, normals, valid, steps, tile)
    if not blocks:
        return (stack, measured) if with_support else stack

    # Group leaf blocks into cache-bounded waves so every wave's unique chunk union fits in RAM.
    waves: list[tuple[list[ChunkIndex], list[tuple[int, int, int, int]]]] = []
    cur_chunks: dict[ChunkIndex, None] = {}
    cur_blocks: list[tuple[int, int, int, int]] = []
    max_chunks = volume._max
    for y0, y1, x0, x1, b_chunks in blocks:
        if len(b_chunks) > max_chunks:
            if cur_blocks:
                waves.append((list(cur_chunks), cur_blocks))
                cur_chunks, cur_blocks = {}, []
            waves.append(([], [(y0, y1, x0, x1)]))
            continue
        new_count = sum(1 for c in b_chunks if c not in cur_chunks)
        if cur_blocks and len(cur_chunks) + new_count > max_chunks:
            waves.append((list(cur_chunks), cur_blocks))
            cur_chunks, cur_blocks = {}, []
        for c in b_chunks:
            cur_chunks[c] = None
        cur_blocks.append((y0, y1, x0, x1))
    if cur_blocks:
        waves.append((list(cur_chunks), cur_blocks))

    for wave_chunks, wave_blocks in waves:
        if wave_chunks:
            volume.prefetch_chunks(wave_chunks, workers=prefetch_workers)
        for y0, y1, x0, x1 in wave_blocks:
            window = (slice(y0, y1), slice(x0, x1))
            keep = valid[window]
            origin = points[(slice(None), *window)][:, keep].astype(np.float64)
            direction = normals[(slice(None), *window)][:, keep].astype(np.float64)
            position = origin[:, None, :] + steps[None, :, None] * direction[:, None, :]
            values = sample_trilinear(volume, *position, with_support=with_support)
            if with_support:
                values, support = values
                assert measured is not None
                measured[(slice(None), *window)][:, keep] = support
            sampled = np.zeros((steps.size, *keep.shape), dtype=np.uint8)
            sampled[:, keep] = np.clip(np.rint(values), 0, 255).astype(np.uint8)
            stack[(slice(None), *window)] = sampled

    return (stack, measured) if with_support else stack
