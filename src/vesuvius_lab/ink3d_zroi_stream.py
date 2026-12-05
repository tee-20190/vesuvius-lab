"""Streaming whole-volume and z-ROI ink inference for `PairedFaceStudent3D` over chunked CT volumes.

`stream_predict_zroi` uses the tile plan, the per-crop forward pass and the strict single-crop Voronoi
ownership of `ink3d_paired_face.predict_z_roi_paired_face` (the same functions), but it reads each
`<= 256^3` crop from a chunked volume when it needs it and hands each tile's owned block to a writer, so a
whole scroll never has to fit in memory. On a ROI it gives exactly what `predict_z_roi_paired_face` gives on
that ROI read into memory (tested bit for bit).

Volumes (`open_volume`): a local path, an `http(s)://` URL or an anonymous `s3://` URI of
- a Zarr v2 array: raw, or any numcodecs compressor and filters (`vc-delta3d` when that package is installed);
- a Zarr v3 array, plain or `sharding_indexed`: inner chunks are fetched by byte range after the shard index,
  whose CRC32C is checked; codecs `bytes`, `gzip`, `zstd`, `blosc`, `crc32c`, and `vc-delta3d` (the
  organizers' `.vcd3d.zarr` volumes) when the `vc-delta3d` package is installed;
- an OME-Zarr group, whose first multiscales dataset (its full-resolution level; else `0`) is read, and
  whose multiscales axes must be `[z, y, x]`; an array opened by its own path is looked up in the group above it.
The voxel pitch a volume states (an OME scale in length units, else the `-<pitch>um` of its `.zarr` store name
scaled by the level's OME scale) comes from `volume_pitch_from_metadata`; anisotropic scales are refused.
Only `uint8` volumes are read, and the CT is the only input: no mesh, no transform.

`OmeZarrU8Writer` writes a chunked `uint8` OME-Zarr v2 of the input array's full shape, so output voxel
`[z, y, x]` is CT voxel `[z, y, x]` (with the input level's OME axes and transforms when it has them); voxels
outside the ROI, and air tiles, stay 0.

Air skipping: a tile whose whole crop has `max <= air_max_u8` gets no forward pass; its owned block stays 0.
Strict single-crop tiling streams in constant memory. Overlap blending (`strict_single_crop=False`) sums
overlapping tiles in memory over the ROI and refuses a ROI larger than `max_blend_bytes`.

NumPy only at import; torch loads with the first forward pass.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from collections import OrderedDict, defaultdict
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Self

import numpy as np

from vesuvius_lab import ink3d_firewall as fw
from vesuvius_lab import ink3d_paired_face as pf

# v2: the scroll is only described (it may be unknown), the receipt says whether the run is a submitted
# configuration (WEIGHTS.json), and a caller's volume policy is recorded apart (`volume_policy`)
ZROI_RECEIPT_SCHEMA = "vesuvius_zroi_run_receipt/v2"
ZROI_RECEIPT_NAME = "ZROI_RUN_RECEIPT.json"
ZROI_OUTPUT_NAME = "zroi_pred.zarr"
DEFAULT_AIR_MAX_U8 = 16
QUANTIZATION_RULE = "u8 = clip(rint(p * 255), 0, 255); non-finite p -> 0"
EMPTY_SHARD_ENTRY = 0xFFFFFFFFFFFFFFFF
RETRYABLE_HTTP_STATUS = frozenset({408, 429, 500, 502, 503, 504})
# A server that ignores a Range header answers with the whole object; accept that only for small objects.
MAX_IGNORED_RANGE_BYTES = 64 << 20
MAX_WHOLE_OBJECT_BYTES = 1 << 30  # metadata and plain chunks; a bigger body is refused while it streams
MAX_OBJECT_BYTES = 1 << 50  # sizes above this (1 PiB) in a Content-Range are refused as impossible
AIR_SKIP_PARITY_NOTE = (
    "an air tile (whole crop max <= air_max_u8) gets no forward pass and its owned block stays 0, so the output "
    "equals predict_z_roi_paired_face on the same ROI exactly only with air skipping off (air_max_u8 None, "
    "--air-max-u8 -1); with it on, air tiles hold 0 instead of the model's (near-zero) output"
)
_CONTENT_RANGE = re.compile(r"^\s*bytes\s+(\d+)-(\d+)/(\d+|\*)\s*$", re.IGNORECASE)


class VolumeFormatError(RuntimeError):
    """The volume's layout or codecs are not ones this reader supports, or its bytes are inconsistent."""


class VolumeReadError(RuntimeError):
    """A volume read failed (network, missing range, short read)."""


class _RetryableRead(Exception):
    """A response whose body did not match its own headers (a truncated transfer): worth one more try."""


# ---------------------------------------------------------------------------------------------------------
# CRC32C (Castagnoli), for Zarr v3 shard indexes
# ---------------------------------------------------------------------------------------------------------

_CRC32C_TABLE: list[int] | None = None


def crc32c(data: bytes | bytearray | memoryview) -> int:
    """CRC-32C of `data` (pure Python; a 64 KiB shard index takes about 10 ms)."""
    global _CRC32C_TABLE
    if _CRC32C_TABLE is None:
        table = []
        for i in range(256):
            c = i
            for _ in range(8):
                c = (c >> 1) ^ 0x82F63B78 if c & 1 else c >> 1
            table.append(c)
        _CRC32C_TABLE = table
    table = _CRC32C_TABLE
    crc = 0xFFFFFFFF
    for byte in bytes(data):
        crc = table[(crc ^ byte) & 0xFF] ^ (crc >> 8)
    return crc ^ 0xFFFFFFFF


# ---------------------------------------------------------------------------------------------------------
# Locations and byte stores
# ---------------------------------------------------------------------------------------------------------

_S3_VHOST = re.compile(r"^https?://([a-z0-9][a-z0-9.-]*?)\.s3(?:[.-][a-z0-9-]+)?\.amazonaws\.com/?(.*)$")
_S3_PATH = re.compile(r"^https?://s3(?:[.-][a-z0-9-]+)?\.amazonaws\.com/([^/]+)/?(.*)$")


def s3_to_https(location: str) -> str:
    """`s3://bucket/key` as its anonymous public HTTPS URL (other locations unchanged)."""
    if not location.startswith("s3://"):
        return location
    bucket, _, key = location.removeprefix("s3://").partition("/")
    if not bucket:
        raise ValueError(f"no bucket in {location!r}")
    base = f"https://s3.amazonaws.com/{bucket}" if "." in bucket else f"https://{bucket}.s3.amazonaws.com"
    return f"{base}/{key}".rstrip("/") if key else base


def canonical_location(location: str) -> str:
    """A comparable form of a volume location: `s3://bucket/key` for any S3 spelling, metadata names dropped."""
    loc = str(location).strip().replace("\\", "/")
    for suffix in ("/.zarray", "/zarr.json", "/.zattrs", "/.zgroup"):
        loc = loc.removesuffix(suffix)
    loc = loc.rstrip("/")
    low = loc.lower()
    m = _S3_VHOST.match(low) or _S3_PATH.match(low)
    if m:
        # keep the key's case: only scheme and host are case-insensitive
        host_len = len(low) - len(m.group(2))
        return f"s3://{m.group(1)}/{loc[host_len:]}".rstrip("/")
    if low.startswith("s3://"):
        bucket, _, key = loc[5:].partition("/")
        return f"s3://{bucket.lower()}/{key}".rstrip("/")
    return loc


class _LocalStore:
    """Read-only access to the files under one local directory."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.requests = 0
        self.bytes_read = 0
        self._lock = threading.Lock()

    def describe(self) -> str:
        return str(self.root)

    def _path(self, key: str) -> Path:
        return self.root.joinpath(*[p for p in key.split("/") if p])

    def _count(self, n: int) -> None:
        with self._lock:
            self.requests += 1
            self.bytes_read += n

    def get(self, key: str, *, probe: bool = False) -> bytes | None:
        p = self._path(key)
        if not p.is_file():
            return None
        data = p.read_bytes()
        self._count(len(data))
        return data

    def get_range(self, key: str, start: int, length: int) -> bytes | None:
        p = self._path(key)
        if not p.is_file():
            return None
        with p.open("rb") as fh:
            fh.seek(int(start))
            data = fh.read(int(length))
        if len(data) != int(length):
            raise VolumeReadError(f"{p}: asked for {length} bytes at {start}, got {len(data)}")
        self._count(len(data))
        return data

    def get_suffix(self, key: str, length: int) -> bytes | None:
        p = self._path(key)
        if not p.is_file():
            return None
        size = p.stat().st_size
        if int(length) > size:
            raise VolumeReadError(f"{p}: asked for the last {length} bytes of a {size}-byte file")
        return self.get_range(key, size - int(length), int(length))

    def read_shard_index(self, key: str, length: int, *, at_end: bool) -> tuple[bytes, int] | None:
        """The `length` index bytes at the end (or start) of a shard file, and the file's size in bytes."""
        p = self._path(key)
        if not p.is_file():
            return None
        size = int(p.stat().st_size)
        data = self.get_suffix(key, length) if at_end else self.get_range(key, 0, length)
        return None if data is None else (data, size)

    def close(self) -> None:
        pass


class _HttpStore:
    """Thread-safe pooled HTTPS reads under one base URL, with Range requests and paced retries."""

    def __init__(
        self,
        base_url: str,
        *,
        max_connections: int = 32,
        max_retries: int = 5,
        backoff_base: float = 0.5,
        timeout_s: float = 60.0,
        client: Any | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        import httpx

        self.base_url = base_url.rstrip("/")
        self._max_retries = int(max_retries)
        self._backoff = float(backoff_base)
        self._sleep = sleep
        self._owns_client = client is None
        self._client = client or httpx.Client(
            limits=httpx.Limits(max_connections=max_connections, max_keepalive_connections=max_connections),
            timeout=httpx.Timeout(timeout_s, connect=min(15.0, timeout_s)),
            follow_redirects=True,
            headers={"User-Agent": "vesuvius-lab/zroi-stream"},
        )
        self.requests = 0
        self.bytes_read = 0
        self._lock = threading.Lock()

    def describe(self) -> str:
        return self.base_url

    def _fetch(
        self,
        key: str,
        *,
        probe: bool = False,
        start: int | None = None,
        length: int | None = None,
        suffix: int | None = None,
    ) -> tuple[bytes, int | None] | None:
        """GET a whole object, bytes `[start, start + length)` of it, or its last `suffix` bytes.

        Returns the bytes and the object's total size (None when the server does not say), or None when the
        object does not exist. The status, the content coding (identity only) and the `Content-Range` are checked
        before any body byte is read, and the body is read raw with a hard size bound: a 206 must carry exactly the
        range asked for, a 206 to a request without a Range is refused, and a 200 to a range request (a server that
        ignored the header) is accepted only up to `MAX_IGNORED_RANGE_BYTES`. Transport errors, retryable HTTP
        statuses and bodies shorter than their headers are retried with paced backoff.
        """
        import httpx

        url = f"{self.base_url}/{key.lstrip('/')}"
        headers = {"Accept-Encoding": "identity"}
        if start is not None:
            if int(start) < 0 or length is None or int(length) <= 0:
                raise ValueError(f"bad byte range start={start} length={length}")
            headers["Range"] = f"bytes={int(start)}-{int(start) + int(length) - 1}"
        elif suffix is not None:
            if int(suffix) <= 0:
                raise ValueError(f"bad suffix length {suffix}")
            headers["Range"] = f"bytes=-{int(suffix)}"
        problem = "no attempt made"
        for attempt in range(self._max_retries + 1):
            if attempt:
                self._sleep(min(30.0, self._backoff * (2 ** (attempt - 1))))
            try:
                with self._client.stream("GET", url, headers=headers) as resp:
                    status = int(resp.status_code)
                    if status == 404 or (probe and status in (400, 401, 403)):
                        return None
                    if status in RETRYABLE_HTTP_STATUS:
                        problem = f"HTTP {status}"
                        continue
                    limit, expect, total = self._plan_body(url, status, resp.headers, start, length, suffix)
                    body = self._read_bounded(url, resp, limit)
            except httpx.TransportError as exc:
                problem = f"{type(exc).__name__}: {exc}"
                continue
            if expect is not None and len(body) != expect:
                problem = f"GET {url}: the headers promised {expect} bytes but {len(body)} arrived"
                continue
            with self._lock:
                self.requests += 1
                self.bytes_read += len(body)
            if status == 206 or (start is None and suffix is None):
                return body, (total if status == 206 else len(body))
            return self._cut_whole_object(url, body, start=start, length=length, suffix=suffix)
        raise VolumeReadError(f"GET {url} failed after {self._max_retries + 1} attempts: {problem}")

    @staticmethod
    def _plan_body(
        url: str,
        status: int,
        headers: Any,
        start: int | None,
        length: int | None,
        suffix: int | None,
    ) -> tuple[int, int | None, int | None]:
        """Check a response's head before its body is read: the byte bound, the exact length the body must have
        (from Content-Range, or Content-Length on a 200; None when neither says) and the object's total size (None
        when unknown or not a 206)."""
        ranged = start is not None or suffix is not None
        if status not in (200, 206):
            raise VolumeReadError(f"GET {url} returned HTTP {status}")
        if status == 206 and not ranged:
            raise VolumeReadError(f"GET {url} answered a whole-object request with a partial response (206)")
        coding = str(headers.get("content-encoding") or "identity").strip().lower()
        if coding not in ("identity", ""):
            raise VolumeReadError(f"GET {url} sent Content-Encoding {coding!r}; only identity was asked for")
        if status == 200:
            clen = str(headers.get("content-length") or "").strip()
            if not ranged:
                if clen.isdigit() and int(clen) > MAX_WHOLE_OBJECT_BYTES:
                    raise VolumeReadError(f"GET {url}: a {clen}-byte object is over the {MAX_WHOLE_OBJECT_BYTES} limit")
                return MAX_WHOLE_OBJECT_BYTES, (int(clen) if clen.isdigit() else None), None
            if not clen.isdigit() or int(clen) > MAX_IGNORED_RANGE_BYTES:
                raise VolumeReadError(
                    f"GET {url} ignored the Range header and answered with the whole object "
                    f"({clen or 'unknown'} bytes; limit {MAX_IGNORED_RANGE_BYTES}): refusing to download it"
                )
            return MAX_IGNORED_RANGE_BYTES, int(clen), None
        m = _CONTENT_RANGE.match(str(headers.get("content-range") or ""))
        if m is None:
            raise VolumeReadError(f"GET {url}: HTTP 206 without a single-range Content-Range ({headers.get('content-range')!r})")
        first, last = int(m.group(1)), int(m.group(2))
        total = None if m.group(3) == "*" else int(m.group(3))
        if first > last or (total is not None and not last < total <= MAX_OBJECT_BYTES):
            raise VolumeReadError(f"GET {url}: impossible Content-Range {m.group(0).strip()!r}")
        if suffix is not None:
            if total is None:
                raise VolumeReadError(f"GET {url}: the server did not report the object's size for a suffix range")
            if total < int(suffix):
                raise VolumeReadError(f"GET {url}: the object has {total} bytes, fewer than the last {suffix} asked for")
            want = (total - int(suffix), total - 1)
        else:
            assert start is not None and length is not None
            want = (int(start), int(start) + int(length) - 1)
        if (first, last) != want:
            raise VolumeReadError(f"GET {url}: asked for bytes {want[0]}-{want[1]}, the server sent {first}-{last}")
        return last - first + 1, last - first + 1, total

    @staticmethod
    def _read_bounded(url: str, resp: Any, limit: int) -> bytes:
        """The raw (undecoded) body, refused as soon as it grows past `limit` bytes."""
        import httpx

        buf = bytearray()
        try:
            for piece in resp.iter_raw():
                buf += piece
                if len(buf) > limit:
                    raise VolumeReadError(f"GET {url}: the body grew past the {limit} bytes it may have")
        except httpx.StreamConsumed:
            # a response built in memory with its body already loaded (httpx.MockTransport): nothing streams
            buf = bytearray(resp.content)
            if len(buf) > limit:
                raise VolumeReadError(f"GET {url}: the body grew past the {limit} bytes it may have") from None
        return bytes(buf)

    @staticmethod
    def _cut_whole_object(
        url: str, body: bytes, *, start: int | None, length: int | None, suffix: int | None
    ) -> tuple[bytes, int]:
        """The range asked for, cut out of a (small) whole object a server sent instead."""
        n = len(body)
        if suffix is not None:
            if n < int(suffix):
                raise VolumeReadError(f"GET {url}: the object has {n} bytes, fewer than the last {suffix} asked for")
            return body[n - int(suffix) :], n
        assert start is not None and length is not None
        if int(start) + int(length) > n:
            raise VolumeReadError(f"GET {url}: bytes {start}..{int(start) + int(length)} lie beyond its {n} bytes")
        return body[int(start) : int(start) + int(length)], n

    def get(self, key: str, *, probe: bool = False) -> bytes | None:
        got = self._fetch(key, probe=probe)
        return None if got is None else got[0]

    def get_range(self, key: str, start: int, length: int) -> bytes | None:
        got = self._fetch(key, start=int(start), length=int(length))
        return None if got is None else got[0]

    def get_suffix(self, key: str, length: int) -> bytes | None:
        got = self._fetch(key, suffix=int(length))
        return None if got is None else got[0]

    def read_shard_index(self, key: str, length: int, *, at_end: bool) -> tuple[bytes, int | None] | None:
        """The `length` index bytes at the end (or start) of a shard, and the shard's size (from Content-Range)."""
        if at_end:
            return self._fetch(key, suffix=int(length))
        return self._fetch(key, start=0, length=int(length))

    def close(self) -> None:
        if self._owns_client:
            self._client.close()


def _open_store(location: str, *, max_connections: int) -> _LocalStore | _HttpStore:
    loc = str(location).strip()
    if loc.startswith("s3://"):
        return _HttpStore(s3_to_https(loc), max_connections=max_connections)
    if loc.startswith(("http://", "https://")):
        return _HttpStore(loc, max_connections=max_connections)
    if loc.startswith("file://"):
        loc = loc.removeprefix("file://")
    return _LocalStore(Path(loc))


# ---------------------------------------------------------------------------------------------------------
# Codecs
# ---------------------------------------------------------------------------------------------------------

_VC_DELTA3D_STATE: dict[str, Any] = {}


def vc_delta3d_available() -> bool:
    """Whether the `vc-delta3d` package imports (it registers its numcodecs codec on import)."""
    if "ok" not in _VC_DELTA3D_STATE:
        try:
            import vc_delta3d

            _VC_DELTA3D_STATE["ok"] = True
            _VC_DELTA3D_STATE["version"] = str(getattr(vc_delta3d, "__version__", "unknown"))
        except ImportError:
            _VC_DELTA3D_STATE["ok"] = False
    return bool(_VC_DELTA3D_STATE["ok"])


def _as_bytes(buf: Any) -> bytes:
    if isinstance(buf, bytes):
        return buf
    if isinstance(buf, np.ndarray):
        return np.ascontiguousarray(buf).view(np.uint8).tobytes()
    return bytes(memoryview(buf))


def _numcodecs_decoder(config: dict[str, Any]) -> Callable[[bytes], bytes]:
    import numcodecs

    cfg = dict(config)
    if str(cfg.get("id")) == "vc-delta3d" and not vc_delta3d_available():
        raise VolumeFormatError("this volume uses the vc-delta3d codec: pip install vc-delta3d to read it")
    try:
        codec = numcodecs.get_codec(cfg)
    except (ValueError, KeyError) as exc:
        raise VolumeFormatError(f"numcodecs cannot build codec {cfg!r}: {exc}") from exc
    return lambda b: _as_bytes(codec.decode(b))


def _crc32c_strip(data: bytes) -> bytes:
    if len(data) < 4:
        raise VolumeFormatError("crc32c-coded chunk is shorter than its checksum")
    body, tail = data[:-4], data[-4:]
    if crc32c(body) != int.from_bytes(tail, "little"):
        raise VolumeFormatError("crc32c mismatch in a Zarr v3 chunk")
    return body


def _v3_bytes_decoder(spec: dict[str, Any]) -> tuple[str, Callable[[bytes], bytes]]:
    """Decoder of one Zarr v3 bytes-to-bytes codec, by name."""
    name = str(spec.get("name"))
    cfg = dict(spec.get("configuration") or {})
    if name == "gzip":
        import numcodecs

        codec = numcodecs.GZip()
        return name, lambda b: _as_bytes(codec.decode(b))
    if name == "zstd":
        import numcodecs

        codec = numcodecs.Zstd()
        return name, lambda b: _as_bytes(codec.decode(b))
    if name == "blosc":
        import numcodecs

        codec = numcodecs.Blosc()
        return name, lambda b: _as_bytes(codec.decode(b))
    if name == "crc32c":
        return name, _crc32c_strip
    if name == "vc-delta3d":
        if not vc_delta3d_available():
            # Opening (metadata, shard indexes, tile plans) works without the package; decoding a chunk does not.
            def missing(_b: bytes) -> bytes:
                raise VolumeFormatError(
                    "this volume uses the vc-delta3d codec (an organizers' .vcd3d.zarr volume): pip install "
                    "vc-delta3d to read it, or read the same scan's OME-Zarr v2 volume"
                )

            return "vc-delta3d(package missing)", missing
        from vc_delta3d import Delta3D

        codec = Delta3D()
        return name, lambda b: _as_bytes(codec.decode(b))
    if name.startswith("numcodecs."):
        return name, _numcodecs_decoder({"id": name.split(".", 1)[1], **cfg})
    raise VolumeFormatError(f"unsupported Zarr v3 codec {name!r}")


def _split_v3_codecs(codecs: Sequence[dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The array-to-bytes codec of a v3 chain and the bytes-to-bytes codecs after it (identity transposes only)."""
    a2b: dict[str, Any] | None = None
    b2b: list[dict[str, Any]] = []
    for spec in codecs:
        name = str(spec.get("name"))
        if a2b is None:
            if name == "transpose":
                order = list((spec.get("configuration") or {}).get("order") or [])
                if order not in ([0, 1, 2], "C"):
                    raise VolumeFormatError(f"transpose codec with order {order!r} is not supported")
                continue
            if name in ("bytes", "sharding_indexed"):
                a2b = spec
                continue
            raise VolumeFormatError(f"codec {name!r} found before the array-to-bytes codec")
        if name in ("bytes", "sharding_indexed", "transpose"):
            raise VolumeFormatError(f"codec {name!r} found after the array-to-bytes codec")
        b2b.append(spec)
    if a2b is None:
        raise VolumeFormatError("Zarr v3 codec chain has no array-to-bytes codec")
    return a2b, b2b


def _decode_chain(data: bytes, decoders: Sequence[Callable[[bytes], bytes]]) -> bytes:
    for dec in reversed(decoders):
        data = dec(data)
    return data


# ---------------------------------------------------------------------------------------------------------
# Chunked volume reader
# ---------------------------------------------------------------------------------------------------------


class ZarrVolume:
    """Lazy `[z, y, x]` uint8 reader over one Zarr v2 / v3 array, with an LRU cache of decoded chunks."""

    def __init__(
        self,
        store: _LocalStore | _HttpStore,
        *,
        location: str,
        array_path: str,
        metadata_key: str,
        metadata: bytes,
        cache_bytes: int = 2 << 30,
        workers: int = 16,
        coalesce_gap_bytes: int = 1 << 18,
        max_request_bytes: int = 32 << 20,
    ) -> None:
        self._store = store
        self.location = str(location)
        self.array_path = str(array_path).strip("/")
        self.metadata_key = metadata_key
        self.metadata_sha256 = hashlib.sha256(metadata).hexdigest()
        meta = json.loads(metadata)
        fmt = meta.get("zarr_format")
        self.sharded = False
        self.shard_shape: tuple[int, int, int] | None = None
        self._per_shard: tuple[int, int, int] = (1, 1, 1)
        self._index_crc = False
        self._index_at_end = True
        self._decoders: list[Callable[[bytes], bytes]] = []
        if fmt == 2:
            self._init_v2(meta)
        elif fmt == 3:
            self._init_v3(meta)
        else:
            raise VolumeFormatError(f"{metadata_key}: zarr_format {fmt!r} is neither 2 nor 3")
        self.zarr_format = int(fmt)
        self._chunk_voxels = int(np.prod(self.chunks, dtype=np.int64))
        self._max_cached = max(8, int(cache_bytes) // max(1, self._chunk_voxels))
        self._cache: OrderedDict[tuple[int, int, int], np.ndarray | None] = OrderedDict()
        self._index_cache: OrderedDict[tuple[int, int, int], np.ndarray | None] = OrderedDict()
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=max(1, int(workers)))
        self._gap = int(coalesce_gap_bytes)
        self._max_request = int(max_request_bytes)
        self._counts = {
            "chunks_decoded": 0,
            "chunks_absent": 0,
            "cache_hits": 0,
            "shard_indexes_read": 0,
            "shards_absent": 0,
        }
        self._fetch_s = 0.0
        # set by open_volume when the array is a level of an (OME-)Zarr group
        self.level: str | None = None
        self.multiscales: dict[str, Any] | None = None

    # -- metadata ---------------------------------------------------------------------------------------
    def _key(self, rel: str) -> str:
        return f"{self.array_path}/{rel}" if self.array_path else rel

    def _init_v2(self, meta: dict[str, Any]) -> None:
        if np.dtype(meta.get("dtype")) != np.uint8:
            raise VolumeFormatError(f"dtype {meta.get('dtype')!r} is not uint8")
        self.shape = self._shape3(meta.get("shape"), "shape")
        self.chunks = self._shape3(meta.get("chunks"), "chunks")
        if meta.get("order", "C") != "C":
            raise VolumeFormatError(f"order {meta.get('order')!r} is not C")
        self.fill_value = self._fill(meta.get("fill_value"))
        sep = meta.get("dimension_separator") or "."
        self._chunk_key = lambda idx: self._key(sep.join(str(int(i)) for i in idx))
        comp = meta.get("compressor")
        filters = list(meta.get("filters") or [])
        # decode order: compressor first, then filters last-to-first (`_decode_chain` reverses the list)
        self._decoders = [_numcodecs_decoder(f) for f in filters]
        if comp is not None:
            self._decoders.append(_numcodecs_decoder(comp))
        self.codec_chain = [f"filter:{f.get('id')}" for f in filters] + [
            f"compressor:{comp.get('id')}" if comp else "compressor:none"
        ]

    def _init_v3(self, meta: dict[str, Any]) -> None:
        if meta.get("node_type") != "array":
            raise VolumeFormatError(f"zarr.json node_type {meta.get('node_type')!r} is not an array")
        if meta.get("data_type") != "uint8":
            raise VolumeFormatError(f"data_type {meta.get('data_type')!r} is not uint8")
        self.shape = self._shape3(meta.get("shape"), "shape")
        grid = meta.get("chunk_grid") or {}
        if grid.get("name") != "regular":
            raise VolumeFormatError(f"chunk_grid {grid.get('name')!r} is not regular")
        outer = self._shape3((grid.get("configuration") or {}).get("chunk_shape"), "chunk_shape")
        cke = meta.get("chunk_key_encoding") or {"name": "default"}
        enc = cke.get("name")
        sep = (cke.get("configuration") or {}).get("separator", "/" if enc == "default" else ".")
        if enc == "default":
            self._chunk_key = lambda idx: self._key("c" + sep + sep.join(str(int(i)) for i in idx))
        elif enc == "v2":
            self._chunk_key = lambda idx: self._key(sep.join(str(int(i)) for i in idx))
        else:
            raise VolumeFormatError(f"chunk_key_encoding {enc!r} is not supported")
        self.fill_value = self._fill(meta.get("fill_value", 0))
        a2b, b2b = _split_v3_codecs(meta.get("codecs") or [])
        if a2b.get("name") == "sharding_indexed":
            if b2b:
                raise VolumeFormatError("bytes-to-bytes codecs around a whole shard are not supported")
            cfg = a2b.get("configuration") or {}
            inner = self._shape3(cfg.get("chunk_shape"), "inner chunk_shape")
            if any(o % i for o, i in zip(outer, inner)):
                raise VolumeFormatError(f"shard shape {outer} is not a multiple of inner chunk shape {inner}")
            in_a2b, in_b2b = _split_v3_codecs(cfg.get("codecs") or [{"name": "bytes"}])
            if in_a2b.get("name") != "bytes":
                raise VolumeFormatError("nested sharding is not supported")
            index_codecs = cfg.get("index_codecs") or [
                {"name": "bytes", "configuration": {"endian": "little"}},
                {"name": "crc32c"},
            ]
            names = [str(c.get("name")) for c in index_codecs]
            endian = ((index_codecs[0].get("configuration") or {}).get("endian", "little")) if index_codecs else None
            if names not in (["bytes"], ["bytes", "crc32c"]) or endian != "little":
                raise VolumeFormatError(f"shard index codecs {index_codecs!r} are not supported")
            location = str(cfg.get("index_location", "end"))
            if location not in ("end", "start"):
                raise VolumeFormatError(f"shard index_location {location!r} is not supported")
            self.sharded = True
            self.shard_shape = outer
            self.chunks = inner
            self._per_shard = tuple(o // i for o, i in zip(outer, inner))
            self._index_crc = names == ["bytes", "crc32c"]
            self._index_at_end = location == "end"
            named = [_v3_bytes_decoder(c) for c in in_b2b]
            self._decoders = [d for _, d in named]
            self.codec_chain = ["sharding_indexed", "bytes", *[n for n, _ in named]] + (
                ["index:crc32c"] if self._index_crc else []
            )
        else:
            self.chunks = outer
            named = [_v3_bytes_decoder(c) for c in b2b]
            self._decoders = [d for _, d in named]
            self.codec_chain = ["bytes", *[n for n, _ in named]]

    @staticmethod
    def _shape3(value: Any, what: str) -> tuple[int, int, int]:
        if not isinstance(value, (list, tuple)) or len(value) != 3:
            raise VolumeFormatError(f"{what} {value!r} is not 3D")
        out = tuple(int(v) for v in value)
        if any(v <= 0 for v in out):
            raise VolumeFormatError(f"{what} {value!r} has a non-positive extent")
        return out  # type: ignore[return-value]

    @staticmethod
    def _fill(value: Any) -> int:
        v = 0 if value is None else int(value)
        if not 0 <= v <= 255:
            raise VolumeFormatError(f"fill_value {value!r} is outside uint8")
        return v

    # -- chunk loading ------------------------------------------------------------------------------------
    def _decode(self, idx: tuple[int, int, int], raw: bytes) -> np.ndarray:
        data = _decode_chain(raw, self._decoders)
        if len(data) != self._chunk_voxels:
            raise VolumeFormatError(
                f"chunk {idx} decodes to {len(data)} bytes, expected {self._chunk_voxels} for {self.chunks}"
            )
        arr = np.frombuffer(data, dtype=np.uint8).reshape(self.chunks)
        arr.setflags(write=False)
        return arr

    def _load_plain(self, idx: tuple[int, int, int]) -> np.ndarray | None:
        raw = self._store.get(self._chunk_key(idx))
        return None if raw is None else self._decode(idx, raw)

    def _shard_index(self, sidx: tuple[int, int, int]) -> np.ndarray | None:
        with self._lock:
            if sidx in self._index_cache:
                self._index_cache.move_to_end(sidx)
                return self._index_cache[sidx]
        n = int(np.prod(self._per_shard))
        body_len = 16 * n
        total = body_len + (4 if self._index_crc else 0)
        key = self._chunk_key(sidx)
        got = self._store.read_shard_index(key, total, at_end=self._index_at_end)
        index: np.ndarray | None
        if got is None:
            index = None
        else:
            raw, size = got
            body = raw[:body_len]
            if self._index_crc and crc32c(body) != int.from_bytes(raw[body_len:], "little"):
                raise VolumeFormatError(f"shard {key}: index CRC32C mismatch")
            index = np.frombuffer(body, dtype="<u8").reshape(n, 2)
            self._check_shard_index(key, index, size, total)
        with self._lock:
            self._counts["shard_indexes_read"] += 1
            if index is None:
                self._counts["shards_absent"] += 1
            self._index_cache[sidx] = index
            while len(self._index_cache) > 64:
                self._index_cache.popitem(last=False)
        return index

    def _check_shard_index(self, key: str, index: np.ndarray, size: int | None, index_bytes: int) -> None:
        """Refuse an index whose entries are half-empty or point outside the shard's chunk bytes."""
        offs, nbs = index[:, 0], index[:, 1]
        empty = offs == EMPTY_SHARD_ENTRY
        mixed = np.flatnonzero(empty != (nbs == EMPTY_SHARD_ENTRY))
        if mixed.size:
            raise VolumeFormatError(
                f"shard {key}: index entry {int(mixed[0])} mixes the empty marker with a real offset or length"
            )
        live = ~empty
        if not live.any():
            return
        if size is None:
            raise VolumeFormatError(f"shard {key}: the store did not report the shard's size, so its index is unchecked")
        lo = 0 if self._index_at_end else int(index_bytes)
        hi = int(size) - int(index_bytes) if self._index_at_end else int(size)
        if hi < lo:
            raise VolumeFormatError(f"shard {key}: {size} bytes cannot hold its {index_bytes}-byte index")
        if hi > MAX_OBJECT_BYTES:
            raise VolumeFormatError(f"shard {key}: a size of {size} bytes is not plausible")
        o, nb = offs[live], nbs[live]
        lo_u, hi_u = np.uint64(lo), np.uint64(hi)
        bad = (nb == 0) | (o < lo_u) | (o > hi_u)
        bad |= nb > (hi_u - np.minimum(o, hi_u))
        if bad.any():
            j = int(np.flatnonzero(bad)[0])
            raise VolumeFormatError(
                f"shard {key}: chunk entry (offset {int(o[j])}, {int(nb[j])} bytes) lies outside the shard's "
                f"chunk bytes [{lo}, {hi})"
            )

    def _load_sharded(self, missing: list[tuple[int, int, int]]) -> dict[tuple[int, int, int], np.ndarray | None]:
        per = self._per_shard
        by_shard: dict[tuple[int, int, int], list[tuple[int, int, int]]] = defaultdict(list)
        for g in missing:
            by_shard[(g[0] // per[0], g[1] // per[1], g[2] // per[2])].append(g)
        shards = list(by_shard)
        indexes = dict(zip(shards, self._pool.map(self._shard_index, shards)))
        out: dict[tuple[int, int, int], np.ndarray | None] = {}
        jobs: list[tuple[str, int, int, list[tuple[tuple[int, int, int], int, int]]]] = []
        for sidx, gs in by_shard.items():
            index = indexes[sidx]
            if index is None:
                out.update({g: None for g in gs})
                continue
            entries: list[tuple[int, int, tuple[int, int, int]]] = []
            for g in gs:
                lz, ly, lx = g[0] - sidx[0] * per[0], g[1] - sidx[1] * per[1], g[2] - sidx[2] * per[2]
                off, nb = (int(v) for v in index[(lz * per[1] + ly) * per[2] + lx])
                if off == EMPTY_SHARD_ENTRY and nb == EMPTY_SHARD_ENTRY:
                    out[g] = None
                else:
                    entries.append((off, nb, g))
            entries.sort()
            key = self._chunk_key(sidx)
            cur: list[tuple[tuple[int, int, int], int, int]] = []
            start = end = 0
            for off, nb, g in entries:
                if cur and off - end <= self._gap and off + nb - start <= self._max_request:
                    cur.append((g, off - start, nb))
                    end = max(end, off + nb)
                    continue
                if cur:
                    jobs.append((key, start, end - start, cur))
                cur, start, end = [(g, 0, nb)], off, off + nb
            if cur:
                jobs.append((key, start, end - start, cur))

        def fetch(job: tuple[str, int, int, list[tuple[tuple[int, int, int], int, int]]]):
            key, start, length, parts = job
            data = self._store.get_range(key, start, length)
            if data is None:
                raise VolumeReadError(f"shard {key} disappeared between its index read and a chunk read")
            return [(g, data[o : o + nb]) for g, o, nb in parts]

        pieces = [p for got in self._pool.map(fetch, jobs) for p in got]
        decoded = self._pool.map(lambda p: (p[0], self._decode(p[0], p[1])), pieces)
        out.update(dict(decoded))
        return out

    def _chunks_for(self, idxs: list[tuple[int, int, int]]) -> dict[tuple[int, int, int], np.ndarray | None]:
        if len(idxs) > self._max_cached:
            raise VolumeReadError(f"one read needs {len(idxs)} chunks but the cache holds {self._max_cached}")
        found: dict[tuple[int, int, int], np.ndarray | None] = {}
        with self._lock:
            for i in idxs:
                if i in self._cache:
                    self._cache.move_to_end(i)
                    found[i] = self._cache[i]
            self._counts["cache_hits"] += len(found)
        missing = [i for i in idxs if i not in found]
        if missing:
            t0 = time.perf_counter()
            if self.sharded:
                loaded = self._load_sharded(missing)
            else:
                loaded = dict(zip(missing, self._pool.map(self._load_plain, missing)))
            dt = time.perf_counter() - t0
            with self._lock:
                self._fetch_s += dt
                for i, arr in loaded.items():
                    self._cache[i] = arr
                    self._counts["chunks_absent" if arr is None else "chunks_decoded"] += 1
                while len(self._cache) > self._max_cached:
                    self._cache.popitem(last=False)
            found.update(loaded)
        return found

    def read_box(self, low: Sequence[int], high: Sequence[int]) -> np.ndarray:
        """The half-open box `[low, high)` in `(z, y, x)`, which must lie inside the volume."""
        lo = tuple(int(v) for v in low)
        hi = tuple(int(v) for v in high)
        if len(lo) != 3 or len(hi) != 3 or any(a < 0 or b > s or b <= a for a, b, s in zip(lo, hi, self.shape)):
            raise ValueError(f"box {lo}..{hi} is empty or outside the volume {self.shape}")
        spans = [range(a // c, (b - 1) // c + 1) for a, b, c in zip(lo, hi, self.chunks)]
        idxs = [(cz, cy, cx) for cz in spans[0] for cy in spans[1] for cx in spans[2]]
        chunks = self._chunks_for(idxs)
        out = np.full(tuple(b - a for a, b in zip(lo, hi)), self.fill_value, dtype=np.uint8)
        for idx in idxs:
            arr = chunks[idx]
            if arr is None:
                continue
            dst, src = [], []
            for i, c, a, b in zip(idx, self.chunks, lo, hi):
                first, last = max(a, i * c), min(b, (i + 1) * c)
                dst.append(slice(first - a, last - a))
                src.append(slice(first - i * c, last - i * c))
            out[tuple(dst)] = arr[tuple(src)]
        return out

    def describe(self) -> dict[str, Any]:
        return {
            "location": self.location,
            "array_path": self.array_path,
            "level": self.level,
            "multiscales": self.multiscales,
            "metadata_key": self.metadata_key,
            "metadata_sha256": self.metadata_sha256,
            "zarr_format": self.zarr_format,
            "shape_zyx": list(self.shape),
            "read_chunk_zyx": list(self.chunks),
            "shard_zyx": list(self.shard_shape) if self.shard_shape else None,
            "codec_chain": list(self.codec_chain),
            "fill_value": self.fill_value,
            "vc_delta3d": _VC_DELTA3D_STATE.get("version") if _VC_DELTA3D_STATE.get("ok") else None,
        }

    def stats(self) -> dict[str, Any]:
        with self._lock:
            out: dict[str, Any] = dict(self._counts)
            out["fetch_wall_s"] = round(self._fetch_s, 3)
        out["store_requests"] = int(self._store.requests)
        out["store_bytes_read"] = int(self._store.bytes_read)
        return out

    def close(self) -> None:
        self._pool.shutdown(wait=True)
        self._store.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


class ArrayVolume:
    """An in-memory `uint8` volume with the reader interface (for tests and cached cubes)."""

    def __init__(self, array: np.ndarray, *, location: str = "memory") -> None:
        arr = np.asarray(array)
        if arr.ndim != 3 or arr.dtype != np.uint8:
            raise VolumeFormatError(f"expected a 3D uint8 array, got {arr.dtype} {arr.shape}")
        self._arr = arr
        self.shape = tuple(int(v) for v in arr.shape)
        self.location = location
        self.reads = 0

    def read_box(self, low: Sequence[int], high: Sequence[int]) -> np.ndarray:
        lo = tuple(int(v) for v in low)
        hi = tuple(int(v) for v in high)
        if any(a < 0 or b > s or b <= a for a, b, s in zip(lo, hi, self.shape)):
            raise ValueError(f"box {lo}..{hi} is empty or outside the volume {self.shape}")
        self.reads += 1
        return np.array(self._arr[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]], dtype=np.uint8)

    def describe(self) -> dict[str, Any]:
        return {"location": self.location, "shape_zyx": list(self.shape), "zarr_format": None}

    def stats(self) -> dict[str, Any]:
        return {"box_reads": self.reads}

    def close(self) -> None:
        pass


def _probe_array(store: _LocalStore | _HttpStore, prefix: str) -> tuple[str, bytes] | None:
    """The metadata key and bytes of the Zarr v2 or v3 array at `prefix` of the store, if there is one."""
    for meta_name in (".zarray", "zarr.json"):
        key = f"{prefix}/{meta_name}" if prefix else meta_name
        raw = store.get(key, probe=True)
        if raw is None:
            continue
        if meta_name == "zarr.json" and json.loads(raw).get("node_type") != "array":
            continue
        return key, raw
    return None


# Length units of OME axes, in micrometres; voxel-count "units" mean no physical scale is stated.
_UNIT_UM: dict[str, float] = {
    "angstrom": 1e-4,
    "nanometer": 1e-3,
    "nanometre": 1e-3,
    "nm": 1e-3,
    "micrometer": 1.0,
    "micrometre": 1.0,
    "micron": 1.0,
    "um": 1.0,
    "µm": 1.0,
    "μm": 1.0,
    "millimeter": 1e3,
    "millimetre": 1e3,
    "mm": 1e3,
    "centimeter": 1e4,
    "centimetre": 1e4,
    "cm": 1e4,
    "meter": 1e6,
    "metre": 1e6,
    "m": 1e6,
}
_VOXEL_UNITS = frozenset({"pixel", "voxel", "px", "vx"})


def _finite_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and bool(np.isfinite(float(v)))


def _transforms(node: dict[str, Any], where: str) -> list[dict[str, Any]] | None:
    """A checked copy of a node's OME `coordinateTransformations`: 3-axis `scale` / `translation`, or `identity`."""
    raw = node.get("coordinateTransformations")
    if raw is None:
        return None
    if not isinstance(raw, list):
        raise VolumeFormatError(f"{where}: coordinateTransformations is not a list")
    out: list[dict[str, Any]] = []
    for t in raw:
        kind = t.get("type") if isinstance(t, dict) else None
        if kind == "identity":
            out.append({"type": "identity"})
            continue
        vals = t.get(kind) if kind in ("scale", "translation") else None
        if not (isinstance(vals, list) and len(vals) == 3 and all(_finite_number(v) for v in vals)):
            raise VolumeFormatError(
                f"{where}: unsupported coordinate transformation {t!r} (this reader takes 3-axis scale, translation "
                "or identity)"
            )
        out.append({"type": kind, kind: [float(v) for v in vals]})
    return out


def _scale_of(transforms: list[dict[str, Any]] | None) -> list[float] | None:
    """The product of the `scale` entries of checked transforms (None when there is none)."""
    scale: list[float] | None = None
    for t in transforms or []:
        if t["type"] == "scale":
            scale = list(t["scale"]) if scale is None else [a * b for a, b in zip(scale, t["scale"])]
    return scale


def read_group_multiscales(store: _LocalStore | _HttpStore) -> dict[str, Any] | None:
    """The first OME `multiscales` entry of the group at the store root (Zarr v2 `.zattrs`, or v3 `zarr.json`
    attributes, plain or under `ome`), or None when there is none.

    Returns its axes, units, multiscales-level transforms (`transforms`) and each dataset's path, checked transforms
    and effective scale (dataset scale times the multiscales-level scale). Non-zyx axes and transforms other than
    3-axis scale, translation or identity are refused (VolumeFormatError)."""
    attrs: Any = None
    try:
        raw = store.get(".zattrs", probe=True)
        if raw is not None:
            attrs = json.loads(raw)
        else:
            raw = store.get("zarr.json", probe=True)
            if raw is not None:
                meta = json.loads(raw)
                if isinstance(meta, dict) and meta.get("node_type") == "group":
                    attrs = meta.get("attributes") or {}
    except ValueError as exc:
        raise VolumeFormatError(f"{store.describe()}: group metadata is not JSON ({exc})") from exc
    if not isinstance(attrs, dict):
        return None
    ms = attrs.get("multiscales") or (attrs.get("ome") or {}).get("multiscales")
    if not isinstance(ms, list) or not ms or not isinstance(ms[0], dict):
        return None
    entry = ms[0]
    datasets = [d for d in entry.get("datasets") or [] if isinstance(d, dict) and d.get("path") is not None]
    if not datasets:
        raise VolumeFormatError("the group's OME multiscales lists no datasets")
    axes = units = None
    if entry.get("axes") is not None:
        axes = [str(a.get("name") if isinstance(a, dict) else a).lower() for a in entry["axes"]]
        if axes != ["z", "y", "x"]:
            raise VolumeFormatError(f"OME multiscales axes {axes} are not [z, y, x]: this reader reads zyx volumes only")
        got = [a.get("unit") if isinstance(a, dict) else None for a in entry["axes"]]
        units = None if all(u is None for u in got) else [None if u is None else str(u) for u in got]
    outer = _transforms(entry, "OME multiscales")
    outer_scale = _scale_of(outer)
    out = []
    for d in datasets:
        path = str(d["path"]).strip("/")
        tr = _transforms(d, f"OME dataset {path!r}")
        s = _scale_of(tr)
        if s is not None and outer_scale is not None:
            s = [a * b for a, b in zip(s, outer_scale)]
        out.append({"path": path, "scale": s, "transforms": tr})
    return {"axes": axes, "units": units, "transforms": outer, "datasets": out}


def _zarr_store_parts(location: str) -> tuple[str | None, str]:
    """The innermost `.zarr` path segment of `location` (the volume's store name) and the path below it."""
    parts = [p for p in str(location).strip().replace("\\", "/").split("/")]
    hits = [i for i, p in enumerate(parts) if p.lower().endswith(".zarr")]
    if not hits:
        return None, ""
    return parts[hits[-1]], "/".join(p for p in parts[hits[-1] + 1 :] if p)


def _parent_locations(location: str) -> list[tuple[str, str]]:
    """The groups above an array opened directly, nearest first, with the array's path relative to each: up to
    the volume's `.zarr` store (included), or the one parent when the location names no `.zarr` store."""
    loc = str(location).strip()
    url = "://" in loc
    if loc.startswith("file://"):
        loc, url = loc.removeprefix("file://"), False
    parts = loc.rstrip("/").split("/") if url else list(Path(loc).parts)
    floor = 3 if url else 1  # keep scheme://host, or the path's anchor
    store_name, below = _zarr_store_parts(loc)
    depth = len([p for p in below.split("/") if p]) if store_name is not None else 1
    out = []
    for up in range(1, depth + 1):
        if len(parts) - up < floor:
            break
        head, tail = parts[: len(parts) - up], parts[len(parts) - up :]
        parent = "/".join(head) if url else str(Path(*head))
        out.append((parent, "/".join(tail)))
    return out


def _parent_multiscales(location: str) -> tuple[dict[str, Any] | None, str | None]:
    """The OME multiscales of the nearest group above an array opened directly, and the array's path in it."""
    for parent, rel in _parent_locations(location):
        store = _open_store(parent, max_connections=4)
        try:
            ms = read_group_multiscales(store)
        finally:
            store.close()
        if ms is not None:
            return ms, rel
    return None, None


def open_volume(
    location: str,
    *,
    level: str | None = None,
    cache_bytes: int = 2 << 30,
    workers: int = 16,
) -> ZarrVolume:
    """Open the `uint8` Zarr array at `location`, or a level of the (OME-)Zarr group there.

    `level` None reads the group's first OME multiscales dataset (its full-resolution level), or `0` when the
    group has no multiscales; a group whose multiscales axes are not `[z, y, x]` is refused. An array opened
    directly is looked up in the OME multiscales of the group above it (up to its `.zarr` store), so a level opened
    by its own path keeps its scale and the group's axis check. The level read (its path in that group) and the
    group's multiscales are kept on the volume (`level`, `multiscales`, with `level_index` the level's place among
    the datasets, None when it is not one of them) and in `describe()`.
    """
    store = _open_store(location, max_connections=max(32, 2 * int(workers)))
    try:
        lvl = None if level is None or str(level).strip("/") in ("", "auto") else str(level).strip("/")
        found = _probe_array(store, "")
        array_path = ""
        multiscales = None
        level_name: str | None = None
        if found is None:
            multiscales = read_group_multiscales(store)
            if lvl is None:
                lvl = multiscales["datasets"][0]["path"] if multiscales else "0"
            found = _probe_array(store, lvl)
            array_path = level_name = lvl
        else:
            if lvl is not None:
                raise VolumeFormatError(f"{location} is an array, not a group: a level ({lvl!r}) does not apply to it")
            multiscales, level_name = _parent_multiscales(location)
        if found is None:
            raise VolumeFormatError(f"no Zarr v2 .zarray or v3 zarr.json array at {location} or at its level {lvl!r}")
        key, raw = found
        vol = ZarrVolume(
            store,
            location=location,
            array_path=array_path,
            metadata_key=key,
            metadata=raw,
            cache_bytes=cache_bytes,
            workers=workers,
        )
        vol.level = level_name
        if multiscales is not None:
            paths = [d["path"] for d in multiscales["datasets"]]
            vol.multiscales = {**multiscales, "level_index": paths.index(level_name) if level_name in paths else None}
        return vol
    except BaseException:
        store.close()
        raise


_NAME_PITCH = re.compile(r"-(\d+(?:\.\d+)?)um(?=[-._]|$)")


def pitch_from_name(location: str) -> float | None:
    """The `<pitch>um` in a volume's store name, the innermost `.zarr` segment of its path
    (`20250728140407-9.362um-1.2m-113keV-masked.zarr`): the last one there. Other path segments are not read."""
    name, _below = _zarr_store_parts(location)
    if name is None:
        return None
    hits = [float(m.group(1)) for m in _NAME_PITCH.finditer(name)]
    return hits[-1] if hits else None


def _isotropic(values: Sequence[float], what: str) -> float:
    vals = [float(v) for v in values]
    if not vals or not all(np.isfinite(v) and v > 0 for v in vals) or max(vals) > min(vals) * (1 + 1e-6):
        raise VolumeFormatError(f"{what} {vals} is not isotropic and positive: this reader handles isotropic volumes only")
    return vals[0]


def _physical_units(units: Sequence[str | None] | None) -> tuple[list[float], str] | None:
    """Micrometres per unit of each axis, and the unit's name; None when the axes state no length unit."""
    if not units:
        return None
    names = [None if u is None else str(u).strip().lower() for u in units]
    if all(n is None or n in _VOXEL_UNITS for n in names):
        return None
    if any(n is None for n in names):
        raise VolumeFormatError(f"OME axes units {list(units)} are set on some axes only")
    unknown = [n for n in names if n not in _UNIT_UM]
    if unknown:
        raise VolumeFormatError(f"OME axes units {list(units)}: {unknown} are not lengths this reader converts")
    return [_UNIT_UM[n] for n in names], "/".join(sorted(set(names)))


def volume_pitch_from_metadata(vol: Any) -> dict[str, Any] | None:
    """The isotropic voxel pitch (um) of the array read, as the volume itself states it; None when it states none.

    OME axes with length units give it directly (converted to micrometres). Without them, the `-<pitch>um` of the
    volume's store name (its full-resolution pitch) is used, times the level's OME scale over the first dataset's;
    with no multiscales at all, only for an array at the store root or at `0`. A level whose relation to the
    full-resolution array is unknown gives None. Stated metadata that cannot be used is an error, never "not
    stated": an anisotropic or non-positive scale, units on some axes only, or units that are not lengths raise
    VolumeFormatError.
    """
    ms = getattr(vol, "multiscales", None)
    location = str(getattr(vol, "location", ""))
    idx = ms.get("level_index") if ms else None
    if ms:
        phys = _physical_units(ms.get("units"))
        if phys is not None:
            if idx is None:
                return None  # the array is not one of the group's datasets: its scale is unknown
            per_unit, unit = phys
            scale = ms["datasets"][idx]["scale"]
            if scale is None:
                raise VolumeFormatError(f"OME axes are in {unit} but dataset {ms['datasets'][idx]['path']!r} has no scale")
            pitch = _isotropic([s * f for s, f in zip(scale, per_unit)], "OME voxel scale (um)")
            src = f"OME multiscales scale in {unit}" + ("" if all(f == 1.0 for f in per_unit) else ", in micrometres")
            return {"pitch_um": pitch, "source": src}
    name = pitch_from_name(location)
    if name is None or not name > 0:
        return None
    if ms:
        if idx is None:
            return None
        s, s0 = ms["datasets"][idx]["scale"], ms["datasets"][0]["scale"]
        if s0 is not None:
            _isotropic(s0, "OME level-0 scale")
        if idx == 0:
            factor = 1.0
        elif s is None or s0 is None:
            return None
        else:
            factor = _isotropic([a / b for a, b in zip(s, s0)], f"OME scale of level {ms['datasets'][idx]['path']!r} over level 0")
    else:
        # no group metadata: the name's pitch is trusted only for a plainly full-resolution array
        _store, below = _zarr_store_parts(location)
        sub = "/".join(p for p in (below, getattr(vol, "array_path", "") or "") if p)
        if sub not in ("", "0"):
            return None
        factor = 1.0
    source = "volume name" if factor == 1.0 else f"volume name x OME level scale {factor:g}"
    return {"pitch_um": name * factor, "source": source, "name_pitch_um": name, "level_factor": factor}


# ---------------------------------------------------------------------------------------------------------
# Which scroll and which Grand Prize volume
# ---------------------------------------------------------------------------------------------------------

_SCROLL_SEGMENT = re.compile(r"^PHerc[0-9A-Za-z]+$")


def scroll_ids_in_path(location: str) -> list[str]:
    """Every path segment of `location` shaped like a scroll ID (`PHerc0139`, `PHercParis4`), in order, once each."""
    found: list[str] = []
    for part in str(location).replace("\\", "/").split("/"):
        if _SCROLL_SEGMENT.match(part) and part not in found:
            found.append(part)
    return found


def infer_scroll_id(location: str) -> str | None:
    """The first path segment of `location` shaped like a scroll ID (`PHerc0139`, `PHercParis4`), if any."""
    found = scroll_ids_in_path(location)
    return found[0] if found else None


def _gp_entry(entry: dict[str, Any], *, matched_by: str, matched_base: str | None) -> dict[str, Any]:
    return {
        "scroll_id": str(entry["scroll_id"]),
        "listed_volume_id": str(entry["listed_volume_id"]),
        "pitch_um": float(entry["pitch_um"]),
        "shape_zyx_L0": [int(v) for v in entry["shape_zyx_L0"]],
        "z_holdout_min": int(entry["z_holdout_min"]),
        "matched_by": matched_by,
        "matched_base": matched_base,
    }


def match_gp_volume(location: str, firewall: fw.HoldoutFirewall) -> dict[str, Any] | None:
    """The Grand Prize holdout-manifest volume whose OME-Zarr or same-scan `.vcd3d.zarr` holds `location`."""
    loc = canonical_location(location)
    for entry in firewall.raw_manifest.get("volumes") or []:
        bases = [entry.get("s3_base")]
        vcd = entry.get("same_scan_vcd3d_L0")
        if vcd and ".vcd3d.zarr" in vcd:
            bases.append(vcd.split(".vcd3d.zarr")[0] + ".vcd3d.zarr")
        for base in bases:
            if not base:
                continue
            cb = canonical_location(base)
            if loc == cb or loc.startswith(cb + "/"):
                return _gp_entry(entry, matched_by="location", matched_base=str(base))
    return None


def match_gp_shape(shape_zyx: Sequence[int], firewall: fw.HoldoutFirewall) -> list[dict[str, Any]]:
    """Grand Prize holdout-manifest volumes whose level-0 shape equals `shape_zyx` (a copy kept elsewhere)."""
    want = [int(v) for v in shape_zyx]
    return [
        _gp_entry(entry, matched_by="shape", matched_base=None)
        for entry in firewall.raw_manifest.get("volumes") or []
        if [int(v) for v in entry.get("shape_zyx_L0") or []] == want
    ]


# ---------------------------------------------------------------------------------------------------------
# Writers
# ---------------------------------------------------------------------------------------------------------


def quantize_u8(block: np.ndarray) -> tuple[np.ndarray, int]:
    """`uint8` ink of a float block (`QUANTIZATION_RULE`) and how many of its values were not finite."""
    b = np.asarray(block, dtype=np.float32)
    finite = np.isfinite(b)
    nonfinite = int(b.size - int(np.count_nonzero(finite)))
    if nonfinite:
        b = np.where(finite, b, np.float32(0.0))
    return np.clip(np.rint(b * np.float32(255.0)), 0, 255).astype(np.uint8), nonfinite


class OmeZarrU8Writer:
    """A `uint8` OME-Zarr v2 group at `path` with one array `0` of the input array's shape, voxel-aligned with it.

    With `source_multiscales` (the input volume's `multiscales`, with `level_index` set) the output carries the
    input level's axes, units and coordinate transformations (scale and translation, dataset and multiscales
    level) verbatim, so it overlays the CT exactly. Otherwise its scale is `pitch_um` micrometres per voxel (or one
    voxel when no pitch is given). The pitch, when known, is also kept in the `vesuvius_lab_zroi` attributes.
    """

    def __init__(
        self,
        path: Path,
        shape_zyx: Sequence[int],
        *,
        chunks: Sequence[int] = (128, 128, 128),
        attrs: dict[str, Any] | None = None,
        pitch_um: float | None = None,
        source_multiscales: dict[str, Any] | None = None,
    ) -> None:
        import zarr
        from numcodecs import Blosc

        self.path = Path(path)
        if self.path.exists():
            raise FileExistsError(f"{self.path} exists; z-ROI outputs are never overwritten")
        if pitch_um is not None and not (np.isfinite(float(pitch_um)) and float(pitch_um) > 0):
            raise ValueError(f"pitch_um={pitch_um!r} is not a positive finite number")
        self.pitch_um = None if pitch_um is None else float(pitch_um)
        src = source_multiscales
        idx = src.get("level_index") if src else None
        if src is not None and idx is not None:
            level = src["datasets"][idx]
            units = list(src.get("units") or [None, None, None])
            self.axes = [{"name": a, "type": "space", **({"unit": u} if u else {})} for a, u in zip("zyx", units)]
            self.transforms = [dict(t) for t in level.get("transforms") or [{"type": "scale", "scale": [1.0] * 3}]]
            self.outer_transforms = [dict(t) for t in src["transforms"]] if src.get("transforms") else None
            self.transforms_from = f"input level {level['path']!r} (axes, units and transforms copied)"
        else:
            unit = {"unit": "micrometer"} if self.pitch_um is not None else {}
            self.axes = [{"name": a, "type": "space", **unit} for a in ("z", "y", "x")]
            self.transforms = [{"type": "scale", "scale": [self.pitch_um or 1.0] * 3}]
            self.outer_transforms = None
            self.transforms_from = (
                f"{self.pitch_um} micrometer per voxel" if self.pitch_um is not None else "1 voxel (pitch not given)"
            )
        entry: dict[str, Any] = {
            "version": "0.4",
            "name": "ink",
            "axes": self.axes,
            "datasets": [{"path": "0", "coordinateTransformations": self.transforms}],
        }
        if self.outer_transforms:
            entry["coordinateTransformations"] = self.outer_transforms
        root = zarr.open_group(str(self.path), mode="w-")
        root.attrs["multiscales"] = [entry]
        zattrs = dict(attrs or {})
        if self.pitch_um is not None:
            zattrs["pitch_um"] = self.pitch_um
        if zattrs:
            root.attrs["vesuvius_lab_zroi"] = zattrs
        self.compressor = Blosc(cname="zstd", clevel=3, shuffle=Blosc.BITSHUFFLE)
        self.array = root.create_dataset(
            "0",
            shape=tuple(int(v) for v in shape_zyx),
            chunks=tuple(int(v) for v in chunks),
            dtype="u1",
            fill_value=0,
            compressor=self.compressor,
            dimension_separator="/",
            write_empty_chunks=False,
        )
        self.voxels_written = 0
        self.nonfinite_values = 0

    def write(self, low: Sequence[int], high: Sequence[int], block: np.ndarray) -> None:
        u8, bad = quantize_u8(block)
        self.array[tuple(slice(int(a), int(b)) for a, b in zip(low, high))] = u8
        self.voxels_written += int(u8.size)
        self.nonfinite_values += bad

    def describe(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "array": "0",
            "format": "OME-Zarr v2 (zarr v2 array), voxel-aligned with the input array",
            "ome_scale": self.transforms_from,
            "ome_axes": self.axes,
            "ome_coordinate_transformations": self.transforms,
            "ome_multiscales_coordinate_transformations": self.outer_transforms,
            "pitch_um": self.pitch_um,
            "shape_zyx": list(self.array.shape),
            "chunks_zyx": list(self.array.chunks),
            "dtype": "uint8",
            "compressor": self.compressor.get_config(),
            "dimension_separator": "/",
            "quantization": QUANTIZATION_RULE,
            "voxels_written": int(self.voxels_written),
            "nonfinite_values_zeroed": int(self.nonfinite_values),
        }


class MemoryWriter:
    """Keeps the float predictions of one ROI in memory (`array` is ROI-local)."""

    def __init__(self, roi_low: Sequence[int], roi_high: Sequence[int]) -> None:
        self.roi_low = tuple(int(v) for v in roi_low)
        self.array = np.zeros(tuple(int(b) - int(a) for a, b in zip(roi_low, roi_high)), dtype=np.float32)
        self.writes = 0

    def write(self, low: Sequence[int], high: Sequence[int], block: np.ndarray) -> None:
        sl = tuple(slice(int(a) - o, int(b) - o) for a, b, o in zip(low, high, self.roi_low))
        self.array[sl] = block
        self.writes += 1

    def describe(self) -> dict[str, Any]:
        return {"format": "memory float32", "shape_zyx": list(self.array.shape)}


# ---------------------------------------------------------------------------------------------------------
# Streaming predictor
# ---------------------------------------------------------------------------------------------------------


def frozen_inference_config(
    *,
    weights_sha256: str,
    model_kwargs: dict[str, Any],
    crop_size: int,
    core_size: int,
    stride: int,
    taper_vx: int,
    strict_single_crop: bool,
    apply_narrow_writeout: bool,
    soft_gate: bool,
    output_key: str,
    use_bf16: bool,
    air_max_u8: int | None,
) -> tuple[dict[str, Any], str]:
    """The scroll-independent inference settings and their SHA-256: equal hashes mean identical frozen config."""
    cfg = {
        "weights_sha256": str(weights_sha256),
        "model_kwargs": {k: (list(v) if isinstance(v, tuple) else v) for k, v in sorted(model_kwargs.items())},
        "crop_size": int(crop_size),
        "core_size": int(core_size),
        "stride": int(stride),
        "taper_vx": int(taper_vx),
        "tiling": "strict_single_crop" if strict_single_crop else "cosine_overlap_blend",
        "apply_narrow_writeout": bool(apply_narrow_writeout),
        "soft_gate": bool(soft_gate),
        "output_key": str(output_key),
        "use_bf16": bool(use_bf16),
        "air_max_u8": None if air_max_u8 is None else int(air_max_u8),
        "quantization": QUANTIZATION_RULE,
    }
    digest = hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    return cfg, digest


def plan_zroi(
    roi_shape_zyx: Sequence[int],
    *,
    crop_size: int,
    core_size: int,
    stride: int,
    taper_vx: int = 16,
    strict_single_crop: bool = True,
    pitch_um: float,
) -> dict[str, Any]:
    """Tile starts and per-axis spans for a ROI of `roi_shape_zyx` (the plan `predict_z_roi_paired_face` uses)."""
    margin = pf.validate_zroi_tiling(int(crop_size), int(core_size), int(stride), float(pitch_um))
    dims = tuple(int(v) for v in roi_shape_zyx)
    if len(dims) != 3 or any(d <= 0 for d in dims):
        raise ValueError(f"ROI shape {roi_shape_zyx!r} is empty or not 3D")
    work = tuple(max(d, int(crop_size)) for d in dims)
    starts = [pf.zroi_axis_starts(wl, int(crop_size), int(stride)) for wl in work]
    plans = [
        pf.zroi_axis_plan(
            wl,
            st,
            crop_size=int(crop_size),
            margin=margin,
            taper_vx=int(taper_vx),
            strict_single_crop=bool(strict_single_crop),
        )
        for wl, st in zip(work, starts)
    ]
    if strict_single_crop:
        for axis, (wl, st, pl) in enumerate(zip(work, starts, plans)):
            pos = 0
            for s0, (r0, r1, _) in zip(st, pl):
                if s0 + r0 != pos or r1 <= r0 or r0 < 0 or r1 > int(crop_size):
                    raise RuntimeError(f"strict tiling does not partition axis {axis} at tile start {s0}")
                pos = s0 + r1
            if pos != wl:
                raise RuntimeError(f"strict tiling covers {pos} of {wl} voxels on axis {axis}")
    n = len(starts[0]) * len(starts[1]) * len(starts[2])
    per_axis = [_max_cover(st, pl) for st, pl in zip(starts, plans)]
    return {
        "dims": dims,
        "work": work,
        "starts": starts,
        "plans": plans,
        "margin": margin,
        "tiles_total": n,
        "max_crops_per_voxel": int(np.prod(per_axis, dtype=np.int64)),
    }


def _max_cover(starts: Sequence[int], plan: Sequence[tuple[int, int, Any]]) -> int:
    """The most tiles whose written span `[s + r0, s + r1)` covers one position on an axis."""
    events = sorted([(s0 + r0, 1) for s0, (r0, _r1, _w) in zip(starts, plan)] + [
        (s0 + r1, -1) for s0, (_r0, r1, _w) in zip(starts, plan)
    ])
    cur = best = 0
    for _pos, delta in events:  # at one position, span ends (-1) sort before span starts (+1)
        cur += delta
        best = max(best, cur)
    return best


def stream_predict_zroi(
    model,
    volume: Any,
    writer: Any,
    *,
    roi_low: Sequence[int],
    roi_high: Sequence[int],
    pitch_um: float,
    crop_size: int = 256,
    core_size: int = 192,
    stride: int = 192,
    taper_vx: int = 16,
    strict_single_crop: bool = True,
    apply_narrow_writeout: bool = True,
    soft_gate: bool = False,
    output_key: str = "ink",
    device: str = "cpu",
    use_bf16: bool = False,
    air_max_u8: int | None = DEFAULT_AIR_MAX_U8,
    max_blend_bytes: int = 8 << 30,
    progress_every: int = 0,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Predict ink over `[roi_low, roi_high)` of `volume`, streaming crops and writing owned blocks to `writer`.

    The ROI is tiled exactly like `predict_z_roi_paired_face` on the ROI array (grid from the ROI start, far-end
    edge padding where the ROI is thinner than a crop). Crops are read one tile ahead of the forward pass.
    """
    shape = tuple(int(v) for v in volume.shape)
    lo = tuple(int(v) for v in roi_low)
    hi = tuple(int(v) for v in roi_high)
    if len(lo) != 3 or len(hi) != 3 or any(a < 0 or b > s or b <= a for a, b, s in zip(lo, hi, shape)):
        raise ValueError(f"ROI {lo}..{hi} is empty or outside the volume {shape}")
    c = int(crop_size)
    plan = plan_zroi(
        tuple(b - a for a, b in zip(lo, hi)),
        crop_size=c,
        core_size=int(core_size),
        stride=int(stride),
        taper_vx=int(taper_vx),
        strict_single_crop=bool(strict_single_crop),
        pitch_um=float(pitch_um),
    )
    dims, work = plan["dims"], plan["work"]
    zs, ys, xs = plan["starts"]
    zplan, yplan, xplan = plan["plans"]
    num = den = None
    if not strict_single_crop:
        need = int(np.prod(work, dtype=np.int64)) * 8
        if need > int(max_blend_bytes):
            raise ValueError(
                f"overlap blending sums the ROI in memory ({need / 2**30:.1f} GiB > {int(max_blend_bytes) / 2**30:.1f} "
                "GiB): use strict single-crop tiling or a smaller ROI"
            )
        num = np.zeros(work, dtype=np.float32)
        den = np.zeros(work, dtype=np.float32)

    tiles = [(zi, yi, xi) for zi in range(len(zs)) for yi in range(len(ys)) for xi in range(len(xs))]

    def read_crop(tile: tuple[int, int, int]) -> tuple[np.ndarray, float]:
        s = (zs[tile[0]], ys[tile[1]], xs[tile[2]])
        a = tuple(lo[k] + s[k] for k in range(3))
        b = tuple(lo[k] + min(s[k] + c, dims[k]) for k in range(3))
        t0 = time.perf_counter()
        box = volume.read_box(a, b)
        pad = [(0, c - (b[k] - a[k])) for k in range(3)]
        if any(p[1] for p in pad):
            box = np.pad(box, pad, mode="edge")
        return box, time.perf_counter() - t0

    model.eval()
    forward_ms: list[float] = []
    skipped = 0
    read_wait = write_s = read_s = 0.0
    t_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=1) as reader:
        fut = reader.submit(read_crop, tiles[0])
        for n, tile in enumerate(tiles):
            tw = time.perf_counter()
            crop_u8, rs = fut.result()
            read_wait += time.perf_counter() - tw
            read_s += rs
            if n + 1 < len(tiles):
                fut = reader.submit(read_crop, tiles[n + 1])
            zi, yi, xi = tile
            s = (zs[zi], ys[yi], xs[xi])
            (rz0, rz1, wz), (ry0, ry1, wy), (rx0, rx1, wx) = zplan[zi], yplan[yi], xplan[xi]
            is_air = air_max_u8 is not None and int(crop_u8.max()) <= int(air_max_u8)
            pred = None
            if is_air:
                skipped += 1
            else:
                t0 = time.perf_counter()
                pred = pf.forward_crop_paired_face(
                    model,
                    crop_u8.astype(np.float32),
                    output_key=output_key,
                    apply_narrow_writeout=apply_narrow_writeout,
                    soft_gate=soft_gate,
                    device=device,
                    use_bf16=use_bf16,
                )
                forward_ms.append((time.perf_counter() - t0) * 1000.0)
            if strict_single_crop:
                if pred is not None:
                    e = tuple(min(s[k] + r1, dims[k]) for k, r1 in enumerate((rz1, ry1, rx1)))
                    a = (s[0] + rz0, s[1] + ry0, s[2] + rx0)
                    block = pred[rz0 : e[0] - s[0], ry0 : e[1] - s[1], rx0 : e[2] - s[2]]
                    tw = time.perf_counter()
                    writer.write(tuple(lo[k] + a[k] for k in range(3)), tuple(lo[k] + e[k] for k in range(3)), block)
                    write_s += time.perf_counter() - tw
            else:
                w3 = wz[:, None, None] * wy[None, :, None] * wx[None, None, :]
                sl = (
                    slice(s[0] + rz0, s[0] + rz1),
                    slice(s[1] + ry0, s[1] + ry1),
                    slice(s[2] + rx0, s[2] + rx1),
                )
                if pred is not None:
                    num[sl] += w3 * pred[rz0:rz1, ry0:ry1, rx0:rx1]
                den[sl] += w3
            if log is not None and progress_every and ((n + 1) % int(progress_every) == 0 or n + 1 == len(tiles)):
                el = time.perf_counter() - t_start
                eta = el / (n + 1) * (len(tiles) - n - 1)
                mean_ms = float(np.mean(forward_ms)) if forward_ms else 0.0
                log(
                    f"[zroi] tiles {n + 1}/{len(tiles)} inferred={len(forward_ms)} air={skipped} "
                    f"fwd={mean_ms:.1f} ms read_wait={read_wait:.1f}s elapsed={el:.0f}s eta={eta:.0f}s"
                )

    if not strict_single_crop:
        d, h, w = dims
        min_den = float(den[:d, :h, :w].min())
        if min_den <= 0.0:
            raise RuntimeError(f"overlap blending left uncovered voxels (min_den={min_den})")
        slab = max(1, min(d, (64 << 20) // max(1, h * w * 4)))
        tw = time.perf_counter()
        for z0 in range(0, d, slab):
            z1 = min(d, z0 + slab)
            block = num[z0:z1, :h, :w] / den[z0:z1, :h, :w]
            writer.write((lo[0] + z0, lo[1], lo[2]), (lo[0] + z1, hi[1], hi[2]), block)
        write_s += time.perf_counter() - tw

    wall = time.perf_counter() - t_start
    fw_arr = np.asarray(forward_ms, dtype=np.float64)
    return {
        "roi_low_zyx": list(lo),
        "roi_high_zyx": list(hi),
        "roi_shape_zyx": list(dims),
        "tile_grid_zyx": [len(zs), len(ys), len(xs)],
        "tiles_total": len(tiles),
        "tiles_inferred": len(forward_ms),
        "tiles_skipped_air": skipped,
        "ms_per_inferred_tile": round(float(fw_arr.mean()), 3) if fw_arr.size else None,
        "ms_per_inferred_tile_p50": round(float(np.percentile(fw_arr, 50)), 3) if fw_arr.size else None,
        "ms_per_inferred_tile_p95": round(float(np.percentile(fw_arr, 95)), 3) if fw_arr.size else None,
        "read_s": round(read_s, 3),
        "read_wait_s": round(read_wait, 3),
        "write_s": round(write_s, 3),
        "wall_s": round(wall, 3),
        "locality": (
            "strict_single_crop: every output voxel depends on exactly one crop"
            if strict_single_crop
            else f"cosine_overlap_blend: an output voxel averages up to {plan['max_crops_per_voxel']} overlapping crops"
        ),
        "max_crops_per_voxel": int(plan["max_crops_per_voxel"]),
        "air_max_u8": None if air_max_u8 is None else int(air_max_u8),
        "air_skip_parity": AIR_SKIP_PARITY_NOTE if air_max_u8 is not None else "air skipping off: exact parity",
        "crops_le_256_and_le_2500um": True,
    }


def zroi_box_from_args(
    shape_zyx: Sequence[int],
    *,
    z_start: int | None = None,
    z_end: int | None = None,
    y_start: int | None = None,
    y_end: int | None = None,
    x_start: int | None = None,
    x_end: int | None = None,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """A half-open ROI from optional bounds (each defaults to the volume edge), validated against the shape."""
    shape = tuple(int(v) for v in shape_zyx)
    lo = tuple(int(v) if v is not None else 0 for v in (z_start, y_start, x_start))
    hi = tuple(int(v) if v is not None else s for v, s in zip((z_end, y_end, x_end), shape))
    for axis, a, b, s in zip("zyx", lo, hi, shape):
        if not 0 <= a < b <= s:
            raise ValueError(f"{axis} range [{a}, {b}) is empty or outside [0, {s})")
    return lo, hi  # type: ignore[return-value]


def reserved_third_overlap(gp: dict[str, Any] | None, z_lo: int, z_hi: int) -> dict[str, Any] | None:
    """How many slices of `[z_lo, z_hi)` lie in a Grand Prize volume's reserved top third (inference only)."""
    if gp is None:
        return None
    zmin = int(gp["z_holdout_min"])
    return {
        "z_holdout_min": zmin,
        "roi_slices_in_reserved_top_third": max(0, int(z_hi) - max(int(z_lo), zmin)),
        "note": "inference reads only; training and labels never touch the reserved third",
    }


def estimate_tiles(shape_zyx: Sequence[int], crop_size: int, stride: int) -> int:
    """Tiles the plan would use on a ROI of `shape_zyx` (no firewall check; for planning printouts)."""
    n = 1
    for d in shape_zyx:
        d = int(d)
        n *= 1 if d <= crop_size else len(pf._grid_starts(d, int(crop_size), int(stride)))
    return n


__all__ = [
    "ArrayVolume",
    "MemoryWriter",
    "OmeZarrU8Writer",
    "VolumeFormatError",
    "VolumeReadError",
    "ZarrVolume",
    "canonical_location",
    "crc32c",
    "estimate_tiles",
    "frozen_inference_config",
    "infer_scroll_id",
    "match_gp_shape",
    "match_gp_volume",
    "open_volume",
    "pitch_from_name",
    "plan_zroi",
    "quantize_u8",
    "read_group_multiscales",
    "reserved_third_overlap",
    "s3_to_https",
    "stream_predict_zroi",
    "vc_delta3d_available",
    "volume_pitch_from_metadata",
    "zroi_box_from_args",
]
