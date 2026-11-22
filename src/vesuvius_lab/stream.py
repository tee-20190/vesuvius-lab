"""Zero-download OME-Zarr multiscale chunk streaming and cross-section rendering."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import s3fs
import zarr
from PIL import Image

from .catalog import (
    HIGHER_RES_NON_PRIZE_VOLUMES,
    PrizeTrack,
    ScrollSummary,
    VolumeEntry,
    eligible_volume_id,
    validate_prize_uri,
)
from .storage import StorageConfig, ensure_data_dirs, sha256_file, write_receipt


@dataclass(frozen=True)
class PreviewResult:
    sample_id: str
    volume_id: str
    source_url: str
    selected_level: str
    available_levels: list[str]
    volume_shape: list[int]
    chunk_shape: list[int]
    dtype: str
    axis: str
    slice_index: int
    pixel_size_um: float | None
    slice_min: float
    slice_max: float
    slice_p1: float
    slice_p99: float
    nonzero_fraction: float
    image_path: str
    image_sha256: str
    receipt_path: str


def _pick_aws_volume(
    scroll: ScrollSummary,
    volume_id: str | None = None,
    *,
    prize_track: PrizeTrack | None = None,
) -> VolumeEntry:
    candidates = [
        v
        for v in scroll.volumes
        if v.ome_zarr_url and v.ome_zarr_url.startswith("s3://vesuvius-challenge-open-data/")
    ]
    if not candidates:
        raise ValueError(
            f"Sample {scroll.sample_id} has no anonymous AWS Open Data OME-Zarr volume. "
            f"Available URLs: {[v.ome_zarr_url for v in scroll.volumes]}"
        )
    if volume_id:
        chosen = next((v for v in candidates if v.volume_id == volume_id), None)
        if chosen is None:
            raise ValueError(f"Volume {volume_id} not found on {scroll.sample_id}.")
    elif prize_track is not None:
        target_vol = eligible_volume_id(scroll.sample_id, prize_track)
        if target_vol is None:
            # Let validate_prize_uri produce the canonical eligibility error message.
            validate_prize_uri(
                scroll.sample_id, candidates[0].volume_id, candidates[0].ome_zarr_url or "", prize_track
            )
        chosen = next((v for v in candidates if v.volume_id == target_vol), None)
        if chosen is None:
            raise ValueError(
                f"Eligible {prize_track} volume {target_vol} for {scroll.sample_id} "
                "is not present in AWS Open Data candidates."
            )
    else:
        # Never default to a higher-resolution non-prize rescan when an eligible or native volume
        # is available, even if a cached catalog has volumes in arbitrary order.
        safe = [
            v
            for v in candidates
            if (scroll.sample_id, v.volume_id) not in HIGHER_RES_NON_PRIZE_VOLUMES
        ]
        pool = safe or candidates
        preferred_id = eligible_volume_id(scroll.sample_id, "first_letters") or eligible_volume_id(
            scroll.sample_id, "grand_prize"
        )
        chosen = next((v for v in pool if v.volume_id == preferred_id), pool[0])
    if prize_track is not None:
        validate_prize_uri(
            scroll.sample_id,
            chosen.volume_id,
            chosen.ome_zarr_url or "",
            prize_track,
            expected_ome_zarr_url=chosen.ome_zarr_url,
        )
    return chosen


def _open_s3_zarr_group(s3_url: str, region: str) -> Any:
    clean_path = s3_url.removeprefix("s3://").rstrip("/")
    fs = s3fs.S3FileSystem(anon=True, client_kwargs={"region_name": region})
    try:
        # Zarr v3 path
        from zarr.storage import FsspecStore

        store = FsspecStore(fs=fs, path=clean_path, read_only=True)
        return zarr.open_group(store=store, mode="r")
    except (ImportError, AttributeError, TypeError, ValueError):
        # Zarr v2 fallback
        mapper = fs.get_mapper(clean_path)
        return zarr.open_group(store=mapper, mode="r")


def _list_numeric_levels(group: Any) -> list[str]:
    keys = [str(k) for k in group.array_keys()]
    numeric = [k for k in keys if k.isdigit()]
    if numeric:
        return sorted(numeric, key=int)
    return sorted(keys)


def _normalize_to_uint8(arr: np.ndarray) -> tuple[np.ndarray, float, float]:
    arr_f = arr.astype(np.float32, copy=False)
    nonzero = arr_f[arr_f > 0]
    sample = nonzero if nonzero.size >= 64 else arr_f.ravel()
    p1 = float(np.percentile(sample, 1.0))
    p99 = float(np.percentile(sample, 99.0))
    if p99 <= p1:
        p1 = float(arr_f.min())
        p99 = float(arr_f.max())
    if p99 <= p1:
        return np.zeros(arr_f.shape, dtype=np.uint8), p1, p99
    scaled = np.clip((arr_f - p1) / (p99 - p1), 0.0, 1.0)
    return (scaled * 255.0).astype(np.uint8), p1, p99


def render_scroll_preview(
    config: StorageConfig,
    scroll: ScrollSummary,
    *,
    volume_id: str | None = None,
    level: int = 3,
    axis: str = "z",
    slice_index: int | None = None,
    prize_track: PrizeTrack | None = None,
) -> PreviewResult:
    """Stream ONE 2D cross-section slice from AWS Open Data OME-Zarr to D:\\vesuvius_data\\slices."""
    dirs = ensure_data_dirs(config, enforce_guards=True)
    vol = _pick_aws_volume(scroll, volume_id=volume_id, prize_track=prize_track)
    assert vol.ome_zarr_url is not None

    group = _open_s3_zarr_group(vol.ome_zarr_url, region=config.aws_region)
    levels = _list_numeric_levels(group)
    if not levels:
        raise RuntimeError(f"No readable OME-Zarr array levels found at {vol.ome_zarr_url}")

    req_key = str(level)
    if req_key in levels:
        chosen = req_key
    else:
        # Choose nearest available numeric level
        numeric_levels = [int(k) for k in levels if k.isdigit()]
        chosen = (
            str(min(numeric_levels, key=lambda x: abs(x - level)))
            if numeric_levels
            else levels[-1]
        )

    arr = group[chosen]
    shape = [int(x) for x in arr.shape]
    chunks = [int(x) for x in arr.chunks]
    if len(shape) != 3:
        raise RuntimeError(f"Expected 3D volume (Z, Y, X), got shape={shape}")

    axis_map = {"z": 0, "y": 1, "x": 2}
    axis_norm = axis.lower()
    if axis_norm not in axis_map:
        raise ValueError(f"axis must be one of z/y/x, got {axis!r}")
    ax_idx = axis_map[axis_norm]

    idx = shape[ax_idx] // 2 if slice_index is None else int(slice_index)
    if not (0 <= idx < shape[ax_idx]):
        raise ValueError(f"slice_index {idx} out of bounds for axis {axis_norm} size {shape[ax_idx]}")

    if ax_idx == 0:
        raw_slice = np.asarray(arr[idx, :, :])
    elif ax_idx == 1:
        raw_slice = np.asarray(arr[:, idx, :])
    else:
        raw_slice = np.asarray(arr[:, :, idx])

    img_u8, p1, p99 = _normalize_to_uint8(raw_slice)
    out_name = f"{scroll.sample_id}_{vol.volume_id}_L{chosen}_{axis_norm}{idx:04d}.png"
    out_path = dirs["slices"] / out_name
    Image.fromarray(img_u8, mode="L").save(out_path)
    img_hash = sha256_file(out_path)

    receipt_path = out_path.with_suffix(".receipt.json")
    result = PreviewResult(
        sample_id=scroll.sample_id,
        volume_id=vol.volume_id,
        source_url=vol.ome_zarr_url,
        selected_level=chosen,
        available_levels=levels,
        volume_shape=shape,
        chunk_shape=chunks,
        dtype=str(arr.dtype),
        axis=axis_norm,
        slice_index=idx,
        pixel_size_um=vol.pixel_size_um,
        slice_min=float(raw_slice.min()),
        slice_max=float(raw_slice.max()),
        slice_p1=p1,
        slice_p99=p99,
        nonzero_fraction=round(float(np.count_nonzero(raw_slice)) / float(raw_slice.size), 4),
        image_path=str(out_path),
        image_sha256=img_hash,
        receipt_path=str(receipt_path),
    )
    write_receipt(receipt_path, asdict(result))
    return result
