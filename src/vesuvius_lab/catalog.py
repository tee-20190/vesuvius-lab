"""Live AWS Open Data catalog fetcher and parser for Vesuvius Challenge scrolls."""

from __future__ import annotations

import gzip
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx

from .storage import StorageConfig, ensure_data_dirs, write_receipt

# Unclaimed reference First Letters candidate PHerc IDs (verify live on scrollprize.org before locking!)
# Note: PHerc0343 (Oct 2026) and PHerc0211 (Nov 2026) were recently claimed — great cross-scroll validation anchors!
CLAIMED_RECENT_FIRST_LETTERS: frozenset[str] = frozenset({"PHerc0211", "PHerc0343"})
FIRST_LETTERS_CANDIDATE_IDS: frozenset[str] = frozenset(
    {
        "PHerc0125",
        "PHerc0191",
        "PHerc0257",
        "PHerc0268",
        "PHerc0358",
        "PHerc0800",
        "PHerc0813",
        "PHerc0826",
        "PHerc1203",
        "PHerc1218",
        "PHerc1447",
        "PHerc1545",
    }
)


@dataclass(frozen=True)
class VolumeEntry:
    volume_id: str
    scan_id: str | None
    pixel_size_um: float | None
    energy_kev: float | None
    license_name: str | None
    ome_zarr_url: str | None
    ome_zarr_path: str | None
    surface_prediction_url: str | None
    surface_prediction_path: str | None


@dataclass(frozen=True)
class ScrollSummary:
    sample_id: str
    sample_type: str
    num_scans: int
    num_volumes: int
    num_segments: int
    first_letters_candidate: bool
    has_aws_open_data: bool
    has_surface_prediction: bool
    primary_pixel_size_um: float | None
    volumes: list[VolumeEntry]


def _extract_origin(data_items: list[dict[str, Any]], target_type: str) -> tuple[str | None, str | None]:
    for item in data_items:
        if item.get("type") != target_type:
            continue
        origins = item.get("origins") or []
        # Prefer AWS Open Data S3 origin when present
        for origin in origins:
            path = origin.get("path")
            for root in origin.get("access_roots") or []:
                url = str(root.get("url") or "").rstrip("/")
                if url.startswith("s3://vesuvius-challenge-open-data") and path:
                    return f"{url}/{str(path).lstrip('/')}", str(path)
        for origin in origins:
            path = origin.get("path")
            roots = origin.get("access_roots") or []
            if roots and path:
                url = str(roots[0].get("url") or "").rstrip("/")
                return f"{url}/{str(path).lstrip('/')}", str(path)
    return None, None


def parse_catalog(raw_metadata: dict[str, Any]) -> list[ScrollSummary]:
    samples = raw_metadata.get("samples") or {}
    summaries: list[ScrollSummary] = []

    for sample_id in sorted(samples.keys()):
        entry = samples[sample_id] or {}
        sample_props = (entry.get("sample") or {}).get("properties") or {}
        sample_type = str(sample_props.get("type") or "unknown")
        scans = entry.get("scans") or {}
        volumes_raw = entry.get("volumes") or {}
        segments = entry.get("segments") or {}

        volumes: list[VolumeEntry] = []
        for vol_id, vol_data in sorted(volumes_raw.items()):
            props = vol_data.get("properties") or {}
            lic = props.get("license") or {}
            data_items = vol_data.get("data") or []
            ome_url, ome_path = _extract_origin(data_items, "ome-zarr")
            surf_url, surf_path = _extract_origin(data_items, "surface-prediction-zarr")
            pixel_size = props.get("pixel_size_um")
            energy = props.get("energy_keV")
            volumes.append(
                VolumeEntry(
                    volume_id=str(vol_id),
                    scan_id=vol_data.get("scan_id"),
                    pixel_size_um=float(pixel_size) if pixel_size is not None else None,
                    energy_kev=float(energy) if energy is not None else None,
                    license_name=lic.get("name"),
                    ome_zarr_url=ome_url,
                    ome_zarr_path=ome_path,
                    surface_prediction_url=surf_url,
                    surface_prediction_path=surf_path,
                )
            )

        has_aws = any(
            v.ome_zarr_url and v.ome_zarr_url.startswith("s3://vesuvius-challenge-open-data/")
            for v in volumes
        )
        has_surf = any(v.surface_prediction_url is not None for v in volumes)
        pixel_sizes = [v.pixel_size_um for v in volumes if v.pixel_size_um is not None]

        summaries.append(
            ScrollSummary(
                sample_id=sample_id,
                sample_type=sample_type,
                num_scans=len(scans),
                num_volumes=len(volumes),
                num_segments=len(segments),
                first_letters_candidate=sample_id in FIRST_LETTERS_CANDIDATE_IDS,
                has_aws_open_data=has_aws,
                has_surface_prediction=has_surf,
                primary_pixel_size_um=min(pixel_sizes) if pixel_sizes else None,
                volumes=volumes,
            )
        )

    return summaries


def fetch_live_metadata(config: StorageConfig, timeout_s: float = 30.0) -> dict[str, Any]:
    with httpx.Client(timeout=timeout_s, follow_redirects=True) as client:
        resp = client.get(config.metadata_url)
        resp.raise_for_status()
        payload = resp.content
    if payload[:2] == b"\x1f\x8b":
        payload = gzip.decompress(payload)
    return json.loads(payload.decode("utf-8"))


def save_catalog(
    config: StorageConfig,
    summaries: list[ScrollSummary],
    raw_metadata: dict[str, Any] | None = None,
) -> Path:
    dirs = ensure_data_dirs(config)
    catalog_dir = dirs["catalog"]
    out_path = catalog_dir / "aws_catalog.json"
    serialized = [asdict(s) for s in summaries]
    out_path.write_text(json.dumps(serialized, indent=2), encoding="utf-8")
    if raw_metadata is not None:
        (catalog_dir / "metadata_raw.json").write_text(
            json.dumps(raw_metadata, indent=2), encoding="utf-8"
        )
    write_receipt(
        catalog_dir / "aws_catalog.receipt.json",
        {
            "source_url": config.metadata_url,
            "num_samples": len(summaries),
            "num_aws_open_data": sum(1 for s in summaries if s.has_aws_open_data),
            "num_first_letters_candidates": sum(1 for s in summaries if s.first_letters_candidate),
            "catalog_path": str(out_path),
        },
    )
    return out_path


def load_or_fetch_catalog(config: StorageConfig, refresh: bool = False) -> list[ScrollSummary]:
    cached = config.data_root / "catalog" / "aws_catalog.json"
    if cached.exists() and not refresh:
        raw_list = json.loads(cached.read_text(encoding="utf-8"))
        return [
            ScrollSummary(
                **{
                    **item,
                    "volumes": [VolumeEntry(**v) for v in item["volumes"]],
                }
            )
            for item in raw_list
        ]
    raw_meta = fetch_live_metadata(config)
    summaries = parse_catalog(raw_meta)
    save_catalog(config, summaries, raw_metadata=raw_meta)
    return summaries
