"""Live AWS Open Data catalog fetcher, parser, and prize-eligibility guard."""

from __future__ import annotations

import gzip
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, get_args

import httpx

from .storage import StorageConfig, ensure_data_dirs, write_receipt

# ---------------------------------------------------------------------------------------------
# Prize eligibility, transcribed from https://scrollprize.org/prizes on PRIZE_LISTS_VERIFIED.
# Each prize names ONE eligible scan volume per scroll: sample_id -> volume_id.
# Re-verify against the live page before locking any submission; update the date when you do.
# ---------------------------------------------------------------------------------------------
PRIZE_LISTS_VERIFIED = "2026-11-21"
PRIZE_LISTS_SOURCE = "https://scrollprize.org/prizes"

PrizeTrack = Literal["first_letters", "grand_prize"]

# "Eligible scroll volumes (19)": First Letters ($50,000 per scroll, 10 letters within 4 cm^2).
FIRST_LETTERS_ELIGIBLE_VOLUMES: dict[str, str] = {
    "PHerc0125": "20250821151825",
    "PHerc0175A": "20250521115057",
    "PHerc0175B": "20250521125822",
    "PHerc0191": "20250821151635",
    "PHerc0257": "20250821151750",
    "PHerc0268": "20251110183117",
    "PHerc0358": "20250821151737",
    "PHerc0483A": "20250521140913",
    "PHerc0483B": "20251124083638",
    "PHerc0490A": "20250521151210",
    "PHerc0490B": "20250521151215",
    "PHerc0800": "20250521135224",
    "PHerc0813": "20250821151723",
    "PHerc0826": "20250821151701",
    "PHerc0846A": "20250728152254",
    "PHerc0846B": "20250804142305",
    "PHerc1203": "20250820131727",
    "PHerc1218": "20250521120456",
    "PHerc1545": "20250821151648",
}

# "Eligible scroll volumes (13)": 2027 Grand Prize. PHerc0211 and PHerc1447 are Grand Prize only.
GRAND_PRIZE_ELIGIBLE_VOLUMES: dict[str, str] = {
    "PHerc0125": "20250821151825",
    "PHerc0191": "20250821151635",
    "PHerc0211": "20250821151803",
    "PHerc0257": "20250821151750",
    "PHerc0268": "20251110183117",
    "PHerc0358": "20250821151737",
    "PHerc0800": "20250521135224",
    "PHerc0813": "20250821151723",
    "PHerc0826": "20250821151701",
    "PHerc1203": "20250820131727",
    "PHerc1218": "20250521120456",
    "PHerc1447": "20250521151220",
    "PHerc1545": "20250821151648",
}

# First Letters already found on these scrolls: no longer First Letters targets, but useful
# blind-reproduction anchors for cross-scroll validation (configs/benchmarks/cross_scroll_v1).
CLAIMED_RECENT_FIRST_LETTERS: frozenset[str] = frozenset({"PHerc0211", "PHerc0306B", "PHerc0343"})

# Higher-resolution rescans of prize scrolls that are on AWS Open Data but are NOT prize volumes:
# (sample_id, volume_id) -> pixel size in micrometres. Grand Prize rule, quoted from the prizes
# page: "Data derived from higher resolution scans of the submitted scroll volume cannot be used."
HIGHER_RES_NON_PRIZE_VOLUMES: dict[tuple[str, str], float] = {
    ("PHerc1203", "20260319130212"): 2.403,
    ("PHerc0846A", "20260319102732"): 2.403,
}

# Official AWS Open Data CT OME-Zarr URLs for all 21 eligible prize (sample_id, volume_id) pairs,
# verified from live metadata_raw.json on PRIZE_LISTS_VERIFIED.
PRIZE_ELIGIBLE_OME_ZARR_URLS: dict[tuple[str, str], str] = {
    ("PHerc0125", "20250821151825"): "s3://vesuvius-challenge-open-data/PHerc0125/volumes/20250821151825-9.362um-1.2m-113keV-masked.zarr/",
    ("PHerc0175A", "20250521115057"): "s3://vesuvius-challenge-open-data/PHerc0175A/volumes/20250521115057-8.640um-1.2m-116keV-masked.zarr/",
    ("PHerc0175B", "20250521125822"): "s3://vesuvius-challenge-open-data/PHerc0175B/volumes/20250521125822-8.640um-1.2m-116keV-masked.zarr/",
    ("PHerc0191", "20250821151635"): "s3://vesuvius-challenge-open-data/PHerc0191/volumes/20250821151635-9.362um-1.2m-113keV-masked.zarr/",
    ("PHerc0211", "20250821151803"): "s3://vesuvius-challenge-open-data/PHerc0211/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr/",
    ("PHerc0257", "20250821151750"): "s3://vesuvius-challenge-open-data/PHerc0257/volumes/20250821151750-9.362um-1.2m-113keV-masked.zarr/",
    ("PHerc0268", "20251110183117"): "s3://vesuvius-challenge-open-data/PHerc0268/volumes/20251110183117-8.640um-1.2m-116keV-masked.zarr/",
    ("PHerc0358", "20250821151737"): "s3://vesuvius-challenge-open-data/PHerc0358/volumes/20250821151737-9.362um-1.2m-113keV-masked.zarr/",
    ("PHerc0483A", "20250521140913"): "s3://vesuvius-challenge-open-data/PHerc0483A/volumes/20250521140913-8.640um-1.2m-116keV-masked.zarr/",
    ("PHerc0483B", "20251124083638"): "s3://vesuvius-challenge-open-data/PHerc0483B/volumes/20251124083638-8.640um-1.2m-116keV-masked.zarr/",
    ("PHerc0490A", "20250521151210"): "s3://vesuvius-challenge-open-data/PHerc0490A/volumes/20250521151210-8.640um-1.2m-116keV-masked.zarr/",
    ("PHerc0490B", "20250521151215"): "s3://vesuvius-challenge-open-data/PHerc0490B/volumes/20250521151215-8.640um-1.2m-116keV-masked.zarr/",
    ("PHerc0800", "20250521135224"): "s3://vesuvius-challenge-open-data/PHerc0800/volumes/20250521135224-8.640um-1.2m-116keV-masked.zarr/",
    ("PHerc0813", "20250821151723"): "s3://vesuvius-challenge-open-data/PHerc0813/volumes/20250821151723-9.362um-1.2m-113keV-masked.zarr/",
    ("PHerc0826", "20250821151701"): "s3://vesuvius-challenge-open-data/PHerc0826/volumes/20250821151701-9.362um-1.2m-113keV-masked.zarr/",
    ("PHerc0846A", "20250728152254"): "s3://vesuvius-challenge-open-data/PHerc0846A/volumes/20250728152254-9.362um-1.2m-113keV-masked.zarr/",
    ("PHerc0846B", "20250804142305"): "s3://vesuvius-challenge-open-data/PHerc0846B/volumes/20250804142305-9.362um-1.2m-113keV-masked.zarr/",
    ("PHerc1203", "20250820131727"): "s3://vesuvius-challenge-open-data/PHerc1203/volumes/20250820131727-9.362um-1.2m-113keV-masked.zarr/",
    ("PHerc1218", "20250521120456"): "s3://vesuvius-challenge-open-data/PHerc1218/volumes/20250521120456-8.640um-1.2m-116keV-masked.zarr/",
    ("PHerc1447", "20250521151220"): "s3://vesuvius-challenge-open-data/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr/",
    ("PHerc1545", "20250821151648"): "s3://vesuvius-challenge-open-data/PHerc1545/volumes/20250821151648-9.362um-1.2m-113keV-masked.zarr/",
}

_ELIGIBLE_BY_TRACK: dict[str, dict[str, str]] = {
    "first_letters": FIRST_LETTERS_ELIGIBLE_VOLUMES,
    "grand_prize": GRAND_PRIZE_ELIGIBLE_VOLUMES,
}


def validate_prize_volume(sample_id: str, volume_id: str, track: PrizeTrack) -> None:
    """Raise ``ValueError`` unless ``(sample_id, volume_id)`` is the eligible volume for ``track``.

    Call this before spending compute on, or reporting results for, a prize attempt. It checks
    volume eligibility only (as of ``PRIZE_LISTS_VERIFIED``), not the rest of the prize rules.
    """
    if track not in _ELIGIBLE_BY_TRACK:
        raise ValueError(f"Unknown prize track {track!r}; expected one of {get_args(PrizeTrack)}.")
    sample_id, volume_id = str(sample_id), str(volume_id)
    eligible = _ELIGIBLE_BY_TRACK[track]
    label = track.replace("_", " ")
    as_of = f"(per {PRIZE_LISTS_SOURCE}, verified {PRIZE_LISTS_VERIFIED})"

    higher_res_um = HIGHER_RES_NON_PRIZE_VOLUMES.get((sample_id, volume_id))
    if higher_res_um is not None:
        allowed = eligible.get(sample_id)
        hint = f"use volume {allowed}" if allowed else f"{sample_id} has no {label} volume"
        raise ValueError(
            f"{sample_id} volume {volume_id} is a {higher_res_um} um higher-resolution rescan, "
            f"not a prize volume: {hint}. Grand Prize rules forbid data derived from "
            f"higher-resolution scans of the submitted scroll volume {as_of}."
        )
    if sample_id not in eligible:
        if track == "first_letters" and sample_id in CLAIMED_RECENT_FIRST_LETTERS:
            reason = "its First Letters have already been found (claimed)"
        elif track == "first_letters" and sample_id in GRAND_PRIZE_ELIGIBLE_VOLUMES:
            reason = "it is eligible for the Grand Prize only"
        elif track == "grand_prize" and sample_id in FIRST_LETTERS_ELIGIBLE_VOLUMES:
            reason = "it is eligible for First Letters only"
        else:
            reason = "it is not on the eligible list"
        raise ValueError(f"{sample_id} is not eligible for the {label} prize: {reason} {as_of}.")
    if eligible[sample_id] != volume_id:
        raise ValueError(
            f"{sample_id} volume {volume_id} is not the {label} volume; "
            f"the only eligible volume is {eligible[sample_id]} {as_of}."
        )


def eligible_volume_id(sample_id: str, track: PrizeTrack) -> str | None:
    """Return the single eligible volume ID for ``sample_id`` on ``track``, or ``None``."""
    if track not in _ELIGIBLE_BY_TRACK:
        raise ValueError(f"Unknown prize track {track!r}; expected one of {get_args(PrizeTrack)}.")
    return _ELIGIBLE_BY_TRACK[track].get(str(sample_id))


def validate_prize_uri(
    sample_id: str,
    volume_id: str,
    source_url: str,
    track: PrizeTrack,
) -> None:
    """Validate ``(sample_id, volume_id)`` eligibility and exact official CT OME-Zarr URL."""
    validate_prize_volume(sample_id, volume_id, track)
    url = str(source_url or "").strip().rstrip("/")
    official = PRIZE_ELIGIBLE_OME_ZARR_URLS.get((str(sample_id), str(volume_id)))
    if official is None:
        raise ValueError(
            f"{sample_id}/{volume_id}: no pinned official CT OME-Zarr URL on record"
        )
    if url != official.rstrip("/"):
        raise ValueError(
            f"{sample_id}/{volume_id}: resolved URI {source_url!r} does not match the official "
            f"CT OME-Zarr {official!r}"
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
    grand_prize_candidate: bool = False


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
                first_letters_candidate=sample_id in FIRST_LETTERS_ELIGIBLE_VOLUMES,
                has_aws_open_data=has_aws,
                has_surface_prediction=has_surf,
                primary_pixel_size_um=min(pixel_sizes) if pixel_sizes else None,
                volumes=volumes,
                grand_prize_candidate=sample_id in GRAND_PRIZE_ELIGIBLE_VOLUMES,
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
            "num_grand_prize_candidates": sum(1 for s in summaries if s.grand_prize_candidate),
            "prize_lists_verified": PRIZE_LISTS_VERIFIED,
            "catalog_path": str(out_path),
        },
    )
    return out_path


def load_or_fetch_catalog(config: StorageConfig, refresh: bool = False) -> list[ScrollSummary]:
    cached = config.data_root / "catalog" / "aws_catalog.json"
    if cached.exists() and not refresh:
        raw_list = json.loads(cached.read_text(encoding="utf-8"))
        # Prize flags are recomputed from the current lists: a cache written before a prize-list
        # update must not keep reporting stale eligibility.
        return [
            ScrollSummary(
                **{
                    **item,
                    "volumes": [VolumeEntry(**v) for v in item["volumes"]],
                    "first_letters_candidate": item["sample_id"] in FIRST_LETTERS_ELIGIBLE_VOLUMES,
                    "grand_prize_candidate": item["sample_id"] in GRAND_PRIZE_ELIGIBLE_VOLUMES,
                }
            )
            for item in raw_list
        ]
    raw_meta = fetch_live_metadata(config)
    summaries = parse_catalog(raw_meta)
    save_catalog(config, summaries, raw_metadata=raw_meta)
    return summaries
