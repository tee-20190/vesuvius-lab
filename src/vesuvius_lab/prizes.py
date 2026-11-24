"""Current competition eligibility. Historical benchmark code imports its pinned catalog."""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from . import catalog
from .catalog import GRAND_PRIZE_ELIGIBLE_VOLUMES, PRIZE_LISTS_SOURCE, PrizeTrack, ScrollSummary
from .storage import StorageConfig, ensure_data_dirs, write_receipt

PRIZE_LISTS_VERIFIED = "2026-11-24"
# https://scrollprize.org/winners records the awards for both halves on November 24.
_AWARDED_SINCE_CATALOG = frozenset({"PHerc0846A", "PHerc0846B"})
CLAIMED_RECENT_FIRST_LETTERS = catalog.CLAIMED_RECENT_FIRST_LETTERS | _AWARDED_SINCE_CATALOG
FIRST_LETTERS_ELIGIBLE_VOLUMES = {
    sample: volume for sample, volume in catalog.FIRST_LETTERS_ELIGIBLE_VOLUMES.items()
    if sample not in CLAIMED_RECENT_FIRST_LETTERS
}
PRIZE_ELIGIBLE_OME_ZARR_URLS = {
    pair: catalog.PRIZE_ELIGIBLE_OME_ZARR_URLS[pair]
    for pair in FIRST_LETTERS_ELIGIBLE_VOLUMES.items() | GRAND_PRIZE_ELIGIBLE_VOLUMES.items()
}


def eligible_volume_id(sample_id: str, track: PrizeTrack) -> str | None:
    if track == "first_letters":
        return FIRST_LETTERS_ELIGIBLE_VOLUMES.get(str(sample_id))
    return catalog.eligible_volume_id(sample_id, track)


def validate_prize_volume(sample_id: str, volume_id: str, track: PrizeTrack) -> None:
    eligible = eligible_volume_id(sample_id, track)
    label = track.replace("_", " ")
    source = f"(per {PRIZE_LISTS_SOURCE}, verified {PRIZE_LISTS_VERIFIED})"
    higher_res = catalog.HIGHER_RES_NON_PRIZE_VOLUMES.get((sample_id, str(volume_id)))
    if higher_res is not None:
        hint = f"use volume {eligible}" if eligible else f"{sample_id} has no {label} volume"
        raise ValueError(
            f"{sample_id} volume {volume_id} is a {higher_res} um higher-resolution rescan. "
            f"{hint} {source}."
        )
    if eligible is None:
        reason = "it is not on the eligible list"
        if track == "first_letters" and sample_id in CLAIMED_RECENT_FIRST_LETTERS:
            reason = "its First Letters have already been found (claimed)"
        elif sample_id in GRAND_PRIZE_ELIGIBLE_VOLUMES:
            reason = "it is eligible for the Grand Prize only"
        elif sample_id in FIRST_LETTERS_ELIGIBLE_VOLUMES:
            reason = "it is eligible for First Letters only"
        raise ValueError(f"{sample_id} is not eligible for the {label} prize: {reason} {source}.")
    if str(volume_id) != eligible:
        raise ValueError(f"{sample_id} on {label}: the only eligible volume is {eligible} {source}.")


def validate_prize_uri(sample_id: str, volume_id: str, source_url: str, track: PrizeTrack) -> None:
    validate_prize_volume(sample_id, volume_id, track)
    catalog.validate_prize_uri(sample_id, volume_id, source_url, track)


def _classify(summaries: list[ScrollSummary]) -> list[ScrollSummary]:
    return [
        replace(
            scroll,
            first_letters_candidate=scroll.sample_id in FIRST_LETTERS_ELIGIBLE_VOLUMES,
            grand_prize_candidate=scroll.sample_id in GRAND_PRIZE_ELIGIBLE_VOLUMES,
        )
        for scroll in summaries
    ]


def parse_catalog(raw_metadata: dict[str, Any]) -> list[ScrollSummary]:
    return _classify(catalog.parse_catalog(raw_metadata))


def save_catalog(
    config: StorageConfig, summaries: list[ScrollSummary], raw_metadata: dict[str, Any]
) -> Path:
    folder = ensure_data_dirs(config)["catalog"]
    path = folder / "aws_catalog.json"
    path.write_text(json.dumps([asdict(s) for s in summaries], indent=2), encoding="utf-8")
    (folder / "metadata_raw.json").write_text(json.dumps(raw_metadata, indent=2), encoding="utf-8")
    write_receipt(
        folder / "aws_catalog.receipt.json",
        {
            "source_url": config.metadata_url,
            "num_samples": len(summaries),
            "num_aws_open_data": sum(s.has_aws_open_data for s in summaries),
            "num_first_letters_candidates": sum(s.first_letters_candidate for s in summaries),
            "num_grand_prize_candidates": sum(s.grand_prize_candidate for s in summaries),
            "prize_lists_verified": PRIZE_LISTS_VERIFIED,
            "catalog_path": str(path),
        },
    )
    return path


def load_or_fetch_catalog(config: StorageConfig, refresh: bool = False) -> list[ScrollSummary]:
    if not refresh and (config.data_root / "catalog" / "aws_catalog.json").is_file():
        return _classify(catalog.load_or_fetch_catalog(config))
    raw = catalog.fetch_live_metadata(config)
    summaries = parse_catalog(raw)
    save_catalog(config, summaries, raw)
    return summaries
