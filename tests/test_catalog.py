from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from vesuvius_lab import cli
from vesuvius_lab.catalog import HIGHER_RES_NON_PRIZE_VOLUMES, ScrollSummary, VolumeEntry
from vesuvius_lab.prizes import (
    CLAIMED_RECENT_FIRST_LETTERS,
    FIRST_LETTERS_ELIGIBLE_VOLUMES,
    GRAND_PRIZE_ELIGIBLE_VOLUMES,
    PRIZE_ELIGIBLE_OME_ZARR_URLS,
    eligible_volume_id,
    load_or_fetch_catalog,
    parse_catalog,
    validate_prize_uri,
    validate_prize_volume,
)
from vesuvius_lab.storage import StorageConfig, load_storage_config
from vesuvius_lab.stream import _pick_aws_volume


def test_parse_catalog_identifies_first_letters_and_aws_origins() -> None:
    sample_meta = {
        "samples": {
            "PHerc0125": {
                "sample": {"properties": {"type": "scroll"}},
                "scans": {"20250720091415": {}},
                "segments": {},
                "volumes": {
                    "20250821151825": {
                        "scan_id": "20250720091415",
                        "properties": {
                            "license": {"name": "CC BY-NC 4.0"},
                            "pixel_size_um": 9.362,
                            "energy_keV": 113.0,
                        },
                        "data": [
                            {
                                "type": "ome-zarr",
                                "origins": [
                                    {
                                        "path": "PHerc0125/volumes/20250821151825-9.362um.zarr/",
                                        "access_roots": [
                                            {"url": "s3://vesuvius-challenge-open-data"}
                                        ],
                                    }
                                ],
                            },
                            {
                                "type": "surface-prediction-zarr",
                                "origins": [
                                    {
                                        "path": "PHerc0125/representations/predictions/surfaces/m7.zarr/",
                                        "access_roots": [
                                            {"url": "s3://vesuvius-challenge-open-data"}
                                        ],
                                    }
                                ],
                            },
                        ],
                    }
                },
            },
            "PHerc1667": {
                "sample": {"properties": {"type": "scroll"}},
                "scans": {"20231107190228": {}},
                "segments": {"seg1": {}, "seg2": {}},
                "volumes": {
                    "20231107190228": {
                        "scan_id": "20231107190228",
                        "properties": {
                            "license": {"name": "EduceLab Data License"},
                            "pixel_size_um": 3.24,
                            "energy_keV": 88.0,
                        },
                        "data": [
                            {
                                "type": "ome-zarr",
                                "origins": [
                                    {
                                        "path": "samples/PHerc1667/volumes/vol.zarr/",
                                        "access_roots": [{"url": "https://data.aws.ash2txt.org"}],
                                    }
                                ],
                            }
                        ],
                    }
                },
            },
        }
    }

    parsed = parse_catalog(sample_meta)
    assert len(parsed) == 2

    p125 = parsed[0]
    assert p125.sample_id == "PHerc0125"
    assert p125.first_letters_candidate is True
    assert p125.grand_prize_candidate is True
    assert p125.has_aws_open_data is True
    assert p125.has_surface_prediction is True
    assert p125.num_segments == 0
    assert p125.volumes[0].ome_zarr_url == (
        "s3://vesuvius-challenge-open-data/PHerc0125/volumes/20250821151825-9.362um.zarr/"
    )

    p1667 = parsed[1]
    assert p1667.sample_id == "PHerc1667"
    assert p1667.first_letters_candidate is False
    assert p1667.grand_prize_candidate is False
    assert p1667.has_aws_open_data is False
    assert p1667.num_segments == 2


def test_prize_lists_match_live_page_counts_and_relationships() -> None:
    assert len(FIRST_LETTERS_ELIGIBLE_VOLUMES) == 17
    assert len(GRAND_PRIZE_ELIGIBLE_VOLUMES) == 13
    grand_only = set(GRAND_PRIZE_ELIGIBLE_VOLUMES) - set(FIRST_LETTERS_ELIGIBLE_VOLUMES)
    assert grand_only == {"PHerc0211", "PHerc1447"}
    shared = set(GRAND_PRIZE_ELIGIBLE_VOLUMES) & set(FIRST_LETTERS_ELIGIBLE_VOLUMES)
    assert len(shared) == 11
    # A scroll on both lists is eligible through the same volume.
    for sample_id in shared:
        assert FIRST_LETTERS_ELIGIBLE_VOLUMES[sample_id] == GRAND_PRIZE_ELIGIBLE_VOLUMES[sample_id]
    assert FIRST_LETTERS_ELIGIBLE_VOLUMES["PHerc1203"] == "20250820131727"
    assert FIRST_LETTERS_ELIGIBLE_VOLUMES["PHerc0483B"] == "20251124083638"
    assert GRAND_PRIZE_ELIGIBLE_VOLUMES["PHerc0211"] == "20250821151803"
    assert GRAND_PRIZE_ELIGIBLE_VOLUMES["PHerc1447"] == "20250521151220"
    assert CLAIMED_RECENT_FIRST_LETTERS == {
        "PHerc0211", "PHerc0306B", "PHerc0343", "PHerc0846A", "PHerc0846B"
    }
    assert set(PRIZE_ELIGIBLE_OME_ZARR_URLS) == (
        set(FIRST_LETTERS_ELIGIBLE_VOLUMES.items()) | set(GRAND_PRIZE_ELIGIBLE_VOLUMES.items())
    )
    assert not CLAIMED_RECENT_FIRST_LETTERS & set(FIRST_LETTERS_ELIGIBLE_VOLUMES)
    for volume_id in (*FIRST_LETTERS_ELIGIBLE_VOLUMES.values(), *GRAND_PRIZE_ELIGIBLE_VOLUMES.values()):
        assert len(volume_id) == 14 and volume_id.isdigit()
    # No higher-resolution rescan may ever be listed as a prize volume.
    for sample_id, volume_id in HIGHER_RES_NON_PRIZE_VOLUMES:
        assert FIRST_LETTERS_ELIGIBLE_VOLUMES.get(sample_id) != volume_id
        assert GRAND_PRIZE_ELIGIBLE_VOLUMES.get(sample_id) != volume_id


def test_validate_prize_volume_accepts_every_listed_pair() -> None:
    for sample_id, volume_id in FIRST_LETTERS_ELIGIBLE_VOLUMES.items():
        validate_prize_volume(sample_id, volume_id, "first_letters")
    for sample_id, volume_id in GRAND_PRIZE_ELIGIBLE_VOLUMES.items():
        validate_prize_volume(sample_id, volume_id, "grand_prize")


@pytest.mark.parametrize(
    ("sample_id", "volume_id", "track", "message"),
    [
        # 2.403 um rescans are never prize volumes, on either track.
        ("PHerc1203", "20260319130212", "grand_prize", r"2\.403 um higher-resolution rescan"),
        ("PHerc1203", "20260319130212", "first_letters", r"use volume 20250820131727"),
        ("PHerc0846A", "20260319102732", "first_letters", r"PHerc0846A has no first letters volume"),
        ("PHerc0846A", "20260319102732", "grand_prize", r"PHerc0846A has no grand prize volume"),
        # PHerc1447 and PHerc0211 are Grand Prize only.
        ("PHerc1447", "20250521151220", "first_letters", "Grand Prize only"),
        ("PHerc0211", "20250821151803", "first_letters", "already been found"),
        ("PHerc0343", "20250521140437", "first_letters", "already been found"),
        ("PHerc0306B", "20250521133212", "first_letters", "already been found"),
        ("PHerc0846A", "20250728152254", "first_letters", "already been found"),
        ("PHerc0846B", "20250804142305", "first_letters", "already been found"),
        # First Letters only scrolls are not Grand Prize targets.
        ("PHerc0175A", "20250521115057", "grand_prize", "First Letters only"),
        # Right scroll, wrong volume.
        ("PHerc0125", "20250821151635", "first_letters", "only eligible volume is 20250821151825"),
        # Not a prize scroll at all.
        ("PHerc0841", "20250821151531", "first_letters", "not on the eligible list"),
        ("PHerc1667", "20231107190228", "grand_prize", "not on the eligible list"),
    ],
)
def test_validate_prize_volume_rejects_ineligible(
    sample_id: str, volume_id: str, track: str, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        validate_prize_volume(sample_id, volume_id, track)  # type: ignore[arg-type]


def test_validate_prize_volume_rejects_unknown_track() -> None:
    with pytest.raises(ValueError, match="Unknown prize track"):
        validate_prize_volume("PHerc0125", "20250821151825", "monthly")  # type: ignore[arg-type]


def test_cached_catalog_prize_flags_are_recomputed(tmp_path: Path) -> None:
    """A cache written under an older prize list must not keep reporting stale eligibility."""
    cfg = StorageConfig(
        data_root=tmp_path,
        min_c_drive_free_gb=0.0,
        min_data_drive_free_gb=0.0,
        aws_open_data_bucket="vesuvius-challenge-open-data",
        aws_open_data_http_base="https://vesuvius-challenge-open-data.s3.amazonaws.com",
        aws_region="us-east-1",
        metadata_url="https://example.invalid/metadata.min.json",
    )

    def cached(sample_id: str, stale_first_letters: bool) -> dict:
        return {
            "sample_id": sample_id,
            "sample_type": "scroll",
            "num_scans": 1,
            "num_volumes": 0,
            "num_segments": 0,
            "first_letters_candidate": stale_first_letters,
            "has_aws_open_data": True,
            "has_surface_prediction": False,
            "primary_pixel_size_um": None,
            "volumes": [],
        }  # written before grand_prize_candidate existed

    (tmp_path / "catalog").mkdir()
    (tmp_path / "catalog" / "aws_catalog.json").write_text(
        json.dumps([cached("PHerc1447", True), cached("PHerc0175A", False), cached("PHerc0846A", True)]),
        encoding="utf-8",
    )
    by_id = {s.sample_id: s for s in load_or_fetch_catalog(cfg)}
    assert by_id["PHerc1447"].first_letters_candidate is False
    assert by_id["PHerc1447"].grand_prize_candidate is True
    assert by_id["PHerc0175A"].first_letters_candidate is True
    assert by_id["PHerc0175A"].grand_prize_candidate is False
    assert by_id["PHerc0846A"].first_letters_candidate is False
    assert by_id["PHerc0846A"].grand_prize_candidate is False


def test_cli_uses_current_prize_list_for_checks_and_saved_catalog(tmp_path, monkeypatch, capsys):
    cfg = replace(load_storage_config(), data_root=tmp_path, min_c_drive_free_gb=0, min_data_drive_free_gb=0)
    raw = {"samples": {"PHerc0813": {}, "PHerc0846A": {}, "PHerc0846B": {}}}
    monkeypatch.setattr(cli, "load_storage_config", lambda: cfg)
    monkeypatch.setattr(cli, "fetch_live_metadata", lambda config: raw)
    assert cli.main(["catalog", "--save", "--first-letters-only"]) == 0
    shown = capsys.readouterr().out
    assert "PHerc0813" in shown and "PHerc0846" not in shown
    receipt = json.loads((tmp_path / "catalog/aws_catalog.receipt.json").read_bytes())
    assert receipt["prize_lists_verified"] == "2026-11-24"
    assert receipt["num_first_letters_candidates"] == 1
    assert cli.main(["inspect", "PHerc0846B"]) == 0
    assert json.loads(capsys.readouterr().out)["first_letters_candidate"] is False
    assert cli.main(["prize-check", "PHerc0846A", "20250728152254", "--track", "first_letters"]) == 2
    assert "already been found" in capsys.readouterr().err
    assert cli.main(["prize-check", "PHerc0813", "20250821151723", "--track", "first_letters"]) == 0


def test_preview_volume_selection_enforces_prize_track_and_avoids_rescan() -> None:
    rescan = VolumeEntry(
        volume_id="20260319130212",
        scan_id="scan_hi",
        pixel_size_um=2.403,
        energy_kev=77.0,
        license_name="CC BY-NC 4.0",
        ome_zarr_url="s3://vesuvius-challenge-open-data/PHerc1203/volumes/20260319130212-2.403um.zarr/",
        ome_zarr_path="PHerc1203/volumes/20260319130212-2.403um.zarr/",
        surface_prediction_url=None,
        surface_prediction_path=None,
    )
    eligible = VolumeEntry(
        volume_id="20250820131727",
        scan_id="scan_9um",
        pixel_size_um=9.362,
        energy_kev=113.0,
        license_name="CC BY-NC 4.0",
        ome_zarr_url=(
            "s3://vesuvius-challenge-open-data/PHerc1203/volumes/"
            "20250820131727-9.362um-1.2m-113keV-masked.zarr/"
        ),
        ome_zarr_path="PHerc1203/volumes/20250820131727-9.362um-1.2m-113keV-masked.zarr/",
        surface_prediction_url=None,
        surface_prediction_path=None,
    )
    # Put the 2.403 um rescan FIRST (simulating a reordered cache).
    scroll = ScrollSummary(
        sample_id="PHerc1203",
        sample_type="scroll",
        num_scans=2,
        num_volumes=2,
        num_segments=0,
        first_letters_candidate=True,
        has_aws_open_data=True,
        has_surface_prediction=False,
        primary_pixel_size_um=2.403,
        volumes=[rescan, eligible],
        grand_prize_candidate=True,
    )
    assert eligible_volume_id("PHerc1203", "first_letters") == "20250820131727"
    # Even without --prize-track, default selection avoids the 2.403 um rescan.
    assert _pick_aws_volume(scroll).volume_id == "20250820131727"
    # With --prize-track, selecting the eligible volume succeeds...
    assert _pick_aws_volume(scroll, prize_track="first_letters").volume_id == "20250820131727"
    # ...while explicitly requesting the 2.403 um rescan is rejected.
    with pytest.raises(ValueError, match=r"2\.403 um higher-resolution rescan"):
        _pick_aws_volume(scroll, volume_id="20260319130212", prize_track="grand_prize")
    # validate_prize_uri catches a URI mismatch even if volume_id looks right.
    with pytest.raises(ValueError, match="does not match the official CT OME-Zarr"):
        validate_prize_uri(
            "PHerc1203",
            "20250820131727",
            "s3://vesuvius-challenge-open-data/PHerc1203/volumes/20260319130212-2.403um.zarr/",
            "grand_prize",
        )
    # Surface-prediction Zarr is rejected as a prize CT OME-Zarr source even with matching volume ID.
    with pytest.raises(ValueError, match="does not match the official CT OME-Zarr"):
        validate_prize_uri(
            "PHerc1203",
            "20250820131727",
            "s3://vesuvius-challenge-open-data/PHerc1203/representations/predictions/surfaces/"
            "20250820131727-surface-m7-L0-th0.2.zarr/",
            "first_letters",
        )
    # Unlisted CT-looking URL in a tampered cache is also rejected.
    tampered = VolumeEntry(
        **{
            **eligible.__dict__,
            "ome_zarr_url": "s3://vesuvius-challenge-open-data/PHerc1203/volumes/20250820131727-unlisted.zarr/",
        }
    )
    tampered_scroll = ScrollSummary(**{**scroll.__dict__, "volumes": [tampered]})
    with pytest.raises(ValueError, match="does not match the official CT OME-Zarr"):
        _pick_aws_volume(tampered_scroll, prize_track="first_letters")
