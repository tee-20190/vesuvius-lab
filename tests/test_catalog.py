from __future__ import annotations

from vesuvius_lab.catalog import parse_catalog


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
    assert p125.has_aws_open_data is True
    assert p125.has_surface_prediction is True
    assert p125.num_segments == 0
    assert p125.volumes[0].ome_zarr_url == (
        "s3://vesuvius-challenge-open-data/PHerc0125/volumes/20250821151825-9.362um.zarr/"
    )

    p1667 = parsed[1]
    assert p1667.sample_id == "PHerc1667"
    assert p1667.first_letters_candidate is False
    assert p1667.has_aws_open_data is False
    assert p1667.num_segments == 2
