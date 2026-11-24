"""The inference-free coverage ceiling, on synthetic sheets with known answers (NumPy only)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from synthetic import make_mesh, plane_mesh

from vesuvius_lab import coverage_ceiling as cc
from vesuvius_lab.retrieval_eval import ReferenceSegmentGT

SEGMENT = "20990101000000-test"
ORIGIN = (500.0, 1000.0, 2000.0)  # x (the sheet normal), y (columns), z (rows)
PROTOCOL = {
    "z_range": None,
    "max_distance_vox": 8.0,
    "max_cell_spread": 4.0,
    "normal_convention": "col_cross_row",
    "pixel_convention": "node",
    "min_piece_area_cm2": 0.1,
    "min_matched_px": 500,
    "bbox_pad_vox": 16.0,
}


def reference(nodes: int = 9, *, supervised: list[tuple[slice, slice]] | None = None) -> ReferenceSegmentGT:
    """A flat reference sheet at stride 20 with optional supervised rectangles."""
    mesh = plane_mesh(nodes, nodes, 20.0, origin=ORIGIN)
    mask = np.zeros(mesh.pixel_shape, dtype=bool)
    for rows, cols in supervised or []:
        mask[rows, cols] = True
    return ReferenceSegmentGT(SEGMENT, mesh, np.zeros_like(mask), mask)


def piece(name: str, rows: int, cols: int, *, offset: float, dy: float = 0.0, dz: float = 0.0):
    """A stride-16 sheet parallel to the reference, ``offset`` voxels along its normal."""
    mesh = plane_mesh(rows, cols, 16.0, origin=(ORIGIN[0] + offset, ORIGIN[1] + dy, ORIGIN[2] + dz))
    return entry(name), mesh


def rotated_piece(name: str, nodes: int, *, offset: float, degrees: float, centre: tuple[float, float]):
    """A stride-16 sheet turned in its own plane about ``centre`` (y, z)."""
    angle = math.radians(degrees)
    i, j = np.meshgrid(np.arange(nodes), np.arange(nodes), indexing="ij")
    u = (j - (nodes - 1) / 2) * 16.0
    v = (i - (nodes - 1) / 2) * 16.0
    xyz = np.stack(
        [
            np.full(u.shape, ORIGIN[0] + offset),
            centre[0] + math.cos(angle) * u - math.sin(angle) * v,
            centre[1] + math.sin(angle) * u + math.cos(angle) * v,
        ]
    )
    return entry(name), make_mesh(xyz, 16.0)


def entry(name: str, area: float = 1.0) -> dict:
    return {"piece": name, "nominal_readable_cm2": area, "approx_area_cm2": area, "locked_core_cm2": area}


def spec(*, whole: float = 0.5, pooled: float = 0.5, per_patch: float = 0.35, patches=()) -> dict:
    return {
        "pass_fail_criteria": {
            "D1_dense_herculex_vs_published_u5": {"min_whole_u5_sheet_coverage": whole},
            "P1_sparse_u5_label_check": {
                "min_u5_supervised_coverage": pooled,
                "min_per_patch_coverage": per_patch,
                "required_patches": list(patches),
            },
        }
    }


def test_aligned_piece_within_tolerance_covers_the_whole_sheet() -> None:
    ref = reference(supervised=[(slice(20, 60), slice(20, 60))])
    report = cc.geometry_ceiling([piece("a", 11, 11, offset=3.0)], [ref], **PROTOCOL)

    ceiling = report["ceiling"]
    assert ceiling["whole_u5_valid_px"] == 161 * 161
    assert ceiling["whole_u5_sheet_coverage"] == pytest.approx(1.0, abs=1e-3)
    assert ceiling["u5_supervised_coverage"] == pytest.approx(1.0, abs=1e-3)
    assert ceiling["median_sheet_offset_vox"] == pytest.approx(3.0, abs=1e-3)
    assert report["pieces"]["streamed"] == 1
    assert report["node_profile"]["whole_u5_coverage_within_vox"]["3"] == pytest.approx(1.0)
    assert report["node_profile"]["whole_u5_coverage_within_vox"]["2"] == 0.0
    # The fitted sheet lies on the +x side; the reference normal convention decides the sign,
    # the magnitude is the offset.
    assert abs(report["node_profile"]["signed_offset_vox"]["p50"]) == pytest.approx(3.0, abs=1e-6)


def test_piece_beyond_the_tolerance_covers_nothing_and_floors_are_unreachable() -> None:
    ref = reference(supervised=[(slice(20, 60), slice(20, 60))])
    report = cc.geometry_ceiling([piece("far", 11, 11, offset=11.5)], [ref], **PROTOCOL)

    assert report["pieces"]["below_min_matched_px"] == 1
    assert report["ceiling"]["whole_u5_sheet_coverage"] == 0.0
    # The surface exists, 11.5 voxels away: the profile sees it, the frozen tolerance does not.
    profile = report["node_profile"]["whole_u5_coverage_within_vox"]
    assert profile["8"] == 0.0 and profile["12"] == pytest.approx(1.0)
    verdict = cc.judge_floors(report, spec(patches=["20990101000000_p1"]))
    assert verdict["verdict"] == cc.UNREACHABLE
    assert "D1.min_whole_u5_sheet_coverage" in verdict["unreachable"]
    assert "D1.min_whole_u5_sheet_coverage" in verdict["unreachable_closed"]


def test_filters_match_the_runner() -> None:
    ref = reference()
    small = (entry("small", area=0.05), plane_mesh(11, 11, 16.0, origin=(ORIGIN[0] + 1.0, *ORIGIN[1:])))
    elsewhere = piece("elsewhere", 11, 11, offset=1.0, dy=5000.0)
    sliver = piece("sliver", 2, 11, offset=1.0)  # 17 x 161 px matched < 500? no: 2737 px
    tiny = piece("tiny", 2, 2, offset=1.0)  # 17 x 17 = 289 px < 500
    report = cc.geometry_ceiling([small, elsewhere, sliver, tiny], [ref], **PROTOCOL)

    counts = report["pieces"]
    assert counts["listed"] == 4
    assert counts["below_min_area"] == 1
    assert counts["outside_reference_boxes"] == 1
    assert counts["below_min_matched_px"] == 1
    assert [r["piece"] for r in report["piece_records"]] == ["sliver"]


def test_partial_cover_and_named_patch_floors() -> None:
    # Two supervised patches: columns 10-50 (left) and 110-150 (right). The piece covers the
    # left 97 of 161 columns only.
    ref = reference(
        supervised=[(slice(40, 100), slice(10, 50)), (slice(40, 100), slice(110, 150))]
    )
    report = cc.geometry_ceiling([piece("left", 11, 7, offset=2.0)], [ref], **PROTOCOL)

    ceiling = report["ceiling"]
    assert ceiling["whole_u5_sheet_coverage"] == pytest.approx(97 / 161, abs=1e-3)
    assert ceiling["u5_supervised_coverage"] == pytest.approx(0.5, abs=1e-3)
    assert ceiling["per_patch"]["20990101000000_p1"]["patch_coverage"] == pytest.approx(1.0)
    assert ceiling["per_patch"]["20990101000000_p2"]["patch_coverage"] == 0.0

    patches = ["20990101000000_p1", "20990101000000_p2"]
    verdict = cc.judge_floors(report, spec(whole=0.5, pooled=0.5, patches=patches))
    assert verdict["verdict"] == cc.UNREACHABLE
    assert verdict["unreachable"] == ["P1.min_per_patch_coverage[20990101000000_p2]"]
    assert cc.judge_floors(report, spec(patches=patches[:1]))["verdict"] == cc.REACHABLE
    # A required patch the reference does not contain can never be reached.
    missing = cc.judge_floors(report, spec(patches=["20990101000000_p9"]))
    assert missing["verdict"] == cc.UNREACHABLE


def test_z_range_restricts_the_denominator() -> None:
    ref = reference()
    protocol = {**PROTOCOL, "z_range": (ORIGIN[2] + 40.0, ORIGIN[2] + 99.0)}
    report = cc.geometry_ceiling([piece("a", 11, 11, offset=1.0)], [ref], **protocol)

    assert report["ceiling"]["whole_u5_valid_px"] == 60 * 161
    assert report["ceiling"]["whole_u5_sheet_coverage"] == pytest.approx(1.0, abs=1e-3)


def test_result_does_not_depend_on_piece_order() -> None:
    def run(order: list[int]) -> dict:
        pieces = [
            piece("b-near", 11, 11, offset=1.0),
            piece("a-far", 11, 8, offset=5.0),
            piece("c-right", 11, 6, offset=3.0, dy=80.0),
        ]
        ref = reference(supervised=[(slice(20, 140), slice(20, 140))])
        report = cc.geometry_ceiling([pieces[k] for k in order], [ref], **PROTOCOL)
        report.pop("_evaluator")
        return report

    assert run([0, 1, 2]) == run([2, 1, 0])


def test_rotated_piece_leaves_rounding_holes_that_closing_and_nodes_recover() -> None:
    ref = reference(nodes=41, supervised=[(slice(300, 500), slice(300, 500))])  # 801 x 801 px
    centre = (ORIGIN[1] + 400.0, ORIGIN[2] + 400.0)
    report = cc.geometry_ceiling(
        [rotated_piece("turned", 73, offset=2.0, degrees=30.0, centre=centre)], [ref], **PROTOCOL
    )

    holes = report["splat_holes"]["whole_u5"]
    # Rounding a lattice turned by 30 degrees onto a lattice of the same pitch leaves
    # 2 (1 - cos 30)(1 - sin 30) = 13.4% of the target pixels without a source pixel.
    expected = 2 * (1 - math.cos(math.radians(30))) * (1 - math.sin(math.radians(30)))
    lost = 1 - holes["splat"] / holes["closed_3px"]
    assert lost == pytest.approx(expected, abs=0.02)
    assert holes["closed_5px"] == pytest.approx(holes["closed_3px"], abs=0.005)
    assert report["ceiling"]["whole_u5_sheet_coverage"] == holes["splat"]
    # The piece really covers the whole sheet: every reference node has it 2 voxels away.
    assert report["node_profile"]["whole_u5_coverage_within_vox"]["8"] == pytest.approx(1.0)
    assert holes["closed_3px"] > 0.85

    # A floor between the two counts is out of reach only because of how coverage is counted.
    between = (holes["splat"] + holes["closed_3px"]) / 2
    verdict = cc.judge_floors(report, spec(whole=between, pooled=0.0, per_patch=0.0))
    assert verdict["verdict"] == cc.UNREACHABLE_AS_COUNTED
    assert verdict["unreachable"] == ["D1.min_whole_u5_sheet_coverage"]
    assert verdict["unreachable_closed"] == []
    assert cc.judge_floors(report, spec(whole=0.99, pooled=0.0))["verdict"] == cc.UNREACHABLE
