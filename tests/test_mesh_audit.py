"""3D area and distortion over honest faces: invalid, seam and duplicate faces are excluded."""

from __future__ import annotations

import numpy as np
import pytest
from synthetic import cylinder_mesh, make_mesh, plane_mesh

from vesuvius_lab import mesh_audit as audit
from vesuvius_lab import tifxyz

VOXEL_UM = 9.362
SEAM = {"max_edge_deviation_vox": 6.0, "min_edge_ratio": 0.5, "max_edge_ratio": 1.5}
CM2_PER_VOXEL2 = (VOXEL_UM * 1e-4) ** 2


def run(mesh, duplicate=None):
    seam_rows, seam_cols = audit.seam_edges(mesh, **SEAM)
    return audit.audit_mesh(
        mesh, voxel_um=VOXEL_UM, seam_rows=seam_rows, seam_cols=seam_cols, duplicate=duplicate
    )


def test_flat_isometric_mesh_has_exact_area_and_unit_distortion():
    report, counted = run(plane_mesh(9, 11, 16))
    assert counted.all() and report["faces"]["counted"] == 80 and report["faces"]["seam_jump"] == 0
    assert report["area_cm2"]["counted"] == pytest.approx(80 * 256 * CM2_PER_VOXEL2)
    distortion = report["distortion"]
    assert distortion["voxels_per_pixel_along_rows"] == pytest.approx([1.0, 1.0, 1.0])
    assert distortion["voxels_per_pixel_along_cols"] == pytest.approx([1.0, 1.0, 1.0])
    assert distortion["area_ratio"] == pytest.approx([1.0, 1.0, 1.0])
    assert distortion["share_all_edges_within_10pct"] == 1.0
    assert report["area_cm2"]["counted_all_nodes_locked"] == report["area_cm2"]["counted"]


def test_stretched_mesh_reports_its_real_spacing_not_its_nominal_one():
    # Nodes 18.9 voxels apart along the rows on a grid that claims a 16-voxel stride: the
    # 1.18 voxels-per-pixel stretch Sprint 3A's polar grids had.
    mesh = plane_mesh(9, 11, 16)
    xyz = mesh.xyz.copy()
    xyz[2] = 30 + np.arange(9)[:, None] * 18.9
    report, counted = run(make_mesh(xyz, 16))
    assert counted.all()
    assert report["distortion"]["voxels_per_pixel_along_rows"] == pytest.approx([1.18125] * 3, rel=1e-4)
    assert report["distortion"]["voxels_per_pixel_along_cols"] == pytest.approx([1.0] * 3)
    assert report["distortion"]["share_all_edges_within_10pct"] == 0.0
    assert report["area_cm2"]["counted"] == pytest.approx(80 * 16 * 18.9 * CM2_PER_VOXEL2, rel=1e-5)


def test_invalid_faces_are_excluded():
    mesh = plane_mesh(9, 11, 16)
    valid = mesh.valid.copy()
    valid[4, 5] = False
    report, counted = run(make_mesh(mesh.xyz, 16, valid=valid))
    assert report["faces"]["invalid"] == 4 and report["faces"]["counted"] == 76
    assert not counted[3:5, 4:6].any()
    assert report["area_cm2"]["counted"] == pytest.approx(76 * 256 * CM2_PER_VOXEL2)


def test_a_jump_to_another_sheet_is_a_seam_and_its_faces_are_excluded():
    mesh = plane_mesh(9, 11, 16)
    xyz = mesh.xyz.copy()
    xyz[0, :, 6:] += 25.0  # the right part sits 25 voxels off the sheet plane: another winding
    jumped = make_mesh(xyz, 16)
    seam_rows, seam_cols = audit.seam_edges(jumped, **SEAM)
    assert seam_cols[:, 5].all() and seam_cols.sum() == 9 and not seam_rows.any()
    report, counted = run(jumped)
    assert report["faces"]["seam_jump"] == 8 and not counted[:, 5].any()
    assert counted[:, :5].all() and counted[:, 6:].all()
    assert report["area_cm2"]["counted"] == pytest.approx(72 * 256 * CM2_PER_VOXEL2)
    assert report["area_cm2"]["excluded_seam_jump"] > 0


def test_curvature_and_small_jitter_are_not_seams():
    curved = cylinder_mesh(200.0, 16, 8, 14)
    seam_rows, seam_cols = audit.seam_edges(curved, **SEAM)
    assert not seam_rows.any() and not seam_cols.any()
    rng = np.random.default_rng(0)
    jitter = curved.xyz + rng.uniform(-1.0, 1.0, size=curved.xyz.shape).astype(np.float32)
    seam_rows, seam_cols = audit.seam_edges(make_mesh(jitter, 16), **SEAM)
    assert not seam_rows.any() and not seam_cols.any()


def test_a_block_counts_only_the_faces_it_owns():
    block = plane_mesh(9, 11, 16, overlap=[2, 1, 0, 3], piece=1000007, source=7)
    owned = audit.owned_faces(block)
    assert owned.shape == (8, 10) and owned.sum() == 6 * 8
    assert not owned[:2].any() and owned[2:8, :8].all() and not owned[:, 8:].any()
    report, counted = run(block)
    assert report["faces"]["outside_owned_block"] == 80 - 48 and counted.sum() == 48
    assert audit.source_id(block) == ("None", "None", 7)
    assert audit.owned_faces(plane_mesh(4, 4, 16)).all()
    with pytest.raises(ValueError, match="does not fit"):
        audit.owned_faces(plane_mesh(4, 4, 16, overlap=[2, 2, 0, 0]))


def test_two_blocks_of_one_piece_count_every_face_exactly_once():
    whole = plane_mesh(12, 9, 16)
    # Cut at row 6 the way HerculeX does: each block carries 2 rows of its neighbour.
    upper = make_mesh(whole.xyz[:, :8], 16, overlap=[0, 2, 0, 0], source=3, piece=3)
    lower = make_mesh(whole.xyz[:, 4:], 16, overlap=[2, 0, 0, 0], source=3, piece=1000003)
    total = sum(run(mesh)[0]["faces"]["counted"] for mesh in (upper, lower))
    assert total == run(whole)[0]["faces"]["counted"] == 11 * 8


def test_duplicate_coverage_excludes_the_second_source_only():
    first = plane_mesh(7, 7, 16, source=1, piece=1)
    shifted = first.xyz.copy()
    shifted[1] += 5.0  # the same sheet region laid out 5 voxels along
    second = make_mesh(shifted, 16, source=2, piece=2)
    sibling = make_mesh(shifted, 16, source=1, piece=1000001)
    elsewhere = make_mesh(first.xyz + np.array([30.0, 0, 0], dtype=np.float32)[:, None, None], 16, source=4, piece=4)
    counted = [run(mesh)[1] for mesh in (first, second, sibling, elsewhere)]
    masks = audit.duplicate_coverage([first, second, sibling, elsewhere], counted, radius=8.0)
    assert not masks[0].any()  # first to claim the region keeps it
    assert masks[1].all()  # a different source covering it again is duplicate coverage
    assert not masks[2].any()  # a block of the same source overlaps by design
    assert not masks[3].any()  # a sheet 30 voxels away is another winding, not a duplicate
    report, final = run(second, duplicate=masks[1])
    assert not final.any() and report["faces"]["duplicate_coverage"] == 36
    assert report["area_cm2"]["counted"] == 0.0
    assert report["area_cm2"]["excluded_duplicate_coverage"] == pytest.approx(36 * 256 * CM2_PER_VOXEL2)


def test_covered_faces_uses_true_distance():
    centres = np.array([[100.0, 100.0, 100.0], [100.0, 100.0, 140.0]])
    others = np.array([[100.0, 107.9, 100.0], [100.0, 100.0, 149.0], [300.0, 300.0, 300.0]])
    assert audit.covered_faces(centres, others, 8.0).tolist() == [True, False]
    assert not audit.covered_faces(centres, np.zeros((0, 3)), 8.0).any()


def test_window_area_is_the_physical_footprint():
    mesh = plane_mesh(5, 5, 16)
    patch = tifxyz.pixel_surface(mesh, (0, 65), (0, 65), normal_convention="row_cross_col", pixel_convention="node")
    assert audit.window_area_cm2(patch.points, patch.valid, VOXEL_UM) == pytest.approx(64 * 64 * CM2_PER_VOXEL2)
    valid = patch.valid.copy()
    valid[:, :33] = False
    assert audit.window_area_cm2(patch.points, valid, VOXEL_UM) == pytest.approx(64 * 31 * CM2_PER_VOXEL2)
