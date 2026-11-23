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
    supports = audit.face_union([first, second, sibling, elsewhere], counted, 8.0, 0.95)
    # The sibling extends the first patch by 5 voxels in-plane. The second overlaps their union.
    areas = [(s.areas * s.fraction).sum() for s in supports]
    assert areas == pytest.approx([96 * 96, 0, 5 * 96, 96 * 96])
    seam_rows, seam_cols = audit.seam_edges(second, **SEAM)
    report, final = audit.audit_mesh(
        second, voxel_um=VOXEL_UM, seam_rows=seam_rows, seam_cols=seam_cols, support=supports[1]
    )
    assert not final.any() and report["faces"]["duplicate_coverage"] == 36
    assert report["area_cm2"]["counted"] == 0.0
    assert report["area_cm2"]["excluded_duplicate_coverage"] == pytest.approx(
        36 * 256 * CM2_PER_VOXEL2
    )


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


def test_shifted_stride16_geometry_has_exact_order_invariant_union():
    a = plane_mesh(17, 17, 16, source=1)
    b = plane_mesh(17, 17, 16, origin=(10, 28, 38), source=2)
    for meshes in ([a, b], [b, a]):
        supports = audit.face_union(meshes, [run(m)[1] for m in meshes], 8, 0.95)
        assert sum((s.areas * s.fraction).sum() for s in supports) == pytest.approx(69568)
        assert sum(
            s.window_area((0, 0), np.ones((257, 257), bool), 16) for s in supports
        ) == pytest.approx(69568)


@pytest.mark.parametrize(("distance", "expected"), [(1, 256), (8, 256), (9, 512)])
def test_parallel_faces_near_the_normal_distance_boundary(distance, expected):
    patches = [plane_mesh(2, 2, 16, source=1),
               plane_mesh(2, 2, 16, origin=(10 + distance, 20, 30), source=2)]
    for order in (patches, patches[::-1]):
        supports = audit.face_union(order, [run(mesh)[1] for mesh in order], 8, 0.95)
        assert sum((s.areas * s.fraction).sum() for s in supports) == pytest.approx(expected)


def test_neighbour_within_one_voxel_is_found_in_both_orders():
    others = np.array([[0.0, 0.0, 0.0], [7.0, 7.0, 7.0]])
    for points in (others, others[::-1]):
        assert audit.covered_faces(np.array([[8.0, 7.0, 7.0]]), points, 8).item()


def test_seven_stepped_plane_seams_excluded_from_panel_area_and_scoring():
    plane = plane_mesh(8, 8, 16)
    xyz = plane.xyz.copy()
    xyz[0, :, 4:] += 20
    mesh = make_mesh(xyz, 16)
    report, counted = run(mesh)
    support = audit.face_union([mesh], [counted], 8, 0.95)[0]
    assert report["faces"]["seam_jump"] == 7
    assert report["area_cm2"]["counted"] / CM2_PER_VOXEL2 == pytest.approx(10752)
    assert support.window_area((0, 0), np.ones((113, 113), bool), 16) == pytest.approx(10752)
    assert not support.at(np.array([1.5]), np.array([3.5])).item()


def test_safe_overlay_recovers_from_invalid_bowtie_and_mixed_collections():
    from shapely.geometry import GeometryCollection, LineString, Polygon

    # Self-intersecting bowtie triggers GEOS TopologyException in raw overlay ops
    bowtie = Polygon([(0, 0), (1, 1), (1, 0), (0, 1), (0, 0)])
    unit = Polygon([(0, 0), (1, 0), (0, 1)])
    inter = audit._safe_intersection(unit, bowtie)
    assert inter.is_valid and inter.area > 0.0

    # Mixed-dimension GeometryCollection with sliver + line must subtract cleanly
    mixed = GeometryCollection([bowtie, LineString([(0, 0), (1, 1)])])
    rest = audit._safe_difference_union(unit, [mixed])
    assert rest.is_valid and 0.0 <= rest.area <= unit.area

