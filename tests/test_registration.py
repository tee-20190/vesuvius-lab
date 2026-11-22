"""XYZ registration of fitted pieces to a reference mesh, on synthetic windings."""

from __future__ import annotations

import numpy as np
import pytest
from synthetic import cylinder_mesh, make_mesh, plane_mesh

from vesuvius_lab import registration as reg

REF_RADIUS, REF_STRIDE, REF_Z0, REF_THETA0 = 200.0, 20, 40.0, 0.2
FIT_STRIDE, FIT_Z0, FIT_THETA0 = 16, 30.0, 0.15


def reference():
    return cylinder_mesh(REF_RADIUS, REF_STRIDE, 8, 12, z0=REF_Z0, theta0=REF_THETA0)


def fitted(radius=198.0, **meta):
    return cylinder_mesh(radius, FIT_STRIDE, 12, 16, z0=FIT_Z0, theta0=FIT_THETA0, **meta)


def match(piece, *, search=40.0):
    ref = reference()
    normals, known = reg.reference_normals(ref, normal_convention="row_cross_col")
    return ref, reg.match_reference_nodes(
        ref, normals, known, piece, search_distance=search, min_abs_cosine=0.9
    )


def test_project_points_recovers_grid_place_and_distance_on_a_plane():
    mesh = plane_mesh(6, 7, 16)  # x = 10, rows along +z from 30, columns along +y from 20
    rng = np.random.default_rng(0)
    rows, cols = rng.uniform(0.2, 4.8, 200), rng.uniform(0.2, 5.8, 200)
    heights = rng.uniform(-30, 30, 200)
    points = np.stack([10 + heights, 20 + cols * 16, 30 + rows * 16], axis=1)
    found = reg.project_points(points, mesh)
    assert found.ok.all()
    assert np.allclose(found.row, rows, atol=1e-6) and np.allclose(found.col, cols, atol=1e-6)
    assert np.allclose(found.distance, np.abs(heights), atol=1e-6)
    assert np.allclose(found.foot[:, 0], 10.0) and np.allclose(found.lateral, 0.0, atol=1e-6)
    assert np.allclose(found.normal, [-1.0, 0.0, 0.0])


def test_project_points_refuses_feet_off_the_mesh_or_in_a_hole():
    mesh = plane_mesh(6, 7, 16)
    beyond = np.array([[12.0, 20 - 9.0, 60.0], [12.0, 20 + 6 * 16 + 9.0, 60.0], [12.0, 60.0, 30 - 5.0]])
    assert not reg.project_points(beyond, mesh).ok.any()

    valid = mesh.valid.copy()
    valid[2, 3] = False  # removes the four cells around node (2, 3)
    holed = make_mesh(mesh.xyz, 16, valid=valid)
    over_hole = np.array([[15.0, 20 + 3 * 16.0, 30 + 2 * 16.0]])
    assert not reg.project_points(over_hole, holed).ok.any()
    clear = np.array([[15.0, 20 + 0.5 * 16.0, 30 + 0.5 * 16.0]])
    assert reg.project_points(clear, holed).ok.all()

    nothing = make_mesh(mesh.xyz, 16, valid=np.zeros_like(valid))
    assert not reg.project_points(clear, nothing).ok.any()
    assert reg.project_points(np.zeros((0, 3)), mesh).ok.shape == (0,)


def test_reference_nodes_land_on_a_parallel_piece_with_the_expected_offset():
    _, found = match(fitted(198.0))
    assert found.ok.all()
    # the piece is 2 voxels nearer the axis; + is the reference normal direction (towards the axis)
    assert np.allclose(found.offset, 2.0, atol=0.25)
    # node normals at the reference border are one-sided, so allow the half-chord lean there
    assert np.allclose(found.cosine, 1.0, atol=5e-3)
    grid_rows, grid_cols = np.meshgrid(np.arange(8), np.arange(12), indexing="ij")
    z = REF_Z0 + grid_rows * REF_STRIDE
    theta = REF_THETA0 + grid_cols * REF_STRIDE / REF_RADIUS
    assert np.allclose(found.row, (z - FIT_Z0) / FIT_STRIDE, atol=0.02)
    assert np.allclose(found.col, (theta - FIT_THETA0) * 198.0 / FIT_STRIDE, atol=0.02)


def test_a_piece_on_another_winding_is_measured_but_not_registered():
    ref, found = match(fitted(170.0))
    assert found.ok.all() and np.allclose(found.offset, 30.0, atol=0.5)
    mapping = reg.window_mapping(
        ref, [found], ["other"], (0, 100), (0, 180),
        pixel_convention="center", max_abs_offset=6.0, max_cell_spread=3.0,
    )
    assert (mapping.owner == -1).all() and (mapping.sources == 0).all()
    # beyond the search distance it is not even a match
    _, far = match(fitted(140.0), search=40.0)
    assert not far.ok.any()


def test_window_mapping_gives_each_canvas_pixel_its_place_on_the_piece():
    ref, found = match(fitted(198.0))
    rows, cols = (10, 110), (20, 200)
    mapping = reg.window_mapping(
        ref, [found], ["a"], rows, cols, pixel_convention="center", max_abs_offset=6.0, max_cell_spread=3.0
    )
    assert (mapping.owner == 0).all() and (mapping.sources == 1).all()
    r, c = np.meshgrid(np.arange(*rows), np.arange(*cols), indexing="ij")
    z = REF_Z0 + (r + 0.5)  # centre convention: pixel r sits (r + 0.5) voxels along the row axis
    theta = REF_THETA0 + (c + 0.5) / REF_RADIUS
    assert np.allclose(mapping.row, (z - FIT_Z0) / FIT_STRIDE, atol=0.03)
    assert np.allclose(mapping.col, (theta - FIT_THETA0) * 198.0 / FIT_STRIDE, atol=0.03)
    assert np.allclose(mapping.offset, 2.0, atol=0.3) and np.allclose(mapping.cosine, 1.0, atol=1e-2)


def test_nearest_piece_wins_and_only_distinct_sources_count_as_duplicates():
    ref = reference()
    normals, known = reg.reference_normals(ref, normal_convention="row_cross_col")
    pieces = [fitted(197.0), fitted(199.0), fitted(199.0)]
    matches = [
        reg.match_reference_nodes(ref, normals, known, p, search_distance=40.0, min_abs_cosine=0.9)
        for p in pieces
    ]
    kwargs = {"pixel_convention": "center", "max_abs_offset": 6.0, "max_cell_spread": 3.0}
    mapping = reg.window_mapping(ref, matches, ["a", "b", "b"], (10, 60), (20, 80), **kwargs)
    assert (mapping.owner == 1).all()  # offset +1 beats +3; the first of two equal pieces is kept
    assert (mapping.sources == 2).all()  # blocks "b" and "b" are one source
    same = reg.window_mapping(ref, matches[1:], ["b", "b"], (10, 60), (20, 80), **kwargs)
    assert (same.sources == 1).all()
    with pytest.raises(ValueError, match="one source id per match"):
        reg.window_mapping(ref, matches, ["a"], (10, 60), (20, 80), **kwargs)


def test_cells_straddling_a_tear_are_not_interpolated():
    piece = fitted(198.0)
    valid = piece.valid.copy()
    valid[:, 7:9] = False  # a tear two nodes wide through the middle of the piece
    torn = make_mesh(piece.xyz, FIT_STRIDE, valid=valid)
    ref, found = match(torn)
    assert found.ok.any() and not found.ok.all()
    mapping = reg.window_mapping(
        ref, [found], ["a"], (10, 110), (20, 200), pixel_convention="center", max_abs_offset=6.0, max_cell_spread=3.0
    )
    covered = mapping.owner == 0
    assert covered.any() and not covered.all()
    # every registered pixel lands on valid mesh on one side of the tear (cells 6, 7 and 8 are gone)
    cols = mapping.col[covered]
    assert ((cols <= 6.0 + 1e-6) | (cols >= 9.0 - 1e-6)).all()
    assert (cols <= 6.0 + 1e-6).any() and (cols >= 9.0 - 1e-6).any()


def test_winding_consistency_flags_a_piece_that_changes_sheet():
    _, clean = match(fitted(198.0))
    report = reg.winding_consistency(clean, tolerance=3.0)
    assert report["share_within_tolerance"] == 1.0 and abs(report["median_offset_vox"] - 2.0) < 0.3
    assert report["normal_agreement_sign"] == 1

    piece = fitted(198.0)
    other = fitted(170.0)
    xyz = piece.xyz.copy()
    xyz[:, :, 8:] = other.xyz[:, :, 8:]  # the right half sits on a winding 28 voxels further in
    _, switched = match(make_mesh(xyz, FIT_STRIDE))
    report = reg.winding_consistency(switched, tolerance=3.0)
    assert 0.3 < report["share_within_tolerance"] < 0.75
    assert reg.winding_consistency(reg.NodeMatch(*(np.zeros((2, 2)),) * 4, np.zeros((2, 2), bool)), 3.0)["nodes"] == 0


def test_sample_image_is_bilinear_and_validity_aware():
    image = np.arange(20, dtype=np.float32).reshape(4, 5)
    valid = np.ones((4, 5), dtype=bool)
    values, ok = reg.sample_image(image, valid, np.array([1.5, 0.0, 3.0]), np.array([2.25, 4.0, 0.0]))
    assert ok.all() and np.allclose(values, [1.5 * 5 + 2.25, 4.0, 15.0])
    _, ok = reg.sample_image(image, valid, np.array([-0.1, 3.1, 1.0]), np.array([1.0, 1.0, 4.2]))
    assert not ok.any()
    valid[2, 3] = False
    _, ok = reg.sample_image(image, valid, np.array([1.5, 0.5]), np.array([2.5, 0.5]))
    assert ok.tolist() == [False, True]


@pytest.mark.parametrize(
    ("transpose", "flip_rows", "flip_cols"),
    [(False, False, False), (False, True, False), (False, False, True), (True, False, False), (True, True, True)],
)
def test_display_orientation_undoes_how_a_piece_is_laid_out(transpose, flip_rows, flip_cols):
    base = fitted(198.0)
    xyz = base.xyz
    # Lay the piece out differently from the reference canvas, then ask how to turn it back.
    if flip_cols:
        xyz = xyz[:, :, ::-1]
    if flip_rows:
        xyz = xyz[:, ::-1, :]
    if transpose:
        xyz = xyz.transpose(0, 2, 1)
    piece = make_mesh(np.ascontiguousarray(xyz), FIT_STRIDE)
    _, found = match(piece)
    turn = reg.display_orientation(found, REF_STRIDE, FIT_STRIDE)
    assert turn == reg.Dihedral(transpose, flip_rows, flip_cols)
    # After the turn, z grows down the rows and the arc grows along the columns, as on the canvas.
    shown_z = turn.apply(piece.xyz[2])
    shown_theta = turn.apply(np.arctan2(piece.xyz[1] - 300.0, piece.xyz[0] - 300.0))
    assert (np.diff(shown_z, axis=0) > 0).all() and (np.diff(shown_theta, axis=1) > 0).all()
    # map_points follows a pixel through the same turn
    height, width = piece.xyz.shape[1:]
    y, x = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    ty, tx = turn.map_points(y, x, (height, width))
    assert np.array_equal(shown_z[ty, tx], piece.xyz[2])


def test_display_orientation_needs_enough_matched_nodes():
    empty = reg.NodeMatch(*(np.zeros((3, 3)),) * 4, np.zeros((3, 3), bool))
    assert reg.display_orientation(empty, 20, 16) is None


def test_displaced_656_of_1681_fitted_nodes_fail_winding():
    from synthetic import plane_mesh

    from vesuvius_lab import stage1

    ref = plane_mesh(41, 41, 16)
    xyz = ref.xyz.copy()
    xyz[0, :, 25:] += 60
    piece = make_mesh(xyz, 16)
    normals, known = reg.reference_normals(ref, normal_convention="row_cross_col")
    forward = reg.match_reference_nodes(
        ref, normals, known, piece, search_distance=40, min_abs_cosine=0.9
    )
    report = reg.winding_consistency(forward, 4)
    report.update(
        reg.fitted_winding_support(
            piece,
            ref,
            search_distance=40,
            min_abs_cosine=0.9,
            tolerance=4,
            median=report["median_offset_vox"],
        )
    )
    assert report["share_within_tolerance"] == 1 and report["tested_fitted_nodes"] == 1681
    assert report["rejected_or_unmatched_fitted_nodes"] >= 656
    acceptance = {
        "same_winding": {
            "min_consistency_of_contributing_pieces": 0.95,
            "max_abs_median_offset_vox": 5,
            "require_fitted_support": True,
        }
    }
    assert not stage1.summarize(
        stage1.evaluate_winding(acceptance, [{"contributes": True, "winding": report}])
    )["all_gating_criteria_passed"]


def test_near_boundary_mixed_four_node_cell_is_never_locked():
    from synthetic import plane_mesh

    mesh = plane_mesh(3, 3, 16)
    mesh.quality[0, 0] = 2
    assert reg.locked_landings(
        mesh, np.array([15.9995 / 16, 1.0]), np.array([0.5, 0.5])
    ).tolist() == [False, True]
