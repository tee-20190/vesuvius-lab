"""Depth alignment, CT-verified air-gap controls and label-driven window selection."""

from __future__ import annotations

import numpy as np
import pytest
from synthetic import array_volume, cylinder_mesh, radial_volume

from vesuvius_lab import controls, tifxyz
from vesuvius_lab import ct_sampling as cs


def test_face_fall_matches_the_measured_w040_reference_profile():
    # Mean CT profile along the published w040 normals at offsets -15..15 (81 vertices,
    # measured 2026-11-22): ridge at -1, steepest fall between +1 and +2.
    profile = [77, 79, 79, 79, 79, 79, 79, 77, 74, 76, 81, 91, 99, 102, 104, 100, 88, 73, 62, 59,
               58, 60, 63, 66, 68, 69, 69, 71, 71, 69, 68]
    found = controls.face_fall(np.array(profile, dtype=float), np.arange(-15, 16))
    assert found["fall_offset_vox"] == 1.0 and found["peak_offset_vox"] == -1.0
    assert found["fall_drop"] == 15.0
    # drops of 12, 15 and 11 around it: the parabola's vertex is 1/14 voxel before the middle of the drop
    assert found["face_position_vox"] == pytest.approx(1.5 - 1 / 14)


def test_face_position_does_not_jump_when_two_drops_are_nearly_equal():
    offsets = np.arange(-15, 16)

    def profile(first_drop, second_drop):
        values = np.full(31, 100.0)
        values[16:] = 100.0 - first_drop  # falls between offsets 0 and +1 ...
        values[17:] = 100.0 - first_drop - second_drop  # ... and again between +1 and +2
        return values

    a = controls.face_fall(profile(20.0, 19.9), offsets)
    b = controls.face_fall(profile(19.9, 20.0), offsets)
    assert (a["fall_offset_vox"], b["fall_offset_vox"]) == (0.0, 1.0)  # the whole-layer answer flips
    assert abs(a["face_position_vox"] - b["face_position_vox"]) < 0.01  # the refined one does not
    assert a["face_position_vox"] == pytest.approx(1.0, abs=0.01)
    # a single clean step sits exactly between its two layers
    step = np.full(31, 100.0)
    step[19:] = 40.0
    assert controls.face_fall(step, offsets)["face_position_vox"] == 3.5


def test_face_fall_searches_only_herculex_window_and_validates_input():
    offsets = np.arange(-15, 16)
    profile = np.full(31, 100.0)
    profile[5:] = 40.0  # a bigger fall far outside the search window (offset -11)
    profile[20:] = 30.0  # the fall inside it: between offsets +4 and +5
    found = controls.face_fall(profile, offsets)
    assert found["fall_offset_vox"] == 4.0 and found["face_position_vox"] == 4.5
    with pytest.raises(ValueError, match="odd number"):
        controls.face_fall(np.zeros(30), np.arange(-15, 15))
    with pytest.raises(ValueError, match="0 at the middle"):
        controls.face_fall(np.zeros(31), np.arange(-14, 17))
    with pytest.raises(ValueError, match="too short"):
        controls.face_fall(np.zeros(9), np.arange(-4, 5))


def test_mean_profile_uses_columns_covered_in_every_layer():
    stack = np.zeros((5, 16, 16), dtype=np.uint8)
    stack[:, :8] = np.arange(10, 60, 10, dtype=np.uint8)[:, None, None]
    stack[2, 8:] = 200  # columns present in one layer only are ignored
    assert controls.mean_profile(stack).tolist() == [10, 20, 30, 40, 50]
    assert controls.mean_profile(np.zeros((3, 8, 8), dtype=np.uint8)).tolist() == [0, 0, 0]


def test_window_offsets_reproduce_the_published_window():
    # Published stacks: layer k sits at k - 13.5 and the model reads layers 6..22.
    (window,) = controls.window_offsets(1.0 - 0.5, 17, [0.0])
    assert window == [k - 13.5 for k in range(6, 23)]
    shifted = controls.window_offsets(0.5, 17, [-2.0, 0.0, 2.0])
    assert [w[8] for w in shifted] == [-1.5, 0.5, 2.5] and all(len(w) == 17 for w in shifted)
    with pytest.raises(ValueError, match="odd"):
        controls.window_offsets(0.0, 16, [0.0])


def gap_profiles(gap_centres, *, half_width=14, tissue=130, air=50, reach=72):  # air over centre +- half_width
    """Profiles with tissue everywhere except one air gap per lattice node."""
    offsets = np.arange(-reach, reach + 1)
    centres = np.asarray(gap_centres, dtype=float)
    profiles = np.full((offsets.size, *centres.shape), tissue, dtype=np.uint8)
    inside = np.abs(offsets[:, None, None] - centres[None]) <= half_width
    profiles[inside & np.isfinite(centres)[None]] = air
    return profiles, offsets


GAP = {"air_max": 72, "half_span": 9, "min_abs_offset": 12, "max_cell_spread": 8}


def test_gap_offsets_takes_the_clear_window_nearest_the_sheet():
    profiles, offsets = gap_profiles(np.full((6, 6), 30.0))  # air from +16 to +44 everywhere
    field = controls.gap_offsets(profiles, np.ones((6, 6), dtype=bool), offsets, **GAP)
    # every window of +-9 inside that gap is clear: centres 25..35. The nearest to the sheet is 25;
    # one voxel further in is clear too, so 26 is taken.
    assert field.ok[0].all() and not field.ok[1].any()
    assert (field.offsets[0] == 26.0).all() and (field.side == 0).all()
    assert field.info["cells_used"] == {"positive": 25, "negative": 0} and field.info["lattice_cells"] == 25
    assert field.info["abs_offset_vox_percentiles_5_50_95"] == [26.0, 26.0, 26.0]
    # a gap exactly as wide as the window has one clear centre, and that one is used as it is
    tight, offsets = gap_profiles(np.full((3, 3), 30.0), half_width=9)
    assert (controls.gap_offsets(tight, np.ones((3, 3), dtype=bool), offsets, **GAP).offsets[0] == 30.0).all()


def test_gap_offsets_follows_a_bending_gap_but_never_jumps_gaps_inside_a_cell():
    centres = np.full((6, 8), 30.0)
    centres[:, 3:5] = 35.0  # the gap bends gently: 5 voxels between neighbouring nodes
    centres[:, 5:] = 60.0  # and here the only gap is a different one, 25 voxels further out
    centres[0, 0] = np.nan  # no gap at all at this node
    profiles, offsets = gap_profiles(centres)
    field = controls.gap_offsets(profiles, np.ones((6, 8), dtype=bool), offsets, **GAP)
    assert (field.offsets[0][1:, :3] == 26.0).all() and (field.offsets[0][:, 3:5] == 31.0).all()
    assert (field.offsets[0][:, 5:] == 56.0).all() and not field.ok[0][0, 0]
    used = field.side == 0
    assert not used[0, 0]  # a cell with a node that has no window
    assert used[1:, :4].all()  # flat and gently bending parts are followed (spread 5 <= 8)
    assert not used[:, 4].any()  # the cell column between the two gaps would have to jump 25 voxels
    assert used[:, 5:].all()  # the further gap is used where it is the steady one
    assert field.info["nodes_with_any_clear_window"] == 47


def test_gap_offsets_uses_either_side_cell_by_cell():
    offsets = np.arange(-72, 73)
    profiles = np.full((offsets.size, 5, 6), 130, dtype=np.uint8)
    profiles[(offsets >= 14) & (offsets <= 40), :, :3] = 50  # left half: air towards the axis
    profiles[(offsets <= -20) & (offsets >= -50), :, 2:] = 50  # right half: air on the outer side
    field = controls.gap_offsets(profiles, np.ones((5, 6), dtype=bool), offsets, **GAP)
    assert (field.offsets[0][:, :3] == 24.0).all() and (field.offsets[1][:, 2:] == -30.0).all()
    assert (field.side[:, :2] == 0).all() and (field.side[:, 2:] == 1).all()
    assert field.info["cells_used"] == {"positive": 8, "negative": 12}
    # where both sides are steady, the side whose window lies nearer the sheet is used
    both = profiles.copy()
    both[(offsets >= 14) & (offsets <= 40)] = 50
    both[(offsets <= -20) & (offsets >= -50)] = 50
    assert (controls.gap_offsets(both, np.ones((5, 6), dtype=bool), offsets, **GAP).side == 0).all()


def test_gap_offsets_refuses_windows_that_touch_tissue_or_the_sheet():
    valid = np.ones((3, 3), dtype=bool)
    # An 17-voxel gap cannot hold a 19-voxel window.
    profiles, offsets = gap_profiles(np.full((3, 3), 30.0), half_width=8)
    none = controls.gap_offsets(profiles, valid, offsets, **GAP)
    assert not none.ok.any() and (none.side == -1).all() and none.info["abs_offset_vox_percentiles_5_50_95"] is None
    # One sample a gray level above the tissue threshold in the middle of a 29-voxel gap leaves two
    # 14-voxel runs: no 19-voxel window, so that node has none and no cell touching it is used.
    profiles, offsets = gap_profiles(np.full((3, 3), 30.0))
    profiles[offsets == 30, 1, 1] = 73
    spiked = controls.gap_offsets(profiles, valid, offsets, **GAP)
    assert not spiked.ok[0, 1, 1] and spiked.ok[0].sum() == 8
    assert (spiked.side == -1).all()
    profiles[offsets == 30, 1, 1] = 72  # at the threshold it is still air
    assert controls.gap_offsets(profiles, valid, offsets, **GAP).ok[0].all()
    # A clear window centred on the sheet itself is not an off-sheet control.
    hollow, offsets = gap_profiles(np.full((3, 3), 0.0), half_width=20)
    near = controls.gap_offsets(hollow, valid, offsets, **GAP)
    assert not near.ok.any()
    assert controls.gap_offsets(hollow, valid, offsets, **{**GAP, "min_abs_offset": 0}).ok.all()
    # Lattice nodes off the mesh never count.
    profiles, offsets = gap_profiles(np.full((3, 3), 30.0))
    masked = valid.copy()
    masked[1, 1] = False
    off_mesh = controls.gap_offsets(profiles, masked, offsets, **GAP)
    assert not off_mesh.ok[:, 1, 1].any() and (off_mesh.side == -1).all()
    with pytest.raises(ValueError, match="ascend by one voxel"):
        controls.gap_offsets(profiles[::2], valid, offsets[::2], **GAP)
    with pytest.raises(ValueError, match="matching valid"):
        controls.gap_offsets(profiles, valid, offsets[:-1], **GAP)


def test_air_gap_window_is_verified_clear_on_the_sampled_stack():
    # Three windings 50 voxels apart; the control surface is the middle sheet moved into a gap.
    volume = array_volume(radial_volume(sheets=(250.0, 200.0, 150.0), half_thickness=3.0), chunks=(32, 32, 32))
    mesh = cylinder_mesh(200.0, 16, 4, 8)
    patch = tifxyz.pixel_surface(mesh, (0, 48), (0, 112), normal_convention="row_cross_col", pixel_convention="node")
    lattice = (slice(None, None, 16), slice(None, None, 16))
    offsets = np.arange(-60, 61)
    profiles = cs.sample_layers(
        volume, patch.points[(slice(None), *lattice)], patch.normals[(slice(None), *lattice)],
        patch.valid[lattice], offsets, tile=8,
    )
    field = controls.gap_offsets(profiles, patch.valid[lattice], offsets, **GAP)
    # Both gaps (radius 203..247 and 153..197) fit the window. The clear centre sits 13 or 14 voxels
    # from the mesh on either side (the mesh's chords sag a fraction of a voxel between nodes), and
    # the side whose windows lie nearer is used, the positive one on a tie.
    assert field.ok.all() and (field.side >= 0).all()
    assert np.isin(field.offsets[0], (13.0, 14.0)).all() and np.isin(field.offsets[1], (-13.0, -14.0)).all()
    window = [14 + layer for layer in range(-9, 10)]
    layers, measured = cs.sample_layers(
        volume, patch.points, patch.normals, patch.valid, window, tile=32, with_support=True
    )
    assert controls.clearance(layers, patch.valid, 72, measured=measured).all()
    # The same window on the sheet, or straddling the inner winding, is not clear.
    on_sheet, measured = cs.sample_layers(
        volume, patch.points, patch.normals, patch.valid, range(-9, 10), tile=32, with_support=True
    )
    assert not controls.clearance(on_sheet, patch.valid, 72, measured=measured).any()
    straddling, measured = cs.sample_layers(
        volume, patch.points, patch.normals, patch.valid, range(32, 51), tile=32, with_support=True
    )
    assert not controls.clearance(straddling, patch.valid, 72, measured=measured).any()


def test_clearance_needs_every_layer_clear_and_a_sampled_pixel():
    layers = np.full((5, 4, 4), 50, dtype=np.uint8)
    layers[3, 1, 2] = 65  # one tissue-level sample in one layer
    valid = np.ones((4, 4), dtype=bool)
    valid[0, 0] = False
    clear = controls.clearance(layers, valid, 64, measured=np.ones_like(layers, dtype=bool))
    assert not clear[1, 2] and not clear[0, 0] and clear.sum() == 14


def test_erode_matches_brute_force():
    rng = np.random.default_rng(5)
    mask = rng.random((40, 50)) > 0.03
    for radius in (0, 1, 3):
        expected = np.zeros_like(mask)
        for y in range(40):
            for x in range(50):
                window = mask[max(0, y - radius) : y + radius + 1, max(0, x - radius) : x + radius + 1]
                inside = y - radius >= 0 and x - radius >= 0 and y + radius < 40 and x + radius < 50
                expected[y, x] = inside and window.all()
        if radius == 0:
            expected = mask
        assert np.array_equal(controls.erode(mask, radius), expected)


def test_dilate_and_close_gaps():
    mask = np.zeros((9, 12), dtype=bool)
    mask[4, 5] = True
    grown = controls.dilate(mask, 1)
    assert grown.sum() == 9 and grown[3:6, 4:7].all() and np.array_equal(controls.dilate(mask, 0), mask)
    # A mask rasterised from points about a pixel apart: stray unset pixels inside it are filled ...
    block = np.zeros((20, 30), dtype=bool)
    block[4:16, 6:24] = True
    holed = block.copy()
    holed[8, 10] = holed[11, 20] = holed[12, 21] = False
    assert np.array_equal(controls.close_gaps(holed, 1), block)
    # ... the outline does not move, a hole wider than two pixels stays, and the image edge is not eaten
    wide = block.copy()
    wide[7:10, 12:15] = False
    assert np.array_equal(controls.close_gaps(wide, 1), wide)
    full = np.ones((6, 7), dtype=bool)
    assert controls.close_gaps(full, 1).all() and not controls.close_gaps(~full, 1).any()
    edge = np.zeros((6, 7), dtype=bool)
    edge[:, :3] = True
    assert np.array_equal(controls.close_gaps(edge, 1), edge)


def test_select_windows_takes_the_best_non_overlapping_allowed_windows():
    score = np.zeros((64, 96), dtype=bool)
    score[0:16, 0:16] = True  # 256 px
    score[32:48, 48:60] = True  # 192 px
    score[16:32, 64:80] = True  # 256 px, tie with the first: smaller row wins
    score[48:64, 0:16] = True  # 256 px but disallowed below
    allowed = np.ones((64, 96), dtype=bool)
    allowed[50, 5] = False
    picked = controls.select_windows(score, allowed, size=16, step=16, count=3, exclude=[], margin=0)
    assert [(w["row"], w["col"], w["score_px"]) for w in picked] == [(0, 0, 256), (16, 64, 256), (32, 48, 192)]
    # an excluded box pushes the choice away from it
    picked = controls.select_windows(score, allowed, size=16, step=16, count=2, exclude=[(0, 16, 0, 16)], margin=0)
    assert [(w["row"], w["col"]) for w in picked] == [(16, 64), (32, 48)]
    # the margin also keeps choices apart from each other: (32, 48) touches (16, 64) within 8 px
    picked = controls.select_windows(score, allowed, size=16, step=16, count=2, exclude=[(0, 16, 0, 16)], margin=8)
    assert [(w["row"], w["col"]) for w in picked] == [(16, 64)]
    # fewer windows than asked for is reported, not padded with empty ones
    assert len(controls.select_windows(score, allowed, size=16, step=16, count=9, exclude=[], margin=0)) == 3
    assert controls.select_windows(score, allowed, size=128, step=16, count=1, exclude=[], margin=0) == []
    with pytest.raises(ValueError, match="same shape"):
        controls.select_windows(score, allowed[:, :5], size=16, step=16, count=1, exclude=[], margin=0)


@pytest.mark.parametrize("bad_layer", range(19))
def test_both_guards_and_all_interior_layers_need_support(bad_layer):
    layers = np.zeros((19, 2, 2), np.uint8)
    measured = np.ones_like(layers, bool)
    measured[bad_layer, 0, 0] = False
    assert controls.clearance(layers, np.ones((2, 2), bool), 72, measured=measured).tolist() == [
        [False, True],
        [True, True],
    ]


def test_flat_and_nonfinite_profiles_are_unevaluable():
    for profile in (np.zeros(31), np.full(31, 50.0), np.full(31, np.nan), np.arange(31)):
        with pytest.raises(controls.UnevaluableProfile):
            controls.face_fall(profile, np.arange(-15, 16))
