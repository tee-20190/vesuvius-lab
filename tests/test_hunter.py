"""Unit tests for cross-architecture anti-pareidolia consensus and candidate ranking."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from vesuvius_lab import hunter


def _draw_synthetic_letters(shape: tuple[int, int]) -> np.ndarray:
    """Draw 12 distinct stroke-scale letter blobs inside a patch."""
    ink = np.zeros(shape, dtype=bool)
    for row in range(3):
        for col in range(4):
            y0 = 40 + row * 90
            x0 = 40 + col * 85
            # Draw an L/T-like stroke (~28x42 px, 8 px thick)
            ink[y0 : y0 + 42, x0 : x0 + 8] = True
            ink[y0 : y0 + 8, x0 : x0 + 28] = True
            ink[y0 + 18 : y0 + 26, x0 : x0 + 22] = True
    return ink


def test_papyrus_continuity_mask_rejects_dark_ct_voids():
    h, w = 256, 256
    ct = np.full((h, w), 165.0, dtype=np.float32)
    ct[40:120, 40:120] = 5.0  # dark empty air pocket / crack
    valid = np.ones((h, w), dtype=bool)
    mask = hunter.papyrus_continuity_mask(ct, valid)
    assert mask[200, 200]
    assert not mask[80, 80]

    # Regression (#8): >=12% CT air at intensity 45 must NEVER collapse threshold and leak air
    ct_air_heavy = np.full((h, w), 145.0, dtype=np.float32)
    ct_air_heavy[:, :80] = 45.0  # >30% air gap
    mask2 = hunter.papyrus_continuity_mask(ct_air_heavy, valid)
    assert mask2[128, 200]
    assert not mask2[128, 30]

    # Pure air slab (all CT=45) must reject every pixel
    ct_pure_air = np.full((h, w), 45.0, dtype=np.float32)
    assert not hunter.papyrus_continuity_mask(ct_pure_air, valid).any()

    # 3D central slab [Z, H, W] takes max_z so a sheet shifted by 2 layers still passes
    slab = np.full((6, h, w), 40.0, dtype=np.uint8)
    slab[4, :, 100:] = 150
    mask3 = hunter.papyrus_continuity_mask(slab, valid)
    assert mask3[128, 180] and not mask3[128, 30]


def test_deduplicate_candidates_across_shifts_and_scales_and_panel_order():
    cands = [
        {"unit": "u1", "piece": "p1", "face": "+n@dz-2", "y0": 100, "x0": 100, "size_px": 1000, "score": 68.0},
        {"unit": "u1", "piece": "p1", "face": "+n@dz+0", "y0": 110, "x0": 110, "size_px": 1000, "score": 62.0},
        {"unit": "u1", "piece": "p1", "face": "+n@dz+2", "y0": 200, "x0": 200, "size_px": 400, "score": 65.0},
        # Opposite face at the same coordinates is distinct and kept!
        {"unit": "u1", "piece": "p1", "face": "-n@dz+0", "y0": 100, "x0": 100, "size_px": 1000, "score": 40.0},
        # Non-overlapping region on same piece/face is kept!
        {"unit": "u1", "piece": "p1", "face": "+n@dz+0", "y0": 1500, "x0": 1500, "size_px": 400, "score": 55.0},
    ]
    deduped = hunter.deduplicate_candidates_across_shifts(cands, overlap_threshold=0.35)
    assert len(deduped) == 3
    assert deduped[0]["face"] == "+n@dz-2" and deduped[0]["merged_variants"] == 3
    assert deduped[1]["y0"] == 1500
    assert deduped[2]["face"] == "-n@dz+0"
    assert hunter.candidate_strip_panel_order(["unet", "hecate"]) == [
        "ct_mid",
        "hecate",
        "unet",
        "directional_consensus",
        "opposite_mean",
    ]


def test_consensus_crushes_single_family_air_void_artifact_and_symmetric_cracks():
    h, w = 128, 128
    valid = np.ones((h, w), dtype=bool)
    # Single-family false positive (e.g., ik_clean firing on void while v8in/hecate stay near zero)
    fam_fp = {
        "unet": np.full((h, w), 0.90, dtype=np.float32),
        "v8in": np.full((h, w), 0.01, dtype=np.float32),
        "hecate": np.full((h, w), 0.005, dtype=np.float32),
    }
    res_fp = hunter.cross_architecture_consensus(fam_fp, valid=valid)
    assert float(res_fp["geom_consensus"].max()) == 0.0

    # Power-calibrated Hecate maps 0.20 -> ~0.447 while keeping 0.0 at 0.0
    hc = hunter.calibrate_hecate(np.array([[0.0, 0.20, 1.0]], dtype=np.float32))
    assert float(hc[0, 0]) == 0.0 and 0.44 < float(hc[0, 1]) < 0.46 and float(hc[0, 2]) == 1.0

    # Symmetric artifact firing identically in both +n and -n directions
    fam_sym = {k: np.full((h, w), 0.85, dtype=np.float32) for k in ("unet", "v8in", "hecate")}
    res_sym = hunter.cross_architecture_consensus(fam_sym, opposite_maps=fam_sym, valid=valid)
    assert float(res_sym["geom_consensus"].mean()) > 0.80
    assert float(res_sym["directional"].max()) == 0.0

    # Genuine directional ink: all 3 families high on +n, low on -n
    opp_low = {k: np.full((h, w), 0.12, dtype=np.float32) for k in ("unet", "v8in", "hecate")}
    res_true = hunter.cross_architecture_consensus(fam_sym, opposite_maps=opp_low, valid=valid)
    assert float(res_true["directional"].mean()) > 0.75


def test_rank_piece_candidates_puts_true_directional_letters_far_above_artifacts(tmp_path: Path):
    h, w = 420, 840
    ct = np.full((h, w), 160.0, dtype=np.float32)
    valid = np.ones((h, w), dtype=bool)
    papyrus = hunter.papyrus_continuity_mask(ct, valid)

    # Left half: genuine directional ink strokes agreed upon by all 3 families
    letters = _draw_synthetic_letters((420, 420))
    fam_pos = {k: np.full((h, w), 0.10, dtype=np.float32) for k in ("unet", "v8in", "hecate")}
    fam_opp = {k: np.full((h, w), 0.10, dtype=np.float32) for k in ("unet", "v8in", "hecate")}
    for k, val in (("unet", 0.88), ("v8in", 0.82), ("hecate", 0.79)):
        fam_pos[k][:, :420][letters] = val

    # Right half: symmetric artifact blob (bright in BOTH +n and -n)
    for k in ("unet", "v8in", "hecate"):
        fam_pos[k][120:300, 520:720] = 0.92
        fam_opp[k][120:300, 520:720] = 0.90

    cands = hunter.rank_piece_candidates(
        "piece-demo",
        "+n",
        fam_pos,
        fam_opp,
        papyrus,
        pixel_size_um=9.362,
        target_area_cm2=0.15,  # ~414 px square
        max_candidates=4,
    )
    assert len(cands) >= 1
    top = cands[0]
    assert top.x0 < 200  # strictly in the genuine left-half text zone
    assert top.score > 40.0
    assert top.cross_arch_corr > 0.95
    assert top.stroke_components >= 10
    assert top.polarity_margin_on_ink > 0.50

    # Strip exporter produces a valid multi-panel PNG
    cons = hunter.cross_architecture_consensus(fam_pos, fam_opp, valid=papyrus)["directional"]
    strip_path = hunter.save_candidate_strip(
        tmp_path / "cand_01.png",
        ct_mid=ct[:, :420],
        valid=papyrus[:, :420],
        family_maps={k: v[:, :420] for k, v in fam_pos.items()},
        consensus=cons[:, :420],
        opposite_mean=np.mean([v[:, :420] for v in fam_opp.values()], axis=0),
        panel_px=128,
    )
    assert strip_path.is_file() and strip_path.stat().st_size > 1000


def test_rank_piece_candidates_strong_letters_outscore_weak_haze_without_saturation():
    """Regression (#32): weak 0.35 haze must never saturate to 100 alongside crisp 0.90 letters."""
    h, w = 420, 420
    papyrus = np.ones((h, w), dtype=bool)
    letters = _draw_synthetic_letters((h, w))
    # Dilate strokes slightly so ink_frac >= 0.08 (worst-case saturation regime for density_factor)
    ink = letters.copy()
    ink[:, 1:] |= letters[:, :-1]
    ink[1:, :] |= letters[:-1, :]

    def _score_stage(val_fwd: float, val_opp: float, families: tuple[str, ...]) -> float:
        fwd = {k: np.where(ink, val_fwd, 0.05).astype(np.float32) for k in families}
        opp = {k: np.full((h, w), val_opp, dtype=np.float32) for k in families}
        hits = hunter.rank_piece_candidates(
            "piece-sat",
            "+n",
            fwd,
            opp,
            papyrus,
            pixel_size_um=9.362,
            target_area_cm2=0.15,
            max_candidates=1,
        )
        assert len(hits) == 1
        return hits[0].score

    # Stage A (single-family unet)
    haze_a = _score_stage(0.35, 0.05, ("unet",))
    mid_a = _score_stage(0.55, 0.05, ("unet",))
    crisp_a = _score_stage(0.90, 0.05, ("unet",))
    assert haze_a < 25.0
    assert crisp_a > 75.0
    assert crisp_a >= 2.5 * haze_a
    assert haze_a < mid_a < crisp_a

    # Stage B (multi-family consensus)
    haze_b = _score_stage(0.35, 0.05, ("unet", "hecate", "studio"))
    crisp_b = _score_stage(0.90, 0.05, ("unet", "hecate", "studio"))
    assert haze_b < 25.0
    assert crisp_b > 75.0
    assert crisp_b >= 2.5 * haze_b
