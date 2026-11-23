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


def test_ranker_null_symmetric_random_blobs_and_delamination_clouds_score_below_15():
    """Reproduce Claude ranker_null.py + #88/#96 delamination & single-sided fiber clouds."""
    from scipy import ndimage

    um = 9.362
    h = w = 1200  # >1 cm^2 at 9.362 um (1068 px square)
    mask = np.ones((h, w), dtype=bool)

    def _blob_field(rng: np.random.Generator, sy: float, sx: float, frac: float, peak: float):
        z = ndimage.gaussian_filter(rng.standard_normal((h, w)).astype(np.float32), (sy, sx))
        z = (z - z.mean()) / max(float(z.std()), 1e-6)
        t = float(np.quantile(z, 1.0 - frac))
        return (peak / (1.0 + np.exp(-(z - t) / 0.25))).astype(np.float32)

    # 1. All 5 independent two-face random-blob null patterns from ranker_null.py -> < 15 / 100
    cases = [
        ((12, 12), 0.08, 0.95),
        ((12, 12), 0.08, 0.70),
        ((20, 20), 0.05, 0.95),
        ((5, 40), 0.08, 0.95),
        ((5, 40), 0.12, 0.80),
    ]
    for idx, ((sy, sx), frac, peak) in enumerate(cases):
        rng = np.random.default_rng(idx)
        fwd = _blob_field(rng, sy, sx, frac, peak)
        opp = _blob_field(rng, sy, sx, frac, peak)
        pos = hunter.rank_piece_candidates(
            "null", "+n", {"unet": fwd}, {"unet": opp}, mask,
            pixel_size_um=um, target_area_cm2=1.0, max_candidates=2,
        )
        neg = hunter.rank_piece_candidates(
            "null", "-n", {"unet": opp}, {"unet": fwd}, mask,
            pixel_size_um=um, target_area_cm2=1.0, max_candidates=2,
        )
        best_score = max([c.score for c in (*pos, *neg)], default=0.0)
        assert best_score < 15.0, f"Null case {idx} scored {best_score:.1f} >= 15"

    # 2. Complementary +n/-n delamination cloud mosaic (#88 piece-9000019) -> < 10 / 100
    delam_fwd = np.full((h, w), 0.05, dtype=np.float32)
    delam_opp = np.full((h, w), 0.05, dtype=np.float32)
    delam_fwd[100:400, 100:450] = 0.88
    delam_opp[500:820, 480:850] = 0.88
    hits_delam = hunter.rank_piece_candidates(
        "delam", "+n", {"unet": delam_fwd}, {"unet": delam_opp}, mask,
        pixel_size_um=um, target_area_cm2=1.0, max_candidates=2,
    )
    assert max([c.score for c in hits_delam], default=0.0) < 10.0

    # 3. Single-sided 120-300 px recto-fiber clouds (#96 piece-9000026: 10x face dominance,
    #    ~32% ink_frac, giant solid amorphous clouds, zero thin letter strokes) -> < 15 / 100!
    cloud_fwd = np.full((h, w), 0.04, dtype=np.float32)
    cloud_opp = np.full((h, w), 0.03, dtype=np.float32)
    # Place 6 large solid amorphous clouds (140-260 px wide) covering ~32% of the 1 cm^2 window
    for (ry0, ry1, rx0, rx1) in (
        (60, 320, 80, 340),
        (80, 300, 450, 700),
        (120, 360, 800, 1020),
        (450, 710, 120, 390),
        (480, 740, 500, 760),
        (800, 1020, 200, 500),
    ):
        cloud_fwd[ry0:ry1, rx0:rx1] = 0.86
    hits_cloud = hunter.rank_piece_candidates(
        "recto-cloud", "-n", {"unet": cloud_fwd}, {"unet": cloud_opp}, mask,
        pixel_size_um=um, target_area_cm2=1.0, max_candidates=2,
    )
    assert hits_cloud, "Expected candidate record for diagnostic audit"
    assert hits_cloud[0].thin_stroke_frac < 0.20
    assert hits_cloud[0].score < 15.0

    # 4. Real synthetic Greek letter strokes (14-24 px wide, 25 letters on +n, blank -n) -> > 70!
    greek = np.zeros((h, w), dtype=bool)
    for row in range(5):
        for col in range(5):
            y0 = 120 + row * 190
            x0 = 120 + col * 190
            # Greek Pi / Epsilon / Sigma-like 18 px strokes (~0.17 mm wide, ~1.2 mm tall)
            greek[y0 : y0 + 110, x0 : x0 + 18] = True
            greek[y0 : y0 + 18, x0 : x0 + 85] = True
            greek[y0 + 46 : y0 + 64, x0 : x0 + 68] = True
            greek[y0 + 92 : y0 + 110, x0 : x0 + 85] = True
    text_fwd = np.where(greek, 0.90, 0.05).astype(np.float32)
    text_opp = np.full((h, w), 0.05, dtype=np.float32)
    hits_text = hunter.rank_piece_candidates(
        "greek-text", "+n", {"unet": text_fwd}, {"unet": text_opp}, mask,
        pixel_size_um=um, target_area_cm2=1.0, max_candidates=2,
    )
    assert len(hits_text) >= 1
    assert hits_text[0].thin_stroke_frac > 0.95
    assert hits_text[0].window_face_ratio > 10.0
    assert hits_text[0].score > 70.0

    # 5. Regression (#103): smooth single-sided Gaussian clouds (sigma=35px & 50px) score < 5,
    #    while realistic [0.25, 0.75] BCE-smoothed U-Net Greek text scores >= 30 vs REV < 5!
    for sig in (35, 50):
        rng_s = np.random.default_rng(7)
        s_fwd = _blob_field(rng_s, sig, sig, 0.15, 0.90)
        s_opp = np.full((h, w), 0.10, dtype=np.float32)
        s_hits = hunter.rank_piece_candidates(
            f"smooth-{sig}", "+n", {"unet": s_fwd}, {"unet": s_opp}, mask,
            pixel_size_um=um, target_area_cm2=1.0, max_candidates=2,
        )
        assert max([c.score for c in s_hits], default=0.0) < 5.0

    # BCE-smoothed [0.25, 0.75] U-Net Greek text with soft halos (median bg ~0.18, peaks ~0.82)
    halo = ndimage.gaussian_filter(greek.astype(np.float32), sigma=6.0)
    bce_fwd = np.clip(0.18 + 0.68 * np.clip(halo / max(float(halo.max()), 1e-6), 0.0, 1.0), 0.0, 1.0).astype(
        np.float32
    )
    bce_opp = np.full((h, w), 0.18, dtype=np.float32)
    bce_hits = hunter.rank_piece_candidates(
        "bce-greek", "+n", {"unet": bce_fwd}, {"unet": bce_opp}, mask,
        pixel_size_um=um, target_area_cm2=1.0, max_candidates=2,
    )
    bce_rev = hunter.rank_piece_candidates(
        "bce-greek", "-n", {"unet": bce_opp}, {"unet": bce_fwd}, mask,
        pixel_size_um=um, target_area_cm2=1.0, max_candidates=2,
    )
    assert bce_hits and bce_hits[0].score >= 30.0
    assert max([c.score for c in bce_rev], default=0.0) < 5.0


def test_ranker_rejects_one_sided_crackle_and_rotated_fibers_while_keeping_letters():
    """Codex 65c2f48 finding 4: one-sided crackle (78.2) & elongated fibers (64-87) must score < 15."""
    from scipy import ndimage

    um = 9.366
    h = w = 1200
    mask = np.ones((h, w), dtype=bool)

    # 1. Codex exact one-sided zero-crossing crackle (seed=1, sigma=30, [0.25, 0.74]) -> < 15
    rng = np.random.default_rng(1)
    z = ndimage.gaussian_filter(rng.standard_normal((1536, 1536)).astype(np.float32), 30.0)
    a = np.abs((z - z.mean()) / z.std())
    q = np.quantile(a, 0.10)
    lines = 1.0 / (1.0 + np.exp(np.clip((a - q) / (0.25 * q), -50.0, 50.0)))
    crackle_fwd = (0.25 + 0.50 * lines).astype(np.float32)
    crackle_rev = np.full_like(crackle_fwd, 0.25)
    c_hits = hunter.rank_piece_candidates(
        "codex-crackle",
        "+n",
        {"unet": crackle_fwd},
        {"unet": crackle_rev},
        np.ones_like(crackle_fwd, dtype=bool),
        pixel_size_um=um,
        target_area_cm2=1.0,
        max_candidates=2,
    )
    assert max([c.score for c in c_hits], default=0.0) < 15.0

    # 2. Broken curved crackle arcs -> < 15
    z1 = ndimage.gaussian_filter(np.random.default_rng(4).standard_normal((h, w)).astype(np.float32), 30.0)
    z2 = ndimage.gaussian_filter(np.random.default_rng(5).standard_normal((h, w)).astype(np.float32), 50.0)
    a1 = np.abs((z1 - z1.mean()) / z1.std())
    q1 = np.quantile(a1, 0.14)
    broken = (1.0 / (1.0 + np.exp(np.clip((a1 - q1) / (0.25 * q1), -50.0, 50.0)))) * (z2 > 0)
    b_hits = hunter.rank_piece_candidates(
        "broken-crackle",
        "+n",
        {"unet": (0.25 + 0.50 * broken).astype(np.float32)},
        {"unet": np.full((h, w), 0.25, dtype=np.float32)},
        mask,
        pixel_size_um=um,
        target_area_cm2=1.0,
        max_candidates=2,
    )
    assert max([c.score for c in b_hits], default=0.0) < 15.0

    # 3. One-sided parallel fibers (horizontal + 45-deg rotated) and crossed H+V fibers -> < 15
    flat_18 = np.full((h, w), 0.18, dtype=np.float32)
    for name, (sy, sx, fr, pk, rot_deg) in (
        ("fiber_5x40", (5.0, 40.0, 0.08, 0.85, 0.0)),
        ("fiber_4x25", (4.0, 25.0, 0.06, 0.80, 0.0)),
        ("fiber_rot45", (4.0, 35.0, 0.08, 0.85, 45.0)),
    ):
        src_sz = 1600 if rot_deg else h
        zf = ndimage.gaussian_filter(
            np.random.default_rng(10).standard_normal((src_sz, src_sz)).astype(np.float32), (sy, sx)
        )
        if rot_deg:
            zf = ndimage.rotate(zf, rot_deg, reshape=False)[200 : 200 + h, 200 : 200 + w]
        zf = (zf - zf.mean()) / max(float(zf.std()), 1e-6)
        t = float(np.quantile(zf, 1.0 - fr))
        fwd = (0.18 + (pk - 0.18) / (1.0 + np.exp(-(zf - t) / 0.25))).astype(np.float32)
        fhits = hunter.rank_piece_candidates(
            name,
            "+n",
            {"unet": fwd},
            {"unet": flat_18},
            mask,
            pixel_size_um=um,
            target_area_cm2=1.0,
            max_candidates=2,
        )
        assert max([c.score for c in fhits], default=0.0) < 15.0, f"{name} scored >= 15"

    # Crossed H+V fibers -> < 15
    zh = ndimage.gaussian_filter(np.random.default_rng(1).standard_normal((h, w)).astype(np.float32), (4, 35))
    zv = ndimage.gaussian_filter(np.random.default_rng(2).standard_normal((h, w)).astype(np.float32), (35, 4))
    zh = (zh - zh.mean()) / zh.std()
    zv = (zv - zv.mean()) / zv.std()
    fh = 1.0 / (1.0 + np.exp(-(zh - np.quantile(zh, 0.96)) / 0.25))
    fv = 1.0 / (1.0 + np.exp(-(zv - np.quantile(zv, 0.96)) / 0.25))
    xhits = hunter.rank_piece_candidates(
        "crossed-fibers",
        "+n",
        {"unet": (0.18 + 0.67 * np.maximum(fh, fv)).astype(np.float32)},
        {"unet": flat_18},
        mask,
        pixel_size_um=um,
        target_area_cm2=1.0,
        max_candidates=2,
    )
    assert max([c.score for c in xhits], default=0.0) < 15.0

    # 4. Rotated BCE-smoothed Greek letters retain high positive score >= 40
    greek = np.zeros((1600, 1600), dtype=bool)
    for row in range(6):
        for col in range(6):
            y0, x0 = 150 + row * 190, 150 + col * 190
            greek[y0 : y0 + 110, x0 : x0 + 18] = True
            greek[y0 : y0 + 18, x0 : x0 + 85] = True
            greek[y0 + 46 : y0 + 64, x0 : x0 + 68] = True
            greek[y0 + 92 : y0 + 110, x0 : x0 + 85] = True
    rot_halo = ndimage.rotate(ndimage.gaussian_filter(greek.astype(np.float32), 6.0), 30.0, reshape=False)[
        200 : 200 + h, 200 : 200 + w
    ]
    rot_fwd = np.clip(0.18 + 0.68 * rot_halo / max(float(rot_halo.max()), 1e-6), 0.0, 1.0).astype(np.float32)
    rot_hits = hunter.rank_piece_candidates(
        "rot30-greek",
        "+n",
        {"unet": rot_fwd},
        {"unet": flat_18},
        mask,
        pixel_size_um=um,
        target_area_cm2=1.0,
        max_candidates=2,
    )
    assert rot_hits and rot_hits[0].score >= 40.0
