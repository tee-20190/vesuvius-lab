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
