"""Cross-architecture anti-pareidolia consensus & 4 cm^2 First Letters candidate ranker.

Pure NumPy / SciPy / Pillow module (zero PyTorch dependency) designed directly from the
empirical lessons of Step 1 (``PHerc0139 w040`` live HerculeX verification):

1. **Multi-architecture geometric consensus:** combines genuinely independent model families
   (e.g., 3D U-Net + ResNet3D-50 ``v8-in`` + ResNet-152 3D ``Hecate``) so single-family
   artifacts (such as ``argus_v3_ik_clean``'s 4.64% air-gap firing) are crushed.
2. **Dual-face normal-polarity asymmetry:** on an unopened scroll we do not know whether ink
   sits on the ``+n`` or ``-n`` side of a fitted sheet. Running both directions tests BOTH faces
   simultaneously while penalizing symmetric CT cracks/voids/wrinkles that fire equally in both
   directions.
3. **CT papyrus-continuity gate:** masks out low-intensity CT air pockets/cracks so void halos
   cannot inflate candidate scores.
4. **Physical-area window ranking:** ranks non-overlapping ``4 cm^2`` (First Letters target)
   and ``1 cm^2`` (early micro-hit) windows by cross-architecture spatial correlation, stroke-scale
   connected-component coherence, and directional consensus ink mass.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage

# Monotonic provenance versions embedded in Stage A/B resume fingerprints so ranker or
# model-support-mask changes always invalidate stale score checkpoints without discarding
# independently verified HerculeX mesh exports.
RANKER_SCORER_VERSION = 4
SUPPORT_RULE_VERSION = 2

# ------------------------------------------------------------------------------------------
# CT papyrus gate & cross-architecture directional consensus
# ------------------------------------------------------------------------------------------


def papyrus_continuity_mask(
    ct_mid: np.ndarray,
    valid: np.ndarray,
    *,
    min_ct_floor: float = 60.0,
    max_ct_cap: float = 85.0,
) -> np.ndarray:
    """Boolean mask selecting continuous papyrus (suppressing empty CT air voids and cracks).

    Accepts either a 2D ``[H, W]`` middle CT slice or a 3D ``[Z_slab, H, W]`` central slab (taking
    ``max_z`` so a slightly depth-offset sheet still registers as intact papyrus). Anchors the
    adaptive threshold to the papyrus mode (median / upper-quartile) with a bimodal air-valley
    floor (default ``60.0``, above ``30..60`` CT air and below ``80..220`` papyrus) so pieces with
    ``>= 12%`` air never collapse the threshold into the air band.
    """
    ct = np.asarray(ct_mid, dtype=np.float32)
    if ct.ndim == 3:
        ct = ct.max(axis=0)
    if ct.ndim != 2:
        raise ValueError(f"ct_mid must be 2D or 3D [Z, H, W], got shape {ct.shape}")
    val = np.asarray(valid, dtype=bool)
    if ct.shape != val.shape:
        raise ValueError(f"ct_mid shape {ct.shape} != valid shape {val.shape}")
    if not val.any():
        return np.zeros_like(val, dtype=bool)
    smooth = ndimage.uniform_filter(np.where(val, ct, 0.0), size=9, mode="constant")
    weight = ndimage.uniform_filter(val.astype(np.float32), size=9, mode="constant")
    local_ct = np.divide(smooth, weight, out=np.zeros_like(smooth), where=weight > 1e-4)
    vals = local_ct[val]
    floor = float(min_ct_floor)
    cap = max(floor, float(max_ct_cap))
    q50 = float(np.quantile(vals, 0.50))
    if q50 >= floor:
        anchor = q50 * 0.60
    else:
        anchor = float(np.quantile(vals, 0.75)) * 0.55
    adaptive = min(cap, max(floor, anchor))
    return val & (local_ct >= adaptive)


def calibrate_hecate(prob: np.ndarray) -> np.ndarray:
    """Power-calibrate Hecate 9.6um probabilities (``sqrt(p)``) to match U-Net operating scale.

    Empirically verified on Step 2 (never-seen PHerc0841 & w040): Hecate's best Dice sits at ~0.20
    while U-Net models sit at ~0.45-0.55; ``sqrt(0.20) = 0.45`` aligns both families cleanly while
    keeping ``0.000%`` air-gap false-positive rate.
    """
    return np.sqrt(np.clip(np.asarray(prob, dtype=np.float32), 0.0, 1.0))


def cross_architecture_consensus(
    family_maps: dict[str, np.ndarray],
    opposite_maps: dict[str, np.ndarray] | None = None,
    *,
    valid: np.ndarray | None = None,
    floor: float = 0.02,
    polarity_scale: float = 0.25,
) -> dict[str, np.ndarray]:
    """Compute geometric-mean consensus and polarity-gated directional consensus across families.

    Args:
        family_maps: mapping ``family_name -> float32 [H, W]`` probability map in ``[0, 1]`` for
            the candidate face (e.g., ``+n``).
        opposite_maps: optional matching ``family_name -> float32 [H, W]`` for the reversed depth
            direction (``-n``). When supplied, pixels where the opposite face is equally bright
            are suppressed.
        valid: optional boolean validity/papyrus mask.
        floor: baseline probability floor subtracted before geometric mean (crushes near-zero
            disagreements across families).
        polarity_scale: forward-minus-opposite margin required for full directional weight (1.0).

    Returns dict with ``mean``, ``geom_consensus``, ``polarity_margin``, and ``directional``.
    """
    if not family_maps:
        raise ValueError("family_maps must contain at least one model family")
    names = sorted(family_maps)
    arrs = [np.clip(np.asarray(family_maps[k], dtype=np.float32), 0.0, 1.0) for k in names]
    shape = arrs[0].shape
    if any(a.shape != shape for a in arrs):
        raise ValueError("All family probability maps must share the same (H, W) shape")
    mask = np.ones(shape, dtype=bool) if valid is None else np.asarray(valid, dtype=bool)

    mean_fwd = np.mean(arrs, axis=0, dtype=np.float32)
    denom = max(1.0 - float(floor), 1e-4)
    shifted = [np.clip((a - floor) / denom, 0.0, 1.0) for a in arrs]
    prod = np.ones(shape, dtype=np.float32)
    for s in shifted:
        prod *= s
    geom = np.power(prod, 1.0 / len(shifted), dtype=np.float32)

    if opposite_maps is not None:
        common = [k for k in names if k in opposite_maps]
        if not common:
            raise ValueError("opposite_maps shares no keys with family_maps")
        mean_opp = np.mean(
            [np.clip(np.asarray(opposite_maps[k], dtype=np.float32), 0.0, 1.0) for k in common],
            axis=0,
            dtype=np.float32,
        )
        margin = mean_fwd - mean_opp
        pol_weight = np.clip(margin / max(float(polarity_scale), 1e-4), 0.0, 1.0)
    else:
        margin = np.zeros(shape, dtype=np.float32)
        pol_weight = np.ones(shape, dtype=np.float32)

    directional = geom * pol_weight
    mean_fwd = np.where(mask, mean_fwd, 0.0)
    geom = np.where(mask, geom, 0.0)
    margin = np.where(mask, margin, 0.0)
    directional = np.where(mask, directional, 0.0)
    return {
        "mean": mean_fwd.astype(np.float32, copy=False),
        "geom_consensus": geom.astype(np.float32, copy=False),
        "polarity_margin": margin.astype(np.float32, copy=False),
        "directional": directional.astype(np.float32, copy=False),
    }


def _stroke_coherence_score(binary_ink: np.ndarray, pixel_size_um: float) -> tuple[float, int]:
    """Measure the fraction of ink pixels in letter-stroke-scale connected components.

    Greek letters on Herculaneum papyri are ~2.5-6 mm tall with ~0.25-0.9 mm stroke width.
    Connected components between ~0.04 mm^2 and ~25 mm^2 represent plausible strokes/letters,
    rejecting 1-2 px speckle noise and giant saturated artifact slabs.
    """
    mask = np.asarray(binary_ink, dtype=bool)
    total = int(mask.sum())
    if total == 0:
        return 0.0, 0
    px_mm2 = (float(pixel_size_um) * 1e-3) ** 2
    min_px = max(16, round(0.04 / px_mm2))
    max_px = max(min_px * 4, round(25.0 / px_mm2))
    labeled, count = ndimage.label(mask)
    if count == 0:
        return 0.0, 0
    sizes = np.bincount(labeled.ravel())[1:]
    good = (sizes >= min_px) & (sizes <= max_px)
    good_px = int(sizes[good].sum())
    good_components = int(good.sum())
    return float(good_px / total), good_components


def _thin_stroke_fraction(
    binary_ink: np.ndarray,
    pixel_size_um: float,
    *,
    max_stroke_radius_mm: float = 0.45,
) -> float:
    """Fraction of ink pixels belonging to letter-scale thin strokes (rejecting solid clouds).

    Uses an exact Euclidean morphological opening of radius ``max_stroke_radius_mm`` (default
    ``0.45 mm``, i.e. ``0.90 mm`` / ``~96 px`` diameter at ``9.36 um``) via two distance
    transforms: real Herculaneum Greek strokes (``~0.15–0.70 mm`` wide) have zero opening core
    and score ``1.0``, whereas ``120–400 px`` (``1.1–4.0 mm``) single- or dual-sided clouds
    collapse toward ``0.0``.
    """
    mask = np.asarray(binary_ink, dtype=bool)
    total = int(mask.sum())
    if total == 0:
        return 0.0
    px_mm = float(pixel_size_um) * 1e-3
    r_cloud_px = max(6.0, float(max_stroke_radius_mm) / max(px_mm, 1e-6))
    dt = ndimage.distance_transform_edt(mask)
    cloud_core = dt > r_cloud_px
    if not cloud_core.any():
        return 1.0
    cloud_mask = mask & (ndimage.distance_transform_edt(~cloud_core) <= r_cloud_px)
    return float(1.0 - int(cloud_mask.sum()) / total)


def _component_circularity(binary_ink: np.ndarray, pixel_size_um: float) -> float:
    """Area-weighted isoperimetric circularity (``4 * pi * A / P^2``) of stroke-scale components.

    Branched, curved, and looped Herculaneum Greek pen strokes (``PHerc0841``, ``PHerc0306B``,
    ``PHerc0211``, synthetic letters) sit in a mid-range band (``0.18–0.42``), whereas isotropic
    smooth Gaussian noise blobs (``sigma = 25–120 px``) and rectangular recto-fiber clouds
    (``#96``) are compact (``0.58–0.80``), and percolating crackle webs collapse below ``0.12``.
    """
    circ, _, _ = _component_morphology_metrics(binary_ink, pixel_size_um)
    return circ


def _component_morphology_metrics(
    binary_ink: np.ndarray,
    pixel_size_um: float,
    *,
    labeled: np.ndarray | None = None,
    count: int | None = None,
) -> tuple[float, float, float]:
    """Vectorized rotation-invariant component geometry: ``(circularity, ellipse_fill, elongation)``.

    Evaluates all stroke-scale connected components (``area >= 0.04 mm^2``):
      - ``circularity``: area-weighted isoperimetric ratio ``4 * pi * A / P^2`` (crackle webs
        ``0.01–0.11`` << Greek letters ``0.18–0.42`` << solid clouds/blobs ``0.58–0.80``).
      - ``ellipse_fill``: area-weighted ratio ``A / (4 * pi * sqrt(lambda_1 * lambda_2))`` of each
        component's area to its equivalent 2nd-moment inertia ellipse (meandering zero-crossing
        crackle contours ``0.10–0.26`` << real Greek letters ``0.38–0.70``).
      - ``elongation``: area-weighted inertia-ellipse aspect ratio ``sqrt(lambda_1 / lambda_2)``
        (Greek letters ``1.2–2.8`` << elongated fiber streaks ``6.0–12.0`` at any rotation angle).
    """
    mask = np.asarray(binary_ink, dtype=bool)
    if not mask.any():
        return 1.0, 0.0, 1.0
    px_mm2 = (float(pixel_size_um) * 1e-3) ** 2
    min_px = max(16, round(0.04 / px_mm2))
    if labeled is None or count is None:
        labeled, count = ndimage.label(mask)
    if count == 0:
        return 1.0, 0.0, 1.0

    ys, xs = np.nonzero(mask)
    ids = labeled[ys, xs]
    areas = np.bincount(ids, minlength=count + 1)[1:].astype(np.float64)
    good = areas >= min_px
    if not good.any():
        return 1.0, 0.0, 1.0

    perim_mask = mask & ~ndimage.binary_erosion(mask)
    perims = np.bincount(labeled[perim_mask].ravel(), minlength=count + 1)[1:].astype(np.float64)

    # Center coordinates before squaring to keep second-moment sums numerically exact.
    h, w = mask.shape
    yf = ys.astype(np.float64) - (0.5 * h)
    xf = xs.astype(np.float64) - (0.5 * w)
    sum_x = np.bincount(ids, weights=xf, minlength=count + 1)[1:]
    sum_y = np.bincount(ids, weights=yf, minlength=count + 1)[1:]
    sum_xx = np.bincount(ids, weights=xf * xf, minlength=count + 1)[1:]
    sum_yy = np.bincount(ids, weights=yf * yf, minlength=count + 1)[1:]
    sum_xy = np.bincount(ids, weights=xf * yf, minlength=count + 1)[1:]

    a = areas[good]
    p = np.maximum(perims[good], 1.0)
    circ = np.minimum(1.0, (4.0 * np.pi * a) / (p * p))

    mx = sum_x[good] / a
    my = sum_y[good] / a
    cxx = np.maximum(0.0, sum_xx[good] / a - mx * mx) + 1e-6
    cyy = np.maximum(0.0, sum_yy[good] / a - my * my) + 1e-6
    cxy = sum_xy[good] / a - mx * my
    tr = cxx + cyy
    disc = np.sqrt(np.maximum(0.0, (cxx - cyy) ** 2 + 4.0 * cxy * cxy))
    lam1 = np.maximum(1e-6, 0.5 * (tr + disc))
    lam2 = np.maximum(1e-6, 0.5 * (tr - disc))
    elong = np.sqrt(lam1 / lam2)
    ell_area = np.maximum(4.0 * np.pi * np.sqrt(lam1 * lam2), 1.0)
    ell_fill = np.minimum(1.0, a / ell_area)

    total_a = float(np.sum(a))
    return (
        float(np.sum(a * circ) / total_a),
        float(np.sum(a * ell_fill) / total_a),
        float(np.sum(a * elong) / total_a),
    )


def _gradient_nematic_coherence(directional_map: np.ndarray, binary_ink: np.ndarray) -> float:
    """Rotation-invariant gradient nematic order ``|sum w * exp(i * 2 * theta)| / sum w``.

    Parallel one-sided papyrus fibers (at any angle 0..180 deg) align nearly all ink gradients along
    one axis (``0.78–0.94``), whereas multi-directional Greek pen strokes stay isotropic
    (``0.04–0.35``).
    """
    mask = np.asarray(binary_ink, dtype=bool)
    if int(mask.sum()) < 32:
        return 0.0
    smooth = ndimage.gaussian_filter(np.asarray(directional_map, dtype=np.float32), sigma=2.0)
    gy, gx = np.gradient(smooth)
    mag = np.hypot(gx, gy)
    sel = mask & (mag > 1e-4)
    if not sel.any():
        return 0.0
    gxs = gx[sel].astype(np.float64)
    gys = gy[sel].astype(np.float64)
    ms = mag[sel].astype(np.float64)
    # cos(2*theta) = (gx^2 - gy^2) / mag^2, sin(2*theta) = 2*gx*gy / mag^2 -> avoids trig calls!
    inv_m = 1.0 / np.maximum(ms, 1e-12)
    c2 = np.sum((gxs * gxs - gys * gys) * inv_m)
    s2 = np.sum((2.0 * gxs * gys) * inv_m)
    return float(np.hypot(c2, s2) / max(float(np.sum(ms)), 1e-12))


def _mean_pairwise_corr(maps: list[np.ndarray], mask: np.ndarray) -> float:
    """Mean pairwise Pearson correlation across independent model families inside ``mask``."""
    if len(maps) < 2:
        return 1.0
    m = np.asarray(mask, dtype=bool)
    if int(m.sum()) < 64:
        return 0.0
    vecs = [np.asarray(a, dtype=np.float64)[m] for a in maps]
    corrs: list[float] = []
    for i in range(len(vecs)):
        vi = vecs[i] - vecs[i].mean()
        ni = float(np.linalg.norm(vi))
        for j in range(i + 1, len(vecs)):
            vj = vecs[j] - vecs[j].mean()
            nj = float(np.linalg.norm(vj))
            if ni < 1e-8 or nj < 1e-8:
                corrs.append(0.0)
            else:
                corrs.append(float(np.dot(vi, vj) / (ni * nj)))
    return float(np.mean(corrs)) if corrs else 0.0


# ------------------------------------------------------------------------------------------
# Sliding physical-area candidate window ranker
# ------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class CandidateWindow:
    piece: str
    face: str
    y0: int
    x0: int
    size_px: int
    target_area_cm2: float
    score: float
    papyrus_coverage: float
    ink_area_frac: float
    directional_mean: float
    polarity_margin_on_ink: float
    cross_arch_corr: float
    stroke_coherence: float
    stroke_components: int
    family_means: dict[str, float]
    actual_area_cm2: float = 0.0
    clamped_to_piece: bool = False
    window_face_ratio: float = 1.0
    window_face_asymmetry: float = 0.0
    thin_stroke_frac: float = 1.0
    component_circularity: float = 0.0
    inertia_ellipse_fill: float = 1.0
    component_elongation: float = 1.0
    gradient_nematic_coherence: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def physical_window_px(area_cm2: float, pixel_size_um: float) -> int:
    """Side length in pixels of a square patch with physical area ``area_cm2``."""
    side_cm = float(np.sqrt(area_cm2))
    return max(64, round(side_cm / (float(pixel_size_um) * 1e-4)))


def rank_piece_candidates(
    piece_name: str,
    face_label: str,
    family_maps: dict[str, np.ndarray],
    opposite_maps: dict[str, np.ndarray] | None,
    papyrus_mask: np.ndarray,
    *,
    pixel_size_um: float,
    target_area_cm2: float = 1.0,
    stride_frac: float = 0.5,
    min_coverage: float = 0.40,
    directional_threshold: float = 0.28,
    max_candidates: int = 8,
    nms_overlap: float = 0.35,
) -> list[CandidateWindow]:
    """Scan one piece/face with a physical-area window and return top non-overlapping candidates."""
    cons = cross_architecture_consensus(family_maps, opposite_maps, valid=papyrus_mask)
    directional = cons["directional"]
    geom_fwd = cons["geom_consensus"]
    margin = cons["polarity_margin"]
    if opposite_maps is not None:
        cons_opp = cross_architecture_consensus(opposite_maps, family_maps, valid=papyrus_mask)
        directional_opp = cons_opp["directional"]
        geom_opp = cons_opp["geom_consensus"]
    else:
        directional_opp = None
        geom_opp = None
    mask = np.asarray(papyrus_mask, dtype=bool)
    h, w = mask.shape
    ideal_win = physical_window_px(target_area_cm2, pixel_size_um)
    win = min(ideal_win, h, w)
    if win < 64:
        return []
    clamped_to_piece = win < ideal_win
    actual_area_cm2 = round(float((win * float(pixel_size_um) * 1e-4) ** 2), 4)
    stride = max(32, round(win * stride_frac))

    ys = list(range(0, max(1, h - win + 1), stride))
    if ys[-1] != h - win:
        ys.append(h - win)
    xs = list(range(0, max(1, w - win + 1), stride))
    if xs[-1] != w - win:
        xs.append(w - win)

    names = sorted(family_maps)
    fam_list = [np.asarray(family_maps[k], dtype=np.float32) for k in names]
    raw_hits: list[CandidateWindow] = []

    for y0 in ys:
        y1 = y0 + win
        for x0 in xs:
            x1 = x0 + win
            sub_mask = mask[y0:y1, x0:x1]
            cov = float(sub_mask.mean())
            if cov < min_coverage:
                continue
            sub_dir = directional[y0:y1, x0:x1]
            dir_vals = sub_dir[sub_mask]
            ink_bin = sub_mask & (sub_dir >= directional_threshold)
            ink_frac = float(ink_bin.sum() / max(int(sub_mask.sum()), 1))
            if ink_frac < 0.002:
                continue

            dir_mean = float(dir_vals.mean())
            if directional_opp is not None and geom_opp is not None:
                dir_opp_mean = float(directional_opp[y0:y1, x0:x1][sub_mask].mean())
                win_face_ratio = float(dir_mean / max(dir_opp_mean, 1e-6))
                win_face_asym = float(
                    (dir_mean - dir_opp_mean) / max(dir_mean + dir_opp_mean, 1e-6)
                )
                # Window-level single-face dominance: crushes symmetric two-face noise blobs
                # and complementary delamination mosaics while leaving true single-face writing intact.
                face_dom_factor = float(np.clip((win_face_asym - 0.20) / 0.35, 0.0, 1.0) ** 1.5)
                # Unbiased active-union polarity margin (averages over BOTH faces' bright pixels,
                # eliminating the fwd > opp selection bias that inflated random noise).
                active_union = sub_mask & (
                    (geom_fwd[y0:y1, x0:x1] >= directional_threshold)
                    | (geom_opp[y0:y1, x0:x1] >= directional_threshold)
                )
                ink_margin = (
                    float(margin[y0:y1, x0:x1][active_union].mean()) if active_union.any() else 0.0
                )
            else:
                win_face_ratio = 1.0
                win_face_asym = 1.0
                face_dom_factor = 1.0
                ink_margin = 0.5

            corr = _mean_pairwise_corr([a[y0:y1, x0:x1] for a in fam_list], sub_mask)
            labeled_ink, n_lbl = ndimage.label(ink_bin)
            if n_lbl > 0:
                px_mm2 = (float(pixel_size_um) * 1e-3) ** 2
                min_px = max(16, round(0.04 / px_mm2))
                max_px = max(min_px * 4, round(25.0 / px_mm2))
                sizes = np.bincount(labeled_ink.ravel())[1:]
                good_sz = (sizes >= min_px) & (sizes <= max_px)
                coherence = float(int(sizes[good_sz].sum()) / max(int(ink_bin.sum()), 1))
                n_comp = int(good_sz.sum())
            else:
                coherence, n_comp = 0.0, 0
            # Evaluate anti-cloud morphology on bright stroke cores (>=0.60 when present) so U-Net
            # halos around dense real Greek columns don't merge adjacent letters, combined with a
            # wider 0.58 mm halo check & rotation-invariant two-sided geometry controls:
            #   - isoperimetric circularity band-pass: rejects BOTH solid clouds/blobs (>=0.55) AND
            #     percolating meandering crackle webs (<=0.12), leaving Greek strokes (0.19-0.42) at 1.0.
            #   - inertia-ellipse fill ratio: rejects hollow/meandering crackle webs & broken arcs
            #     (0.10-0.38) while leaving real Greek strokes (0.50-0.74) at 1.0.
            #   - gradient nematic coherence & component elongation: rejects one-sided parallel and
            #     crossed fiber streaks at any rotation angle (0..180 deg) without penalizing letters.
            core_bin = sub_mask & (sub_dir >= 0.60)
            core_ok = int(core_bin.sum()) >= max(200, int(0.005 * int(sub_mask.sum())))
            thin_core = _thin_stroke_fraction(
                core_bin if core_ok else ink_bin, pixel_size_um, max_stroke_radius_mm=0.45
            )
            thin_halo = _thin_stroke_fraction(ink_bin, pixel_size_um, max_stroke_radius_mm=0.58)
            thin_frac = float(np.sqrt(max(0.0, thin_core) * max(0.0, thin_halo)))
            thin_factor = float(np.clip(thin_frac, 0.0, 1.0) ** 1.5)

            comp_circ, ell_fill, comp_elong = _component_morphology_metrics(
                ink_bin, pixel_size_um, labeled=labeled_ink, count=n_lbl
            )
            circ_upper = float(np.clip((0.70 - comp_circ) / 0.30, 0.05, 1.0) ** 2.0)
            circ_lower = float(np.clip((comp_circ - 0.07) / 0.10, 0.02, 1.0) ** 2.0)
            noncirc_factor = circ_upper * circ_lower
            ellipse_fill_factor = float(np.clip((ell_fill - 0.34) / 0.12, 0.02, 1.0) ** 2.0)
            nematic_coh = _gradient_nematic_coherence(sub_dir, ink_bin)
            isotropy_factor = float(np.clip((0.72 - nematic_coh) / 0.32, 0.04, 1.0) ** 2.0)
            elong_factor = float(np.clip((5.5 - comp_elong) / 2.2, 0.05, 1.0) ** 2.0)

            # Saturating ink-density factor: real dense Greek columns on [0.25, 0.75]-smoothed
            # U-Nets span ~5%-38% at directional>=0.28; roll off saturated fog slabs >42%.
            density_factor = float(np.sqrt(min(ink_frac / 0.08, 1.0))) * (
                1.0 if ink_frac <= 0.42 else max(0.05, 1.0 - (ink_frac - 0.42) / 0.25)
            )
            # Component richness factor: reward multiple letter-sized strokes (saturating at 10)
            comp_factor = min(n_comp / 10.0, 1.0)
            corr_factor = max(0.0, corr)
            # Calibrated for [0.25, 0.75] BCE-smoothed U-Nets (real writing active-union margin ~0.25-0.40)
            pol_factor = float(np.clip(ink_margin / 0.35, 0.0, 1.0) ** 1.5)
            ink_strength = float(sub_dir[ink_bin].mean()) if ink_bin.any() else 0.0
            strength_factor = float(np.clip((ink_strength - 0.25) / 0.40, 0.20, 1.0))

            score = float(
                100.0
                * (0.30 + 0.70 * corr_factor)
                * (0.25 + 0.75 * coherence)
                * (0.35 + 0.65 * comp_factor)
                * pol_factor
                * face_dom_factor
                * thin_factor
                * noncirc_factor
                * ellipse_fill_factor
                * isotropy_factor
                * elong_factor
                * strength_factor
                * density_factor
                * np.sqrt(cov)
            )
            fam_means = {k: float(family_maps[k][y0:y1, x0:x1][sub_mask].mean()) for k in names}
            raw_hits.append(
                CandidateWindow(
                    piece=piece_name,
                    face=face_label,
                    y0=int(y0),
                    x0=int(x0),
                    size_px=int(win),
                    target_area_cm2=float(target_area_cm2),
                    score=score,
                    papyrus_coverage=cov,
                    ink_area_frac=ink_frac,
                    directional_mean=dir_mean,
                    polarity_margin_on_ink=ink_margin,
                    cross_arch_corr=corr,
                    stroke_coherence=coherence,
                    stroke_components=n_comp,
                    family_means=fam_means,
                    actual_area_cm2=actual_area_cm2,
                    clamped_to_piece=clamped_to_piece,
                    window_face_ratio=round(win_face_ratio, 4),
                    window_face_asymmetry=round(win_face_asym, 4),
                    thin_stroke_frac=round(thin_frac, 4),
                    component_circularity=round(comp_circ, 4),
                    inertia_ellipse_fill=round(ell_fill, 4),
                    component_elongation=round(comp_elong, 4),
                    gradient_nematic_coherence=round(nematic_coh, 4),
                )
            )

    # Greedy 2D IoU non-maximum suppression within this piece/face
    raw_hits.sort(key=lambda c: -c.score)
    kept: list[CandidateWindow] = []
    for cand in raw_hits:
        if len(kept) >= max_candidates:
            break
        overlaps = False
        for prev in kept:
            iy0, ix0 = max(cand.y0, prev.y0), max(cand.x0, prev.x0)
            iy1 = min(cand.y0 + cand.size_px, prev.y0 + prev.size_px)
            ix1 = min(cand.x0 + cand.size_px, prev.x0 + prev.size_px)
            inter = max(0, iy1 - iy0) * max(0, ix1 - ix0)
            union = cand.size_px**2 + prev.size_px**2 - inter
            if union > 0 and (inter / union) > nms_overlap:
                overlaps = True
                break
        if not overlaps:
            kept.append(cand)
    return kept


def _base_face_label(face: str) -> str:
    """Strip ``@dz...`` suffix so ``+n@dz-2`` and ``+n@dz+0`` share one physical face key."""
    return str(face).split("@", 1)[0]


def deduplicate_candidates_across_shifts(
    candidates: list[dict[str, Any]],
    *,
    overlap_threshold: float = 0.35,
) -> list[dict[str, Any]]:
    """NMS across depth shifts and window scales on the same ``(unit, piece, base_face)``.

    Uses intersection-over-smaller-area (``inter / min(area_a, area_b)``) so a ``1 cm^2`` hit
    sitting inside the same ``4 cm^2`` spot (or identical spots at ``dz=-2, 0, +2``) collapses to
    its single highest-scoring representative instead of flooding Top-N exports.
    """
    ordered = sorted(candidates, key=lambda c: -float(c["score"]))
    kept: list[dict[str, Any]] = []
    merged_counts: list[int] = []
    for cand in ordered:
        key = (
            str(cand.get("unit", "")),
            str(cand["piece"]),
            _base_face_label(str(cand["face"])),
        )
        cy0, cx0, csz = int(cand["y0"]), int(cand["x0"]), int(cand["size_px"])
        c_area = max(1, csz * csz)
        matched_idx: int | None = None
        for idx, prev in enumerate(kept):
            pkey = (
                str(prev.get("unit", "")),
                str(prev["piece"]),
                _base_face_label(str(prev["face"])),
            )
            if pkey != key:
                continue
            py0, px0, psz = int(prev["y0"]), int(prev["x0"]), int(prev["size_px"])
            iy0, ix0 = max(cy0, py0), max(cx0, px0)
            iy1, ix1 = min(cy0 + csz, py0 + psz), min(cx0 + csz, px0 + psz)
            inter = max(0, iy1 - iy0) * max(0, ix1 - ix0)
            denom = min(c_area, max(1, psz * psz))
            if inter / denom > overlap_threshold:
                matched_idx = idx
                break
        if matched_idx is None:
            kept.append(dict(cand))
            merged_counts.append(1)
        else:
            merged_counts[matched_idx] += 1
    for item, count in zip(kept, merged_counts):
        item["merged_variants"] = count
    return kept


def candidate_strip_panel_order(
    family_names: list[str] | tuple[str, ...], *, has_opposite: bool = True
) -> list[str]:
    """Exact left-to-right column labels produced by :func:`save_candidate_strip`."""
    cols = ["ct_mid", *sorted(family_names), "directional_consensus"]
    if has_opposite:
        cols.append("opposite_mean")
    return cols


# ------------------------------------------------------------------------------------------
# Contact-sheet rendering for human / blind visual inspection
# ------------------------------------------------------------------------------------------


def _to_u8_panel(arr: np.ndarray, valid: np.ndarray, out_px: int, *, is_ct: bool = False) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    v = np.asarray(valid, dtype=bool)
    if is_ct:
        if v.any():
            lo, hi = np.percentile(a[v], (2, 98))
            norm = np.clip((a - lo) / max(float(hi - lo), 1.0), 0.0, 1.0)
        else:
            norm = np.zeros_like(a)
        u8 = np.rint(norm * 255.0).astype(np.uint8)
    else:
        u8 = np.rint(np.clip(a, 0.0, 1.0) * 255.0).astype(np.uint8)
    rgb = np.stack([u8, u8, u8], axis=-1)
    rgb[~v] = (32, 18, 48)  # dark purple = masked void/uncovered
    img = Image.fromarray(rgb)
    if img.size != (out_px, out_px):
        img = img.resize((out_px, out_px), Image.Resampling.BILINEAR)
    return np.asarray(img)


def save_candidate_strip(
    out_path: Path,
    *,
    ct_mid: np.ndarray,
    valid: np.ndarray,
    family_maps: dict[str, np.ndarray],
    consensus: np.ndarray,
    opposite_mean: np.ndarray | None = None,
    panel_px: int = 512,
) -> Path:
    """Save a 1-row visual strip: ``[CT | Family 1 | Family 2 | ... | Consensus | Opposite]``."""
    panels = [_to_u8_panel(ct_mid, valid, panel_px, is_ct=True)]
    for name in sorted(family_maps):
        panels.append(_to_u8_panel(family_maps[name], valid, panel_px))
    panels.append(_to_u8_panel(consensus, valid, panel_px))
    if opposite_mean is not None:
        panels.append(_to_u8_panel(opposite_mean, valid, panel_px))
    strip = np.concatenate(panels, axis=1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(strip).save(out_path)
    return out_path
