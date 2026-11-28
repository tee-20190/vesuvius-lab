"""CT laminar-sheet quality scoring, 17-scroll ranking, and calibration against grown patches.

Streams Level-5 outlines and stratified Level-0 OME-Zarr CT (+ optional ``m7`` surface-prediction)
slabs over anonymous HTTPS using :class:`vesuvius_lab.surface_growth.HttpZarrReader` with an
atomic ``D:`` chunk cache. Scores four physical dimensions on a unified micrometer length scale
across both ``9.362 um`` and ``8.640 um`` scans:

1. **Laminar coherence / parallelism** (3D structure-tensor planarity, nematic normal alignment,
   normal-to-tangential gradient anisotropy, axial sheet verticality ``1 - |n_z|``).
2. **Fiber & layer contrast** (sheet-wall gradient magnitude, P90-P10 dynamic range, sheet-vs-gap
   amplitude, tangential fiber contrast).
3. **Flat wrap separation** (1D normal-axis autocorrelation air-gap trough & periodic wrap
   modulation in physical micrometers, plus dark inter-wrap gap share).
4. **Crush level** (inverse preservation combining fold tilt, fused/low-contrast loss, void
   fragmentation, and Level-5 macro cross-section flattening/solidity).

Holdout & prize guards:
- ``PHerc1447`` (sealed) and ``PHerc0841`` (reserved for final quantitative evaluation) are
  unconditionally refused.
- Every eligible scroll is validated through ``prizes.validate_prize_volume(..., "first_letters")``.
- Awarded ``PHerc0846B`` (``20250804142305``, ``9.362 um``) is exposed strictly as a read-only
  known-answer calibration anchor, never as a First Letters target.
"""

from __future__ import annotations

import concurrent.futures
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import binary_erosion, gaussian_filter
from scipy.spatial import ConvexHull, QhullError
from scipy.stats import spearmanr

from . import prizes
from . import surface_growth as sg

FORBIDDEN_HOLDOUT_SCROLLS = frozenset({"PHerc1447", "PHerc0841"})

# Read-only known-answer calibration anchor (awarded 2026-11-24; NOT First Letters eligible).
AWARDED_ANCHOR_SPEC = sg.EligibleVolumeSpec(
    scroll="PHerc0846B",
    volume_id="20250804142305",
    scan_suffix="9.362um-1.2m-113keV",
    pixel_um=9.362,
    umbilicus_file=None,
    masked_ct=True,
)
AWARDED_ANCHOR_BASELINE = {
    "scroll": "PHerc0846B",
    "volume_id": "20250804142305",
    "pixel_um": 9.362,
    "brighter_share": 0.4771,
    "peak_within_2_share": 0.2935,
    "awarded_seeds_xyz": {
        "yellow": [3824.91, 3244.59, 6903.59],
        "green": [3485.86, 3510.15, 6382.27],
        "magenta": [3411.54, 3611.34, 5236.04],
        "orange": [3257.14, 3742.47, 4682.56],
        "blue": [2985.43, 3806.64, 4150.14],
    },
}

REFERENCE_PIXEL_UM = 9.362
DEFAULT_SLAB_HALF = 64  # 128^3 level-0 cube (~1.1-1.2 mm per side, ~8-12 wraps)
CLEAN_SLAB_CT_THRESHOLD = 65.0
CLEAN_SLAB_SEED_THRESHOLD = 72.0


def _clip01(value: float) -> float:
    return float(np.clip(float(value), 0.0, 1.0))


def _guard_scroll_allowed(scroll: str, *, allow_calibration_anchor: bool = False) -> sg.EligibleVolumeSpec:
    if scroll in FORBIDDEN_HOLDOUT_SCROLLS:
        raise ValueError(
            f"{scroll!r} is a sealed/reserved holdout scroll and may NEVER be scanned or tuned on."
        )
    if allow_calibration_anchor and scroll == AWARDED_ANCHOR_SPEC.scroll:
        return AWARDED_ANCHOR_SPEC
    return sg.get_eligible_spec(scroll)


def score_ct_slab(
    vol: np.ndarray,
    *,
    pixel_um: float = REFERENCE_PIXEL_UM,
    m7_vol: np.ndarray | None = None,
) -> dict[str, Any]:
    """Score a 3D uint8 CT slab (and optional aligned ``m7`` slab) for laminar-sheet quality.

    Parameters are normalized to physical micrometers relative to ``9.362 um`` so ``8.640 um``
    and ``9.362 um`` volumes are evaluated on identical physical scales.
    """
    arr = np.asarray(vol)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D CT slab (Z, Y, X), got shape {arr.shape}")
    if min(arr.shape) < 32:
        raise ValueError(f"CT slab side length must be >= 32 voxels, got {arr.shape}")

    mask = arr > 0
    fill = float(mask.mean())
    vals = arr[mask].astype(np.float32)
    if vals.size < 1000 or fill < 0.25:
        return {
            "empty": True,
            "fill": round(fill, 4),
            "ct_laminar_score": 0.0,
            "laminar_coherence_score": 0.0,
            "layer_contrast_score": 0.0,
            "wrap_separation_score": 0.0,
            "preservation_score": 0.0,
            "crush_level": 100.0,
            "m7_sheet_score": 0.0 if m7_vol is not None else None,
            "seed_quality_score": 0.0,
        }

    p10, p25, p50, p75, p90 = (float(v) for v in np.percentile(vals, [10, 25, 50, 75, 90]))
    ct_std = float(vals.std())
    iqr = p75 - p25
    dyn = p90 - p10
    dark_gap = float((vals < (p50 - 15.0)).mean())
    void_frac = float((vals < 50.0).mean())

    # Central Z band (up to 64 slices) for fast, exact 3D structure tensor
    z_dim, y_dim, x_dim = arr.shape
    z_half = min(32, z_dim // 2)
    zc = z_dim // 2
    sub = arr[zc - z_half : zc + z_half].astype(np.float32)
    smask = sub > 0

    scale = REFERENCE_PIXEL_UM / float(pixel_um)
    s_d = 1.2 * scale
    s_i = 4.5 * scale

    smooth = gaussian_filter(sub, sigma=s_d)
    gz, gy, gx = np.gradient(smooth)
    jzz = gaussian_filter(gz * gz, sigma=s_i)
    jyy = gaussian_filter(gy * gy, sigma=s_i)
    jxx = gaussian_filter(gx * gx, sigma=s_i)
    jzy = gaussian_filter(gz * gy, sigma=s_i)
    jzx = gaussian_filter(gz * gx, sigma=s_i)
    jyx = gaussian_filter(gy * gx, sigma=s_i)

    bz = min(8, sub.shape[0] // 4)
    by = min(12, sub.shape[1] // 4)
    bx = min(12, sub.shape[2] // 4)
    step = 4 if min(sub.shape) >= 48 else 2
    sl = (
        slice(bz, sub.shape[0] - bz, step),
        slice(by, sub.shape[1] - by, step),
        slice(bx, sub.shape[2] - bx, step),
    )
    m_sl = smask[sl]
    if int(m_sl.sum()) < 8:
        m_sl = smask[1:-1:step, 1:-1:step, 1:-1:step]
        sl = (
            slice(1, sub.shape[0] - 1, step),
            slice(1, sub.shape[1] - 1, step),
            slice(1, sub.shape[2] - 1, step),
        )
    if int(m_sl.sum()) < 4:
        return {
            "empty": True,
            "fill": round(fill, 4),
            "ct_laminar_score": 0.0,
            "laminar_coherence_score": 0.0,
            "layer_contrast_score": 0.0,
            "wrap_separation_score": 0.0,
            "preservation_score": 0.0,
            "crush_level": 100.0,
            "m7_sheet_score": 0.0 if m7_vol is not None else None,
            "seed_quality_score": 0.0,
        }

    tensor = np.zeros((*m_sl.shape, 3, 3), dtype=np.float32)
    tensor[..., 0, 0] = jzz[sl]
    tensor[..., 1, 1] = jyy[sl]
    tensor[..., 2, 2] = jxx[sl]
    tensor[..., 0, 1] = tensor[..., 1, 0] = jzy[sl]
    tensor[..., 0, 2] = tensor[..., 2, 0] = jzx[sl]
    tensor[..., 1, 2] = tensor[..., 2, 1] = jyx[sl]

    evals, evecs = np.linalg.eigh(tensor[m_sl])
    l1 = np.maximum(evals[:, 2], 0.0)
    l2 = np.maximum(evals[:, 1], 0.0)
    planarity = (l1 - l2) / np.maximum(l1, 1e-6)
    e1 = evecs[:, :, 2]  # (N, 3) in (z, y, x) order

    w_sum = float(l1.sum())
    weights = (l1 / w_sum) if w_sum > 1e-9 else np.full(len(l1), 1.0 / len(l1), dtype=np.float32)
    q_mat = np.einsum("n,ni,nj->ij", weights, e1, e1)
    q_evals, q_evecs = np.linalg.eigh(q_mat)
    nematic = float(np.clip((3.0 * float(q_evals[2]) - 1.0) / 2.0, 0.0, 1.0))
    dom_n = q_evecs[:, 2].astype(np.float64)
    dom_n /= max(float(np.linalg.norm(dom_n)), 1e-9)
    abs_nz = float(abs(dom_n[0]))

    align = np.abs(e1 @ dom_n)
    coherent_planar = float(((planarity >= 0.55) & (align >= 0.85)).mean())
    plan_med = float(np.median(planarity))
    plan_p75 = float(np.percentile(planarity, 75))
    grad_med = float(np.sqrt(float(np.median(l1))))

    # Directional anisotropy: normal gradient vs tangential (in-sheet fiber) gradient
    ref = np.array([1.0, 0.0, 0.0]) if abs(dom_n[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    t1 = np.cross(dom_n, ref)
    t1 /= max(float(np.linalg.norm(t1)), 1e-9)
    t2 = np.cross(dom_n, t1)
    t2 /= max(float(np.linalg.norm(t2)), 1e-9)

    g_norm = np.abs(gz * dom_n[0] + gy * dom_n[1] + gx * dom_n[2])[smask]
    g_t1 = np.abs(gz * t1[0] + gy * t1[1] + gx * t1[2])[smask]
    g_t2 = np.abs(gz * t2[0] + gy * t2[1] + gx * t2[2])[smask]
    tang_fiber = float(0.5 * (float(g_t1.mean()) + float(g_t2.mean())))
    norm_tang_ratio = float(float(g_norm.mean()) / max(tang_fiber, 1e-4))

    # 1D normal-axis profiles across the cube for wrap separation & periodic air-gap trough
    max_s = min(48, (min(arr.shape) - 8) // 2)
    s_grid = np.arange(-max_s, max_s + 1, dtype=np.float32)
    uv_lim = min(28.0, min(arr.shape) * 0.22)
    uv_grid = np.linspace(-uv_lim, uv_lim, 7, dtype=np.float32)
    c0 = np.array(arr.shape, dtype=np.float32) / 2.0

    ac_len = min(36, len(s_grid) // 2)
    ac_list: list[np.ndarray] = []
    amp_list: list[float] = []
    for u in uv_grid:
        for v in uv_grid:
            pts = c0 + u * t1 + v * t2 + s_grid[:, None] * dom_n[None, :]
            iz = np.clip(np.rint(pts[:, 0]).astype(int), 0, z_dim - 1)
            iy = np.clip(np.rint(pts[:, 1]).astype(int), 0, y_dim - 1)
            ix = np.clip(np.rint(pts[:, 2]).astype(int), 0, x_dim - 1)
            prof = arr[iz, iy, ix].astype(np.float32)
            if float((prof == 0).mean()) > 0.1:
                continue
            p0 = prof - float(prof.mean())
            var = float((p0 * p0).mean())
            if var < 1.0:
                continue
            sm_prof = np.convolve(prof, np.ones(3, dtype=np.float32) / 3.0, mode="valid")
            amp_list.append(float(np.percentile(sm_prof, 85) - np.percentile(sm_prof, 15)))
            ac = np.correlate(p0, p0, mode="full")[len(p0) - 1 :] / (
                var * np.arange(len(p0), 0, -1, dtype=np.float32)
            )
            ac_list.append(ac[:ac_len])

    ac_mean = np.mean(ac_list, axis=0) if ac_list else np.zeros(ac_len, dtype=np.float32)
    sheet_gap_amp = float(np.mean(amp_list)) if amp_list else 0.0

    min_t = max(2, round(25.0 / pixel_um))
    max_t = min(ac_len - 3, round(140.0 / pixel_um))
    min_lag = max(5, round(65.0 / pixel_um))
    max_lag = min(ac_len, round(250.0 / pixel_um))
    if max_t > min_t:
        trough = float(ac_mean[min_t:max_t].min())
        trough_lag = int(min_t + int(np.argmin(ac_mean[min_t:max_t])))
    else:
        trough, trough_lag = 0.0, min_t
    pk_start = max(min_lag, trough_lag + 2)
    if max_lag > pk_start:
        wrap_pk = float(ac_mean[pk_start:max_lag].max())
        wrap_lag = int(pk_start + int(np.argmax(ac_mean[pk_start:max_lag])))
    else:
        wrap_pk, wrap_lag = 0.0, 0
    wrap_mod = float(wrap_pk - trough)
    wrap_um = round(wrap_lag * float(pixel_um), 1)

    # Calibrated physical sub-scores (0..100)
    s_plan = _clip01((plan_med - 0.35) / 0.50)
    s_nem = _clip01((nematic - 0.50) / 0.45)
    s_coh = _clip01((coherent_planar - 0.20) / 0.65)
    s_nt = _clip01((norm_tang_ratio - 1.0) / 1.8)
    s_vert = _clip01((0.85 - abs_nz) / 0.70)
    laminar_coherence = 100.0 * (
        0.30 * s_plan + 0.15 * s_nem + 0.25 * s_coh + 0.15 * s_nt + 0.15 * s_vert
    )

    s_grad = _clip01((grad_med - 2.0) / 10.0)
    s_dyn = _clip01((dyn - 40.0) / 65.0)
    s_std = _clip01((ct_std - 15.0) / 25.0)
    s_amp = _clip01((sheet_gap_amp - 30.0) / 60.0)
    layer_contrast = 100.0 * (0.40 * s_grad + 0.25 * s_dyn + 0.20 * s_std + 0.15 * s_amp)

    s_trough = _clip01((-trough - 0.01) / 0.14)
    s_wmod = _clip01((wrap_mod - 0.02) / 0.20)
    s_dgap = _clip01(1.0 - abs(dark_gap - 0.36) / 0.22)
    wrap_separation = 100.0 * (0.45 * s_trough + 0.30 * s_wmod + 0.25 * s_dgap)

    s_no_void = _clip01(1.0 - max(0.0, void_frac - 0.25) / 0.35)
    s_fill = _clip01((fill - 0.60) / 0.40)
    preservation = (
        100.0
        * (0.35 * s_vert + 0.30 * s_plan + 0.20 * s_dyn + 0.15 * s_no_void)
        * (0.5 + 0.5 * s_fill)
    )
    crush_level = 100.0 - preservation

    ct_laminar_score = (
        0.35 * laminar_coherence
        + 0.30 * layer_contrast
        + 0.15 * wrap_separation
        + 0.20 * preservation
    )

    out: dict[str, Any] = {
        "empty": False,
        "fill": round(fill, 4),
        "p50": round(p50, 1),
        "p90_p10": round(dyn, 1),
        "iqr": round(iqr, 1),
        "ct_std": round(ct_std, 2),
        "grad_med": round(grad_med, 2),
        "plan_med": round(plan_med, 4),
        "plan_p75": round(plan_p75, 4),
        "nematic": round(nematic, 4),
        "coherent_planar": round(coherent_planar, 4),
        "abs_nz": round(abs_nz, 4),
        "dominant_normal_zyx": [round(float(v), 4) for v in dom_n],
        "norm_tang_ratio": round(norm_tang_ratio, 3),
        "tang_fiber": round(tang_fiber, 3),
        "trough": round(trough, 4),
        "wrap_pk": round(wrap_pk, 4),
        "wrap_mod": round(wrap_mod, 4),
        "wrap_spacing_um": wrap_um,
        "sheet_gap_amp": round(sheet_gap_amp, 1),
        "dark_gap": round(dark_gap, 4),
        "void_frac": round(void_frac, 4),
        "laminar_coherence_score": round(laminar_coherence, 2),
        "layer_contrast_score": round(layer_contrast, 2),
        "wrap_separation_score": round(wrap_separation, 2),
        "preservation_score": round(preservation, 2),
        "crush_level": round(crush_level, 2),
        "ct_laminar_score": round(ct_laminar_score, 2),
        "m7_sheet_score": None,
        "seed_quality_score": round(ct_laminar_score, 2),
    }

    if m7_vol is not None:
        m7_arr = np.asarray(m7_vol)
        if m7_arr.shape != arr.shape:
            raise ValueError(f"m7 slab shape {m7_arr.shape} != CT slab shape {arr.shape}")
        m7_share = float((m7_arr >= 128).mean())
        m7_sub = (m7_arr[zc - z_half : zc + z_half] >= 128).astype(np.float32)
        m7_sm = gaussian_filter(m7_sub, sigma=1.5 * scale)
        mgz, mgy, mgx = np.gradient(m7_sm)
        m_tensor = np.zeros((*m_sl.shape, 3, 3), dtype=np.float32)
        for a, b, ga, gb in (
            (0, 0, mgz, mgz),
            (1, 1, mgy, mgy),
            (2, 2, mgx, mgx),
            (0, 1, mgz, mgy),
            (0, 2, mgz, mgx),
            (1, 2, mgy, mgx),
        ):
            field = gaussian_filter(ga * gb, sigma=s_i)[sl]
            m_tensor[..., a, b] = field
            m_tensor[..., b, a] = field
        mevals, mevecs = np.linalg.eigh(m_tensor[m_sl])
        ml1 = np.maximum(mevals[:, 2], 0.0)
        ml2 = np.maximum(mevals[:, 1], 0.0)
        m7_plan = float(np.median((ml1 - ml2) / np.maximum(ml1, 1e-6))) if ml1.size else 0.0
        mw_sum = float(ml1.sum())
        if mw_sum > 1e-9:
            mw = ml1 / mw_sum
            mq = np.einsum("n,ni,nj->ij", mw, mevecs[:, :, 2], mevecs[:, :, 2])
            mq_ev, mq_ec = np.linalg.eigh(mq)
            m7_nem = float(np.clip((3.0 * float(mq_ev[2]) - 1.0) / 2.0, 0.0, 1.0))
            m7_dom = mq_ec[:, 2].astype(np.float64)
            m7_dom /= max(float(np.linalg.norm(m7_dom)), 1e-9)
            m7_abs_nz = float(abs(m7_dom[0]))
            ct_m7_align = float(abs(float(np.dot(dom_n, m7_dom))))
        else:
            m7_nem, m7_abs_nz, ct_m7_align = 0.0, 1.0, 0.0

        s_m7p = _clip01((m7_plan - 0.50) / 0.49)
        s_m7n = _clip01((m7_nem - 0.45) / 0.50)
        s_al = _clip01((ct_m7_align - 0.55) / 0.44)
        if m7_share < 0.06:
            s_ms = _clip01(m7_share / 0.06)
        elif m7_share <= 0.28:
            s_ms = 1.0
        else:
            s_ms = _clip01(1.0 - (m7_share - 0.28) / 0.22)
        m7_score = 100.0 * (0.35 * s_m7p + 0.25 * s_m7n + 0.20 * s_al + 0.20 * s_ms)
        seed_score = 0.55 * ct_laminar_score + 0.45 * m7_score
        out.update(
            {
                "m7_share": round(m7_share, 4),
                "m7_plan": round(m7_plan, 4),
                "m7_nem": round(m7_nem, 4),
                "m7_abs_nz": round(m7_abs_nz, 4),
                "ct_m7_align": round(ct_m7_align, 4),
                "m7_sheet_score": round(m7_score, 2),
                "seed_quality_score": round(seed_score, 2),
            }
        )

    return out


def measure_level5_macro_geometry(
    level5: np.ndarray,
    *,
    pixel_um: float,
    stride: int = sg.LEVEL5_STRIDE,
    min_slice_px: int = 200,
) -> dict[str, Any]:
    """Measure macro scroll size, flattening (aspect ratio), and outline solidity from Level-5 CT."""
    mask = np.asarray(level5) > 0
    counts = mask.sum(axis=(1, 2))
    good_z = np.flatnonzero(counts >= min_slice_px)
    if not len(good_z):
        return {
            "usable_slices": 0,
            "z_min_l0": 0,
            "z_max_l0": 0,
            "z_span_mm": 0.0,
            "median_cross_section_cm2": 0.0,
            "volume_cm3": 0.0,
            "macro_aspect_ratio": 0.0,
            "macro_solidity": 0.0,
        }

    vox_mm = float(stride) * float(pixel_um) / 1000.0
    vox_cm = vox_mm / 10.0
    z_min_l0 = int(good_z[0]) * int(stride)
    z_max_l0 = int(good_z[-1]) * int(stride)
    z_span_mm = float(good_z[-1] - good_z[0] + 1) * vox_mm
    volume_cm3 = float(mask.sum()) * (vox_cm**3)

    lo_idx = int(good_z[int(0.15 * len(good_z))])
    hi_idx = int(good_z[min(len(good_z) - 1, int(0.85 * len(good_z)))])
    step_k = max(1, (hi_idx - lo_idx) // 12)
    areas_cm2: list[float] = []
    aspects: list[float] = []
    solidities: list[float] = []
    for k in range(lo_idx, hi_idx + 1, step_k):
        pts = np.argwhere(mask[k])
        if len(pts) < min_slice_px:
            continue
        areas_cm2.append(float(len(pts)) * (vox_cm**2))
        cov = np.cov(pts.T)
        ev = np.sort(np.linalg.eigvalsh(cov))
        if ev[0] > 1e-6:
            aspects.append(float(np.sqrt(ev[1] / ev[0])))
        try:
            hull = ConvexHull(pts.astype(np.float64))
            if hull.volume > 1.0:  # In 2D scipy ConvexHull, .volume is polygon area
                solidities.append(min(1.0, float(len(pts)) / float(hull.volume)))
        except (QhullError, ValueError):
            continue

    return {
        "usable_slices": len(good_z),
        "z_min_l0": z_min_l0,
        "z_max_l0": z_max_l0,
        "z_span_mm": round(z_span_mm, 1),
        "median_cross_section_cm2": round(float(np.median(areas_cm2)) if areas_cm2 else 0.0, 2),
        "volume_cm3": round(volume_cm3, 1),
        "macro_aspect_ratio": round(float(np.median(aspects)) if aspects else 1.0, 2),
        "macro_solidity": round(float(np.median(solidities)) if solidities else 0.0, 3),
    }


def sample_scroll_slab_centers(
    level5: np.ndarray,
    axis_pts: list[dict[str, Any]],
    *,
    z_fractions: tuple[float, ...] = (0.20, 0.35, 0.50, 0.65, 0.80),
    radial_fractions: tuple[float, ...] = (0.30, 0.55, 0.78),
    bearings_per_ring: tuple[int, ...] = (2, 3, 3),
    min_margin_l5: int = 3,
    stride: int = sg.LEVEL5_STRIDE,
) -> list[dict[str, Any]]:
    """Generate stratified interior Level-0 ``(x, y, z)`` slab centers inside the Level-5 mask."""
    if not axis_pts:
        return []
    pts = sorted(axis_pts, key=lambda p: p["z"])
    zs = np.array([p["z"] for p in pts], dtype=float)
    xs = np.array([p["x"] for p in pts], dtype=float)
    ys = np.array([p["y"] for p in pts], dtype=float)

    z_lo, z_hi = float(zs[0]), float(zs[-1])
    if z_hi <= z_lo:
        return []

    candidates: list[dict[str, Any]] = []
    half_stride = (stride - 1) / 2.0
    struct = np.ones((3, 3), dtype=bool)

    for z_idx, zf in enumerate(z_fractions):
        z = float(round((z_lo + zf * (z_hi - z_lo)) / 64.0) * 64)
        k5 = int(np.clip(round(z / stride), 0, level5.shape[0] - 1))
        slice5 = level5[k5] > 0
        if int(slice5.sum()) < 200:
            continue
        eroded = slice5
        for _ in range(max(0, int(min_margin_l5))):
            nxt = binary_erosion(eroded, structure=struct)
            if int(nxt.sum()) < 40:
                break
            eroded = nxt

        ax = float(np.interp(z, zs, xs))
        ay = float(np.interp(z, zs, ys))
        ax5, ay5 = ax / stride, ay / stride
        # Fallback to slice centroid if axis point lies outside eroded slice
        h5, w5 = slice5.shape
        if not (0 <= round(ay5) < h5 and 0 <= round(ax5) < w5 and slice5[round(ay5), round(ax5)]):
            inside_yx = np.argwhere(slice5)
            ay5, ax5 = float(inside_yx[:, 0].mean()), float(inside_yx[:, 1].mean())
            ax, ay = ax5 * stride + half_stride, ay5 * stride + half_stride

        for r_idx, rf in enumerate(radial_fractions):
            n_bear = bearings_per_ring[min(r_idx, len(bearings_per_ring) - 1)]
            base_angle = (37.0 * z_idx + 23.0 * r_idx) % 360.0
            for b_idx in range(n_bear):
                bearing = (base_angle + b_idx * (360.0 / max(1, n_bear))) % 360.0
                rad5 = sg.radius_along_bearing(level5[k5], ax5, ay5, bearing)
                if rad5 < 4.0:
                    continue
                rad_px = rf * rad5
                px5 = ax5 + rad_px * math.cos(math.radians(bearing))
                py5 = ay5 + rad_px * math.sin(math.radians(bearing))
                ix5, iy5 = round(px5), round(py5)
                # Pull slightly inward if near boundary
                if not (0 <= iy5 < h5 and 0 <= ix5 < w5 and eroded[iy5, ix5]):
                    rad_px = max(0.0, rad5 - max(2.5, float(min_margin_l5) + 0.5)) * min(1.0, rf)
                    px5 = ax5 + rad_px * math.cos(math.radians(bearing))
                    py5 = ay5 + rad_px * math.sin(math.radians(bearing))
                    ix5, iy5 = round(px5), round(py5)
                if not (0 <= iy5 < h5 and 0 <= ix5 < w5 and slice5[iy5, ix5]):
                    continue
                tx = float(round(px5 * stride + half_stride))
                ty = float(round(py5 * stride + half_stride))
                candidates.append(
                    {
                        "xyz": [tx, ty, z],
                        "z_fraction": round(float(zf), 3),
                        "radial_fraction": round(float(rf), 3),
                        "bearing_deg": round(float(bearing), 1),
                        "radius_voxels": round(float(rad5 * stride), 1),
                    }
                )
    return candidates


def scroll_safe_bbox_from_level5(
    level5: np.ndarray,
    *,
    margin_l5: int = 1,
    stride: int = sg.LEVEL5_STRIDE,
) -> dict[str, int]:
    """Compute a conservative Level-0 ``x_min..z_max`` bounding box from Level-5 masked CT."""
    mask = np.asarray(level5) > 0
    if not mask.any():
        return {"x_min": 0, "x_max": 0, "y_min": 0, "y_max": 0, "z_min": 0, "z_max": 0}
    zyx = np.argwhere(mask)
    z0, y0, x0 = (int(v) for v in zyx.min(axis=0))
    z1, y1, x1 = (int(v) for v in zyx.max(axis=0))
    pad = int(margin_l5) * int(stride)
    return {
        "x_min": max(0, x0 * stride - pad),
        "x_max": (x1 + 1) * stride + pad,
        "y_min": max(0, y0 * stride - pad),
        "y_max": (y1 + 1) * stride + pad,
        "z_min": max(0, z0 * stride - pad),
        "z_max": (z1 + 1) * stride + pad,
    }


def scan_scroll_ct_quality(
    scroll: str,
    *,
    cache_root: Path,
    include_m7: bool = True,
    slab_half: int = DEFAULT_SLAB_HALF,
    z_fractions: tuple[float, ...] = (0.20, 0.35, 0.50, 0.65, 0.80),
    radial_fractions: tuple[float, ...] = (0.30, 0.55, 0.78),
    bearings_per_ring: tuple[int, ...] = (2, 3, 3),
    max_workers: int = 8,
    allow_calibration_anchor: bool = False,
) -> dict[str, Any]:
    """Stream stratified Level-0 CT (+ optional ``m7``) slabs across a scroll and score quality."""
    spec = _guard_scroll_allowed(scroll, allow_calibration_anchor=allow_calibration_anchor)
    cache_root = Path(cache_root)
    ct5 = sg.HttpZarrReader(spec.ct_https_base + "5/", cache_root / f"{scroll}-ct-L5")
    ct0 = sg.HttpZarrReader(spec.ct_https_base + "0/", cache_root / f"{scroll}-ct-L0")
    m7 = sg.HttpZarrReader(spec.m7_https_level0, cache_root / f"{scroll}-m7-L0") if include_m7 else None

    level5 = ct5.read((0, 0, 0), ct5.shape)
    axis_path, axis_pts, axis_source = sg.ensure_axis_json(spec, level5, cache_root)
    macro = measure_level5_macro_geometry(level5, pixel_um=spec.pixel_um)
    bbox = scroll_safe_bbox_from_level5(level5)
    centers = sample_scroll_slab_centers(
        level5,
        axis_pts,
        z_fractions=z_fractions,
        radial_fractions=radial_fractions,
        bearings_per_ring=bearings_per_ring,
    )

    def _score_one(item: dict[str, Any]) -> dict[str, Any]:
        tx, ty, tz = (round(v) for v in item["xyz"])
        if slab_half == 64 and tuple(int(v) for v in ct0.chunks) == (128, 128, 128):
            # Snap to the containing 128^3 CT chunk so each slab streams exactly 1 CT chunk
            # (8x fewer HTTP requests and 8x less D: cache than straddling 2x2x2 chunk corners).
            cz = int(np.clip(tz // 128, 0, max(0, (int(ct0.shape[0]) - 1) // 128)))
            cy = int(np.clip(ty // 128, 0, max(0, (int(ct0.shape[1]) - 1) // 128)))
            cx = int(np.clip(tx // 128, 0, max(0, (int(ct0.shape[2]) - 1) // 128)))
            lo = (cz * 128, cy * 128, cx * 128)
            hi = (
                min((cz + 1) * 128, int(ct0.shape[0])),
                min((cy + 1) * 128, int(ct0.shape[1])),
                min((cx + 1) * 128, int(ct0.shape[2])),
            )
            vol = ct0.block((cz, cy, cx))[
                : hi[0] - lo[0], : hi[1] - lo[1], : hi[2] - lo[2]
            ]
            aligned_xyz = [
                round(0.5 * (lo[2] + hi[2]), 1),
                round(0.5 * (lo[1] + hi[1]), 1),
                round(0.5 * (lo[0] + hi[0]), 1),
            ]
        else:
            lo = (tz - slab_half, ty - slab_half, tx - slab_half)
            hi = (tz + slab_half, ty + slab_half, tx + slab_half)
            vol = ct0.read(lo, hi)
            aligned_xyz = item["xyz"]
        m7_vol = m7.read(lo, hi) if m7 is not None else None
        if min(vol.shape) < 32 or (m7_vol is not None and m7_vol.shape != vol.shape):
            return {**item, "xyz": aligned_xyz, "empty": True, "ct_laminar_score": 0.0, "seed_quality_score": 0.0}
        metrics = score_ct_slab(vol, pixel_um=spec.pixel_um, m7_vol=m7_vol)
        return {**item, "xyz": aligned_xyz, **metrics}

    # Deduplicate candidate centers that snap to the same 128^3 chunk
    if slab_half == 64 and tuple(int(v) for v in ct0.chunks) == (128, 128, 128):
        seen_chunks: set[tuple[int, int, int]] = set()
        deduped: list[dict[str, Any]] = []
        for item in centers:
            tx, ty, tz = (round(v) for v in item["xyz"])
            ck = (tz // 128, ty // 128, tx // 128)
            if ck not in seen_chunks:
                seen_chunks.add(ck)
                deduped.append(item)
        centers = deduped

    slabs: list[dict[str, Any]] = []
    if max_workers <= 1 or len(centers) <= 1:
        slabs = [_score_one(c) for c in centers]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=int(max_workers)) as pool:
            slabs = list(pool.map(_score_one, centers))

    valid_slabs = [s for s in slabs if not s.get("empty")]
    if valid_slabs:
        ct_scores = np.array([s["ct_laminar_score"] for s in valid_slabs], dtype=float)
        seed_scores = np.array([s["seed_quality_score"] for s in valid_slabs], dtype=float)
        coh = np.array([s["laminar_coherence_score"] for s in valid_slabs], dtype=float)
        con = np.array([s["layer_contrast_score"] for s in valid_slabs], dtype=float)
        sep = np.array([s["wrap_separation_score"] for s in valid_slabs], dtype=float)
        cr = np.array([s["crush_level"] for s in valid_slabs], dtype=float)
        nz = np.array([s["abs_nz"] for s in valid_slabs], dtype=float)
        m7_vals = [s["m7_sheet_score"] for s in valid_slabs if s.get("m7_sheet_score") is not None]
        clean_ct_share = float((ct_scores >= CLEAN_SLAB_CT_THRESHOLD).mean())
        clean_seed_share = float((seed_scores >= CLEAN_SLAB_SEED_THRESHOLD).mean())
        # Physical estimate of total papyrus sheet area in the scroll assuming ~120 um wrap pitch:
        # area_cm2 ~= volume_cm3 / 0.012 cm; multiply by clean_seed_share for clean targetable area.
        est_total_sheet_cm2 = macro["volume_cm3"] / 0.012
        est_clean_sheet_cm2 = est_total_sheet_cm2 * clean_seed_share
        # Composite scroll ranking score balances clean-zone peak quality (p75), overall mean
        # quality, fraction of clean laminar tissue, and macro scroll size/unwrappability.
        size_bonus = 100.0 * _clip01(math.log1p(max(est_clean_sheet_cm2, 0.0)) / math.log1p(2500.0))
        composite_rank_score = (
            0.35 * float(np.percentile(seed_scores, 75))
            + 0.30 * float(seed_scores.mean())
            + 0.20 * (100.0 * clean_seed_share)
            + 0.15 * size_bonus
        )
        summary = {
            "slabs_sampled": len(centers),
            "slabs_valid": len(valid_slabs),
            "mean_ct_laminar_score": round(float(ct_scores.mean()), 2),
            "p75_ct_laminar_score": round(float(np.percentile(ct_scores, 75)), 2),
            "p90_ct_laminar_score": round(float(np.percentile(ct_scores, 90)), 2),
            "mean_seed_quality_score": round(float(seed_scores.mean()), 2),
            "p75_seed_quality_score": round(float(np.percentile(seed_scores, 75)), 2),
            "p90_seed_quality_score": round(float(np.percentile(seed_scores, 90)), 2),
            "mean_laminar_coherence": round(float(coh.mean()), 2),
            "mean_layer_contrast": round(float(con.mean()), 2),
            "mean_wrap_separation": round(float(sep.mean()), 2),
            "mean_crush_level": round(float(cr.mean()), 2),
            "mean_abs_nz": round(float(nz.mean()), 3),
            "mean_m7_sheet_score": round(float(np.mean(m7_vals)), 2) if m7_vals else None,
            "clean_ct_slab_share": round(clean_ct_share, 3),
            "clean_seed_slab_share": round(clean_seed_share, 3),
            "est_clean_sheet_cm2": round(est_clean_sheet_cm2, 1),
            "composite_rank_score": round(composite_rank_score, 2),
        }
    else:
        summary = {
            "slabs_sampled": len(centers),
            "slabs_valid": 0,
            "mean_ct_laminar_score": 0.0,
            "p75_ct_laminar_score": 0.0,
            "p90_ct_laminar_score": 0.0,
            "mean_seed_quality_score": 0.0,
            "p75_seed_quality_score": 0.0,
            "p90_seed_quality_score": 0.0,
            "mean_laminar_coherence": 0.0,
            "mean_layer_contrast": 0.0,
            "mean_wrap_separation": 0.0,
            "mean_crush_level": 100.0,
            "mean_abs_nz": 1.0,
            "mean_m7_sheet_score": None,
            "clean_ct_slab_share": 0.0,
            "clean_seed_slab_share": 0.0,
            "est_clean_sheet_cm2": 0.0,
            "composite_rank_score": 0.0,
        }

    return {
        "scroll": spec.scroll,
        "volume_id": spec.volume_id,
        "pixel_um": spec.pixel_um,
        "is_first_letters_eligible": spec.scroll in prizes.FIRST_LETTERS_ELIGIBLE_VOLUMES,
        "has_umbilicus": spec.umbilicus_file is not None,
        "axis_source": axis_source,
        "axis_json": str(axis_path),
        "safe_bbox": bbox,
        "macro_geometry": macro,
        "summary": summary,
        "slabs": slabs,
    }


def collect_existing_patch_metrics(data_root: Path) -> list[dict[str, Any]]:
    """Collect CT metrics (``Peak +-2``, ``Brighter``, geometry) from all prior grown patches on ``D:``."""
    data_root = Path(data_root)
    outputs = data_root / "outputs"
    records: list[dict[str, Any]] = []
    if not outputs.is_dir():
        return records

    # 1. All eligible-growth-batch* and lead-expansion-* batches
    for folder in sorted(outputs.iterdir()):
        if not folder.is_dir():
            continue
        if not folder.name.startswith(("eligible-growth-", "lead-expansion-")):
            continue
        patch_dirs = {
            p.parent.name: p.parent
            for p in folder.rglob("x.tif")
            if "pipeline_job_staging" not in str(p)
        }
        for sum_path in sorted(folder.rglob("summary.json")):
            if "pipeline_job_staging" in str(sum_path):
                continue
            try:
                data = json.loads(sum_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            for pname, pinfo in sorted((data.get("patches") or {}).items()):
                if pinfo.get("excluded") or pinfo.get("peak_share") is None:
                    continue
                scroll = str(pinfo.get("scroll") or "")
                if scroll not in sg.ELIGIBLE_VOLUME_SPECS:
                    continue
                pdir = patch_dirs.get(pname)
                if pdir is None:
                    continue
                spec = sg.ELIGIBLE_VOLUME_SPECS[scroll]
                geom = sg.assess_patch_geometry(pdir, pixel_um=spec.pixel_um)
                meta = json.loads((pdir / "meta.json").read_text(encoding="utf-8"))
                seed = meta.get("seed")
                records.append(
                    {
                        "source": folder.name,
                        "patch": pname,
                        "scroll": scroll,
                        "pixel_um": spec.pixel_um,
                        "patch_dir": str(pdir),
                        "seed_xyz": seed,
                        "brighter_share": float(pinfo["brighter_share"]),
                        "peak_within_2_share": float(pinfo["peak_share"]),
                        "ct_support": float(pinfo.get("ct_support", 1.0)),
                        "area_cm2": float(pinfo.get("area_cm2", geom["area_cm2"])),
                        "geometry": geom,
                    }
                )

    # 2. Organizer PHerc1203 22 auto-grown meshes (if present in surface-volumes-20261126 + cache)
    lat_path = outputs / "surface-volumes-20261126" / "pherc1203_lattice.json"
    org_root = data_root / "cache" / "pherc1203-auto-grown"
    if lat_path.is_file() and org_root.is_dir():
        try:
            lat = json.loads(lat_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            lat = {}
        for key, info in sorted(lat.items()):
            mesh_dir = org_root / key.removeprefix("PHerc1203-")
            if not (mesh_dir / "x.tif").is_file():
                continue
            geom = sg.assess_patch_geometry(mesh_dir, pixel_um=9.362)
            records.append(
                {
                    "source": "pherc1203-auto-grown",
                    "patch": mesh_dir.name,
                    "scroll": "PHerc1203",
                    "pixel_um": 9.362,
                    "patch_dir": str(mesh_dir),
                    "seed_xyz": geom.get("center_xyz"),
                    "brighter_share": float(info["share_contrast_gt_4"]),
                    "peak_within_2_share": float(info["share_peak_within_2"]),
                    "ct_support": 1.0,
                    "area_cm2": float(geom["area_cm2"]),
                    "geometry": geom,
                }
            )

    return records


def calibrate_scorer_against_patches(
    patch_records: list[dict[str, Any]],
    *,
    cache_root: Path,
    slab_half: int = DEFAULT_SLAB_HALF,
    max_workers: int = 8,
) -> dict[str, Any]:
    """Score the CT (+ ``m7``) cube at every prior patch seed/center and compute correlations."""
    cache_root = Path(cache_root)
    readers: dict[str, tuple[sg.HttpZarrReader, sg.HttpZarrReader]] = {}
    for rec in patch_records:
        sc = rec["scroll"]
        if sc not in readers and sc in sg.ELIGIBLE_VOLUME_SPECS:
            spec = sg.get_eligible_spec(sc)
            readers[sc] = (
                sg.HttpZarrReader(spec.ct_https_base + "0/", cache_root / f"{sc}-ct-L0"),
                sg.HttpZarrReader(spec.m7_https_level0, cache_root / f"{sc}-m7-L0"),
            )

    def _score_record(rec: dict[str, Any]) -> dict[str, Any] | None:
        xyz = rec.get("seed_xyz")
        sc = rec["scroll"]
        if not xyz or sc not in readers:
            return None
        ct0, m7 = readers[sc]
        x, y, z = (round(float(v)) for v in xyz)
        if slab_half == 64 and tuple(int(v) for v in ct0.chunks) == (128, 128, 128):
            cz = int(np.clip(z // 128, 0, max(0, (int(ct0.shape[0]) - 1) // 128)))
            cy = int(np.clip(y // 128, 0, max(0, (int(ct0.shape[1]) - 1) // 128)))
            cx = int(np.clip(x // 128, 0, max(0, (int(ct0.shape[2]) - 1) // 128)))
            lo = (cz * 128, cy * 128, cx * 128)
            hi = (
                min((cz + 1) * 128, int(ct0.shape[0])),
                min((cy + 1) * 128, int(ct0.shape[1])),
                min((cx + 1) * 128, int(ct0.shape[2])),
            )
            vol = ct0.block((cz, cy, cx))[: hi[0] - lo[0], : hi[1] - lo[1], : hi[2] - lo[2]]
        else:
            lo = (z - slab_half, y - slab_half, x - slab_half)
            hi = (z + slab_half, y + slab_half, x + slab_half)
            vol = ct0.read(lo, hi)
        m7v = m7.read(lo, hi)
        if min(vol.shape) < 32 or m7v.shape != vol.shape:
            return None
        scored = score_ct_slab(vol, pixel_um=float(rec["pixel_um"]), m7_vol=m7v)
        return {**rec, "slab_scores": scored}

    scored_rows: list[dict[str, Any]] = []
    if max_workers <= 1:
        for rec in patch_records:
            res = _score_record(rec)
            if res is not None and not res["slab_scores"].get("empty"):
                scored_rows.append(res)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=int(max_workers)) as pool:
            for res in pool.map(_score_record, patch_records):
                if res is not None and not res["slab_scores"].get("empty"):
                    scored_rows.append(res)

    # Also score the 5 known-answer PHerc0846B Track B seeds for direct anchor calibration
    anchor_ct0 = sg.HttpZarrReader(
        AWARDED_ANCHOR_SPEC.ct_https_base + "0/", cache_root / "PHerc0846B-ct-L0"
    )
    anchor_m7 = sg.HttpZarrReader(
        AWARDED_ANCHOR_SPEC.m7_https_level0, cache_root / "PHerc0846B-m7-L0"
    )
    anchor_seeds: dict[str, Any] = {}
    for group, xyz in AWARDED_ANCHOR_BASELINE["awarded_seeds_xyz"].items():
        x, y, z = (round(v) for v in xyz)
        vol = anchor_ct0.read((z - slab_half, y - slab_half, x - slab_half), (z + slab_half, y + slab_half, x + slab_half))
        m7v = anchor_m7.read((z - slab_half, y - slab_half, x - slab_half), (z + slab_half, y + slab_half, x + slab_half))
        anchor_seeds[group] = score_ct_slab(vol, pixel_um=AWARDED_ANCHOR_SPEC.pixel_um, m7_vol=m7v)

    correlations: dict[str, dict[str, float]] = {}
    counterfactual: list[dict[str, Any]] = []
    # Restrict primary correlation analysis to our own VC3D-grown eligible patches (consistent protocol)
    own_rows = [r for r in scored_rows if r["source"] != "pherc1203-auto-grown"]
    for label, subset in (("all_patches", scored_rows), ("vc3d_grown_76", own_rows)):
        if len(subset) < 5:
            continue
        pk = np.array([r["peak_within_2_share"] for r in subset], dtype=float)
        br = np.array([r["brighter_share"] for r in subset], dtype=float)
        ar = np.array([r["geometry"]["area_ratio"] for r in subset], dtype=float)
        bd = np.array([r["geometry"]["bend_deg_med"] for r in subset], dtype=float)
        corr_sub: dict[str, float] = {}
        for key in ("ct_laminar_score", "m7_sheet_score", "seed_quality_score", "crush_level", "abs_nz"):
            vals = np.array([r["slab_scores"][key] for r in subset], dtype=float)
            if np.std(vals) < 1e-9:
                continue
            corr_sub[f"{key}_vs_peak2_r"] = round(float(np.corrcoef(vals, pk)[0, 1]), 3)
            corr_sub[f"{key}_vs_peak2_rho"] = round(float(spearmanr(vals, pk).statistic), 3)
            corr_sub[f"{key}_vs_brighter_r"] = round(float(np.corrcoef(vals, br)[0, 1]), 3)
            corr_sub[f"{key}_vs_area_ratio_r"] = round(float(np.corrcoef(vals, ar)[0, 1]), 3)
            corr_sub[f"{key}_vs_bend_r"] = round(float(np.corrcoef(vals, bd)[0, 1]), 3)
        correlations[label] = corr_sub

    if len(own_rows) >= 5:
        pk = np.array([r["peak_within_2_share"] for r in own_rows], dtype=float)
        br = np.array([r["brighter_share"] for r in own_rows], dtype=float)
        ar = np.array([r["geometry"]["area_ratio"] for r in own_rows], dtype=float)
        qc = np.array([1.0 if r["geometry"]["qc_pass"] else 0.0 for r in own_rows], dtype=float)
        ss = np.array([r["slab_scores"]["seed_quality_score"] for r in own_rows], dtype=float)
        nz = np.array([r["slab_scores"]["abs_nz"] for r in own_rows], dtype=float)
        mp = np.array([r["slab_scores"]["m7_plan"] for r in own_rows], dtype=float)
        for name, mask in (
            ("seed_score>=70", ss >= 70.0),
            ("seed_score>=75", ss >= 75.0),
            ("seed_score>=75 & |nz|<=0.45 & m7_plan>=0.90", (ss >= 75.0) & (nz <= 0.45) & (mp >= 0.90)),
            ("rejected (seed_score<60)", ss < 60.0),
        ):
            n = int(mask.sum())
            if n == 0:
                continue
            counterfactual.append(
                {
                    "filter": name,
                    "n_patches": n,
                    "share_of_total": round(n / len(own_rows), 3),
                    "mean_peak_within_2": round(float(pk[mask].mean()), 4),
                    "mean_brighter": round(float(br[mask].mean()), 4),
                    "mean_area_ratio": round(float(ar[mask].mean()), 3),
                    "geom_qc_pass_rate": round(float(qc[mask].mean()), 3),
                }
            )

    return {
        "n_patches_calibrated": len(scored_rows),
        "n_vc3d_grown": len(own_rows),
        "anchor_baseline": AWARDED_ANCHOR_BASELINE,
        "anchor_seed_scores": anchor_seeds,
        "correlations": correlations,
        "counterfactual_seeding_uplift": counterfactual,
        "patches": scored_rows,
    }


def select_top_scrolls_dual_scale(
    ranked_scrolls: list[dict[str, Any]],
    *,
    total_top: int = 4,
    min_per_voxel_size: int = 1,
) -> list[dict[str, Any]]:
    """Select top 3-4 cleanest scrolls guaranteeing coverage of BOTH ``9.362 um`` and ``8.640 um``."""
    ordered = sorted(
        ranked_scrolls,
        key=lambda r: -float(r["summary"]["composite_rank_score"]),
    )
    selected: list[dict[str, Any]] = []
    seen: set[str] = set()
    for target_um in (9.362, 8.640):
        added = 0
        for row in ordered:
            if row["scroll"] in seen:
                continue
            if abs(float(row["pixel_um"]) - target_um) < 0.05:
                selected.append(row)
                seen.add(row["scroll"])
                added += 1
                if added >= min_per_voxel_size:
                    break
    for row in ordered:
        if len(selected) >= total_top:
            break
        if row["scroll"] not in seen:
            selected.append(row)
            seen.add(row["scroll"])
    selected.sort(key=lambda r: -float(r["summary"]["composite_rank_score"]))
    return selected


def format_ranking_markdown(report: dict[str, Any]) -> str:
    """Format the 17-scroll CT laminar-sheet quality ranking + calibration as Markdown."""
    anchor = report["anchor_scan"]
    a_sum = anchor["summary"]
    cal = report["calibration"]
    ranked = report["ranked_scrolls"]
    top = report["selected_top_scrolls"]

    lines = [
        "# 17-Scroll CT Laminar-Sheet Quality Ranking & Calibration Report",
        "",
        (
            f"**Eligible scrolls scanned:** `{len(ranked)}` (validated via `prizes.validate_prize_volume(..., track='first_letters')`; "
            "`PHerc1447` sealed / zero reads, `PHerc0841` reserved / zero reads, zero `2.4 um` rescans)."
        ),
        (
            f"**Calibration anchor:** Awarded `PHerc0846B` (`20250804142305`, `9.362 um`) — "
            f"CT Laminar `{a_sum['mean_ct_laminar_score']}` (p75 `{a_sum['p75_ct_laminar_score']}`), "
            f"Seed Quality `{a_sum['mean_seed_quality_score']}` (p75 `{a_sum['p75_seed_quality_score']}`), "
            f"Awarded baseline `Peak +-2 = 29.35%`, `Brighter = 47.71%`."
        ),
        "",
        "## Selected Top Scrolls (Covering Both `9.362 um` and `8.640 um`)",
        "",
    ]
    for idx, row in enumerate(top, 1):
        s = row["summary"]
        m = row["macro_geometry"]
        lines.append(
            f"{idx}. **`{row['scroll']}`** (`{row['pixel_um']:.3f} um`, vol `{row['volume_id']}`, "
            f"umbilicus={'yes' if row['has_umbilicus'] else 'no'}) — "
            f"Rank Score **`{s['composite_rank_score']}`**, Seed Quality `{s['mean_seed_quality_score']}` "
            f"(p75 `{s['p75_seed_quality_score']}`), CT Laminar `{s['mean_ct_laminar_score']}` "
            f"(p75 `{s['p75_ct_laminar_score']}`), Clean Slabs `{100*s['clean_seed_slab_share']:.0f}%`, "
            f"Est. Clean Area `{s['est_clean_sheet_cm2']:.0f} cm^2`, Crush `{s['mean_crush_level']:.1f}`, "
            f"Z-span `{m['z_span_mm']:.0f} mm`."
        )

    lines.extend(
        [
            "",
            "## Full 17-Scroll Ranking Table (+ `PHerc0846B` Anchor)",
            "",
            (
                "| Rank | Scroll | Voxel um | Umb | Rank Score | Seed Qual (mean/p75) | CT Laminar (mean/p75) | "
                "Coherence | Contrast | Wrap Sep | Crush | Mean |nz| | m7 Score | Clean Slabs | Est Clean cm^2 | Prior Peak +-2 |"
            ),
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
            (
                f"| *Anchor* | *`PHerc0846B`* | 9.362 | no | {a_sum['composite_rank_score']:.1f} | "
                f"{a_sum['mean_seed_quality_score']:.1f}/{a_sum['p75_seed_quality_score']:.1f} | "
                f"{a_sum['mean_ct_laminar_score']:.1f}/{a_sum['p75_ct_laminar_score']:.1f} | "
                f"{a_sum['mean_laminar_coherence']:.1f} | {a_sum['mean_layer_contrast']:.1f} | "
                f"{a_sum['mean_wrap_separation']:.1f} | {a_sum['mean_crush_level']:.1f} | "
                f"{a_sum['mean_abs_nz']:.2f} | {a_sum['mean_m7_sheet_score'] or 0:.1f} | "
                f"{100*a_sum['clean_seed_slab_share']:.0f}% | {a_sum['est_clean_sheet_cm2']:.0f} | 29.4% |"
            ),
        ]
    )

    prior_by_scroll: dict[str, list[float]] = {}
    for p in cal.get("patches") or []:
        prior_by_scroll.setdefault(p["scroll"], []).append(float(p["peak_within_2_share"]))

    top_names = {r["scroll"] for r in top}
    for rank, row in enumerate(ranked, 1):
        s = row["summary"]
        pks = prior_by_scroll.get(row["scroll"], [])
        pk_str = f"{100*float(np.mean(pks)):.1f}% (n={len(pks)})" if pks else "-"
        tag = f"**`{row['scroll']}`**" if row["scroll"] in top_names else f"`{row['scroll']}`"
        lines.append(
            f"| {rank} | {tag} | {row['pixel_um']:.3f} | {'yes' if row['has_umbilicus'] else 'no'} | "
            f"**{s['composite_rank_score']:.1f}** | "
            f"{s['mean_seed_quality_score']:.1f}/{s['p75_seed_quality_score']:.1f} | "
            f"{s['mean_ct_laminar_score']:.1f}/{s['p75_ct_laminar_score']:.1f} | "
            f"{s['mean_laminar_coherence']:.1f} | {s['mean_layer_contrast']:.1f} | "
            f"{s['mean_wrap_separation']:.1f} | {s['mean_crush_level']:.1f} | "
            f"{s['mean_abs_nz']:.2f} | {s['mean_m7_sheet_score'] or 0:.1f} | "
            f"{100*s['clean_seed_slab_share']:.0f}% | {s['est_clean_sheet_cm2']:.0f} | {pk_str} |"
        )

    lines.extend(["", "## Calibration vs Existing Grown Patches & `PHerc0846B`", ""])
    c_grown = cal.get("correlations", {}).get("vc3d_grown_76", {})
    if c_grown:
        lines.append(
            f"Across `N = {cal['n_vc3d_grown']}` VC3D-grown eligible patches (`N = {cal['n_patches_calibrated']}` including 22 organizer `PHerc1203` meshes):"
        )
        lines.append("")
        lines.append("| Metric | r(`Peak +-2`) | Spearman rho(`Peak +-2`) | r(`Brighter`) | r(`area_ratio`) | r(`bend_deg_med`) |")
        lines.append("|---|---|---|---|---|---|")
        for key in ("ct_laminar_score", "m7_sheet_score", "seed_quality_score", "crush_level", "abs_nz"):
            if f"{key}_vs_peak2_r" not in c_grown:
                continue
            lines.append(
                f"| `{key}` | {c_grown[f'{key}_vs_peak2_r']:+.3f} | {c_grown[f'{key}_vs_peak2_rho']:+.3f} | "
                f"{c_grown[f'{key}_vs_brighter_r']:+.3f} | {c_grown[f'{key}_vs_area_ratio_r']:+.3f} | "
                f"{c_grown[f'{key}_vs_bend_r']:+.3f} |"
            )

    cf = cal.get("counterfactual_seeding_uplift") or []
    if cf:
        lines.extend(
            [
                "",
                "### Counterfactual Seeding Filter Uplift on Existing 76 VC3D Patches",
                "",
                "| Seed Filter | Patches | Mean `Peak +-2` | Mean `Brighter` | Mean `area_ratio` | Geometric QC Pass Rate |",
                "|---|---|---|---|---|---|",
            ]
        )
        for item in cf:
            lines.append(
                f"| `{item['filter']}` | {item['n_patches']} ({100*item['share_of_total']:.0f}%) | "
                f"{100*item['mean_peak_within_2']:.2f}% | {100*item['mean_brighter']:.2f}% | "
                f"{item['mean_area_ratio']:.3f} | {100*item['geom_qc_pass_rate']:.0f}% |"
            )

    a_seeds = cal.get("anchor_seed_scores") or {}
    if a_seeds:
        lines.extend(
            [
                "",
                "### `PHerc0846B` Track B Known-Answer Seed Calibration",
                "",
                "| Track B Seed | Outcome | CT Laminar | m7 Score | Seed Quality | Planarity | `abs_nz` |",
                "|---|---|---|---|---|---|---|",
            ]
        )
        for group, sc in a_seeds.items():
            outcome = "Jumped winding (-80/-160 um)" if group == "yellow" else "Followed awarded sheet (0.2-0.4 vx)"
            lines.append(
                f"| `{group}` | {outcome} | {sc['ct_laminar_score']:.1f} | {sc['m7_sheet_score']:.1f} | "
                f"**{sc['seed_quality_score']:.1f}** | {sc['plan_med']:.3f} | {sc['abs_nz']:.3f} |"
            )

    return "\n".join(lines) + "\n"
