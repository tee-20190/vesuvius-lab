"""Programmatic 3D papyrus wrap tracking, isometric flattening, and off-sheet control geometry.

Pure-NumPy core (no PyTorch or SciPy required locally) designed for the Vesuvius Challenge
eligible 9.362 um / 8.640 um volumes using precomputed Lasagna phase fields (``cos``) and
scroll umbilicus splines.

Key design invariants:
- Hard valley barrier (``cos < valley_thresh`` forbidden) prevents wrap-jumping across air gaps.
- Distinct-wrap deduplication guarantees no two extracted wraps collapse onto the same sheet.
- Isometric arc-length horizontal parameterization preserves 1.0-voxel native aspect ratio.
- Smooth unit normals are consistently oriented inward toward the umbilicus; true off-sheet
  negative-control windows strictly exclude ``d = 0`` (``off_sheet == True``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


def _gaussian_kernel_1d(sigma: float) -> np.ndarray:
    if sigma <= 0.0:
        return np.array([1.0], dtype=np.float64)
    radius = max(1, int(np.ceil(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    kernel /= kernel.sum()
    return kernel


def _convolve_1d_reflect(arr: np.ndarray, kernel: np.ndarray, axis: int) -> np.ndarray:
    radius = len(kernel) // 2
    if radius == 0:
        return arr.astype(np.float64, copy=True)
    pad_width = [(0, 0)] * arr.ndim
    pad_width[axis] = (radius, radius)
    padded = np.pad(arr.astype(np.float64, copy=False), pad_width, mode="edge")
    return np.apply_along_axis(lambda v: np.convolve(v, kernel, mode="valid"), axis, padded)


def gaussian_smooth_2d(
    arr: np.ndarray,
    sigma_y: float,
    sigma_x: float,
    *,
    wrap_x: bool = False,
) -> np.ndarray:
    """Separable 2D Gaussian smoothing (pure NumPy, optional circular wrap along axis 1)."""
    out = np.asarray(arr, dtype=np.float64)
    if out.ndim != 2:
        raise ValueError(f"expected 2D array, got shape {out.shape}")
    if sigma_y > 0.0:
        ky = _gaussian_kernel_1d(sigma_y)
        out = _convolve_1d_reflect(out, ky, axis=0)
    if sigma_x > 0.0:
        kx = _gaussian_kernel_1d(sigma_x)
        radius = len(kx) // 2
        if radius > 0:
            mode = "wrap" if wrap_x else "edge"
            padded = np.pad(out, ((0, 0), (radius, radius)), mode=mode)
            out = np.apply_along_axis(lambda v: np.convolve(v, kx, mode="valid"), 1, padded)
    return out


def interpolate_umbilicus(
    control_points: Sequence[Mapping[str, Any]],
    z0_coords: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Linearly interpolate ``(ux_l0, uy_l0)`` along ``z0_coords`` from umbilicus control points."""
    if not control_points:
        raise ValueError("umbilicus control_points must be non-empty")
    pts = sorted(control_points, key=lambda p: float(p["z"]))
    zs = np.array([float(p["z"]) for p in pts], dtype=np.float64)
    xs = np.array([float(p["x"]) for p in pts], dtype=np.float64)
    ys = np.array([float(p["y"]) for p in pts], dtype=np.float64)
    z_eval = np.asarray(z0_coords, dtype=np.float64)
    return np.interp(z_eval, zs, xs), np.interp(z_eval, zs, ys)


def sample_polar_slice(
    img2d: np.ndarray,
    *,
    cx: float,
    cy: float,
    x_origin: float,
    y_origin: float,
    thetas: np.ndarray,
    r_vals: np.ndarray,
) -> np.ndarray:
    """Bilinearly sample ``img2d`` into a ``(len(thetas), len(r_vals))`` polar array."""
    h, w = img2d.shape
    yy = cy + r_vals[None, :] * np.sin(thetas)[:, None] - y_origin
    xx = cx + r_vals[None, :] * np.cos(thetas)[:, None] - x_origin
    in_bounds = (yy >= 0.0) & (yy <= h - 1.001) & (xx >= 0.0) & (xx <= w - 1.001)
    y0 = np.clip(np.floor(yy).astype(np.int32), 0, max(0, h - 2))
    x0 = np.clip(np.floor(xx).astype(np.int32), 0, max(0, w - 2))
    fy = np.clip(yy - y0, 0.0, 1.0)
    fx = np.clip(xx - x0, 0.0, 1.0)
    img = img2d.astype(np.float32, copy=False)
    val = (
        img[y0, x0] * (1.0 - fy) * (1.0 - fx)
        + img[y0, x0 + 1] * (1.0 - fy) * fx
        + img[y0 + 1, x0] * fy * (1.0 - fx)
        + img[y0 + 1, x0 + 1] * fy * fx
    )
    return np.where(in_bounds, val, 0.0).astype(np.float32)


def track_valley_walled_1d(
    cos_tr: np.ndarray,
    r_init: int | np.ndarray,
    *,
    valley_thresh: float = 115.0,
    max_step: int = 2,
    smooth_w: float = 12.0,
    anchor_w: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Viterbi ridge tracker with a hard valley barrier (``cos < valley_thresh`` forbidden).

    Parameters
    ----------
    cos_tr:
        2D array of shape ``(T, R)`` containing phase-cosine values (typically ``0..255``).
    r_init:
        Either an integer radial index pinning ``t = 0`` (for initial slice tracking) or a
        length-``T`` array of prior radial indices from an adjacent Z-slice (for Z propagation).
    valley_thresh:
        Minimum ``cos`` value allowed on the path. Pixels below this threshold are treated as
        impassable valleys so the tracker cannot jump onto an adjacent wrap.
    max_step:
        Maximum radial step ``|r[t] - r[t-1]|`` (and ``|r[t] - r_init[t]|`` when ``r_init`` is
        an array). Must be strictly less than half the inter-wrap period.
    smooth_w:
        Quadratic penalty weight on ``(r[t] - r[t-1])^2``.
    anchor_w:
        Quadratic penalty weight on ``(r[t] - r_init[t])^2`` when ``r_init`` is an array.

    Returns
    -------
    r_path, valid_mask:
        Float64 sub-pixel radial indices of shape ``(T,)`` and boolean validity mask ``(T,)``.
    """
    if cos_tr.ndim != 2:
        raise ValueError(f"cos_tr must be 2D (T, R), got {cos_tr.shape}")
    t_len, r_len = cos_tr.shape
    if t_len == 0 or r_len == 0:
        raise ValueError("cos_tr must be non-empty")
    if max_step < 1:
        raise ValueError("max_step must be >= 1")

    neg_inf = -1e15
    score = np.where(cos_tr >= valley_thresh, cos_tr.astype(np.float64), neg_inf)
    dp = np.full((t_len, r_len), neg_inf, dtype=np.float64)
    back = np.zeros((t_len, r_len), dtype=np.int32)
    is_array = isinstance(r_init, np.ndarray)

    if not is_array:
        r0 = int(np.clip(int(r_init), 0, r_len - 1))
        dp[0, r0] = float(cos_tr[0, r0])
    else:
        if r_init.shape != (t_len,):
            raise ValueError(f"r_init shape {r_init.shape} != ({t_len},)")
        c0 = int(np.clip(round(float(r_init[0])), 0, r_len - 1))
        lo0, hi0 = max(0, c0 - max_step), min(r_len, c0 + max_step + 1)
        rs0 = np.arange(lo0, hi0)
        dp[0, lo0:hi0] = np.where(
            score[0, lo0:hi0] > neg_inf / 2,
            score[0, lo0:hi0] - anchor_w * (rs0 - r_init[0]) ** 2,
            neg_inf,
        )
        if dp[0, lo0:hi0].max() <= neg_inf / 2:
            dp[0, c0] = 0.0

    offsets = np.arange(-max_step, max_step + 1, dtype=np.int32)
    penalties = smooth_w * (offsets.astype(np.float64) ** 2)

    for t in range(1, t_len):
        if is_array:
            ct = int(np.clip(round(float(r_init[t])), 0, r_len - 1))
            lo, hi = max(0, ct - max_step), min(r_len, ct + max_step + 1)
        else:
            lo, hi = 0, r_len
        rs = np.arange(lo, hi, dtype=np.int32)
        prev_dp = dp[t - 1]
        best_val = np.full(hi - lo, neg_inf, dtype=np.float64)
        best_prev = np.zeros(hi - lo, dtype=np.int32)
        for off, pen in zip(offsets, penalties):
            pr = rs - off
            in_r = (pr >= 0) & (pr < r_len)
            pv = prev_dp[np.clip(pr, 0, r_len - 1)]
            cand = np.where(in_r & (pv > neg_inf / 2), pv - pen, neg_inf)
            better = cand > best_val
            best_val = np.where(better, cand, best_val)
            best_prev = np.where(better, pr, best_prev)

        obs = score[t, lo:hi]
        if is_array and anchor_w > 0.0:
            obs = np.where(obs > neg_inf / 2, obs - anchor_w * (rs - r_init[t]) ** 2, neg_inf)
        combined = np.where((obs > neg_inf / 2) & (best_val > neg_inf / 2), obs + best_val, neg_inf)

        if combined.max() <= neg_inf / 2:
            prev_best = int(np.argmax(prev_dp))
            fallback_r = int(np.clip(round(float(r_init[t])), 0, r_len - 1)) if is_array else prev_best
            dp[t, fallback_r] = float(prev_dp[prev_best]) - 500.0
            back[t, fallback_r] = prev_best
        else:
            dp[t, lo:hi] = combined
            back[t, lo:hi] = best_prev

    path = np.zeros(t_len, dtype=np.int32)
    path[-1] = int(np.argmax(dp[-1]))
    for t in range(t_len - 2, -1, -1):
        path[t] = back[t + 1, path[t + 1]]

    out = path.astype(np.float64)
    valid = np.zeros(t_len, dtype=bool)
    for t in range(t_len):
        r = int(path[t])
        valid[t] = bool(cos_tr[t, r] >= valley_thresh)
        if valid[t] and 1 <= r < r_len - 1:
            ym = float(cos_tr[t, r - 1])
            y0 = float(cos_tr[t, r])
            yp = float(cos_tr[t, r + 1])
            denom = ym - 2.0 * y0 + yp
            if denom < -1e-6:
                out[t] = r + float(np.clip(0.5 * (ym - yp) / denom, -0.5, 0.5))
    return out, valid


@dataclass
class TrackedWrap:
    """One deduplicated 3D papyrus wrap surface tracked in polar coordinates around the umbilicus."""

    wrap_id: str
    zone: str
    seed_r0_l0: float
    z0_coords: np.ndarray  # (N_z,) L0 Z coordinates
    thetas: np.ndarray  # (N_t,) angles in radians
    r_surf_l0: np.ndarray  # (N_z, N_t) L0 radii from umbilicus (smoothed)
    valid_mask: np.ndarray  # (N_z, N_t) bool
    valid_frac: float
    mean_cos: float
    p10_cos: float
    arc_l0: float
    area_cm2: float


def detect_radial_peaks(
    profile: np.ndarray,
    *,
    min_value: float = 205.0,
    min_sep: int = 7,
    margin: int = 4,
) -> list[int]:
    """Find local maxima along a 1D radial phase-cosine profile with minimum peak separation."""
    n = len(profile)
    candidates = [
        i
        for i in range(margin, n - margin)
        if profile[i] >= min_value and profile[i] >= profile[i - 1] and profile[i] >= profile[i + 1]
    ]
    # Greedy non-maximum suppression preferring taller peaks when closer than min_sep.
    kept: list[int] = []
    for idx in sorted(candidates, key=lambda i: float(profile[i]), reverse=True):
        if all(abs(idx - prev) >= min_sep for prev in kept):
            kept.append(idx)
    return sorted(kept)


def deduplicate_wraps(
    candidates: Sequence[TrackedWrap],
    *,
    min_median_sep_l0: float = 14.0,
) -> list[TrackedWrap]:
    """Keep the highest-quality distinct wraps; drop any candidate that converged onto an accepted wrap."""
    ordered = sorted(
        candidates,
        key=lambda w: (w.valid_frac >= 0.88, w.mean_cos, w.area_cm2),
        reverse=True,
    )
    accepted: list[TrackedWrap] = []
    for cand in ordered:
        duplicate = False
        for kept in accepted:
            if cand.r_surf_l0.shape == kept.r_surf_l0.shape:
                med_sep = float(np.median(np.abs(cand.r_surf_l0 - kept.r_surf_l0)))
                if med_sep < min_median_sep_l0:
                    duplicate = True
                    break
        if not duplicate:
            accepted.append(cand)
    return sorted(accepted, key=lambda w: w.seed_r0_l0)


def track_3d_polar_wraps(
    cos_vol: np.ndarray,
    *,
    z0_coords: np.ndarray,
    ux_scale: np.ndarray,
    uy_scale: np.ndarray,
    y_origin: float,
    x_origin: float,
    scale_factor: float,
    thetas: np.ndarray,
    r_min_scale: float,
    r_max_scale: float,
    anchor_z0: float,
    zone: str,
    pixel_size_um: float = 9.362,
    valley_thresh: float = 115.0,
    max_step_theta: int = 3,
    max_step_z: int = 2,
    smooth_sigma_z: float = 2.0,
    smooth_sigma_theta: float = 3.0,
    min_peak_sep_scale: int = 7,
    min_median_sep_l0: float = 14.0,
    is_full_circle: bool = False,
) -> list[TrackedWrap]:
    """Track all distinct wraps across ``cos_vol`` (``(N_z, H, W)`` at ``scale_factor`` L0/px)."""
    n_z = len(z0_coords)
    if cos_vol.shape[0] != n_z:
        raise ValueError(f"cos_vol depth {cos_vol.shape[0]} != len(z0_coords) {n_z}")
    r_vals = np.arange(r_min_scale, r_max_scale, 1.0, dtype=np.float32)
    n_t = len(thetas)
    pol_vol = np.empty((n_z, n_t, len(r_vals)), dtype=np.float32)
    for zi in range(n_z):
        pol_vol[zi] = sample_polar_slice(
            cos_vol[zi],
            cx=float(ux_scale[zi]),
            cy=float(uy_scale[zi]),
            x_origin=x_origin,
            y_origin=y_origin,
            thetas=thetas,
            r_vals=r_vals,
        )

    zi_anchor = int(np.argmin(np.abs(z0_coords - anchor_z0)))
    t_mid = n_t // 2
    peaks = detect_radial_peaks(
        pol_vol[zi_anchor, t_mid], min_value=205.0, min_sep=min_peak_sep_scale
    )

    z_span_l0 = float(z0_coords[-1] - z0_coords[0])
    cos_t = np.cos(thetas)[None, :]
    sin_t = np.sin(thetas)[None, :]
    ux_l0 = ux_scale[:, None] * scale_factor
    uy_l0 = uy_scale[:, None] * scale_factor

    raw_wraps: list[TrackedWrap] = []
    for p_idx, p0 in enumerate(peaks):
        right_r, right_v = track_valley_walled_1d(
            pol_vol[zi_anchor, t_mid:],
            p0,
            valley_thresh=valley_thresh,
            max_step=max_step_theta,
            smooth_w=12.0,
        )
        left_r, left_v = track_valley_walled_1d(
            pol_vol[zi_anchor, t_mid::-1],
            p0,
            valley_thresh=valley_thresh,
            max_step=max_step_theta,
            smooth_w=12.0,
        )
        r_anchor = np.concatenate([left_r[::-1][:-1], right_r])
        v_anchor = np.concatenate([left_v[::-1][:-1], right_v])

        r_surf = np.zeros((n_z, n_t), dtype=np.float64)
        v_surf = np.zeros((n_z, n_t), dtype=bool)
        r_surf[zi_anchor] = r_anchor
        v_surf[zi_anchor] = v_anchor

        prev = r_anchor.copy()
        for zi in range(zi_anchor + 1, n_z):
            cur, val = track_valley_walled_1d(
                pol_vol[zi],
                prev,
                valley_thresh=valley_thresh,
                max_step=max_step_z,
                smooth_w=12.0,
                anchor_w=4.0,
            )
            r_surf[zi], v_surf[zi] = cur, val
            prev = cur

        prev = r_anchor.copy()
        for zi in range(zi_anchor - 1, -1, -1):
            cur, val = track_valley_walled_1d(
                pol_vol[zi],
                prev,
                valley_thresh=valley_thresh,
                max_step=max_step_z,
                smooth_w=12.0,
                anchor_w=4.0,
            )
            r_surf[zi], v_surf[zi] = cur, val
            prev = cur

        r_smooth = gaussian_smooth_2d(
            r_surf,
            sigma_y=smooth_sigma_z,
            sigma_x=smooth_sigma_theta,
            wrap_x=is_full_circle,
        )
        r_idx = np.clip(np.round(r_smooth).astype(np.int32), 0, len(r_vals) - 1)
        cos_samples = pol_vol[np.arange(n_z)[:, None], np.arange(n_t)[None, :], r_idx]
        r_l0 = (r_smooth + r_min_scale) * scale_factor

        x_l0 = ux_l0 + r_l0 * cos_t
        y_l0 = uy_l0 + r_l0 * sin_t
        arc_l0 = float(np.sqrt(np.diff(x_l0, axis=1) ** 2 + np.diff(y_l0, axis=1) ** 2).sum(axis=1).mean())
        um_to_cm = pixel_size_um * 1e-4
        area_cm2 = (arc_l0 * um_to_cm) * (z_span_l0 * um_to_cm)
        seed_r0_l0 = float((r_min_scale + p0) * scale_factor)
        raw_wraps.append(
            TrackedWrap(
                wrap_id=f"{zone}_r{round(seed_r0_l0):04d}",
                zone=zone,
                seed_r0_l0=seed_r0_l0,
                z0_coords=z0_coords.copy(),
                thetas=thetas.copy(),
                r_surf_l0=r_l0,
                valid_mask=v_surf,
                valid_frac=float(v_surf.mean()),
                mean_cos=float(cos_samples.mean()),
                p10_cos=float(np.percentile(cos_samples, 10)),
                arc_l0=arc_l0,
                area_cm2=area_cm2,
            )
        )

    return deduplicate_wraps(raw_wraps, min_median_sep_l0=min_median_sep_l0)


def build_isometric_surface_grid(
    r_surf_l0: np.ndarray,
    *,
    z0_sampled: np.ndarray,
    thetas: np.ndarray,
    z0_full: np.ndarray,
    ux_full_l0: np.ndarray,
    uy_full_l0: np.ndarray,
    normal_smooth_px: float = 16.0,
) -> dict[str, Any]:
    """Upsample a tracked polar wrap to a 1.0-voxel isometric L0 grid ``(H, W)`` with inward normals.

    Returns a dict with:
    - ``xyz``: float32 ``(3, H, W)`` in ``(x, y, z)`` L0 voxel coordinates
    - ``normal``: float32 ``(3, H, W)`` unit vectors ``(nx, ny, nz)`` pointing inward to umbilicus
    - ``metrics``: isometric spacing and inward-alignment diagnostics
    """
    n_z_full = len(z0_full)
    n_t = len(thetas)
    # 1. Interpolate r_surf_l0 linearly along Z onto every L0 Z-slice.
    r_full = np.empty((n_z_full, n_t), dtype=np.float64)
    for ti in range(n_t):
        r_full[:, ti] = np.interp(z0_full, z0_sampled, r_surf_l0[:, ti])

    # 2. Convert to Cartesian (x, y) on (z, theta) grid and compute mean horizontal arc length.
    x_zt = ux_full_l0[:, None] + r_full * np.cos(thetas)[None, :]
    y_zt = uy_full_l0[:, None] + r_full * np.sin(thetas)[None, :]
    ds_zt = np.sqrt(np.diff(x_zt, axis=1) ** 2 + np.diff(y_zt, axis=1) ** 2)
    mean_ds = ds_zt.mean(axis=0)
    s_cum = np.concatenate([[0.0], np.cumsum(mean_ds)])
    total_arc = float(s_cum[-1])
    width = max(2, round(total_arc) + 1)
    u_grid = np.linspace(0.0, total_arc, width, dtype=np.float64)

    # 3. Resample each row along uniform 1.0-L0-voxel arc-length coordinate u.
    # Vectorized index lookup via searchsorted on monotone s_cum.
    idx_hi = np.clip(np.searchsorted(s_cum, u_grid, side="right"), 1, n_t - 1)
    idx_lo = idx_hi - 1
    denom = np.maximum(s_cum[idx_hi] - s_cum[idx_lo], 1e-9)
    frac = ((u_grid - s_cum[idx_lo]) / denom)[None, :]

    x_zu = x_zt[:, idx_lo] * (1.0 - frac) + x_zt[:, idx_hi] * frac
    y_zu = y_zt[:, idx_lo] * (1.0 - frac) + y_zt[:, idx_hi] * frac
    z_zu = np.broadcast_to(z0_full[:, None], (n_z_full, width)).astype(np.float64, copy=True)

    # 4. Smooth surface normals oriented strictly inward toward the umbilicus.
    # Smooth on a 4x downsampled grid for speed, then upsample back.
    step_s = 4 if (n_z_full >= 32 and width >= 32) else 1
    sig_s = normal_smooth_px / step_s
    x_sm_sub = gaussian_smooth_2d(x_zu[::step_s, ::step_s], sig_s, sig_s)
    y_sm_sub = gaussian_smooth_2d(y_zu[::step_s, ::step_s], sig_s, sig_s)
    z_sm_sub = z_zu[::step_s, ::step_s]

    dz_v, dz_u = np.gradient(z_sm_sub, step_s)
    dx_v, dx_u = np.gradient(x_sm_sub, step_s)
    dy_v, dy_u = np.gradient(y_sm_sub, step_s)

    # Cross product dp/dv x dp/du
    nx_sub = dy_v * dz_u - dz_v * dy_u
    ny_sub = dz_v * dx_u - dx_v * dz_u
    nz_sub = dx_v * dy_u - dy_v * dx_u
    norm_sub = np.maximum(np.sqrt(nx_sub**2 + ny_sub**2 + nz_sub**2), 1e-9)
    nx_sub /= norm_sub
    ny_sub /= norm_sub
    nz_sub /= norm_sub

    # Orient inward toward umbilicus in XY
    inw_x = ux_full_l0[::step_s, None] - x_sm_sub
    inw_y = uy_full_l0[::step_s, None] - y_sm_sub
    dot = nx_sub * inw_x + ny_sub * inw_y
    if float(np.median(dot)) < 0.0:
        nx_sub, ny_sub, nz_sub = -nx_sub, -ny_sub, -nz_sub
        dot = -dot

    if step_s > 1:
        # Bilinear upsample normals back to full (H, W)
        ys = np.linspace(0.0, nx_sub.shape[0] - 1.0, n_z_full)
        xs = np.linspace(0.0, nx_sub.shape[1] - 1.0, width)
        yi0 = np.clip(np.floor(ys).astype(np.int32), 0, nx_sub.shape[0] - 2)
        xi0 = np.clip(np.floor(xs).astype(np.int32), 0, nx_sub.shape[1] - 2)
        fy = (ys - yi0)[:, None]
        fx = (xs - xi0)[None, :]

        def _up(a: np.ndarray) -> np.ndarray:
            top = a[yi0[:, None], xi0[None, :]] * (1.0 - fx) + a[yi0[:, None], xi0[None, :] + 1] * fx
            bot = a[yi0[:, None] + 1, xi0[None, :]] * (1.0 - fx) + a[yi0[:, None] + 1, xi0[None, :] + 1] * fx
            return top * (1.0 - fy) + bot * fy

        nx, ny, nz = _up(nx_sub), _up(ny_sub), _up(nz_sub)
        nlen = np.maximum(np.sqrt(nx**2 + ny**2 + nz**2), 1e-9)
        nx, ny, nz = nx / nlen, ny / nlen, nz / nlen
    else:
        nx, ny, nz = nx_sub, ny_sub, nz_sub

    step_du = np.sqrt(np.diff(x_zu, axis=1) ** 2 + np.diff(y_zu, axis=1) ** 2)
    step_dv = np.sqrt(np.diff(x_zu, axis=0) ** 2 + np.diff(y_zu, axis=0) ** 2 + np.diff(z_zu, axis=0) ** 2)
    xyz = np.stack([x_zu, y_zu, z_zu], axis=0).astype(np.float32)
    normal = np.stack([nx, ny, nz], axis=0).astype(np.float32)
    return {
        "xyz": xyz,
        "normal": normal,
        "metrics": {
            "shape_hw": [int(n_z_full), int(width)],
            "mean_du_l0": float(step_du.mean()),
            "p90_du_l0": float(np.percentile(step_du, 90)),
            "mean_dv_l0": float(step_dv.mean()),
            "inward_alignment_frac": float((dot > 0.0).mean()),
        },
    }


def off_sheet_window_spec(
    *,
    input_depth: int = 17,
    off_shift: int = 12,
) -> dict[str, Any]:
    """Return signed L0 normal offsets for on-sheet and true off-sheet negative-control windows.

    With ``input_depth=17`` and ``off_shift=12``:
    - On-sheet center window: ``d in [-8 .. +8]`` (contains ``d = 0``)
    - Multi-Z sweep ``z_offsets=(-2, 0, +2)``: needs ``d in [-10 .. +10]``
    - ``off_sheet_plus``: ``d in [+4 .. +20]`` (centered at ``+12``, ``0`` strictly excluded!)
    - ``off_sheet_minus``: ``d in [-20 .. -4]`` (centered at ``-12``, ``0`` strictly excluded!)
    """
    if input_depth % 2 != 1 or input_depth < 3:
        raise ValueError(f"input_depth must be an odd integer >= 3, got {input_depth}")
    half = input_depth // 2
    if abs(off_shift) <= half:
        raise ValueError(
            f"off_shift={off_shift} must exceed input_depth // 2 ({half}) so d=0 is strictly "
            "excluded from the off-sheet negative-control window"
        )
    s = abs(int(off_shift))
    on_zero = list(range(-half, half + 1))
    off_plus = list(range(s - half, s + half + 1))
    off_minus = list(range(-s - half, -s + half + 1))
    if 0 in off_plus or 0 in off_minus:
        raise RuntimeError("off-sheet control window unexpectedly contains d=0")
    all_offsets = list(range(-s - half, s + half + 1))
    return {
        "input_depth": input_depth,
        "off_shift": s,
        "all_offsets": all_offsets,
        "on_sheet_center_offsets": on_zero,
        "off_sheet_plus_offsets": off_plus,
        "off_sheet_minus_offsets": off_minus,
        "off_sheet": True,
        "contains_nominal_surface": False,
    }
