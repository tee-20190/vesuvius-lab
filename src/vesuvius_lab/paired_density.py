"""Compare CT density bands along the same physical line in two registered scans."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import cdist


def fixed_to_moving(points: np.ndarray, transform: dict[str, Any]) -> np.ndarray:
    """Map fixed-volume XYZ into moving-volume XYZ using an organizer volreg transform."""
    points = np.asarray(points, dtype=float)
    flat = points.reshape(-1, 3)
    affine = np.eye(4)
    affine[:3] = transform["transformation_matrix"]
    inverse = np.linalg.inv(affine)
    moved = flat @ inverse[:3, :3].T + inverse[:3, 3]
    deform = transform.get("deformation")
    if deform is not None:
        if deform["model"] != "thin-plate-spline" or deform["kernel"] != "-r":
            raise ValueError("unsupported volreg deformation")
        spline = deform["inverse"]
        centre = np.asarray(spline["centre"])
        scale = float(spline["scale"])
        controls = (np.asarray(spline["control_points"]) - centre) / scale
        weights = np.asarray(spline["weights"])
        polynomial = np.asarray(spline["affine"])
        for start in range(0, len(flat), 512):
            section = slice(start, start + 512)
            normalized = (flat[section] - centre) / scale
            moved[section] += (
                polynomial[0] + normalized @ polynomial[1:] - cdist(normalized, controls) @ weights
            )
    return moved.reshape(points.shape)


def sample_lines(
    first: np.ndarray, second: np.ndarray, settings: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    """Nine parallel physical rays on a regular tangent grid. Depth zero is the first trace."""
    delta = np.asarray(second, dtype=float) - first
    distance = np.linalg.norm(delta)
    if distance <= 0 or not np.isfinite(distance):
        raise ValueError("the two surface positions must be distinct and finite")
    normal = delta / distance
    axis = np.eye(3)[np.argmin(np.abs(normal))]
    tangent = np.cross(normal, axis)
    tangent /= np.linalg.norm(tangent)
    along = np.cross(normal, tangent)
    step, margin = settings["step_vox"], settings["margin_vox"]
    depth = np.arange(-margin, np.ceil((distance + margin) / step) * step + step / 2, step)
    offsets = np.asarray(settings["tangent_offsets_vox"])
    dy, dx = np.meshgrid(offsets, offsets, indexing="ij")
    origins = first + dy.reshape(-1, 1) * tangent + dx.reshape(-1, 1) * along
    return depth, origins[:, None, :] + depth[None, :, None] * normal


def density_bands(
    depth: np.ndarray,
    signal: np.ndarray,
    endpoints: tuple[float, float],
    sigma: float,
    settings: dict[str, Any],
) -> dict[str, Any]:
    """Find each trace's nearest local density maximum and the valley between distinct maxima."""
    step = settings["step_vox"]
    smoothed = gaussian_filter1d(signal.astype(float), sigma / step)
    # Match HerculeX calibration.bench.ridge's local-maximum and plateau convention.
    peaks = np.flatnonzero((smoothed[1:-1] > smoothed[:-2]) & (smoothed[1:-1] >= smoothed[2:])) + 1
    tolerance = settings["endpoint_tolerance_vox"]
    positions = []
    for endpoint in endpoints:
        eligible = peaks[np.abs(depth[peaks] - endpoint) <= tolerance]
        positions.append(
            int(eligible[np.argmin(np.abs(depth[eligible] - endpoint))]) if eligible.size else None
        )
    span = float(np.ptp(np.percentile(smoothed, [5, 95])))
    a, b = positions
    drop = None
    relative = None
    if a is not None and b is not None and a < b:
        valley = float(smoothed[a : b + 1].min())
        drop = float(min(smoothed[a], smoothed[b]) - valley)
        relative = drop / span if span > 0 else 0.0
    if (
        relative is not None
        and relative >= settings["min_relative_valley"]
        and drop >= settings["min_drop_bytes"]
    ):
        state = "two_bands"
    elif a is None and b is None:
        state = "neither"
    elif b is None:
        state = "first_only"
    elif a is None:
        state = "second_only"
    else:
        state = "unresolved_valley"
    return {
        "state": state,
        "peak_depths": [float(depth[i]) if i is not None else None for i in positions],
        "valley_drop_bytes": drop,
        "relative_valley": relative,
        "profile_span_bytes": span,
    }


def cross_scan_agreement(native, fine, settings):
    state = native["state"]
    if state != fine["state"] or state not in {"two_bands", "first_only", "second_only"}:
        return "unresolved"
    offsets = [
        abs(a - b)
        for a, b in zip(native["peak_depths"], fine["peak_depths"])
        if a is not None and b is not None
    ]
    if max(offsets) > settings["endpoint_tolerance_vox"]:
        return "unresolved"
    return state


def evaluate_lines(
    depth: np.ndarray,
    distance: float,
    readings: dict[str, tuple[np.ndarray, np.ndarray]],
    settings: dict[str, Any],
) -> dict[str, Any]:
    """Score only jointly measured profiles and retain the two shifted geometry controls."""
    support = {}
    signals = {}
    for name, (values, measured) in readings.items():
        nonzero = float(np.mean(values > 0))
        support[name] = {"measured_fraction": float(measured.mean()), "nonzero_fraction": nonzero}
        if measured.all() and nonzero >= settings["minimum_nonzero_fraction"]:
            signals[name] = np.median(values, axis=0)
    if signals.keys() != readings.keys():
        return {"support": support, "valid": False}
    outcomes = {}
    for sigma in settings["sigma_vox"]:
        variants = {}
        for shift in settings["pair_shifts_vox"]:
            ends = (shift, distance + shift)
            by_scan = {
                name: density_bands(depth, signal, ends, sigma, settings)
                for name, signal in signals.items()
            }
            median_state = cross_scan_agreement(by_scan["native"], by_scan["fine_r2"], settings)
            matched_rays = 0
            if median_state != "unresolved":
                for native_ray, fine_ray in zip(readings["native"][0], readings["fine_r2"][0]):
                    n = density_bands(depth, native_ray, ends, sigma, settings)
                    f = density_bands(depth, fine_ray, ends, sigma, settings)
                    matched_rays += cross_scan_agreement(n, f, settings) == median_state
            ray_count = len(readings["native"][0])
            variants[str(shift)] = {
                "agreement": median_state if 2 * matched_rays > ray_count else "unresolved",
                "median_agreement": median_state,
                "supporting_paired_rays": matched_rays,
                "total_paired_rays": ray_count,
                "scans": by_scan,
            }
        outcomes[str(sigma)] = variants
    return {"support": support, "valid": True, "outcomes": outcomes}
