"""NumPy reference for the numerics of upstream flat (surface-volume) ink inference.

Each function mirrors one piece of ``ScrollPrize/villa`` at commit ``c8f3ba45``:

* ``robust_mad_normalize`` - ``vc_reader`` ``Normalize("robust", lower=1, upper=99)``
  (``vc_reader/src/cpp/transforms/cpu/normalization.hpp``), which is what
  ``ink_detection/data/normalization.py`` calls for ``image_normalization = "robust_mad"``.
* ``select_layer_indices`` / ``sliding_positions`` / ``resolve_stride`` / ``hann_importance_map``
  / ``BlendAccumulator`` - ``ink_detection/inference/infer.py``.

The Colab runner (``scripts/colab_blackwell_baseline.py``) calls these same functions, so the
code under test is the code that runs. Only NumPy is imported here; the dihedral test-time
augmentation helpers also accept ``torch.Tensor`` by duck typing.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

# ------------------------------------------------------------------------------------------
# Normalization
# ------------------------------------------------------------------------------------------

_MAD_TO_SIGMA = 1.4826
_MIN_SCALE = 1e-6


def _lerp(a: float, b: float, t: float) -> float:
    d = b - a
    return b - d * (1.0 - t) if t >= 0.5 else a + d * t


def linear_percentiles(values: np.ndarray, percents: Sequence[float]) -> list[float]:
    """NumPy-default ("linear") percentiles, interpolated in float64 on the values' own dtype.

    Same virtual index and lerp as upstream ``percentile_detail`` (and as ``np.percentile`` on
    float64 input). Selecting ranks with ``np.partition`` avoids a full sort or a float64 copy.
    """
    flat = np.asarray(values).ravel()
    n = flat.size
    if n == 0:
        raise ValueError("percentile of an empty array")
    plans: list[tuple[int, int, float]] = []
    for percent in percents:
        q = float(percent) / 100.0
        virtual = n * q + (1.0 + q * -1.0) - 1.0
        if virtual >= n - 1:
            plans.append((n - 1, n - 1, 0.0))
        elif virtual < 0:
            plans.append((0, 0, 0.0))
        else:
            below = math.floor(virtual)
            plans.append((below, below + 1, virtual - below))
    ranks = sorted({rank for low, high, _ in plans for rank in (low, high)})
    selected = np.partition(flat, ranks)
    return [_lerp(float(selected[low]), float(selected[high]), t) for low, high, t in plans]


def robust_scale(mad: float, deviation: float, span: float) -> float:
    """1.4826 * MAD, else the first usable fallback: population std, half the span, then 1."""
    scale = _MAD_TO_SIGMA * mad
    if math.isfinite(scale) and scale >= _MIN_SCALE:
        return scale
    if math.isfinite(deviation) and abs(deviation) >= _MIN_SCALE:
        return abs(deviation)
    if math.isfinite(span) and abs(span) / 2 >= _MIN_SCALE:
        return abs(span) / 2
    return 1.0


def robust_mad_normalize(
    patch: np.ndarray, *, lower: float = 1.0, upper: float = 99.0
) -> np.ndarray:
    """Clip to the ``(lower, upper)`` percentiles, then ``(x - median) / (1.4826 * MAD)``.

    Statistics are taken over every voxel of the patch, zero padding included, exactly as
    upstream normalizes the padded ``[Z, Y, X]`` patch as one channel. Returns float32.
    """
    values = np.asarray(patch).astype(np.float32, copy=True)
    if values.size == 0:
        return values
    if not np.isfinite(values).all():
        raise ValueError("normalization requires finite crop values")
    flat = values.reshape(-1)
    # Population standard deviation before clipping: only used as the fallback scale.
    deviation = float(flat.std(dtype=np.float64))
    low, high = linear_percentiles(flat, (lower, upper))
    np.clip(flat, np.float32(low), np.float32(high), out=flat)
    (center,) = linear_percentiles(flat, (50.0,))
    deviations = np.abs(flat.astype(np.float64) - center)
    (mad,) = linear_percentiles(deviations, (50.0,))
    scale = robust_scale(mad, deviation, high - low)
    normalized = ((flat.astype(np.float64) - center) / scale).astype(np.float32)
    normalized[~np.isfinite(normalized)] = 0.0
    return normalized.reshape(values.shape)


# ------------------------------------------------------------------------------------------
# Depth (Z) window selection
# ------------------------------------------------------------------------------------------


def center_window_start(depth: int, input_depth: int) -> int:
    """First layer of the centred window; upstream picks the upper centre for an even excess."""
    depth, input_depth = int(depth), int(input_depth)
    if input_depth <= 0:
        raise ValueError(f"input_depth must be positive, got {input_depth}")
    if depth < input_depth:
        raise ValueError(
            f"volume depth {depth} is smaller than the model input depth {input_depth}; "
            "zero-padded short windows are not supported by this runner"
        )
    return depth // 2 - input_depth // 2


def select_layer_indices(
    depth: int, input_depth: int, *, offset: int = 0, direction: str = "forward"
) -> np.ndarray:
    """Source layer indices fed to the model, in model order.

    ``offset`` moves the centred window along Z (``0`` is the upstream default). ``direction``
    is ``"forward"`` or ``"reverse"`` (the same layers in reversed order, the depth-order
    negative control). Raises if the shifted window would leave the volume.
    """
    if direction not in ("forward", "reverse"):
        raise ValueError(f"direction must be 'forward' or 'reverse', got {direction!r}")
    start = center_window_start(depth, input_depth) + int(offset)
    if start < 0 or start + input_depth > depth:
        raise ValueError(
            f"z offset {offset} puts the {input_depth}-layer window at "
            f"[{start}, {start + input_depth}) outside the volume depth {depth}"
        )
    indices = np.arange(start, start + input_depth, dtype=np.int64)
    return indices[::-1] if direction == "reverse" else indices


def feasible_offset_range(depth: int, input_depth: int) -> tuple[int, int]:
    """Smallest and largest ``offset`` that keep the whole window inside the volume."""
    start = center_window_start(depth, input_depth)
    return -start, depth - input_depth - start


def clamp_offset(depth: int, input_depth: int, requested: int) -> int:
    """``requested`` limited to the feasible range (``0`` when the volume has no room at all)."""
    low, high = feasible_offset_range(depth, input_depth)
    return max(low, min(high, int(requested)))


# ------------------------------------------------------------------------------------------
# Sliding window tiling and Hann overlap-add blending
# ------------------------------------------------------------------------------------------


def resolve_stride(patch_size: int, overlap: float) -> int:
    patch_size, overlap = int(patch_size), float(overlap)
    if not 0.0 <= overlap < 1.0:
        raise ValueError(f"overlap must be in [0, 1), got {overlap}")
    return max(1, round(patch_size * (1.0 - overlap)))


def sliding_positions(length: int, patch_size: int, stride: int) -> list[int]:
    """Patch origins along one axis, with a final position aligned to the far boundary."""
    if length <= patch_size:
        return [0]
    positions = list(range(0, length - patch_size + 1, max(1, stride)))
    last = length - patch_size
    if positions[-1] != last:
        positions.append(last)
    return positions


def tile_origins(shape_hw: tuple[int, int], patch_size: int, stride: int) -> list[tuple[int, int]]:
    height, width = (int(v) for v in shape_hw)
    patch_size, stride = int(patch_size), int(stride)
    if height <= 0 or width <= 0:
        raise ValueError(f"shape_hw must be positive, got {shape_hw}")
    if patch_size <= 0 or stride <= 0:
        raise ValueError(f"patch_size and stride must be positive, got {(patch_size, stride)}")
    return [
        (y0, x0)
        for y0 in sliding_positions(height, patch_size, stride)
        for x0 in sliding_positions(width, patch_size, stride)
    ]


def validate_roi_bounds(
    parent_hw: tuple[int, int], roi_bounds: tuple[int, int, int, int]
) -> tuple[int, int, int, int]:
    """Validate ``(r0, r1, c0, c1)`` against ``parent_hw``."""
    height, width = (int(v) for v in parent_hw)
    r0, r1, c0, c1 = (int(v) for v in roi_bounds)
    if not (0 <= r0 < r1 <= height and 0 <= c0 < c1 <= width):
        raise ValueError(f"roi_bounds {roi_bounds} is empty or outside parent grid {parent_hw}")
    return r0, r1, c0, c1


def intersecting_tile_origins(
    parent_hw: tuple[int, int],
    patch_size: int,
    stride: int,
    roi_bounds: tuple[int, int, int, int] | None = None,
) -> list[tuple[int, int]]:
    """Parent-grid tile origins intersecting ``roi_bounds`` (matching villa ``iter_blocks``)."""
    height, width = (int(v) for v in parent_hw)
    origins = tile_origins((height, width), patch_size, stride)
    if roi_bounds is None:
        return origins
    r0, r1, c0, c1 = validate_roi_bounds((height, width), roi_bounds)
    selected: list[tuple[int, int]] = []
    for y0, x0 in origins:
        valid_h = min(patch_size, height - y0)
        valid_w = min(patch_size, width - x0)
        if y0 < r1 and y0 + valid_h > r0 and x0 < c1 and x0 + valid_w > c0:
            selected.append((y0, x0))
    return selected


def roi_fetch_bounds(
    parent_hw: tuple[int, int],
    patch_size: int,
    stride: int,
    roi_bounds: tuple[int, int, int, int],
) -> tuple[int, int, int, int]:
    """Minimal parent bounding box ``(y0, y1, x0, x1)`` covering all tiles intersecting the ROI."""
    height, width = (int(v) for v in parent_hw)
    origins = intersecting_tile_origins((height, width), patch_size, stride, roi_bounds)
    if not origins:
        raise ValueError(f"no tiles intersect roi_bounds {roi_bounds} on {parent_hw}")
    y0 = min(oy for oy, _ in origins)
    x0 = min(ox for _, ox in origins)
    y1 = min(height, max(oy + patch_size for oy, _ in origins))
    x1 = min(width, max(ox + patch_size for _, ox in origins))
    return y0, y1, x0, x1


def hann_importance_map(patch_size: int) -> np.ndarray:
    """Upstream "hann" blend weights: symmetric Hann outer product, peak 1, floored at 0.001.

    The floor keeps a boundary pixel covered by a single patch normalizable.
    """
    patch_size = int(patch_size)
    if patch_size <= 0:
        raise ValueError(f"patch_size must be positive, got {patch_size}")
    window = np.hanning(patch_size).astype(np.float32) if patch_size > 1 else np.ones(1, np.float32)
    weight = np.outer(window, window).astype(np.float32)
    weight /= max(float(weight.max()), float(np.finfo(np.float32).eps))
    return np.maximum(weight, np.float32(0.001))


def read_padded_patch(
    volume_zyx: np.ndarray,
    y0: int,
    x0: int,
    patch_size: int,
    *,
    valid_h: int | None = None,
    valid_w: int | None = None,
) -> np.ndarray:
    """``[Z, patch, patch]`` crop at ``(y0, x0)``, zero-padded past the bottom/right edges."""
    depth, height, width = volume_zyx.shape
    if y0 < 0 or x0 < 0:
        raise ValueError(f"patch origin must be non-negative, got {(y0, x0)}")
    copy_h = min(height - y0, patch_size if valid_h is None else valid_h)
    copy_w = min(width - x0, patch_size if valid_w is None else valid_w)
    if copy_h < 0 or copy_w < 0:
        raise ValueError(f"patch origin {(y0, x0)} lies outside slab {(height, width)}")
    patch = np.zeros((depth, patch_size, patch_size), dtype=volume_zyx.dtype)
    patch[:, :copy_h, :copy_w] = volume_zyx[:, y0 : y0 + copy_h, x0 : x0 + copy_w]
    return patch


class BlendAccumulator:
    """Float32 weighted overlap-add of probability tiles into one ``[H, W]`` map."""

    def __init__(self, shape_hw: tuple[int, int], weight_map: np.ndarray) -> None:
        self.height, self.width = (int(v) for v in shape_hw)
        self.weight_map = np.asarray(weight_map, dtype=np.float32)
        self.probability_sum = np.zeros((self.height, self.width), dtype=np.float32)
        self.weight_sum = np.zeros((self.height, self.width), dtype=np.float32)

    def add(self, y0: int, x0: int, tile: np.ndarray) -> None:
        """Add one model-sized tile whose top-left corner sits at ``(y0, x0)``."""
        tile_f = np.asarray(tile, dtype=np.float32)
        if not np.isfinite(tile_f).all():
            raise ValueError("tile contains non-finite values")
        valid_h = min(tile_f.shape[0], self.height - y0)
        valid_w = min(tile_f.shape[1], self.width - x0)
        weights = self.weight_map[:valid_h, :valid_w]
        target = (slice(y0, y0 + valid_h), slice(x0, x0 + valid_w))
        self.probability_sum[target] += tile_f[:valid_h, :valid_w] * weights
        self.weight_sum[target] += weights

    def add_clipped(
        self,
        y0: int,
        x0: int,
        tile: np.ndarray,
        *,
        valid_h: int,
        valid_w: int,
        roi_bounds: tuple[int, int, int, int],
    ) -> None:
        """Add the intersection of a parent-grid tile with ``roi_bounds=(r0, r1, c0, c1)``."""
        tile_f = np.asarray(tile, dtype=np.float32)
        if not np.isfinite(tile_f).all():
            raise ValueError("tile contains non-finite values")
        r0, r1, c0, c1 = roi_bounds
        top, bottom = max(y0, r0), min(y0 + valid_h, r1)
        left, right = max(x0, c0), min(x0 + valid_w, c1)
        if top >= bottom or left >= right:
            return
        ty0, ty1 = top - y0, bottom - y0
        tx0, tx1 = left - x0, right - x0
        ry0, ry1 = top - r0, bottom - r0
        rx0, rx1 = left - c0, right - c0
        weights = self.weight_map[ty0:ty1, tx0:tx1]
        self.probability_sum[ry0:ry1, rx0:rx1] += tile_f[ty0:ty1, tx0:tx1] * weights
        self.weight_sum[ry0:ry1, rx0:rx1] += weights

    def finalize(self) -> np.ndarray:
        """Normalized probabilities in ``[0, 1]``; pixels no tile covered stay 0."""
        out = self.probability_sum.copy()
        np.divide(out, self.weight_sum, out=out, where=self.weight_sum > 1e-6)
        if not np.isfinite(out).all():
            raise ValueError("blended probability map contains non-finite values")
        return np.clip(out, 0.0, 1.0, out=out)


def to_uint8(probability: np.ndarray) -> np.ndarray:
    """Upstream TIFF encoding: clip to ``[0, 1]``, scale by 255, truncate."""
    arr = np.asarray(probability)
    if arr.size and not np.isfinite(arr).all():
        raise ValueError("probability map contains non-finite values")
    return (np.clip(arr, 0.0, 1.0) * 255).astype(np.uint8)


# ------------------------------------------------------------------------------------------
# Dihedral test-time augmentation over the last two (Y, X) axes
# ------------------------------------------------------------------------------------------

TTA_CHOICES = (1, 2, 8)


def _rot90(x: Any, k: int) -> Any:
    if isinstance(x, np.ndarray):
        return np.rot90(x, k, axes=(-2, -1))
    return x.rot90(k, dims=(-2, -1))


def _flip_x(x: Any) -> Any:
    if isinstance(x, np.ndarray):
        return x[..., ::-1]
    return x.flip(-1)


def tta_apply(x: Any, index: int) -> Any:
    """Variant ``index`` of a square ``[..., Y, X]`` array: bit 0 mirrors X, bits 1-2 count
    quarter turns. ``--tta 1`` is the identity, ``2`` adds the mirror, ``8`` is all of D4."""
    turns, mirror = index >> 1, index & 1
    out = _rot90(x, turns)
    return _flip_x(out) if mirror else out


def tta_invert(x: Any, index: int) -> Any:
    """Undo :func:`tta_apply` on a model output so variants can be averaged."""
    turns, mirror = index >> 1, index & 1
    out = _flip_x(x) if mirror else x
    return _rot90(out, -turns)


def tta_average(predict: Callable[[Any], Any], batch: Any, tta: int) -> Any:
    """Mean of ``predict`` over the first ``tta`` dihedral variants, each mapped back."""
    if tta not in TTA_CHOICES:
        raise ValueError(f"tta must be one of {TTA_CHOICES}, got {tta}")
    total = None
    for index in range(tta):
        restored = tta_invert(predict(tta_apply(batch, index)), index)
        total = restored if total is None else total + restored
    return total / tta


# ------------------------------------------------------------------------------------------
# Sliding-window driver (model-agnostic: the model is any batch -> probability callable)
# ------------------------------------------------------------------------------------------


def sliding_window_predict(
    window_zyx: np.ndarray,
    predict: Callable[[np.ndarray], np.ndarray],
    *,
    patch_size: int,
    stride: int,
    batch_size: int = 8,
    reverse: bool = True,
    workers: int = 1,
    parent_hw: tuple[int, int] | None = None,
    roi_bounds: tuple[int, int, int, int] | None = None,
    fetch_origin: tuple[int, int] = (0, 0),
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Tile ``window_zyx`` ([Z, H, W], model depth order), predict, and Hann-blend.

    ``predict`` maps a float32 ``[B, 1, Z, patch, patch]`` batch of normalized patches to
    ``[B, patch, patch]`` finite probabilities. With ``reverse`` the same normalized patches are
    also fed with their depth axis flipped (the reversed-depth negative control); normalization is
    a per-voxel map of order statistics, so normalizing once and flipping equals normalizing the
    flipped patch.

    When ``roi_bounds=(r0, r1, c0, c1)`` is given, tiles are scheduled on the full ``parent_hw``
    grid (matching upstream ``villa`` ``iter_blocks``), fetched relative to ``fetch_origin``, and
    clipped into the ``(r1 - r0, c1 - c0)`` ROI output map so every pixel matches cropping the
    full-segment prediction.

    As upstream does, patches whose raw voxels are all zero are skipped and contribute nothing.
    Returns ``({"forward": map, ...}, {"tiles": n, "tiles_evaluated": m, "tiles_skipped_empty": k})``.
    """
    patch_size = int(patch_size)
    stride = int(stride)
    batch_size = int(batch_size)
    workers = int(workers)
    if patch_size < 1:
        raise ValueError(f"patch_size must be >= 1, got {patch_size}")
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")

    _, slab_h, slab_w = window_zyx.shape
    full_h, full_w = (int(v) for v in (parent_hw if parent_hw is not None else (slab_h, slab_w)))
    fetch_y0, fetch_x0 = (int(v) for v in fetch_origin)
    if roi_bounds is not None:
        r0, r1, c0, c1 = validate_roi_bounds((full_h, full_w), roi_bounds)
        out_hw = (r1 - r0, c1 - c0)
    else:
        r0, r1, c0, c1 = 0, full_h, 0, full_w
        out_hw = (full_h, full_w)

    origins = intersecting_tile_origins((full_h, full_w), patch_size, stride, (r0, r1, c0, c1))
    weight_map = hann_importance_map(patch_size) if stride < patch_size else np.ones(
        (patch_size, patch_size), dtype=np.float32
    )
    directions = ("forward", "reverse") if reverse else ("forward",)
    accumulators = {name: BlendAccumulator(out_hw, weight_map) for name in directions}
    skipped = 0
    evaluated_by_dir = {name: 0 for name in directions}

    def prepare(origin: tuple[int, int]) -> np.ndarray | None:
        y0, x0 = origin
        valid_h = min(patch_size, full_h - y0)
        valid_w = min(patch_size, full_w - x0)
        raw = read_padded_patch(
            window_zyx,
            y0 - fetch_y0,
            x0 - fetch_x0,
            patch_size,
            valid_h=valid_h,
            valid_w=valid_w,
        )
        return robust_mad_normalize(raw) if raw.any() else None

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for first in range(0, len(origins), batch_size):
            chunk = origins[first : first + batch_size]
            prepared = list(pool.map(prepare, chunk))
            kept = [(origin, patch) for origin, patch in zip(chunk, prepared) if patch is not None]
            skipped += len(chunk) - len(kept)
            if not kept:
                continue
            batch = np.stack([patch for _, patch in kept])[:, None]
            for name in directions:
                oriented = batch if name == "forward" else np.ascontiguousarray(batch[:, :, ::-1])
                probabilities = np.asarray(predict(oriented))
                if probabilities.shape != (len(kept), patch_size, patch_size):
                    raise ValueError(
                        f"predict returned shape {probabilities.shape}, expected "
                        f"{(len(kept), patch_size, patch_size)}"
                    )
                if not np.isfinite(probabilities).all():
                    raise ValueError(
                        f"predict returned non-finite probabilities for direction {name!r}"
                    )
                for (y0, x0), tile in zip((origin for origin, _ in kept), probabilities):
                    valid_h = min(patch_size, full_h - y0)
                    valid_w = min(patch_size, full_w - x0)
                    accumulators[name].add_clipped(
                        y0,
                        x0,
                        tile,
                        valid_h=valid_h,
                        valid_w=valid_w,
                        roi_bounds=(r0, r1, c0, c1),
                    )
                evaluated_by_dir[name] += len(kept)

    evaluated = evaluated_by_dir["forward"]
    if any(count != evaluated for count in evaluated_by_dir.values()):
        raise RuntimeError(f"direction tile counts disagree: {evaluated_by_dir}")
    if evaluated + skipped != len(origins):
        raise RuntimeError(
            f"tile accounting mismatch: scheduled={len(origins)}, "
            f"evaluated={evaluated}, skipped={skipped}"
        )
    maps = {name: accumulator.finalize() for name, accumulator in accumulators.items()}
    return maps, {
        "tiles": len(origins),
        "tiles_evaluated": evaluated,
        "tiles_skipped_empty": skipped,
    }


# ------------------------------------------------------------------------------------------
# Label resampling onto the native surface-volume grid
# ------------------------------------------------------------------------------------------


def nearest_indices(native_length: int, label_length: int) -> np.ndarray:
    """Label index for each native pixel: ``floor(i * label_length / native_length)``."""
    index = (np.arange(native_length, dtype=np.int64) * label_length) // native_length
    return np.minimum(index, label_length - 1)


def resample_nearest(label: np.ndarray, native_hw: tuple[int, int]) -> np.ndarray:
    """Nearest-neighbour resample of a 2D label array onto ``native_hw``."""
    height, width = (int(v) for v in native_hw)
    rows = nearest_indices(height, label.shape[0])
    cols = nearest_indices(width, label.shape[1])
    return label[rows][:, cols]


def pick_label_level(
    level_shapes: dict[str, tuple[int, int]],
    native_hw: tuple[int, int],
    *,
    max_anisotropy: float = 0.02,
) -> tuple[str, float, float]:
    """Choose the label pyramid level closest in size to the native grid.

    Returns ``(level, scale_y, scale_x)`` with ``scale = native / label``. Raises if the two axes
    disagree by more than ``max_anisotropy``: that means the grids are not renders of the same
    mesh and a plain rescale would misregister the labels.
    """
    if not level_shapes:
        raise ValueError("label pyramid has no levels")
    height, width = (int(v) for v in native_hw)

    def distance(shape: tuple[int, int]) -> float:
        return abs(math.log(height / shape[0])) + abs(math.log(width / shape[1]))

    level = min(level_shapes, key=lambda name: distance(level_shapes[name]))
    scale_y = height / level_shapes[level][0]
    scale_x = width / level_shapes[level][1]
    if abs(scale_y / scale_x - 1.0) > max_anisotropy:
        raise ValueError(
            f"label level {level} shape {level_shapes[level]} does not match native grid "
            f"{(height, width)} isotropically (scale_y={scale_y:.4f}, scale_x={scale_x:.4f})"
        )
    return level, scale_y, scale_x
