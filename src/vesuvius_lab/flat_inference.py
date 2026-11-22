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
    return [
        (y0, x0)
        for y0 in sliding_positions(height, patch_size, stride)
        for x0 in sliding_positions(width, patch_size, stride)
    ]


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


def read_padded_patch(volume_zyx: np.ndarray, y0: int, x0: int, patch_size: int) -> np.ndarray:
    """``[Z, patch, patch]`` crop at ``(y0, x0)``, zero-padded past the bottom/right edges."""
    depth, height, width = volume_zyx.shape
    y1, x1 = min(height, y0 + patch_size), min(width, x0 + patch_size)
    patch = np.zeros((depth, patch_size, patch_size), dtype=volume_zyx.dtype)
    patch[:, : y1 - y0, : x1 - x0] = volume_zyx[:, y0:y1, x0:x1]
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
        valid_h = min(tile.shape[0], self.height - y0)
        valid_w = min(tile.shape[1], self.width - x0)
        weights = self.weight_map[:valid_h, :valid_w]
        target = (slice(y0, y0 + valid_h), slice(x0, x0 + valid_w))
        self.probability_sum[target] += tile[:valid_h, :valid_w].astype(np.float32) * weights
        self.weight_sum[target] += weights

    def finalize(self) -> np.ndarray:
        """Normalized probabilities in ``[0, 1]``; pixels no tile covered stay 0."""
        out = self.probability_sum.copy()
        np.divide(out, self.weight_sum, out=out, where=self.weight_sum > 1e-6)
        return np.clip(out, 0.0, 1.0, out=out)


def to_uint8(probability: np.ndarray) -> np.ndarray:
    """Upstream TIFF encoding: clip to ``[0, 1]``, scale by 255, truncate."""
    return (np.clip(probability, 0.0, 1.0) * 255).astype(np.uint8)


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
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Tile ``window_zyx`` ([Z, H, W], model depth order), predict, and Hann-blend.

    ``predict`` maps a float32 ``[B, 1, Z, patch, patch]`` batch of normalized patches to
    ``[B, patch, patch]`` probabilities. With ``reverse`` the same normalized patches are also
    fed with their depth axis flipped (the reversed-depth negative control); normalization is a
    per-voxel map of order statistics, so normalizing once and flipping equals normalizing the
    flipped patch.

    As upstream does, patches whose raw voxels are all zero are skipped and contribute nothing.
    Returns ``({"forward": map, "reverse": map}, {"tiles": n, "tiles_skipped_empty": n})``.
    """
    _, height, width = window_zyx.shape
    origins = tile_origins((height, width), patch_size, stride)
    weight_map = hann_importance_map(patch_size) if stride < patch_size else np.ones(
        (patch_size, patch_size), dtype=np.float32
    )
    directions = ("forward", "reverse") if reverse else ("forward",)
    accumulators = {name: BlendAccumulator((height, width), weight_map) for name in directions}
    skipped = 0

    def prepare(origin: tuple[int, int]) -> np.ndarray | None:
        raw = read_padded_patch(window_zyx, origin[0], origin[1], patch_size)
        return robust_mad_normalize(raw) if raw.any() else None

    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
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
                for (y0, x0), tile in zip((origin for origin, _ in kept), probabilities):
                    accumulators[name].add(y0, x0, tile)
    maps = {name: accumulator.finalize() for name, accumulator in accumulators.items()}
    return maps, {"tiles": len(origins), "tiles_skipped_empty": skipped}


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
