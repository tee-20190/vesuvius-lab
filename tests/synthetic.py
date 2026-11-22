"""Synthetic sheets and CT volumes shared by the Stage 1 geometry tests (NumPy only)."""

from __future__ import annotations

import numpy as np

from vesuvius_lab import ct_sampling as cs
from vesuvius_lab.tifxyz import QUALITY_LOCKED, QUALITY_UNKNOWN, Tifxyz

CENTRE = (300.0, 300.0)


def make_mesh(xyz: np.ndarray, stride: float, *, valid: np.ndarray | None = None, **meta) -> Tifxyz:
    xyz = np.asarray(xyz, dtype=np.float32).copy()
    if valid is None:
        valid = np.ones(xyz.shape[1:], dtype=bool)
    xyz[:, ~valid] = -1.0
    quality = np.where(valid, QUALITY_LOCKED, QUALITY_UNKNOWN).astype(np.uint8)
    full_meta = {"format": "tifxyz", "scale": [1.0 / stride, 1.0 / stride], "stride": stride, **meta}
    return Tifxyz(xyz=xyz, valid=valid, stride=float(stride), meta=full_meta, quality=quality)


def plane_mesh(rows: int, cols: int, stride: float, *, origin=(10.0, 20.0, 30.0), **meta) -> Tifxyz:
    """A flat sheet at constant x: rows run along +z, columns along +y; row x col = -x."""
    i, j = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
    xyz = np.stack(
        [np.full(i.shape, origin[0]), origin[1] + j * stride, origin[2] + i * stride]
    )
    return make_mesh(xyz, stride, **meta)


def cylinder_mesh(
    radius: float,
    stride: float,
    rows: int,
    cols: int,
    *,
    z0: float = 40.0,
    theta0: float = 0.2,
    centre=CENTRE,
    **meta,
) -> Tifxyz:
    """One winding patch: rows along +z, columns along the arc; row x col points to the axis."""
    i, j = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
    theta = theta0 + j * stride / radius
    xyz = np.stack(
        [centre[0] + radius * np.cos(theta), centre[1] + radius * np.sin(theta), z0 + i * stride]
    )
    return make_mesh(xyz, stride, **meta)


def radial_volume(shape=(160, 600, 600), *, sheets=(200.0,), half_thickness=3.0, air=50, tissue=130, centre=CENTRE):
    """A uint8 ``[z, y, x]`` volume of concentric sheets in air, with a mild z gradient."""
    z, y, x = np.meshgrid(*(np.arange(n) for n in shape), indexing="ij", sparse=True)
    radius = np.hypot(x - centre[0], y - centre[1])
    volume = np.full(np.broadcast_shapes(z.shape, radius.shape), float(air))
    for sheet in sheets:
        volume = np.where(np.abs(radius - sheet) <= half_thickness, float(tissue), volume)
    return (volume + (z % 7)).astype(np.uint8)


def array_volume(array: np.ndarray, chunks=(32, 32, 32), *, absent=(), **options) -> cs.ChunkedVolume:
    """Serve an in-memory ``[z, y, x]`` array chunk by chunk, as raw Zarr v2 chunks are."""
    spec = cs.ArraySpec(tuple(array.shape), tuple(chunks))
    calls: list[tuple[int, int, int]] = []

    def fetch(index):
        calls.append(index)
        if index in absent:
            return None
        block = np.zeros(chunks, dtype=np.uint8)
        source = array[tuple(slice(i * c, (i + 1) * c) for i, c in zip(index, chunks))]
        block[tuple(slice(0, n) for n in source.shape)] = source
        return block.tobytes()

    volume = cs.ChunkedVolume(spec, fetch, **options)
    volume.calls = calls
    return volume
