"""Conservative native-grid support for matches between reference and fitted meshes."""

from __future__ import annotations

import operator

import numpy as np

from .registration import NodeMatch, continuous_cells

_NODE_KEY = np.dtype([("row", np.int64), ("col", np.int64)])


def _node_keys(nodes_rc: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(nodes_rc, dtype=np.int64).view(_NODE_KEY).ravel()


def native_supported_cells(
    match: NodeMatch, native_nodes_rc: np.ndarray, max_spread: int
) -> np.ndarray:
    """Find reference cells with a complete rectangle of valid fitted-grid vertices.

    The match must land on integer native node indices. The native_nodes_rc array
    holds all valid native vertices in scope, including those between matches.
    An accepted quad has a nondegenerate footprint and four noncollapsed edges. The
    footprints of adjacent accepted quads share at least a native edge because both
    include the distinct endpoints of their shared edge.

    This is a sufficient condition for local grid connectivity. It can miss valid
    paths around holes, and mesh geometry may still fold or jump within valid cells.
    """
    limit = operator.index(max_spread)
    if limit < 0:
        raise ValueError("max_spread must be nonnegative")
    native_nodes_rc = np.asarray(native_nodes_rc)
    if (
        native_nodes_rc.ndim != 2
        or native_nodes_rc.shape[1] != 2
        or not np.issubdtype(native_nodes_rc.dtype, np.integer)
    ):
        raise ValueError("native_nodes_rc must be an array of integer (row, col) pairs")

    cells = continuous_cells(match, limit)
    rows, cols = np.nonzero(cells)
    cells[rows, cols] = False
    if not len(rows) or not len(native_nodes_rc):
        return cells

    landings = np.stack((match.row, match.col), axis=-1)
    corners = np.stack(
        (
            landings[rows, cols],
            landings[rows + 1, cols],
            landings[rows + 1, cols + 1],
            landings[rows, cols + 1],
        ),
        axis=1,
    )
    if np.any(corners != np.floor(corners)):
        raise ValueError("native support requires integer landing indices")
    corners = corners.astype(np.int64)

    lower = corners.min(axis=1)
    span = corners.max(axis=1) - lower
    distinct_edges = (corners != np.roll(corners, -1, axis=1)).any(axis=2).all(axis=1)
    supported = distinct_edges & (span > 0).all(axis=1)
    native_keys = np.sort(_node_keys(native_nodes_rc))
    for dr in range(1 + int(span[:, 0].max())):
        for dc in range(1 + int(span[:, 1].max())):
            active = np.flatnonzero(supported & (span[:, 0] >= dr) & (span[:, 1] >= dc))
            desired = _node_keys(lower[active] + [dr, dc])
            where = native_keys.searchsorted(desired)
            found = native_keys[np.minimum(where, len(native_keys) - 1)] == desired
            supported[active] &= found

    cells[rows[supported], cols[supported]] = True
    return cells
