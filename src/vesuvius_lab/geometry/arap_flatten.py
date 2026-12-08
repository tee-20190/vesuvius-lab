"""As-rigid-as-possible (ARAP) isometric flattening of ``Tifxyz`` surface meshes.

Pure NumPy/SciPy (zero torch imports) and directly interoperable with
:class:`vesuvius_lab.tifxyz.Tifxyz` (``xyz`` shaped ``(3, H, W)`` in ``(x, y, z)``
voxels and ``valid`` shaped ``(H, W)``).

Algorithm (Sorkine & Alexa 2007; Liu et al. 2008):
1. Triangulate every full valid quad (:func:`grid_mesh`), splitting corner-only
   touching components so parts without a shared edge share no vertex.
2. Construct isometric 2D reference triangles, areas and corner cotangents
   (:func:`reference_triangles`).
3. Start from grid UV (:func:`grid_uv`) or least-squares conformal map
   (:func:`lscm_uv`).
4. Iterate closed-form proper-rotation 2x2 SVD (:func:`rotations_and_singular_values`)
   with one cached SuperLU cotangent Laplacian factorisation (:func:`cotangent_laplacian`)
   and exact quadratic flip-free line search (:func:`max_flip_free_step`).
5. Rigidly align components back to the input orientation and rasterise onto a
   regular isometric :class:`vesuvius_lab.tifxyz.Tifxyz` grid (:func:`flatten_tifxyz`).
"""

from __future__ import annotations

import itertools
import math
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu

from vesuvius_lab.tifxyz import INVALID_COORDINATE, Tifxyz

__all__ = [
    "ArapOptions",
    "FlattenResult",
    "GridMesh",
    "GridResample",
    "MeshFlattening",
    "align_components_rigid",
    "cotangent_laplacian",
    "cut_unsupported_quads",
    "flatten_mesh",
    "flatten_tifxyz",
    "grid_mesh",
    "grid_uv",
    "jacobian_singular_values",
    "lattice_frame",
    "lscm_uv",
    "max_flip_free_step",
    "rasterize_triangles",
    "reference_triangles",
    "resample_flattening",
    "resolve_pairs",
    "rigid_fit_2d",
    "rotations_and_singular_values",
    "separate_components",
    "signed_uv_areas",
    "stretch_from_singular_values",
    "stretch_statistics",
    "supported_quads",
    "weighted_quantiles",
]

_PERCENTILES = (50.0, 95.0, 99.0)
#: A triangle is degenerate when ``2 * area <= _DEGENERATE * longest_edge ** 2``.
_DEGENERATE = 1e-4
_ROW_BLOCK = 2_000_000


# --------------------------------------------------------------------------
# Mesh construction
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class GridMesh:
    """Triangle mesh built from the full valid quads of a ``Tifxyz`` grid."""

    vertices: np.ndarray
    faces: np.ndarray
    grid_shape: tuple[int, int]
    vertex_node: np.ndarray
    face_quad: np.ndarray
    quad_valid: np.ndarray
    degenerate_quads: int = 0

    @property
    def n_vertices(self) -> int:
        return int(self.vertices.shape[0])

    @property
    def n_faces(self) -> int:
        return int(self.faces.shape[0])

    @property
    def vertex_rc(self) -> np.ndarray:
        """Grid ``(row, col)`` of every vertex, as floats."""
        cols = self.grid_shape[1]
        return np.stack([self.vertex_node // cols, self.vertex_node % cols], axis=1).astype(
            np.float64
        )


def _shared_edge_components(faces: np.ndarray, n_vertices: int) -> np.ndarray:
    """Label faces by the component they reach through shared edges (not bare vertices)."""
    m = faces.shape[0]
    if m == 0:
        return np.zeros(0, dtype=np.int64)
    a = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2]])
    b = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0]])
    key = np.minimum(a, b) * n_vertices + np.maximum(a, b)
    owner = np.tile(np.arange(m), 3)
    order = np.argsort(key, kind="stable")
    key, owner = key[order], owner[order]
    same = key[1:] == key[:-1]
    links = (owner[:-1][same], owner[1:][same])
    graph = sparse.coo_matrix((np.ones(links[0].size), links), shape=(m, m))
    return connected_components(graph, directed=False)[1]


def grid_mesh(surface: Tifxyz, *, diagonal: str = "main") -> GridMesh:
    """Triangulate every quad of ``surface`` (:class:`Tifxyz`) with four valid finite corners.

    ``diagonal="main"`` splits each quad along ``(r, c) - (r + 1, c + 1)``;
    ``"shortest"`` chooses the shorter 3D diagonal. Degenerate quads are omitted
    and counted.
    """
    if diagonal not in ("main", "shortest"):
        raise ValueError("diagonal must be 'main' or 'shortest'")
    xyz = np.asarray(surface.xyz, dtype=np.float64)
    if xyz.ndim != 3 or xyz.shape[0] != 3:
        raise ValueError(f"Tifxyz.xyz must have shape (3, H, W), got {xyz.shape}")
    points = np.moveaxis(xyz, 0, -1)  # (H, W, 3)
    valid = np.asarray(surface.valid, dtype=bool) & np.isfinite(points).all(axis=-1)
    rows, cols = valid.shape
    if rows < 2 or cols < 2:
        raise ValueError("a mesh needs a grid of at least 2 x 2 vertices")

    quad = valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1] & valid[1:, 1:]
    rr, cc = np.nonzero(quad)
    flat = points.reshape(-1, 3)
    i00 = rr * cols + cc
    i01, i10, i11 = i00 + 1, i00 + cols, i00 + cols + 1
    if diagonal == "main":
        main = np.ones(i00.shape, dtype=bool)
    else:
        d_main = np.linalg.norm(flat[i00] - flat[i11], axis=1)
        d_anti = np.linalg.norm(flat[i01] - flat[i10], axis=1)
        main = d_main <= d_anti
    first = np.where(main[:, None], np.stack([i00, i01, i11], 1), np.stack([i00, i01, i10], 1))
    second = np.where(main[:, None], np.stack([i00, i11, i10], 1), np.stack([i01, i11, i10], 1))

    def degenerate(tri: np.ndarray) -> np.ndarray:
        p0, p1, p2 = flat[tri[:, 0]], flat[tri[:, 1]], flat[tri[:, 2]]
        two_area = np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
        longest = np.maximum(
            np.maximum(((p1 - p0) ** 2).sum(1), ((p2 - p0) ** 2).sum(1)),
            ((p2 - p1) ** 2).sum(1),
        )
        return ~(two_area > _DEGENERATE * longest)

    bad = degenerate(first) | degenerate(second)
    keep = ~bad
    quad_valid = np.zeros((rows - 1, cols - 1), dtype=bool)
    quad_valid[rr[keep], cc[keep]] = True
    faces_nodes = np.empty((2 * int(keep.sum()), 3), dtype=np.int64)
    faces_nodes[0::2] = first[keep]
    faces_nodes[1::2] = second[keep]
    face_quad = np.repeat(rr[keep] * (cols - 1) + cc[keep], 2)

    part = _shared_edge_components(faces_nodes, rows * cols)
    count = int(part.max()) + 1 if part.size else 1
    key = faces_nodes.ravel() * count + np.repeat(part, 3)
    unique_key, faces = np.unique(key, return_inverse=True)
    vertex_node = unique_key // count
    return GridMesh(
        vertices=flat[vertex_node],
        faces=faces.reshape(-1, 3).astype(np.int64),
        grid_shape=(int(rows), int(cols)),
        vertex_node=vertex_node.astype(np.int64),
        face_quad=face_quad.astype(np.int64),
        quad_valid=quad_valid,
        degenerate_quads=int(bad.sum()),
    )


def grid_uv(mesh: GridMesh, step: tuple[float, float] | float) -> np.ndarray:
    """Grid's own flattened coordinates ``(col * step_u, row * step_v)`` of every vertex."""
    step_u, step_v = (float(step), float(step)) if np.isscalar(step) else map(float, step)
    rc = mesh.vertex_rc
    return np.stack([rc[:, 1] * step_u, rc[:, 0] * step_v], axis=1)


def reference_triangles(
    vertices: np.ndarray, faces: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Isometric 2D copies of 3D triangles ``(m, 3, 2)``, areas ``(m,)``, and cotangents ``(m, 3)``."""
    p0, p1, p2 = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    e1, e2 = p1 - p0, p2 - p0
    l1 = np.linalg.norm(e1, axis=1)
    two_area = np.linalg.norm(np.cross(e1, e2), axis=1)
    if not (np.isfinite(two_area).all() and (two_area > 0).all() and (l1 > 0).all()):
        raise ValueError("the mesh has a degenerate triangle; build it with grid_mesh")
    x = np.zeros((faces.shape[0], 3, 2))
    x[:, 1, 0] = l1
    x[:, 2, 0] = (e1 * e2).sum(axis=1) / l1
    x[:, 2, 1] = two_area / l1
    cot = (
        np.stack(
            [
                (e1 * e2).sum(axis=1),
                ((p0 - p1) * (p2 - p1)).sum(axis=1),
                ((p0 - p2) * (p1 - p2)).sum(axis=1),
            ],
            axis=1,
        )
        / two_area[:, None]
    )
    return x, 0.5 * two_area, cot


def _half_edges(faces: np.ndarray, cot: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per face and corner ``k``: opposite edge ``(k + 1, k + 2)`` and half-cotangent weight."""
    return faces[:, [1, 2, 0]], faces[:, [2, 0, 1]], 0.5 * cot


def cotangent_laplacian(faces: np.ndarray, cot: np.ndarray, n_vertices: int) -> sparse.csc_matrix:
    """Symmetric positive semi-definite cotangent Laplacian ``L`` with ``u' L u = sum A |grad u|^2``."""
    i, j, w = _half_edges(faces, cot)
    i, j, w = i.ravel(), j.ravel(), w.ravel()
    data = np.concatenate([w, w, -w, -w])
    row = np.concatenate([i, j, i, j])
    col = np.concatenate([i, j, j, i])
    return sparse.coo_matrix((data, (row, col)), shape=(n_vertices, n_vertices)).tocsc()


# --------------------------------------------------------------------------
# Closed-form 2x2 proper-rotation SVD & stretch metrics
# --------------------------------------------------------------------------


def rotations_and_singular_values(
    s11: np.ndarray, s12: np.ndarray, s21: np.ndarray, s22: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Closest proper rotation ``(cos, sin)`` (``det = +1``) and signed singular values ``g1 >= g2``."""
    e = 0.5 * (s11 + s22)
    f = 0.5 * (s11 - s22)
    g = 0.5 * (s21 + s12)
    h = 0.5 * (s21 - s12)
    q = np.hypot(e, h)
    r = np.hypot(f, g)
    ok = q > 0
    cos = np.where(ok, np.divide(e, q, out=np.ones_like(q), where=ok), 1.0)
    sin = np.where(ok, np.divide(h, q, out=np.zeros_like(q), where=ok), 0.0)
    return cos, sin, q + r, q - r


def _covariances(
    uv: np.ndarray, edge_i: np.ndarray, edge_j: np.ndarray, w: np.ndarray, dx: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    du = uv[edge_i] - uv[edge_j]
    wx = w * dx[..., 0]
    wy = w * dx[..., 1]
    return (
        (du[..., 0] * wx).sum(axis=1),
        (du[..., 0] * wy).sum(axis=1),
        (du[..., 1] * wx).sum(axis=1),
        (du[..., 1] * wy).sum(axis=1),
    )


def jacobian_singular_values(
    vertices: np.ndarray, faces: np.ndarray, uv: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Signed singular values ``g1 >= g2`` of the reference-to-UV Jacobian, and face areas."""
    x, area, cot = reference_triangles(vertices, faces)
    edge_i, edge_j, w = _half_edges(faces, cot)
    dx = x[:, [1, 2, 0]] - x[:, [2, 0, 1]]
    _, _, g1, g2 = rotations_and_singular_values(*_covariances(uv, edge_i, edge_j, w, dx))
    return g1 / area, g2 / area, area


def stretch_from_singular_values(g1: np.ndarray, g2: np.ndarray) -> np.ndarray:
    """``max(|1 / g2 - 1|, |1 / g1 - 1|)``; ``inf`` for inverted or collapsed triangles."""
    g1 = np.asarray(g1, dtype=np.float64)
    g2 = np.asarray(g2, dtype=np.float64)
    stretch = np.full(g1.shape, np.inf)
    ok = g2 > 0
    stretch[ok] = np.maximum(np.abs(1.0 / g2[ok] - 1.0), np.abs(1.0 / g1[ok] - 1.0))
    return stretch


def weighted_quantiles(
    values: np.ndarray, weights: np.ndarray, percentiles: tuple[float, ...] = _PERCENTILES
) -> dict[str, float | None]:
    """Area-weighted percentiles by inverted weighted CDF, plus mean and max."""
    values = np.asarray(values, dtype=np.float64).ravel()
    weights = np.asarray(weights, dtype=np.float64).ravel()
    keep = ~np.isnan(values) & np.isfinite(weights) & (weights > 0)
    values, weights = values[keep], weights[keep]
    out: dict[str, float | None] = {f"p{q:g}": None for q in percentiles}
    out.update({"mean": None, "max": None})
    if values.size == 0:
        return out
    order = np.argsort(values, kind="stable")
    values, weights = values[order], weights[order]
    cumulative = np.cumsum(weights)
    total = cumulative[-1]

    def finite(value: float) -> float | None:
        return float(value) if math.isfinite(value) else None

    for q in percentiles:
        index = int(np.searchsorted(cumulative, q / 100.0 * total, side="left"))
        out[f"p{q:g}"] = finite(values[min(index, values.size - 1)])
    out["max"] = finite(values[-1])
    if np.isfinite(values).all():
        out["mean"] = float(np.sum(values * weights) / total)
    return out


def stretch_statistics(g1: np.ndarray, g2: np.ndarray, area: np.ndarray) -> dict[str, Any]:
    """Area-weighted stretch percentiles, foldover count, and ARAP energy of a flattening."""
    stretch = stretch_from_singular_values(g1, g2)
    stats: dict[str, Any] = weighted_quantiles(stretch, area)
    total = float(area.sum())
    stats.update(
        {
            "faces": int(area.size),
            "area_vx2": total,
            "foldover_faces": int((g2 <= 0).sum()),
            "min_sigma": float(g2.min()) if g2.size else None,
            "max_sigma": float(g1.max()) if g1.size else None,
            "arap_energy_vx2": float(np.sum(area * ((g1 - 1.0) ** 2 + (g2 - 1.0) ** 2))),
            "share_above_5pct": float(area[stretch > 0.05].sum() / total) if total else None,
        }
    )
    return stats


def signed_uv_areas(uv: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Signed area of every UV triangle; negative indicates a foldover."""
    a = uv[faces[:, 1]] - uv[faces[:, 0]]
    b = uv[faces[:, 2]] - uv[faces[:, 0]]
    return 0.5 * (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])


def _first_inversion(c0: np.ndarray, c1: np.ndarray, c2: np.ndarray) -> float:
    """Smallest positive root of ``c0 + c1 t + c2 t^2`` with ``c0 > 0``, capped at 1."""
    disc = c1 * c1 - 4.0 * c2 * c0
    den = -c1 + np.sqrt(np.maximum(disc, 0.0))
    reach = (c0 > 0) & (disc >= 0) & (den > 0)
    if not reach.any():
        return 1.0
    return float(min(1.0, (2.0 * c0[reach] / den[reach]).min()))


def max_flip_free_step(uv: np.ndarray, step: np.ndarray, faces: np.ndarray) -> float:
    """Largest ``t`` in ``(0, 1]`` for which ``uv + t * step`` inverts no upright triangle."""
    a = uv[faces[:, 1]] - uv[faces[:, 0]]
    b = uv[faces[:, 2]] - uv[faces[:, 0]]
    da = step[faces[:, 1]] - step[faces[:, 0]]
    db = step[faces[:, 2]] - step[faces[:, 0]]
    c0 = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    c1 = a[:, 0] * db[:, 1] - a[:, 1] * db[:, 0] + da[:, 0] * b[:, 1] - da[:, 1] * b[:, 0]
    c2 = da[:, 0] * db[:, 1] - da[:, 1] * db[:, 0]
    return _first_inversion(c0, c1, c2)


# --------------------------------------------------------------------------
# Least-squares conformal map (LSCM) initialiser
# --------------------------------------------------------------------------


def _factorize(matrix: sparse.spmatrix) -> Any:
    """SuperLU factorisation of an SPD matrix, with a single tiny diagonal shift fallback."""
    matrix = matrix.tocsc()
    options = {"SymmetricMode": True}
    try:
        return splu(matrix, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=options)
    except RuntimeError:
        shift = 1e-10 * float(matrix.diagonal().mean())
        shifted = (matrix + shift * sparse.identity(matrix.shape[0], format="csc")).tocsc()
        return splu(shifted, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=options)


def _vertex_components(
    faces: np.ndarray, n: int, ties: sparse.spmatrix | None = None
) -> np.ndarray:
    row = np.concatenate([faces[:, 0], faces[:, 1]])
    col = np.concatenate([faces[:, 1], faces[:, 2]])
    graph = sparse.coo_matrix((np.ones(row.size), (row, col)), shape=(n, n))
    if ties is not None and ties.shape[0]:
        coupling = abs(ties).T @ abs(ties)
        graph = graph + coupling
    return connected_components(graph, directed=False)[1]


def lscm_uv(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Least-squares conformal map of a triangle mesh, scaled to its 3D area per component."""
    vertices = np.asarray(vertices, dtype=np.float64)
    n = vertices.shape[0]
    x, area, _ = reference_triangles(vertices, faces)
    opposite = x[:, [2, 0, 1]] - x[:, [1, 2, 0]]
    gx = -opposite[..., 1] / (2.0 * area[:, None])
    gy = opposite[..., 0] / (2.0 * area[:, None])
    weight = np.sqrt(area)[:, None]
    m = faces.shape[0]
    face_row = np.repeat(np.arange(m), 3)
    cols_u, cols_v = faces.ravel(), faces.ravel() + n
    data = np.concatenate(
        [
            (weight * gx).ravel(),
            (-weight * gy).ravel(),
            (weight * gy).ravel(),
            (weight * gx).ravel(),
        ]
    )
    rows_idx = np.concatenate([face_row, face_row, face_row + m, face_row + m])
    cols_idx = np.concatenate([cols_u, cols_v, cols_u, cols_v])
    system = sparse.coo_matrix((data, (rows_idx, cols_idx)), shape=(2 * m, 2 * n)).tocsc()

    labels = _vertex_components(faces, n)
    pinned = np.zeros(2 * n, dtype=bool)
    values = np.zeros(2 * n)
    count = int(labels.max()) + 1 if n else 0
    for label in range(count):
        members = np.flatnonzero(labels == label)
        first = members[0]
        d = ((vertices[members] - vertices[first]) ** 2).sum(axis=1)
        a = members[int(np.argmax(d))]
        d = ((vertices[members] - vertices[a]) ** 2).sum(axis=1)
        b = members[int(np.argmax(d))]
        if a == b:
            raise ValueError("a mesh component has no two distinct vertices")
        pinned[[a, a + n, b, b + n]] = True
        values[b] = float(np.linalg.norm(vertices[b] - vertices[a]))

    free = ~pinned
    lhs = system[:, free]
    rhs = -(system[:, pinned] @ values[pinned])
    normal = (lhs.T @ lhs).tocsc()
    values[free] = _factorize(normal).solve(lhs.T @ rhs)
    uv = np.stack([values[:n], values[n:]], axis=1)

    signed = signed_uv_areas(uv, faces)
    face_label = labels[faces[:, 0]]
    uv_area = np.bincount(face_label, weights=signed, minlength=count)
    true_area = np.bincount(face_label, weights=area, minlength=count)
    if (uv_area <= 0).any():
        raise ValueError("the conformal map of a component has no positive area")
    return uv * np.sqrt(true_area / uv_area)[labels][:, None]


# --------------------------------------------------------------------------
# Local/global ARAP solver
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ArapOptions:
    """Controls for local/global ARAP iteration with exact flip-free line search."""

    max_iterations: int = 100
    displacement_tolerance_vx: float = 0.02
    energy_tolerance: float = 1e-6
    flip_guard: bool = True
    flip_guard_fraction: float = 0.9
    min_step: float = 1e-4
    stall_iterations: int = 5

    def __post_init__(self) -> None:
        if self.max_iterations < 0:
            raise ValueError("max_iterations must not be negative")
        if not 0 < self.flip_guard_fraction < 1:
            raise ValueError("flip_guard_fraction must lie in (0, 1)")

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_iterations": self.max_iterations,
            "displacement_tolerance_vx": self.displacement_tolerance_vx,
            "energy_tolerance": self.energy_tolerance,
            "flip_guard": self.flip_guard,
            "flip_guard_fraction": self.flip_guard_fraction,
        }


@dataclass
class MeshFlattening:
    """Result of :func:`flatten_mesh`."""

    uv: np.ndarray
    uv_initial: np.ndarray
    components: np.ndarray
    before: dict[str, Any]
    after: dict[str, Any]
    iterations: int
    status: str
    energy_trace: list[float]
    shortened_steps: int
    timings_s: dict[str, float]
    tie_rms_vx: float | None = None
    sigma: tuple[np.ndarray, np.ndarray] | None = None
    area: np.ndarray | None = None

    @property
    def converged(self) -> bool:
        return self.status == "converged"

    def report(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "iterations": self.iterations,
            "components": int(self.components.max()) + 1 if self.components.size else 0,
            "vertices": int(self.uv.shape[0]),
            "shortened_steps": self.shortened_steps,
            "before": self.before,
            "after": self.after,
            "energy_first_vx2": self.energy_trace[0] if self.energy_trace else None,
            "energy_last_vx2": self.energy_trace[-1] if self.energy_trace else None,
            "energy_monotone": all(
                later <= earlier * (1 + 1e-9) + 1e-9
                for earlier, later in itertools.pairwise(self.energy_trace)
            ),
            "tie_rms_vx": self.tie_rms_vx,
            "timings_s": self.timings_s,
        }


def _pins(labels: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Pin one vertex per component: nearest to its UV centroid."""
    count = int(labels.max()) + 1
    sums = np.stack([np.bincount(labels, weights=uv[:, k], minlength=count) for k in (0, 1)], 1)
    centroid = sums / np.bincount(labels, minlength=count)[:, None]
    distance = ((uv - centroid[labels]) ** 2).sum(axis=1)
    order = np.lexsort((np.arange(labels.size), distance, labels))
    first = np.concatenate([[True], labels[order][1:] != labels[order][:-1]])
    return np.sort(order[first])


def flatten_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    uv_initial: np.ndarray | None = None,
    *,
    ties: sparse.spmatrix | None = None,
    tie_weights: np.ndarray | float = 1.0,
    options: ArapOptions | None = None,
) -> MeshFlattening:
    """ARAP flattening of a triangle mesh with closed-form SVD, SuperLU, and flip-free guard."""
    options = options or ArapOptions()
    started = time.perf_counter()
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    n = vertices.shape[0]
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.shape[0] == 0:
        raise ValueError("faces must be a non-empty (m, 3) array")
    m = faces.shape[0]

    x, area, cot = reference_triangles(vertices, faces)
    edge_i, edge_j, w = _half_edges(faces, cot)
    dx = x[:, [1, 2, 0]] - x[:, [2, 0, 1]]

    face_row = np.repeat(np.arange(m), 3)
    rows_idx = np.concatenate([face_row, face_row])
    cols_idx = np.concatenate([edge_i.ravel(), edge_j.ravel()])
    operators = []
    for axis in (0, 1):
        values = (w * dx[..., axis]).ravel()
        operators.append(
            sparse.coo_matrix(
                (np.concatenate([values, -values]), (rows_idx, cols_idx)), shape=(m, n)
            ).tocsr()
        )
    op_x, op_y = operators
    op_xt, op_yt = op_x.T.tocsr(), op_y.T.tocsr()

    def covariances(current: np.ndarray) -> tuple[np.ndarray, ...]:
        return (
            op_x @ current[:, 0],
            op_y @ current[:, 0],
            op_x @ current[:, 1],
            op_y @ current[:, 1],
        )

    uv = lscm_uv(vertices, faces) if uv_initial is None else np.array(uv_initial, dtype=np.float64)
    if uv.shape != (n, 2) or not np.isfinite(uv).all():
        raise ValueError("uv_initial must be a finite (n, 2) array")
    uv_first = uv.copy()

    tie_matrix = None
    weights = None
    if ties is not None and ties.shape[0]:
        tie_matrix = sparse.csr_matrix(ties)
        if tie_matrix.shape[1] != n:
            raise ValueError("ties must have one column per vertex")
        weights = np.broadcast_to(np.asarray(tie_weights, dtype=np.float64), (tie_matrix.shape[0],))
        if (weights < 0).any():
            raise ValueError("tie weights must not be negative")
    labels = _vertex_components(faces, n, tie_matrix)

    def tie_energy(current: np.ndarray) -> float:
        if tie_matrix is None or weights is None:
            return 0.0
        residual = tie_matrix @ current
        return float(np.sum(weights[:, None] * residual * residual))

    def objective(first: np.ndarray, second: np.ndarray, current: np.ndarray) -> float:
        arap = float(np.sum(area * ((first - 1.0) ** 2 + (second - 1.0) ** 2)))
        return arap + tie_energy(current)

    cov = covariances(uv)
    cos, sin, s1, s2 = rotations_and_singular_values(*cov)
    g1, g2 = s1 / area, s2 / area
    before = stretch_statistics(g1, g2, area)
    energy = objective(g1, g2, uv)
    trace = [energy]
    timings = {"setup": time.perf_counter() - started}

    status = "max_iterations"
    iterations = 0
    shortened = 0
    if options.max_iterations > 0:
        tick = time.perf_counter()
        system = cotangent_laplacian(faces, cot, n)
        if tie_matrix is not None and weights is not None:
            system = system + (tie_matrix.T @ sparse.diags(weights) @ tie_matrix).tocsc()
        pins = _pins(labels, uv)
        free = np.ones(n, dtype=bool)
        free[pins] = False
        free_index = np.flatnonzero(free)
        reduced = system[:, free_index].tocsr()[free_index].tocsc()
        coupling = system[:, pins].tocsr()[free_index]
        factor = _factorize(reduced)
        timings["factorization"] = time.perf_counter() - tick

        tick = time.perf_counter()
        stalled = 0
        for iteration in range(1, options.max_iterations + 1):
            rhs = np.stack([op_xt @ cos - op_yt @ sin, op_xt @ sin + op_yt @ cos], axis=1)
            target = uv.copy()
            target[free_index] = factor.solve(rhs[free_index] - coupling @ uv[pins])
            move = target - uv
            cov_target = covariances(target)
            t = 1.0
            if options.flip_guard:
                d11, d12, d21, d22 = (
                    later - now for now, later in zip(cov, cov_target, strict=True)
                )
                limit = _first_inversion(
                    cov[0] * cov[3] - cov[1] * cov[2],
                    cov[0] * d22 + d11 * cov[3] - cov[1] * d21 - d12 * cov[2],
                    d11 * d22 - d12 * d21,
                )
                if limit < 1.0:
                    t = options.flip_guard_fraction * limit
                    shortened += 1
            if t == 1.0:
                uv, cov = target, cov_target
            else:
                uv = uv + t * move
                cov = tuple(
                    now + t * (later - now) for now, later in zip(cov, cov_target, strict=True)
                )
            iterations = iteration
            cos, sin, s1, s2 = rotations_and_singular_values(*cov)
            g1, g2 = s1 / area, s2 / area
            new_energy = objective(g1, g2, uv)
            trace.append(new_energy)
            largest = float(np.sqrt((move * move).sum(axis=1).max())) * t
            relative = (energy - new_energy) / max(energy, 1e-300)
            energy = new_energy
            stalled = stalled + 1 if t < options.min_step else 0
            if stalled >= options.stall_iterations:
                status = "stalled_at_flip_guard"
                break
            if t == 1.0 and (
                largest < options.displacement_tolerance_vx or relative < options.energy_tolerance
            ):
                status = "converged"
                break
        timings["iterations"] = time.perf_counter() - tick
    else:
        status = "not_iterated"

    after = stretch_statistics(g1, g2, area)
    tie_rms = None
    if tie_matrix is not None:
        residual = tie_matrix @ uv
        tie_rms = float(np.sqrt((residual * residual).sum(axis=1).mean()))
    timings["total"] = time.perf_counter() - started
    return MeshFlattening(
        uv=uv,
        uv_initial=uv_first,
        components=labels,
        before=before,
        after=after,
        iterations=iterations,
        status=status,
        energy_trace=trace,
        shortened_steps=shortened,
        timings_s={k: round(v, 3) for k, v in timings.items()},
        tie_rms_vx=tie_rms,
        sigma=(g1, g2),
        area=area,
    )


# --------------------------------------------------------------------------
# Rigid layout & resampling back to Tifxyz
# --------------------------------------------------------------------------


def rigid_fit_2d(
    source: np.ndarray, target: np.ndarray, weights: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, float]:
    """Proper 2D rigid motion ``(R, t, rms)`` minimising ``sum w |R source + t - target|^2``."""
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    w = np.ones(source.shape[0]) if weights is None else np.asarray(weights, dtype=np.float64)
    total = w.sum()
    if source.shape[0] == 0 or total <= 0:
        raise ValueError("a rigid fit needs at least one weighted point")
    cs = (source * w[:, None]).sum(axis=0) / total
    ct = (target * w[:, None]).sum(axis=0) / total
    a, b = source - cs, target - ct
    cos_part = float(np.sum(w * (a[:, 0] * b[:, 0] + a[:, 1] * b[:, 1])))
    sin_part = float(np.sum(w * (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])))
    norm = math.hypot(cos_part, sin_part)
    c, s = (1.0, 0.0) if norm == 0 else (cos_part / norm, sin_part / norm)
    rotation = np.array([[c, -s], [s, c]])
    translation = ct - rotation @ cs
    residual = a @ rotation.T - b
    rms = math.sqrt(float(np.sum(w * (residual * residual).sum(axis=1)) / total))
    return rotation, translation, rms


def align_components_rigid(
    uv: np.ndarray,
    target: np.ndarray,
    labels: np.ndarray,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Move each component of ``uv`` rigidly onto ``target`` (least squares, no scaling)."""
    out = np.empty_like(uv)
    w = np.ones(uv.shape[0]) if weights is None else weights
    for label in range(int(labels.max()) + 1 if labels.size else 0):
        members = labels == label
        rotation, translation, _ = rigid_fit_2d(uv[members], target[members], w[members])
        out[members] = uv[members] @ rotation.T + translation
    return out


def rasterize_triangles(
    triangles: np.ndarray,
    shape: tuple[int, int],
    *,
    max_pairs: int = 4_000_000,
    eps: float = 1e-9,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(flat_node, face, barycentric)`` for every grid node inside a 2D triangle."""
    rows, cols = int(shape[0]), int(shape[1])
    tri = np.asarray(triangles, dtype=np.float64)
    a = tri[:, 0]
    e1 = tri[:, 1] - a
    e2 = tri[:, 2] - a
    den = e1[:, 0] * e2[:, 1] - e2[:, 0] * e1[:, 1]
    degenerate = ~(np.abs(den) > 1e-12)
    lo = tri.min(axis=1)
    hi = tri.max(axis=1)
    finite = np.isfinite(lo).all(axis=1) & np.isfinite(hi).all(axis=1)
    lo = np.where(finite[:, None], lo, 0.0)
    hi = np.where(finite[:, None], hi, -1.0)
    inside_grid = (hi[:, 0] >= -eps) & (lo[:, 0] <= cols - 1 + eps)
    inside_grid &= (hi[:, 1] >= -eps) & (lo[:, 1] <= rows - 1 + eps)
    c0 = np.clip(np.ceil(lo[:, 0] - eps), 0, cols - 1).astype(np.int64)
    c1 = np.clip(np.floor(hi[:, 0] + eps), 0, cols - 1).astype(np.int64)
    r0 = np.clip(np.ceil(lo[:, 1] - eps), 0, rows - 1).astype(np.int64)
    r1 = np.clip(np.floor(hi[:, 1] + eps), 0, rows - 1).astype(np.int64)
    span_c = c1 - c0 + 1
    span_r = r1 - r0 + 1
    usable = (span_c > 0) & (span_r > 0) & ~degenerate & inside_grid & finite
    counts = np.where(usable, span_c * span_r, 0)

    node_parts: list[np.ndarray] = []
    face_parts: list[np.ndarray] = []
    bary_parts: list[np.ndarray] = []
    candidates = np.flatnonzero(counts)
    start = 0
    while start < candidates.size:
        cumulative = np.cumsum(counts[candidates[start:]])
        stop = start + max(1, int(np.searchsorted(cumulative, max_pairs, side="right")))
        faces = candidates[start:stop]
        start = stop
        n = counts[faces]
        face = np.repeat(faces, n)
        offset = np.arange(int(n.sum())) - np.repeat(np.cumsum(n) - n, n)
        width = span_c[face]
        rr = r0[face] + offset // width
        cc = c0[face] + offset % width
        dx = cc - a[face, 0]
        dy = rr - a[face, 1]
        l1 = (dx * e2[face, 1] - e2[face, 0] * dy) / den[face]
        l2 = (e1[face, 0] * dy - dx * e1[face, 1]) / den[face]
        l0 = 1.0 - l1 - l2
        keep = np.minimum(np.minimum(l0, l1), l2) >= -eps
        if not keep.any():
            continue
        node_parts.append(rr[keep] * cols + cc[keep])
        face_parts.append(face[keep])
        bary_parts.append(np.stack([l0[keep], l1[keep], l2[keep]], axis=1))
    if not node_parts:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty, np.zeros((0, 3))
    return np.concatenate(node_parts), np.concatenate(face_parts), np.concatenate(bary_parts)


def resolve_pairs(
    node: np.ndarray, face: np.ndarray, bary: np.ndarray, *, score: np.ndarray | None = None
) -> np.ndarray:
    """Pick one deterministic winning triangle per rasterised grid node."""
    key = bary.min(axis=1) if score is None else score
    order = np.lexsort((face, -key, node))
    _, first = np.unique(node[order], return_index=True)
    return order[first]


def supported_quads(
    source_rc: np.ndarray,
    covered: np.ndarray,
    source_quads: np.ndarray,
    *,
    lattice: int = 5,
    fine_lattice: int = 17,
    eps: float = 1e-6,
) -> np.ndarray:
    """Output quads whose bilinear image in source ``(row, col)`` stays on valid source quads."""
    quad = covered[:-1, :-1] & covered[:-1, 1:] & covered[1:, :-1] & covered[1:, 1:]
    out = np.zeros(quad.shape, dtype=bool)
    rr, cc = np.nonzero(quad)
    if rr.size == 0:
        return out
    corners = np.stack(
        [
            source_rc[rr, cc],
            source_rc[rr, cc + 1],
            source_rc[rr + 1, cc],
            source_rc[rr + 1, cc + 1],
        ],
        axis=1,
    )
    span = (corners.max(axis=1) - corners.min(axis=1)).max(axis=1)
    q_rows, q_cols = source_quads.shape

    def lookup(
        grid: np.ndarray, points: np.ndarray, dr: float = 0.0, dc: float = 0.0
    ) -> np.ndarray:
        r = np.floor(points[:, 0] + dr).astype(np.int64)
        c = np.floor(points[:, 1] + dc).astype(np.int64)
        inside = (r >= 0) & (r < q_rows) & (c >= 0) & (c < q_cols)
        hit = np.zeros(points.shape[0], dtype=bool)
        hit[inside] = grid[r[inside], c[inside]]
        return hit

    def on_valid(points: np.ndarray) -> np.ndarray:
        hit = lookup(source_quads, points)
        miss = np.flatnonzero(~hit)
        if miss.size:
            again = np.zeros(miss.size, dtype=bool)
            for dr in (-eps, eps):
                for dc in (-eps, eps):
                    again |= lookup(source_quads, points[miss], dr, dc)
            hit[miss] = again
        return hit

    deep = ndimage.binary_erosion(source_quads, structure=np.ones((7, 7), dtype=bool))
    result = (span <= 2.0) & lookup(deep, corners[:, 0])
    for size, select in (
        (lattice, np.flatnonzero(~result & (span <= 2.0))),
        (fine_lattice, np.flatnonzero(~result & (span > 2.0))),
    ):
        ticks = np.linspace(0.0, 1.0, size)
        block_size = max(1, _ROW_BLOCK // (size * size))
        for start_at in range(0, select.size, block_size):
            block = select[start_at : start_at + block_size]
            good = np.ones(block.size, dtype=bool)
            for fr in ticks:
                left = corners[block, 0] * (1 - fr) + corners[block, 2] * fr
                right = corners[block, 1] * (1 - fr) + corners[block, 3] * fr
                for fc in ticks:
                    good &= on_valid(left * (1 - fc) + right * fc)
            result[block] = good
    out[rr, cc] = result
    return out


def cut_unsupported_quads(valid: np.ndarray, supported: np.ndarray) -> tuple[np.ndarray, int]:
    """Remove nodes until every full quad is supported, pruning dangling nodes."""
    valid = valid.copy()
    rows, cols = valid.shape
    initial: int | None = None
    for _ in range(64):
        full = valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1] & valid[1:, 1:]
        good = full & supported
        bad = full & ~supported
        if initial is None:
            initial = int(bad.sum())
        if not bad.any():
            break
        count = np.zeros((rows, cols), dtype=np.int64)
        count[:-1, :-1] += good
        count[:-1, 1:] += good
        count[1:, :-1] += good
        count[1:, 1:] += good
        rr, cc = np.nonzero(bad)
        corners = np.stack(
            [rr * cols + cc, rr * cols + cc + 1, (rr + 1) * cols + cc, (rr + 1) * cols + cc + 1],
            axis=1,
        )
        support = count.reshape(-1)[corners]
        pick = np.lexsort((corners.ravel(), support.ravel(), np.repeat(np.arange(rr.size), 4)))
        chosen = corners.ravel()[pick[::4]]
        valid.reshape(-1)[chosen] = False
    full = valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1] & valid[1:, 1:]
    good = full & supported
    used = np.zeros((rows, cols), dtype=bool)
    used[:-1, :-1] |= good
    used[:-1, 1:] |= good
    used[1:, :-1] |= good
    used[1:, 1:] |= good
    return valid & used, int(initial or 0)


def lattice_frame(
    lowest: np.ndarray,
    highest: np.ndarray,
    step: float,
    lattice: np.ndarray | tuple[float, float] = (0.0, 0.0),
    tolerance: float = 1e-3,
) -> tuple[np.ndarray, tuple[int, int]]:
    """Origin and ``(rows, cols)`` of the lattice ``lattice + k * step`` covering a UV box."""
    lattice_arr = np.asarray(lattice, dtype=np.float64)
    origin = lattice_arr + np.ceil((np.asarray(lowest) - lattice_arr) / step - tolerance) * step
    extent = np.asarray(highest) - origin
    cols = max(math.floor(extent[0] / step + tolerance) + 1, 2)
    rows = max(math.floor(extent[1] / step + tolerance) + 1, 2)
    return origin, (rows, cols)


def separate_components(
    uv: np.ndarray,
    faces: np.ndarray,
    face_label: np.ndarray,
    face_area: np.ndarray,
    origin: np.ndarray,
    step: float,
    *,
    max_push_cells: int = 96,
) -> tuple[np.ndarray, int, int]:
    """Shift whole components by integer cells until no two touch or share a grid node."""
    count = int(face_label.max()) + 1
    shift = np.zeros((count, 2))
    if count <= 1:
        return shift[face_label], 0, 0
    size = np.ceil((uv.max(axis=0) - origin) / step).astype(np.int64) + 2
    rows, cols = int(size[1]), int(size[0])
    node, face, _ = rasterize_triangles((uv[faces] - origin) / step, (rows, cols))
    pairs = np.unique(np.stack([face_label[face], node], axis=1), axis=0)
    starts = np.searchsorted(pairs[:, 0], np.arange(count + 1))
    area = np.bincount(face_label, weights=face_area, minlength=count)
    centre = uv[faces].mean(axis=1)
    centroid = (
        np.stack(
            [
                np.bincount(face_label, weights=face_area * centre[:, k], minlength=count)
                for k in (0, 1)
            ],
            axis=1,
        )
        / np.maximum(area, 1e-300)[:, None]
    )

    pad = max_push_cells + 2
    near = np.zeros((rows + 2 * pad, cols + 2 * pad), dtype=bool)
    placed_weight, placed_sum = 0.0, np.zeros(2)
    lowest = 0
    moved = shelved = 0

    def clear(rc: np.ndarray) -> bool:
        r, c = rc[:, 0] + pad, rc[:, 1] + pad
        inside = (
            r.min() >= 1
            and c.min() >= 1
            and r.max() < near.shape[0] - 1
            and c.max() < near.shape[1] - 1
        )
        return inside and not near[r, c].any()

    for index in np.lexsort((np.arange(count), -area)):
        nodes = pairs[starts[index] : starts[index + 1], 1]
        if nodes.size == 0:
            continue
        rc = np.stack([nodes // cols, nodes % cols], axis=1)
        offset = np.zeros(2, dtype=np.int64)
        if placed_weight > 0 and not clear(rc):
            direction = centroid[index] - placed_sum / placed_weight
            norm = float(np.hypot(direction[0], direction[1]))
            direction = np.array([0.0, 1.0]) if norm == 0 else direction / norm
            for push in range(1, max_push_cells + 1):
                trial = np.rint(push * direction[::-1]).astype(np.int64)
                if clear(rc + trial):
                    offset = trial
                    moved += 1
                    break
            else:
                offset = np.array([lowest + 2 - int(rc[:, 0].min()), 0], dtype=np.int64)
                need = int((rc[:, 0] + offset[0]).max()) + pad + 2 - near.shape[0]
                if need > 0:
                    near = np.concatenate([near, np.zeros((need, near.shape[1]), dtype=bool)])
                shelved += 1
        rc = rc + offset
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                near[rc[:, 0] + pad + dr, rc[:, 1] + pad + dc] = True
        lowest = max(lowest, int(rc[:, 0].max()))
        shift[index] = offset[::-1] * step
        placed_weight += float(area[index])
        placed_sum += float(area[index]) * (centroid[index] + shift[index])
    return shift[face_label], moved, shelved


@dataclass
class GridResample:
    """A flattening rasterised back onto a regular :class:`Tifxyz` grid."""

    surface: Tifxyz
    face_index: np.ndarray
    barycentric: np.ndarray
    source_rc: np.ndarray
    origin_uv: tuple[float, float]
    step_vx: float
    covered_nodes: int
    cut_quads: int
    nodes_removed_by_cut: int
    components_moved: int = 0
    components_shelved: int = 0

    def report(self) -> dict[str, Any]:
        return {
            "grid_shape": list(self.surface.grid_shape),
            "step_vx": self.step_vx,
            "origin_uv_vx": [float(v) for v in self.origin_uv],
            "valid_nodes": int(self.surface.valid.sum()),
            "covered_nodes": self.covered_nodes,
            "unsupported_quads_cut": self.cut_quads,
            "nodes_removed_by_cut": self.nodes_removed_by_cut,
            "components_moved_apart": self.components_moved,
            "components_shelved": self.components_shelved,
        }


def resample_flattening(
    mesh: GridMesh,
    uv: np.ndarray,
    step_vx: float,
    *,
    meta: Mapping[str, Any] | None = None,
    keep_components_apart: bool = True,
    lattice_origin: tuple[float, float] = (0.0, 0.0),
    edge_tolerance: float = 1e-3,
) -> GridResample:
    """Rasterise a flattened :class:`GridMesh` onto a regular :class:`Tifxyz` of spacing ``step_vx``."""
    if not (math.isfinite(step_vx) and step_vx > 0):
        raise ValueError("step_vx must be positive")
    uv = np.asarray(uv, dtype=np.float64)
    faces = mesh.faces
    moved = shelved = 0
    tri_uv = uv[faces]
    lattice = np.asarray(lattice_origin, dtype=np.float64)
    if keep_components_apart:
        labels = _shared_edge_components(faces, mesh.n_vertices)
        _, area, _ = reference_triangles(mesh.vertices, faces)
        first, _ = lattice_frame(uv.min(axis=0), uv.max(axis=0), step_vx, lattice, edge_tolerance)
        shift, moved, shelved = separate_components(uv, faces, labels, area, first, step_vx)
        tri_uv = tri_uv + shift[:, None, :]
    flat = tri_uv.reshape(-1, 2)
    origin, (rows, cols) = lattice_frame(
        flat.min(axis=0), flat.max(axis=0), step_vx, lattice, edge_tolerance
    )
    node, face, bary = rasterize_triangles(
        (tri_uv - origin) / step_vx, (rows, cols), eps=edge_tolerance
    )
    winner = resolve_pairs(node, face, bary)
    node, face = node[winner], face[winner]
    bary = np.clip(bary[winner], 0.0, None)
    bary /= bary.sum(axis=1, keepdims=True)

    points = np.full((rows * cols, 3), INVALID_COORDINATE, dtype=np.float64)
    points[node] = np.einsum("nk,nkd->nd", bary, mesh.vertices[faces[face]])
    source_rc = np.full((rows * cols, 2), np.nan)
    source_rc[node] = np.einsum("nk,nkd->nd", bary, mesh.vertex_rc[faces[face]])
    face_index = np.full(rows * cols, -1, dtype=np.int64)
    face_index[node] = face
    barycentric = np.zeros((rows * cols, 3))
    barycentric[node] = bary
    covered = (face_index >= 0).reshape(rows, cols)

    rc_grid = source_rc.reshape(rows, cols, 2)
    supported = supported_quads(rc_grid, covered, mesh.quad_valid, eps=2.0 * edge_tolerance)
    valid, cut = cut_unsupported_quads(covered, supported)

    out_meta = {k: v for k, v in (meta or {}).items() if k != "stride"}
    out_meta["format"] = "tifxyz"
    out_meta["scale"] = [1.0 / float(step_vx), 1.0 / float(step_vx)]
    pts_hw3 = np.where(valid[..., None], points.reshape(rows, cols, 3), INVALID_COORDINATE).astype(
        np.float32
    )
    xyz_3hw = np.ascontiguousarray(np.moveaxis(pts_hw3, -1, 0), dtype=np.float32)
    surface = Tifxyz(xyz=xyz_3hw, valid=valid, stride=float(step_vx), meta=out_meta)
    return GridResample(
        surface=surface,
        face_index=np.where(valid, face_index.reshape(rows, cols), -1),
        barycentric=barycentric.reshape(rows, cols, 3),
        source_rc=rc_grid,
        origin_uv=(float(origin[0]), float(origin[1])),
        step_vx=float(step_vx),
        covered_nodes=int(covered.sum()),
        cut_quads=cut,
        nodes_removed_by_cut=int(covered.sum() - valid.sum()),
        components_moved=moved,
        components_shelved=shelved,
    )


def _surface_step(surface: Tifxyz) -> tuple[float, float]:
    """Read nominal ``(step_u, step_v)`` from ``surface.meta['scale']`` or ``surface.stride``."""
    raw = surface.meta.get("scale") if isinstance(surface.meta, Mapping) else None
    if isinstance(raw, (list, tuple)) and len(raw) == 2:
        try:
            sx, sy = float(raw[0]), float(raw[1])
            if math.isfinite(sx) and math.isfinite(sy) and sx > 0 and sy > 0:
                return 1.0 / sx, 1.0 / sy
        except (TypeError, ValueError):
            pass
    stride = float(surface.stride)
    if not (math.isfinite(stride) and stride > 0):
        raise ValueError(f"surface has no usable stride or meta.scale (stride={surface.stride!r})")
    return stride, stride


@dataclass
class FlattenResult:
    """Flattened :class:`Tifxyz`, per-vertex UV, solver trace, and stretch report."""

    surface: Tifxyz
    mesh: GridMesh
    uv: np.ndarray
    flattening: MeshFlattening
    resample: GridResample
    report: dict[str, Any] = field(default_factory=dict)


def flatten_tifxyz(
    surface: Tifxyz,
    *,
    step_vx: float | None = None,
    initial: str = "grid",
    options: ArapOptions | None = None,
    diagonal: str = "main",
) -> FlattenResult:
    """Flatten a :class:`vesuvius_lab.tifxyz.Tifxyz` with ARAP and resample to an isometric grid."""
    if initial not in ("grid", "lscm"):
        raise ValueError("initial must be 'grid' or 'lscm'")
    started = time.perf_counter()
    step = _surface_step(surface)
    out_step = float(math.sqrt(step[0] * step[1])) if step_vx is None else float(step_vx)
    mesh = grid_mesh(surface, diagonal=diagonal)
    if mesh.n_faces == 0:
        raise ValueError("the surface has no quad with four valid corners")
    own = grid_uv(mesh, step)
    start_uv = own if initial == "grid" else None

    tick = time.perf_counter()
    flattening = flatten_mesh(mesh.vertices, mesh.faces, start_uv, options=options)
    solve_s = time.perf_counter() - tick

    g1_own, g2_own, area = jacobian_singular_values(mesh.vertices, mesh.faces, own)
    labels = _shared_edge_components(mesh.faces, mesh.n_vertices)
    vertex_label = np.zeros(mesh.n_vertices, dtype=np.int64)
    vertex_label[mesh.faces.ravel()] = np.repeat(labels, 3)
    vertex_area = np.bincount(
        mesh.faces.ravel(), weights=np.repeat(area / 3.0, 3), minlength=mesh.n_vertices
    )
    uv = align_components_rigid(flattening.uv, own, vertex_label, vertex_area)

    tick = time.perf_counter()
    meta = {k: v for k, v in surface.meta.items() if k not in ("bbox", "uuid", "scale", "stride")}
    meta["arap_flatten"] = {
        "initial": initial,
        "iterations": flattening.iterations,
        "status": flattening.status,
        "source_step_vx": [float(step[0]), float(step[1])],
    }
    resample = resample_flattening(mesh, uv, out_step, meta=meta)
    resample_s = time.perf_counter() - tick

    report = {
        "initial": initial,
        "diagonal": diagonal,
        "input": {
            "grid_shape": list(surface.grid_shape),
            "valid_nodes": int(surface.valid.sum()),
            "step_vx": [float(step[0]), float(step[1])],
            "mesh_vertices": mesh.n_vertices,
            "mesh_faces": mesh.n_faces,
            "degenerate_quads": mesh.degenerate_quads,
            "face_components": int(labels.max()) + 1,
            "uv_foldover_faces": int((signed_uv_areas(own, mesh.faces) <= 0).sum()),
        },
        "triangles_before": stretch_statistics(g1_own, g2_own, area),
        "triangles_after": flattening.after,
        "arap": flattening.report(),
        "resample": resample.report(),
        "wall_time_s": {
            "solve": round(solve_s, 3),
            "resample": round(resample_s, 3),
            "total": round(time.perf_counter() - started, 3),
        },
    }
    return FlattenResult(
        surface=resample.surface,
        mesh=mesh,
        uv=uv,
        flattening=flattening,
        resample=resample,
        report=report,
    )
