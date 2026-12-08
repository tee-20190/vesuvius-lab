"""Global holonomy rogue-edge solver and local winding-field unwrapping.

Pure NumPy/SciPy (zero torch imports) and directly interoperable with
:class:`vesuvius_lab.tifxyz.Tifxyz`.

Given a set of surface patches around a scroll axis (:class:`Umbilicus`),
:func:`winding_field` / :func:`winding_field_from_tifxyz` unwraps azimuth
continuously over each grid-connected component into a local winding number
``omega``. Pairwise contact or radial relations assert integer wrap offsets
``w_v - w_u = offset`` (:class:`WindingEdge`).

:func:`solve_winding` resolves global cycle contradictions in two stages:

1. **Patch-level sheet-switch suspect blame & quarantine:** Strong coinciding
   contact relations (``firm_samples >= suspect_min_weight`` and
   ``firm_samples >= firm_share_min * samples``) are checked first. If removing
   a single patch strictly reduces strong frustrated cycles more than removing
   any other patch, that patch is flagged as a sheet-switch suspect and (when
   ``config.quarantine_suspects`` is enabled) all its non-prior edges are
   quarantined.
2. **Exact minimum-weight frustrated-cycle excision:** On the remaining graph,
   uniform-cost search branches on edges of shortest fundamental frustrated
   cycles to find all minimum-weight (and near-minimum within
   ``ambiguity_ratio``) balancing excision sets, with a labelled greedy
   upper-bound fallback if ``max_search_states`` is reached.
"""

from __future__ import annotations

import heapq
import itertools
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.csgraph import breadth_first_order, connected_components

if TYPE_CHECKING:
    from vesuvius_lab.tifxyz import Tifxyz

__all__ = [
    "PRIOR_NODE",
    "Umbilicus",
    "WindingConfig",
    "WindingEdge",
    "WindingField",
    "WindingSolution",
    "estimate_umbilicus",
    "node_labels",
    "node_name",
    "solve_winding",
    "winding_field",
    "winding_field_from_tifxyz",
]

#: Name of the virtual node that carries absolute winding priors.
PRIOR_NODE = "@prior"

_KEPT = ("consistent", "topology_unverified")


# --------------------------------------------------------------------------
# Umbilicus and local winding field
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Umbilicus:
    """The scroll axis as a polyline: ``(x, y)`` as a function of ``z``.

    Between knots the centre is interpolated linearly; beyond the first and
    last knot it stays constant.
    """

    z: np.ndarray
    xy: np.ndarray

    def __post_init__(self) -> None:
        z = np.asarray(self.z, dtype=np.float64).reshape(-1)
        xy = np.asarray(self.xy, dtype=np.float64).reshape(-1, 2)
        if z.size == 0 or z.size != xy.shape[0]:
            raise ValueError("an umbilicus needs one (x, y) per z knot")
        order = np.argsort(z, kind="stable")
        object.__setattr__(self, "z", z[order])
        object.__setattr__(self, "xy", xy[order])

    @classmethod
    def straight(cls, x: float, y: float) -> Umbilicus:
        """An axis parallel to z through ``(x, y)``."""
        return cls(z=np.array([0.0]), xy=np.array([[float(x), float(y)]]))

    @classmethod
    def from_points(cls, points_xyz: np.ndarray) -> Umbilicus:
        """Build from rows of ``(x, y, z)``."""
        points = np.asarray(points_xyz, dtype=np.float64).reshape(-1, 3)
        return cls(z=points[:, 2], xy=points[:, :2])

    def center(self, z: np.ndarray) -> np.ndarray:
        """``(x, y)`` of the axis at each ``z``."""
        z_arr = np.asarray(z, dtype=np.float64)
        return np.stack(
            [np.interp(z_arr, self.z, self.xy[:, 0]), np.interp(z_arr, self.z, self.xy[:, 1])],
            axis=-1,
        )

    def radius(self, points_xyz: np.ndarray) -> np.ndarray:
        """Distance of points from the axis, measured in their own z plane."""
        points = np.asarray(points_xyz, dtype=np.float64)
        delta = points[..., :2] - self.center(points[..., 2])
        return np.hypot(delta[..., 0], delta[..., 1])

    def to_dict(self) -> dict[str, Any]:
        return {
            "knots": int(self.z.size),
            "xyz": [
                [float(x), float(y), float(z)]
                for (x, y), z in zip(self.xy, self.z, strict=True)
            ],
        }


def estimate_umbilicus(
    points_xyz: np.ndarray, *, slabs: int = 24, min_points: int = 64, smooth: int = 3
) -> Umbilicus:
    """Estimate a scroll axis from pooled ``(x, y, z)`` surface points via z-slab centroids."""
    points = np.asarray(points_xyz, dtype=np.float64).reshape(-1, 3)
    points = points[np.isfinite(points).all(axis=1)]
    if points.shape[0] == 0:
        raise ValueError("no finite point to estimate an umbilicus from")
    low, high = float(points[:, 2].min()), float(points[:, 2].max())
    if high - low < 1e-9 or slabs <= 1:
        centre = points[:, :2].mean(axis=0)
        return Umbilicus(z=np.array([0.5 * (low + high)]), xy=centre[None, :])
    edges = np.linspace(low, high, int(slabs) + 1)
    which = np.clip(np.searchsorted(edges, points[:, 2], side="right") - 1, 0, slabs - 1)
    count = np.bincount(which, minlength=slabs)
    use = count >= min_points
    if not use.any():
        use = count > 0
    sums = np.stack(
        [np.bincount(which, weights=points[:, k], minlength=slabs) for k in (0, 1)], axis=1
    )
    centres = sums[use] / count[use][:, None]
    knots = 0.5 * (edges[:-1] + edges[1:])[use]
    if smooth > 1 and centres.shape[0] >= smooth:
        centres = np.stack(
            [ndimage.uniform_filter1d(centres[:, k], size=smooth, mode="nearest") for k in (0, 1)],
            axis=1,
        )
    return Umbilicus(z=knots, xy=centres)


@dataclass
class WindingField:
    """The local winding number of every node of a surface grid.

    ``omega`` is the unwrapped azimuth about the umbilicus in turns, NaN where
    the node is invalid. ``component`` labels grid-connected components
    (``-1``: invalid), largest first.
    """

    omega: np.ndarray
    component: np.ndarray
    sizes: list[int]
    inconsistent_edges: int
    min_radius_vx: float
    monotone_share: float
    spans: list[tuple[float, float]]

    @property
    def n_components(self) -> int:
        return len(self.sizes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "components": self.n_components,
            "component_nodes": [int(s) for s in self.sizes],
            "winding_span_turns": [[float(lo), float(hi)] for lo, hi in self.spans],
            "inconsistent_edges": self.inconsistent_edges,
            "min_radius_vx": self.min_radius_vx,
            "monotone_share": self.monotone_share,
        }


def _wrap_turns(delta: np.ndarray) -> np.ndarray:
    return delta - np.round(delta)


def _normalize_points_hw3(points_xyz: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Accept ``(H, W, 3)`` or ``(3, H, W)`` coordinates paired with ``(H, W)`` validity mask."""
    mask = np.asarray(valid, dtype=bool)
    if mask.ndim != 2:
        raise ValueError(f"valid mask must be 2D (H, W), got shape {mask.shape}")
    pts = np.asarray(points_xyz, dtype=np.float64)
    if pts.ndim != 3:
        raise ValueError(f"points_xyz must be 3D (H, W, 3) or (3, H, W), got shape {pts.shape}")
    if pts.shape[:2] == mask.shape and pts.shape[2] == 3:
        return pts, mask
    if pts.shape[0] == 3 and pts.shape[1:] == mask.shape:
        return np.moveaxis(pts, 0, -1), mask
    raise ValueError(
        f"points_xyz shape {pts.shape} does not match valid mask shape {mask.shape} as (H, W, 3) or (3, H, W)"
    )


def winding_field(
    points_xyz: np.ndarray, valid: np.ndarray, umbilicus: Umbilicus
) -> WindingField:
    """Unwrap the azimuth of a surface grid about ``umbilicus`` into a continuous winding field.

    ``points_xyz`` may be shaped ``(H, W, 3)`` or ``(3, H, W)`` in ``(x, y, z)``
    voxels, paired with a boolean ``valid`` mask of shape ``(H, W)``.
    """
    points, mask = _normalize_points_hw3(points_xyz, valid)
    valid_mask = mask & np.isfinite(points).all(axis=-1)
    rows, cols = valid_mask.shape
    centre = umbilicus.center(points[..., 2])
    dx = points[..., 0] - centre[..., 0]
    dy = points[..., 1] - centre[..., 1]
    theta = np.arctan2(dy, dx) / (2.0 * np.pi)
    radius = np.hypot(dx, dy)

    flat_valid = valid_mask.ravel()
    index = np.arange(rows * cols, dtype=np.int64).reshape(rows, cols)
    right = valid_mask[:, :-1] & valid_mask[:, 1:]
    down = valid_mask[:-1] & valid_mask[1:]
    a = np.concatenate([index[:, :-1][right], index[:-1][down]])
    b = np.concatenate([index[:, 1:][right], index[1:][down]])
    step = _wrap_turns(theta.ravel()[b] - theta.ravel()[a])

    n = rows * cols
    graph = sparse.coo_matrix((np.ones(a.size), (a, b)), shape=(n, n)).tocsr()
    graph = graph + graph.T
    _, label = connected_components(graph, directed=False)
    label = np.where(flat_valid, label, -1)
    ids, counts = np.unique(label[label >= 0], return_counts=True)
    order = np.lexsort((ids, -counts))
    relabel = np.full(int(label.max()) + 2, -1, dtype=np.int64)
    relabel[ids[order]] = np.arange(order.size)
    component = np.where(label >= 0, relabel[label], -1)
    sizes = [int(c) for c in counts[order]]

    omega = np.full(n, np.nan)
    key = np.concatenate([a * n + b, b * n + a])
    value = np.concatenate([step, -step])
    by_key = np.argsort(key, kind="stable")
    key, value = key[by_key], value[by_key]

    for comp in range(len(sizes)):
        members = np.flatnonzero(component == comp)
        root = int(members[0])
        if members.size == 1:
            omega[root] = theta.ravel()[root]
            continue
        reached, parent = breadth_first_order(graph, root, directed=False)
        reached = reached.astype(np.int64)
        child = reached[1:]
        up = parent[child].astype(np.int64)
        found = np.searchsorted(key, up * n + child)
        acc = np.zeros(n)
        acc[child] = value[found]
        jump = np.arange(n)
        jump[child] = up
        # Pointer jumping: after k rounds every node holds the sum over 2^k tree edges.
        while True:
            nxt = jump[jump]
            if np.array_equal(nxt, jump):
                break
            acc = acc + acc[jump]
            jump = nxt
        omega[reached] = theta.ravel()[root] + acc[reached]

    mismatch = np.abs((omega[b] - omega[a]) - step) > 1e-6
    n_right = int(right.sum())
    turn_cols = float(np.abs(step[:n_right]).sum())
    turn_rows = float(np.abs(step[n_right:]).sum())
    along = step[:n_right] if turn_cols >= turn_rows else step[n_right:]
    moving = along[np.abs(along) > 1e-9]
    monotone = float(max((moving > 0).mean(), (moving < 0).mean())) if moving.size else 1.0

    spans: list[tuple[float, float]] = []
    for comp in range(len(sizes)):
        values = omega[component == comp]
        spans.append((float(values.min()), float(values.max())))

    return WindingField(
        omega=omega.reshape(rows, cols),
        component=component.reshape(rows, cols),
        sizes=sizes,
        inconsistent_edges=int(mismatch.sum()),
        min_radius_vx=float(radius[valid_mask].min()) if valid_mask.any() else float("nan"),
        monotone_share=monotone,
        spans=spans,
    )


def winding_field_from_tifxyz(mesh: Tifxyz, umbilicus: Umbilicus) -> WindingField:
    """Compute a :class:`WindingField` directly from a :class:`vesuvius_lab.tifxyz.Tifxyz` mesh.

    ``mesh.xyz`` has shape ``(3, H, W)`` in ``(x, y, z)`` voxel order and
    ``mesh.valid`` has shape ``(H, W)``.
    """
    xyz = np.asarray(mesh.xyz, dtype=np.float64)
    if xyz.ndim != 3 or xyz.shape[0] != 3:
        raise ValueError(f"Tifxyz.xyz must have shape (3, H, W), got {xyz.shape}")
    points_hw3 = np.moveaxis(xyz, 0, -1)
    return winding_field(points_hw3, mesh.valid, umbilicus)


# --------------------------------------------------------------------------
# Configuration, edges, and global holonomy solver
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class WindingConfig:
    """Controls for strong-relation suspect quarantine and frustrated-cycle excision."""

    contact_radius_vx: float = 8.0
    search_radius_vx: float = 40.0
    min_normal_cos: float = 0.90
    integer_tolerance: float = 0.15
    distance_scale_vx: float = 2.5
    firm_distance_vx: float = 2.5
    min_edge_samples: int = 12
    min_edge_weight: float = 3.0
    min_component_nodes: int = 16
    radial_alignment: float = 0.8
    radial_weight: float = 0.25
    firm_share_min: float = 0.5
    suspect_min_weight: float = 50.0
    quarantine_suspects: bool = True
    ambiguity_ratio: float = 0.1
    on_ambiguity: str = "excise_union"
    max_search_states: int = 20000
    max_alternatives: int = 32

    def __post_init__(self) -> None:
        if self.on_ambiguity not in ("excise_union", "excise_first"):
            raise ValueError("on_ambiguity must be 'excise_union' or 'excise_first'")
        if not 0 < self.integer_tolerance < 0.5:
            raise ValueError("integer_tolerance must lie in (0, 0.5)")
        if self.ambiguity_ratio < 0:
            raise ValueError("ambiguity_ratio must not be negative")

    def to_dict(self) -> dict[str, Any]:
        return {
            "contact_radius_vx": self.contact_radius_vx,
            "search_radius_vx": self.search_radius_vx,
            "min_normal_cos": self.min_normal_cos,
            "integer_tolerance": self.integer_tolerance,
            "distance_scale_vx": self.distance_scale_vx,
            "firm_distance_vx": self.firm_distance_vx,
            "min_edge_samples": self.min_edge_samples,
            "min_edge_weight": self.min_edge_weight,
            "firm_share_min": self.firm_share_min,
            "suspect_min_weight": self.suspect_min_weight,
            "quarantine_suspects": self.quarantine_suspects,
            "ambiguity_ratio": self.ambiguity_ratio,
            "on_ambiguity": self.on_ambiguity,
        }


@dataclass
class WindingEdge:
    """One integer relation ``w_v - w_u = offset`` between two graph nodes."""

    u: str
    v: str
    offset: int
    weight: float
    kind: str = "contact"
    samples: int = 0
    integer_residual: float = 0.0
    median_distance_vx: float | None = None
    wrap_step: int = 0
    nodes_u: np.ndarray | None = None
    nodes_v: np.ndarray | None = None
    distance: np.ndarray | None = None
    evidence: dict[str, Any] = field(default_factory=dict)

    def reversed(self) -> WindingEdge:
        return WindingEdge(
            u=self.v,
            v=self.u,
            offset=-self.offset,
            weight=self.weight,
            kind=self.kind,
            samples=self.samples,
            integer_residual=self.integer_residual,
            median_distance_vx=self.median_distance_vx,
            wrap_step=-self.wrap_step,
            nodes_u=self.nodes_v,
            nodes_v=self.nodes_u,
            distance=self.distance,
            evidence=self.evidence,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "u": self.u,
            "v": self.v,
            "offset": int(self.offset),
            "weight": float(self.weight),
            "kind": self.kind,
            "samples": int(self.samples),
            "integer_residual": float(self.integer_residual),
            "median_distance_vx": self.median_distance_vx,
            "wrap_step": int(self.wrap_step),
            **{k: v for k, v in self.evidence.items() if not isinstance(v, np.ndarray)},
        }


def node_name(patch: str, component: int, n_components: int) -> str:
    """Graph node name of one grid-connected component of a patch."""
    return patch if n_components <= 1 else f"{patch}#{component}"


@dataclass
class WindingSolution:
    """A consistent integer wrap labelling and full record of excised/quarantined relations."""

    nodes: list[str]
    edges: list[WindingEdge]
    labels: dict[str, int]
    piece: dict[str, int]
    status: list[str]
    holonomy: list[int | None]
    witnesses: dict[int, dict[str, Any]]
    alternatives: list[dict[str, Any]]
    suspects: dict[str, dict[str, Any]]
    cycles: dict[str, Any]
    optimality: str
    excised_weight: float
    config: WindingConfig
    undecided: list[dict[str, Any]] = field(default_factory=list)

    @property
    def excised(self) -> list[int]:
        return [i for i, s in enumerate(self.status) if s.startswith("excised")]

    @property
    def unverified(self) -> list[int]:
        return [i for i, s in enumerate(self.status) if s == "topology_unverified"]

    @property
    def consistent(self) -> bool:
        """True when no edge was excised and no patch was flagged as a sheet-switch suspect."""
        return not self.excised and not self.suspects

    def kept(self, index: int) -> bool:
        return self.status[index] in _KEPT

    def edge_status(self, u: str, v: str) -> list[tuple[WindingEdge, str]]:
        """Every edge between two nodes with its status, heaviest first."""
        found = [
            (edge, self.status[i])
            for i, edge in enumerate(self.edges)
            if {edge.u, edge.v} == {u, v}
        ]
        return sorted(found, key=lambda item: -item[0].weight)

    def to_dict(self) -> dict[str, Any]:
        counts: dict[str, int] = {}
        for status in self.status:
            counts[status] = counts.get(status, 0) + 1
        return {
            "nodes": list(self.nodes),
            "labels": {k: int(v) for k, v in self.labels.items()},
            "pieces": {k: int(v) for k, v in self.piece.items()},
            "edges": [
                dict(edge.to_dict(), status=self.status[i], holonomy=self.holonomy[i])
                for i, edge in enumerate(self.edges)
            ],
            "edge_status_counts": counts,
            "cycles": dict(self.cycles),
            "excised_weight": float(self.excised_weight),
            "optimality": self.optimality,
            "witnesses": {str(k): v for k, v in self.witnesses.items()},
            "alternatives": list(self.alternatives),
            "suspects": {k: dict(v) for k, v in self.suspects.items()},
            "undecided_between_patches": list(self.undecided),
            "consistent": self.consistent,
            "config": self.config.to_dict(),
        }


class _Graph:
    """Integer-labelled multigraph stored as compact index lists."""

    def __init__(
        self,
        n: int,
        u: Sequence[int],
        v: Sequence[int],
        d: Sequence[int],
        w: Sequence[float],
    ) -> None:
        self.n = n
        self.u, self.v, self.d, self.w = list(u), list(v), list(d), list(w)
        self.m = len(self.u)
        self.by_weight = sorted(range(self.m), key=lambda e: (-self.w[e], e))

    def forest(self, alive: Sequence[bool]) -> dict[str, Any]:
        """Maximum-weight spanning forest of the alive edges and its potentials."""
        root = list(range(self.n))

        def find(x: int) -> int:
            while root[x] != x:
                root[x] = root[root[x]]
                x = root[x]
            return x

        tree = [False] * self.m
        adjacency: list[list[tuple[int, int, int]]] = [[] for _ in range(self.n)]
        for e in self.by_weight:
            if not alive[e] or self.u[e] == self.v[e]:
                continue
            a, b = find(self.u[e]), find(self.v[e])
            if a != b:
                root[a] = b
                tree[e] = True
                adjacency[self.u[e]].append((self.v[e], e, self.d[e]))
                adjacency[self.v[e]].append((self.u[e], e, -self.d[e]))

        potential = [0] * self.n
        piece = [-1] * self.n
        parent = [-1] * self.n
        parent_edge = [-1] * self.n
        depth = [0] * self.n
        for start in range(self.n):
            if piece[start] >= 0:
                continue
            piece[start] = start
            queue = [start]
            for x in queue:
                for y, e, step in adjacency[x]:
                    if piece[y] < 0:
                        piece[y] = start
                        potential[y] = potential[x] + step
                        parent[y], parent_edge[y], depth[y] = x, e, depth[x] + 1
                        queue.append(y)
        return {
            "tree": tree,
            "potential": potential,
            "piece": piece,
            "parent": parent,
            "parent_edge": parent_edge,
            "depth": depth,
        }

    def holonomy(self, e: int, potential: Sequence[int]) -> int:
        return self.d[e] - (potential[self.v[e]] - potential[self.u[e]])

    def path(self, a: int, b: int, forest: Mapping[str, Any]) -> list[int]:
        """Tree edges between two nodes of the same connected piece."""
        parent, parent_edge, depth = forest["parent"], forest["parent_edge"], forest["depth"]
        edges: list[int] = []
        while a != b:
            if depth[a] >= depth[b]:
                edges.append(parent_edge[a])
                a = parent[a]
            else:
                edges.append(parent_edge[b])
                b = parent[b]
        return edges

    def frustrated_cycle(self, alive: Sequence[bool]) -> list[int] | None:
        """Shortest fundamental frustrated cycle of the alive graph, or ``None``."""
        forest = self.forest(alive)
        best: list[int] | None = None
        for e in range(self.m):
            if not alive[e] or forest["tree"][e]:
                continue
            if self.u[e] == self.v[e]:
                if self.d[e] != 0:
                    return [e]
                continue
            if self.holonomy(e, forest["potential"]) == 0:
                continue
            cycle = [e, *self.path(self.u[e], self.v[e], forest)]
            if best is None or len(cycle) < len(best):
                best = cycle
        return best


def _balance(graph: _Graph, members: Sequence[int], config: WindingConfig) -> dict[str, Any]:
    """Uniform-cost minimum-weight frustrated-cycle excision for one connected piece."""
    member_set = set(members)
    base = [e in member_set for e in range(graph.m)]
    first = graph.frustrated_cycle(base)
    if first is None:
        return {"solutions": [frozenset()], "cost": 0.0, "optimality": "exact", "cycles": {}}

    cycles: dict[int, list[int]] = {}
    counter = itertools.count()
    heap: list[tuple[float, int, frozenset[int]]] = [(0.0, next(counter), frozenset())]
    seen: set[frozenset[int]] = {frozenset()}
    solutions: list[tuple[float, frozenset[int]]] = []
    best: float | None = None
    expanded = 0
    exhausted = True

    while heap:
        cost, _, removed = heapq.heappop(heap)
        if best is not None and cost > best * (1.0 + config.ambiguity_ratio) + 1e-9:
            break
        if expanded >= config.max_search_states:
            exhausted = False
            break
        expanded += 1
        alive = [base[e] and e not in removed for e in range(graph.m)]
        cycle = graph.frustrated_cycle(alive)
        if cycle is None:
            if best is None:
                best = cost
            if not any(other <= removed for _, other in solutions):
                solutions.append((cost, removed))
            if len(solutions) >= config.max_alternatives:
                break
            continue
        for e in cycle:
            cycles.setdefault(e, cycle)
            nxt = removed | {e}
            if nxt not in seen:
                seen.add(nxt)
                heapq.heappush(heap, (cost + graph.w[e], next(counter), nxt))

    if best is not None:
        solutions.sort(key=lambda item: (item[0], sorted(item[1])))
        return {
            "solutions": [s for _, s in solutions],
            "cost": best,
            "optimality": "exact" if exhausted else "exact_minimum_alternatives_truncated",
            "cycles": cycles,
            "states": expanded,
        }

    # Greedy fallback: remove the edge on the most frustrated cycles per unit weight.
    removed_set: set[int] = set()
    while True:
        alive = [base[e] and e not in removed_set for e in range(graph.m)]
        forest = graph.forest(alive)
        load: dict[int, int] = {}
        for e in range(graph.m):
            if not alive[e] or forest["tree"][e]:
                continue
            if graph.u[e] == graph.v[e]:
                if graph.d[e] != 0:
                    load[e] = load.get(e, 0) + 1
                continue
            if graph.holonomy(e, forest["potential"]) == 0:
                continue
            cycle = [e, *graph.path(graph.u[e], graph.v[e], forest)]
            for member in cycle:
                load[member] = load.get(member, 0) + 1
                cycles.setdefault(member, cycle)
        if not load:
            break
        worst = max(load, key=lambda e: (load[e] / graph.w[e], -e))
        removed_set.add(worst)
    return {
        "solutions": [frozenset(removed_set)],
        "cost": float(sum(graph.w[e] for e in removed_set)),
        "optimality": "greedy_upper_bound",
        "cycles": cycles,
        "states": expanded,
    }


def _is_strong(edge: WindingEdge, config: WindingConfig) -> bool:
    """A contact relation resting on coinciding surface rather than a grazing touch."""
    if edge.kind != "contact":
        return False
    firm = float(edge.evidence.get("firm_samples", 0.0))
    if firm < config.suspect_min_weight:
        return False
    return edge.samples <= 0 or firm >= config.firm_share_min * edge.samples


def _canonical(edges: Iterable[WindingEdge]) -> list[WindingEdge]:
    """Canonicalize edges with ``u <= v`` and merge parallel edges of the same relation."""
    merged: dict[tuple[str, str, int, str], WindingEdge] = {}
    for edge in edges:
        if not (math.isfinite(edge.weight) and edge.weight > 0):
            continue
        if edge.u > edge.v:
            edge = edge.reversed()
        key = (edge.u, edge.v, int(edge.offset), edge.kind)
        if key not in merged:
            merged[key] = edge
            continue
        old = merged[key]

        def joined(first: np.ndarray | None, second: np.ndarray | None) -> np.ndarray | None:
            if first is None or second is None:
                return first if second is None else second
            return np.concatenate([first, second])

        evidence = dict(old.evidence)
        if "firm_samples" in old.evidence or "firm_samples" in edge.evidence:
            evidence["firm_samples"] = old.evidence.get("firm_samples", 0) + edge.evidence.get(
                "firm_samples", 0
            )
        merged[key] = WindingEdge(
            u=old.u,
            v=old.v,
            offset=old.offset,
            weight=old.weight + edge.weight,
            kind=old.kind,
            samples=old.samples + edge.samples,
            integer_residual=max(old.integer_residual, edge.integer_residual),
            median_distance_vx=old.median_distance_vx,
            wrap_step=old.wrap_step,
            nodes_u=joined(old.nodes_u, edge.nodes_u),
            nodes_v=joined(old.nodes_v, edge.nodes_v),
            distance=joined(old.distance, edge.distance),
            evidence=evidence,
        )
    return [merged[key] for key in sorted(merged)]


def _on_cycle(graph: _Graph, alive: Sequence[bool]) -> list[bool]:
    """Return whether each alive edge lies on at least one cycle of the alive graph."""
    forest = graph.forest(alive)
    covered = [False] * graph.m
    for e in range(graph.m):
        if not alive[e] or forest["tree"][e]:
            continue
        covered[e] = True
        if graph.u[e] != graph.v[e]:
            for member in graph.path(graph.u[e], graph.v[e], forest):
                covered[member] = True
    return covered


def solve_winding(
    nodes: Iterable[str],
    edges: Iterable[WindingEdge],
    *,
    priors: Mapping[str, tuple[int, float]] | None = None,
    config: WindingConfig | None = None,
) -> WindingSolution:
    """Assign an integer wrap index to every node, quarantining suspects and excising rogue edges."""
    config = config or WindingConfig()
    edge_list = list(edges)
    for node, (value, weight) in sorted((priors or {}).items()):
        edge_list.append(
            WindingEdge(
                u=PRIOR_NODE, v=node, offset=int(value), weight=float(weight), kind="prior"
            )
        )
    canonical = _canonical(edge_list)
    names = sorted(set(nodes) | {e.u for e in canonical} | {e.v for e in canonical})
    index = {name: k for k, name in enumerate(names)}
    graph = _Graph(
        len(names),
        [index[e.u] for e in canonical],
        [index[e.v] for e in canonical],
        [int(e.offset) for e in canonical],
        [float(e.weight) for e in canonical],
    )
    everything = [True] * graph.m
    start = graph.forest(everything)
    chords = [e for e in range(graph.m) if not start["tree"][e]]
    frustrated = [
        e
        for e in chords
        if (graph.u[e] == graph.v[e] and graph.d[e] != 0)
        or (graph.u[e] != graph.v[e] and graph.holonomy(e, start["potential"]) != 0)
    ]
    cycle_info = {
        "nodes": len(names),
        "edges": graph.m,
        "connected_pieces": len(set(start["piece"])),
        "fundamental_cycles": len(chords),
        "frustrated_fundamental_cycles": len(frustrated),
    }

    def balance_all(active: Sequence[bool]) -> dict[str, Any]:
        forest = graph.forest(active)
        by_piece: dict[int, list[int]] = {}
        for e in range(graph.m):
            if active[e]:
                by_piece.setdefault(forest["piece"][graph.u[e]], []).append(e)
        out: dict[str, Any] = {
            "primary": set(),
            "certain": set(),
            "union": set(),
            "alternatives": [],
            "cycles": {},
            "optimality": "exact",
            "cost": 0.0,
        }
        for piece in sorted(by_piece):
            result = _balance(graph, by_piece[piece], config)
            solutions = result["solutions"]
            out["primary"] |= solutions[0]
            out["certain"] |= frozenset.intersection(*solutions)
            out["union"] |= frozenset.union(*solutions)
            out["cycles"].update(result["cycles"])
            out["cost"] += result["cost"]
            if result["optimality"] != "exact":
                out["optimality"] = result["optimality"]
            if len(solutions) > 1:
                out["alternatives"].append(
                    {
                        "minimum_weight": result["cost"],
                        "sets": [
                            {
                                "edges": sorted(s),
                                "weight": float(sum(graph.w[e] for e in s)),
                                "relations": [
                                    [canonical[e].u, canonical[e].v, int(canonical[e].offset)]
                                    for e in sorted(s)
                                ],
                            }
                            for s in solutions
                        ],
                    }
                )
        return out

    def frustrated_chords(alive: Sequence[bool]) -> tuple[list[int], dict[str, Any]]:
        forest = graph.forest(alive)
        found: list[int] = []
        for e in range(graph.m):
            if not alive[e] or forest["tree"][e]:
                continue
            if graph.u[e] == graph.v[e]:
                if graph.d[e] != 0:
                    found.append(e)
            elif graph.holonomy(e, forest["potential"]) != 0:
                found.append(e)
        return found, forest

    # Stage 1: patch-level blame on strong coinciding contact relations.
    strong = [_is_strong(edge, config) for edge in canonical]
    alive_strong = list(strong)
    suspects: dict[str, dict[str, Any]] = {}
    undecided: list[dict[str, Any]] = []
    settled: set[int] = set()
    while True:
        strong_chords, forest = frustrated_chords(alive_strong)
        strong_chords = [e for e in strong_chords if forest["piece"][graph.u[e]] not in settled]
        if not strong_chords:
            break
        piece = forest["piece"][graph.u[strong_chords[0]]]
        mine = [e for e in strong_chords if forest["piece"][graph.u[e]] == piece]
        involved: set[int] = set()
        for e in mine:
            involved.update((graph.u[e], graph.v[e]))
            if graph.u[e] != graph.v[e]:
                for member in graph.path(graph.u[e], graph.v[e], forest):
                    involved.update((graph.u[member], graph.v[member]))
        left: dict[int, int] = {}
        for node in sorted(involved):
            without = [
                alive_strong[e]
                and forest["piece"][graph.u[e]] == piece
                and node not in (graph.u[e], graph.v[e])
                for e in range(graph.m)
            ]
            left[node] = len(frustrated_chords(without)[0])
        fewest = min(left.values())
        best = [node for node, count in left.items() if count == fewest]
        if len(best) == 1 and fewest < len(mine):
            node = best[0]
            suspects[names[node]] = {
                "why": (
                    "surface that coincides with this patch puts it on more than one wrap: "
                    "it has most likely switched sheets, or two wraps are fused under it. It is "
                    "the only patch whose removal "
                    + ("settles" if fewest == 0 else "eases")
                    + " the contradictions among the strong relations around it."
                ),
                "frustrated_strong_cycles": len(mine),
                "left_without_it": fewest,
            }
            for e in range(graph.m):
                if node in (graph.u[e], graph.v[e]):
                    alive_strong[e] = False
        else:
            undecided.append(
                {
                    "patches": [names[node] for node in best],
                    "frustrated_strong_cycles": len(mine),
                    "left_without_any_one_of_them": fewest,
                }
            )
            settled.add(piece)
            for e in range(graph.m):
                if forest["piece"][graph.u[e]] == piece:
                    alive_strong[e] = False

    quarantined: set[int] = set()
    if config.quarantine_suspects:
        for e in range(graph.m):
            if canonical[e].kind == "prior":
                continue
            if names[graph.u[e]] in suspects or names[graph.v[e]] in suspects:
                quarantined.add(e)

    # Stage 2: exact minimum-weight frustrated-cycle excision on remaining edges.
    solved = balance_all([e not in quarantined for e in range(graph.m)])
    primary, certain = solved["primary"], solved["certain"]
    alternatives, witness_cycles = solved["alternatives"], dict(solved["cycles"])
    optimality, cost = solved["optimality"], solved["cost"]
    removed = set(solved["union"] if config.on_ambiguity == "excise_union" else primary)

    alive = [e not in removed and e not in quarantined for e in range(graph.m)]
    final = graph.forest(alive)
    on_cycle = _on_cycle(graph, alive)
    labels: dict[str, int] = {}
    piece_of: dict[str, int] = {}
    anchors = sorted(set(final["piece"]))
    piece_index = {root: k for k, root in enumerate(anchors)}
    prior_piece = final["piece"][index[PRIOR_NODE]] if PRIOR_NODE in index else None
    for k, name in enumerate(names):
        shift = 0
        if prior_piece is not None and final["piece"][k] == prior_piece:
            shift = final["potential"][index[PRIOR_NODE]]
        labels[name] = int(final["potential"][k] - shift)
        piece_of[name] = piece_index[final["piece"][k]]

    # Tally each suspect's coinciding relations against the solved wraps.
    for name, info in suspects.items():
        node = index[name]
        votes: dict[tuple[int, int], float] = {}
        groups: dict[tuple[int, int], list[int]] = {}
        for e in range(graph.m):
            if canonical[e].kind == "prior" or node not in (graph.u[e], graph.v[e]):
                continue
            other = graph.v[e] if graph.u[e] == node else graph.u[e]
            if other == node or names[other] in suspects:
                continue
            firm = float(canonical[e].evidence.get("firm_samples", 0.0))
            if firm <= 0:
                continue
            implied = (
                final["potential"][other] - graph.d[e]
                if graph.u[e] == node
                else final["potential"][other] + graph.d[e]
            )
            key = (final["piece"][other], int(implied))
            votes[key] = votes.get(key, 0.0) + firm
            groups.setdefault(key, []).append(e)
        ranked = sorted(votes.items(), key=lambda item: (-item[1], item[0]))
        if not ranked:
            continue
        (top_piece, top_label), _ = ranked[0]
        same_piece = [(key, weight) for key, weight in ranked if key[0] == top_piece]
        total = sum(weight for _, weight in same_piece)
        info["firm_votes"] = {str(key[1] - top_label): float(weight) for key, weight in same_piece}
        info["share_of_second"] = (
            float(same_piece[1][1] / total) if len(same_piece) > 1 and total else 0.0
        )
        info["edges_by_shift"] = {
            str(key[1] - top_label): list(groups[key]) for key, _ in same_piece
        }

    status: list[str] = []
    holonomy: list[int | None] = []
    witnesses: dict[int, dict[str, Any]] = {}
    for e in range(graph.m):
        same = final["piece"][graph.u[e]] == final["piece"][graph.v[e]]
        h = graph.holonomy(e, final["potential"]) if same else None
        holonomy.append(None if h is None else int(h))
        if alive[e]:
            status.append("consistent" if on_cycle[e] else "topology_unverified")
            continue
        if e in quarantined:
            status.append("excised_quarantine")
        else:
            status.append("excised" if e in certain else "excised_ambiguous")
        cycle = None
        if same and h != 0 and graph.u[e] != graph.v[e]:
            cycle = [e, *graph.path(graph.u[e], graph.v[e], final)]
        elif e in witness_cycles:
            cycle = witness_cycles[e]
        if cycle is not None:
            walk = [
                [canonical[member].u, canonical[member].v, int(canonical[member].offset)]
                for member in cycle
            ]
            witnesses[e] = {
                "cycle_edges": [int(member) for member in cycle],
                "cycle_relations": walk,
                "holonomy_against_kept_labels": int(h) if (same and h is not None) else None,
            }

    return WindingSolution(
        nodes=names,
        edges=canonical,
        labels=labels,
        piece=piece_of,
        status=status,
        holonomy=holonomy,
        witnesses=witnesses,
        alternatives=alternatives,
        suspects=suspects,
        cycles=dict(
            cycle_info,
            frustrated_after_excision=0,
            excised=len(removed),
            quarantined=len(quarantined),
            unverified=sum(1 for s in status if s == "topology_unverified"),
            strong_relations=int(sum(strong)),
        ),
        undecided=undecided,
        optimality=optimality,
        excised_weight=float(cost),
        config=config,
    )


def node_labels(
    solution: WindingSolution, patch: str, field: WindingField
) -> tuple[np.ndarray, np.ndarray]:
    """Spread solved integer wrap labels and piece ids back onto a patch's 2D node grid."""
    label = np.full(field.component.shape, np.nan)
    piece = np.full(field.component.shape, -1, dtype=np.int64)
    for comp in range(field.n_components):
        name = node_name(patch, comp, field.n_components)
        if name in solution.labels:
            mask = field.component == comp
            label[mask] = solution.labels[name]
            piece[mask] = solution.piece[name]
    return label, piece
