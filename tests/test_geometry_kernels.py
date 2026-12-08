"""Fast CPU unit tests for pure NumPy/SciPy geometry kernels (`vesuvius_lab.geometry`).

Verifies:
1. Zero torch import when loading `vesuvius_lab.geometry`.
2. Exact 3/3 rogue-edge outlier rejection on a frustrated multi-wrap cycle graph
   and strong-relation sheet-switch suspect quarantine.
3. `winding_field_from_tifxyz` and `estimate_umbilicus` on a synthetic spiral `Tifxyz`.
4. Closed-form 2x2 SVD, cotangent Laplacian, flip-free step guard, and monotone-energy
   `flatten_mesh` / `flatten_tifxyz` reducing p95 stretch substantially with `foldover_faces == 0`.
"""

from __future__ import annotations

import itertools
import json
import random
import subprocess
import sys

import numpy as np
import pytest

from vesuvius_lab.geometry import (
    ArapOptions,
    Umbilicus,
    WindingConfig,
    WindingEdge,
    cotangent_laplacian,
    estimate_umbilicus,
    flatten_mesh,
    flatten_tifxyz,
    grid_mesh,
    grid_uv,
    lscm_uv,
    max_flip_free_step,
    node_labels,
    reference_triangles,
    rotations_and_singular_values,
    signed_uv_areas,
    solve_winding,
    stretch_statistics,
    winding_field_from_tifxyz,
)
from vesuvius_lab.tifxyz import INVALID_COORDINATE, Tifxyz

STEP = 20.0
ORIGIN = np.array([1500.0, 1400.0, 600.0], dtype=np.float64)


def _make_tifxyz(
    points_hw3: np.ndarray,
    valid: np.ndarray | None = None,
    *,
    step: float = STEP,
    scale_override: list[float] | None = None,
) -> Tifxyz:
    mask = np.ones(points_hw3.shape[:2], dtype=bool) if valid is None else np.asarray(valid, bool)
    masked = np.where(mask[..., None], points_hw3, INVALID_COORDINATE).astype(np.float32)
    xyz = np.ascontiguousarray(np.moveaxis(masked, -1, 0), dtype=np.float32)
    scale = scale_override if scale_override is not None else [1.0 / step, 1.0 / step]
    return Tifxyz(xyz=xyz, valid=mask, stride=float(step), meta={"format": "tifxyz", "scale": scale})


def _spiral_points(
    rows: int = 18,
    cols: int = 180,
    *,
    centre: tuple[float, float] = (2000.0, 1800.0),
    r0: float = 300.0,
    pitch: float = 18.0,
    per_turn: int = 90,
    handed: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    r, c = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
    turns = c / float(per_turn)
    radius = r0 + pitch * turns
    theta = handed * 2.0 * np.pi * turns
    pts = np.stack(
        [centre[0] + radius * np.cos(theta), centre[1] + radius * np.sin(theta), 500.0 + r * STEP],
        axis=-1,
    )
    return pts, turns


def _warped_cylinder_tifxyz(rows: int = 24, cols: int = 34, radius: float = 300.0) -> Tifxyz:
    r, c = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
    cw = c + 2.0 * np.sin(2.0 * np.pi * c / 22.0) * np.sin(2.0 * np.pi * r / 19.0)
    rw = r + 1.2 * np.sin(2.0 * np.pi * c / 17.0)
    theta = cw * STEP / radius
    pts = np.stack([radius * np.cos(theta), radius * np.sin(theta), rw * STEP], axis=-1) + ORIGIN
    return _make_tifxyz(pts, step=STEP)


def _saddle_tifxyz(rows: int = 22, cols: int = 28, flatness: float = 3500.0) -> Tifxyz:
    r, c = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
    x = (c - cols / 2.0) * STEP
    y = (r - rows / 2.0) * STEP
    pts = np.stack([x, y, (x * x - y * y) / flatness], axis=-1) + ORIGIN
    return _make_tifxyz(pts, step=STEP)


def _creased_tent_tifxyz(rows: int = 12, cols: int = 14, height: float = 200.0) -> Tifxyz:
    r, c = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
    noise = np.random.default_rng(0).normal(0.0, height / 6.0, size=r.shape)
    z = height * np.abs(np.sin(c * 0.9)) + noise
    pts = np.stack([c * STEP, r * STEP, z], axis=-1) + ORIGIN
    return _make_tifxyz(pts, step=STEP)


# --------------------------------------------------------------------------
# Pure NumPy/SciPy guard
# --------------------------------------------------------------------------


def test_geometry_package_never_imports_torch() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import vesuvius_lab.geometry; "
                "assert 'torch' not in sys.modules, 'torch imported!'"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


# --------------------------------------------------------------------------
# (a) Holonomy solver: 3/3 rogue-edge rejection + sheet-switch quarantine
# --------------------------------------------------------------------------


def test_holonomy_solver_rejects_three_of_three_rogue_edges_on_multi_wrap_cycles() -> None:
    true_wraps = {"p0": 0, "p1": 1, "p2": 1, "p3": 2, "p4": 3, "p5": 4, "p6": 5}
    honest_specs = [
        ("p0", "p1", 80.0),
        ("p1", "p2", 75.0),
        ("p2", "p3", 85.0),
        ("p3", "p4", 90.0),
        ("p4", "p5", 80.0),
        ("p5", "p6", 70.0),
        ("p6", "p0", 65.0),
        ("p0", "p2", 55.0),
        ("p1", "p3", 60.0),
        ("p2", "p4", 55.0),
        ("p3", "p5", 60.0),
        ("p4", "p6", 50.0),
    ]
    honest = [
        WindingEdge(u=u, v=v, offset=true_wraps[v] - true_wraps[u], weight=w)
        for u, v, w in honest_specs
    ]
    # Inject 3 rogue cross-wrap edges across distinct frustrated cycles.
    rogue_specs = [
        ("p0", "p3", true_wraps["p3"] - true_wraps["p0"] + 1, 12.0),
        ("p1", "p5", true_wraps["p5"] - true_wraps["p1"] - 1, 14.0),
        ("p2", "p6", true_wraps["p6"] - true_wraps["p2"] + 2, 11.0),
    ]
    rogues = [WindingEdge(u=u, v=v, offset=d, weight=w) for u, v, d, w in rogue_specs]
    all_edges = [*honest, *rogues]

    sol = solve_winding(true_wraps, all_edges)
    assert sol.optimality == "exact"
    assert sol.cycles["frustrated_after_excision"] == 0
    assert sol.cycles["frustrated_fundamental_cycles"] >= 3
    assert len(sol.excised) == 3

    excised_triples = {(sol.edges[i].u, sol.edges[i].v, sol.edges[i].offset) for i in sol.excised}
    expected_rogues = {(u, v, d) for u, v, d, _ in rogue_specs}
    assert excised_triples == expected_rogues
    assert sol.excised_weight == pytest.approx(12.0 + 14.0 + 11.0)
    assert all(sol.status[i] == "excised" for i in sol.excised)
    assert all(i in sol.witnesses for i in sol.excised)

    # Every kept edge holds exactly and wrap labels match truth up to a single global shift.
    for i, edge in enumerate(sol.edges):
        if sol.kept(i):
            assert sol.labels[edge.v] - sol.labels[edge.u] == edge.offset
    shift = sol.labels["p0"] - true_wraps["p0"]
    assert {k: v - shift for k, v in sol.labels.items()} == true_wraps

    # Deterministic under edge and node permutation.
    shuffled = all_edges[:]
    random.Random(17).shuffle(shuffled)
    again = solve_winding(reversed(list(true_wraps)), shuffled)
    assert again.labels == sol.labels and again.status == sol.status
    assert json.dumps(sol.to_dict())


def test_holonomy_solver_quarantines_heavy_sheet_switch_suspect() -> None:
    true_wraps = {"a": 0, "b": 1, "c": 1, "d": 2, "e": 4}
    ring = [
        ("a", "b", 1000.0),
        ("b", "c", 800.0),
        ("c", "d", 1200.0),
        ("d", "e", 900.0),
        ("e", "a", 600.0),
        ("a", "c", 400.0),
        ("b", "d", 500.0),
    ]
    honest_strong = [
        WindingEdge(
            u=u,
            v=v,
            offset=true_wraps[v] - true_wraps[u],
            weight=w,
            samples=int(w),
            evidence={"firm_samples": int(w)},
        )
        for u, v, w in ring
    ]
    # Patch "r" coincides strongly on wrap 0 with (a, b) and wrap +1 with (c, d)
    # with weights far larger than the honest overlaps.
    switch_edges = [
        WindingEdge("a", "r", 0, 9000.0, samples=9000, evidence={"firm_samples": 9000}),
        WindingEdge("b", "r", -1, 9000.0, samples=9000, evidence={"firm_samples": 9000}),
        WindingEdge("c", "r", 0, 9000.0, samples=9000, evidence={"firm_samples": 9000}),
        WindingEdge("d", "r", -1, 9000.0, samples=9000, evidence={"firm_samples": 9000}),
    ]
    sol = solve_winding([*true_wraps, "r"], [*honest_strong, *switch_edges])

    assert list(sol.suspects) == ["r"]
    assert sol.suspects["r"]["left_without_it"] == 0
    assert sol.suspects["r"]["firm_votes"] == {"0": 18000.0, "1": 18000.0}
    assert sol.suspects["r"]["share_of_second"] == pytest.approx(0.5)
    assert sol.cycles["quarantined"] == 4
    assert sol.cycles["excised"] == 0
    for i, edge in enumerate(sol.edges):
        if "r" in (edge.u, edge.v):
            assert sol.status[i] == "excised_quarantine"
        else:
            assert sol.kept(i)
    assert sol.piece["r"] != sol.piece["a"]
    shift = sol.labels["a"] - true_wraps["a"]
    assert {k: sol.labels[k] - shift for k in true_wraps} == true_wraps

    # Without quarantine the suspect is still named, while naive weight minimization cuts honest edges.
    unquarantined = solve_winding(
        [*true_wraps, "r"],
        [*honest_strong, *switch_edges],
        config=WindingConfig(quarantine_suspects=False),
    )
    assert list(unquarantined.suspects) == ["r"]
    assert unquarantined.excised


# --------------------------------------------------------------------------
# (b) winding_field_from_tifxyz on synthetic spiral Tifxyz
# --------------------------------------------------------------------------


def test_winding_field_from_tifxyz_on_synthetic_spiral() -> None:
    centre = (2000.0, 1800.0)
    r0 = 300.0
    pts, true_turns = _spiral_points(rows=18, cols=180, centre=centre, r0=r0)
    mesh = _make_tifxyz(pts, step=STEP)
    axis = Umbilicus.straight(*centre)

    fld = winding_field_from_tifxyz(mesh, axis)
    assert fld.n_components == 1
    assert fld.inconsistent_edges == 0
    assert fld.monotone_share == pytest.approx(1.0)
    assert fld.min_radius_vx == pytest.approx(r0, abs=1e-2)
    np.testing.assert_allclose(fld.omega - fld.omega[0, 0], true_turns, atol=1e-5)

    # Umbilicus estimation from pooled spiral vertices lands inside the innermost wrap.
    est = estimate_umbilicus(np.moveaxis(mesh.xyz, 0, -1).reshape(-1, 3), slabs=6)
    est_xy = est.center(np.array([650.0]))[0]
    assert np.hypot(est_xy[0] - centre[0], est_xy[1] - centre[1]) < 0.15 * r0

    # A tear splits the spiral Tifxyz into two components and maps node_labels cleanly.
    valid = mesh.valid.copy()
    valid[:, 85:89] = False
    torn = _make_tifxyz(pts, valid, step=STEP)
    torn_fld = winding_field_from_tifxyz(torn, axis)
    assert torn_fld.n_components == 2
    assert torn_fld.inconsistent_edges == 0
    assert np.isnan(torn_fld.omega[0, 86]) and torn_fld.component[0, 86] == -1
    sol = solve_winding(["patch#0", "patch#1"], [WindingEdge("patch#0", "patch#1", 1, 20.0)])
    lbl, piece = node_labels(sol, "patch", torn_fld)
    assert np.nanmin(lbl) == 0.0 and np.nanmax(lbl) == 1.0
    assert int(piece[torn_fld.component == 0][0]) == int(piece[torn_fld.component == 1][0])


# --------------------------------------------------------------------------
# (c) ARAP isometric flattening: closed-form SVD, flip guard, monotone energy
# --------------------------------------------------------------------------


def test_arap_primitives_svd_laplacian_and_flip_step() -> None:
    mats = np.random.default_rng(7).normal(size=(500, 2, 2))
    cos, sin, g1, g2 = rotations_and_singular_values(
        mats[:, 0, 0], mats[:, 0, 1], mats[:, 1, 0], mats[:, 1, 1]
    )
    sv = np.linalg.svd(mats, compute_uv=False)
    np.testing.assert_allclose(g1, sv[:, 0], rtol=1e-10)
    np.testing.assert_allclose(np.abs(g2), sv[:, 1], rtol=1e-9, atol=1e-12)
    assert (np.sign(g2) == np.sign(np.linalg.det(mats))).all()
    np.testing.assert_allclose(cos**2 + sin**2, 1.0, atol=1e-12)

    mesh = grid_mesh(_saddle_tifxyz(rows=8, cols=9))
    _, _, cot = reference_triangles(mesh.vertices, mesh.faces)
    lap = cotangent_laplacian(mesh.faces, cot, mesh.n_vertices).toarray()
    np.testing.assert_allclose(lap, lap.T, atol=1e-12)
    np.testing.assert_allclose(lap.sum(axis=1), 0.0, atol=1e-9)
    eigs = np.linalg.eigvalsh(lap)
    assert eigs[0] > -1e-9 and eigs[1] > 1e-6

    uv = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    faces = np.array([[0, 1, 2]])
    step = np.array([[0.0, 0.0], [0.0, 0.0], [0.0, -2.0]])
    assert max_flip_free_step(uv, step, faces) == pytest.approx(0.5)

    stats = stretch_statistics(
        np.array([1.0, 1.25, 2.0]), np.array([1.0, 0.8, -0.5]), np.array([4.0, 3.0, 1.0])
    )
    assert stats["foldover_faces"] == 1 and stats["max"] is None


@pytest.mark.parametrize("initial", ["grid", "lscm"])
def test_flatten_tifxyz_reduces_p95_stretch_monotonically_without_foldovers(initial: str) -> None:
    surface = _warped_cylinder_tifxyz()
    result = flatten_tifxyz(surface, initial=initial)
    before = result.report["triangles_before"]
    after = result.report["triangles_after"]

    assert isinstance(result.surface, Tifxyz)
    assert result.surface.xyz.shape[0] == 3
    assert result.surface.valid.shape == result.surface.xyz.shape[1:]
    assert before["p95"] > 0.25
    assert after["p95"] < 5e-3
    assert after["foldover_faces"] == 0
    assert result.flattening.converged
    assert result.report["arap"]["energy_monotone"] is True
    assert all(
        later <= earlier * (1.0 + 1e-9) + 1e-9
        for earlier, later in itertools.pairwise(result.flattening.energy_trace)
    )
    assert (signed_uv_areas(result.uv, result.mesh.faces) > 0).all()


def test_flatten_mesh_flip_guard_prevents_foldovers_on_creased_sheet() -> None:
    mesh = grid_mesh(_creased_tent_tifxyz())
    start = grid_uv(mesh, STEP)
    assert (signed_uv_areas(start, mesh.faces) > 0).all()

    unguarded = flatten_mesh(
        mesh.vertices, mesh.faces, start, options=ArapOptions(flip_guard=False, max_iterations=150)
    )
    assert unguarded.after["foldover_faces"] > 0

    guarded = flatten_mesh(
        mesh.vertices, mesh.faces, start, options=ArapOptions(flip_guard=True, max_iterations=150)
    )
    assert guarded.shortened_steps > 0
    assert guarded.after["foldover_faces"] == 0
    assert (signed_uv_areas(guarded.uv, mesh.faces) > 0).all()
    assert guarded.report()["energy_monotone"] is True
    assert guarded.energy_trace[-1] < guarded.energy_trace[0]

    # LSCM initializer produces positive areas on curved saddle meshes.
    saddle_mesh = grid_mesh(_saddle_tifxyz(rows=14, cols=16))
    uv_lscm = lscm_uv(saddle_mesh.vertices, saddle_mesh.faces)
    assert (signed_uv_areas(uv_lscm, saddle_mesh.faces) > 0).all()
    res_saddle = flatten_mesh(saddle_mesh.vertices, saddle_mesh.faces, uv_lscm)
    assert res_saddle.after["foldover_faces"] == 0
    assert res_saddle.report()["energy_monotone"] is True
