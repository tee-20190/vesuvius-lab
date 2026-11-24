"""Measure whether a candidate unwrap covers a public awarded surface and its shifted controls."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import scipy
import tifffile
from scipy import ndimage

from . import benchmark, registration, tifxyz


def file_hash(path: Path, *, source: bool = False) -> str:
    if source:
        return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def kernel(path: Path, expected: str):
    """Use the pinned upstream implementation without copying it into the repository."""
    if file_hash(path, source=True) != expected:
        raise ValueError("HerculeX nearest.py hash mismatch")
    spec = importlib.util.spec_from_file_location("herculex_award_surface_nearest", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load the surface matcher at {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.on_sheet


def load_axes(folder, hashes, *, mapped=False):
    axes = []
    for axis in "xyz":
        path = folder / f"{axis}.tif"
        if file_hash(path) != hashes[path.name]:
            raise ValueError(f"Coordinate hash mismatch for {path}")
        axis_data = tifffile.memmap(path, mode="r") if mapped else tifffile.imread(path)
        axes.append(axis_data)
    if axes[0].ndim != 2 or any(a.shape != axes[0].shape for a in axes):
        raise ValueError("Expected three equally shaped 2D coordinate rasters")
    return axes


def strips(axes, rows=8):
    for start in range(0, axes[0].shape[0], rows):
        xyz = np.stack([a[start : start + rows] for a in axes], axis=-1).astype(
            np.float32, copy=False
        )
        yield start, xyz, np.all(np.isfinite(xyz) & (xyz > 0), axis=-1)


def native_spacing(axes):
    """Median of all valid horizontal edge lengths as in HerculeX truth_recall."""
    lengths = []
    vertices = 0
    for _, block, valid in strips(axes):
        vertices += int(valid.sum())
        both = valid[:, 1:] & valid[:, :-1]
        if both.any():
            delta = block[:, 1:][both] - block[:, :-1][both]
            lengths.append(np.linalg.norm(delta, axis=1))
    if not lengths:
        raise ValueError("The candidate has no valid horizontal edges")
    steps = np.concatenate(lengths)
    return float(np.median(steps, overwrite_input=True)), vertices, len(steps)


def local_vertices(axes, low, high):
    coords, nodes = [], []
    for start, xyz, valid in strips(axes):
        in_box = valid & np.all((xyz >= low) & (xyz <= high), axis=-1)
        if in_box.any():
            rows, cols = np.nonzero(in_box)
            nodes.append(np.column_stack((rows + start, cols)).astype(np.int32))
            coords.append(xyz[in_box])
    if not coords:
        return np.empty((0, 3), np.float32), np.empty((0, 2), np.int32)
    return np.concatenate(coords), np.concatenate(nodes)


def measure(vertices, nodes, reference, normals, valid, areas, on_sheet, params, lateral):
    """Use the same reference-node and quad denominators at every signed normal offset."""
    pitch = params["voxel_um"]
    rows, cols = np.nonzero(valid)
    query, n = reference[rows, cols], normals[rows, cols]
    result = {}
    for shift in params["shifts_um"]:
        index, _ = on_sheet(
            vertices,
            query + (shift / pitch) * n,
            n,
            params["depth_um"] / pitch,
            lateral,
            k=params["neighbors"],
        )
        picked = index[:, 0]
        hit = picked >= 0
        landing = np.zeros((*valid.shape, 2), dtype=np.int32)
        landing[rows[hit], cols[hit]] = nodes[picked[hit]]
        ok = np.zeros(valid.shape, dtype=bool)
        ok[rows[hit], cols[hit]] = True
        unused = np.zeros(valid.shape, dtype=np.float32)
        match = registration.NodeMatch(landing[..., 0], landing[..., 1], unused, unused, ok)
        cells = registration.continuous_cells(match, params["max_native_spread"])
        parts, count = ndimage.label(cells)  # four-connected reference quads
        component_areas = np.bincount(parts.ravel(), weights=areas.ravel())[1:] if count else []
        largest = int(np.argmax(component_areas)) + 1 if count else 0
        native_bounds = None
        if largest:
            cr, cc = np.nonzero(parts == largest)
            corners = np.concatenate(
                [landing[cr + dr, cc + dc] for dr, dc in ((0, 0), (0, 1), (1, 0), (1, 1))]
            )
            native_bounds = [corners.min(axis=0).tolist(), corners.max(axis=0).tolist()]
        result[str(shift)] = {
            "matched_nodes": int(hit.sum()),
            "reference_nodes": len(rows),
            "node_recall": float(hit.mean()),
            "supported_quads": int(cells.sum()),
            "supported_cm2": float(areas[cells].sum()),
            "components": int(count),
            "largest_cm2": float(component_areas[largest - 1]) if largest else 0.0,
            "largest_native_bounds_rc_inclusive": native_bounds,
        }
    return result


def evaluate(manifest, reference_dir, candidate_dir, upstream):
    params = manifest["geometry"]
    match = kernel(
        upstream / "calibration/bench/nearest.py", manifest["upstream_nearest_sha256_lf"]
    )
    axes = load_axes(reference_dir, manifest["reference"]["sha256"])
    ref = np.stack(axes, axis=-1).astype(np.float32)
    valid = np.all(np.isfinite(ref) & (ref > 0), axis=-1)
    # Place a finite sentinel outside the mask so invalid TIFF values do not contaminate derivatives.
    ref[~valid] = 0
    mesh = tifxyz.Tifxyz(np.moveaxis(ref, -1, 0), valid, 1, {})
    normals, known = registration.reference_normals(mesh, normal_convention="row_cross_col")
    normals = np.moveaxis(normals, 0, -1)
    normals[~known] = np.nan
    if not known.any():
        raise ValueError("The reference has no nodes with defined normals")
    full = valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1] & valid[1:, 1:]
    diagonal_a = ref[1:, 1:].astype(float) - ref[:-1, :-1]
    diagonal_b = ref[1:, :-1].astype(float) - ref[:-1, 1:]
    areas = np.where(full, 0.5 * np.linalg.norm(np.cross(diagonal_a, diagonal_b), axis=-1), 0)
    areas *= (params["voxel_um"] * 1e-4) ** 2
    total_area = float(areas.sum())
    if total_area <= 0:
        raise ValueError("The reference has no positive-area quads")
    candidate = load_axes(candidate_dir, manifest["candidate"]["sha256"], mapped=True)
    step, count, edges = native_spacing(candidate)
    lateral = params["lateral_step_fraction"] * step
    reach = np.hypot(params["depth_um"] / params["voxel_um"], lateral)
    margin = max(abs(x) for x in params["shifts_um"]) / params["voxel_um"] + reach + 1
    ref_points = ref[valid]
    source, nodes = local_vertices(
        candidate, ref_points.min(axis=0) - margin, ref_points.max(axis=0) + margin
    )
    actual = measure(source, nodes, ref, normals, valid, areas, match, params, lateral)
    ref_step, _, _ = native_spacing(axes)
    own = measure(
        ref_points,
        np.argwhere(valid),
        ref,
        normals,
        valid,
        areas,
        match,
        params,
        params["lateral_step_fraction"] * ref_step,
    )
    null = max(actual[str(s)]["largest_cm2"] for s in params["primary_nulls_um"])
    return {
        "candidate_grid_shape": list(candidate[0].shape),
        "candidate_vertices": count,
        "candidate_horizontal_edges": edges,
        "candidate_horizontal_median_vox": step,
        "candidate_vertices_in_search_box": len(source),
        "lateral_vox": lateral,
        "reference_valid_nodes": int(valid.sum()),
        "reference_nodes_without_normal": int((valid & ~known).sum()),
        "reference_cm2": total_area,
        "reference_horizontal_median_vox": ref_step,
        "candidate": actual,
        "reference_self": own,
        "verdict": (
            "no unshifted supported area"
            if actual["0"]["largest_cm2"] == 0
            else "unshifted largest component exceeds both primary nulls"
            if actual["0"]["largest_cm2"] > null
            else "a primary shifted control has an equally large or larger component"
        ),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "reference", "candidate", "upstream", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args(argv)
    state = benchmark.git_freeze_state(args.study)
    if state["state"] != "committed":
        raise ValueError("A committed FREEZE.json, manifest.json and clean checkout are required")
    manifest = benchmark.load_json_strict(args.study / "manifest.json")
    seal = benchmark.load_json_strict(args.study / "FREEZE.json")
    if benchmark.canonical_sha256(manifest) != seal["manifest_sha256"]:
        raise ValueError("Study manifest hash mismatch")
    for mod in (
        Path(__file__),
        Path(benchmark.__file__),
        Path(registration.__file__),
        Path(tifxyz.__file__),
    ):
        if file_hash(mod, source=True) != seal["source_sha256_lf"][mod.name]:
            raise ValueError(f"Source hash mismatch for {mod.name}")
    output = evaluate(manifest, args.reference, args.candidate, args.upstream)
    output.update(
        {
            "study": manifest["name"],
            "pre_evaluation_commit": state["head"],
            "freeze": seal,
            "versions": {
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "tifffile": tifffile.__version__,
            },
        }
    )
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(output, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(output["verdict"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
