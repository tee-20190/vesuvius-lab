"""Test whether two published surface traces coincide with separate density bands in two physical scans."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from contextlib import ExitStack
from itertools import pairwise
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from vesuvius_lab import (
    benchmark,
    ct_sampling,
    paired_density,
    registration,
    retrieval_eval,
    storage,
    tifxyz,
)

REPO = Path(__file__).resolve().parents[1]
SPEC = REPO / "configs" / "studies" / "u5_paired_density" / "spec.json"


def read_transform(root, record):
    filename = root / record["path"]
    if storage.sha256_file(filename) != record["sha256"]:
        raise ValueError(f"registration has changed: {filename}")
    transform = json.loads(filename.read_bytes())
    return transform


def plan_sites(case, root, settings, transforms):
    """Select sites using only mesh coordinates, surface normals and volume extents."""
    first = tifxyz.load_verified(root / case["first"]["path"], case["first"]["sha256"]).mesh
    normal, normal_ok = registration.reference_normals(first, normal_convention="row_cross_col")
    low_z, high_z = case["z_range"]
    mask = first.valid & normal_ok & (first.xyz[2] >= low_z) & (first.xyz[2] < high_z)
    if "grid_window" in case:
        ymin, ymax, xmin, xmax = case["grid_window"]
        region = np.zeros_like(mask)
        region[ymin:ymax, xmin:xmax] = True
        mask &= region
    rows, cols = np.where(mask)
    a = first.xyz[:, rows, cols].T.astype(float)
    normals = normal[:, rows, cols].T
    if "second" in case:
        second = tifxyz.load_verified(root / case["second"]["path"], case["second"]["sha256"]).mesh
        foot = registration.project_points(a, second)
        b = foot.foot
        aligned = np.abs(np.einsum("ij,ij->i", normals, foot.normal))
        keep = (
            foot.ok
            & (aligned >= settings["min_abs_normal_cosine"])
            & (foot.distance >= settings["min_separation_vox"])
            & (foot.distance <= settings["max_separation_vox"])
        )
    else:
        b = a + case["displacement_vox"] * normals
        keep = np.ones(len(a), dtype=bool)
    geometric_n = int(keep.sum())
    # Keep only sites where both endpoint coordinates have room inside both scan registrations.
    shape = np.asarray(case["fine"]["shape_zyx"])[::-1]
    margin = case["fine_bounds_margin_vox"]
    for xform in transforms.values():
        for points in (a, b):
            mapped = paired_density.fixed_to_moving(points[keep], xform)
            keep[np.flatnonzero(keep)] &= np.all(
                (mapped >= margin) & (mapped < shape - margin), axis=1
            )
    geometrically_inside = int(keep.sum())
    rng = np.random.default_rng(case["seed"])
    edges = np.linspace(low_z, high_z, case["z_bins"] + 1)
    selected = []
    for iz, (lo, hi) in enumerate(pairwise(edges)):
        available = np.flatnonzero(keep & (a[:, 2] >= lo) & (a[:, 2] < hi))
        # Four equal-count bands in the published chart, fixed before consulting CT.
        order = np.lexsort((rows[available], cols[available]))
        for ic, group in enumerate(np.array_split(available[order], case["across_bins"])):
            if not len(group):
                continue
            idx = int(rng.choice(group))
            selected.append(
                {
                    "id": f"z{iz}-c{ic}",
                    "stratum_n": len(group),
                    "row_col": [int(rows[idx]), int(cols[idx])],
                    "first_xyz": a[idx].tolist(),
                    "second_xyz": b[idx].tolist(),
                    "distance": float(np.linalg.norm(b[idx] - a[idx])),
                }
            )
    return selected, {
        "first_mesh_nodes": len(a),
        "eligible_pairs": geometric_n,
        "pairs_inside_both_registrations": geometrically_inside,
        "sites": len(selected),
    }


def coordinates(site, settings, transforms):
    depth, xyz = paired_density.sample_lines(
        np.asarray(site["first_xyz"]), np.asarray(site["second_xyz"]), settings
    )
    points = {"native": xyz}
    for version, transform in transforms.items():
        points[f"fine_{version}"] = paired_density.fixed_to_moving(xyz, transform)
    return depth, points


def expected_chunks(plans, case):
    keys = {"native": set(), "fine": set()}
    largest = 0
    for _, _, sample in plans:
        for name, xyz in sample.items():
            scan = "native" if name == "native" else "fine"
            zyx = xyz.reshape(-1, 3)[:, ::-1]
            dims = np.array(case[scan]["shape_zyx"])
            side = np.array(case[scan]["chunks"])
            lo = np.maximum(0, np.floor(zyx.min(0)).astype(int))
            hi = np.minimum(dims, np.floor(zyx.max(0)).astype(int) + 2)
            if np.any(hi <= lo):
                continue
            largest = max(largest, int(np.prod(hi - lo)))
            start, end = lo // side, (hi - 1) // side
            for z in range(start[0], end[0] + 1):
                for y in range(start[1], end[1] + 1):
                    keys[scan].update((z, y, x) for x in range(start[2], end[2] + 1))
    sizes = {
        scan: len(indices) * int(np.prod(case[scan]["chunks"])) for scan, indices in keys.items()
    }
    return {
        "unique_chunks": {s: len(v) for s, v in keys.items()},
        "maximum_bytes": sizes,
        "largest_sample_box_voxels": largest,
    }


def open_volume(root, record):
    expected = ct_sampling.ArraySpec(tuple(record["shape_zyx"]), tuple(record["chunks"]))
    if "path" in record:
        location = root / record["path"]
        if storage.sha256_file(location / ".zarray") != record["zarray_sha256"]:
            raise ValueError("local volume metadata changed")
        if ct_sampling.parse_zarray((location / ".zarray").read_bytes()) != expected:
            raise ValueError("local volume layout changed")

        def fetch(key):
            file = location.joinpath(*map(str, key))
            return file.read_bytes() if file.is_file() else None

        return ct_sampling.ChunkedVolume(expected, fetch, max_cached_chunks=16, workers=1)
    return ct_sampling.open_s3_volume(
        record["uri"],
        {"anon": True, "client_kwargs": {"region_name": "us-east-1"}},
        expected=expected,
        expected_zarray_sha256=record["zarray_sha256"],
        cache_dir=root / "cache" / "ct_cache",
        max_cached_chunks=32,
        prefetch_workers=3,
    )


def write_json(path, value):
    with NamedTemporaryFile(
        dir=path.parent, suffix=".tmp", mode="w", encoding="utf-8", delete=False
    ) as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")
        name = Path(f.name)
    name.replace(path)


def run(case, settings, root, output, geometry_only, provenance):
    transforms = {k: read_transform(root, rec) for k, rec in case["transforms"].items()}
    sites, counts = plan_sites(case, root, settings, transforms)
    plans = [(site, *coordinates(site, settings, transforms)) for site in sites]
    evidence = {
        "case": case["scroll_id"],
        "provenance": provenance,
        "geometry": counts,
        "read_bound": expected_chunks(plans, case),
        "sites": sites,
    }
    output.mkdir(parents=True, exist_ok=True)
    geometry_path = output / "geometry.json"
    if geometry_path.exists() and json.loads(geometry_path.read_bytes()) != evidence:
        raise ValueError("this run ID already contains a different acquisition plan")
    write_json(geometry_path, evidence)
    if geometry_only:
        return evidence
    captured = {}
    observations = {}
    with ExitStack() as stack:
        volumes = {s: stack.enter_context(open_volume(root, case[s])) for s in ("native", "fine")}
        for site, depth, points in plans:
            site_id = site["id"]
            captured[f"{site_id}_depth"] = depth
            readings = {}
            for name, xyz in points.items():
                volume = volumes["native" if name == "native" else "fine"]
                values, valid = ct_sampling.sample_trilinear(
                    volume, *np.moveaxis(xyz, -1, 0), with_support=True, device="cpu"
                )
                readings[name] = values, valid
                captured[f"{site_id}_{name}"] = values
                captured[f"{site_id}_{name}_support"] = valid
            observations[site_id] = paired_density.evaluate_lines(
                depth, site["distance"], readings, settings
            )
        inputs = {s: v.inventory() for s, v in volumes.items()}
    with NamedTemporaryFile(dir=output, suffix=".npz", delete=False) as f:
        np.savez_compressed(f, **captured)
        staged = Path(f.name)
    staged.replace(output / "profiles.npz")
    valid_sites = [r for r in observations.values() if r["valid"]]
    totals = {
        str(sigma): {
            str(shift): dict(
                Counter(r["outcomes"][str(sigma)][str(shift)]["agreement"] for r in valid_sites)
            )
            for shift in settings["pair_shifts_vox"]
        }
        for sigma in settings["sigma_vox"]
    }
    primary = totals[str(settings["primary_sigma_vox"])]["0"]
    if not valid_sites:
        verdict = "NO_JOINTLY_MEASURED_SITES"
    elif primary.get("two_bands", 0):
        verdict = "SEPARATE_DENSITY_BANDS_OBSERVED"
    else:
        verdict = "NO_PAIRED_BANDS_AT_PRIMARY_SCALE"
    report = {
        **evidence,
        "profiles_sha256": storage.sha256_file(output / "profiles.npz"),
        "valid_sites": len(valid_sites),
        "agreement_counts": totals,
        "verdict": verdict,
        "observations": observations,
        "ct_chunk_inventories": inputs,
    }
    write_json(output / "result.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, default=SPEC)
    parser.add_argument("--case", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--geometry-only", action="store_true")
    args = parser.parse_args(argv)
    if not args.run_id or Path(args.run_id).name != args.run_id or args.run_id in {".", ".."}:
        parser.error("run-id must be a single directory name")
    spec = benchmark.load_json_strict(args.spec)
    if Path(args.case).name != args.case or args.case in {".", ".."}:
        parser.error("case must be a single directory name")
    case = spec["cases"][args.case]
    provenance = {"spec_sha256": benchmark.canonical_sha256(spec)}
    if case["scroll_id"] == "PHerc0841":
        bundle = retrieval_eval.load_verified_eval_spec_bundle(args.spec, require_freeze=True)
        state = retrieval_eval.git_eval_spec_state(args.spec)
        code = spec["approved_code_sha256"]
        if (
            state["state"] != "committed"
            or retrieval_eval.retrieval_code_digests(REPO, sorted(code)) != code
        ):
            raise ValueError("target requires the committed protocol and its exact source files")
        for rel, expected in spec["prior_freezes"].items():
            freeze = json.loads((REPO / rel).read_bytes())
            if freeze["freeze_digest"] != expected:
                raise ValueError(f"prior freeze does not match: {rel}")
            body = {k: v for k, v in freeze.items() if k != "freeze_digest"}
            if benchmark.canonical_sha256(body) != expected:
                raise ValueError(f"prior freeze body changed: {rel}")
            for filename, digest in freeze["files"].items():
                if (
                    benchmark.canonical_sha256(
                        benchmark.load_json_strict((REPO / rel).parent / filename)
                    )
                    != digest
                ):
                    raise ValueError(f"prior frozen file changed: {filename}")
        provenance.update(freeze_digest=bundle["freeze_digest"], commit=state["head"])
    root = storage.load_storage_config().data_root
    report = run(
        case,
        spec["profile"],
        root,
        root / "outputs" / args.run_id / args.case,
        args.geometry_only,
        provenance,
    )
    status = report.get("verdict", "GEOMETRY_ONLY")
    print(f"{status}: {report['geometry']}; {report['read_bound']}")
    return report


if __name__ == "__main__":
    main()
