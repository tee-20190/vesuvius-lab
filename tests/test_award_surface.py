import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
import tifffile

from vesuvius_lab import award_surface as surface


def test_streamed_spacing_and_native_indices():
    rows, cols = np.indices((19, 7))
    axes = [100.0 + cols * 3, 100.0 + rows * 3, np.full(rows.shape, 100.0)]
    axes[2][8, 2] = np.nan
    candidate = [a.astype("f4") for a in axes]
    step, count, edges = surface.native_spacing(candidate)
    assert (step, count, edges) == (3, 132, 112)
    coords, nodes = surface.local_vertices(candidate, [106, 124, 99], [109, 127, 101])
    assert nodes.tolist() == [[8, 3], [9, 2], [9, 3]]
    assert coords[:, :2].tolist() == [[109, 124], [106, 127], [109, 127]]


def test_committed_surface_study_to_final_verdict(tmp_path):
    checkout = Path(os.environ.get("VESUVIUS_HERCULEX_DIR", ""))
    if not (checkout / "calibration/bench/nearest.py").is_file():
        pytest.skip(
            "This integration test needs the pinned HerculeX checkout in VESUVIUS_HERCULEX_DIR"
        )
    registry = tmp_path / "registry"
    registry.mkdir()

    def git(*args):
        subprocess.run(["git", "-C", str(registry), *args], check=True, capture_output=True)

    ref = tmp_path / "ref"
    ref.mkdir()
    rows, cols = np.indices((18, 8))
    for name, a in zip("xyz", (100 + cols * 2, 100 + rows * 2, np.full_like(rows, 100))):
        tifffile.imwrite(ref / f"{name}.tif", a.astype(np.float32))
    hashes = {f"{a}.tif": surface.file_hash(ref / f"{a}.tif") for a in "xyz"}
    geometry = {
        "voxel_um": 10,
        "depth_um": 40,
        "lateral_step_fraction": 0.75,
        "neighbors": 8,
        "shifts_um": [-160, -80, 0, 80, 160],
        "primary_nulls_um": [-80, 80],
        "max_native_spread": 4,
    }
    manifest = {
        "name": "synthetic plane",
        "reference": {"sha256": hashes},
        "candidate": {"sha256": hashes},
        "upstream_nearest_sha256_lf": "ffd5464f95ac3a395b61f95f5ba9f53bd1af2c7496b100cca993d102e0d9273e",
        "geometry": geometry,
    }
    (registry / "manifest.json").write_text(json.dumps(manifest), encoding="utf8")
    seal = {"manifest_sha256": surface.benchmark.canonical_sha256(manifest), "source_sha256_lf": {}}
    for mod in (surface, surface.benchmark, surface.registration, surface.tifxyz):
        path = Path(mod.__file__)
        seal["source_sha256_lf"][path.name] = surface.file_hash(path, source=True)
    (registry / "FREEZE.json").write_text(json.dumps(seal), encoding="utf8")
    git("init", "-q")
    git("add", "FREEZE.json", "manifest.json")
    git(
        "-c",
        "user.name=fixture",
        "-c",
        "user.email=fixture@example.invalid",
        "commit",
        "-qm",
        "seal fixture",
    )
    out = tmp_path / "result.json"
    args = [
        "--study",
        str(registry),
        "--reference",
        str(ref),
        "--candidate",
        str(ref),
        "--output",
        str(out),
        "--upstream",
        str(checkout),
    ]
    assert surface.main(args) == 0
    result = json.loads(out.read_text(encoding="utf8"))
    assert result["verdict"] == "unshifted largest component exceeds both primary nulls"
    assert result["candidate"] == result["reference_self"]
    target = result["candidate"]["0"]
    assert (target["node_recall"], target["supported_quads"], target["components"]) == (1.0, 119, 1)
    assert target["largest_cm2"] == pytest.approx(119 * 4 * 1e-6)
    assert target["largest_native_bounds_rc_inclusive"] == [[0, 0], [17, 7]]
    assert all(not result["candidate"][str(s)]["matched_nodes"] for s in (-160, -80, 80, 160))
    adjacent = tmp_path / "adjacent"
    adjacent.mkdir()
    for axis in "xyz":
        values = tifffile.imread(ref / f"{axis}.tif")
        tifffile.imwrite(adjacent / f"{axis}.tif", values - 8 if axis == "z" else values)
    adjacent_hashes = {f"{a}.tif": surface.file_hash(adjacent / f"{a}.tif") for a in "xyz"}
    control = surface.evaluate(
        {**manifest, "candidate": {"sha256": adjacent_hashes}}, ref, adjacent, checkout
    )
    assert control["candidate"]["0"]["matched_nodes"] == 0
    assert control["candidate"]["80"]["largest_cm2"] == pytest.approx(target["largest_cm2"])
    assert control["verdict"] == "no unshifted supported area"
    with (ref / "x.tif").open("ab") as f:
        f.write(b"changed bytes")
    with pytest.raises(ValueError, match="Coordinate hash mismatch"):
        surface.main(args)
    (registry / "FREEZE.json").write_text("{}", encoding="utf8")
    with pytest.raises(ValueError, match="committed"):
        surface.main(args)
