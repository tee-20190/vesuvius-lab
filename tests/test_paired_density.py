"""Run the paired-surface entry point from two real-format synthetic CT stores to final verdict."""

from __future__ import annotations

import hashlib
import json
import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from vesuvius_lab import paired_density, storage, tifxyz

REPO = Path(__file__).resolve().parents[1]
RUN = runpy.run_path(str(REPO / "scripts" / "u5_paired_density.py"))["main"]


def write_volume(root, name, density):
    path = root / name
    path.mkdir()
    side = 16
    meta = {
        "zarr_format": 2,
        "dtype": "|u1",
        "shape": list(density.shape),
        "chunks": [side] * 3,
        "filters": None,
        "compressor": None,
        "fill_value": 0,
        "order": "C",
        "dimension_separator": "/",
    }
    buf = json.dumps(meta).encode()
    (path / ".zarray").write_bytes(buf)
    for z, y, x in np.ndindex(*(n // side for n in density.shape)):
        dest = path / str(z) / str(y) / str(x)
        dest.parent.mkdir(parents=True, exist_ok=True)
        small = density[
            z * side : (z + 1) * side, y * side : (y + 1) * side, x * side : (x + 1) * side
        ]
        dest.write_bytes(small.tobytes())
    return {
        "path": name,
        "shape_zyx": list(density.shape),
        "chunks": [side] * 3,
        "zarray_sha256": hashlib.sha256(buf).hexdigest(),
    }


def fixture(root, two_bands=True):
    profile = json.loads((REPO / "configs/studies/u5_paired_density/spec.json").read_bytes())[
        "profile"
    ]
    z, y = np.mgrid[16:44:3, 16:44:3]
    meshes = []
    for name, x in (("a", 24), ("b", 34)):
        xyz = np.stack((np.full_like(z, x), y, z)).astype(np.float32)
        v = np.ones(z.shape, dtype=bool)
        meta = {"format": "tifxyz", "scale": [1 / 3, 1 / 3], "stride": 3}
        hashes = tifxyz.write_tifxyz(root / name, tifxyz.Tifxyz(xyz, v, 3.0, meta))
        meshes.append({"path": name, "sha256": hashes})
    axis = np.arange(64)
    line = 30 + 150 * np.exp(-0.5 * ((axis - 24) / 1.2) ** 2)
    if two_bands:
        line += 145 * np.exp(-0.5 * ((axis - 34) / 1.2) ** 2)
    volume = np.broadcast_to(np.rint(line).astype(np.uint8), (64, 64, 64))
    transforms = {}
    for revision in ("r1", "r2"):
        path = root / (revision + ".json")
        d = {"transformation_matrix": np.eye(4)[:3].tolist()}
        if revision == "r2":
            inverse = {
                "centre": [0, 0, 0],
                "scale": 64,
                "control_points": [[0, 0, 0]],
                "weights": [[0, 0, 0]],
                "affine": np.zeros((4, 3)).tolist(),
            }
            d["deformation"] = {"model": "thin-plate-spline", "kernel": "-r", "inverse": inverse}
        path.write_text(json.dumps(d), encoding="utf-8")
        transforms[revision] = {"path": path.name, "sha256": storage.sha256_file(path)}
    case = {
        "scroll_id": "synthetic",
        "first": meshes[0],
        "second": meshes[1],
        "z_range": [16, 46],
        "z_bins": 2,
        "across_bins": 2,
        "seed": 841139,
        "fine_bounds_margin_vox": 1,
        "transforms": transforms,
        "native": write_volume(root, "native", volume),
        "fine": write_volume(root, "fine", volume),
    }
    spec = root / "spec.json"
    spec.write_text(
        json.dumps({"spec_id": "synthetic-pair", "profile": profile, "cases": {"fixture": case}}),
        encoding="utf-8",
    )
    return spec


@pytest.mark.parametrize(
    "two_bands, expected",
    [(True, "SEPARATE_DENSITY_BANDS_OBSERVED"), (False, "NO_PAIRED_BANDS_AT_PRIMARY_SCALE")],
)
def test_entry_point(tmp_path, monkeypatch, two_bands, expected):
    spec = fixture(tmp_path, two_bands)
    monkeypatch.setattr(storage, "load_storage_config", lambda: SimpleNamespace(data_root=tmp_path))
    argv = ["--spec", str(spec), "--case", "fixture", "--run-id", "paired"]
    geometry = RUN([*argv, "--geometry-only"])
    assert geometry["geometry"]["sites"] == 4
    assert not (tmp_path / "outputs/paired/fixture/result.json").exists()
    report = RUN(argv)
    assert report["verdict"] == expected
    assert report["valid_sites"] == 4
    expected_state = "two_bands" if two_bands else "first_only"
    assert report["agreement_counts"]["3"]["0"] == {expected_state: 4}
    assert report["agreement_counts"]["3"]["6"].get("two_bands", 0) == 0
    assert (
        json.loads((tmp_path / "outputs/paired/fixture/result.json").read_bytes())["verdict"]
        == expected
    )


def test_missing_ct_has_no_density_verdict(tmp_path, monkeypatch):
    spec = fixture(tmp_path)
    monkeypatch.setattr(storage, "load_storage_config", lambda: SimpleNamespace(data_root=tmp_path))
    # Keep array metadata. Remove only these test-fixture chunks from the independently sampled acquisition.
    for chunk in (tmp_path / "fine").glob("*/*/*"):
        chunk.unlink()
    result = RUN(["--spec", str(spec), "--case", "fixture", "--run-id", "missing"])
    assert result["verdict"] == "NO_JOINTLY_MEASURED_SITES"
    assert result["valid_sites"] == 0


def test_official_inverse_spline_uses_fixed_frame_and_inverse_coefficients():
    t = {
        "transformation_matrix": [[2, 0, 0, 12], [0, 2, 0, 10], [0, 0, 2, 8]],
        "deformation": {
            "model": "thin-plate-spline",
            "kernel": "-r",
            "inverse": {
                "centre": [0, 0, 0],
                "scale": 2,
                "control_points": [[0, 0, 0]],
                "weights": [[1, 0, 0]],
                "affine": [[2, 1, 0], [0, 0, 1], [0, 0, 0], [0, 0, 0]],
            },
        },
    }
    result = paired_density.fixed_to_moving(np.array([[12.0, 10.0, 8.0]]), t)
    expected = [2 - np.linalg.norm([6, 5, 4]), 1, 6]
    np.testing.assert_allclose(result[0], expected)
