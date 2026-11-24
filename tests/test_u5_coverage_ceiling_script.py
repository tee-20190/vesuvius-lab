"""``scripts/u5_coverage_ceiling.py`` end to end on a synthetic export (no S3, no git, no CT)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import tarfile
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from synthetic import plane_mesh

from vesuvius_lab import coverage_ceiling as cc
from vesuvius_lab import retrieval_eval, tifxyz
from vesuvius_lab.retrieval_eval import ReferenceSegmentGT

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "u5_coverage_ceiling.py"
V3_SPEC = REPO_ROOT / "configs" / "evals" / "pherc0841_u5_v3" / "spec.json"
REAL_SEGMENTS = (
    "20260220213127-w00",
    "20260220214732-auto_grown_20260220144552896",
    "20260221022814-auto_grown_20260220174252405",
)


@pytest.fixture(scope="module")
def script() -> ModuleType:
    module_spec = importlib.util.spec_from_file_location("u5_coverage_ceiling", SCRIPT_PATH)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module


def synthetic_run(script: ModuleType, tmp_path: Path, monkeypatch, *, drop: str | None = None):
    """Three flat reference sheets inside the U5 z range, one aligned piece on each."""
    v3 = json.loads(V3_SPEC.read_text(encoding="utf-8"))
    z0 = v3["u5_z_range"][0] + 500.0
    references, entries = [], []
    export = tmp_path / "export"
    for k, long_id in enumerate(REAL_SEGMENTS):
        origin = (500.0, 1000.0 + 1000.0 * k, z0)
        mesh = plane_mesh(9, 9, 20.0, origin=origin)
        mask = np.zeros(mesh.pixel_shape, dtype=bool)
        for c0 in (10, 60, 110):  # three patches, labelled 1..3 left to right
            mask[20:50, c0 : c0 + 30] = True
        references.append(ReferenceSegmentGT(long_id, mesh, np.zeros_like(mask), mask))
        fitted = plane_mesh(11, 11, 16.0, origin=(origin[0] + 2.0, origin[1], origin[2]))
        name = f"piece-{k:04d}"
        tifxyz.write_tifxyz(export / "meshes" / "sampling" / name, fitted)
        entries.append(
            {
                "piece": name,
                "nominal_readable_cm2": 1.0,
                "approx_area_cm2": 1.0,
                "locked_core_cm2": 1.0,
                "content_sha256": tifxyz.content_sha256(fitted),
            }
        )
    marker = {
        "sample_id": v3["target"]["scroll_id"],
        "volume_id": v3["target"]["volume_id"],
        "unit": v3["target"]["unit"],
        "exported_count": len(entries),
        "pieces": entries,
    }
    (export / "fit").mkdir()
    marker_bytes = json.dumps(marker).encode("utf-8")
    (export / "fit" / "unit_export_done.json").write_bytes(marker_bytes)
    archive = tmp_path / "export.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for path in sorted(export.rglob("*")):
            relative = path.relative_to(export).as_posix()
            if path.is_file() and (drop is None or f"/{drop}/" not in f"/{relative}"):
                tar.add(path, arcname=relative)

    prereg_dir = tmp_path / "prereg"
    prereg_dir.mkdir()
    v3_freeze = json.loads((V3_SPEC.parent / "FREEZE.json").read_text(encoding="utf-8"))
    prereg = {
        "spec_id": "synthetic_ceiling",
        "target": v3["target"],
        "binds": {
            "eval_spec_path": V3_SPEC.relative_to(REPO_ROOT).as_posix(),
            "eval_spec_freeze_digest": v3_freeze["freeze_digest"],
            "export_archive_path": str(archive),
            "export_archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
            "export_marker_sha256": hashlib.sha256(marker_bytes).hexdigest(),
            "export_piece_count": len(entries),
            "ceiling_code_sha256": retrieval_eval.retrieval_code_digests(
                REPO_ROOT, script.CEILING_CODE_FILES
            ),
        },
        "decision_rule": {"FLOORS_REACHABLE": "synthetic"},
    }
    prereg_path = prereg_dir / "prereg.json"
    prereg_path.write_text(json.dumps(prereg), encoding="utf-8")
    (prereg_dir / "FREEZE.json").write_text(
        json.dumps(retrieval_eval.build_eval_spec_freeze(prereg_path)), encoding="utf-8"
    )
    monkeypatch.setattr(script.storage, "check_disk_guards", lambda config: {"ok": True})
    monkeypatch.setattr(
        script.storage, "load_storage_config", lambda: SimpleNamespace(data_root=tmp_path / "data")
    )
    calls: list[Path] = []

    def load_references(ref_specs, cache_root, volume_id):
        calls.append(cache_root)
        assert [s["long_id"] for s in ref_specs] == list(REAL_SEGMENTS)
        return references, {"synthetic": True}

    return prereg_path, load_references, calls


def test_script_runs_end_to_end_on_a_synthetic_export(script, tmp_path, monkeypatch) -> None:
    prereg_path, load_references, calls = synthetic_run(script, tmp_path, monkeypatch)
    out = tmp_path / "out"
    argv = ["--prereg", str(prereg_path), "--out-dir", str(out), "--run-id", "t1"]

    with pytest.raises(script.CeilingRefused, match="not committed"):
        script.main(argv, load_references=load_references)
    assert not calls and not out.exists()  # refused before any reference or output

    assert script.main([*argv, "--exploratory"], load_references=load_references) == 0
    result = json.loads((out / "t1" / "result.json").read_text(encoding="utf-8"))
    assert result["registered"] is False
    assert result["verdict"]["verdict"] == cc.REACHABLE
    assert len(result["verdict"]["checks"]) == 7  # whole sheet, pooled supervision, five patches
    assert result["pieces"]["listed"] == result["pieces"]["streamed"] == 3
    assert result["inputs"]["export_pieces_verified"] == 3
    assert result["ceiling"]["whole_u5_sheet_coverage"] == pytest.approx(1.0, abs=1e-3)
    assert result["protocol"]["max_distance_vox"] == 8.0
    assert result["protocol"]["min_matched_px"] == 500
    assert (out / "t1" / "RESULT.md").read_text(encoding="utf-8").startswith("# U5 coverage ceiling")
    pieces = json.loads((out / "t1" / "pieces.json").read_text(encoding="utf-8"))
    assert {p["piece"] for p in pieces} == {"piece-0000", "piece-0001", "piece-0002"}
    with np.load(out / "t1" / "coverage_canvases.npz") as canvases:
        assert canvases["covered_0"].shape == (161, 161)

    with pytest.raises(script.CeilingRefused, match="already exists"):
        script.main([*argv, "--exploratory"], load_references=load_references)


def test_script_refuses_inputs_that_do_not_match_the_registration(script, tmp_path, monkeypatch) -> None:
    prereg_path, load_references, _ = synthetic_run(script, tmp_path, monkeypatch)
    argv = ["--prereg", str(prereg_path), "--out-dir", str(tmp_path / "out"), "--exploratory"]

    other = tmp_path / "other.tar.gz"
    with tarfile.open(other, "w:gz") as tar:
        tar.add(prereg_path, arcname="fit/unit_export_done.json")
    with pytest.raises(script.CeilingRefused, match="export archive"):
        script.main([*argv, "--export-archive", str(other)], load_references=load_references)

    # Editing the registration breaks its seal.
    prereg = json.loads(prereg_path.read_text(encoding="utf-8"))
    prereg["binds"]["export_piece_count"] = 2
    prereg_path.write_text(json.dumps(prereg), encoding="utf-8")
    with pytest.raises(ValueError, match=r"FREEZE\.json mismatch"):
        script.main(argv, load_references=load_references)


def test_script_refuses_an_archive_missing_a_listed_mesh(script, tmp_path, monkeypatch) -> None:
    prereg_path, load_references, _ = synthetic_run(script, tmp_path, monkeypatch, drop="piece-0001")
    argv = ["--prereg", str(prereg_path), "--out-dir", str(tmp_path / "out"), "--exploratory"]
    with pytest.raises(script.CeilingRefused, match="missing from the archive"):
        script.main(argv, load_references=load_references)


def test_protocol_is_read_from_the_frozen_spec(script) -> None:
    v3 = json.loads(V3_SPEC.read_text(encoding="utf-8"))
    assert script.protocol_of(v3) == {
        "z_range": (14208.0, 17024.0),
        "max_distance_vox": 8.0,
        "max_cell_spread": 4.0,
        "normal_convention": "col_cross_row",
        "pixel_convention": "node",
        "min_piece_area_cm2": 0.1,
        "min_matched_px": 500,
        "bbox_pad_vox": 16.0,
    }
