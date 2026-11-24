"""CPU-only unit tests for Step 3 hunt resilience, multi-z-band selection, and dry-run."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from PIL import Image

from vesuvius_lab import hunt_state, tifxyz

REPO_ROOT = Path(__file__).resolve().parents[1]
HUNT_SCRIPT = REPO_ROOT / "scripts" / "colab_hunt_scroll.py"
SCRIPTS_DIR = REPO_ROOT / "scripts"


@pytest.fixture(scope="module")
def hunt_runner() -> ModuleType:
    added_baseline = False
    if "colab_blackwell_baseline" not in sys.modules:
        bspec = importlib.util.spec_from_file_location(
            "colab_blackwell_baseline", SCRIPTS_DIR / "colab_blackwell_baseline.py"
        )
        bmod = importlib.util.module_from_spec(bspec)
        bspec.loader.exec_module(bmod)
        sys.modules["colab_blackwell_baseline"] = bmod
        added_baseline = True
    try:
        spec = importlib.util.spec_from_file_location("colab_hunt_scroll", HUNT_SCRIPT)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        if added_baseline:
            sys.modules.pop("colab_blackwell_baseline", None)


def _write_piece(folder: Path, z_val: float = 4350.0) -> tuple[Path, str]:
    yy, xx = np.meshgrid(np.arange(6, dtype=np.float32), np.arange(6, dtype=np.float32), indexing="ij")
    xyz = np.stack([500.0 + xx * 20, 600.0 + yy * 20, np.full_like(xx, z_val)], axis=0)
    valid = np.ones((6, 6), dtype=bool)
    quality = np.ones((6, 6), dtype=np.uint8)
    meta = {"format": "tifxyz", "scale": [0.05, 0.05], "stride": 20, "piece": folder.name}
    mesh = tifxyz.Tifxyz(xyz=xyz, valid=valid, stride=20.0, meta=meta, quality=quality)
    tifxyz.write_tifxyz(folder, mesh)
    loaded = tifxyz.load_verified(folder, tifxyz.folder_sha256(folder))
    return folder, loaded.content_sha256


def test_parse_z_centers_validation_and_dedup():
    assert hunt_state.parse_z_centers(None, None) == [None]
    assert hunt_state.parse_z_centers(4350, None) == [4350]
    assert hunt_state.parse_z_centers(None, "4350, 7500, 4350, 9980") == [4350, 7500, 9980]
    with pytest.raises(ValueError, match="not both"):
        hunt_state.parse_z_centers(4350, "4350,7500")
    with pytest.raises(ValueError, match="non-negative"):
        hunt_state.parse_z_centers(-10, None)
    with pytest.raises(ValueError, match="Invalid integer"):
        hunt_state.parse_z_centers(None, "4350,abc")


def test_herculex_cell_plane_unit_selection_and_existing_mix():
    # Exact PHerc0846A / PHerc0139 level-1 cell_planes (1 cell plane = 8 * 2^1 = 16 native Z vox)
    units = [
        {"name": "rows-0000-0012", "level": 1, "planes": [2, 184], "done": True},
        {"name": "rows-0011-0023", "level": 1, "planes": [184, 360], "done": False},
        {"name": "rows-0022-0034", "level": 1, "planes": [360, 536], "done": False},
        {"name": "rows-0033-0045", "level": 1, "planes": [536, 712], "done": False},
    ]
    z0, z1 = hunt_state.herculex_unit_native_z_bounds(units[1])
    assert (z0, z1) == (2944.0, 5760.0)

    # Even though rows-0000-0012 is already done=True, z_target=4350 MUST select rows-0011-0023!
    chosen_u1 = hunt_state.select_herculex_unit(units, 4350)
    assert chosen_u1["name"] == "rows-0011-0023"
    assert chosen_u1["native_z_center"] == pytest.approx(4352.0)

    # z_target=7500 selects U2 (rows-0022-0034: [5760, 8576], mid=7168)
    chosen_u2 = hunt_state.select_herculex_unit(units, 7500)
    assert chosen_u2["name"] == "rows-0022-0034"

    # z_target=None selects middle unit
    chosen_mid = hunt_state.select_herculex_unit(units, None)
    assert chosen_mid["name"] == "rows-0022-0034"

    # Fallback from rows-XXXX-YYYY name when planes is absent
    name_only = {"name": "rows-0011-0023", "level": 1}
    assert hunt_state.herculex_unit_native_z_bounds(name_only) == (2816.0, 5888.0)


def test_stage_checkpoint_store_roundtrip_and_invalidation(tmp_path: Path):
    unit_dir = tmp_path / "unit_u1"
    pdir, sha = _write_piece(unit_dir / "meshes" / "sampling" / "piece-0001")
    fp_a = hunt_state.compute_stage_fingerprint({"stage": "A", "models": ["argus_v3"]})
    fp_b = hunt_state.compute_stage_fingerprint({"stage": "B", "shifts": [-2, 0, 2]})
    store = hunt_state.StageCheckpointStore(unit_dir, stage_a_fingerprint=fp_a, stage_b_fingerprint=fp_b)

    # 1. Unit export checkpoint verifies every exported mesh SHA-256
    exported = [{"piece": "piece-0001", "folder": str(pdir), "content_sha256": sha}]
    store.save_unit_export(
        sample_id="PHerc0846A", volume_id="20250728152254", unit_name="rows-0011-0023", z_target=4350, exported=exported
    )
    loaded = store.load_unit_export_if_valid(sample_id="PHerc0846A", volume_id="20250728152254")
    assert loaded is not None and loaded[0] == "rows-0011-0023" and len(loaded[1]) == 1

    # Wrong scroll/volume refuses reuse
    assert store.load_unit_export_if_valid(sample_id="PHerc0175A", volume_id="20250521115057") is None

    # 2. Stage A checkpoint roundtrips and invalidates on fingerprint or mesh hash mismatch
    store.save_stage_a("piece-0001", sha, {"skipped": False, "stage_a_score": 42.5})
    assert store.load_stage_a("piece-0001", sha) == {"skipped": False, "stage_a_score": 42.5}
    assert store.load_stage_a("piece-0001", "0" * 64) is None

    store_diff_a = hunt_state.StageCheckpointStore(
        unit_dir, stage_a_fingerprint="different", stage_b_fingerprint=fp_b
    )
    assert store_diff_a.load_stage_a("piece-0001", sha) is None

    # 3. Stage B checkpoint verifies cached strip PNG exists and invalidates on shift/config change
    strip_p = store.strip_cache_path("cand_01")
    Image.fromarray(np.zeros((32, 64, 3), dtype=np.uint8)).save(strip_p)
    cands = [{"candidate_id": "cand_01", "score": 77.0, "cached_strip_path": str(strip_p)}]
    store.save_stage_b("piece-0001", sha, cands)
    assert store.load_stage_b("piece-0001", sha) == cands

    # Different Stage B config fingerprint (e.g. toggling --include-v8in) invalidates Stage B only
    store_diff_b = hunt_state.StageCheckpointStore(
        unit_dir, stage_a_fingerprint=fp_a, stage_b_fingerprint="changed_shifts"
    )
    assert store_diff_b.load_stage_a("piece-0001", sha) is not None
    assert store_diff_b.load_stage_b("piece-0001", sha) is None

    # Deleting a cached strip PNG invalidates Stage B so it cleanly regenerates
    strip_p.unlink()
    assert store.load_stage_b("piece-0001", sha) is None

    # Tampering a mesh file invalidates unit export checkpoint
    (pdir / "meta.json").write_text("{broken", encoding="utf-8")
    assert store.load_unit_export_if_valid(sample_id="PHerc0846A", volume_id="20250728152254") is None


def test_nvrtc_compat_discovery_and_missing_venv(tmp_path: Path):
    # Gracefully reports not applied when HerculeX venv is absent
    res = hunt_state.align_herculex_nvrtc_to_system(tmp_path / "no_hx")
    assert res["applied"] is False

    # Finds system NVRTC pair in mock CUDA directory and computes exact sonames (#38)
    sys_cuda = tmp_path / "cuda" / "lib64"
    sys_cuda.mkdir(parents=True)
    (sys_cuda / "libnvrtc.so.13.0.48").write_bytes(b"sys-nvrtc")
    (sys_cuda / "libnvrtc-builtins.so.13.0.48").write_bytes(b"sys-builtins")
    found = hunt_state.find_system_nvrtc([sys_cuda])
    assert found is not None
    assert found[0].name == "libnvrtc.so.13.0.48" and found[1].name == "libnvrtc-builtins.so.13.0.48"
    assert hunt_state._nvrtc_sonames("libnvrtc.so.13.0.48") == ["libnvrtc.so.13.0.48", "libnvrtc.so.13"]
    assert hunt_state._nvrtc_sonames("libnvrtc-builtins.so.13.0.48") == [
        "libnvrtc-builtins.so.13.0.48",
        "libnvrtc-builtins.so.13.0",
    ]

    assert hunt_state._canonical_nvrtc_soname("libnvrtc.so.13.0.48") == "libnvrtc.so.13"
    assert hunt_state._canonical_nvrtc_soname("libnvrtc-builtins.so.13.0.48") == "libnvrtc-builtins.so.13.0"

    # On POSIX (or Windows with Developer Mode symlinks), verify backups go OUTSIDE lib_dir
    # (zero *.wheel.bak left inside nvidia/cu13/lib!) and ONLY canonical sonames remain (#83)
    if os.name == "posix":
        hx = tmp_path / "HerculeX"
        for sub in ("nvidia/cu13/lib", "nvidia/cuda_nvrtc/lib"):
            wlib = hx / "runtime" / "python" / "lib" / "python3.11" / "site-packages" / sub
            wlib.mkdir(parents=True)
            (wlib / "libnvrtc.so.13").write_bytes(b"wheel-13.2")
            (wlib / "libnvrtc-builtins.so.13.2").write_bytes(b"wheel-builtins")
            (wlib / "libnvrtc.so.13.wheel.bak").write_bytes(b"stale-bak")
        out = hunt_state.align_herculex_nvrtc_to_system(hx, system_search_dirs=[sys_cuda])
        assert out["applied"] is True and len(out["lib_dirs"]) == 2
        cu13_dir = hx / "runtime" / "python" / "lib" / "python3.11" / "site-packages" / "nvidia" / "cu13" / "lib"
        remaining = sorted(p.name for p in cu13_dir.iterdir())
        assert remaining == ["libnvrtc-builtins.so.13.0", "libnvrtc.so.13"]
        assert (cu13_dir / "libnvrtc.so.13").is_symlink()
        assert (cu13_dir / "libnvrtc-builtins.so.13.0").is_symlink()
        assert (cu13_dir.parent / ".nvrtc_wheel_backup" / "libnvrtc.so.13").is_file()


def test_collect_run_provenance_captures_git_sha_and_checkpoints():
    prov = hunt_state.collect_run_provenance(
        REPO_ROOT, checkpoint_sha256s={"argus_v3": "ABCD" * 16}
    )
    assert len(prov["git_commit_sha"]) == 40
    assert isinstance(prov["git_dirty"], bool)
    assert prov["checkpoint_sha256s"] == {"argus_v3": "abcd" * 16}


def test_colab_hunt_scroll_dry_run_multi_z_and_conventions(
    hunt_runner: ModuleType, capsys: pytest.CaptureFixture[str]
):
    code = hunt_runner.main(
        [
            "--scroll",
            "PHerc0846A",
            "--track",
            "first_letters",
            "--z-centers",
            "4350,2500",
            "--depth-shifts",
            "-2,0,2",
            "--resume",
            "--dry-run",
        ]
    )
    assert code == 0
    assert "torch" not in sys.modules
    plan = json.loads(capsys.readouterr().out)
    assert plan["prize_validated"] is True
    assert plan["z_centers"] == [4350, 2500]
    assert plan["pixel_convention"] == "node"
    assert plan["normal_convention"] == "col_cross_row"
    assert plan["candidate_strip_panel_order"] == [
        "ct_mid",
        "hecate",
        "unet",
        "directional_consensus",
        "opposite_mean",
    ]
    assert plan["resume"] is True
    assert plan["stage_a_layers"] == 17 and plan["stage_b_layers"] == 28
    assert plan["prefetch_workers"] == 16
    assert plan["max_screen_pieces"] == 80
    assert "studio_softloss_20261023" not in plan["stage_b_deep_models"]

    # Optional --include-studio enables 4th family in Stage B & candidate strip order
    code_st = hunt_runner.main(
        [
            "--scroll",
            "PHerc0175A",
            "--track",
            "first_letters",
            "--z-center",
            "7168",
            "--include-studio",
            "--prefetch-workers",
            "8",
            "--max-screen-pieces",
            "32",
            "--dry-run",
        ]
    )
    assert code_st == 0
    assert "torch" not in sys.modules
    plan_st = json.loads(capsys.readouterr().out)
    assert plan_st["prefetch_workers"] == 8 and plan_st["max_screen_pieces"] == 32
    assert plan_st["stage_a_layers"] == 17 and plan_st["stage_b_layers"] == 24
    assert "studio_softloss_20261023" in plan_st["stage_b_deep_models"]
    assert plan_st["candidate_strip_panel_order"] == [
        "ct_mid",
        "hecate",
        "studio",
        "unet",
        "directional_consensus",
        "opposite_mean",
    ]

    # Invalid --prefetch-workers is rejected
    with pytest.raises(ValueError, match="--prefetch-workers"):
        hunt_runner.main(["--scroll", "PHerc0846A", "--prefetch-workers", "0", "--dry-run"])

    # Supplying both --z-center and --z-centers is rejected
    with pytest.raises(ValueError, match="not both"):
        hunt_runner.main(["--scroll", "PHerc0846A", "--z-center", "4350", "--z-centers", "4350,7500", "--dry-run"])

    # Claimed scroll is hard-blocked on first_letters track
    with pytest.raises(ValueError):
        hunt_runner.main(["--scroll", "PHerc0211", "--track", "first_letters", "--dry-run"])


def test_bug_c_locked_core_vs_nominal_area_and_3d_reconciliation():
    # Synthetic mesh with 16-node overlap margin and partial infill (quality=2) inside margins
    gh, gw, stride = 48, 48, 16.0
    yy, xx = np.meshgrid(np.arange(gh, dtype=np.float32), np.arange(gw, dtype=np.float32), indexing="ij")
    xyz = np.stack([1000.0 + xx * stride, 2000.0 + yy * stride, np.full_like(xx, 4350.0)], axis=0)
    valid = np.ones((gh, gw), dtype=bool)
    quality = np.full((gh, gw), 2, dtype=np.uint8)  # infill/margin quality=2
    # Owned core [8:40, 8:40] = 32x32 = 1024 nodes, half locked (quality=1)
    quality[8:40, 8:24] = 1
    mesh = tifxyz.Tifxyz(
        xyz=xyz,
        valid=valid,
        stride=stride,
        meta={"format": "tifxyz", "stride": stride, "overlap": [8, 8, 8, 8], "source": 28, "area_mm2": 11.49},
        quality=quality,
    )
    um = 9.362
    m = hunt_state.compute_piece_area_metrics(mesh, um, piece_name="piece-9000028")
    assert m["source_piece_id"] == "28"
    assert m["valid_nodes"] == 48 * 48
    assert m["locked_core_nodes"] == 32 * 16
    assert m["locked_core_cm2"] < m["nominal_readable_cm2"]
    node_cm2 = (um * stride * 1e-4) ** 2
    assert m["locked_core_cm2"] == pytest.approx(32 * 16 * node_cm2, abs=1e-3)
    assert m["nominal_readable_cm2"] == pytest.approx(48 * 48 * node_cm2, abs=1e-3)
    assert m["xyz_owned_locked_quads_cm2"] > 0.0
    assert m["xyz_owned_locked_quads_cm2"] < m["xyz_nominal_valid_quads_cm2"]
    assert m["herculex_recorded_core_cm2"] == pytest.approx(0.1149, abs=1e-4)

    # 3D reconciliation clusters sibling-block overlaps within distance_vox
    cands = [
        {"candidate_id": "c1", "piece": "p1", "source_piece_id": "28", "centroid_xyz_vox": [1000.0, 2000.0, 4350.0]},
        {"candidate_id": "c2", "piece": "p2", "source_piece_id": "28", "centroid_xyz_vox": [1050.0, 2030.0, 4360.0]},
        {"candidate_id": "c3", "piece": "p3", "source_piece_id": "99", "centroid_xyz_vox": [3000.0, 4000.0, 4350.0]},
    ]
    rec = hunt_state.reconcile_candidates_in_3d(cands, distance_vox=160.0)
    assert rec["total_candidates"] == 3
    assert rec["unique_3d_groups"] == 2
    assert rec["unique_source_pieces"] == 2
    assert rec["sibling_overlap_candidates"] == 1
    assert rec["groups"][0]["member_candidate_ids"] == ["c1", "c2"]


def test_production_stage_fingerprints_invalidate_legacy_v2_scores_while_reusing_mesh_export(
    tmp_path: Path,
):
    """Codex 65c2f48 regression: ranker v4 / support v2 invalidates stale v2 Stage A/B checkpoints."""
    from vesuvius_lab import hunter

    assert hunter.RANKER_SCORER_VERSION >= 4
    assert hunter.SUPPORT_RULE_VERSION >= 2

    unit_dir = tmp_path / "hunt_unit"
    pdir, sha = _write_piece(unit_dir / "meshes" / "sampling" / "piece-0001")

    legacy_a_fp = hunt_state.compute_stage_fingerprint(
        {
            "stage": "A",
            "scorer_version": 2,
            "scroll": "PHerc0846A",
            "volume": "20250728152254",
            "normal_convention": "col_cross_row",
            "pixel_convention": "node",
            "models": ["argus_v3", "argus_v3_ik_clean"],
        }
    )
    legacy_b_fp = hunt_state.compute_stage_fingerprint(
        {
            "stage": "B",
            "scorer_version": 2,
            "scroll": "PHerc0846A",
            "volume": "20250728152254",
            "normal_convention": "col_cross_row",
            "pixel_convention": "node",
            "shifts": [-2, 0, 2],
            "include_v8in": False,
            "include_studio": False,
            "hecate_stride": 32,
            "v8in_stride": 32,
            "studio_stride": 48,
        }
    )
    old_store = hunt_state.StageCheckpointStore(
        unit_dir, stage_a_fingerprint=legacy_a_fp, stage_b_fingerprint=legacy_b_fp
    )
    old_store.save_unit_export(
        sample_id="PHerc0846A",
        volume_id="20250728152254",
        unit_name="rows-0011-0023",
        z_target=4350,
        exported=[{"piece": "piece-0001", "folder": str(pdir), "content_sha256": sha}],
    )
    old_store.save_stage_a("piece-0001", sha, {"skipped": False, "stage_a_score": 88.0})
    strip_p = old_store.strip_cache_path("old_cand")
    Image.fromarray(np.zeros((16, 32, 3), dtype=np.uint8)).save(strip_p)
    old_store.save_stage_b("piece-0001", sha, [{"candidate_id": "old_cand", "score": 88.0, "cached_strip_path": str(strip_p)}])

    # Current production fingerprints use RANKER_SCORER_VERSION & SUPPORT_RULE_VERSION
    new_a_fp = hunt_state.compute_stage_fingerprint(
        {
            "stage": "A",
            "scorer_version": hunter.RANKER_SCORER_VERSION,
            "support_rule_version": hunter.SUPPORT_RULE_VERSION,
            "scroll": "PHerc0846A",
            "volume": "20250728152254",
            "normal_convention": "col_cross_row",
            "pixel_convention": "node",
            "models": ["argus_v3", "argus_v3_ik_clean"],
        }
    )
    new_b_fp = hunt_state.compute_stage_fingerprint(
        {
            "stage": "B",
            "scorer_version": hunter.RANKER_SCORER_VERSION,
            "support_rule_version": hunter.SUPPORT_RULE_VERSION,
            "scroll": "PHerc0846A",
            "volume": "20250728152254",
            "normal_convention": "col_cross_row",
            "pixel_convention": "node",
            "shifts": [-2, 0, 2],
            "include_v8in": False,
            "include_studio": False,
            "hecate_stride": 32,
            "v8in_stride": 32,
            "studio_stride": 48,
        }
    )
    assert new_a_fp != legacy_a_fp and new_b_fp != legacy_b_fp
    new_store = hunt_state.StageCheckpointStore(
        unit_dir, stage_a_fingerprint=new_a_fp, stage_b_fingerprint=new_b_fp
    )
    # Verified mesh export stays reusable while stale v2 Stage A and Stage B scores are invalidated!
    assert new_store.load_unit_export_if_valid(sample_id="PHerc0846A", volume_id="20250728152254") is not None
    assert new_store.load_stage_a("piece-0001", sha) is None
    assert new_store.load_stage_b("piece-0001", sha) is None
