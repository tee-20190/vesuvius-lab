"""Offline tests for ``scripts/colab_pipeline/run_rung1_diagnostics.py`` (Rung #1 LOSO Suite).

PyTorch-exercising tests run inside an isolated child interpreter when ``torch`` is not yet loaded
in the parent pytest process, preserving the repository's lazy-import contract verified by
``tests/test_stage1_runner.py`` (``"torch" not in sys.modules``).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "colab_pipeline" / "run_rung1_diagnostics.py"
_SUBPROC_ENV_FLAG = "_VESUVIUS_RUNG1_IN_SUBPROCESS"


def _load_rung1_module():
    spec = importlib.util.spec_from_file_location("run_rung1_diagnostics_testmod", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_rung1_diagnostics_testmod"] = mod
    spec.loader.exec_module(mod)
    return mod


def _run_torch_isolated(fn_name: str, *, tmp_path: Path) -> None:
    """Execute ``fn_name(tmp_path)`` on real PyTorch without polluting parent ``sys.modules['torch']``."""
    if os.environ.get(_SUBPROC_ENV_FLAG) == "1" or "torch" in sys.modules:
        globals()[fn_name](tmp_path)
        return

    if importlib.util.find_spec("torch") is None:
        pytest.skip("torch is not installed in this environment")

    script = (
        "import importlib.util, json, sys\n"
        "from pathlib import Path\n"
        f"mod_path = Path({json.dumps(str(Path(__file__).resolve()))})\n"
        "spec = importlib.util.spec_from_file_location('_rung1_subproc_test', mod_path)\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "sys.modules['_rung1_subproc_test'] = mod\n"
        "spec.loader.exec_module(mod)\n"
        f"getattr(mod, {json.dumps(fn_name)})(Path({json.dumps(str(tmp_path))}))\n"
    )
    env = dict(os.environ)
    env[_SUBPROC_ENV_FLAG] = "1"
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise AssertionError(
            f"Isolated PyTorch test {fn_name} failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )


@pytest.fixture(scope="module")
def rung1():
    return _load_rung1_module()


def test_rung1_hard_firewall_refuses_locked_scrolls_val_hns_and_blocked_models(rung1) -> None:
    """Confirm hard firewall refuses PHerc1447/0841/0846B, all 5 locked val-HN meshes, & blocked checkpoints."""
    for bad_scroll in ("PHerc1447", "PHerc0841", "PHerc0846A", "PHerc0846B", "PHerc0343P"):
        with pytest.raises(rung1.Rung1GuardError, match="REFUSED"):
            rung1.validate_rung1_input_firewall(scroll=bad_scroll, role="labeled")

    with pytest.raises(rung1.Rung1GuardError, match="2.4um rescan"):
        rung1.validate_rung1_input_firewall(
            scroll="PHerc1203", role="hard_neg_train", extra_texts=["20260319130212"]
        )

    with pytest.raises(rung1.Rung1GuardError, match="validation hard-negative split"):
        rung1.validate_rung1_input_firewall(scroll="PHerc0358", mesh="some_mesh", split="val", role="hard_neg_train")

    for locked_mesh in rung1.LOCKED_VAL_HN_MESHES:
        with pytest.raises(rung1.Rung1GuardError, match="locked validation HN mesh"):
            rung1.validate_rung1_input_firewall(
                scroll="PHerc0358", mesh=locked_mesh, split="train", role="hard_neg_train"
            )

    for bad_ckpt in (
        "YoussefMoNader/ink-8um-v8in-pherc1447-loo-w062",
        "paranke_ink_v1.pth",
        "Prodigle_0306B.pth",
        "scrollprize/dinovol_ps8_9.6um_101626",
        "scrollprize/dinovol_8um_ps192_102126",
        "scrollprize/g256_compassrope_qknorm_step_781000",
        "scrollprize/dinov2_ps8",
    ):
        with pytest.raises(rung1.Rung1GuardError):
            rung1.validate_rung1_checkpoint_firewall(bad_ckpt)

    # Renamed file with benign name but forbidden DinoVol v3 SHA-256 MUST still be refused unconditionally!
    with pytest.raises(rung1.Rung1GuardError):
        rung1.validate_rung1_checkpoint_firewall(
            "totally_innocent_weights.pt",
            expected_sha256="875306424046f69ac2767b1447ea99f9dbc6a9c7d28147d8a03ce0346e00dd77",
        )


def test_physics_features_angular_harmonics_polarity_and_monotone_veto_math(rung1) -> None:
    """Verify c2/c4 harmonic separation, 21z vs 25z gap tail, monotone bounds, & shuffled control collapse."""
    # 1. Angular harmonics c2 (uniaxial stripes) vs c4 (0/90 deg orthogonal fiber grid)
    y_grid, x_grid = np.meshgrid(np.arange(32, dtype=np.float64), np.arange(32, dtype=np.float64), indexing="ij")
    uniaxial = np.cos(2.0 * np.pi * y_grid / 10.0)
    c2_u, _c4_u = rung1.compute_angular_harmonics_c2_c4(uniaxial)
    assert c2_u > 0.85

    ortho_weave = np.cos(2.0 * np.pi * y_grid / 10.0) + np.cos(2.0 * np.pi * x_grid / 10.0)
    c2_o, c4_o = rung1.compute_angular_harmonics_c2_c4(ortho_weave)
    assert c4_o > 0.75 and c2_o < 0.15

    # 2. Polarity audit & 21z vs 25z extended (+8..+10) air-gap coverage
    rng = np.random.default_rng(11)
    for z_len, exp_tail_ok in ((21, False), (25, True)):
        stack = rng.normal(70.0, 4.0, size=(z_len, 96, 96)).astype(np.float32)
        pk = (z_len // 2) + 1  # realistic +1-slice peak offset: 21z covers +8..+9 (clips +10); 25z covers +10
        stack[pk - 1] += 20.0
        stack[pk] += 45.0  # papyrus peak
        stack[pk + 1] += 20.0
        stack[pk + 3 : min(z_len, pk + 9)] -= 25.0  # dark inter-wrap air gap on +z
        # Inject bright gap-filling wrap adhesion at (48, 48)
        stack[pk + 3 : min(z_len, pk + 11), 44:52, 44:52] += 35.0
        st_u8 = np.clip(np.rint(stack), 0, 255).astype(np.uint8)
        z0 = np.full((96, 96), -2.5, dtype=np.float32)
        z0[44:52, 44:52] = 2.0
        zr = np.full((96, 96), -3.0, dtype=np.float32)
        val = np.ones((96, 96), dtype=bool)
        pol = rung1.audit_segment_polarity(f"seg_{z_len}", "PHercTest", st_u8, z0, zr, val)
        assert pol["z_depth"] == z_len
        assert pol["covers_universal_gap_plus8"] is True
        assert pol["covers_extended_gap_plus10"] is exp_tail_ok

        feats = rung1.extract_physics_features_at_coords(st_u8, z0, zr, val, np.array([[48, 48], [20, 20]]))
        assert float(feats["c_gap_mean"][0]) > float(feats["c_gap_mean"][1]) + 2.0
        assert bool(np.isfinite(feats["c_gap_tail_8_10"][0])) is exp_tail_ok

    # 3. Synthetic 5-labeled + 4-HN LOSO verifying monotone bounds (aG, aD, bR >= 0) & shuffled-control collapse
    rng_s = np.random.default_rng(99)
    d_list, z0_list, y_list, sc_list, src_list = [], [], [], [], []
    feat_cols: dict[str, list[np.ndarray]] = {
        k: []
        for k in ("delta_z_vx", "c_gap_mean", "c_gap_min", "roughness_z", "verso_bleed", "c2", "c4", "pol_margin")
    }
    for s_idx in range(5):
        n_pos, n_blk = 60, 60
        sc_name = f"ScrollL{s_idx}"
        # Both ink & blank/HN share identical z0 distribution so ONLY physics separates them!
        z_p = rng_s.normal(1.2, 0.7, size=n_pos)
        z_b = rng_s.normal(1.2, 0.7, size=n_blk)
        dp_p = rng_s.normal(0.0, 0.3, size=(n_pos, 9))
        dp_p[:, 6] += 1.5  # canonical recto ink dipole
        dp_b = rng_s.normal(0.0, 0.3, size=(n_blk, 9))
        dp_b[:, 2] += 1.5  # off-dipole noise -> higher h_hat_perp
        d_list.extend([dp_p, dp_b])
        z0_list.extend([z_p, z_b])
        y_list.extend([np.ones(n_pos, dtype=bool), np.zeros(n_blk, dtype=bool)])
        sc_list.extend([np.full(n_pos, sc_name, dtype=object), np.full(n_blk, sc_name, dtype=object)])
        src_list.extend([np.full(n_pos, "labeled_ink", dtype=object), np.full(n_blk, "labeled_blank", dtype=object)])
        feat_cols["c_gap_mean"].extend([rng_s.normal(0.0, 0.4, n_pos), rng_s.normal(2.2, 0.5, n_blk)])
        feat_cols["c_gap_min"].extend([rng_s.normal(0.0, 0.4, n_pos), rng_s.normal(2.0, 0.5, n_blk)])
        feat_cols["roughness_z"].extend([rng_s.normal(1.8, 0.5, n_pos), rng_s.normal(-0.8, 0.5, n_blk)])
        for k in ("delta_z_vx", "verso_bleed", "c2", "c4", "pol_margin"):
            feat_cols[k].extend([rng_s.normal(0.0, 0.5, n_pos), rng_s.normal(0.0, 0.5, n_blk)])

    for h_idx in range(4):
        n_hn = 60
        sc_name = f"ScrollHN{h_idx}"
        z_h = rng_s.normal(1.2, 0.7, size=n_hn)
        dp_h = rng_s.normal(0.0, 0.3, size=(n_hn, 9))
        dp_h[:, 2] += 1.8
        d_list.append(dp_h)
        z0_list.append(z_h)
        y_list.append(np.zeros(n_hn, dtype=bool))
        sc_list.append(np.full(n_hn, sc_name, dtype=object))
        src_list.append(np.full(n_hn, "train_hn", dtype=object))
        feat_cols["c_gap_mean"].append(rng_s.normal(2.4, 0.5, n_hn))
        feat_cols["c_gap_min"].append(rng_s.normal(2.2, 0.5, n_hn))
        feat_cols["roughness_z"].append(rng_s.normal(-1.0, 0.5, n_hn))
        for k in ("delta_z_vx", "verso_bleed", "c2", "c4", "pol_margin"):
            feat_cols[k].append(rng_s.normal(0.0, 0.5, n_hn))

    loso = rung1.evaluate_loso_physics_table(
        d_prof=np.vstack(d_list),
        feats={k: np.concatenate(v) for k, v in feat_cols.items()},
        z0=np.concatenate(z0_list),
        y=np.concatenate(y_list),
        scrolls=np.concatenate(sc_list),
        source_kind=np.concatenate(src_list),
        rng=np.random.default_rng(123),
        level_name="synthetic_unit",
    )
    assert loso["n_labeled_scrolls"] == 5 and loso["n_hn_scrolls"] == 4
    assert loso["strict_double_loso_pairs_checked"] == 20
    # Monotone bounds and strict double-LOSO zero scroll overlap verified on every fold
    for fold in loso["hn_loso_folds"].values():
        assert fold["strict_double_loso_zero_overlap"] is True
        assert len(fold["paired_labeled_scrolls"]) == 5
        assert 0.40 <= fold["baseline_z0"]["ink_vs_hn_auc"] <= 0.60
        p = fold["monotone_veto"]["params"]
        assert p["lambda"] >= 0.0 and p["aG"] >= 0.0 and p["aD"] >= 0.0 and p["bR"] >= 0.0

    # Verify _mutual_z0_match_indices eliminates severe marginal z0 shift (raw AUC > 0.90 -> matched AUC ~ 0.50)
    rng_m = np.random.default_rng(77)
    z_shift = np.concatenate([rng_m.normal(2.2, 1.0, 400), rng_m.normal(0.2, 1.0, 400)])
    y_shift = np.concatenate([np.ones(400, dtype=bool), np.zeros(400, dtype=bool)])
    assert rung1._safe_auc(z_shift, y_shift) > 0.90
    pm, nm = rung1._mutual_z0_match_indices(np.arange(400), np.arange(400, 800), z_shift, rng=rng_m)
    matched_auc = rung1._safe_auc(
        np.concatenate([z_shift[pm], z_shift[nm]]),
        np.concatenate([np.ones(pm.size, dtype=bool), np.zeros(nm.size, dtype=bool)]),
    )
    assert 0.42 <= matched_auc <= 0.58
    # Verify _mutual_z0_match_with_status flags zero-overlap pairs explicitly (#190 guardrail)
    z_disjoint = np.concatenate([rng_m.normal(3.0, 0.2, 60), rng_m.normal(-3.0, 0.2, 60)])
    _p_d, _n_d, has_ov = rung1._mutual_z0_match_with_status(np.arange(60), np.arange(60, 120), z_disjoint, rng=rng_m)
    assert has_ov is False

    # Verify local-crop extract_physics_features_at_coords handles uint8 corner & interior coordinates cleanly
    st_edge = np.full((21, 80, 80), 90, dtype=np.uint8)
    st_edge[10] = 140
    edge_feats = rung1.extract_physics_features_at_coords(
        st_edge,
        np.full((80, 80), -2.0, dtype=np.float32),
        np.full((80, 80), -2.5, dtype=np.float32),
        np.ones((80, 80), dtype=bool),
        np.array([[0, 0], [40, 40], [79, 79]]),
    )
    assert edge_feats["d_prof"].shape == (3, 9) and np.isfinite(edge_feats["roughness_z"]).all()

    # Real physics delivers huge positive Delta-AUC on BOTH labeled LOSO & HN LOSO;
    # within-scroll/scorebin shuffled control collapses to ~0 on labeled LOSO and stays far below real on HN LOSO!
    assert loso["summary"]["monotone_labeled_mean_delta_auc"] > 0.25
    assert loso["summary"]["tanh_labeled_mean_delta_auc"] > 0.25
    assert abs(loso["summary"]["shuffled_control_labeled_mean_delta_auc"]) < 0.08
    assert loso["summary"]["monotone_mean_hn_delta_auc"] > 0.25
    assert loso["summary"]["tanh_mean_hn_delta_auc"] > 0.25
    assert loso["summary"]["tanh_hn_net_delta_auc_over_shuffled"] > 0.15


def test_null_calibrated_4way_fusion_cancels_scroll_offset_and_reports_rho(rung1) -> None:
    """Verify per-scroll median0/MAD0 null calibration beats raw arithmetic under scroll shifts & tracks rho."""
    rng = np.random.default_rng(7)
    za, zb, zar, zbr, y, sc, src = [], [], [], [], [], [], []
    # Two labeled scrolls + one HN scroll with huge opposing logit offsets
    for name, off_a, off_b, is_hn in (("ScrollA", +3.0, -2.5, False), ("ScrollB", -3.0, +2.5, False), ("ScrollHN", +2.5, +2.5, True)):
        n = 200
        shared = rng.normal(0.0, 1.0, n)
        na = 0.7 * shared + 0.7 * rng.normal(0.0, 1.0, n)
        nb = 0.7 * shared + 0.7 * rng.normal(0.0, 1.0, n)
        if is_hn:
            yi = np.zeros(n, dtype=bool)
            srci = np.full(n, "train_hn", dtype=object)
            sig_a = np.zeros(n)
            sig_b = np.zeros(n)
        else:
            yi = np.arange(n) < (n // 2)
            srci = np.where(yi, "labeled_ink", "labeled_blank")
            sig_a = np.where(yi, 3.0, 0.0)
            sig_b = np.where(yi, 3.0, 0.0)
        za.append(off_a + sig_a + rng.normal(0.0, 1.0, n))
        zb.append(off_b + sig_b + rng.normal(0.0, 1.0, n))
        zar.append(off_a + na)
        zbr.append(off_b + nb)
        y.append(yi)
        sc.append(np.full(n, name, dtype=object))
        src.append(srci)

    rep = rung1.benchmark_null_calibrated_fusion(
        z_a=np.concatenate(za),
        z_b=np.concatenate(zb),
        z_a_rev=np.concatenate(zar),
        z_b_rev=np.concatenate(zbr),
        y=np.concatenate(y),
        scrolls=np.concatenate(sc),
        source_kind=np.concatenate(src),
    )
    assert 0.30 < rep["global_null_correlation_rho"] < 0.70
    m = rep["methods"]
    assert m["null_cal_arith"]["ink_vs_train_hn_auc"] > m["raw_arith"]["ink_vs_train_hn_auc"] + 0.10
    assert m["clipped_R0_inv_d"]["ink_vs_train_hn_auc"] > m["raw_arith"]["ink_vs_train_hn_auc"] + 0.10


def _impl_rung1_full_e2e_synthetic_smoke(tmp_path: Path) -> None:
    rung1 = _load_rung1_module()
    orig_guard = rung1.storage.check_disk_guards
    rung1.storage.check_disk_guards = lambda cfg: {"ok": True}
    try:
        # Verify score_v8in_at_coords handles 21-slice pooled stacks cleanly via 21->24 Catmull-Rom resampling
        v8_tiny = rung1.dm._build_v8in_module().float().eval()
        v8_tiny.input_upsample_depth = 4
        st_21 = np.full((21, 96, 96), 120, dtype=np.uint8)
        zf21, zr21 = rung1.score_v8in_at_coords(v8_tiny, st_21, np.array([[48, 48], [32, 64]]), device="cpu", batch_size=2)
        assert zf21.shape == (2,) and zr21.shape == (2,) and np.isfinite(zf21).all() and np.isfinite(zr21).all()

        out_dir = tmp_path / "rung1_smoke"
        args = rung1.parse_args(
            [
                "--out-dir", str(out_dir),
                "--run-id", "rung1_e2e_smoke",
                "--incumbent-checkpoint", "mock_unet",
                "--v8in-checkpoint", "mock_v8in",
                "--dinovol-backbone", "mock",
                "--device", "cpu",
                "--synthetic-smoke",
                "--eval-batch-size", "2",
                "--v8in-batch-size", "2",
                "--points-per-segment", "40",
                "--fusion-points-per-segment", "8",
                "--dinovol-cubes-per-scroll", "12",
                "--z-shift-crops-per-scroll", "2",
                "--grad-batches", "2",
                "--seed", "42",
            ]
        )
        receipt = rung1.run_diagnostics(args)
        run_dir = out_dir / "rung1_e2e_smoke"

        # Verify holdout locks and all expected receipts/artifacts
        locks = receipt["holdout_locks"]
        assert locks["pherc1447_touched"] is False
        assert locks["pherc0841_touched"] is False
        assert locks["pherc0846b_touched"] is False
        assert locks["val_hn_touched"] is False

        for fname in (
            "exp1a_physics_loso.json",
            "exp1b_dinovol_loso.json",
            "exp1c_grad_and_fusion.json",
            "rung1_receipt.json",
            "RUNG1_SUMMARY.md",
            "SHA256SUMS.json",
        ):
            assert (run_dir / fname).is_file(), f"missing {fname}"

        sums = json.loads((run_dir / "SHA256SUMS.json").read_text(encoding="utf-8"))
        for fname, expected in sums.items():
            got = hashlib.sha256((run_dir / fname).read_bytes()).hexdigest()
            assert got == expected

        # Verify Exp 1A, 1B, 1C structure
        exp1a = receipt["exp1a_physics_loso"]
        assert exp1a["z_shift_sweep"]["shifts"] == [-2, -1, 0, 1, 2]
        assert len(exp1a["polarity_and_z_depth_audit"]) >= 3
        assert "point_level_loso" in exp1a and "component_level_loso" in exp1a

        exp1b = receipt["exp1b_dinovol_loso"]
        assert exp1b["gate_verdict"]["status"] in {"UNLOCK", "KILL"}
        assert "net_over_shuffled" in exp1b["gate_verdict"]
        assert "baseline_z0_macro_auc" in exp1b["gate_verdict"]
        assert "trivial_ct_summary_baseline_loso" in exp1b["task1_ink_vs_same_scroll_blank"]
        assert "within_scroll_shuffled_control_loso" in exp1b["task1_ink_vs_same_scroll_blank"]
        t2 = exp1b["task2_z0_matched_ink_vs_hn"]
        assert t2["strict_double_loso_zero_overlap"] is True
        assert "baseline_z0" in t2 and "trivial_ct_summary" in t2 and "dinovol_plus_physics" in t2
        assert "subpatch_linear_readout_loso" in exp1b

        exp1c = receipt["exp1c_grad_and_fusion"]
        assert "all" in exp1c["gradient_conflict_incumbent"]["groups"]
        assert "all" in exp1c["gradient_conflict_v8in"]["groups"]
        assert "head" in exp1c["gradient_conflict_v8in"]["groups"]
        assert "by_scroll" in exp1c["v8in_instancenorm_swap"]
        assert "clipped_R0_inv_d" in exp1c["null_calibrated_fusion"]["methods"]

        # Verify full Blackwell production command parses cleanly
        prod_args = rung1.parse_args(
            [
                "--out-dir", "/content/detector_runs",
                "--run-id", "rung1_loso_audit_v1",
                "--cache-dir", "/content/detector_runs/train_cache_v2",
                "--train-manifest", "/content/multiscroll_native_shiftfixed_v2.json",
                "--pooled-donor-manifest", "/content/multiscroll_clean_donors_v2.json",
                "--hard-neg-meshes-dir", "/content/hn_3mm_clean",
                "--protected-meshes-dir", "/content/hn_3mm_clean/protected_lead_meshes",
                "--min-hardneg-distance-mm", "3.0",
                "--blind-key", "/content/hn_3mm_clean/blind_packs/wave1/key.json",
                "--blind-verdict", "/content/hn_3mm_clean/blind_packs/wave1/scored_verdict.json",
                "--blind-key", "/content/hn_3mm_clean/blind_packs/wave4/key.json",
                "--blind-verdict", "/content/hn_3mm_clean/blind_packs/wave4/scored_verdict.json",
                "--blind-key", "/content/hn_3mm_clean/blind_packs/wave6/key.json",
                "--blind-verdict", "/content/hn_3mm_clean/blind_packs/wave6/scored_verdict.json",
                "--blind-key", "/content/hn_3mm_clean/blind_packs/wave8/key.json",
                "--blind-verdict", "/content/hn_3mm_clean/blind_packs/wave8/scored_verdict.json",
                "--blind-key", "/content/hn_3mm_clean/blind_packs/wave9/key.json",
                "--blind-verdict", "/content/hn_3mm_clean/blind_packs/wave9/scored_verdict.json",
                "--incumbent-checkpoint", "/content/ckpts/argus_v2_step800.pth",
                "--v8in-checkpoint", "/content/detector_runs/v8in_hardneg_v1_multiscroll/final_model.pth",
                "--dinovol-backbone", "dinovol_v2_ps8_paris4",
                "--device", "cuda",
                "--eval-batch-size", "16",
                "--v8in-batch-size", "32",
            ]
        )
        assert prod_args.dinovol_backbone == "dinovol_v2_ps8_paris4"
        assert prod_args.eval_batch_size == 16
    finally:
        rung1.storage.check_disk_guards = orig_guard


def test_rung1_full_e2e_synthetic_smoke_all_three_experiments_and_cli_parse(tmp_path: Path) -> None:
    """Verify full E2E synthetic smoke across Exp 1A, 1B, 1C, 21z v8in crop scoring, receipts, & Blackwell CLI."""
    _run_torch_isolated("_impl_rung1_full_e2e_synthetic_smoke", tmp_path=tmp_path)


def _impl_rung1_real_dinovol_resolver_skip_exp1a_and_no_overlap_guard(tmp_path: Path) -> None:
    import torch

    rung1 = _load_rung1_module()
    m3 = rung1.m3
    orig_guard = rung1.storage.check_disk_guards
    rung1.storage.check_disk_guards = lambda cfg: {"ok": True}

    spec_name = "test_dinovol_v2_real_resolver"
    cache_dir = tmp_path / "train_cache_v2"
    dino_dir = cache_dir / "checkpoints" / "dinovol"
    dino_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = dino_dir / "test_dinovol_v2_clean_teacher.pt"

    # Build a real tiny DinoVol3DViT and serialize an official-format teacher checkpoint to disk
    arch_dict = {
        "model_type": "v2",
        "input_channels": 1,
        "embed_dim": 24,
        "depth": 2,
        "num_heads": 2,
        "patch_size": (8, 8, 8),
        "mlp_ratio": 2.0,
        "qkv_bias": True,
        "qkv_fused": True,
        "swiglu_mlp": True,
        "scale_mlp": True,
        "num_reg_tokens": 2,
        "rope_type": "mixed",
        "rope_base": 100.0,
        "rope_normalize_coords": "separate",
    }
    tiny_cfg = m3.DinoVolBackboneConfig.from_dict(arch_dict)
    tiny_vit = m3.build_dinovol_3d_vit(tiny_cfg).eval()
    payload = {
        "step": 352500,
        "config": {"dataset": {"datasets": ["PHercParis4", "PHerc0139"]}, "object_losses": {"enabled": False}},
        "teacher": {f"backbone.{k}": v.detach().cpu() for k, v in tiny_vit.state_dict().items()},
    }
    torch.save(payload, ckpt_path)
    ckpt_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()

    m3.APPROVED_DINOVOL_BACKBONES[spec_name] = {
        "repo_id": "scrollprize/test_clean_dinovol",
        "filename": ckpt_path.name,
        "sha256": ckpt_sha,
        "license": "MIT",
        "step": 352500,
        "arch": arch_dict,
    }
    try:
        # 1. Exercise REAL resolve_dinovol_backbone_path + load_dinovol_pretrained_weights under --skip-exp1a!
        out_dir = tmp_path / "rung1_skip1a"
        args = rung1.parse_args(
            [
                "--out-dir", str(out_dir),
                "--run-id", "rung1_exp1bc_resolver_smoke",
                "--cache-dir", str(cache_dir),
                "--incumbent-checkpoint", "mock_unet",
                "--v8in-checkpoint", "mock_v8in",
                "--dinovol-backbone", spec_name,
                "--max-labeled-segments-per-scroll", "1",
                "--skip-exp1a",
                "--device", "cpu",
                "--synthetic-smoke",
                "--eval-batch-size", "2",
                "--v8in-batch-size", "2",
                "--points-per-segment", "40",
                "--fusion-points-per-segment", "8",
                "--dinovol-cubes-per-scroll", "16",
                "--grad-batches", "2",
                "--seed", "42",
            ]
        )
        receipt = rung1.run_diagnostics(args)
        run_dir = out_dir / "rung1_exp1bc_resolver_smoke"

        assert receipt["exp1a_physics_loso"] is None
        assert not (run_dir / "exp1a_physics_loso.json").exists()
        assert (run_dir / "exp1b_dinovol_loso.json").is_file()
        assert (run_dir / "exp1c_grad_and_fusion.json").is_file()

        exp1b = receipt["exp1b_dinovol_loso"]
        audit = exp1b["backbone_audit"]
        assert Path(audit["path"]).resolve() == ckpt_path.resolve()
        assert audit["sha256"] == ckpt_sha
        assert int(audit["loaded_tensors"]) == len(tiny_vit.state_dict())
        u_t1 = exp1b["univariate_physics_aucs"]["task1_ink_vs_same_scroll_blank"]
        for k in ("roughness_z", "c2", "c4", "c_gap_mean"):
            assert k in u_t1

        # 2. Verify Exp 1B Task 2 skips zero-overlap HN scrolls instead of reporting baseline_z0_auc=1.0 (#190)
        rng = np.random.default_rng(17)
        n_per = 12
        cubes = rng.normal(0.0, 1.0, size=(n_per * 4, 17, 64, 64)).astype(np.float32)
        inks = np.zeros((n_per * 4, 64, 64), dtype=bool)
        d_prof = rng.normal(0.0, 1.0, size=(n_per * 4, 9)).astype(np.float32)
        feats = {
            k: rng.normal(0.0, 1.0, size=n_per * 4).astype(np.float32)
            for k in ("delta_z_vx", "c_gap_mean", "c_gap_min", "c_gap_tail_8_10", "roughness_z", "verso_bleed", "c2", "c4", "pol_margin")
        }
        # Two labeled scrolls (z0 ~ +1.0), one overlapping HN scroll (z0 ~ +1.0), one DISJOINT HN scroll (z0 ~ -6.0)
        z0 = np.concatenate(
            [
                rng.normal(1.0, 0.3, n_per),
                rng.normal(1.0, 0.3, n_per),
                rng.normal(1.0, 0.3, n_per),
                rng.normal(-6.0, 0.1, n_per),
            ]
        ).astype(np.float32)
        y_pt = np.concatenate([np.ones(n_per * 2, dtype=bool), np.zeros(n_per * 2, dtype=bool)])
        scrolls = np.concatenate(
            [
                np.full(n_per, "LblA", dtype=object),
                np.full(n_per, "LblB", dtype=object),
                np.full(n_per, "HN_Overlap", dtype=object),
                np.full(n_per, "HN_Disjoint", dtype=object),
            ]
        )
        src = np.concatenate(
            [
                np.full(n_per * 2, "labeled_ink", dtype=object),
                np.full(n_per * 2, "train_hn", dtype=object),
            ]
        )
        t2_rep = rung1.run_exp1b_dinovol_loso(
            vit_model=tiny_vit,
            cubes_zyx=cubes,
            ink_masks_hw=inks,
            d_prof=d_prof,
            feats=feats,
            z0=z0,
            y_point=y_pt,
            scrolls=scrolls,
            source_kind=src,
            device="cpu",
            batch_size=8,
            pca_dim=8,
            rng=rng,
        )
        t2 = t2_rep["task2_z0_matched_ink_vs_hn"]
        assert t2["per_hn_scroll_pair_counts"]["HN_Disjoint"]["n_matched_pairs"] == 0
        assert t2["per_hn_scroll_pair_counts"]["HN_Disjoint"]["n_skipped_pairs"] == 2
        assert "HN_Disjoint" not in t2["baseline_z0"]["per_hn_scroll_auc"]
        assert t2["per_hn_scroll_pair_counts"]["HN_Overlap"]["n_matched_pairs"] == 2
        assert t2["baseline_z0"]["macro_auc"] is not None and t2["baseline_z0"]["macro_auc"] <= 0.65
    finally:
        m3.APPROVED_DINOVOL_BACKBONES.pop(spec_name, None)
        rung1.storage.check_disk_guards = orig_guard


def test_rung1_real_dinovol_resolver_skip_exp1a_and_no_overlap_guard(tmp_path: Path) -> None:
    """Non-mock test of resolve_dinovol_backbone_path + load_dinovol_pretrained_weights, --skip-exp1a, & #190 guard."""
    _run_torch_isolated("_impl_rung1_real_dinovol_resolver_skip_exp1a_and_no_overlap_guard", tmp_path=tmp_path)
