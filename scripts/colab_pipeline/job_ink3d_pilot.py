#!/usr/bin/env python3
"""Colab Top-Tier GPU (G4 / H100 / A100 ONLY) 2-Arm <=30 CU 3D Ink Detection V1 Pilot Runner.

Runs the pre-registered Arm A (ink-only) vs Arm B (joint recto+normal+IR+adj, 4-tap Catmull-Rom
cubic lateral sampling, no Z-flip) falsification pilot strictly within <=30 CU:
1. Verifies HoldoutFirewall (gp_top_third_holdout.json SHA 5ba6f0d537d8..., PHerc1447 sealed,
   PHerc0841 untouched in scratch arms, 0 GP-13 parents in training).
2. Streams & caches balanced 96^3 real S3/HTTPS donor crops (PHerc0814, PHerc0009B, PHercParis4,
   PHerc1667) and held-out 128^3 eval cubes (PHerc0139/w040 & w044) directly on Colab NVMe.
3. Runs 1 untimed CUDA warmup update + 3 torch.cuda.synchronize()-bracketed steady-state BF16
   updates on Arm B (excluding init & checkpoint save) to lock matched update budget
   K = min(800, floor(0.9 * arm_cu * 3600 / (cu_per_hour * sec_per_update))).
4. Trains shared-init Arm A & Arm B on the exact same crop/augmentation stream (xy_rot90 only,
   NO Z-flip) and writes full AGENTS.md §4 anti-silent-drift training receipts.
5. Evaluates BOTH arms with Hann-windowed 128^3 raw-cube inference sampled onto the 2D UV surface
   mesh slab (-16, -8, 0, +8, +16 um) on held-out PHerc0139 (weighted AP, lift over constant AP,
   F0.5, exact 2D FP/mm^2, uncensored per-segment metrics, 2000-resample paired stratified
   bootstrap 95% CI, +48 um displaced-sheet alignment null, Z-shuffled depth null, and locality
   <=1e-6 proof).
6. Packs SHA-256 verified /content/ink3d_pilot_v1_results.tar.gz + /content/ALL_INK3D_PILOT_DONE.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import subprocess
import tarfile
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage

from vesuvius_lab import ink3d_dataset as ds
from vesuvius_lab import ink3d_firewall as fw
from vesuvius_lab import ink3d_model as m3d
from vesuvius_lab import ink3d_pilot as pilot
from vesuvius_lab import tifxyz

# Conservative Colab Ultra CU burn rates for matched-update budgeting (never exceed 30 CU cap)
DEFAULT_CU_PER_HOUR = {
    "H100": 15.0,
    "G4": 14.0,
    "RTX PRO 6000": 14.0,
    "A100": 12.0,
    "L4": 6.0,
    "T4": 2.0,
    "CPU": 2.0,
}

TOP_TIER_GPU_TOKENS = ("h100", "g4", "rtx pro 6000", "blackwell", "a100")


def is_top_tier_gpu(gpu_name: str) -> bool:
    low = gpu_name.lower()
    return any(tok in low for tok in TOP_TIER_GPU_TOKENS)


def detect_gpu_and_cu_rate() -> tuple[str, float, bool]:
    """Detect active GPU name, conservative CU/hr rate, and CUDA availability."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=15,
        ).strip()
        first = out.splitlines()[0]
        name = first.split(",", 1)[0].strip()
        rate = 15.0
        for key, val in DEFAULT_CU_PER_HOUR.items():
            if key.lower() in name.lower():
                rate = val
                break
        return name, rate, True
    except Exception:  # noqa: BLE001
        return "CPU", DEFAULT_CU_PER_HOUR["CPU"], False


def _load_crop_bank_samples(cache_root: Path, split: str) -> tuple[list[dict[str, np.ndarray]], list[dict[str, Any]]]:
    manifest = json.loads((cache_root / "crop_bank_manifest.json").read_text(encoding="utf-8"))
    recs = [r for r in manifest["records"] if r["split"] == split]
    samples: list[dict[str, np.ndarray]] = []
    for r in recs:
        with np.load(cache_root / r["path"]) as zf:
            samples.append({k: np.asarray(zf[k], dtype=np.float32) for k in zf.files})
    return samples, recs


def _load_and_verify_saved_arm(
    work_dir: Path, subdir: str, arm_name: str, firewall: fw.HoldoutFirewall
) -> tuple[dict[str, Any], Path]:
    """Load saved training receipt & checkpoint and assert exact SHA-256 + holdout firewall match."""
    arm_dir = work_dir / subdir
    rec_path = arm_dir / f"{arm_name}_training_receipt.json"
    if not rec_path.is_file():
        raise FileNotFoundError(f"Missing saved training receipt for --eval-only: {rec_path}")
    receipt = json.loads(rec_path.read_text(encoding="utf-8"))
    if receipt.get("holdout_manifest_sha256") != firewall.manifest_sha256:
        raise RuntimeError(
            f"{arm_name}: receipt holdout_manifest_sha256 {receipt.get('holdout_manifest_sha256')!r} "
            f"!= firewall {firewall.manifest_sha256!r}"
        )
    ckpt_path = arm_dir / f"{arm_name}_final.pth"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Missing saved checkpoint for --eval-only: {ckpt_path}")
    observed_sha = fw.sha256_file(ckpt_path)
    expected_sha = receipt.get("checkpoint_sha256")
    if observed_sha != expected_sha:
        raise RuntimeError(
            f"{arm_name}: checkpoint SHA-256 mismatch (observed={observed_sha}, receipt={expected_sha})"
        )
    return receipt, ckpt_path


def meter_steady_state_sec_per_update(
    *,
    hp: pilot.PilotHyperparams,
    samples: list[dict[str, np.ndarray]],
    device: str,
    use_bf16: bool,
    n_warmup: int = 1,
    n_timed: int = 3,
) -> float:
    """Measure true steady-state seconds/update on Arm B excluding init, cuDNN warmup, and checkpoint I/O."""
    import torch

    in_ch = 4 if hp.use_physics_channels else 1
    model = m3d.build_crop_ink_3d(geometry=True, lateral_mode=hp.lateral_mode, in_channels=in_ch).to(device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=hp.lr, weight_decay=hp.weight_decay)
    rng = np.random.default_rng(hp.seed + 777)

    def _run_one_update() -> None:
        opt.zero_grad(set_to_none=True)
        for acc in range(hp.grad_accum_steps):
            raw_s = samples[int(rng.integers(0, len(samples)))]
            sub_s = pilot.sample_random_subcrop(
                raw_s, hp.crop_size_train, rng, prefer_ink=(acc % 2 == 0)
            )
            aug_s = pilot.augment_crop_no_zflip(sub_s, rng)
            batch = pilot._sample_to_torch_batch(aug_s, use_physics_channels=hp.use_physics_channels, device=device)
            if use_bf16 and "cuda" in str(device):
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    out = model(batch["ct"])
            else:
                out = model(batch["ct"])
            loss, _ = m3d.compute_ink3d_loss(out, batch, geometry=True, use_teacher=False)
            (loss / float(hp.grad_accum_steps)).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=hp.grad_clip_norm)
        opt.step()

    for _ in range(max(1, int(n_warmup))):
        _run_one_update()

    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.monotonic()
    n_t = max(1, int(n_timed))
    for _ in range(n_t):
        _run_one_update()
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = max(1e-4, time.monotonic() - t0)
    return elapsed / float(n_t)


def evaluate_arm_on_eval_cubes(
    model,
    eval_samples: list[dict[str, np.ndarray]],
    eval_recs: list[dict[str, Any]],
    *,
    crop_size: int,
    stride: int,
    device: str,
    use_bf16: bool,
    cache_root: Path | None = None,
    displaced_shift_um: float = 48.0,
    seed: int = 20261201,
) -> tuple[dict[str, Any], list[tuple[np.ndarray, np.ndarray, float, int]]]:
    """Score Hann-windowed 3D predictions on held-out cubes + +48 um displaced null + Z-shuffled null.

    When real eval meshes & 2D UV ground truth are present (`mesh_dir`, `ink_2d_path`, `sup_2d_path`),
    samples immutable 3D predictions onto the 2D UV surface mesh slab `(-16, -8, 0, +8, +16) um` per
    DESIGN_3D_INK_V1.md §6 so binary labels and mm^2 blank area are exact with zero stroke-halo mislabeling.
    In synthetic dry-test mode (no mesh on disk), excludes the soft halo transition zone `(0 < ink <= 0.35)`.
    """
    all_scores: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    null_z_scores: list[np.ndarray] = []
    null_disp_scores: list[np.ndarray] = []
    win_tuples: list[tuple[np.ndarray, np.ndarray, float, int]] = []
    seg_buckets: dict[str, dict[str, list[np.ndarray]]] = {}
    seg_pitch: dict[str, float] = {}
    mesh_cache: dict[str, tuple[tifxyz.Tifxyz, np.ndarray, np.ndarray]] = {}
    eval_modes: set[str] = set()
    rng = np.random.default_rng(seed)

    for sample, rec in zip(eval_samples, eval_recs, strict=True):
        pitch_um = float(rec.get("pitch_um", 9.362))
        seg_id = str(rec.get("segment_id", "unknown"))

        pred = m3d.predict_volume_roi_3d(
            model, sample["ct"], crop_size=crop_size, stride=stride, device=device, use_bf16=use_bf16
        )
        z_perm = rng.permutation(sample["ct"].shape[0])
        ct_shuf = sample["ct"][z_perm]
        pred_shuf = m3d.predict_volume_roi_3d(
            model, ct_shuf, crop_size=crop_size, stride=stride, device=device, use_bf16=use_bf16
        )

        has_mesh_surface = (
            cache_root is not None
            and "mesh_dir" in rec
            and "ink_2d_path" in rec
            and "sup_2d_path" in rec
            and "crop_origin_zyx" in rec
        )
        if has_mesh_surface:
            assert cache_root is not None
            eval_modes.add("2d_mesh_slab")
            m_key = str(rec["mesh_dir"])
            if m_key not in mesh_cache:
                mesh = tifxyz.read_tifxyz(cache_root / rec["mesh_dir"])
                ink_2d = np.load(cache_root / rec["ink_2d_path"], allow_pickle=False)
                sup_2d = np.load(cache_root / rec["sup_2d_path"], allow_pickle=False)
                mesh_cache[m_key] = (mesh, ink_2d, sup_2d)
            mesh, ink_2d, sup_2d = mesh_cache[m_key]
            origin = tuple(int(v) for v in rec["crop_origin_zyx"])

            s_vec, y_vec, eff_um = ds.evaluate_3d_volume_on_mesh_crop(
                pred,
                origin,
                mesh,
                ink_2d,
                sup_2d,
                pitch_um=pitch_um,
                slab_offsets_um=(-16.0, -8.0, 0.0, 8.0, 16.0),
                normal_shift_um=0.0,
            )
            if s_vec.size == 0:
                continue
            disp_vec, y_disp, _ = ds.evaluate_3d_volume_on_mesh_crop(
                pred,
                origin,
                mesh,
                ink_2d,
                sup_2d,
                pitch_um=pitch_um,
                slab_offsets_um=(-16.0, -8.0, 0.0, 8.0, 16.0),
                normal_shift_um=displaced_shift_um,
            )
            shuf_vec, _, _ = ds.evaluate_3d_volume_on_mesh_crop(
                pred_shuf,
                origin,
                mesh,
                ink_2d,
                sup_2d,
                pitch_um=pitch_um,
                slab_offsets_um=(-16.0, -8.0, 0.0, 8.0, 16.0),
                normal_shift_um=0.0,
            )
            seg_pitch[seg_id] = eff_um
            all_scores.append(s_vec)
            all_labels.append(y_vec)
            if disp_vec.size > 0:
                null_disp_scores.append((disp_vec, y_disp))
            null_z_scores.append((shuf_vec, y_vec))
        else:
            eval_modes.add("3d_synthetic_halo_excluded")
            mask = sample["ink_mask"] > 0.05
            # Exclude soft outer stroke halo transition zone (0 < ink <= 0.35) so it is never scored as y=0
            eval_mask = mask & ((sample["ink"] == 0.0) | (sample["ink"] > 0.35))
            if not np.any(eval_mask):
                continue
            s_vec = pred[eval_mask].astype(np.float64)
            y_vec = (sample["ink"][eval_mask] > 0.35).astype(np.uint8)
            seg_pitch[seg_id] = pitch_um
            all_scores.append(s_vec)
            all_labels.append(y_vec)

            d_vol, h_vol, w_vol = pred.shape
            mz, my, mx = np.nonzero(eval_mask)
            nrm = sample["normal_xyz"]
            shift_vx = float(displaced_shift_um) / pitch_um
            qz = np.clip(mz.astype(np.float32) + shift_vx * nrm[2, mz, my, mx], 0.0, float(d_vol - 1))
            qy = np.clip(my.astype(np.float32) + shift_vx * nrm[1, mz, my, mx], 0.0, float(h_vol - 1))
            qx = np.clip(mx.astype(np.float32) + shift_vx * nrm[0, mz, my, mx], 0.0, float(w_vol - 1))
            disp_vec = ndimage.map_coordinates(
                pred.astype(np.float32), np.stack([qz, qy, qx], axis=0), order=1, mode="nearest"
            ).astype(np.float64)
            null_disp_scores.append((disp_vec, y_vec))
            null_z_scores.append((pred_shuf[eval_mask].astype(np.float64), y_vec))

        stratum = 1 if np.any(y_vec > 0) else 0
        win_tuples.append((s_vec, y_vec, 1.0, stratum))
        b = seg_buckets.setdefault(seg_id, {"scores": [], "labels": []})
        b["scores"].append(s_vec)
        b["labels"].append(y_vec)

    if not all_scores:
        return {"error": "no_valid_eval_voxels"}, []

    primary_um = float(np.mean(list(seg_pitch.values()))) if seg_pitch else 9.362
    cat_s = np.concatenate(all_scores)
    cat_y = np.concatenate(all_labels)
    primary_sc = fw.score_3d_ink_predictions(cat_s, cat_y, pixel_um=primary_um)

    if null_disp_scores:
        disp_s = np.concatenate([p[0] for p in null_disp_scores])
        disp_y = np.concatenate([p[1] for p in null_disp_scores])
        disp_null_sc = fw.score_3d_ink_predictions(disp_s, disp_y, pixel_um=primary_um)
    else:
        disp_null_sc = None

    z_s = np.concatenate([p[0] for p in null_z_scores])
    z_y = np.concatenate([p[1] for p in null_z_scores])
    z_null_sc = fw.score_3d_ink_predictions(z_s, z_y, pixel_um=primary_um)

    per_segment = {
        sid: fw.score_3d_ink_predictions(
            np.concatenate(b["scores"]), np.concatenate(b["labels"]), pixel_um=seg_pitch[sid]
        )
        for sid, b in sorted(seg_buckets.items())
    }
    return {
        "eval_geometry_mode": next(iter(eval_modes)) if len(eval_modes) == 1 else sorted(eval_modes),
        "effective_pixel_um": round(primary_um, 4),
        "primary": primary_sc,
        "displaced_48um_null": disp_null_sc,
        "z_shuffled_null": z_null_sc,
        "per_segment": per_segment,
    }, win_tuples


def run_pilot_pipeline(
    *,
    work_dir: Path,
    out_tar: Path,
    done_sentinel: Path,
    pilot_version: str = "v1.1",
    crops_per_train_segment: int = 8,
    crops_per_eval_segment: int = 8,
    block_size_train: int = 192,
    crop_size_train: int = 96,
    crop_size_eval: int = 128,
    arm_cu_budget: float = 6.0,
    max_updates: int = 1200,
    force_updates: int | None = None,
    use_physics_channels: bool = False,
    require_top_tier_gpu: bool = False,
    eval_only: bool = False,
    synthetic_dry_test: bool = False,
) -> dict[str, Any]:
    import torch

    t_pipeline_start = time.monotonic()
    firewall = fw.HoldoutFirewall()
    segments = ds.PILOT_V1_1_SEGMENTS if pilot_version == "v1.1" else ds.PILOT_V1_SEGMENTS
    reg_audit = ds.validate_segment_registry(segments, firewall)
    rt_check = ds.verify_uv_xyz_uv_roundtrip(crop_size=32, pitch_um=9.362)
    if not rt_check["passed"]:
        raise RuntimeError(f"UV->XYZ->UV geometry round-trip failed: {rt_check}")

    gpu_name, cu_rate, has_cuda = detect_gpu_and_cu_rate()
    if not synthetic_dry_test:
        if "t4" in gpu_name.lower():
            raise RuntimeError(f"Refusing live pilot run on standard T4 ({gpu_name!r}) per AGENTS.md §1.")
        if require_top_tier_gpu and not is_top_tier_gpu(gpu_name):
            raise RuntimeError(f"--require-top-tier-gpu enforced: active GPU {gpu_name!r} is not G4/H100/A100.")

    device = "cuda" if (has_cuda and torch.cuda.is_available() and not synthetic_dry_test) else "cpu"
    use_bf16 = device == "cuda"

    work_dir.mkdir(parents=True, exist_ok=True)
    cache_root = work_dir / "crop_bank"
    val_same_samples: list[dict[str, np.ndarray]] = []
    val_same_recs: list[dict[str, Any]] = []

    if eval_only:
        rec_a, ckpt_a_path = _load_and_verify_saved_arm(work_dir, "arm_a", "arm_a_ink_only", firewall)
        rec_b, ckpt_b_path = _load_and_verify_saved_arm(work_dir, "arm_b", "arm_b_joint_cubic", firewall)
        if rec_a.get("dataset_sha256") != rec_b.get("dataset_sha256"):
            raise RuntimeError("arm_a and arm_b receipts disagree on dataset_sha256")
        if rec_a.get("hyperparams") != rec_b.get("hyperparams"):
            raise RuntimeError("arm_a and arm_b receipts disagree on hyperparams")
        if rec_a.get("n_updates_completed") != rec_b.get("n_updates_completed"):
            raise RuntimeError("arm_a and arm_b receipts disagree on n_updates_completed")

        hp = pilot.PilotHyperparams(**rec_a["hyperparams"])
        crop_size_train = hp.crop_size_train
        crop_size_eval = hp.crop_size_infer
        n_updates = int(rec_a["n_updates_completed"])
        meter_s = 0.0
        in_ch = 4 if hp.use_physics_channels else 1

        if synthetic_dry_test:
            blk_sz = max(crop_size_train, block_size_train)
            train_samples = [
                pilot.generate_synthetic_scroll_crop(blk_sz, seed=200 + i, has_ink=(i % 2 == 0))
                for i in range(6)
            ]
            val_same_samples = [
                pilot.generate_synthetic_scroll_crop(crop_size_eval, seed=350 + i, has_ink=(i % 2 == 0))
                for i in range(2)
            ]
            val_same_recs = [
                {"segment_id": "synth_same_scroll_0814", "scroll": "PHerc0814", "pitch_um": 9.362}
                for _ in val_same_samples
            ]
            eval_samples = [
                pilot.generate_synthetic_scroll_crop(crop_size_eval, seed=400 + i, has_ink=(i % 2 == 0))
                for i in range(4)
            ]
            eval_recs = [
                {"segment_id": f"synth_eval_{i % 2}", "scroll": "PHerc0139", "pitch_um": 9.362}
                for i in range(len(eval_samples))
            ]
            ds_sha = hashlib.sha256(b"".join(s["ct"].tobytes() for s in train_samples)).hexdigest()
            if ds_sha != rec_a["dataset_sha256"]:
                raise RuntimeError("Synthetic --eval-only dataset_sha256 mismatch vs saved receipts")
            bank_meta = {
                "mode": "synthetic_dry_test_eval_only",
                "dataset_sha256": ds_sha,
                "train_crops": len(train_samples),
                "val_same_scroll_crops": len(val_same_samples),
                "eval_crops": len(eval_samples),
            }
            eval_cache_root: Path | None = None
        else:
            cb_man_path = cache_root / "crop_bank_manifest.json"
            if not cb_man_path.is_file():
                raise FileNotFoundError(f"Missing crop_bank_manifest.json for --eval-only: {cb_man_path}")
            bank_meta = json.loads(cb_man_path.read_text(encoding="utf-8"))
            if bank_meta.get("holdout_manifest_sha256") != firewall.manifest_sha256:
                raise RuntimeError("crop_bank_manifest.json holdout_manifest_sha256 mismatch")
            if bank_meta.get("dataset_sha256") != rec_a["dataset_sha256"]:
                raise RuntimeError(
                    f"crop_bank dataset_sha256 {bank_meta.get('dataset_sha256')!r} != receipt {rec_a['dataset_sha256']!r}"
                )
            train_samples, _ = _load_crop_bank_samples(cache_root, "train")
            val_same_samples, val_same_recs = _load_crop_bank_samples(cache_root, "val_same_scroll")
            eval_samples, eval_recs = _load_crop_bank_samples(cache_root, "eval")
            eval_cache_root = cache_root
    else:
        if synthetic_dry_test:
            blk_sz = max(crop_size_train, block_size_train)
            train_samples = [
                pilot.generate_synthetic_scroll_crop(blk_sz, seed=200 + i, has_ink=(i % 2 == 0))
                for i in range(6)
            ]
            val_same_samples = [
                pilot.generate_synthetic_scroll_crop(crop_size_eval, seed=350 + i, has_ink=(i % 2 == 0))
                for i in range(2)
            ]
            val_same_recs = [
                {"segment_id": "synth_same_scroll_0814", "scroll": "PHerc0814", "pitch_um": 9.362}
                for _ in val_same_samples
            ]
            eval_samples = [
                pilot.generate_synthetic_scroll_crop(crop_size_eval, seed=400 + i, has_ink=(i % 2 == 0))
                for i in range(4)
            ]
            eval_recs = [
                {"segment_id": f"synth_eval_{i % 2}", "scroll": "PHerc0139", "pitch_um": 9.362}
                for i in range(len(eval_samples))
            ]
            ds_sha = hashlib.sha256(b"".join(s["ct"].tobytes() for s in train_samples)).hexdigest()
            bank_meta = {
                "mode": "synthetic_dry_test",
                "dataset_sha256": ds_sha,
                "train_crops": len(train_samples),
                "val_same_scroll_crops": len(val_same_samples),
                "eval_crops": len(eval_samples),
            }
            eval_cache_root = None
        else:
            bank_meta = ds.build_s3_crop_bank(
                cache_root,
                segments=segments,
                crops_per_train_segment=crops_per_train_segment,
                crops_per_eval_segment=crops_per_eval_segment,
                crop_size_train=max(crop_size_train, block_size_train),
                crop_size_eval=crop_size_eval,
                seed=20261201,
                firewall=firewall,
            )
            ds_sha = bank_meta["dataset_sha256"]
            train_samples, _ = _load_crop_bank_samples(cache_root, "train")
            val_same_samples, val_same_recs = _load_crop_bank_samples(cache_root, "val_same_scroll")
            eval_samples, eval_recs = _load_crop_bank_samples(cache_root, "eval")
            eval_cache_root = cache_root

        hp = pilot.PilotHyperparams(
            crop_size_train=crop_size_train,
            crop_size_infer=crop_size_eval,
            stride_infer=max(8, crop_size_eval - 32),
            grad_accum_steps=2 if synthetic_dry_test else 4,
            max_updates_per_arm=max_updates,
            cu_budget_total=25.0 if pilot_version == "v1.1" else 30.0,
            cu_budget_per_arm=arm_cu_budget,
            lateral_mode="cubic",
            use_physics_channels=use_physics_channels,
        )

        torch.manual_seed(hp.seed)
        in_ch = 4 if hp.use_physics_channels else 1
        ref_model = m3d.build_crop_ink_3d(geometry=False, lateral_mode=hp.lateral_mode, in_channels=in_ch)
        shared_init = pilot._shared_encoder_decoder_state(ref_model)

        if force_updates is not None:
            n_updates = int(force_updates)
            meter_s = 0.0
        else:
            meter_s = meter_steady_state_sec_per_update(
                hp=hp,
                samples=train_samples,
                device=device,
                use_bf16=use_bf16,
                n_warmup=1,
                n_timed=3,
            )
            n_updates = pilot.compute_matched_updates_for_cu_budget(
                arm_cu_budget=arm_cu_budget,
                cu_per_hour=cu_rate,
                sec_per_update=meter_s,
                max_updates=max_updates,
            )

        rec_a = pilot.run_pilot_training_arm(
            arm_name="arm_a_ink_only",
            geometry=False,
            use_teacher=False,
            hp=hp,
            shared_init_state=copy.deepcopy(shared_init),
            samples=train_samples,
            n_updates=n_updates,
            out_dir=work_dir / "arm_a",
            firewall=firewall,
            device=device,
            use_bf16=use_bf16,
            dataset_sha256=ds_sha,
        )
        rec_b = pilot.run_pilot_training_arm(
            arm_name="arm_b_joint_cubic",
            geometry=True,
            use_teacher=False,
            hp=hp,
            shared_init_state=copy.deepcopy(shared_init),
            samples=train_samples,
            n_updates=n_updates,
            out_dir=work_dir / "arm_b",
            firewall=firewall,
            device=device,
            use_bf16=use_bf16,
            dataset_sha256=ds_sha,
        )
        ckpt_a_path = Path(rec_a["checkpoint_path"])
        ckpt_b_path = Path(rec_b["checkpoint_path"])

    # Explicitly document heads with zero training supervision in V1/V1.1 (e.g. `ir` when ir_mask.sum()==0)
    has_ir_sup = any(float(s["ir_mask"].sum()) > 0.0 for s in train_samples)
    expected_unused_b = [] if has_ir_sup else ["ir"]
    unexpected_unchanged_a = list(rec_a["unchanged_trainable_tensors"])
    unexpected_unchanged_b = [
        name
        for name in rec_b["unchanged_trainable_tensors"]
        if not any(name == h or name.startswith(f"{h}.") for h in expected_unused_b)
    ]

    model_a = m3d.build_crop_ink_3d(geometry=False, lateral_mode=hp.lateral_mode, in_channels=in_ch).to(device)
    model_a.load_state_dict(torch.load(ckpt_a_path, map_location=device)["state_dict"])
    model_b = m3d.build_crop_ink_3d(geometry=True, lateral_mode=hp.lateral_mode, in_channels=in_ch).to(device)
    model_b.load_state_dict(torch.load(ckpt_b_path, map_location=device)["state_dict"])

    eval_a, wins_a = evaluate_arm_on_eval_cubes(
        model_a,
        eval_samples,
        eval_recs,
        crop_size=crop_size_eval,
        stride=hp.stride_infer,
        device=device,
        use_bf16=use_bf16,
        cache_root=eval_cache_root,
    )
    eval_b, wins_b = evaluate_arm_on_eval_cubes(
        model_b,
        eval_samples,
        eval_recs,
        crop_size=crop_size_eval,
        stride=hp.stride_infer,
        device=device,
        use_bf16=use_bf16,
        cache_root=eval_cache_root,
    )

    n_boot = 200 if synthetic_dry_test else 2000
    paired_ci = (
        fw.paired_stratified_bootstrap_ap_diff(wins_a, wins_b, n_resamples=n_boot, seed=hp.seed)
        if wins_a and len(wins_a) == len(wins_b)
        else None
    )

    # Dual held-out diagnostic: same-scroll spatially-disjoint validation (PHerc0814)
    eval_same_a = eval_same_b = paired_ci_same = None
    if val_same_samples:
        eval_same_a, wins_same_a = evaluate_arm_on_eval_cubes(
            model_a,
            val_same_samples,
            val_same_recs,
            crop_size=crop_size_eval,
            stride=hp.stride_infer,
            device=device,
            use_bf16=use_bf16,
            cache_root=eval_cache_root,
        )
        eval_same_b, wins_same_b = evaluate_arm_on_eval_cubes(
            model_b,
            val_same_samples,
            val_same_recs,
            crop_size=crop_size_eval,
            stride=hp.stride_infer,
            device=device,
            use_bf16=use_bf16,
            cache_root=eval_cache_root,
        )
        paired_ci_same = (
            fw.paired_stratified_bootstrap_ap_diff(wins_same_a, wins_same_b, n_resamples=n_boot, seed=hp.seed)
            if wins_same_a and len(wins_same_a) == len(wins_same_b)
            else None
        )

    loc_a = m3d.verify_crop_locality(model_a.to("cpu"), crop_size=min(32, crop_size_eval))
    loc_b = m3d.verify_crop_locality(model_b.to("cpu"), crop_size=min(32, crop_size_eval))

    wall_s = round(time.monotonic() - t_pipeline_start, 2)
    est_cu = round(wall_s * cu_rate / 3600.0, 3)

    summary = {
        "schema": "vesuvius_ink3d_v1_pilot_results/v3",
        "pilot_version": pilot_version,
        "created_utc": datetime.now(UTC).isoformat(),
        "eval_only_reuse": bool(eval_only),
        "gpu_name": gpu_name,
        "top_tier_gpu": is_top_tier_gpu(gpu_name),
        "device": device,
        "cu_per_hour_assumed": cu_rate,
        "total_wall_seconds": wall_s,
        "estimated_cu_burned": est_cu,
        "meter_steady_state_sec_per_update": round(meter_s, 4),
        "matched_updates_per_arm": n_updates,
        "registry_audit": reg_audit,
        "roundtrip_geometry_check": rt_check,
        "crop_bank": bank_meta,
        "arm_a_receipt": rec_a,
        "arm_b_receipt": rec_b,
        "head_supervision_audit": {
            "expected_unused_heads_arm_a": [],
            "expected_unused_heads_arm_b": expected_unused_b,
            "unexpected_unchanged_tensors_arm_a": unexpected_unchanged_a,
            "unexpected_unchanged_tensors_arm_b": unexpected_unchanged_b,
        },
        "eval_same_scroll_arm_a": eval_same_a,
        "eval_same_scroll_arm_b": eval_same_b,
        "paired_bootstrap_same_scroll_b_minus_a": paired_ci_same,
        "eval_arm_a": eval_a,
        "eval_arm_b": eval_b,
        "paired_bootstrap_b_minus_a": paired_ci,
        "locality_arm_a": loc_a,
        "locality_arm_b": loc_b,
    }
    summary_p = work_dir / "PILOT_V1_RESULTS.json"
    summary_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    out_tar.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_tar, "w:gz") as tf:
        tf.add(summary_p, arcname="PILOT_V1_RESULTS.json")
        for sub in ("arm_a", "arm_b"):
            sp = work_dir / sub
            if sp.is_dir():
                tf.add(sp, arcname=sub)
        cb_man = cache_root / "crop_bank_manifest.json"
        if cb_man.is_file():
            tf.add(cb_man, arcname="crop_bank_manifest.json")

    tar_sha = fw.sha256_file(out_tar)
    done_sentinel.parent.mkdir(parents=True, exist_ok=True)
    done_sentinel.write_text(
        json.dumps(
            {
                "status": "ALL_INK3D_PILOT_DONE",
                "tar_sha256": tar_sha,
                "tar_bytes": out_tar.stat().st_size,
                "total_wall_seconds": wall_s,
                "estimated_cu_burned": est_cu,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return {
        "status": "ALL_INK3D_PILOT_DONE",
        "tar_path": str(out_tar),
        "tar_sha256": tar_sha,
        "tar_bytes": out_tar.stat().st_size,
        "summary_path": str(summary_p),
        "total_wall_seconds": wall_s,
        "estimated_cu_burned": est_cu,
        "locality_passed": bool(loc_a["passed_1e6"] and loc_b["passed_1e6"]),
        "paired_bootstrap_b_minus_a": paired_ci,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-test", action="store_true", help="Zero-CU local synthetic end-to-end pipeline dry-test.")
    ap.add_argument("--pilot-version", choices=("v1.1", "v1.0"), default="v1.1")
    ap.add_argument("--work-dir", "--out-dir", dest="work_dir", type=Path, default=Path("/content/ink3d_pilot_v1_1"))
    ap.add_argument("--out-tar", type=Path, default=Path("/content/ink3d_pilot_v1_1_results.tar.gz"))
    ap.add_argument("--done-sentinel", type=Path, default=Path("/content/ALL_INK3D_PILOT_DONE"))
    ap.add_argument("--crops-per-train-seg", type=int, default=8)
    ap.add_argument("--crops-per-eval-seg", type=int, default=8)
    ap.add_argument("--block-size-train", type=int, default=192)
    ap.add_argument("--arm-cu-budget", type=float, default=6.0)
    ap.add_argument("--max-updates", type=int, default=1200)
    ap.add_argument("--force-updates", type=int, default=None)
    ap.add_argument("--use-physics-channels", action="store_true")
    ap.add_argument("--require-top-tier-gpu", action="store_true")
    ap.add_argument(
        "--eval-only",
        action="store_true",
        help="Reuse existing crop_bank + saved checkpoints in --work-dir after asserting SHA-256 match vs receipts.",
    )
    args = ap.parse_args(argv)

    if args.dry_test:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            res = run_pilot_pipeline(
                work_dir=tmp / "work",
                out_tar=tmp / "ink3d_pilot_v1_1_results.tar.gz",
                done_sentinel=tmp / "ALL_INK3D_PILOT_DONE",
                pilot_version=args.pilot_version,
                block_size_train=24,
                crop_size_train=16,
                crop_size_eval=16,
                force_updates=2,
                use_physics_channels=args.use_physics_channels,
                synthetic_dry_test=True,
            )
            assert res["locality_passed"] is True
            print(json.dumps({"dry_test": "PASS", **res}, indent=2))
            return 0

    res = run_pilot_pipeline(
        work_dir=args.work_dir,
        out_tar=args.out_tar,
        done_sentinel=args.done_sentinel,
        pilot_version=args.pilot_version,
        crops_per_train_segment=args.crops_per_train_seg,
        crops_per_eval_segment=args.crops_per_eval_seg,
        block_size_train=args.block_size_train,
        arm_cu_budget=args.arm_cu_budget,
        max_updates=args.max_updates,
        force_updates=args.force_updates,
        use_physics_channels=args.use_physics_channels,
        require_top_tier_gpu=args.require_top_tier_gpu,
        eval_only=args.eval_only,
        synthetic_dry_test=False,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
