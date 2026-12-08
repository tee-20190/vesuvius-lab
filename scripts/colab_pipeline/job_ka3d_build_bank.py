"""CPU-hm Offloaded Compact Crop-Bank Builder for KA-3D Arm S (ZERO GPU / ZERO torch required!).

Streams donor scroll blocks (`PILOT_V2_0_SEGMENTS`), real `Frag1` (`PHercParis2Fr47`) continuous
optical IR + MTF/NPS-degraded blocks, and optional window-scale blank scroll blocks (`PHerc0257`
Cluster A strictly below `z_holdout_min = 12,581`) on a cheap `CPU-hm` VM, encoding every block
into compact `uint8`/`int8` compressed `.npz` shards (`~8x` lower RAM, `~30x` smaller on disk).

Top-tier GPU VMs then load this prebuilt shard bank via `job_ink3d_pilot.py --pilot-version arm_s
--prebuilt-bank-dir <dir>` and spend >=90% of billed GPU wall time strictly in optimizer steps.
Once `scripts/verify_and_sign_stage1_bank.py` has signed the bank det=+1, Stage 1 trains on it with
`job_stage1_paired_face.py` (or `job_ink3d_pilot.py --pilot-version paired_face`); the older versions
refuse a signed bank unless --legacy-model-on-signed-bank is passed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tarfile
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from vesuvius_lab import ink3d_arm_s_data as arm_s
from vesuvius_lab import ink3d_dataset as ds
from vesuvius_lab import ink3d_firewall as fw
from vesuvius_lab import ink3d_pilot as pilot


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_arm_s_compact_bank(
    *,
    out_dir: Path,
    cache_dir: Path,
    out_tar: Path | None = None,
    done_sentinel: Path | None = None,
    crops_per_train_seg: int = 8,
    crops_per_eval_seg: int = 8,
    block_size_train: int = 192,
    crop_size_eval: int = 160,
    frag1_blocks: int = 4,
    blank_0257_blocks: int = 8,
    blank_mesh_dirs: list[Path] | None = None,
    allow_gp_lower: bool = True,
    allow_pherc1447_lower: bool = False,
    drive_mirror_dir: Path | None = None,
    seed: int = 20261202,
    synthetic_dry_test: bool = False,
) -> dict[str, Any]:
    t0 = time.monotonic()
    if int(block_size_train) > fw.MAX_PRIZE_CROP_VOXELS:
        raise fw.HoldoutViolationError(
            f"block_size_train={block_size_train} exceeds MAX_PRIZE_CROP_VOXELS={fw.MAX_PRIZE_CROP_VOXELS}"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = out_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    firewall = fw.HoldoutFirewall()

    all_records: list[dict[str, Any]] = []

    if synthetic_dry_test:
        # Fast offline dry-test building compact train + val + eval + blank shards (zero network, zero torch!)
        for i in range(4):
            s = pilot.generate_synthetic_scroll_crop(32, seed=seed + i, has_ink=(i % 2 == 0))
            sp = shards_dir / f"syn_train_{i:03d}.npz"
            m = arm_s.save_compact_crop_shard(s, sp)
            m.update(
                {
                    "kind": "window_scale_blank" if i == 3 else ("ink" if i % 2 == 0 else "blank"),
                    "split": "train",
                    "scroll": "SYN_TRAIN",
                    "segment_id": f"SYN_TRAIN_{i}",
                    "pitch_um": 9.362,
                    "rel_shard": f"shards/{sp.name}",
                    "ink_positive_vox": int((s["ink"] > 0.5).sum()),
                }
            )
            all_records.append(m)
        for split_name in ("val_same_scroll", "eval"):
            for i in range(2):
                s = pilot.generate_synthetic_scroll_crop(24, seed=seed + 100 + i, has_ink=(i == 0))
                sp = shards_dir / f"syn_{split_name}_{i:03d}.npz"
                m = arm_s.save_compact_crop_shard(s, sp)
                m.update(
                    {
                        "kind": "eval",
                        "split": split_name,
                        "scroll": "SYN_EVAL",
                        "segment_id": f"SYN_{split_name}",
                        "pitch_um": 9.362,
                        "rel_shard": f"shards/{sp.name}",
                        "ink_positive_vox": int((s["ink"] > 0.5).sum()),
                    }
                )
                all_records.append(m)
    else:
        # 1. Build standard V2.0 donor scroll blocks (with CT normal-peak snap & air-only recto void)
        raw_bank = ds.build_s3_crop_bank(
            cache_dir,
            segments=ds.PILOT_V2_0_SEGMENTS,
            crops_per_train_segment=int(crops_per_train_seg),
            crops_per_eval_segment=int(crops_per_eval_seg),
            crop_size_train=block_size_train,
            crop_size_eval=crop_size_eval,
            seed=seed,
            firewall=firewall,
            snap_to_ct_peak=True,
            max_snap_um=35.0,
            air_only_recto_void=True,
            save_compact_u8=True,
        )
        import numpy as np

        copied_eval_assets: set[str] = set()
        for idx, rec in enumerate(raw_bank["records"]):
            src_rel = rec.get("path") or rec["npz_path"]
            src_npz = cache_dir / src_rel
            sp = shards_dir / f"donor_{rec['split']}_{idx:04d}.npz"
            with np.load(src_npz, allow_pickle=False) as z_chk:
                already_compact = "shard_format" in z_chk.files and str(z_chk["shard_format"]) == "compact_u8_v1"
                compact_shape = [int(v) for v in z_chk["ct_u8"].shape] if already_compact else []
                compact_det = float(z_chk["handedness_det"]) if "handedness_det" in z_chk.files else None
            if already_compact:
                shutil.copy2(src_npz, sp)
                m = {
                    "path": str(sp),
                    "bytes": int(sp.stat().st_size),
                    "sha256": _sha256_file(sp),
                    "shape_zyx": compact_shape,
                    "shard_format": "compact_u8_v1",
                    "handedness_det": compact_det,
                    "canonicalized_det1": bool(compact_det is not None),
                }
                ink_pos = int(rec.get("ink_voxels_pos", 0))
            else:
                sample = arm_s.load_compact_crop_shard(src_npz)
                sign_applied = rec.get("recto_normal_sign_applied")
                is_signed_det1 = (
                    rec.get("canonicalized_det1") is True
                    and isinstance(sign_applied, (int, float))
                    and not isinstance(sign_applied, bool)
                    and sign_applied in (1, -1)
                )
                m = arm_s.save_compact_crop_shard(
                    sample,
                    sp,
                    handedness_det=(1.0 if is_signed_det1 else None),
                )
                ink_pos = int((sample["ink"] > 0.5).sum())
            rec_copy = dict(rec)
            rec_copy.update(m)
            rec_copy["rel_shard"] = f"shards/{sp.name}"
            rec_copy["ink_positive_vox"] = ink_pos
            # Bundle eval/val 2D mesh & ground-truth label assets so GPU VMs run 100% offline 2D slab eval
            if rec.get("split") in ("val_same_scroll", "eval"):
                for asset_key in ("mesh_dir", "ink_2d_path", "sup_2d_path"):
                    rel_a = rec.get(asset_key)
                    if not rel_a or rel_a in copied_eval_assets:
                        continue
                    src_a = cache_dir / rel_a
                    dst_a = out_dir / rel_a
                    if src_a.is_dir():
                        dst_a.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copytree(src_a, dst_a, dirs_exist_ok=True)
                        copied_eval_assets.add(str(rel_a))
                    elif src_a.is_file():
                        dst_a.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(src_a, dst_a)
                        copied_eval_assets.add(str(rel_a))
            all_records.append(rec_copy)

        # 2. Real Frag1 (PHercParis2Fr47) continuous optical IR + MTF/NPS-degraded blocks
        if int(frag1_blocks) > 0:
            f_recs = arm_s.build_frag1_degraded_ir_blocks(
                shards_dir,
                cache_dir,
                n_blocks=int(frag1_blocks),
                block_size=min(block_size_train, 160),
                seed=seed + 700,
            )
            for r in f_recs:
                r["rel_shard"] = f"shards/{Path(r['path']).name}"
                all_records.append(r)

        # 3. Real window-scale blank scroll blocks (PHerc0257 Cluster A strictly below z_holdout_min=12,581!)
        if int(blank_0257_blocks) > 0 and blank_mesh_dirs:
            b_recs = arm_s.build_blank_scroll_blocks(
                blank_mesh_dirs,
                shards_dir,
                cache_dir,
                firewall,
                n_blocks=int(blank_0257_blocks),
                block_size=block_size_train,
                seed=seed + 900,
                allow_gp_lower=allow_gp_lower,
            )
            for r in b_recs:
                r["rel_shard"] = f"shards/{Path(r['path']).name}"
                r["ink_positive_vox"] = 0
                all_records.append(r)

    manifest_path = arm_s.write_shard_bank_manifest(
        out_dir,
        all_records,
        firewall_sha256=firewall.manifest_sha256,
        allow_gp_lower=allow_gp_lower,
        allow_pherc1447_lower=allow_pherc1447_lower,
        firewall=firewall,
    )
    manifest_sha = _sha256_file(manifest_path)

    mirrored_to = None
    if drive_mirror_dir is not None:
        drive_mirror_dir.mkdir(parents=True, exist_ok=True)
        shutil.copytree(out_dir, drive_mirror_dir, dirs_exist_ok=True)
        mirrored_to = str(drive_mirror_dir)

    tar_sha = None
    tar_bytes = 0
    if out_tar is not None:
        out_tar.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(out_tar, "w:gz", compresslevel=1) as tf:
            tf.add(manifest_path, arcname="arm_s_bank_manifest.json")
            for p in sorted(shards_dir.glob("*.npz")):
                tf.add(p, arcname=f"shards/{p.name}")
            # Pack bundled eval/val 2D mesh & label assets (if present)
            for p in sorted(out_dir.rglob("*")):
                if p.is_file() and p != manifest_path and p.parent != shards_dir:
                    tf.add(p, arcname=str(p.relative_to(out_dir)).replace("\\", "/"))
        tar_sha = _sha256_file(out_tar)
        tar_bytes = int(out_tar.stat().st_size)

    result = {
        "schema": "ka3d_arm_s_build_bank_receipt_v1",
        "status": "ALL_ARM_S_BANK_DONE",
        "dry_test": bool(synthetic_dry_test),
        "created_utc": datetime.now(UTC).isoformat(),
        "out_dir": str(out_dir),
        "manifest_path": str(manifest_path),
        "manifest_sha256": manifest_sha,
        "holdout_manifest_sha256": firewall.manifest_sha256,
        "n_shards": len(all_records),
        "total_shard_bytes": sum(int(r.get("bytes", 0)) for r in all_records),
        "tar_path": str(out_tar) if out_tar is not None else None,
        "tar_sha256": tar_sha,
        "tar_bytes": tar_bytes,
        "drive_mirror_dir": mirrored_to,
        "wall_seconds": round(time.monotonic() - t0, 2),
    }
    if done_sentinel is not None:
        done_sentinel.parent.mkdir(parents=True, exist_ok=True)
        done_sentinel.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="CPU-hm Compact Shard Bank Builder for KA-3D Arm S (zero torch)")
    ap.add_argument("--out-dir", type=Path, default=Path("/content/arm_s_bank"))
    ap.add_argument("--cache-dir", type=Path, default=Path("/content/arm_s_cache"))
    ap.add_argument("--out-tar", type=Path, default=Path("/content/arm_s_compact_bank.tar.gz"))
    ap.add_argument("--done-sentinel", type=Path, default=Path("/content/ALL_ARM_S_BANK_DONE"))
    ap.add_argument("--crops-per-train-seg", type=int, default=8)
    ap.add_argument("--crops-per-eval-seg", type=int, default=8)
    ap.add_argument("--block-size-train", type=int, default=192)
    ap.add_argument("--crop-size-eval", type=int, default=160)
    ap.add_argument("--frag1-blocks", type=int, default=4)
    ap.add_argument("--blank-0257-blocks", type=int, default=8)
    ap.add_argument("--blank-mesh-dirs", type=str, default="")
    ap.add_argument("--allow-gp-lower", action="store_true", default=True)
    ap.add_argument("--allow-pherc1447-lower", action="store_true", default=False)
    ap.add_argument("--drive-mirror-dir", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=20261202)
    ap.add_argument("--dry-test", action="store_true")
    args = ap.parse_args(argv)

    if args.dry_test:
        with tempfile.TemporaryDirectory() as td:
            tp = Path(td)
            res = build_arm_s_compact_bank(
                out_dir=tp / "bank",
                cache_dir=tp / "cache",
                out_tar=tp / "bank.tar.gz",
                done_sentinel=tp / "DONE",
                synthetic_dry_test=True,
            )
            print(json.dumps({"dry_test": "PASS", **res}, indent=2))
        return 0

    mesh_dirs = [Path(p.strip()) for p in args.blank_mesh_dirs.split(",") if p.strip()]
    res = build_arm_s_compact_bank(
        out_dir=args.out_dir,
        cache_dir=args.cache_dir,
        out_tar=args.out_tar,
        done_sentinel=args.done_sentinel,
        crops_per_train_seg=args.crops_per_train_seg,
        crops_per_eval_seg=args.crops_per_eval_seg,
        block_size_train=args.block_size_train,
        crop_size_eval=args.crop_size_eval,
        frag1_blocks=args.frag1_blocks,
        blank_0257_blocks=args.blank_0257_blocks,
        blank_mesh_dirs=mesh_dirs,
        allow_gp_lower=args.allow_gp_lower,
        allow_pherc1447_lower=args.allow_pherc1447_lower,
        drive_mirror_dir=args.drive_mirror_dir,
        seed=args.seed,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
