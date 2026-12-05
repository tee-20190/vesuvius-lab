#!/usr/bin/env python3
"""Colab Top-Tier GPU (G4 / H100 / A100 ONLY) Stage-1 PairedFaceStudent3D Runner.

Consumes the pre-staged, SHA-256 verified, det=+1 signed compact shard bank (`stage1_bank_20261204_det1`):
1. Enforces HoldoutFirewall (`gp_top_third_holdout.json` SHA `5ba6f0d5...`, `PHerc0841` 100% sealed,
   whole-scroll exclusions `0846B`/`0211`/`0841`/`0306B`, `<=256^3` & `<=2.5 mm` crop guard).
2. Excludes legacy DLS `Frag1` (`PHercParis2Fr47`) by default (`--include-frag1` opt-in False) and
   samples uniformly across physical parent scrolls (`0814`, `0009B`, `Paris4`, `1667`, `0257`).
3. Trains `PairedFaceStudent3D` with strict `SO(3)` det=+1 XY rotations (NO Z-flip, NO Z<->XY swaps),
   gauge-equivariant paired-face loss, step-scaled FP32 EMA, and uniform checkpoint soup (`soup_last4`).
4. Evaluates `raw_final`, `ema`, and `soup` on clean cross-scroll `eval_clean` (`PHerc0139-w040/w044`)
   + `val_same_scroll` (`PHerc0814-val`) while reporting `PHerc0139-w045` separately with
   `support_warning` — including 3-px centerline AUC/AP, matched `1/2/4/8%` blank FPR recall,
   Elai `-28 um` wrong-face bleed & air-spill ratios, single-crop locality `<=1e-6`, and `ms/tile`.
5. Packs SHA-256 verified results tarball + `ALL_STAGE1_PAIRED_FACE_DONE` sentinel.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import tarfile
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from vesuvius_lab import ink3d_arm_s_data as arm_s
from vesuvius_lab import ink3d_firewall as fw
from vesuvius_lab import ink3d_paired_face as pf
from vesuvius_lab import ink3d_pilot as pilot
from vesuvius_lab import ink3d_stage1_trainer as st1

TOP_TIER_GPU_TOKENS = ("h100", "g4", "rtx pro 6000", "blackwell", "a100")
BANK_MANIFEST_NAME = "arm_s_bank_manifest.json"
RELOAD_VARIANTS = ("raw_final", "ema", "soup")
# The reload check measured about 3.5 s and under 170 MB of extra host memory per variant at the production
# widths on a 6-thread CPU (2026-12-05); a run that has not finished all three in this time publishes without it.
RELOAD_CHECK_TIMEOUT_S = 900.0


def detect_gpu_name() -> tuple[str, bool]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=15,
        ).strip()
        return out.splitlines()[0].split(",", 1)[0].strip(), True
    except Exception:  # noqa: BLE001
        return "CPU", False


def is_top_tier_gpu(gpu_name: str) -> bool:
    low = gpu_name.lower()
    return any(tok in low for tok in TOP_TIER_GPU_TOKENS)


def _read_manifest_from_tar(bank_tar: Path) -> dict[str, Any]:
    """The bank's manifest, read by streaming through the tar without writing anything to disk (it is the last
    member, so this decompresses the tar once)."""
    with tarfile.open(bank_tar, "r|gz") as tf:
        for member in tf:
            if member.isfile() and member.name.removeprefix("./") == BANK_MANIFEST_NAME:
                fh = tf.extractfile(member)
                if fh is None:
                    break
                return json.loads(fh.read().decode("utf-8"))
    raise FileNotFoundError(f"{bank_tar} holds no top-level {BANK_MANIFEST_NAME}")


def _extract_bank_tar_if_needed(
    bank_tar: Path,
    work_dir: Path,
    *,
    check_manifest: Callable[[dict[str, Any]], Any] | None = None,
) -> tuple[Path, str]:
    """Unpack the bank tar into `work_dir / "extracted_bank"` unless an unpacking of the same tar is already there.

    If `check_manifest` is given, it sees the bank's manifest before any shard is written to disk, and a refusal
    (an exception) stops here with nothing unpacked. The manifest comes from a copy uploaded next to the tar
    (`arm_s_bank_manifest.json`), which must then be byte for byte the manifest the tar unpacks, or else from
    one streaming pass through the tar.
    """
    tar_sha = fw.sha256_file(bank_tar)
    extract_dir = work_dir / "extracted_bank"
    man = extract_dir / BANK_MANIFEST_NAME
    marker = extract_dir / ".extracted_tar_sha256"
    cached_sha = marker.read_text(encoding="utf-8").strip() if marker.is_file() else ""
    if (not man.is_file()) or (cached_sha != tar_sha):
        sidecar = Path(bank_tar).with_name(BANK_MANIFEST_NAME)
        use_sidecar = check_manifest is not None and sidecar.is_file()
        if check_manifest is not None:
            check_manifest(
                json.loads(sidecar.read_text(encoding="utf-8"))
                if use_sidecar
                else _read_manifest_from_tar(bank_tar)
            )
        if extract_dir.exists():
            shutil.rmtree(extract_dir)
        extract_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(bank_tar, "r:gz") as tf:
            tf.extractall(extract_dir, filter="data")
        if use_sidecar and (not man.is_file() or fw.sha256_file(man) != fw.sha256_file(sidecar)):
            raise fw.HoldoutViolationError(
                f"The manifest checked before unpacking ({sidecar}) is not the manifest {bank_tar} unpacks; "
                "refusing the bank"
            )
        marker.write_text(tar_sha + "\n", encoding="utf-8")
    return extract_dir, tar_sha


def _load_bank_splits(
    bank_dir: Path,
) -> tuple[dict[str, Any], arm_s.LazyShardCropBank, list[dict[str, Any]], arm_s.LazyShardCropBank, list[dict[str, Any]], arm_s.LazyShardCropBank, list[dict[str, Any]]]:
    man_path = bank_dir / BANK_MANIFEST_NAME
    manifest = json.loads(man_path.read_text(encoding="utf-8"))
    records = manifest["records"]
    # Every shard must be the file its record names, so the manifest's SHA-256 pins every byte trained on.
    for idx, r in enumerate(records):
        want = r.get("sha256")
        if not isinstance(want, str) or len(want) != 64:
            raise ValueError(f"Bank record {idx} ({r.get('rel_shard')}) carries no shard SHA-256 to verify")
        got = hashlib.sha256((bank_dir / str(r["rel_shard"])).read_bytes()).hexdigest()
        if got != want:
            raise ValueError(f"Bank shard {r.get('rel_shard')} has SHA-256 {got}, its record says {want}")

    def _make_split(split_name: str) -> tuple[arm_s.LazyShardCropBank, list[dict[str, Any]]]:
        sub_recs = [r for r in records if str(r.get("split")) == split_name]
        paths = [bank_dir / str(r["rel_shard"]) for r in sub_recs]
        return arm_s.LazyShardCropBank(paths, sub_recs), sub_recs

    tr_bank, tr_recs = _make_split("train")
    val_bank, val_recs = _make_split("val_same_scroll")
    ev_bank, ev_recs = _make_split("eval")
    return manifest, tr_bank, tr_recs, val_bank, val_recs, ev_bank, ev_recs


def _record_z_bounds(rec: dict[str, Any]) -> tuple[int, int] | None:
    """A record's native L0 z interval: `z_interval`, else `crop_origin_zyx` plus the crop's depth; None if neither."""
    z_iv = rec.get("z_interval")
    orig = rec.get("crop_origin_zyx")
    if isinstance(z_iv, (list, tuple)) and len(z_iv) == 2:
        return int(z_iv[0]), int(z_iv[1])
    if isinstance(orig, (list, tuple)) and len(orig) >= 1:
        shape_zyx = rec.get("shape_zyx")
        dz = int(rec.get("crop_size") or (shape_zyx[0] if isinstance(shape_zyx, (list, tuple)) and shape_zyx else 256))
        return int(orig[0]), int(orig[0]) + dz
    return None


def _check_record(firewall: fw.HoldoutFirewall, rec: dict[str, Any], context: str) -> str:
    """Identity, sealed scrolls and the reserved top third for one manifest record; returns its physical parent.

    The parent comes from the declared scroll and the volume ID together (`resolve_record_parent`: a listed
    volume decides it, and a declared scroll that disagrees is refused). A negative halo is refused. On a Grand
    Prize scroll the record needs native bounds on the canonical volume that end, with the halo, at or below
    `z_holdout_min` minus the 32-voxel moat: the trainer's rule for training boxes.
    """
    raw_p = str(rec.get("physical_parent") or rec.get("scroll") or "")
    vol = rec.get("volume_id")
    vol_id = None if vol is None else str(vol)
    halo = int(rec.get("halo_voxels") or 0)
    if halo < 0:
        raise fw.HoldoutViolationError(f"{context}: halo_voxels must be >= 0, got {halo}")
    parent = firewall.resolve_record_parent(raw_p, volume_id=vol_id, hf_row_path=rec.get("hf_row_path"))
    firewall.assert_not_sealed(parent, context=context)
    if parent in firewall.gp_volumes:
        bounds = _record_z_bounds(rec)
        if bounds is None:
            raise fw.HoldoutViolationError(f"{context}: {parent} record has no native L0 z_interval / crop_origin_zyx")
        firewall.assert_outside_reserved_top_third(
            raw_p,
            bounds[0],
            bounds[1],
            volume_id=vol_id,
            hf_row_path=rec.get("hf_row_path"),
            halo_voxels=halo,
            context=context,
        )
    return parent


def _cross_scroll_eval_parents(
    firewall: fw.HoldoutFirewall,
    val_recs: list[dict[str, Any]],
    ev_recs: list[dict[str, Any]],
) -> frozenset[str]:
    """Run `_check_record` on every val and eval record, and return the eval parents training must not touch.

    Reads manifest records only, so it runs before any shard payload is opened.
    """
    eval_parents: set[str] = set()
    for split_label, recs in (("val_same_scroll", val_recs), ("eval", ev_recs)):
        for idx, r in enumerate(recs):
            parent = _check_record(firewall, r, context=f"stage1 {split_label} record {idx}")
            if split_label == "eval":
                eval_parents.add(parent)
    return frozenset(eval_parents)


def check_bank_manifest(firewall: fw.HoldoutFirewall, manifest: dict[str, Any]) -> frozenset[str]:
    """Every firewall check a bank's manifest must pass before any shard is unpacked or read; returns the eval
    parents.

    The bank must have been built against this firewall's holdout manifest, and every record of every split
    passes `_check_record` (identity, no sealed scroll, no reserved top third, no negative halo), from the manifest
    alone. The trainer applies its full training-box rule (split leaks, exclusions) to the training records again
    when it builds its sampling pools.
    """
    if manifest.get("holdout_manifest_sha256") != firewall.manifest_sha256:
        raise fw.HoldoutViolationError(
            f"Bank manifest holdout SHA {manifest.get('holdout_manifest_sha256')} != firewall {firewall.manifest_sha256}"
        )
    records = list(manifest.get("records") or [])
    for idx, r in enumerate(records):
        _check_record(firewall, r, context=f"stage1 {r.get('split')} record {idx} of the manifest")
    return _cross_scroll_eval_parents(
        firewall,
        [r for r in records if str(r.get("split")) == "val_same_scroll"],
        [r for r in records if str(r.get("split")) == "eval"],
    )


def _reload_probe_crop(bank: arm_s.LazyShardCropBank, index: int = 0, size: int = 64) -> np.ndarray:
    """Centre crop of one training shard's CT, used only to compare reloaded checkpoints (no metrics).

    Pass an index the trainer drew from (`train_stage1_paired_face(...)["included_indices"]`), so the probe
    opens no shard that training did not already use.
    """
    ct = bank[int(index)]["ct"]
    side = min(int(size), int(min(ct.shape)))
    side -= side % 16
    if side < 32:
        raise ValueError(f"Training shard CT {ct.shape} is too small for a checkpoint reload probe")
    z0, y0, x0 = ((int(s) - side) // 2 for s in ct.shape)
    return np.ascontiguousarray(ct[z0 : z0 + side, y0 : y0 + side, x0 : x0 + side], dtype=np.float32)


def _write_results(res_path: Path, summary: dict[str, Any]) -> None:
    """Standard JSON even when a value is not finite (a failed check, a NaN gradient norm in the loss history)."""
    res_path.parent.mkdir(parents=True, exist_ok=True)
    res_path.write_text(json.dumps(st1.json_safe_floats(summary), indent=2, allow_nan=False), encoding="utf-8")


def _checkpoint_reload_checks(
    model: Any, train_res: dict[str, Any], tr_bank: Any, *, probe_size: int, soft_gate: bool
) -> dict[str, Any]:
    """Every saved checkpoint must reload from disk to the weights and predictions trained, with the right variant
    label. Each check runs on CPU, where it is deterministic, on a CPU copy of `model` (nothing is allocated on
    the GPU), with one probe crop from a shard training drew. A failure, including an exception, is recorded."""
    receipt: dict[str, Any] = {}
    try:
        probe_ct = _reload_probe_crop(tr_bank, index=train_res["included_indices"][0], size=probe_size)
        probe_error = None
    except Exception as exc:  # noqa: BLE001 - recorded as a failed check, never fatal
        probe_ct, probe_error = None, f"{type(exc).__name__}: {exc}"
    for var_name in RELOAD_VARIANTS:
        if probe_ct is None:
            receipt[var_name] = {"passed": False, "variant": var_name, "error": f"probe: {probe_error}"}
            continue
        ck: Any = None
        try:
            ck = train_res["receipt"]["checkpoints"][var_name]
            receipt[var_name] = st1.verify_checkpoint_round_trip(
                model,
                train_res["state_dicts"][var_name],
                Path(ck["path"]),
                probe_ct,
                device="cpu",
                expected_sha256=ck["sha256"],
                expected_variant=var_name,
                soft_gate=soft_gate,
            )
        except Exception as exc:  # noqa: BLE001 - recorded as a failed check, never fatal
            receipt[var_name] = {
                "passed": False,
                "variant": var_name,
                "checkpoint_path": ck.get("path") if isinstance(ck, dict) else None,
                "error": f"{type(exc).__name__}: {exc}",
            }
    return receipt


def _bounded_reload_checks(
    model: Any,
    train_res: dict[str, Any],
    tr_bank: Any,
    *,
    probe_size: int,
    soft_gate: bool,
    timeout_s: float,
) -> tuple[dict[str, Any], bool]:
    """`_checkpoint_reload_checks` in a daemon worker thread, given at most `timeout_s` seconds. A check that has
    not finished by then is abandoned (the process can still exit) and recorded as timed out, so a stalled read
    cannot hold the run's publication."""
    box: dict[str, Any] = {}

    def _work() -> None:
        try:
            box["receipt"] = _checkpoint_reload_checks(
                model, train_res, tr_bank, probe_size=probe_size, soft_gate=soft_gate
            )
        except BaseException as exc:  # noqa: BLE001 - recorded as a failed check, never fatal
            box["error"] = f"{type(exc).__name__}: {exc}"

    worker = threading.Thread(target=_work, name="stage1-checkpoint-reload-check", daemon=True)
    t_start = time.monotonic()
    worker.start()
    worker.join(float(timeout_s))
    if worker.is_alive():
        error = f"timed out: not finished after {float(timeout_s):g} s, abandoned so the run could publish"
        receipt = {v: {"passed": False, "variant": v, "error": error} for v in RELOAD_VARIANTS}
    elif "error" in box:
        receipt = {v: {"passed": False, "variant": v, "error": box["error"]} for v in RELOAD_VARIANTS}
    else:
        receipt = box["receipt"]
    for entry in receipt.values():
        entry.setdefault("wall_seconds_all_variants", round(time.monotonic() - t_start, 3))
    ok = set(receipt) == set(RELOAD_VARIANTS) and all(v.get("passed") is True for v in receipt.values())
    return receipt, ok


def _build_synthetic_dry_bank(root: Path, seed: int = 20261204) -> Path:
    bank_dir = root / "syn_bank"
    shards_dir = bank_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    recs: list[dict[str, Any]] = []
    # Include 2 donor parents + 1 blank parent + 1 Frag1 (to verify default exclusion!)
    specs = [
        ("train", "PHerc0814", "PHerc0814-syn", "ink", True),
        ("train", "PHerc0814", "PHerc0814-syn", "blank", False),
        ("train", "PHerc0009B", "PHerc0009B-syn", "ink", True),
        ("train", "PHerc0257", "PHerc0257-syn", "window_scale_blank", False),
        ("train", "PHercParis2Fr47", "Frag1-syn", "frag1_degraded_ir", True),
        ("val_same_scroll", "PHerc0814", "PHerc0814-20260226000000-val", "eval", True),
        ("eval", "PHerc0139", "PHerc0139-w040", "eval", True),
        ("eval", "PHerc0139", "PHerc0139-w045", "eval", True),
    ]
    for idx, (split, scroll, seg_id, kind, has_ink) in enumerate(specs):
        s = pilot.generate_synthetic_scroll_crop(32, seed=seed + idx, has_ink=has_ink)
        if kind == "window_scale_blank":
            s["ink"] = np.zeros_like(s["ink"])
        sp = shards_dir / f"syn_{idx:03d}.npz"
        m = arm_s.save_compact_crop_shard(s, sp, handedness_det=1.0)
        m.update(
            {
                "split": split,
                "scroll": scroll,
                "physical_parent": scroll,
                "segment_id": seg_id,
                "kind": kind,
                "pitch_um": 9.362,
                "rel_shard": f"shards/{sp.name}",
                "ink_positive_vox": int((s["ink"] > 0.5).sum()),
                "recto_normal_sign_applied": 1,
            }
        )
        if scroll == "PHerc0257":
            m["volume_id"] = "20250821151750"
            m["crop_origin_zyx"] = [1000, 1000, 1000]
            m["z_interval"] = [1000, 1032]
        recs.append(m)
    arm_s.write_shard_bank_manifest(
        bank_dir,
        recs,
        firewall_sha256=fw.EXPECTED_HOLDOUT_MANIFEST_SHA256,
        allow_gp_lower=True,
        allow_pherc1447_lower=False,
        firewall=fw.HoldoutFirewall(),
    )
    return bank_dir


def run_stage1_job(
    *,
    bank_dir: Path,
    out_dir: Path,
    cfg: st1.Stage1PairedFaceConfig,
    device: str = "cpu",
    use_bf16: bool = False,
    n_updates: int | None = None,
    max_eval_cubes: int | None = None,
    eval_variants: tuple[str, ...] = ("raw_final", "ema", "soup"),
    out_tar: Path | None = None,
    done_sentinel: Path | None = None,
    bank_tar_sha256: str | None = None,
    reload_timeout_s: float = RELOAD_CHECK_TIMEOUT_S,
) -> dict[str, Any]:
    t0 = time.monotonic()
    firewall = fw.HoldoutFirewall()
    # The firewall checks on every record of every split, from the manifest alone, before any shard payload is
    # opened (the bank loader below hashes each shard file but does not decode it).
    cross_scroll_eval_parents = check_bank_manifest(
        firewall, json.loads((bank_dir / BANK_MANIFEST_NAME).read_text(encoding="utf-8"))
    )
    manifest, tr_bank, tr_recs, val_bank, val_recs, ev_bank, ev_recs = _load_bank_splits(bank_dir)

    dataset_sha = fw.sha256_file(bank_dir / BANK_MANIFEST_NAME)

    train_res = st1.train_stage1_paired_face(
        cfg=cfg,
        train_bank=tr_bank,
        train_records=tr_recs,
        out_dir=out_dir / "checkpoints",
        firewall=firewall,
        device=device,
        use_bf16=use_bf16,
        dataset_sha256=dataset_sha,
        n_updates_override=n_updates,
        eval_parents=cross_scroll_eval_parents,
        allow_gp_lower=bool(manifest.get("allow_gp_lower", True)),
        allow_pherc1447_lower=bool(manifest.get("allow_pherc1447_lower", False)),
    )
    model = train_res["model"]
    state_dicts = train_res["state_dicts"]

    # Locality proof (strict <=2.5 mm single-crop invariance)
    loc_crop = min(64, int(cfg.crop_size_infer))
    locality_receipt = pf.assert_single_crop_locality_invariance(
        model,
        crop_size=loc_crop,
        pitch_um=9.362,
        device=device,
        apply_narrow_writeout=True,
        soft_gate=cfg.soft_gate_eval,
    )

    def _slice_split(bank, recs):
        if max_eval_cubes is None or len(recs) <= max_eval_cubes:
            return [bank[i] for i in range(len(recs))], list(recs)
        # Keep stratified representation across segments when capped (e.g. CPU smoke)
        picked_idx: list[int] = []
        seen_segs: dict[str, int] = {}
        for i, r in enumerate(recs):
            sid = str(r.get("segment_id") or r.get("scroll"))
            if seen_segs.get(sid, 0) < 1:
                picked_idx.append(i)
                seen_segs[sid] = 1
        for i in range(len(recs)):
            if len(picked_idx) >= max_eval_cubes:
                break
            if i not in picked_idx:
                picked_idx.append(i)
        picked_idx = sorted(picked_idx[:max_eval_cubes])
        return [bank[i] for i in picked_idx], [recs[i] for i in picked_idx]

    val_samples, val_sub_recs = _slice_split(val_bank, val_recs)
    ev_samples, ev_sub_recs = _slice_split(ev_bank, ev_recs)

    eval_by_variant: dict[str, Any] = {}
    for var_name in eval_variants:
        if var_name not in state_dicts:
            continue
        model.load_state_dict(state_dicts[var_name])
        model.to(device)
        eval_by_variant[var_name] = {
            "eval_cross_scroll": st1.evaluate_stage1_paired_face(
                model,
                ev_samples,
                ev_sub_recs,
                crop_size=cfg.crop_size_infer,
                core_size=cfg.core_size_infer,
                stride=cfg.stride_infer,
                soft_gate=cfg.soft_gate_eval,
                device=device,
                use_bf16=use_bf16,
                cache_root=bank_dir,
                seed=cfg.seed + 101,
            ),
            "val_same_scroll": st1.evaluate_stage1_paired_face(
                model,
                val_samples,
                val_sub_recs,
                crop_size=cfg.crop_size_infer,
                core_size=cfg.core_size_infer,
                stride=cfg.stride_infer,
                soft_gate=cfg.soft_gate_eval,
                device=device,
                use_bf16=use_bf16,
                cache_root=bank_dir,
                seed=cfg.seed + 202,
            ),
        }

    summary = {
        "schema": "vesuvius_stage1_paired_face_results_v1",
        "created_utc": datetime.now(UTC).isoformat(),
        "device": device,
        "use_bf16": bool(use_bf16),
        "bank_manifest_schema": manifest.get("schema"),
        "bank_tar_sha256": bank_tar_sha256,
        "dataset_sha256": dataset_sha,
        "holdout_manifest_sha256": firewall.manifest_sha256,
        "config": asdict(cfg),
        "locality_receipt": locality_receipt,
        "checkpoint_reload_passed": None,
        "checkpoint_reload_receipt": {"status": "not run yet: training and evaluation are published first"},
        "training_receipt": train_res["receipt"],
        "evaluations": eval_by_variant,
        "wall_seconds": round(time.monotonic() - t0, 2),
    }
    res_path = out_dir / "STAGE1_PAIRED_FACE_RESULTS.json"
    # Training, locality and evaluation are on disk before the reload diagnostic runs, so neither a stall nor a
    # killed process during that check can lose them. The check runs on CPU in a worker thread with a time limit;
    # its result (or its timeout) then goes into the same file, and the archive and sentinel follow.
    _write_results(res_path, summary)
    reload_receipt, reload_ok = _bounded_reload_checks(
        model,
        train_res,
        tr_bank,
        probe_size=loc_crop,
        soft_gate=cfg.soft_gate_eval,
        timeout_s=reload_timeout_s,
    )
    if not reload_ok:
        print(f"WARNING: a saved checkpoint does not reload to the same predictions: {reload_receipt}", flush=True)
    summary["checkpoint_reload_passed"] = reload_ok
    summary["checkpoint_reload_receipt"] = reload_receipt
    summary["wall_seconds"] = round(time.monotonic() - t0, 2)
    _write_results(res_path, summary)

    tar_sha = None
    tar_bytes = 0
    if out_tar is not None:
        out_tar.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(out_tar, "w:gz", compresslevel=1) as tf:
            for p in sorted(out_dir.rglob("*")):
                if p.is_file():
                    tf.add(p, arcname=str(p.relative_to(out_dir)).replace("\\", "/"))
        tar_sha = fw.sha256_file(out_tar)
        tar_bytes = int(out_tar.stat().st_size)

    if done_sentinel is not None:
        done_sentinel.parent.mkdir(parents=True, exist_ok=True)
        done_payload = {
            "status": "ALL_STAGE1_PAIRED_FACE_DONE",
            "created_utc": datetime.now(UTC).isoformat(),
            "results_json": str(res_path),
            "results_sha256": fw.sha256_file(res_path),
            "tar_path": str(out_tar) if out_tar is not None else None,
            "tar_bytes": tar_bytes,
            "tar_sha256": tar_sha,
            "checkpoint_reload_passed": reload_ok,
            "wall_seconds": summary["wall_seconds"],
        }
        done_sentinel.write_text(json.dumps(done_payload, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage-1 PairedFaceStudent3D Colab Top-Tier GPU Runner")
    ap.add_argument("--prebuilt-bank-dir", type=Path, default=None)
    ap.add_argument("--prebuilt-bank-tar", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("/content/stage1_paired_face_out"))
    ap.add_argument("--out-tar", type=Path, default=None)
    ap.add_argument("--done-sentinel", type=Path, default=None)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--require-top-tier-gpu", action="store_true")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--widths", type=str, default="32,48,80,128,192")
    ap.add_argument("--separate-ink-decoder", action="store_true")
    ap.add_argument("--no-grad-checkpoint", action="store_true")
    ap.add_argument("--crop-size-train", type=int, default=192)
    ap.add_argument("--crop-size-infer", type=int, default=256)
    ap.add_argument("--core-size-infer", type=int, default=192)
    ap.add_argument("--stride-infer", type=int, default=192)
    ap.add_argument("--grad-accum-steps", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--max-updates", type=int, default=800)
    ap.add_argument("--include-frag1", action="store_true")
    ap.add_argument("--exclude-parents", type=str, default="")
    ap.add_argument("--centerline-brier-nnpu", action="store_true")
    ap.add_argument("--use-verso-90-negatives", action="store_true")
    ap.add_argument("--soft-gate-eval", action="store_true")
    ap.add_argument("--allow-unsigned-legacy", action="store_true")
    ap.add_argument("--max-eval-cubes", type=int, default=None)
    ap.add_argument("--eval-variants", type=str, default="raw_final,ema,soup")
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--dry-test", action="store_true")
    args = ap.parse_args(argv)

    if args.dry_test:
        with tempfile.TemporaryDirectory() as td:
            tp = Path(td)
            syn_bank = _build_synthetic_dry_bank(tp, seed=args.seed)
            dry_cfg = st1.Stage1PairedFaceConfig(
                seed=args.seed,
                widths=(16, 24, 32, 48, 64),
                separate_ink_decoder=bool(args.separate_ink_decoder),
                use_grad_checkpoint=False,
                crop_size_train=32,
                crop_size_infer=32,
                core_size_infer=32,
                stride_infer=32,
                grad_accum_steps=2,
                max_updates=2,
                include_frag1=False,
                centerline_brier_nnpu=bool(args.centerline_brier_nnpu),
                use_verso_90_negatives=bool(args.use_verso_90_negatives),
                soft_gate_eval=bool(args.soft_gate_eval),
                blank_surround_prob=0.0,
            )
            res = run_stage1_job(
                bank_dir=syn_bank,
                out_dir=tp / "out",
                cfg=dry_cfg,
                device="cpu",
                use_bf16=False,
                n_updates=2,
                eval_variants=("raw_final", "ema", "soup"),
                out_tar=tp / "dry_results.tar.gz",
                done_sentinel=tp / "ALL_STAGE1_PAIRED_FACE_DONE",
            )
            tr = res["training_receipt"]
            assert tr["updated_trainable_tensors"] == tr["total_trainable_tensors"], (
                f"Silent-drift defect in dry-test: unchanged={tr['unchanged_trainable_tensors']}"
            )
            # AdamW's weight decay moves a weight whose gradient is all zero, so "updated" alone proves nothing:
            # every trainable tensor must also have had a finite, non-zero gradient.
            assert tr["gradient_audit_passed"] is True, (
                f"Gradient audit failed in dry-test: zero-gradient tensors={tr['zero_grad_trainable_tensors']}, "
                f"non-finite={tr['nonfinite_grad_trainable_tensors']}"
            )
            assert tr["terms_never_supervised"] == [], (
                f"Loss terms never supervised in dry-test (kept alive by a fallback alone): {tr['terms_never_supervised']}"
            )
            assert tr["sampling_pools"]["skipped_frag1"] == 1
            assert "eval_w045_diagnostic" in res["evaluations"]["ema"]["eval_cross_scroll"]
            reload_rx = res["checkpoint_reload_receipt"]
            assert res["checkpoint_reload_passed"] is True, f"Checkpoint reload mismatch: {reload_rx}"
            reload_diffs = [v.get("max_abs_diff") for v in reload_rx.values()]
            print(
                json.dumps(
                    {
                        "dry_test": "PASS",
                        "updated_tensors": f"{tr['updated_trainable_tensors']}/{tr['total_trainable_tensors']}",
                        "nonzero_grad_tensors": (
                            f"{tr['nonzero_grad_trainable_tensors']}/{tr['total_trainable_tensors']}"
                        ),
                        "checkpoint_reload_max_abs_diff": (
                            max(reload_diffs) if all(isinstance(d, float) for d in reload_diffs) else None
                        ),
                        "locality_max_diff": res["locality_receipt"]["max_abs_diff"],
                        "eval_clean_segments": res["evaluations"]["ema"]["eval_cross_scroll"]["eval_clean"]["segments"],
                        "w045_warning": res["evaluations"]["ema"]["eval_cross_scroll"]["eval_w045_diagnostic"]["support_warning"],
                    },
                    indent=2,
                )
            )
        return 0

    if args.require_top_tier_gpu:
        gpu_name, has_gpu = detect_gpu_name()
        if not has_gpu or not is_top_tier_gpu(gpu_name):
            raise SystemExit(
                f"REFUSING GPU RUN: --require-top-tier-gpu enforced (G4/H100/A100 ONLY), detected {gpu_name!r}"
            )

    bank_tar_sha: str | None = None
    if args.prebuilt_bank_dir is not None:
        bank_dir = args.prebuilt_bank_dir
    elif args.prebuilt_bank_tar is not None:
        bank_dir, bank_tar_sha = _extract_bank_tar_if_needed(
            args.prebuilt_bank_tar,
            args.out_dir,
            check_manifest=lambda manifest: check_bank_manifest(fw.HoldoutFirewall(), manifest),
        )
    else:
        raise SystemExit("Must pass --prebuilt-bank-dir or --prebuilt-bank-tar (or --dry-test)")

    widths = tuple(int(v.strip()) for v in args.widths.split(",") if v.strip())
    excl = tuple(v.strip() for v in args.exclude_parents.split(",") if v.strip())
    ev_vars = tuple(v.strip() for v in args.eval_variants.split(",") if v.strip())
    cfg = st1.Stage1PairedFaceConfig(
        seed=int(args.seed),
        widths=widths,
        separate_ink_decoder=bool(args.separate_ink_decoder),
        use_grad_checkpoint=not bool(args.no_grad_checkpoint),
        crop_size_train=int(args.crop_size_train),
        crop_size_infer=int(args.crop_size_infer),
        core_size_infer=int(args.core_size_infer),
        stride_infer=int(args.stride_infer),
        grad_accum_steps=int(args.grad_accum_steps),
        lr=float(args.lr),
        max_updates=int(args.max_updates),
        include_frag1=bool(args.include_frag1),
        exclude_parents=excl,
        allow_unsigned_legacy=bool(args.allow_unsigned_legacy),
        centerline_brier_nnpu=bool(args.centerline_brier_nnpu),
        use_verso_90_negatives=bool(args.use_verso_90_negatives),
        soft_gate_eval=bool(args.soft_gate_eval),
    )
    res = run_stage1_job(
        bank_dir=bank_dir,
        out_dir=args.out_dir,
        cfg=cfg,
        device=args.device,
        use_bf16=bool(args.bf16),
        max_eval_cubes=args.max_eval_cubes,
        eval_variants=ev_vars,
        out_tar=args.out_tar,
        done_sentinel=args.done_sentinel,
        bank_tar_sha256=bank_tar_sha,
    )
    print(json.dumps({"status": "OK", "wall_seconds": res["wall_seconds"], "out_dir": str(args.out_dir)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
