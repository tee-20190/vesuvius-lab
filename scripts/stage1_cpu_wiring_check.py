#!/usr/bin/env python3
"""0-CU CPU check that the Stage 1 paired-face training path really trains on real bank pieces.

It runs the three checks the plan asks for before any Stage 1 GPU spend:

1. A real bank piece feeds its targets. For every training shard that training would use (Frag1 is
   skipped by default, as in training), one crop is built with the trainer's own crop, augmentation and
   batch code, and each unweighted loss term is differentiated on its own. A term built from real
   supervision has a non-zero gradient; a term that fell back to `x.sum() * 0.0` has an exactly zero one.
   (`l_lc` falls back to a small L2 pull, so its gradient alone proves nothing; `l_res` uses the same mask.)
2. Its heads get gradients: the gradient norm of every top-level module, per term and in total, and the
   count of weight tensors whose gradient is non-zero.
3. A saved checkpoint reloads to the same predictions: `job_stage1_paired_face.run_stage1_job` trains a few
   updates on the same bank, then reloads every saved checkpoint and compares all output heads, checks
   locality and runs the evaluation.

Writes CPU_WIRING_CHECK_RECEIPT.json to --out-dir and exits 1 if a check fails.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import time
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from vesuvius_lab import ink3d_firewall as fw
from vesuvius_lab import ink3d_paired_face as pf
from vesuvius_lab import ink3d_pilot as pilot
from vesuvius_lab import ink3d_stage1_trainer as st1

JOB_PATH = Path(__file__).resolve().parent / "colab_pipeline" / "job_stage1_paired_face.py"
RECEIPT_NAME = "CPU_WIRING_CHECK_RECEIPT.json"


def _load_stage1_job():
    spec = importlib.util.spec_from_file_location("job_stage1_paired_face", JOB_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {JOB_PATH}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _git_state() -> dict[str, Any]:
    repo = Path(__file__).resolve().parents[1]
    try:
        head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo, text=True, timeout=30
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=repo, text=True, timeout=30
            ).strip()
        )
    except (OSError, subprocess.SubprocessError):
        return {"head": None, "dirty": None}
    return {"head": head, "dirty": dirty}


def _grad_norms_by_module(
    named_params: list[tuple[str, Any]], grads: list[Any]
) -> dict[str, float]:
    sq: dict[str, float] = {}
    for (name, _), g in zip(named_params, grads, strict=True):
        top = name.split(".", 1)[0]
        sq[top] = sq.get(top, 0.0) + (
            0.0 if g is None else float(g.detach().double().pow(2).sum().item())
        )
    return {k: round(v**0.5, 10) for k, v in sorted(sq.items())}


def check_piece(
    model, sample: dict[str, np.ndarray], rec: dict[str, Any], cfg, seed: int
) -> dict[str, Any]:
    """Build one training-style crop from a real shard and differentiate every loss term on its own."""
    import torch

    rng = np.random.default_rng(seed)
    is_blank = str(rec.get("kind") or "") == "window_scale_blank"
    prefer_ink = None if is_blank else bool(int(rec.get("ink_positive_vox", 0)) > 0)
    sub = pilot.sample_random_subcrop(sample, cfg.crop_size_train, rng, prefer_ink=prefer_ink)
    aug = st1.augment_stage1_crop_det1(
        sub,
        rng,
        blank_surround_prob=cfg.blank_surround_prob,
        axial_blur_max_sigma=cfg.axial_blur_max_sigma,
    )
    batch = pilot._sample_to_torch_batch(aug, use_physics_channels=False, device="cpu")
    n_len = torch.linalg.norm(batch["normal_xyz"], dim=1, keepdim=True)
    coverage = {
        "recto_mask_vox": int((batch["recto_mask"] > 0.5).sum()),
        "recto_pos_vox": int(((batch["recto"] > 0.5) & (batch["recto_mask"] > 0.5)).sum()),
        "ink_mask_vox": int((batch["ink_mask"] > 0.05).sum()),
        "ink_pos_vox": int(((batch["ink"] > 0.5) & (batch["ink_mask"] > 0.05)).sum()),
        "signed_normal_vox": int(((batch["normal_signed_mask"] > 0.5) & (n_len > 0.5)).sum()),
    }

    named = list(model.named_parameters())
    params = [p for _, p in named]
    model.zero_grad(set_to_none=True)
    out = model(batch["ct"], apply_narrow_writeout=False)
    terms: dict[str, Any] = {}
    total, _ = st1.compute_paired_face_loss(
        out,
        batch,
        is_blank_shard=is_blank,
        label_smoothing=cfg.label_smoothing,
        centerline_brier_nnpu=cfg.centerline_brier_nnpu,
        use_verso_90_negatives=cfg.use_verso_90_negatives,
        ink_mlp=model.ink_mlp,
        terms_out=terms,
    )
    per_term: dict[str, Any] = {}
    for t_name, t_val in terms.items():
        if not t_val.requires_grad:
            per_term[t_name] = {
                "value": round(float(t_val.detach()), 6),
                "active": False,
                "modules_reached": [],
            }
            continue
        grads = torch.autograd.grad(t_val, params, retain_graph=True, allow_unused=True)
        norms = _grad_norms_by_module(named, list(grads))
        reached = sorted(k for k, v in norms.items() if v > 0.0)
        per_term[t_name] = {
            "value": round(float(t_val.detach()), 6),
            "active": bool(reached),
            "modules_reached": reached,
        }
    total.backward()
    seen: set[str] = set()
    st1.record_nonzero_grad_tensors(named, seen)
    total_norms = _grad_norms_by_module(named, [p.grad for p in params])
    return {
        "segment_id": rec.get("segment_id") or rec.get("scroll"),
        "physical_parent": rec.get("physical_parent") or rec.get("scroll"),
        "kind": rec.get("kind"),
        "rel_shard": rec.get("rel_shard"),
        "shard_sha256": rec.get("sha256"),
        "is_window_scale_blank": is_blank,
        "crop_size": int(cfg.crop_size_train),
        "target_voxels": coverage,
        "total_loss": round(float(total.detach()), 6),
        "terms": per_term,
        "total_grad_norm_by_module": total_norms,
        "nonzero_grad_tensors": len(seen),
        "total_tensors": len(named),
        "zero_grad_tensors": sorted(n for n, _ in named if n not in seen),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--bank-dir",
        type=Path,
        required=True,
        help="Extracted det=+1 signed bank (or a subset of one).",
    )
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument(
        "--widths", type=str, default=",".join(str(c) for c in pf.DEFAULT_PAIRED_FACE_WIDTHS)
    )
    ap.add_argument(
        "--crop-size",
        type=int,
        default=64,
        help="Training and inference crop side for the CPU check.",
    )
    ap.add_argument(
        "--updates", type=int, default=3, help="Training updates for the end-to-end job run."
    )
    ap.add_argument("--seed", type=int, default=20261205)
    args = ap.parse_args(argv)

    import torch

    t0 = time.monotonic()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    job = _load_stage1_job()
    manifest, tr_bank, tr_recs, _, _, _, _ = job._load_bank_splits(args.bank_dir)
    firewall = fw.HoldoutFirewall()
    if manifest.get("holdout_manifest_sha256") != firewall.manifest_sha256:
        raise fw.HoldoutViolationError("bank holdout manifest SHA does not match the firewall")

    widths = tuple(int(v) for v in args.widths.split(",") if v.strip())
    cs = int(args.crop_size)
    cfg = replace(
        st1.Stage1PairedFaceConfig(),
        seed=int(args.seed),
        widths=widths,
        use_grad_checkpoint=False,
        crop_size_train=cs,
        crop_size_infer=cs,
        core_size_infer=cs,
        stride_infer=cs,
        grad_accum_steps=2,
        max_updates=int(args.updates),
    )

    # Checks 1 and 2: every shard that training would draw from, with a fresh model.
    pools = st1.build_parent_balanced_pools(
        tr_recs,
        include_frag1=cfg.include_frag1,
        exclude_parents=cfg.exclude_parents,
        allow_unsigned_legacy=cfg.allow_unsigned_legacy,
        firewall=firewall,
        allow_gp_lower=bool(manifest.get("allow_gp_lower", True)),
        allow_pherc1447_lower=bool(manifest.get("allow_pherc1447_lower", False)),
    )
    torch.manual_seed(cfg.seed)
    model = pf.build_paired_face_student_3d(
        widths=widths, separate_ink_decoder=cfg.separate_ink_decoder
    )
    model.train()
    pieces = [
        check_piece(model, tr_bank[i], tr_recs[i], cfg, cfg.seed + 7 * i)
        for i in pools["included_indices"]
    ]
    all_modules = sorted({n.split(".", 1)[0] for n, _ in model.named_parameters()})
    reached_union = sorted(
        {m for pc in pieces for m, v in pc["total_grad_norm_by_module"].items() if v > 0.0}
    )
    ink_term_fed = {str(pc["rel_shard"]): bool(pc["terms"]["l_ink"]["active"]) for pc in pieces}
    check1 = {
        "passed": all(ink_term_fed.values()) and len(pieces) > 0,
        "rule": "every included training piece gives l_ink a non-zero gradient from its own targets",
        "pieces_checked": len(pieces),
        "frag1_skipped": pools["skipped_frag1"],
        "l_ink_fed_by_piece": ink_term_fed,
    }
    check2 = {
        "passed": reached_union == all_modules,
        "rule": "every top-level module gets a non-zero gradient from at least one real piece",
        "modules": all_modules,
        "modules_reached": reached_union,
        "modules_never_reached": sorted(set(all_modules) - set(reached_union)),
        "tensors_with_nonzero_grad_per_piece": {
            str(pc["rel_shard"]): pc["nonzero_grad_tensors"] for pc in pieces
        },
        "total_tensors": pieces[0]["total_tensors"] if pieces else 0,
    }

    # Check 3 (and the whole job path): train, reload every checkpoint, locality, evaluation.
    job_out = out_dir / "job_run"
    summary = job.run_stage1_job(
        bank_dir=args.bank_dir,
        out_dir=job_out,
        cfg=cfg,
        device="cpu",
        use_bf16=False,
        n_updates=int(args.updates),
        eval_variants=("ema",),
    )
    reload_rx = summary["checkpoint_reload_receipt"]
    tr_rx = summary["training_receipt"]
    check3 = {
        "passed": all(v["passed"] and v["max_abs_diff"] == 0.0 for v in reload_rx.values()),
        "rule": "raw_final, ema and soup each reload from disk to bit-identical outputs on every head",
        "max_abs_diff_by_variant": {k: v["max_abs_diff"] for k, v in reload_rx.items()},
        "checkpoint_sha256_by_variant": {k: v["checkpoint_sha256"] for k, v in reload_rx.items()},
    }
    training_grad_audit = {
        "passed": tr_rx["nonzero_grad_trainable_tensors"] == tr_rx["total_trainable_tensors"],
        "nonzero_grad_trainable_tensors": tr_rx["nonzero_grad_trainable_tensors"],
        "total_trainable_tensors": tr_rx["total_trainable_tensors"],
        "zero_grad_trainable_tensors": tr_rx["zero_grad_trainable_tensors"],
    }
    ema_eval = summary["evaluations"].get("ema", {})
    receipt = {
        "schema": "vesuvius_stage1_cpu_wiring_check/v1",
        "created_utc": datetime.now(UTC).isoformat(),
        "git": _git_state(),
        "bank_dir": str(args.bank_dir),
        "bank_manifest_sha256": fw.sha256_file(args.bank_dir / "arm_s_bank_manifest.json"),
        "bank_schema": manifest.get("schema"),
        "holdout_manifest_sha256": firewall.manifest_sha256,
        "config": asdict(cfg),
        "torch_version": torch.__version__,
        "all_passed": bool(
            check1["passed"]
            and check2["passed"]
            and check3["passed"]
            and training_grad_audit["passed"]
        ),
        "check1_targets_fed": check1,
        "check2_heads_get_gradients": check2,
        "check3_checkpoint_reload": check3,
        "training_gradient_audit": training_grad_audit,
        "pieces": pieces,
        "job_run": {
            "results_json": str(job_out / "STAGE1_PAIRED_FACE_RESULTS.json"),
            "results_sha256": fw.sha256_file(job_out / "STAGE1_PAIRED_FACE_RESULTS.json"),
            "locality_receipt": summary["locality_receipt"],
            "sec_per_update_cpu": tr_rx["sec_per_update"],
            "sampling_pools": tr_rx["sampling_pools"],
            "ema_eval_clean_segments": ema_eval.get("eval_cross_scroll", {})
            .get("eval_clean", {})
            .get("segments"),
            "ema_eval_w045_separated": "eval_w045_diagnostic"
            in ema_eval.get("eval_cross_scroll", {}),
            "note": f"{int(args.updates)} CPU updates: a wiring check, not a training result; its scores mean nothing.",
        },
        "wall_seconds": round(time.monotonic() - t0, 1),
    }
    (out_dir / RECEIPT_NAME).write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "all_passed": receipt["all_passed"],
                "check1_targets_fed": check1["passed"],
                "check2_heads_get_gradients": check2["passed"],
                "check3_checkpoint_reload": check3["passed"],
                "training_gradient_audit": f"{training_grad_audit['nonzero_grad_trainable_tensors']}/{training_grad_audit['total_trainable_tensors']}",
                "receipt": str(out_dir / RECEIPT_NAME),
                "wall_seconds": receipt["wall_seconds"],
            },
            indent=2,
        )
    )
    return 0 if receipt["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
