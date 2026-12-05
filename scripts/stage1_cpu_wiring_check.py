#!/usr/bin/env python3
"""0-CU CPU check that the Stage 1 paired-face training path really trains on real bank pieces.

It runs the three checks the plan asks for before any Stage 1 GPU spend:

1. A real bank piece feeds its targets. For every training shard that training would draw from (chosen by
   the trainer's own eligibility filter, with the job's eval-parent exclusion; Frag1 is skipped by
   default), a crop is built with the trainer's own crop, augmentation and batch code (up to
   MAX_CROP_ATTEMPTS crops, until one has voxels the ink term can supervise). The ink term's gradient with
   respect to the two face logits is then read voxel by voxel: on every piece it must be non-zero, land
   only on voxels the ink mask covers, vanish when the ink mask is cleared, and, on labelled pieces, change
   when the ink labels are flipped (window-scale blanks are supervised to zero by construction, so only the
   mask tests apply to them). Gradients are compared rather than loss values, because a reduced loss can
   come out the same under different labels.
2. Its heads get gradients, from real supervision. Each loss term is differentiated on its own. A term
   counts only on pieces where it has supervising voxels (the loss reports them), so a fallback term
   (`x.sum() * 0.0`, or the small L2 pull `l_lc` falls back to) proves nothing. Every term must reach its
   own head on at least one piece where it is supervised, and every top-level module must get a non-zero
   gradient from at least one supervised term. Only finite gradients count; any non-finite gradient fails.
3. A saved checkpoint reloads to the same weights and predictions: `job_stage1_paired_face.run_stage1_job`
   trains a few updates on the same bank, then reloads raw_final, ema and soup, compares every tensor and
   every output head, checks locality and runs the evaluation.

Writes CPU_WIRING_CHECK_RECEIPT.json to --out-dir and exits 1 if a check fails.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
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
MAX_CROP_ATTEMPTS = 4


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


def _modules_reached(norms: dict[str, float]) -> tuple[list[str], list[str]]:
    """Modules with a finite, non-zero gradient norm, and modules whose norm is not finite (never credited)."""
    reached = sorted(k for k, v in norms.items() if math.isfinite(v) and v > 0.0)
    nonfinite = sorted(k for k, v in norms.items() if not math.isfinite(v))
    return reached, nonfinite


def _ink_support_hint(batch: dict[str, Any], is_blank: bool) -> int:
    """Voxels of a crop the ink term could supervise: covered by the ink mask and, on labelled pieces, with a
    signed normal (the loss also drops exact ties of the axis, a set of measure zero). Used to pick a crop."""
    import torch

    cover = batch["ink_mask"] > 0.05
    if is_blank:
        return int(cover.sum())
    n_len = torch.linalg.norm(batch["normal_xyz"], dim=1, keepdim=True)
    return int((cover & (batch["normal_signed_mask"] > 0.5) & (n_len > 0.5)).sum())


def _ink_logit_grads(l_ink, out: dict[str, Any]):
    """The ink term's gradient with respect to `logit_plus` and `logit_minus`, voxel by voxel."""
    import torch

    inputs = [out["logit_plus"], out["logit_minus"]]
    if not l_ink.requires_grad:
        return [torch.zeros_like(t) for t in inputs]
    grads = torch.autograd.grad(l_ink, inputs, retain_graph=True, allow_unused=True)
    return [
        torch.zeros_like(t) if g is None else g.detach() for t, g in zip(inputs, grads, strict=True)
    ]


# The head each loss term is meant to train (besides the shared trunk), read from compute_paired_face_loss.
INTENDED_HEADS: dict[str, tuple[str, ...]] = {
    "l_ink": ("ink_mlp", "appearance_head"),
    "l_verso": ("ink_mlp", "appearance_head"),
    "l_verso_rot90": ("ink_mlp", "appearance_head"),
    "l_soft": ("ink_mlp",),
    "l_mid": ("mid_sheet_head",),
    "l_axis": ("axis_head",),
    "l_side": ("recto_side_head",),
    "l_off": ("face_offsets_head",),
    "l_res": ("resolvability_head",),
    "l_lc": ("layer_count_head",),
}


def _loss_terms(out, batch, *, is_blank: bool, cfg, model, support: dict[str, int] | None = None):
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
        support_out=support,
    )
    return total, terms


def check_piece(
    model,
    sample: dict[str, np.ndarray],
    rec: dict[str, Any],
    cfg,
    seed: int,
    *,
    max_crop_attempts: int = MAX_CROP_ATTEMPTS,
) -> dict[str, Any]:
    """Build a training-style crop from a real shard and differentiate every loss term on its own."""
    import torch

    rng = np.random.default_rng(seed)
    is_blank = str(rec.get("kind") or "") == "window_scale_blank"
    prefer_ink = None if is_blank else bool(int(rec.get("ink_positive_vox", 0)) > 0)
    for attempt in range(1, max(1, int(max_crop_attempts)) + 1):
        sub = pilot.sample_random_subcrop(sample, cfg.crop_size_train, rng, prefer_ink=prefer_ink)
        aug = st1.augment_stage1_crop_det1(
            sub,
            rng,
            blank_surround_prob=cfg.blank_surround_prob,
            axial_blur_max_sigma=cfg.axial_blur_max_sigma,
        )
        batch = pilot._sample_to_torch_batch(aug, use_physics_channels=False, device="cpu")
        if _ink_support_hint(batch, is_blank) > 0:
            break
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
    support: dict[str, int] = {}
    total, terms = _loss_terms(out, batch, is_blank=is_blank, cfg=cfg, model=model, support=support)

    # Controlled changes to the targets, read voxel by voxel through the gradient on the two face logits.
    g_plus, g_minus = _ink_logit_grads(terms["l_ink"], out)
    trained = (g_plus != 0) | (g_minus != 0)
    covered = batch["ink_mask"] > 0.05
    _, t_nomask = _loss_terms(
        out,
        {**batch, "ink_mask": torch.zeros_like(batch["ink_mask"])},
        is_blank=is_blank,
        cfg=cfg,
        model=model,
    )
    g0_plus, g0_minus = _ink_logit_grads(t_nomask["l_ink"], out)
    n_trained_mask_cleared = int(((g0_plus != 0) | (g0_minus != 0)).sum())
    n_changed = None
    l_ink_flipped = None
    if not is_blank:
        _, t_flip = _loss_terms(
            out, {**batch, "ink": 1.0 - batch["ink"]}, is_blank=is_blank, cfg=cfg, model=model
        )
        gf_plus, gf_minus = _ink_logit_grads(t_flip["l_ink"], out)
        n_changed = int((trained & ((gf_plus != g_plus) | (gf_minus != g_minus))).sum())
        l_ink_flipped = round(float(t_flip["l_ink"].detach()), 6)
    n_trained = int(trained.sum())
    n_outside = int((trained & ~covered).sum())
    ink_sensitivity = {
        "l_ink": round(float(terms["l_ink"].detach()), 6),
        "l_ink_with_ink_mask_cleared": round(float(t_nomask["l_ink"].detach()), 6),
        "l_ink_with_ink_labels_flipped": l_ink_flipped,
        "voxels_trained": n_trained,
        "voxels_trained_outside_ink_mask": n_outside,
        "voxels_trained_with_ink_mask_cleared": n_trained_mask_cleared,
        "voxels_whose_gradient_changes_when_labels_flip": n_changed,
        "mask_gates_gradient": n_trained > 0 and n_outside == 0 and n_trained_mask_cleared == 0,
        "labels_change_gradient": None if n_changed is None else n_changed > 0,
    }

    per_term: dict[str, Any] = {}
    for t_name, t_val in terms.items():
        if not t_val.requires_grad:
            per_term[t_name] = {
                "value": round(float(t_val.detach()), 6),
                "supervising_voxels": int(support.get(t_name, 0)),
                "active": False,
                "modules_reached": [],
                "nonfinite_modules": [],
            }
            continue
        grads = torch.autograd.grad(t_val, params, retain_graph=True, allow_unused=True)
        reached, nonfinite_modules = _modules_reached(_grad_norms_by_module(named, list(grads)))
        per_term[t_name] = {
            "value": round(float(t_val.detach()), 6),
            "supervising_voxels": int(support.get(t_name, 0)),
            "active": bool(reached),
            "modules_reached": reached,
            "nonfinite_modules": nonfinite_modules,
        }
    total.backward()
    seen: set[str] = set()
    nonfinite_tensors: set[str] = set()
    st1.record_nonzero_grad_tensors(named, seen, nonfinite_tensors)
    total_norms = _grad_norms_by_module(named, [p.grad for p in params])
    return {
        "segment_id": rec.get("segment_id") or rec.get("scroll"),
        "physical_parent": rec.get("physical_parent") or rec.get("scroll"),
        "kind": rec.get("kind"),
        "rel_shard": rec.get("rel_shard"),
        "shard_sha256": rec.get("sha256"),
        "is_window_scale_blank": is_blank,
        "crop_size": int(cfg.crop_size_train),
        "crop_attempts": attempt,
        "target_voxels": coverage,
        "ink_term_sensitivity": ink_sensitivity,
        "total_loss": round(float(total.detach()), 6),
        "terms": per_term,
        "total_grad_norm_by_module": total_norms,
        "nonzero_grad_tensors": len(seen),
        "nonfinite_grad_tensors": sorted(nonfinite_tensors),
        "total_tensors": len(named),
        "zero_grad_tensors": sorted(
            n for n, _ in named if n not in seen and n not in nonfinite_tensors
        ),
    }


def evaluate_targets_fed(pieces: list[dict[str, Any]]) -> dict[str, Any]:
    """Check 1: the ink term reads each piece's own labels and mask (see `check_piece`)."""

    def _ink_fed(pc: dict[str, Any]) -> bool:
        t, sens = pc["terms"]["l_ink"], pc["ink_term_sensitivity"]
        if pc["is_window_scale_blank"]:
            labels_ok = sens["labels_change_gradient"] is None  # supervised to zero by construction
        else:
            labels_ok = sens["labels_change_gradient"] is True
        return bool(
            t["active"]
            and t["supervising_voxels"] > 0
            and sens["mask_gates_gradient"]
            and labels_ok
        )

    ink_term_fed = {str(pc["rel_shard"]): _ink_fed(pc) for pc in pieces}
    return {
        "passed": bool(pieces) and all(ink_term_fed.values()),
        "rule": "on every included training piece, l_ink has supervising voxels, and its gradient on the face "
        "logits is non-zero, lands only inside the ink mask, vanishes when the mask is cleared, and (labelled "
        "pieces) changes when the ink labels are flipped",
        "pieces_checked": len(pieces),
        "l_ink_fed_by_piece": ink_term_fed,
        "crop_attempts_by_piece": {str(pc["rel_shard"]): pc.get("crop_attempts") for pc in pieces},
    }


def evaluate_heads_reached(
    pieces: list[dict[str, Any]], all_modules: list[str], *, use_verso_90_negatives: bool = False
) -> dict[str, Any]:
    """Check 2, counting a term only where it has supervising voxels, so fallback terms prove nothing."""
    expected_terms = [t for t in INTENDED_HEADS if t != "l_verso_rot90" or use_verso_90_negatives]
    term_reaches_head: dict[str, dict[str, Any]] = {}
    for t_name in expected_terms:
        supervised = [pc for pc in pieces if pc["terms"][t_name]["supervising_voxels"] > 0]
        nonfinite = sorted(
            {m for pc in supervised for m in pc["terms"][t_name].get("nonfinite_modules", [])}
        )
        heads_reached = sorted(
            {
                h
                for pc in supervised
                for h in INTENDED_HEADS[t_name]
                if h in pc["terms"][t_name]["modules_reached"]
            }
        )
        term_reaches_head[t_name] = {
            "intended_heads": list(INTENDED_HEADS[t_name]),
            "pieces_supervised": len(supervised),
            "heads_reached_when_supervised": heads_reached,
            "nonfinite_modules_when_supervised": nonfinite,
            "passed": bool(supervised)
            and set(heads_reached) == set(INTENDED_HEADS[t_name])
            and not nonfinite,
        }
    reached_union = sorted(
        {
            m
            for pc in pieces
            for t in pc["terms"].values()
            if t["supervising_voxels"] > 0
            for m in t["modules_reached"]
        }
    )
    nonfinite_by_piece = {
        str(pc["rel_shard"]): pc["nonfinite_grad_tensors"]
        for pc in pieces
        if pc.get("nonfinite_grad_tensors")
    }
    return {
        "passed": bool(pieces)
        and all(v["passed"] for v in term_reaches_head.values())
        and reached_union == sorted(all_modules)
        and not nonfinite_by_piece,
        "rule": "every loss term reaches its own head on a piece where it is supervised, every top-level "
        "module gets a non-zero gradient from a supervised term, and no gradient is non-finite",
        "nonfinite_grad_tensors_by_piece": nonfinite_by_piece,
        "terms": term_reaches_head,
        "modules": sorted(all_modules),
        "modules_reached_by_supervised_terms": reached_union,
        "modules_never_reached": sorted(set(all_modules) - set(reached_union)),
        "tensors_with_nonzero_grad_per_piece": {
            str(pc["rel_shard"]): pc["nonzero_grad_tensors"] for pc in pieces
        },
        "total_tensors": pieces[0]["total_tensors"] if pieces else 0,
    }


RELOAD_VARIANTS = ("raw_final", "ema", "soup")


def evaluate_reload(reload_rx: dict[str, Any]) -> dict[str, Any]:
    """Check 3: all three saved variants, and only they, reload to bit-identical weights and outputs."""
    return {
        "passed": set(reload_rx) == set(RELOAD_VARIANTS)
        and all(
            reload_rx[v].get("passed") is True
            and reload_rx[v].get("state_dict_identical") is True
            and reload_rx[v].get("max_abs_diff") == 0.0
            for v in RELOAD_VARIANTS
        ),
        "rule": "raw_final, ema and soup each reload from disk to bit-identical weights and outputs on every head",
        "max_abs_diff_by_variant": {k: v.get("max_abs_diff") for k, v in reload_rx.items()},
        "state_dict_identical_by_variant": {
            k: v.get("state_dict_identical") for k, v in reload_rx.items()
        },
        "problems_by_variant": {
            k: v.get("problems") or v.get("error") for k, v in reload_rx.items()
        },
        "checkpoint_sha256_by_variant": {
            k: v.get("checkpoint_sha256") for k, v in reload_rx.items()
        },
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
    manifest, tr_bank, tr_recs, _, val_recs, _, ev_recs = job._load_bank_splits(args.bank_dir)
    firewall = fw.HoldoutFirewall()
    if manifest.get("holdout_manifest_sha256") != firewall.manifest_sha256:
        raise fw.HoldoutViolationError("bank holdout manifest SHA does not match the firewall")
    # The same split checks and eval-parent exclusion the job applies, before any shard is opened.
    eval_parents = job._cross_scroll_eval_parents(firewall, val_recs, ev_recs)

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
        eval_parents=eval_parents,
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
    check1 = evaluate_targets_fed(pieces)
    check1["frag1_skipped"] = pools["skipped_frag1"]
    check1["eval_parents_excluded"] = sorted(eval_parents)
    check2 = evaluate_heads_reached(
        pieces, all_modules, use_verso_90_negatives=cfg.use_verso_90_negatives
    )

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
    check3 = evaluate_reload(reload_rx)
    training_grad_audit = {
        "passed": tr_rx["nonzero_grad_trainable_tensors"] == tr_rx["total_trainable_tensors"]
        and not tr_rx.get("nonfinite_grad_trainable_tensors"),
        "nonzero_grad_trainable_tensors": tr_rx["nonzero_grad_trainable_tensors"],
        "total_trainable_tensors": tr_rx["total_trainable_tensors"],
        "zero_grad_trainable_tensors": tr_rx["zero_grad_trainable_tensors"],
        "nonfinite_grad_trainable_tensors": tr_rx.get("nonfinite_grad_trainable_tensors"),
    }
    ema_eval = summary["evaluations"].get("ema", {})
    receipt = {
        "schema": "vesuvius_stage1_cpu_wiring_check/v3",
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
