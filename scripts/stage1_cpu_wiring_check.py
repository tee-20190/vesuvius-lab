#!/usr/bin/env python3
"""0-CU CPU check that the Stage 1 paired-face training path really trains on real bank pieces.

It runs the three checks the plan asks for before any Stage 1 GPU spend:

1. A real bank piece feeds its targets. For every training shard that training would draw from (chosen by
   the trainer's own eligibility filter, with the job's eval-parent exclusion; Frag1 is skipped by
   default), a crop is built with the trainer's own crop, augmentation and batch code (up to
   MAX_CROP_ATTEMPTS crops, until one has voxels the ink term can supervise). Then:
   - Alignment. A voxel-index volume rides through the same crop and augmentation calls, so every crop voxel
     is traced back to the shard voxel it came from. The crop must be a rigid copy of the shard turned only
     about Z, every label and mask must equal its source voxel, every normal must equal its source normal
     turned by the rotation the trace implies, the CT must match its source best at zero shift, and the batch
     must hold the crop unchanged.
   - Labelling rule, against an independent oracle. With both face logits replaced by zeros, the sign of the
     ink term's gradient at each voxel says which way descent moves that logit. Only the written face (read
     from the axis and the bank's signed normal) may get a gradient, only inside the ink mask; voxels
     labelled ink must be pushed up and voxels labelled blank down, each in proportion to the mask's weight.
   - Sensitivity. With the model's own logits, the ink term's gradient must be non-zero, vanish when the ink
     mask is cleared, and, on labelled pieces, change when the labels are flipped.
   - The ink term must enter the optimizer's total loss with its declared positive weight.
2. Its heads get gradients, from real supervision that reaches the optimizer. Each loss term is
   differentiated on its own. A term counts only on pieces where it has supervising voxels (the loss reports
   them), so a fallback term (`x.sum() * 0.0`, or the small L2 pull `l_lc` falls back to) proves nothing, and
   only where the term, as returned, enters the total loss with its declared positive weight (d total /
   d term), so a term the total leaves out, or weights 0, proves nothing either. Every term must reach its
   own head on a piece where it is supervised, every top-level module must get a non-zero gradient from a
   supervised term, and the total must equal the weighted sum of the terms. Only finite gradients count.
3. A saved checkpoint reloads to the same weights and predictions: `job_stage1_paired_face.run_stage1_job`
   trains a few updates on the same bank (with activation checkpointing on, as on the GPU, unless
   --no-grad-checkpoint), then reloads raw_final, ema and soup, compares every tensor and every output head
   bit for bit, checks locality and runs the evaluation. Its training receipt must show every trainable
   tensor with a finite non-zero gradient and every loss term supervised at least once.

Refuses to start if the disk guards fail (C: >= 15 GB, data drive >= 50 GB free, 1 GB at --out-dir) or if
--out-dir is inside the repository. Writes CPU_WIRING_CHECK_RECEIPT.json to --out-dir and exits 1 if a check
fails.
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
from vesuvius_lab import storage

REPO = Path(__file__).resolve().parents[1]
JOB_PATH = Path(__file__).resolve().parent / "colab_pipeline" / "job_stage1_paired_face.py"
RECEIPT_NAME = "CPU_WIRING_CHECK_RECEIPT.json"
MAX_CROP_ATTEMPTS = 4
MIN_OUT_DIR_FREE_GB = 1.0
TRACE_KEY = "__source_voxel_index__"
ONE_VOXEL_SHIFTS = tuple(
    (dz, dy, dx) for dz in (-1, 0, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
)
# Relative tolerances for float32 rounding: gradient-to-mask-weight ratios, and d total / d term vs weight.
WEIGHT_RATIO_RTOL = 1e-5
COEFFICIENT_RTOL = 1e-6


def _load_stage1_job():
    spec = importlib.util.spec_from_file_location("job_stage1_paired_face", JOB_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {JOB_PATH}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _git_state() -> dict[str, Any]:
    try:
        head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO, text=True, timeout=30
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=REPO, text=True, timeout=30
            ).strip()
        )
    except (OSError, subprocess.SubprocessError):
        return {"head": None, "dirty": None}
    return {"head": head, "dirty": dirty}


def disk_preflight(out_dir: Path) -> dict[str, Any]:
    """The review contract's disk guards, before anything is written: refuse an --out-dir inside the repository,
    and refuse to start unless C: and the data drive clear their floors and --out-dir has 1 GB free."""
    target = Path(out_dir).resolve()
    if target == REPO or target.is_relative_to(REPO):
        raise SystemExit(
            f"--out-dir {target} is inside the repository {REPO}; outputs belong outside it"
        )
    status = storage.check_disk_guards(storage.load_storage_config())
    out_free = storage.free_space_gb(target)
    status = {
        **status,
        "out_dir_free_gb": round(out_free, 2),
        "out_dir_min_gb": MIN_OUT_DIR_FREE_GB,
    }
    if not status["ok"] or out_free < MIN_OUT_DIR_FREE_GB:
        raise SystemExit(f"Disk guard tripped, nothing written: {status}")
    return status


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


def _shifted_corr(
    a: np.ndarray,
    b: np.ndarray,
    shift: tuple[int, int, int],
    lo: tuple[int, ...],
    hi: tuple[int, ...],
) -> float | None:
    """Pearson correlation of the window a[lo:hi] with the same window of b moved by `shift`."""
    dz, dy, dx = shift
    aa = a[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]].astype(np.float64).ravel()
    bb = b[lo[0] + dz : hi[0] + dz, lo[1] + dy : hi[1] + dy, lo[2] + dx : hi[2] + dx]
    bb = bb.astype(np.float64).ravel()
    sa, sb = float(aa.std()), float(bb.std())
    if sa == 0.0 or sb == 0.0:
        return None
    return float(((aa - aa.mean()) * (bb - bb.mean())).mean() / (sa * sb))


def trace_alignment(
    src: dict[str, np.ndarray], aug: dict[str, np.ndarray], trace: np.ndarray, batch: dict[str, Any]
) -> dict[str, Any]:
    """Follow every crop voxel back to the shard voxel it came from and check that nothing slipped.

    `trace` holds, for each crop voxel, the flat index of its source voxel in the shard: a voxel-index volume
    added to the shard rode through the same `sample_random_subcrop` and `augment_stage1_crop_det1` calls as
    the real arrays (both treat every 3D array alike, and their random draws do not depend on the data).
    Checks: the crop is a rigid, unit-step copy of the shard grid turned only about Z (det +1, Z unchanged);
    every label and mask equals its source voxel exactly; every normal equals its source normal turned by the
    rotation derived here from the trace (not taken from the augmentation code); the CT, which also gets
    intensity jitter and so cannot match exactly, correlates with its source best at zero shift among the 27
    one-voxel shifts (measured in the central half of the crop, inside any blanked surround); and the batch
    holds the crop's arrays unchanged.
    """
    zs, ys, xs = np.unravel_index(np.asarray(trace, dtype=np.int64), src["ct"].shape)
    problems: list[str] = []
    rows: list[np.ndarray | None] = []
    for axis, name in ((2, "x"), (1, "y"), (0, "z")):
        steps = np.stack([np.diff(c, axis=axis).ravel() for c in (xs, ys, zs)], axis=1)
        uniq = np.unique(steps, axis=0)
        if len(uniq) != 1 or int(np.abs(uniq[0]).sum()) != 1:
            problems.append(
                f"a unit step along crop axis {name} is not one fixed unit step in the shard: {uniq[:4].tolist()}"
            )
            rows.append(None)
        else:
            rows.append(uniq[0])
    rotation = None
    if all(r is not None for r in rows):
        # Row i: the shard step taken by one step along crop axis i (x, y, z). This matrix maps shard
        # displacements to crop displacements, so it is the rotation the normals must have been given.
        rotation = np.array(rows, dtype=np.int64)
        if round(float(np.linalg.det(rotation))) != 1 or rotation[2].tolist() != [0, 0, 1]:
            problems.append(
                f"the crop is not a rotation about Z (det +1, Z unchanged): {rotation.tolist()}"
            )

    label_keys = sorted(
        k for k, v in aug.items() if k not in ("ct", "normal_xyz") and np.ndim(v) == 3
    )
    labels_differ = [
        k for k in label_keys if k in src and not np.array_equal(aug[k], src[k][zs, ys, xs])
    ]
    if labels_differ:
        problems.append(f"labels or masks differ from their source voxels: {labels_differ}")

    normal_err = None
    if "normal_xyz" in aug:
        if rotation is None:
            problems.append("normals not checked: the crop is not a rigid copy of the shard")
        else:
            expected = np.einsum(
                "ij,jdhw->idhw", rotation.astype(np.float32), src["normal_xyz"][:, zs, ys, xs]
            )
            normal_err = float(np.abs(aug["normal_xyz"] - expected).max())
            if normal_err > 1e-6:
                problems.append(
                    f"normals are not their source normals turned with the voxels (max error {normal_err})"
                )

    side = [max(8, s // 2) for s in aug["ct"].shape]
    lo = tuple((s - w) // 2 for s, w in zip(aug["ct"].shape, side, strict=True))
    hi = tuple(a + w for a, w in zip(lo, side, strict=True))
    src_ct = np.asarray(src["ct"], dtype=np.float32)[zs, ys, xs]
    corr = {s: _shifted_corr(aug["ct"], src_ct, s, lo, hi) for s in ONE_VOXEL_SHIFTS}
    c0 = corr[(0, 0, 0)]
    others = [v for s, v in corr.items() if s != (0, 0, 0) and v is not None]
    ct_best_at_zero = None if c0 is None else (not others or c0 > max(others))
    if ct_best_at_zero is False:
        best = max((s for s in corr if corr[s] is not None), key=lambda s: corr[s])
        problems.append(f"the CT matches its source best at shift {best}, not at zero")

    batch_differs = [
        k for k in label_keys if not np.array_equal(batch[k][0, 0].detach().cpu().numpy(), aug[k])
    ]
    if "normal_xyz" in aug and not np.array_equal(
        batch["normal_xyz"][0].detach().cpu().numpy(), aug["normal_xyz"]
    ):
        batch_differs.append("normal_xyz")
    if not np.array_equal(batch["ct"][0, 0].detach().cpu().numpy(), aug["ct"]):
        batch_differs.append("ct")
    if batch_differs:
        problems.append(f"the batch does not hold the crop's arrays unchanged: {batch_differs}")
    return {
        "passed": not problems,
        "problems": problems,
        "rotation_xyz": None if rotation is None else rotation.tolist(),
        "labels_checked": label_keys,
        "normal_max_error": normal_err,
        "ct_corr_at_zero_shift": None if c0 is None else round(c0, 6),
        "ct_best_other_shift_corr": round(max(others), 6) if others else None,
        "ct_best_at_zero_shift": ct_best_at_zero,
    }


def ink_label_oracle(
    out: dict[str, Any], batch: dict[str, Any], *, is_blank: bool, cfg, model
) -> dict[str, Any]:
    """Check the ink term's labelling rule against an independent oracle, voxel by voxel.

    The loss is fed face logits of exactly zero (sigmoid 0.5) in place of the model's, so the sign of the ink
    term's gradient at a voxel says which way one descent step moves that face's logit there. The oracle,
    computed here from the batch and the model's axis only:
    - the written face is `logit_plus` where axis . normal > 0 (the bank's normals point to the written face)
      and `logit_minus` where it is < 0; the other face gets no gradient from the ink term, and no voxel
      outside the ink mask, or without a signed normal, gets any;
    - a voxel labelled ink (1) must get a negative gradient on its written face (descent raises the logit), a
      voxel labelled blank (0) a positive one; on a window-scale blank both faces are pushed down everywhere;
    - within each of those groups, the gradient's size is proportional to the ink mask's weight.
    The sign rule holds for the default BCE term with label smoothing up to 0.2 (its pos_weight is capped at
    8); with the centerline Brier-nnPU term only the face and mask rules are checked.
    """
    import torch

    zp = torch.zeros_like(out["logit_plus"], dtype=torch.float32, requires_grad=True)
    zm = torch.zeros_like(out["logit_minus"], dtype=torch.float32, requires_grad=True)
    _, terms0 = _loss_terms(
        {**out, "logit_plus": zp, "logit_minus": zm}, batch, is_blank=is_blank, cfg=cfg, model=model
    )
    gp = gm = None
    if terms0["l_ink"].requires_grad:
        gp, gm = torch.autograd.grad(terms0["l_ink"], [zp, zm], allow_unused=True)
    gp = torch.zeros_like(zp) if gp is None else gp.detach()
    gm = torch.zeros_like(zm) if gm is None else gm.detach()

    y = batch["ink"].float()
    weight = batch["ink_mask"].float()
    covered = weight > 0.05
    n = batch["normal_xyz"].float()
    n_len = torch.linalg.norm(n, dim=1, keepdim=True)
    s = (out["axis_xyz"].detach().float() * (n / n_len.clamp_min(1e-6))).sum(dim=1, keepdim=True)
    hard_ink = y >= 1.0 - 0.5 / 255.0
    hard_blank = y <= 0.5 / 255.0
    sign_rule = (not cfg.centerline_brier_nnpu) and float(cfg.label_smoothing) <= 0.2
    any_grad = (gp != 0) | (gm != 0)
    if is_blank:
        supervised = covered
        wrong_face = 0
        missing = int((supervised & ((gp == 0) | (gm == 0))).sum())
        wrong_sign = int((supervised & ((gp <= 0) | (gm <= 0))).sum()) if sign_rule else None
        groups = [(gp, supervised), (gm, supervised)]
    else:
        supervised = (
            covered & (batch["normal_signed_mask"] > 0.5) & (n_len > 0.5) & (s.abs() > 1e-6)
        )
        g_written = torch.where(s > 0, gp, gm)
        wrong_face = int((((gp != 0) & ~(s > 0)) | ((gm != 0) & ~(s < 0))).sum())
        hard = supervised & (hard_ink | hard_blank)
        missing = int((hard & (g_written == 0)).sum())
        wrong_sign = (
            int(
                (supervised & hard_ink & (g_written >= 0)).sum()
                + (supervised & hard_blank & (g_written <= 0)).sum()
            )
            if sign_rule
            else None
        )
        groups = [(g_written, supervised & hard_ink), (g_written, supervised & hard_blank)]
    stray = int((any_grad & ~supervised).sum())
    spread = 0.0
    for g, m in groups:
        if bool(m.any()):
            ratio = g[m].abs().double() / weight[m].double()
            top = float(ratio.max())
            if top > 0.0:
                spread = max(spread, (top - float(ratio.min())) / top)
    n_supervised = int(supervised.sum())
    passed = bool(
        n_supervised > 0
        and stray == 0
        and wrong_face == 0
        and missing == 0
        and spread <= WEIGHT_RATIO_RTOL
        and (wrong_sign == 0 if sign_rule else True)
    )
    return {
        "passed": passed,
        "voxels_supervised": n_supervised,
        "voxels_labelled_ink": int((supervised & hard_ink).sum()),
        "voxels_labelled_blank": int((supervised & hard_blank).sum()),
        "voxels_with_gradient_outside_supervision": stray,
        "voxels_with_gradient_on_the_unwritten_face": wrong_face,
        "labelled_voxels_without_gradient": missing,
        "sign_rule_checked": sign_rule,
        "voxels_pushed_the_wrong_way": wrong_sign,
        "gradient_to_mask_weight_spread": spread,
    }


def total_coefficients(total, terms: dict[str, Any]) -> dict[str, float | None]:
    """d total / d term for every loss term: the weight with which each term, as the loss returns it, enters the
    objective the optimizer descends. None if it does not enter it at all."""
    import torch

    names = [k for k, v in terms.items() if v.requires_grad]
    coef: dict[str, float | None] = dict.fromkeys(terms)
    if names:
        grads = torch.autograd.grad(
            total, [terms[k] for k in names], retain_graph=True, allow_unused=True
        )
        for k, g in zip(names, grads, strict=True):
            coef[k] = None if g is None else float(g)
    return coef


def _enters_total_as_declared(coef: float | None, declared: float) -> bool:
    return (
        coef is not None
        and declared > 0.0
        and abs(coef - declared) <= COEFFICIENT_RTOL * max(1.0, abs(declared))
    )


def check_piece(
    model,
    sample: dict[str, np.ndarray],
    rec: dict[str, Any],
    cfg,
    seed: int,
    *,
    max_crop_attempts: int = MAX_CROP_ATTEMPTS,
) -> dict[str, Any]:
    """Build a training-style crop from a real shard, trace it, and differentiate every loss term on its own."""
    import torch

    rng = np.random.default_rng(seed)
    is_blank = str(rec.get("kind") or "") == "window_scale_blank"
    prefer_ink = None if is_blank else bool(int(rec.get("ink_positive_vox", 0)) > 0)
    traced = {
        **sample,
        TRACE_KEY: np.arange(sample["ct"].size, dtype=np.int64).reshape(sample["ct"].shape),
    }
    for attempt in range(1, max(1, int(max_crop_attempts)) + 1):
        sub = pilot.sample_random_subcrop(traced, cfg.crop_size_train, rng, prefer_ink=prefer_ink)
        aug = st1.augment_stage1_crop_det1(
            sub,
            rng,
            blank_surround_prob=cfg.blank_surround_prob,
            axial_blur_max_sigma=cfg.axial_blur_max_sigma,
        )
        trace = aug.pop(TRACE_KEY)  # so the batch is exactly what training builds
        batch = pilot._sample_to_torch_batch(aug, use_physics_channels=False, device="cpu")
        if _ink_support_hint(batch, is_blank) > 0:
            break
    alignment = trace_alignment(sample, aug, trace, batch)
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
    weights = st1.PAIRED_FACE_LOSS_WEIGHTS
    coefficients = total_coefficients(total, terms)
    weighted_sum = sum(float(weights[k]) * float(terms[k].detach()) for k in weights)
    total_gap = abs(float(total.detach()) - weighted_sum)
    oracle = ink_label_oracle(out, batch, is_blank=is_blank, cfg=cfg, model=model)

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
        entry = {
            "value": round(float(t_val.detach()), 6),
            "supervising_voxels": int(support.get(t_name, 0)),
            "declared_weight": float(weights[t_name]),
            "coefficient_in_total": coefficients.get(t_name),
            "enters_total_as_declared": _enters_total_as_declared(
                coefficients.get(t_name), float(weights[t_name])
            ),
        }
        if not t_val.requires_grad:
            per_term[t_name] = {
                **entry,
                "active": False,
                "modules_reached": [],
                "nonfinite_modules": [],
            }
            continue
        grads = torch.autograd.grad(t_val, params, retain_graph=True, allow_unused=True)
        reached, nonfinite_modules = _modules_reached(_grad_norms_by_module(named, list(grads)))
        per_term[t_name] = {
            **entry,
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
        "alignment": alignment,
        "ink_label_oracle": oracle,
        "ink_term_sensitivity": ink_sensitivity,
        "total_loss": round(float(total.detach()), 6),
        "total_minus_weighted_sum_of_terms": total_gap,
        "total_is_weighted_sum_of_terms": total_gap <= 1e-5 * max(1.0, abs(weighted_sum)),
        "terms": per_term,
        "total_grad_norm_by_module": total_norms,
        "nonzero_grad_tensors": len(seen - nonfinite_tensors),
        "nonfinite_grad_tensors": sorted(nonfinite_tensors),
        "total_tensors": len(named),
        "zero_grad_tensors": sorted(
            n for n, _ in named if n not in seen and n not in nonfinite_tensors
        ),
    }


def evaluate_targets_fed(pieces: list[dict[str, Any]]) -> dict[str, Any]:
    """Check 1: each piece's own labels, masks and normals reach the ink term, aligned and the right way round."""

    def _ink_fed(pc: dict[str, Any]) -> bool:
        t, sens = pc["terms"]["l_ink"], pc["ink_term_sensitivity"]
        if pc["is_window_scale_blank"]:
            labels_ok = sens["labels_change_gradient"] is None  # supervised to zero by construction
        else:
            labels_ok = sens["labels_change_gradient"] is True
        return bool(
            t["active"]
            and t["supervising_voxels"] > 0
            and t.get("enters_total_as_declared") is True
            and sens["mask_gates_gradient"]
            and labels_ok
            and pc.get("alignment", {}).get("passed") is True
            and pc.get("ink_label_oracle", {}).get("passed") is True
        )

    ink_term_fed = {str(pc["rel_shard"]): _ink_fed(pc) for pc in pieces}
    return {
        "passed": bool(pieces) and all(ink_term_fed.values()),
        "rule": "on every included training piece: every crop voxel traces back to its shard voxel with labels, "
        "masks and normals intact and the CT aligned; with zeroed face logits the ink term pushes only the written "
        "face, only inside the ink mask, up where the label says ink and down where it says blank, in proportion "
        "to the mask weight; with the model's logits its gradient is non-zero, vanishes when the mask is cleared "
        "and (labelled pieces) changes when the labels flip; and it enters the total loss with its declared weight",
        "pieces_checked": len(pieces),
        "l_ink_fed_by_piece": ink_term_fed,
        "alignment_problems_by_piece": {
            str(pc["rel_shard"]): pc["alignment"]["problems"]
            for pc in pieces
            if pc.get("alignment", {}).get("problems")
        },
        "crop_attempts_by_piece": {str(pc["rel_shard"]): pc.get("crop_attempts") for pc in pieces},
    }


def evaluate_heads_reached(
    pieces: list[dict[str, Any]], all_modules: list[str], *, use_verso_90_negatives: bool = False
) -> dict[str, Any]:
    """Check 2, counting a term only where it is supervised and enters the total with its declared weight."""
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
        not_in_total = sorted(
            str(pc["rel_shard"])
            for pc in supervised
            if pc["terms"][t_name].get("enters_total_as_declared") is not True
        )
        term_reaches_head[t_name] = {
            "intended_heads": list(INTENDED_HEADS[t_name]),
            "pieces_supervised": len(supervised),
            "heads_reached_when_supervised": heads_reached,
            "nonfinite_modules_when_supervised": nonfinite,
            "supervised_pieces_where_the_total_does_not_carry_it": not_in_total,
            "passed": bool(supervised)
            and set(heads_reached) == set(INTENDED_HEADS[t_name])
            and not nonfinite
            and not not_in_total,
        }
    reached_union = sorted(
        {
            m
            for pc in pieces
            for t in pc["terms"].values()
            if t["supervising_voxels"] > 0 and t.get("enters_total_as_declared") is True
            for m in t["modules_reached"]
        }
    )
    nonfinite_by_piece = {
        str(pc["rel_shard"]): pc["nonfinite_grad_tensors"]
        for pc in pieces
        if pc.get("nonfinite_grad_tensors")
    }
    total_not_weighted_sum = sorted(
        str(pc["rel_shard"])
        for pc in pieces
        if pc.get("total_is_weighted_sum_of_terms") is not True
    )
    return {
        "passed": bool(pieces)
        and all(v["passed"] for v in term_reaches_head.values())
        and reached_union == sorted(all_modules)
        and not nonfinite_by_piece
        and not total_not_weighted_sum,
        "rule": "every loss term reaches its own head on a piece where it is supervised and enters the total with "
        "its declared positive weight there; every top-level module gets a non-zero gradient from such a term; "
        "the total is the weighted sum of the terms; and no gradient is non-finite",
        "nonfinite_grad_tensors_by_piece": nonfinite_by_piece,
        "pieces_whose_total_is_not_the_weighted_sum": total_not_weighted_sum,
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
            and reload_rx[v].get("variant") == v
            for v in RELOAD_VARIANTS
        ),
        "rule": "raw_final, ema and soup each reload from disk, labelled with their own variant, to bit-identical "
        "weights and outputs on every head",
        "max_abs_diff_by_variant": {k: v.get("max_abs_diff") for k, v in reload_rx.items()},
        "state_dict_identical_by_variant": {
            k: v.get("state_dict_identical") for k, v in reload_rx.items()
        },
        "stored_variant_by_slot": {k: v.get("variant") for k, v in reload_rx.items()},
        "seconds_by_variant": {k: v.get("seconds") for k, v in reload_rx.items()},
        "problems_by_variant": {
            k: v.get("problems") or v.get("error") for k, v in reload_rx.items()
        },
        "checkpoint_sha256_by_variant": {
            k: v.get("checkpoint_sha256") for k, v in reload_rx.items()
        },
    }


def evaluate_training_audit(tr_rx: dict[str, Any]) -> dict[str, Any]:
    """The trainer's own receipt: every trainable tensor got a finite non-zero gradient and every loss term was
    supervised in at least one micro-step (so no head was kept alive by a fallback term alone)."""
    return {
        "passed": tr_rx.get("gradient_audit_passed") is True
        and tr_rx["nonzero_grad_trainable_tensors"] == tr_rx["total_trainable_tensors"]
        and not tr_rx.get("nonfinite_grad_trainable_tensors")
        and tr_rx.get("terms_never_supervised") == [],
        "nonzero_grad_trainable_tensors": tr_rx["nonzero_grad_trainable_tensors"],
        "total_trainable_tensors": tr_rx["total_trainable_tensors"],
        "zero_grad_trainable_tensors": tr_rx["zero_grad_trainable_tensors"],
        "nonfinite_grad_trainable_tensors": tr_rx.get("nonfinite_grad_trainable_tensors"),
        "term_supervised_micro_steps": tr_rx.get("term_supervised_micro_steps"),
        "terms_never_supervised": tr_rx.get("terms_never_supervised"),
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
    ap.add_argument(
        "--no-grad-checkpoint",
        action="store_true",
        help="Train the end-to-end job run without activation checkpointing (the GPU job uses it).",
    )
    ap.add_argument("--seed", type=int, default=20261205)
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    out_dir = args.out_dir
    disk_guard = disk_preflight(out_dir)

    import torch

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
        use_grad_checkpoint=not bool(args.no_grad_checkpoint),
        crop_size_train=cs,
        crop_size_infer=cs,
        core_size_infer=cs,
        stride_infer=cs,
        grad_accum_steps=2,
        max_updates=int(args.updates),
    )

    # Checks 1 and 2: every shard that training would draw from, with a fresh model (activation checkpointing
    # changes no value or gradient, so the per-term analysis runs without it).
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
    training_grad_audit = evaluate_training_audit(tr_rx)
    ema_eval = summary["evaluations"].get("ema", {})
    receipt = {
        "schema": "vesuvius_stage1_cpu_wiring_check/v4",
        "created_utc": datetime.now(UTC).isoformat(),
        "git": _git_state(),
        "bank_dir": str(args.bank_dir),
        "bank_manifest_sha256": fw.sha256_file(args.bank_dir / "arm_s_bank_manifest.json"),
        "bank_schema": manifest.get("schema"),
        "holdout_manifest_sha256": firewall.manifest_sha256,
        "config": asdict(cfg),
        "torch_version": torch.__version__,
        "disk_guard": disk_guard,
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
            "grad_checkpoint": bool(cfg.use_grad_checkpoint),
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
    # Standard JSON even when a value is not finite: a failing run still writes a receipt that says why.
    (out_dir / RECEIPT_NAME).write_text(
        json.dumps(st1.json_safe_floats(receipt), indent=2, allow_nan=False), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "all_passed": receipt["all_passed"],
                "check1_targets_fed": check1["passed"],
                "check2_heads_get_gradients": check2["passed"],
                "check3_checkpoint_reload": check3["passed"],
                "training_gradient_audit": training_grad_audit["passed"],
                "receipt": str(out_dir / RECEIPT_NAME),
                "wall_seconds": receipt["wall_seconds"],
            },
            indent=2,
        )
    )
    return 0 if receipt["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
