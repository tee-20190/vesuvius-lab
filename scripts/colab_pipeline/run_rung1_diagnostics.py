"""Rung #1 Unified Zero-Download Cross-Scroll Diagnostic Suite (Exp 1A / 1B / 1C).

Executes three high-leverage, pre-registered diagnostic audits strictly on the 5 open
labeled scrolls (PHerc0139, PHercParis4, PHerc1667, PHerc0009B, PHerc0814) and 24 clean
train hard-negative windows (10 disjoint meshes across PHerc0358, PHerc1203, PHerc0826,
PHerc0175A), reusing the warm ``/content/detector_runs/train_cache_v2`` NVMe cache with
zero S3 / Hugging Face downloads.

Strict Holdout & Confirmation Lock:
  * ZERO reads of ``PHerc1447`` (sealed), ``PHerc0841`` (reserved), ``PHerc0846A/B``
    (locked unseen confirmation), or the 10 locked validation hard-negative windows.
  * Enforces the full checkpoint & DinoVol v3 holdout firewall on every model input.
  * Keeps ``torch`` strictly lazily imported so CPU/tooling imports stay lightweight.

Modules:
  * **Exp 1A (9-Scroll LOSO Physics Veto + Z-Shift Sweep):**
    Extracts scan-invariant ``[h_hat_perp, c_hat, r, v, c2, c4]`` features (universal
    air-gap ``+3..+8`` + auxiliary ``+8..+10`` tail on ``25z-31z`` stacks) with explicit
    per-segment recto-gap polarity verification; evaluates strictly 5-fold Labeled LOSO
    + 4-fold HN LOSO at both ``z_0``-matched point level and connected-component level
    across (i) bounded monotone roughness-protected veto, (ii) bounded ``tanh`` residual,
    and (iii) within-scroll, within-score-bin shuffled-channel control; plus a 5-step
    Z-shift sweep ``k in {-2,-1,0,+1,+2}``.
  * **Exp 1B (Frozen DinoVol v2 ``352500`` MIT LOSO Probe):**
    Tests strictly LOSO across Task 1 (ink vs same-scroll blank vs trivial CT-summary
    baseline), Task 2 (``z_0``-matched fired tokens: ink vs train-HN FP vs ``f_phys``),
    a within-scroll spatially shuffled token control, and an ``8x8`` sub-patch linear
    readout check.
  * **Exp 1C (Gradient Conflict + ``v8in`` InstanceNorm Swap + Null-Calibrated Fusion):**
    Computes layer-wise ``cos(g_pos, {g_hn, g_rev, g_ring})`` on ``argus_v2`` & ``v8in``,
    benchmarks tile-vs-scroll ``InstanceNorm3d`` gain control on ``v8in``, and compares
    raw arithmetic, geometric mean, per-scroll ``median0/MAD0`` null-calibrated arithmetic,
    and clipped ``R0^-1 d`` fusion while logging exact cross-family null correlation ``rho``.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import platform
import random
import subprocess
import sys
import tarfile
import time
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage
from scipy.optimize import minimize

try:
    from vesuvius_lab import diverse_models as dm
    from vesuvius_lab import flat_inference as fi
    from vesuvius_lab import metrics, storage
    from vesuvius_lab import models_3d as m3
    from vesuvius_lab import stress_bench as sb
    from vesuvius_lab import villa_reader as vr
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "Run with `PYTHONPATH=src python scripts/colab_pipeline/run_rung1_diagnostics.py ...` "
        f"from the repo root.\n({exc})"
    ) from exc


class Rung1GuardError(RuntimeError):
    """Raised when a locked holdout/confirmation scroll, val-HN mesh, or blocked model is touched."""


# Strictly locked out of ALL Rung #1 LOSO diagnostics (0 reads permitted).
LOCKED_CONFIRMATION_SCROLLS: frozenset[str] = frozenset(
    {
        "PHerc1447",
        "PHerc0841",
        "PHerc0846A",
        "PHerc0846B",
        "PHerc0343P",
    }
)
LOCKED_CONFIRMATION_SCROLL_KEYS: frozenset[str] = frozenset(
    sb.scroll_key(s) for s in LOCKED_CONFIRMATION_SCROLLS
)

# Locked 5 validation hard-negative meshes (10 windows) — strictly excluded from LOSO fitting.
LOCKED_VAL_HN_MESHES: frozenset[str] = frozenset(
    {
        "auto_grown_20251005230830031",
        "PHerc0813_z6800_f70",
        "PHerc0826_z6700_f35",
        "PHerc0358_ct26_z4287_f52_b60",
        "PHerc0358_ct27_z6848_f52_b62",
    }
)

PHYSICS_FEATURE_NAMES: tuple[str, ...] = (
    "h_hat_perp",
    "dipole_proj",
    "delta_z_vx",
    "c_gap_mean",
    "c_gap_min",
    "roughness_z",
    "verso_bleed",
    "c2",
    "c4",
    "pol_margin",
)

_TRAINER_MODULE_CACHE: Any = None


def _load_trainer_module() -> Any:
    """Load sibling ``train_ink_detector.py`` cleanly without ``sys.path.insert`` hacks."""
    global _TRAINER_MODULE_CACHE
    if _TRAINER_MODULE_CACHE is not None:
        return _TRAINER_MODULE_CACHE
    trainer_path = Path(__file__).resolve().with_name("train_ink_detector.py")
    spec = importlib.util.spec_from_file_location("_vesuvius_train_ink_detector", trainer_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not locate trainer module at {trainer_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_vesuvius_train_ink_detector"] = mod
    spec.loader.exec_module(mod)
    _TRAINER_MODULE_CACHE = mod
    return mod


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_head() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(Path(__file__).resolve().parents[2]),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or None
    except (OSError, subprocess.SubprocessError):
        return None


def _sigmoid(x: np.ndarray) -> np.ndarray:
    z = np.clip(np.asarray(x, dtype=np.float64), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def _prob_to_logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc)).astype(np.float32)


def _safe_auc(scores: np.ndarray, labels: np.ndarray) -> float | None:
    y = np.asarray(labels, dtype=bool)
    s = np.asarray(scores, dtype=np.float64)
    finite = np.isfinite(s)
    y = y[finite]
    s = s[finite]
    if y.size < 2 or not y.any() or y.all():
        return None
    return round(float(metrics.roc_auc(s, y)), 6)


# ------------------------------------------------------------------------------------------
# Hard Rung #1 Firewall (Locks PHerc1447 / 0841 / 0846A,B / 10 Val HNs / Blocked Checkpoints)
# ------------------------------------------------------------------------------------------


def validate_rung1_input_firewall(
    *,
    scroll: str | None = None,
    mesh: str | None = None,
    split: str | None = None,
    role: str = "labeled",
    extra_texts: Sequence[str] = (),
) -> None:
    """Refuse any locked holdout/confirmation scroll, locked val-HN mesh, or blocked token."""
    texts = [t for t in [scroll or "", mesh or "", *extra_texts] if t]
    joined_lower = " ".join(texts).lower()

    if scroll:
        skey = sb.scroll_key(scroll)
        if skey in LOCKED_CONFIRMATION_SCROLL_KEYS:
            raise Rung1GuardError(
                f"REFUSED ({role}): scroll {scroll!r} is locked out of Rung #1 LOSO diagnostics "
                f"(locked set: {sorted(LOCKED_CONFIRMATION_SCROLLS)})"
            )
    for tok in ("pherc1447", "1447", "pherc0841", "0841", "pherc0846", "0846a", "0846b", "0343p"):
        if tok in joined_lower:
            raise Rung1GuardError(
                f"REFUSED ({role}): locked holdout/confirmation token {tok!r} detected in {texts!r}"
            )
    for rescan_id in ("20260319130212", "20260319102732"):
        if rescan_id in joined_lower:
            raise Rung1GuardError(f"REFUSED ({role}): forbidden 2.4um rescan volume {rescan_id!r}")

    if role == "hard_neg_train":
        if split is not None and str(split).strip().lower() == "val":
            raise Rung1GuardError(
                f"REFUSED (hard_neg_train): validation hard-negative split is locked out of Rung #1 ({mesh!r})"
            )
        for locked_m in LOCKED_VAL_HN_MESHES:
            if (mesh and locked_m.lower() in mesh.lower()) or locked_m.lower() in joined_lower:
                raise Rung1GuardError(
                    f"REFUSED (hard_neg_train): locked validation HN mesh {locked_m!r} cannot enter LOSO"
                )


def validate_rung1_checkpoint_firewall(spec: str, *, expected_sha256: str | None = None) -> None:
    """Enforce both training checkpoint firewall and DinoVol v3 holdout firewall unconditionally."""
    low = str(spec).lower()
    for extra_bad in ("prodigle", "paranke", "pherc1447", "pherc0841"):
        if extra_bad in low:
            raise Rung1GuardError(f"REFUSED checkpoint {spec!r}: matches blocked holdout pattern {extra_bad!r}")
    resolved_sha = expected_sha256
    spec_clean = str(spec).split("::", 1)[0].removeprefix("v8in:")
    cand_path = Path(spec_clean)
    if resolved_sha is None and cand_path.is_file():
        resolved_sha = _sha256_file(cand_path)
    trainer = _load_trainer_module()
    try:
        trainer.validate_checkpoint_firewall(spec, expected_sha256=resolved_sha)
    except Exception as exc:
        raise Rung1GuardError(str(exc)) from exc
    try:
        m3.validate_dinovol_backbone_firewall(spec, expected_sha256=resolved_sha)
    except Exception as exc:
        raise Rung1GuardError(str(exc)) from exc


# ------------------------------------------------------------------------------------------
# Pure NumPy/SciPy Bounded Optimization Primitives (Zero sklearn dependency)
# ------------------------------------------------------------------------------------------


def fit_l2_logistic(
    X: np.ndarray,
    y: np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
    l2: float = 1.0,
    maxiter: int = 200,
) -> tuple[np.ndarray, float]:
    """Fit L2-regularized logistic regression via L-BFGS-B with analytic gradient."""
    Xf = np.asarray(X, dtype=np.float64)
    yf = np.asarray(y, dtype=np.float64)
    n, d = Xf.shape
    sw = np.ones(n, dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    sw = sw / max(float(sw.sum()), 1e-12)
    reg = float(l2) / max(float(n), 1.0)

    def _obj_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        w = theta[:d]
        b = theta[d]
        z = np.clip(Xf @ w + b, -30.0, 30.0)
        p = _sigmoid(z)
        # Numerically stable binary cross-entropy: log(1 + exp(z)) - y*z
        loss_vec = np.logaddexp(0.0, z) - yf * z
        loss = float(np.dot(sw, loss_vec)) + 0.5 * reg * float(np.dot(w, w))
        err = sw * (p - yf)
        grad_w = Xf.T @ err + reg * w
        grad_b = float(err.sum())
        return loss, np.concatenate([grad_w, [grad_b]])

    res = minimize(
        _obj_and_grad,
        np.zeros(d + 1, dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": int(maxiter)},
    )
    return res.x[:d].copy(), float(res.x[d])


def fit_bounded_tanh_residual(
    z0: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
    delta_max: float = 2.0,
    l2: float = 2.0,
    maxiter: int = 200,
) -> dict[str, Any]:
    """Fit bounded conditional residual ``z' = z0 + delta_max * tanh((w^T x + b) / delta_max)``."""
    z0f = np.asarray(z0, dtype=np.float64)
    Xf = np.asarray(X, dtype=np.float64)
    yf = np.asarray(y, dtype=np.float64)
    n, d = Xf.shape
    sw = np.ones(n, dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    sw = sw / max(float(sw.sum()), 1e-12)
    dm_val = float(delta_max)
    reg = float(l2) / max(float(n), 1.0)

    def _obj_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        w = theta[:d]
        b = theta[d]
        u = np.clip((Xf @ w + b) / dm_val, -15.0, 15.0)
        th = np.tanh(u)
        z = np.clip(z0f + dm_val * th, -30.0, 30.0)
        p = _sigmoid(z)
        loss = float(np.dot(sw, np.logaddexp(0.0, z) - yf * z)) + 0.5 * reg * float(np.dot(w, w))
        dz = sw * (p - yf) * (1.0 - th * th)
        grad_w = Xf.T @ dz + reg * w
        grad_b = float(dz.sum())
        return loss, np.concatenate([grad_w, [grad_b]])

    res = minimize(
        _obj_and_grad,
        np.zeros(d + 1, dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": int(maxiter)},
    )
    return {
        "w": res.x[:d].copy(),
        "b": float(res.x[d]),
        "delta_max": dm_val,
    }


def predict_bounded_tanh_residual(model: Mapping[str, Any], z0: np.ndarray, X: np.ndarray) -> np.ndarray:
    dm_val = float(model["delta_max"])
    u = np.clip((np.asarray(X, dtype=np.float64) @ model["w"] + float(model["b"])) / dm_val, -15.0, 15.0)
    return (np.asarray(z0, dtype=np.float64) + dm_val * np.tanh(u)).astype(np.float64)


def fit_monotone_roughness_veto(
    z0: np.ndarray,
    G: np.ndarray,
    D: np.ndarray,
    R: np.ndarray,
    y: np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
    lambda_max: float = 3.0,
    l2: float = 1.0,
    maxiter: int = 250,
) -> dict[str, Any]:
    """Fit bounded monotone roughness-protected physics veto via box-constrained L-BFGS-B.

    Formulation (#155):
        ``z' = z0 - lam * v_gate * sigmoid(a0 + aG * G + aD * D) * (1 - sigmoid(b0 + bR * R))``
    with strict monotonicity constraints ``lam >= 0, aG >= 0, aD >= 0, bR >= 0`` and
    ``v_gate = sigmoid(z0)`` so the veto only suppresses firing detections and protects
    high-roughness genuine carbon-ink strokes.
    """
    z0f = np.asarray(z0, dtype=np.float64)
    Gf = np.asarray(G, dtype=np.float64)
    Df = np.asarray(D, dtype=np.float64)
    Rf = np.asarray(R, dtype=np.float64)
    yf = np.asarray(y, dtype=np.float64)
    n = z0f.size
    sw = np.ones(n, dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    sw = sw / max(float(sw.sum()), 1e-12)
    v_gate = _sigmoid(z0f)
    reg = float(l2) / max(float(n), 1.0)

    # theta = [lam, a0, aG, aD, b0, bR]
    bounds = [
        (0.0, float(lambda_max)),  # lam >= 0
        (-6.0, 6.0),               # a0
        (0.0, 8.0),                # aG >= 0
        (0.0, 8.0),                # aD >= 0
        (-6.0, 6.0),               # b0
        (0.0, 8.0),                # bR >= 0
    ]
    x0 = np.array([min(1.0, float(lambda_max)), 0.0, 0.5, 0.5, 0.0, 0.5], dtype=np.float64)

    def _obj_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        lam, a0, aG, aD, b0, bR = theta
        sA = _sigmoid(a0 + aG * Gf + aD * Df)
        sB = _sigmoid(b0 + bR * Rf)
        prot = 1.0 - sB
        veto = lam * v_gate * sA * prot
        z = np.clip(z0f - veto, -30.0, 30.0)
        p = _sigmoid(z)
        pen = 0.5 * reg * (aG * aG + aD * aD + bR * bR + 0.1 * (a0 * a0 + b0 * b0))
        loss = float(np.dot(sw, np.logaddexp(0.0, z) - yf * z)) + pen

        err = sw * (p - yf)
        # dz/d(veto) = -1
        dveto = -err
        g_lam = float(np.dot(dveto, v_gate * sA * prot))
        dsA = dveto * lam * v_gate * prot * sA * (1.0 - sA)
        g_a0 = float(dsA.sum()) + 0.1 * reg * a0
        g_aG = float(np.dot(dsA, Gf)) + reg * aG
        g_aD = float(np.dot(dsA, Df)) + reg * aD
        dsB = dveto * lam * v_gate * sA * (-sB * (1.0 - sB))
        g_b0 = float(dsB.sum()) + 0.1 * reg * b0
        g_bR = float(np.dot(dsB, Rf)) + reg * bR
        return loss, np.array([g_lam, g_a0, g_aG, g_aD, g_b0, g_bR], dtype=np.float64)

    res = minimize(_obj_and_grad, x0, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": int(maxiter)})
    lam, a0, aG, aD, b0, bR = [float(v) for v in res.x]
    return {
        "lambda": lam,
        "a0": a0,
        "aG": aG,
        "aD": aD,
        "b0": b0,
        "bR": bR,
    }


def predict_monotone_roughness_veto(
    model: Mapping[str, Any],
    z0: np.ndarray,
    G: np.ndarray,
    D: np.ndarray,
    R: np.ndarray,
) -> np.ndarray:
    z0f = np.asarray(z0, dtype=np.float64)
    v_gate = _sigmoid(z0f)
    sA = _sigmoid(float(model["a0"]) + float(model["aG"]) * np.asarray(G, dtype=np.float64) + float(model["aD"]) * np.asarray(D, dtype=np.float64))
    sB = _sigmoid(float(model["b0"]) + float(model["bR"]) * np.asarray(R, dtype=np.float64))
    return z0f - float(model["lambda"]) * v_gate * sA * (1.0 - sB)


def _fit_pca_basis(X_train: np.ndarray, max_dim: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Fit truncated SVD PCA basis strictly on training fold features."""
    Xf = np.asarray(X_train, dtype=np.float64)
    mu = Xf.mean(axis=0)
    Xc = Xf - mu
    k = min(int(max_dim), Xc.shape[0], Xc.shape[1])
    if k <= 0:
        return mu, np.eye(Xc.shape[1], dtype=np.float64)
    if Xc.shape[1] <= k:
        return mu, np.eye(Xc.shape[1], dtype=np.float64)
    _u, _s, vt = np.linalg.svd(Xc, full_matrices=False)
    return mu, vt[:k].T.copy()


def _balanced_weights(y: np.ndarray, groups: Sequence[str] | None = None) -> np.ndarray:
    """Inverse class-frequency (and optionally equal-scroll) sample weights."""
    yb = np.asarray(y, dtype=bool)
    n = yb.size
    w = np.ones(n, dtype=np.float64)
    n_pos = max(1, int(yb.sum()))
    n_neg = max(1, int((~yb).sum()))
    w[yb] = 0.5 / float(n_pos)
    w[~yb] = 0.5 / float(n_neg)
    if groups is not None:
        g_arr = np.asarray(groups)
        for cls_val in (True, False):
            cls_mask = yb == cls_val
            uniq = sorted(set(g_arr[cls_mask].tolist()))
            if not uniq:
                continue
            for g in uniq:
                gm = cls_mask & (g_arr == g)
                cnt = int(gm.sum())
                if cnt > 0:
                    w[gm] = 0.5 / float(len(uniq) * cnt)
    return w


# ------------------------------------------------------------------------------------------
# Exp 1A: Physics Feature Extraction, Polarity Audit, Connected Components & Z-Shift Sweep
# ------------------------------------------------------------------------------------------


def _make_hann_bandpass_masks(patch_hw: int = 32, lam_min_px: float = 6.0, lam_max_px: float = 24.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute 2D Hann window and symmetric full-FFT ``c2`` / ``c4`` angular-harmonic templates."""
    n = int(patch_hw)
    w1d = np.hanning(n).astype(np.float64)
    win2d = np.outer(w1d, w1d)
    fy = np.fft.fftfreq(n)[:, None]
    fx = np.fft.fftfreq(n)[None, :]
    freq = np.hypot(fy, fx)
    f_lo = 1.0 / float(lam_max_px)
    f_hi = 1.0 / float(lam_min_px)
    band = (freq >= f_lo) & (freq <= f_hi)
    theta = np.arctan2(fy, fx)
    e2 = np.exp(1j * 2.0 * theta)
    e4 = np.exp(1j * 4.0 * theta)
    return win2d, band, e2, e4


_FFT_CACHE: dict[tuple[int, float, float], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}


def compute_angular_harmonics_c2_c4(
    patch_2d: np.ndarray,
    *,
    lam_min_px: float = 6.0,
    lam_max_px: float = 24.0,
) -> tuple[float, float]:
    """Compute 2nd (uniaxial fiber/streak) & 4th (0/90 deg orthogonal weave) FFT harmonics."""
    arr = np.asarray(patch_2d, dtype=np.float64)
    n = arr.shape[0]
    if arr.shape != (n, n) or n < 8:
        return 0.0, 0.0
    key = (n, float(lam_min_px), float(lam_max_px))
    if key not in _FFT_CACHE:
        _FFT_CACHE[key] = _make_hann_bandpass_masks(n, lam_min_px=lam_min_px, lam_max_px=lam_max_px)
    win2d, band, e2, e4 = _FFT_CACHE[key]
    centered = (arr - arr.mean()) * win2d
    power = np.abs(np.fft.fft2(centered)) ** 2
    pw = power[band]
    denom = float(pw.sum())
    if denom <= 1e-12:
        return 0.0, 0.0
    c2 = float(np.abs(np.sum(pw * e2[band])) / denom)
    c4 = float(np.abs(np.sum(pw * e4[band])) / denom)
    return c2, c4


def audit_segment_polarity(
    seg_id: str,
    scroll: str,
    stack_zyx: np.ndarray,
    z0_hw: np.ndarray,
    zrev_hw: np.ndarray,
    valid_hw: np.ndarray,
    *,
    ink_hw: np.ndarray | None = None,
    sup_hw: np.ndarray | None = None,
    source_polarity: str = "fwd",
) -> dict[str, Any]:
    """Verify exact Z-depth, blank papyrus peak, air-gap coverage (+3..+8 / +8..+10), and polarity."""
    st = np.asarray(stack_zyx)
    z_depth = int(st.shape[0])
    val = np.asarray(valid_hw, dtype=bool)
    z0 = np.asarray(z0_hw, dtype=np.float32)
    zr = np.asarray(zrev_hw, dtype=np.float32)

    if sup_hw is not None and ink_hw is not None:
        blk_mask = val & np.asarray(sup_hw, dtype=bool) & (~np.asarray(ink_hw, dtype=bool))
        if int(blk_mask.sum()) < 64:
            blk_mask = val & (z0 < 0.0)
    else:
        blk_mask = val & (z0 < -1.0)
        if int(blk_mask.sum()) < 64:
            blk_mask = val
    # Subsample blank mask cleanly for fast zero-copy Z profile estimation (no full-canvas float32 copy!)
    bys, bxs = np.nonzero(blk_mask)
    if bys.size > 4096:
        step = max(1, bys.size // 4096)
        bys, bxs = bys[::step], bxs[::step]
    prof_blk = (
        st[:, bys, bxs].astype(np.float32).mean(axis=1)
        if bys.size > 0
        else np.zeros(z_depth, dtype=np.float32)
    )

    center = z_depth // 2
    sm = ndimage.uniform_filter1d(prof_blk, size=min(3, z_depth))
    lo = max(0, center - 5)
    hi = min(z_depth - 1, center + 5)
    pk_idx = int(np.argmax(sm[lo : hi + 1]) + lo)
    pk_off = pk_idx - center

    recto_gap_sl = slice(min(z_depth, pk_idx + 3), min(z_depth, pk_idx + 7))
    verso_sl = slice(max(0, pk_idx - 6), max(0, pk_idx - 2))
    recto_mean = float(prof_blk[recto_gap_sl].mean()) if recto_gap_sl.stop > recto_gap_sl.start else None
    verso_mean = float(prof_blk[verso_sl].mean()) if verso_sl.stop > verso_sl.start else None

    gap_cands = [k for k in range(z_depth) if 2 <= (k - pk_idx) <= 6]
    gap_min_rel = int(gap_cands[int(np.argmin(prof_blk[gap_cands]))] - pk_idx) if gap_cands else None

    out: dict[str, Any] = {
        "seg_id": seg_id,
        "scroll": scroll,
        "source_polarity": source_polarity,
        "z_depth": z_depth,
        "center_idx": center,
        "blank_peak_idx": pk_idx,
        "blank_peak_offset": pk_off,
        "max_plus_dz_available": int((z_depth - 1) - pk_idx),
        "max_minus_dz_available": int(pk_idx),
        "covers_universal_gap_plus8": bool((z_depth - 1 - pk_idx) >= 8),
        "covers_extended_gap_plus10": bool((z_depth - 1 - pk_idx) >= 10),
        "blank_mean_recto_3_6": round(recto_mean, 3) if recto_mean is not None else None,
        "blank_mean_verso_m6_m3": round(verso_mean, 3) if verso_mean is not None else None,
        "gap_min_rel_offset": gap_min_rel,
    }
    if ink_hw is not None and sup_hw is not None:
        sc = val & np.asarray(sup_hw, dtype=bool)
        y_sc = np.asarray(ink_hw, dtype=bool)[sc]
        f_auc = _safe_auc(z0[sc], y_sc)
        r_auc = _safe_auc(zr[sc], y_sc)
        out["fwd_auc"] = f_auc
        out["rev_auc"] = r_auc
        out["polarity_fwd_dominates"] = bool(f_auc is not None and (r_auc is None or f_auc >= r_auc))
    else:
        sc = val
        f50 = float((z0[sc] >= 0.0).mean()) if sc.any() else 0.0
        r50 = float((zr[sc] >= 0.0).mean()) if sc.any() else 0.0
        out["hn_rate50_fwd"] = round(f50, 6)
        out["hn_rate50_rev"] = round(r50, 6)
        out["polarity_fwd_dominates"] = bool(f50 >= r50)
    return out


def extract_physics_features_at_coords(
    stack_zyx: np.ndarray,
    z0_hw: np.ndarray,
    zrev_hw: np.ndarray,
    valid_hw: np.ndarray,
    coords_rc: np.ndarray,
    *,
    ring_inner_px: int = 16,
    ring_outer_px: int = 48,
    fft_patch_px: int = 32,
) -> dict[str, np.ndarray]:
    """Extract scan-invariant local blank-ring physics vectors at ``coords_rc [N, 2]``.

    Returns dict containing:
      * ``d_prof``: ``[N, 9]`` normalized CT residual over ``Delta_z in [-4..+4]``
      * ``delta_z_vx``: ``[N]`` local 3-slice smoothed CT peak shift vs blank peak
      * ``c_gap_mean``: ``[N]`` air-gap excess over universal ``Delta_z in [+3..+8]``
      * ``c_gap_min``: ``[N]`` air-gap excess at local blank gap trough ``Delta_z in [+2..+6]``
      * ``c_gap_tail_8_10``: ``[N]`` auxiliary extended-gap excess ``[+8..+10]`` (``NaN`` if unavailable)
      * ``roughness_z``: ``[N]`` 7x7 roughness contrast at local blank peak layer
      * ``verso_bleed``: ``[N]`` verso-side excess over ``Delta_z in [-6..-3]``
      * ``c2``, ``c4``: ``[N]`` 2nd & 4th FFT angular harmonics in ``lambda in [6, 24] px``
      * ``z0``, ``zrev``, ``pol_margin``: ``[N]`` incumbent logits & polarity margin
    """
    # Keep full stack as zero-copy uint8 mmap; compute float32 math strictly inside local crops (<1 MB RAM!)
    st = np.asarray(stack_zyx)
    z_depth, h, w = st.shape
    z0 = np.asarray(z0_hw, dtype=np.float32)
    zr = np.asarray(zrev_hw, dtype=np.float32)
    val = np.asarray(valid_hw, dtype=bool)
    coords = np.asarray(coords_rc, dtype=np.int64)
    n = int(coords.shape[0])

    # Global fallback blank profile if a local ring has too few non-firing pixels
    g_blk = val & (z0 < -1.5)
    if int(g_blk.sum()) < 64:
        g_blk = val & (z0 < 0.0)
    if int(g_blk.sum()) < 32:
        g_blk = val
    gys, gxs = np.nonzero(g_blk)
    if gys.size > 4096:
        step = max(1, gys.size // 4096)
        gys, gxs = gys[::step], gxs[::step]
    if gys.size > 0:
        g_vals = st[:, gys, gxs].astype(np.float32)
        g_prof = g_vals.mean(axis=1)
        g_std = g_vals.std(axis=1) + 1e-6
    else:
        g_prof = np.zeros(z_depth, dtype=np.float32)
        g_std = np.ones(z_depth, dtype=np.float32)

    # Lazy local-patch global 7x7 std fallback stats (only used if a ring has <24 blank pixels)
    global_lstd_stats: dict[int, tuple[float, float]] = {}

    def _get_global_lstd_stats(layer_idx: int) -> tuple[float, float]:
        if layer_idx not in global_lstd_stats:
            if gys.size == 0:
                global_lstd_stats[layer_idx] = (0.0, 1.0)
            else:
                g_step = max(1, gys.size // 256)
                s_ys = gys[::g_step]
                s_xs = gxs[::g_step]
                vals = np.empty(s_ys.size, dtype=np.float32)
                for k_i in range(s_ys.size):
                    ry, rx = int(s_ys[k_i]), int(s_xs[k_i])
                    a0, a1 = max(0, ry - 3), min(h, ry + 4)
                    b0, b1 = max(0, rx - 3), min(w, rx + 4)
                    vals[k_i] = float(st[layer_idx, a0:a1, b0:b1].astype(np.float32).std())
                global_lstd_stats[layer_idx] = (float(vals.mean()), float(vals.std()) + 1e-6)
        return global_lstd_stats[layer_idx]

    # Precompute ring mask offset template
    ro = int(ring_outer_px)
    ri = int(ring_inner_px)
    yy, xx = np.ogrid[-ro : ro + 1, -ro : ro + 1]
    rr2 = yy * yy + xx * xx
    ring_tpl = (rr2 >= ri * ri) & (rr2 <= ro * ro)

    d_prof_out = np.zeros((n, 9), dtype=np.float32)
    delta_z_out = np.zeros(n, dtype=np.float32)
    c_gap_mean_out = np.zeros(n, dtype=np.float32)
    c_gap_min_out = np.zeros(n, dtype=np.float32)
    c_gap_tail_out = np.full(n, np.nan, dtype=np.float32)
    rough_out = np.zeros(n, dtype=np.float32)
    verso_out = np.zeros(n, dtype=np.float32)
    c2_out = np.zeros(n, dtype=np.float32)
    c4_out = np.zeros(n, dtype=np.float32)
    z0_out = np.zeros(n, dtype=np.float32)
    zr_out = np.zeros(n, dtype=np.float32)

    center_z = z_depth // 2
    half_fft = int(fft_patch_px) // 2

    for i in range(n):
        r, c = int(coords[i, 0]), int(coords[i, 1])
        z0_out[i] = z0[r, c]
        zr_out[i] = zr[r, c]

        # Extract local [Z, <=97, <=97] crop around (r, c) in float32 (zero full-canvas RAM bloat!)
        r0, r1 = max(0, r - ro), min(h, r + ro + 1)
        c0, c1 = max(0, c - ro), min(w, c + ro + 1)
        lr, lc = r - r0, c - c0
        sub_vol = st[:, r0:r1, c0:c1].astype(np.float32)

        tpl = ring_tpl[r0 - (r - ro) : r1 - (r - ro), c0 - (c - ro) : c1 - (c - ro)]
        ring_blk = tpl & val[r0:r1, c0:c1] & (z0[r0:r1, c0:c1] < -1.5)
        if int(ring_blk.sum()) < 32:
            ring_blk = tpl & val[r0:r1, c0:c1] & (z0[r0:r1, c0:c1] < 0.0)
        if int(ring_blk.sum()) >= 24:
            sub_st = sub_vol[:, ring_blk]
            prof_blk = sub_st.mean(axis=1)
            std_blk = sub_st.std(axis=1) + 1e-6
            has_ring = True
        else:
            prof_blk = g_prof
            std_blk = g_std
            has_ring = False

        # Local blank papyrus peak
        sm_b = ndimage.uniform_filter1d(prof_blk, size=min(3, z_depth))
        lo_s = max(0, center_z - 5)
        hi_s = min(z_depth - 1, center_z + 5)
        pk_idx = int(np.argmax(sm_b[lo_s : hi_s + 1]) + lo_s)

        # Normalized 3x3 local CT Z-profile around (r, c) to reduce single-voxel shot noise
        pr0, pr1 = max(0, lr - 1), min(r1 - r0, lr + 2)
        pc0, pc1 = max(0, lc - 1), min(c1 - c0, lc + 2)
        loc_prof = sub_vol[:, pr0:pr1, pc0:pc1].mean(axis=(1, 2))
        d_full = (loc_prof - prof_blk) / std_blk

        # 9-bin residual over Delta_z in [-4..+4]
        for j, dz in enumerate(range(-4, 5)):
            zi = pk_idx + dz
            if 0 <= zi < z_depth:
                d_prof_out[i, j] = float(d_full[zi])

        # Peak shift relative to blank peak (computed strictly on local crop!)
        if z_depth >= 5:
            sm3_loc = (sub_vol[:-2] + sub_vol[1:-1] + sub_vol[2:]) / 3.0
            pk_map = np.argmax(sm3_loc, axis=0).astype(np.float32) + 1.0
        else:
            pk_map = np.argmax(sub_vol, axis=0).astype(np.float32)
        blk_pks = pk_map[ring_blk] if has_ring else np.array([float(pk_idx)], dtype=np.float32)
        delta_z_out[i] = float(pk_map[lr, lc] - float(blk_pks.mean()))

        # Universal air-gap closure (+3..+8) & trough (+2..+6)
        gap_u = [pk_idx + dz for dz in range(3, 9) if 0 <= pk_idx + dz < z_depth]
        c_gap_mean_out[i] = float(d_full[gap_u].mean()) if gap_u else 0.0
        gap_t = [pk_idx + dz for dz in range(2, 7) if 0 <= pk_idx + dz < z_depth]
        if gap_t:
            gk = gap_t[int(np.argmin(prof_blk[gap_t]))]
            c_gap_min_out[i] = float(d_full[gk])

        # Auxiliary extended air-gap tail (+8..+10) on 25z/28z/31z stacks
        if pk_idx + 10 < z_depth:
            c_gap_tail_out[i] = float(d_full[pk_idx + 8 : pk_idx + 11].mean())

        # Verso bleed (-6..-3)
        verso_idx = [pk_idx + dz for dz in range(-6, -2) if 0 <= pk_idx + dz < z_depth]
        verso_out[i] = float(d_full[verso_idx].mean()) if verso_idx else 0.0

        # Micro-roughness contrast at pk_idx (computed locally on +3-padded crop for exact 7x7 parity!)
        pad_r0, pad_r1 = max(0, r0 - 3), min(h, r1 + 3)
        pad_c0, pad_c1 = max(0, c0 - 3), min(w, c1 + 3)
        s0_loc = st[pk_idx, pad_r0:pad_r1, pad_c0:pad_c1].astype(np.float32)
        lm_loc = ndimage.uniform_filter(s0_loc, size=7)
        lstd_pad = np.sqrt(np.maximum(ndimage.uniform_filter(s0_loc * s0_loc, size=7) - lm_loc * lm_loc, 0.0))
        lstd_loc = lstd_pad[r0 - pad_r0 : r1 - pad_r0, c0 - pad_c0 : c1 - pad_c0]
        if has_ring:
            rl = lstd_loc[ring_blk]
            rough_out[i] = float((lstd_loc[lr, lc] - float(rl.mean())) / (float(rl.std()) + 1e-6))
        else:
            g_mu, g_sd = _get_global_lstd_stats(pk_idx)
            rough_out[i] = float((lstd_loc[lr, lc] - g_mu) / g_sd)

        # c2 & c4 angular harmonics on 32x32 patch at pk_idx
        fr0, fr1 = r - half_fft, r + half_fft
        fc0, fc1 = c - half_fft, c + half_fft
        if fr0 >= 0 and fr1 <= h and fc0 >= 0 and fc1 <= w:
            patch_2d = st[pk_idx, fr0:fr1, fc0:fc1].astype(np.float32)
        else:
            patch_2d = np.pad(
                st[pk_idx, max(0, fr0) : min(h, fr1), max(0, fc0) : min(w, fc1)].astype(np.float32),
                (
                    (max(0, -fr0), max(0, fr1 - h)),
                    (max(0, -fc0), max(0, fc1 - w)),
                ),
                mode="reflect",
            )
        c2_val, c4_val = compute_angular_harmonics_c2_c4(patch_2d)
        c2_out[i] = c2_val
        c4_out[i] = c4_val

    return {
        "d_prof": d_prof_out,
        "delta_z_vx": delta_z_out,
        "c_gap_mean": c_gap_mean_out,
        "c_gap_min": c_gap_min_out,
        "c_gap_tail_8_10": c_gap_tail_out,
        "roughness_z": rough_out,
        "verso_bleed": verso_out,
        "c2": c2_out,
        "c4": c4_out,
        "z0": z0_out,
        "zrev": zr_out,
        "pol_margin": z0_out - zr_out,
    }


def _spaced_sample_coords(
    mask_hw: np.ndarray,
    max_samples: int,
    *,
    min_stride: int = 16,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample up to ``max_samples`` coordinates from ``mask_hw`` on a ``min_stride`` grid."""
    sub = np.zeros_like(mask_hw, dtype=bool)
    sub[::min_stride, ::min_stride] = mask_hw[::min_stride, ::min_stride]
    ys, xs = np.nonzero(sub)
    if ys.size == 0:
        ys, xs = np.nonzero(mask_hw)
    if ys.size == 0:
        return np.zeros((0, 2), dtype=np.int64)
    if ys.size > max_samples:
        idx = rng.choice(ys.size, size=int(max_samples), replace=False)
        ys, xs = ys[idx], xs[idx]
    return np.stack([ys, xs], axis=1).astype(np.int64)


def _match_z0_histogram(
    pos_z0: np.ndarray,
    neg_z0: np.ndarray,
    *,
    n_bins: int = 10,
    max_neg: int | None = None,
    rng: np.random.Generator,
) -> np.ndarray:
    """Return index subset of ``neg_z0`` matching ``pos_z0`` decile distribution cleanly."""
    if pos_z0.size == 0 or neg_z0.size == 0:
        return np.arange(neg_z0.size, dtype=np.int64)
    edges = np.quantile(pos_z0, np.linspace(0.0, 1.0, int(n_bins) + 1))
    edges[0] = -np.inf
    edges[-1] = np.inf
    target_total = int(min(neg_z0.size, pos_z0.size if max_neg is None else max_neg))
    chosen: list[np.ndarray] = []
    for b in range(int(n_bins)):
        p_cnt = int(((pos_z0 >= edges[b]) & (pos_z0 < edges[b + 1])).sum())
        n_idx = np.flatnonzero((neg_z0 >= edges[b]) & (neg_z0 < edges[b + 1]))
        if n_idx.size == 0 or p_cnt == 0:
            continue
        want = max(1, round(target_total * (p_cnt / float(pos_z0.size))))
        take = min(want, n_idx.size)
        chosen.append(rng.choice(n_idx, size=take, replace=False))
    if not chosen:
        take = min(target_total, neg_z0.size)
        return rng.choice(neg_z0.size, size=take, replace=False)
    return np.sort(np.unique(np.concatenate(chosen)))


def _mutual_z0_match_with_status(
    pos_idx: np.ndarray,
    neg_idx: np.ndarray,
    z0: np.ndarray,
    *,
    n_bins: int = 8,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Mutually match ``pos_idx`` & ``neg_idx`` across shared ``z_0`` overlap and report ``has_overlap``."""
    p_arr = np.asarray(pos_idx, dtype=np.int64)
    n_arr = np.asarray(neg_idx, dtype=np.int64)
    if p_arr.size < 4 or n_arr.size < 4:
        return p_arr, n_arr, False
    zp = np.asarray(z0[p_arr], dtype=np.float64)
    zn = np.asarray(z0[n_arr], dtype=np.float64)
    lo = max(float(zp.min()), float(zn.min()))
    hi = min(float(zp.max()), float(zn.max()))
    if hi <= lo:
        return p_arr, n_arr, False
    p_ov = p_arr[(zp >= lo) & (zp <= hi)]
    n_ov = n_arr[(zn >= lo) & (zn <= hi)]
    if p_ov.size < 4 or n_ov.size < 4:
        return p_arr, n_arr, False
    combined_z = np.concatenate([z0[p_ov], z0[n_ov]])
    nb = min(int(n_bins), max(2, min(p_ov.size, n_ov.size) // 3))
    edges = np.quantile(combined_z, np.linspace(0.0, 1.0, nb + 1))
    edges[0] = -np.inf
    edges[-1] = np.inf
    p_sel: list[np.ndarray] = []
    n_sel: list[np.ndarray] = []
    for b in range(nb):
        pb = p_ov[(z0[p_ov] >= edges[b]) & (z0[p_ov] < edges[b + 1])]
        nb_idx = n_ov[(z0[n_ov] >= edges[b]) & (z0[n_ov] < edges[b + 1])]
        take = min(pb.size, nb_idx.size)
        if take <= 0:
            continue
        p_sel.append(rng.choice(pb, size=take, replace=False) if pb.size > take else pb)
        n_sel.append(rng.choice(nb_idx, size=take, replace=False) if nb_idx.size > take else nb_idx)
    if not p_sel:
        return p_arr, n_arr, False
    p_out = np.sort(np.concatenate(p_sel))
    n_out = np.sort(np.concatenate(n_sel))
    return p_out, n_out, bool(p_out.size >= 4 and n_out.size >= 4)


def _mutual_z0_match_indices(
    pos_idx: np.ndarray,
    neg_idx: np.ndarray,
    z0: np.ndarray,
    *,
    n_bins: int = 8,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Mutually match ``pos_idx`` & ``neg_idx`` across their shared ``z_0`` overlap so baseline AUC ~ 0.50."""
    p_out, n_out, _ok = _mutual_z0_match_with_status(pos_idx, neg_idx, z0, n_bins=n_bins, rng=rng)
    return p_out, n_out


def _shuffle_within_scroll_and_score_bin(
    d_prof: np.ndarray,
    feat_cols: Mapping[str, np.ndarray],
    scrolls: np.ndarray,
    z0: np.ndarray,
    *,
    n_bins: int = 8,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Permute physics features strictly within each ``(scroll, z_0-bin)`` cell (#155 control)."""
    d_shuf = d_prof.copy()
    f_shuf = {k: v.copy() for k, v in feat_cols.items()}
    for sc in sorted(set(scrolls.tolist())):
        sm = np.flatnonzero(scrolls == sc)
        if sm.size < 2:
            continue
        edges = np.quantile(z0[sm], np.linspace(0.0, 1.0, min(int(n_bins), max(2, sm.size // 4)) + 1))
        edges[0] = -np.inf
        edges[-1] = np.inf
        for b in range(edges.size - 1):
            cell = sm[(z0[sm] >= edges[b]) & (z0[sm] < edges[b + 1])]
            if cell.size < 2:
                continue
            perm = rng.permutation(cell)
            d_shuf[cell] = d_prof[perm]
            for k, arr_shuf in f_shuf.items():
                arr_shuf[cell] = feat_cols[k][perm]
    return d_shuf, f_shuf


def _assemble_physics_matrix(
    d_prof: np.ndarray,
    feats: Mapping[str, np.ndarray],
    u_ink: np.ndarray,
) -> np.ndarray:
    """Project ``d_prof`` onto fold-estimated ``u_ink`` and build ordered ``[N, 10]`` matrix."""
    proj = d_prof @ u_ink
    perp = np.linalg.norm(d_prof - proj[:, None] * u_ink[None, :], axis=1)
    return np.column_stack(
        [
            perp,
            proj,
            feats["delta_z_vx"],
            feats["c_gap_mean"],
            feats["c_gap_min"],
            feats["roughness_z"],
            feats["verso_bleed"],
            feats["c2"],
            feats["c4"],
            feats["pol_margin"],
        ]
    ).astype(np.float64)


def _estimate_canonical_ink_dipole(d_prof: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Estimate unit canonical ink dipole ``u_ink`` strictly from training-fold positives."""
    yb = np.asarray(y, dtype=bool)
    mu = d_prof[yb].mean(axis=0).astype(np.float64) if yb.any() else np.zeros(d_prof.shape[1], dtype=np.float64)
    nrm = float(np.linalg.norm(mu))
    if nrm <= 1e-8:
        u = np.zeros(d_prof.shape[1], dtype=np.float64)
        u[min(6, d_prof.shape[1] - 1)] = 1.0
        return u
    return mu / nrm


def evaluate_loso_physics_table(
    *,
    d_prof: np.ndarray,
    feats: Mapping[str, np.ndarray],
    z0: np.ndarray,
    y: np.ndarray,
    scrolls: np.ndarray,
    source_kind: np.ndarray,  # "labeled_ink" | "labeled_blank" | "train_hn"
    rng: np.random.Generator,
    level_name: str,
) -> dict[str, Any]:
    """Run strict 5-fold Labeled LOSO + 4-fold HN LOSO across monotone veto, tanh, & shuffled control."""
    scrolls_arr = np.asarray(scrolls)
    src_arr = np.asarray(source_kind)
    yb = np.asarray(y, dtype=bool)
    z0f = np.asarray(z0, dtype=np.float64)

    labeled_scrolls = sorted(set(scrolls_arr[src_arr != "train_hn"].tolist()))
    hn_scrolls = sorted(set(scrolls_arr[src_arr == "train_hn"].tolist()))

    # Build shuffled-channel control strictly within (scroll, z0-bin)
    phys_only_keys = ("delta_z_vx", "c_gap_mean", "c_gap_min", "roughness_z", "verso_bleed", "c2", "c4", "pol_margin")
    d_shuf, f_shuf = _shuffle_within_scroll_and_score_bin(
        d_prof, {k: feats[k] for k in phys_only_keys}, scrolls_arr, z0f, rng=rng
    )

    def _fit_and_score_fold(
        tr_mask: np.ndarray,
        te_mask: np.ndarray,
        d_mat: np.ndarray,
        f_dict: Mapping[str, np.ndarray],
    ) -> dict[str, Any]:
        u_ink = _estimate_canonical_ink_dipole(d_mat[tr_mask], yb[tr_mask])
        X_tr = _assemble_physics_matrix(d_mat[tr_mask], {k: v[tr_mask] for k, v in f_dict.items()}, u_ink)
        X_te = _assemble_physics_matrix(d_mat[te_mask], {k: v[te_mask] for k, v in f_dict.items()}, u_ink)
        mu = X_tr.mean(axis=0)
        sd = X_tr.std(axis=0) + 1e-6
        X_tr_s = (X_tr - mu) / sd
        X_te_s = (X_te - mu) / sd
        sw = _balanced_weights(yb[tr_mask], scrolls_arr[tr_mask])

        # Indices in PHYSICS_FEATURE_NAMES: 0=h_hat_perp (D), 3=c_gap_mean (G), 5=roughness_z (R)
        mono = fit_monotone_roughness_veto(
            z0f[tr_mask], X_tr_s[:, 3], X_tr_s[:, 0], X_tr_s[:, 5], yb[tr_mask], sample_weight=sw
        )
        z_mono = predict_monotone_roughness_veto(mono, z0f[te_mask], X_te_s[:, 3], X_te_s[:, 0], X_te_s[:, 5])

        tanh_m = fit_bounded_tanh_residual(z0f[tr_mask], X_tr_s, yb[tr_mask], sample_weight=sw, delta_max=2.0)
        z_tanh = predict_bounded_tanh_residual(tanh_m, z0f[te_mask], X_te_s)
        return {
            "z_base": z0f[te_mask],
            "z_mono": z_mono,
            "z_tanh": z_tanh,
            "mono_params": {k: round(float(v), 4) for k, v in mono.items()},
        }

    # Loop A: 5-fold Labeled Scroll LOSO (held-out labeled scroll vs its own blanks & ink)
    def _fold_stats(z_arr: np.ndarray, y_mask: np.ndarray) -> dict[str, Any]:
        rec50 = float((z_arr[y_mask] >= 0.0).mean()) if y_mask.any() else None
        fpr50 = float((z_arr[~y_mask] >= 0.0).mean()) if (~y_mask).any() else None
        return {
            "auc": _safe_auc(z_arr, y_mask),
            "recall@0.50": round(rec50, 6) if rec50 is not None else None,
            "blank_fpr@0.50": round(fpr50, 6) if fpr50 is not None else None,
        }

    labeled_folds: dict[str, Any] = {}
    for held_sc in labeled_scrolls:
        tr_m = scrolls_arr != held_sc
        te_m = (scrolls_arr == held_sc) & (src_arr != "train_hn")
        if not te_m.any() or not tr_m.any() or not yb[tr_m].any() or yb[tr_m].all():
            continue
        res_real = _fit_and_score_fold(tr_m, te_m, d_prof, feats)
        res_shuf = _fit_and_score_fold(tr_m, te_m, d_shuf, f_shuf)
        y_te = yb[te_m]

        base_s = _fold_stats(res_real["z_base"], y_te)
        mono_s = _fold_stats(res_real["z_mono"], y_te)
        tanh_s = _fold_stats(res_real["z_tanh"], y_te)
        shuf_mono_s = _fold_stats(res_shuf["z_mono"], y_te)
        shuf_tanh_s = _fold_stats(res_shuf["z_tanh"], y_te)
        rel_rec_mono = (
            round(mono_s["recall@0.50"] / base_s["recall@0.50"], 4)
            if (mono_s["recall@0.50"] is not None and base_s["recall@0.50"] and base_s["recall@0.50"] > 0)
            else None
        )
        rel_rec_tanh = (
            round(tanh_s["recall@0.50"] / base_s["recall@0.50"], 4)
            if (tanh_s["recall@0.50"] is not None and base_s["recall@0.50"] and base_s["recall@0.50"] > 0)
            else None
        )
        labeled_folds[held_sc] = {
            "n_ink": int(y_te.sum()),
            "n_blank": int((~y_te).sum()),
            "baseline_z0": base_s,
            "monotone_veto": {**mono_s, "rel_recall_retention": rel_rec_mono, "params": res_real["mono_params"]},
            "bounded_tanh": {**tanh_s, "rel_recall_retention": rel_rec_tanh},
            "shuffled_control_monotone": shuf_mono_s,
            "shuffled_control_tanh": shuf_tanh_s,
        }

    # Loop B: Strict Paired Double-LOSO across (held_lbl in labeled_scrolls, held_hn in hn_scrolls)
    # Zero in-sample positives or negatives: tr_m excludes BOTH held_lbl and held_hn, and AUC is scored
    # on mutually z0-matched (held_lbl ink, held_hn FP) pairs so baseline_z0_auc ~ 0.50!
    def _hn_pair_stats(
        z_arr_m: np.ndarray,
        z_ref_m: np.ndarray,
        y_m: np.ndarray,
        z_arr_hn_all: np.ndarray,
        z_ref_hn_all: np.ndarray,
    ) -> dict[str, Any]:
        fpr_base = float((z_ref_hn_all >= 0.0).mean())
        fpr_new = float((z_arr_hn_all >= 0.0).mean())
        red = (fpr_base - fpr_new) / fpr_base if fpr_base > 0 else 0.0
        auc_base = _safe_auc(z_ref_m, y_m)
        auc_new = _safe_auc(z_arr_m, y_m)
        delta = (auc_new - auc_base) if (auc_new is not None and auc_base is not None) else None
        return {
            "ink_vs_hn_auc": auc_new,
            "delta_auc_vs_z0": delta,
            "hn_fpr@0.50": fpr_new,
            "hn_fpr_reduction_frac": red,
            "hn_p99_logit": float(np.percentile(z_arr_hn_all, 99)),
        }

    def _agg_pair_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
        def _mean_or_none(key: str) -> float | None:
            vals = [float(r[key]) for r in rows if r.get(key) is not None]
            return round(float(np.mean(vals)), 6) if vals else None

        return {
            "ink_vs_hn_auc": _mean_or_none("ink_vs_hn_auc"),
            "delta_auc_vs_z0": _mean_or_none("delta_auc_vs_z0"),
            "hn_fpr@0.50": _mean_or_none("hn_fpr@0.50"),
            "hn_fpr_reduction_frac": _mean_or_none("hn_fpr_reduction_frac"),
            "hn_p99_logit": _mean_or_none("hn_p99_logit"),
        }

    hn_folds: dict[str, Any] = {}
    double_loso_pairs_checked = 0
    for held_hn in hn_scrolls:
        te_hn_idx = np.flatnonzero((scrolls_arr == held_hn) & (src_arr == "train_hn"))
        if te_hn_idx.size == 0:
            continue
        pair_base_aucs: list[float] = []
        pair_base_fprs: list[float] = []
        pair_base_p99s: list[float] = []
        pair_mono: list[dict[str, Any]] = []
        pair_tanh: list[dict[str, Any]] = []
        pair_smono: list[dict[str, Any]] = []
        pair_stanh: list[dict[str, Any]] = []
        last_mono_params: dict[str, float] = {}
        paired_lbl_names: list[str] = []

        for held_lbl in labeled_scrolls:
            te_pos_idx = np.flatnonzero((scrolls_arr == held_lbl) & (src_arr == "labeled_ink"))
            if te_pos_idx.size < 2:
                continue
            tr_m = (scrolls_arr != held_hn) & (scrolls_arr != held_lbl)
            if not tr_m.any() or not yb[tr_m].any() or yb[tr_m].all():
                continue
            # Hard invariant: ZERO train/test scroll overlap on every paired fold!
            if not set(scrolls_arr[tr_m].tolist()).isdisjoint({held_hn, held_lbl}):
                raise Rung1GuardError(f"Double-LOSO leakage detected on ({held_lbl}, {held_hn})")

            # Score all held_hn points (for raw HN FPR) + mutually z0-matched (held_lbl ink, held_hn FP) for AUC
            p_m, n_m = _mutual_z0_match_indices(te_pos_idx, te_hn_idx, z0f, rng=rng)
            eval_idx = np.unique(np.concatenate([te_hn_idx, p_m, n_m]))
            te_m = np.zeros(scrolls_arr.size, dtype=bool)
            te_m[eval_idx] = True
            res_real = _fit_and_score_fold(tr_m, te_m, d_prof, feats)
            res_shuf = _fit_and_score_fold(tr_m, te_m, d_shuf, f_shuf)

            idx_to_pos = {int(g): i for i, g in enumerate(eval_idx)}
            pos_hn_all = np.array([idx_to_pos[int(g)] for g in te_hn_idx], dtype=np.int64)
            pos_match = np.array([idx_to_pos[int(g)] for g in np.concatenate([p_m, n_m])], dtype=np.int64)
            y_match = np.concatenate([np.ones(p_m.size, dtype=bool), np.zeros(n_m.size, dtype=bool)])

            b_auc = _safe_auc(res_real["z_base"][pos_match], y_match)
            if b_auc is not None:
                pair_base_aucs.append(b_auc)
            pair_base_fprs.append(float((res_real["z_base"][pos_hn_all] >= 0.0).mean()))
            pair_base_p99s.append(float(np.percentile(res_real["z_base"][pos_hn_all], 99)))
            pair_mono.append(
                _hn_pair_stats(
                    res_real["z_mono"][pos_match], res_real["z_base"][pos_match], y_match,
                    res_real["z_mono"][pos_hn_all], res_real["z_base"][pos_hn_all],
                )
            )
            pair_tanh.append(
                _hn_pair_stats(
                    res_real["z_tanh"][pos_match], res_real["z_base"][pos_match], y_match,
                    res_real["z_tanh"][pos_hn_all], res_real["z_base"][pos_hn_all],
                )
            )
            pair_smono.append(
                _hn_pair_stats(
                    res_shuf["z_mono"][pos_match], res_shuf["z_base"][pos_match], y_match,
                    res_shuf["z_mono"][pos_hn_all], res_shuf["z_base"][pos_hn_all],
                )
            )
            pair_stanh.append(
                _hn_pair_stats(
                    res_shuf["z_tanh"][pos_match], res_shuf["z_base"][pos_match], y_match,
                    res_shuf["z_tanh"][pos_hn_all], res_shuf["z_base"][pos_hn_all],
                )
            )
            last_mono_params = res_real["mono_params"]
            paired_lbl_names.append(held_lbl)
            double_loso_pairs_checked += 1

        if not pair_mono:
            continue
        hn_folds[held_hn] = {
            "n_hn": int(te_hn_idx.size),
            "paired_labeled_scrolls": paired_lbl_names,
            "strict_double_loso_zero_overlap": True,
            "baseline_z0": {
                "ink_vs_hn_auc": round(float(np.mean(pair_base_aucs)), 6) if pair_base_aucs else None,
                "hn_fpr@0.50": round(float(np.mean(pair_base_fprs)), 6),
                "hn_p99_logit": round(float(np.mean(pair_base_p99s)), 4),
            },
            "monotone_veto": {**_agg_pair_stats(pair_mono), "params": last_mono_params},
            "bounded_tanh": _agg_pair_stats(pair_tanh),
            "shuffled_control_monotone": _agg_pair_stats(pair_smono),
            "shuffled_control_tanh": _agg_pair_stats(pair_stanh),
        }

    # Summarize gate verdict
    mono_rec_pass = sum(
        1
        for f in labeled_folds.values()
        if (f["monotone_veto"]["rel_recall_retention"] or 0.0) >= 0.95
    )
    tanh_rec_pass = sum(
        1
        for f in labeled_folds.values()
        if (f["bounded_tanh"]["rel_recall_retention"] or 0.0) >= 0.95
    )
    mono_hn_pass = sum(
        1 for f in hn_folds.values() if (f["monotone_veto"]["hn_fpr_reduction_frac"] or 0.0) >= 0.40
    )
    tanh_hn_pass = sum(
        1 for f in hn_folds.values() if (f["bounded_tanh"]["hn_fpr_reduction_frac"] or 0.0) >= 0.40
    )
    mono_dauc = [f["monotone_veto"]["delta_auc_vs_z0"] for f in hn_folds.values() if f["monotone_veto"]["delta_auc_vs_z0"] is not None]
    tanh_dauc = [f["bounded_tanh"]["delta_auc_vs_z0"] for f in hn_folds.values() if f["bounded_tanh"]["delta_auc_vs_z0"] is not None]
    shuf_dauc = [f["shuffled_control_tanh"]["delta_auc_vs_z0"] for f in hn_folds.values() if f["shuffled_control_tanh"]["delta_auc_vs_z0"] is not None]
    lbl_mono_dauc = [
        f["monotone_veto"]["auc"] - f["baseline_z0"]["auc"]
        for f in labeled_folds.values()
        if f["monotone_veto"]["auc"] is not None and f["baseline_z0"]["auc"] is not None
    ]
    lbl_tanh_dauc = [
        f["bounded_tanh"]["auc"] - f["baseline_z0"]["auc"]
        for f in labeled_folds.values()
        if f["bounded_tanh"]["auc"] is not None and f["baseline_z0"]["auc"] is not None
    ]
    lbl_shuf_dauc = [
        f["shuffled_control_tanh"]["auc"] - f["baseline_z0"]["auc"]
        for f in labeled_folds.values()
        if f["shuffled_control_tanh"]["auc"] is not None and f["baseline_z0"]["auc"] is not None
    ]

    return {
        "level": level_name,
        "n_labeled_scrolls": len(labeled_folds),
        "n_hn_scrolls": len(hn_folds),
        "strict_double_loso_pairs_checked": double_loso_pairs_checked,
        "labeled_loso_folds": labeled_folds,
        "hn_loso_folds": hn_folds,
        "summary": {
            "monotone_labeled_recall_ge95_folds": f"{mono_rec_pass}/{len(labeled_folds)}",
            "monotone_labeled_mean_delta_auc": round(float(np.mean(lbl_mono_dauc)), 6) if lbl_mono_dauc else None,
            "monotone_hn_fpr_drop_ge40_folds": f"{mono_hn_pass}/{len(hn_folds)}",
            "monotone_mean_hn_delta_auc": round(float(np.mean(mono_dauc)), 6) if mono_dauc else None,
            "tanh_labeled_recall_ge95_folds": f"{tanh_rec_pass}/{len(labeled_folds)}",
            "tanh_labeled_mean_delta_auc": round(float(np.mean(lbl_tanh_dauc)), 6) if lbl_tanh_dauc else None,
            "tanh_hn_fpr_drop_ge40_folds": f"{tanh_hn_pass}/{len(hn_folds)}",
            "tanh_mean_hn_delta_auc": round(float(np.mean(tanh_dauc)), 6) if tanh_dauc else None,
            "shuffled_control_labeled_mean_delta_auc": round(float(np.mean(lbl_shuf_dauc)), 6) if lbl_shuf_dauc else None,
            "shuffled_control_mean_hn_delta_auc": round(float(np.mean(shuf_dauc)), 6) if shuf_dauc else None,
            "tanh_hn_net_delta_auc_over_shuffled": (
                round(float(np.mean(tanh_dauc) - np.mean(shuf_dauc)), 6)
                if (tanh_dauc and shuf_dauc)
                else None
            ),
        },
    }


def extract_fired_components_features(
    stack_zyx: np.ndarray,
    z0_hw: np.ndarray,
    zrev_hw: np.ndarray,
    valid_hw: np.ndarray,
    *,
    scroll: str,
    ink_hw: np.ndarray | None = None,
    sup_hw: np.ndarray | None = None,
    is_hn: bool = False,
    min_area_px: int = 16,
    max_components: int = 200,
) -> dict[str, Any]:
    """Extract connected-component-level physics features on ``z0 >= 0`` fired detections."""
    fired = (np.asarray(z0_hw, dtype=np.float32) >= 0.0) & np.asarray(valid_hw, dtype=bool)
    if sup_hw is not None:
        fired = fired & np.asarray(sup_hw, dtype=bool)
    labeled, n_cc = ndimage.label(fired)
    if n_cc == 0:
        return {"count": 0}

    counts = np.bincount(labeled.ravel())[1:]
    valid_ids = np.flatnonzero(counts >= int(min_area_px)) + 1
    if valid_ids.size == 0:
        return {"count": 0}
    # Keep top max_components by area so runtime stays bounded
    if valid_ids.size > int(max_components):
        order = np.argsort(counts[valid_ids - 1])[::-1][: int(max_components)]
        valid_ids = valid_ids[order]

    objs = ndimage.find_objects(labeled)
    centroids: list[tuple[int, int]] = []
    comp_z0: list[float] = []
    comp_y: list[bool] = []
    comp_src: list[str] = []
    for cid in valid_ids:
        sl = objs[int(cid) - 1]
        if sl is None:
            continue
        sub_m = labeled[sl] == int(cid)
        ys, xs = np.nonzero(sub_m)
        cy = int(sl[0].start + round(float(ys.mean())))
        cx = int(sl[1].start + round(float(xs.mean())))
        if is_hn:
            y_val = False
            src_val = "train_hn"
        else:
            ink_frac = float(np.asarray(ink_hw, dtype=bool)[sl][sub_m].mean()) if ink_hw is not None else 0.0
            if ink_frac >= 0.25:
                y_val = True
                src_val = "labeled_ink"
            elif ink_frac == 0.0:
                y_val = False
                src_val = "labeled_blank"
            else:
                continue  # Ignore ambiguous partial-overlap boundary components
        centroids.append((cy, cx))
        comp_z0.append(float(np.asarray(z0_hw, dtype=np.float32)[sl][sub_m].mean()))
        comp_y.append(y_val)
        comp_src.append(src_val)

    if not centroids:
        return {"count": 0}
    coords = np.asarray(centroids, dtype=np.int64)
    feats = extract_physics_features_at_coords(stack_zyx, z0_hw, zrev_hw, valid_hw, coords)
    feats["z0"] = np.asarray(comp_z0, dtype=np.float32)
    return {
        "count": len(centroids),
        "feats": feats,
        "y": np.asarray(comp_y, dtype=bool),
        "scroll": np.full(len(centroids), scroll, dtype=object),
        "source_kind": np.asarray(comp_src, dtype=object),
    }


def run_z_shift_sweep(
    model: Any,
    *,
    labeled_vols: Sequence[Any],
    hn_windows: Sequence[Any],
    device: str,
    patch_size: int = 128,
    input_depth: int = 17,
    crops_per_scroll: int = 12,
    shifts: Sequence[int] = (-2, -1, 0, 1, 2),
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Run Z-shift sweep ``k in {-2,-1,0,+1,+2}`` across scrolls to test Z-peak offset & width."""
    import torch

    use_cuda = str(device).startswith("cuda")
    model.eval()
    results_by_scroll: dict[str, dict[str, Any]] = {}

    def _eval_crops(crops: list[tuple[np.ndarray, np.ndarray]]) -> dict[str, Any]:
        if not crops:
            return {"n_crops": 0}
        by_shift: dict[int, list[float]] = {int(k): [] for k in shifts}
        for slab, mask in crops:
            z_depth = slab.shape[0]
            lo, hi = fi.feasible_offset_range(z_depth, input_depth)
            for k in shifts:
                kk = max(lo, min(hi, int(k)))
                z_idx = fi.select_layer_indices(z_depth, input_depth, offset=kk, direction="forward")
                sub = vr.normalize_robust(slab[z_idx].astype(np.float32))
                x = torch.from_numpy(sub[None, None]).to(device)
                amp = torch.autocast("cuda", dtype=torch.float16) if use_cuda else nullcontext()
                with torch.inference_mode(), amp:
                    logits = model(x).float()[0, 0].cpu().numpy()
                by_shift[int(k)].append(float(logits[mask].mean()) if mask.any() else float(logits.mean()))
        mean_curve = {str(k): round(float(np.mean(v)), 5) for k, v in by_shift.items()}
        vals = np.array([float(np.mean(by_shift[int(k)])) for k in shifts], dtype=np.float64)
        sh_arr = np.array([int(k) for k in shifts], dtype=np.float64)
        pk_i = int(np.argmax(vals))
        pk_val = float(vals[pk_i])
        min_val = float(vals.min())
        half_lvl = 0.5 * (pk_val + min_val)
        fwhm = int((vals >= half_lvl).sum())
        return {
            "n_crops": len(crops),
            "mean_logit_by_shift": mean_curve,
            "peak_shift_k": int(sh_arr[pk_i]),
            "peak_logit": round(pk_val, 5),
            "sharpness_drop_edge": round(pk_val - 0.5 * (float(vals[0]) + float(vals[-1])), 5),
            "fwhm_bins": fwhm,
        }

    half = int(patch_size) // 2
    by_lbl_scroll: dict[str, list[Any]] = {}
    for v in labeled_vols:
        by_lbl_scroll.setdefault(v.scroll, []).append(v)
    for sc, vols in sorted(by_lbl_scroll.items()):
        crops: list[tuple[np.ndarray, np.ndarray]] = []
        for _ in range(int(crops_per_scroll)):
            vol = vols[int(rng.integers(0, len(vols)))]
            if vol.ink_coords.shape[0] == 0:
                continue
            r, c = vol.ink_coords[int(rng.integers(0, vol.ink_coords.shape[0]))]
            r0, c0 = max(0, int(r) - half), max(0, int(c) - half)
            r1, c1 = min(vol.stack.shape[1], r0 + patch_size), min(vol.stack.shape[2], c0 + patch_size)
            if (r1 - r0) == patch_size and (c1 - c0) == patch_size:
                crops.append((np.ascontiguousarray(vol.stack[:, r0:r1, c0:c1]), vol.ink[r0:r1, c0:c1]))
        results_by_scroll[f"labeled:{sc}"] = _eval_crops(crops)

    by_hn_scroll: dict[str, list[Any]] = {}
    for w in hn_windows:
        by_hn_scroll.setdefault(w.scroll, []).append(w)
    for sc, wins in sorted(by_hn_scroll.items()):
        crops = []
        for _ in range(int(crops_per_scroll)):
            win = wins[int(rng.integers(0, len(wins)))]
            st = win.stack[::-1] if win.polarity == "rev" else win.stack
            if win.sample_coords.shape[0] > 0:
                r, c = win.sample_coords[int(rng.integers(0, win.sample_coords.shape[0]))]
            else:
                r, c = win.row + win.window_px // 2, win.col + win.window_px // 2
            r0, c0 = max(0, int(r) - half), max(0, int(c) - half)
            r1, c1 = min(st.shape[1], r0 + patch_size), min(st.shape[2], c0 + patch_size)
            if (r1 - r0) == patch_size and (c1 - c0) == patch_size:
                crops.append((np.ascontiguousarray(st[:, r0:r1, c0:c1]), win.valid[r0:r1, c0:c1]))
        results_by_scroll[f"train_hn:{sc}"] = _eval_crops(crops)

    return {"shifts": [int(s) for s in shifts], "by_scroll": results_by_scroll}


# ------------------------------------------------------------------------------------------
# Exp 1B: Frozen DinoVol v2 (352500 MIT) LOSO Probe (Task 1, Task 2, Shuffled, 8x8 Sub-Patch)
# ------------------------------------------------------------------------------------------


def _extract_cube_ct_summary(cube_zyx: np.ndarray) -> np.ndarray:
    """Trivial CT-summary baseline: global quantiles (5) + center-pixel 17-slice Z profile (17) = 22-d."""
    arr = np.asarray(cube_zyx, dtype=np.float32)
    q = np.quantile(arr, [0.1, 0.25, 0.5, 0.75, 0.9]).astype(np.float32)
    cy, cx = arr.shape[1] // 2, arr.shape[2] // 2
    z_prof = arr[:, max(0, cy - 2) : cy + 3, max(0, cx - 2) : cx + 3].mean(axis=(1, 2))
    return np.concatenate([q, z_prof]).astype(np.float32)


def run_exp1b_dinovol_loso(
    *,
    vit_model: Any,
    cubes_zyx: np.ndarray,                 # [N, 17, 64, 64] robust_mad float32
    ink_masks_hw: np.ndarray,              # [N, 64, 64] bool (all False for train HNs)
    d_prof: np.ndarray,                    # [N, 9] raw normalized Z residual (u_ink fit strictly inside fold!)
    feats: Mapping[str, np.ndarray],       # aligned scalar physics features (zero global u_ink leak!)
    z0: np.ndarray,                        # [N] incumbent logits for mutual z0-matching & baseline_z0_auc
    y_point: np.ndarray,                   # [N] bool
    scrolls: np.ndarray,                   # [N] str
    source_kind: np.ndarray,               # [N] "labeled_ink" | "labeled_blank" | "train_hn"
    device: str,
    batch_size: int = 32,
    pca_dim: int = 64,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Run strict LOSO & paired double-LOSO evaluation of frozen DinoVol v2 tokens."""
    import torch

    use_cuda = str(device).startswith("cuda")
    bf16_ok = bool(use_cuda and torch.cuda.is_bf16_supported())
    amp_dtype = torch.bfloat16 if bf16_ok else torch.float16
    vit_model.eval()

    n = int(cubes_zyx.shape[0])
    center_tokens_list: list[np.ndarray] = []
    grid_tokens_list: list[np.ndarray] = []
    trivial_feats = np.stack([_extract_cube_ct_summary(cubes_zyx[i]) for i in range(n)], axis=0).astype(np.float64)

    for s0 in range(0, n, int(batch_size)):
        batch_np = np.ascontiguousarray(cubes_zyx[s0 : s0 + int(batch_size), None])
        x = torch.from_numpy(batch_np).to(device, non_blocking=use_cuda)
        amp = torch.autocast("cuda", dtype=amp_dtype) if use_cuda else nullcontext()
        with torch.inference_mode(), amp:
            grids, _meta = vit_model.forward_multiscale(x)
        # L2-normalize each tapped block's channel vector, take middle Z slice (Dz//2)
        norm_grids = []
        for g in grids:
            gf = g.float()
            dz = int(gf.shape[2])
            mid = gf[:, :, dz // 2]  # [B, C, Dh, Dw]
            mid = mid / (torch.linalg.norm(mid, dim=1, keepdim=True) + 1e-6)
            norm_grids.append(mid)
        cat_grid = torch.cat(norm_grids, dim=1)  # [B, sum(C), Dh, Dw]
        dh, dw = int(cat_grid.shape[2]), int(cat_grid.shape[3])
        # Center 2x2 token mean for point-level probe
        cy0, cy1 = max(0, dh // 2 - 1), min(dh, dh // 2 + 1)
        cx0, cx1 = max(0, dw // 2 - 1), min(dw, dw // 2 + 1)
        c_tok = cat_grid[:, :, cy0:cy1, cx0:cx1].mean(dim=(2, 3))
        center_tokens_list.append(c_tok.cpu().numpy())
        grid_tokens_list.append(cat_grid.cpu().numpy())

    dino_X = np.concatenate(center_tokens_list, axis=0).astype(np.float64)
    grid_all = np.concatenate(grid_tokens_list, axis=0).astype(np.float32)  # [N, D, Dh, Dw]
    dh, dw = int(grid_all.shape[2]), int(grid_all.shape[3])

    # Within-scroll spatially shuffled token control
    dino_shuf = dino_X.copy()
    for sc in sorted(set(scrolls.tolist())):
        idx = np.flatnonzero(scrolls == sc)
        if idx.size > 1:
            dino_shuf[idx] = dino_X[rng.permutation(idx)]

    def _loso_linear_probe(
        X_mat: np.ndarray,
        mask: np.ndarray,
        *,
        use_pca: bool = True,
        l2: float = 5.0,
    ) -> dict[str, Any]:
        sub_idx = np.flatnonzero(mask)
        sub_sc = scrolls[sub_idx]
        sub_y = y_point[sub_idx].astype(bool)
        per_fold: dict[str, float] = {}
        for held in sorted(set(sub_sc.tolist())):
            te = sub_sc == held
            tr = ~te
            if not sub_y[tr].any() or sub_y[tr].all() or not sub_y[te].any() or sub_y[te].all():
                continue
            Xtr = X_mat[sub_idx[tr]]
            Xte = X_mat[sub_idx[te]]
            if use_pca and Xtr.shape[1] > int(pca_dim):
                mu_p, basis = _fit_pca_basis(Xtr, max_dim=pca_dim)
                Xtr = (Xtr - mu_p) @ basis
                Xte = (Xte - mu_p) @ basis
            mu = Xtr.mean(axis=0)
            sd = Xtr.std(axis=0) + 1e-6
            w, b = fit_l2_logistic((Xtr - mu) / sd, sub_y[tr], sample_weight=_balanced_weights(sub_y[tr], sub_sc[tr]), l2=l2)
            scores = ((Xte - mu) / sd) @ w + b
            auc = _safe_auc(scores, sub_y[te])
            if auc is not None:
                per_fold[held] = auc
        return {
            "per_scroll_auc": per_fold,
            "macro_auc": round(float(np.mean(list(per_fold.values()))), 6) if per_fold else None,
        }

    # Task 1: Ink vs Same-Scroll Blank (strictly on labeled scrolls)
    task1_mask = source_kind != "train_hn"
    t1_dino = _loso_linear_probe(dino_X, task1_mask, use_pca=True)
    t1_triv = _loso_linear_probe(trivial_feats, task1_mask, use_pca=False)
    t1_shuf = _loso_linear_probe(dino_shuf, task1_mask, use_pca=True)

    # Task 2: Strict Paired Double-LOSO on mutually z0-matched (held_lbl ink, held_hn FP) pairs
    # Zero in-sample positives or negatives; u_ink estimated strictly inside each training fold!
    task2_mask = (source_kind == "labeled_ink") | (source_kind == "train_hn")
    t2_lbl_scrolls = sorted(set(scrolls[source_kind == "labeled_ink"].tolist()))
    t2_hn_scrolls = sorted(set(scrolls[source_kind == "train_hn"].tolist()))
    z0_arr = np.asarray(z0, dtype=np.float64)
    t2_keys = (
        "baseline_z0",
        "trivial_ct_summary",
        "dinovol",
        "physics",
        "dinovol_plus_physics",
        "shuffled_dinovol",
    )
    t2_results: dict[str, dict[str, float]] = {k: {} for k in t2_keys}
    t2_double_loso_pairs_checked = 0
    t2_skipped_no_overlap_pairs: list[dict[str, Any]] = []
    t2_pair_counts_by_hn: dict[str, dict[str, int]] = {}
    t2_univar_keys = ("roughness_z", "c2", "c4", "c_gap_mean", "c_gap_min", "delta_z_vx", "verso_bleed", "pol_margin")
    t2_univar_pair_aucs: dict[str, list[float]] = {k: [] for k in t2_univar_keys}

    for held_hn in t2_hn_scrolls:
        te_hn_all = np.flatnonzero((source_kind == "train_hn") & (scrolls == held_hn))
        if te_hn_all.size < 2:
            t2_pair_counts_by_hn[held_hn] = {"n_matched_pairs": 0, "n_skipped_pairs": 0}
            continue
        pair_scores: dict[str, list[float]] = {k: [] for k in t2_keys}
        n_matched_hn = 0
        n_skipped_hn = 0
        for held_lbl in t2_lbl_scrolls:
            te_pos_all = np.flatnonzero((source_kind == "labeled_ink") & (scrolls == held_lbl))
            if te_pos_all.size < 2:
                continue
            tr_m = task2_mask & (scrolls != held_hn) & (scrolls != held_lbl)
            if not y_point[tr_m].any() or y_point[tr_m].all():
                continue
            p_m, n_m, has_overlap = _mutual_z0_match_with_status(te_pos_all, te_hn_all, z0_arr, rng=rng)
            te_idx = np.concatenate([p_m, n_m])
            y_te = np.concatenate([np.ones(p_m.size, dtype=bool), np.zeros(n_m.size, dtype=bool)])
            if not y_te.any() or y_te.all():
                continue
            # Hard invariant: ZERO train/test scroll overlap on every paired Task 2 fold!
            if not set(scrolls[tr_m].tolist()).isdisjoint(set(scrolls[te_idx].tolist())):
                raise Rung1GuardError(f"Exp 1B Task 2 double-LOSO leakage on ({held_lbl}, {held_hn})")

            # Guardrail (#190): skip pairs with zero z0 overlap or unmatched baseline_z0_auc > 0.65
            # so non-overlapping train_hn scrolls (e.g. PHerc0175A base_auc=1.0) cannot falsely inflate Task 2!
            b_auc = _safe_auc(z0_arr[te_idx], y_te)
            if (not has_overlap) or (b_auc is None) or (b_auc > 0.65):
                n_skipped_hn += 1
                t2_skipped_no_overlap_pairs.append(
                    {
                        "held_lbl": held_lbl,
                        "held_hn": held_hn,
                        "has_overlap": bool(has_overlap),
                        "raw_base_z0_auc": b_auc,
                        "n_pos_raw": int(te_pos_all.size),
                        "n_hn_raw": int(te_hn_all.size),
                    }
                )
                continue

            n_matched_hn += 1
            pair_scores["baseline_z0"].append(b_auc)
            for uk in t2_univar_keys:
                if uk in feats:
                    u_auc = _safe_auc(np.nan_to_num(feats[uk][te_idx], nan=0.0), y_te)
                    if u_auc is not None:
                        t2_univar_pair_aucs[uk].append(u_auc)

            # Estimate u_ink strictly inside tr_m (ZERO global u_ink leak!)
            u_fold = _estimate_canonical_ink_dipole(d_prof[tr_m], y_point[tr_m])
            phys_tr = np.nan_to_num(
                _assemble_physics_matrix(d_prof[tr_m], {k: v[tr_m] for k, v in feats.items()}, u_fold), nan=0.0
            )
            phys_te = np.nan_to_num(
                _assemble_physics_matrix(d_prof[te_idx], {k: v[te_idx] for k, v in feats.items()}, u_fold), nan=0.0
            )
            sw_tr = _balanced_weights(y_point[tr_m], scrolls[tr_m])

            for key_name, Xtr_raw, Xte_raw, do_pca in (
                ("trivial_ct_summary", trivial_feats[tr_m], trivial_feats[te_idx], False),
                ("dinovol", dino_X[tr_m], dino_X[te_idx], True),
                ("physics", phys_tr, phys_te, False),
                ("shuffled_dinovol", dino_shuf[tr_m], dino_shuf[te_idx], True),
            ):
                Xtr, Xte = Xtr_raw, Xte_raw
                if do_pca and Xtr.shape[1] > int(pca_dim):
                    mu_p, basis = _fit_pca_basis(Xtr, max_dim=pca_dim)
                    Xtr = (Xtr - mu_p) @ basis
                    Xte = (Xte - mu_p) @ basis
                mu, sd = Xtr.mean(axis=0), Xtr.std(axis=0) + 1e-6
                w, b = fit_l2_logistic((Xtr - mu) / sd, y_point[tr_m], sample_weight=sw_tr, l2=5.0)
                auc = _safe_auc(((Xte - mu) / sd) @ w + b, y_te)
                if auc is not None:
                    pair_scores[key_name].append(auc)

            # Stacked [PCA(DinoVol) + fold-fitted Physics]
            mu_p, basis = _fit_pca_basis(dino_X[tr_m], max_dim=min(32, pca_dim))
            Xtr_s = np.hstack([(dino_X[tr_m] - mu_p) @ basis, phys_tr])
            Xte_s = np.hstack([(dino_X[te_idx] - mu_p) @ basis, phys_te])
            mu, sd = Xtr_s.mean(axis=0), Xtr_s.std(axis=0) + 1e-6
            w, b = fit_l2_logistic((Xtr_s - mu) / sd, y_point[tr_m], sample_weight=sw_tr, l2=5.0)
            auc_s = _safe_auc(((Xte_s - mu) / sd) @ w + b, y_te)
            if auc_s is not None:
                pair_scores["dinovol_plus_physics"].append(auc_s)
            t2_double_loso_pairs_checked += 1

        t2_pair_counts_by_hn[held_hn] = {"n_matched_pairs": n_matched_hn, "n_skipped_pairs": n_skipped_hn}
        for k in t2_keys:
            if pair_scores[k]:
                t2_results[k][held_hn] = round(float(np.mean(pair_scores[k])), 6)

    t2_summary: dict[str, Any] = {
        k: {
            "per_hn_scroll_auc": v,
            "macro_auc": round(float(np.mean(list(v.values()))), 6) if v else None,
        }
        for k, v in t2_results.items()
    }
    t2_summary["strict_double_loso_zero_overlap"] = True
    t2_summary["double_loso_pairs_checked"] = t2_double_loso_pairs_checked
    t2_summary["per_hn_scroll_pair_counts"] = t2_pair_counts_by_hn
    t2_summary["skipped_no_overlap_pairs"] = t2_skipped_no_overlap_pairs

    # Univariate physics feature AUCs on Task 1 (labeled ink vs blank macro) & Task 2 (matched ink vs HN)
    univar_t1: dict[str, dict[str, Any]] = {}
    for uk in t2_univar_keys:
        if uk not in feats:
            continue
        per_sc_u: dict[str, float] = {}
        for sc in t2_lbl_scrolls:
            sm = task1_mask & (scrolls == sc)
            if sm.sum() >= 4 and y_point[sm].any() and (~y_point[sm]).any():
                ua = _safe_auc(np.nan_to_num(feats[uk][sm], nan=0.0), y_point[sm])
                if ua is not None:
                    per_sc_u[sc] = ua
        univar_t1[uk] = {
            "per_scroll_auc": per_sc_u,
            "macro_auc": round(float(np.mean(list(per_sc_u.values()))), 6) if per_sc_u else None,
        }
    univar_t2 = {
        uk: round(float(np.mean(vals)), 6) if vals else None
        for uk, vals in t2_univar_pair_aucs.items()
    }

    # Sub-patch linear readout (Dh x Dw grid, 8x8 on real DinoVol v2 ps=8 on 64x64 cubes)
    # Downsample 64x64 ink mask into (Dh, Dw) sub-patch binary targets (ink_frac >= 0.25)
    lbl_idx = np.flatnonzero(task1_mask)
    subpatch_per_scroll: dict[str, float] = {}
    if lbl_idx.size >= 4:
        ph = ink_masks_hw.shape[1] // dh
        pw = ink_masks_hw.shape[2] // dw
        sp_targets = (
            ink_masks_hw[lbl_idx, : dh * ph, : dw * pw]
            .reshape(lbl_idx.size, dh, ph, dw, pw)
            .mean(axis=(2, 4))
            >= 0.25
        )
        # Flatten tokens [N_lbl * Dh * Dw, D]
        sp_X = np.transpose(grid_all[lbl_idx], (0, 2, 3, 1)).reshape(-1, grid_all.shape[1]).astype(np.float64)
        sp_y = sp_targets.reshape(-1)
        sp_sc = np.repeat(scrolls[lbl_idx], dh * dw)
        # Subsample tokens if huge to keep linear fit < 15s
        if sp_y.size > 24000:
            sel = rng.choice(sp_y.size, size=24000, replace=False)
            sp_X, sp_y, sp_sc = sp_X[sel], sp_y[sel], sp_sc[sel]
        for held in sorted(set(sp_sc.tolist())):
            te = sp_sc == held
            tr = ~te
            if not sp_y[tr].any() or sp_y[tr].all() or not sp_y[te].any() or sp_y[te].all():
                continue
            mu_p, basis = _fit_pca_basis(sp_X[tr], max_dim=min(32, pca_dim))
            Xtr = (sp_X[tr] - mu_p) @ basis
            Xte = (sp_X[te] - mu_p) @ basis
            mu, sd = Xtr.mean(axis=0), Xtr.std(axis=0) + 1e-6
            w, b = fit_l2_logistic((Xtr - mu) / sd, sp_y[tr], sample_weight=_balanced_weights(sp_y[tr], sp_sc[tr]), l2=5.0)
            auc = _safe_auc(((Xte - mu) / sd) @ w + b, sp_y[te])
            if auc is not None:
                subpatch_per_scroll[held] = auc

    dino_t2 = t2_summary["dinovol"]["macro_auc"]
    phys_t2 = t2_summary["physics"]["macro_auc"]
    stack_t2 = t2_summary["dinovol_plus_physics"]["macro_auc"]
    shuf_t2 = t2_summary["shuffled_dinovol"]["macro_auc"]
    base_z0_t2 = t2_summary["baseline_z0"]["macro_auc"]
    add_gain = round(stack_t2 - phys_t2, 6) if (stack_t2 is not None and phys_t2 is not None) else None
    net_over_shuf = round(dino_t2 - shuf_t2, 6) if (dino_t2 is not None and shuf_t2 is not None) else None
    beats_shuffled = bool(net_over_shuf is not None and net_over_shuf >= 0.05)
    unlock = bool(beats_shuffled and ((dino_t2 is not None and dino_t2 >= 0.78) or (add_gain is not None and add_gain >= 0.04)))

    return {
        "n_cubes": n,
        "token_dim": int(dino_X.shape[1]),
        "token_grid_hw": [dh, dw],
        "task1_ink_vs_same_scroll_blank": {
            "dinovol_loso": t1_dino,
            "trivial_ct_summary_baseline_loso": t1_triv,
            "within_scroll_shuffled_control_loso": t1_shuf,
        },
        "task2_z0_matched_ink_vs_hn": t2_summary,
        "univariate_physics_aucs": {
            "task1_ink_vs_same_scroll_blank": univar_t1,
            "task2_matched_ink_vs_hn_macro": univar_t2,
        },
        "subpatch_linear_readout_loso": {
            "grid_hw": [dh, dw],
            "per_scroll_auc": subpatch_per_scroll,
            "macro_auc": round(float(np.mean(list(subpatch_per_scroll.values()))), 6) if subpatch_per_scroll else None,
        },
        "gate_verdict": {
            "status": "UNLOCK" if unlock else "KILL",
            "baseline_z0_macro_auc": base_z0_t2,
            "dinovol_task2_macro_auc": dino_t2,
            "shuffled_task2_macro_auc": shuf_t2,
            "net_over_shuffled": net_over_shuf,
            "additive_gain_over_physics": add_gain,
            "rule": "UNLOCK if net_over_shuffled >= +0.05 AND (task2_auc >= 0.78 OR additive_gain_over_physics >= +0.04)",
        },
    }


# ------------------------------------------------------------------------------------------
# Exp 1C: Gradient Conflict cos(g_N, g_C) + v8in InstanceNorm Swap + 4-Way Null Fusion
# ------------------------------------------------------------------------------------------


def _group_param_name(name: str, family: str) -> str:
    low = name.lower()
    if family == "v8in":
        if low.startswith("normalization"):
            return "normalization"
        if low.startswith("decoder.logit"):
            return "head"
        if low.startswith("decoder"):
            return "last_shared"
        return "backbone"
    if any(k in low for k in ("head", "logit", "final", "out_conv", "segmentation_head")):
        return "head"
    if any(k in low for k in ("stem", "conv3d", "local3d")):
        return "stem"
    if any(k in low for k in ("decoder", "up")):
        return "last_shared"
    return "encoder"


def measure_gradient_conflict_matrix(
    model: Any,
    *,
    family: str,
    sup_batches: Sequence[dict[str, np.ndarray]],
    hn_batches: Sequence[dict[str, np.ndarray]],
    device: str,
) -> dict[str, Any]:
    """Compute exact layer-group gradient cosines ``cos(g_pos, {g_hn, g_rev, g_ring})``."""
    import torch
    import torch.nn.functional as F

    trainer = _load_trainer_module()
    model.train()
    if family == "v8in":
        trainer.freeze_batchnorm_stats(model)

    named_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    terms = ("g_pos", "g_ring", "g_hn", "g_rev")
    accum: dict[str, dict[str, Any]] = {t: {n: torch.zeros_like(p, dtype=torch.float32) for n, p in named_params} for t in terms}

    n_b = max(1, len(sup_batches))
    for sup_b, hn_b in zip(sup_batches, hn_batches, strict=True):
        x_sup = torch.from_numpy(sup_b["image"]).to(device)
        y_ink = torch.from_numpy(sup_b["ink"]).to(device)
        y_sup = torch.from_numpy(sup_b["supervision"]).to(device)
        y_ring = torch.from_numpy(sup_b["ring_neg"]).to(device)
        x_hn = torch.from_numpy(hn_b["image"]).to(device)
        m_hn = torch.from_numpy(hn_b["valid"]).to(device)

        # 1. Positive soft-interior ink loss
        model.zero_grad(set_to_none=True)
        logits = model(x_sup)[:, 0]
        pos_m = (y_ink > 0.5) & (y_sup > 0.5)
        if pos_m.any():
            loss_pos = F.binary_cross_entropy_with_logits(logits[pos_m], torch.full_like(logits[pos_m], 0.90))
        else:
            loss_pos = logits.sum() * 0.0
        loss_pos.backward()
        for n, p in named_params:
            if p.grad is not None:
                accum["g_pos"][n] += p.grad.detach().float() / float(n_b)

        # 2. Ring negative blank loss
        model.zero_grad(set_to_none=True)
        logits = model(x_sup)[:, 0]
        rm = y_ring > 0.5
        if rm.any():
            loss_ring = F.binary_cross_entropy_with_logits(logits[rm], torch.full_like(logits[rm], 0.05))
        else:
            loss_ring = logits.sum() * 0.0
        loss_ring.backward()
        for n, p in named_params:
            if p.grad is not None:
                accum["g_ring"][n] += p.grad.detach().float() / float(n_b)

        # 3. Top-5% tail hard-negative loss
        model.zero_grad(set_to_none=True)
        hn_logits = model(x_hn)[:, 0]
        vm = m_hn > 0.5
        if vm.any():
            vals = hn_logits[vm]
            k = max(1, math.ceil(0.05 * vals.numel()))
            topk = torch.topk(vals, k=k).values
            loss_hn = F.binary_cross_entropy_with_logits(topk, torch.full_like(topk, 0.05))
        else:
            loss_hn = hn_logits.sum() * 0.0
        loss_hn.backward()
        for n, p in named_params:
            if p.grad is not None:
                accum["g_hn"][n] += p.grad.detach().float() / float(n_b)

        # 4. Reversed-Z suppression loss
        model.zero_grad(set_to_none=True)
        rev_logits = model(torch.flip(x_sup, dims=[2]))[:, 0]
        loss_rev = F.binary_cross_entropy_with_logits(rev_logits, torch.full_like(rev_logits, 0.05))
        loss_rev.backward()
        for n, p in named_params:
            if p.grad is not None:
                accum["g_rev"][n] += p.grad.detach().float() / float(n_b)

    model.zero_grad(set_to_none=True)
    model.eval()

    # Aggregate global & per-layer-group cosines and norm ratios
    groups: dict[str, list[str]] = {"all": [n for n, _ in named_params]}
    for n, _ in named_params:
        groups.setdefault(_group_param_name(n, family), []).append(n)

    out: dict[str, Any] = {"family": family, "n_batches": len(sup_batches), "groups": {}}
    for gname, pnames in sorted(groups.items()):
        vecs = {
            t: torch.cat([accum[t][n].reshape(-1) for n in pnames])
            for t in terms
        }
        norms = {t: float(torch.linalg.norm(vecs[t]).item()) for t in terms}

        def _pair_cos(a: str, b: str, v_map: Mapping[str, Any], n_map: Mapping[str, float]) -> float | None:
            den = n_map[a] * n_map[b]
            if den <= 1e-12:
                return None
            return round(float(torch.dot(v_map[a], v_map[b]).item() / den), 5)

        out["groups"][gname] = {
            "norms": {t: round(v, 6) for t, v in norms.items()},
            "norm_ratio_hn_to_pos": round(norms["g_hn"] / norms["g_pos"], 4) if norms["g_pos"] > 1e-12 else None,
            "norm_ratio_rev_to_pos": round(norms["g_rev"] / norms["g_pos"], 4) if norms["g_pos"] > 1e-12 else None,
            "cos_pos_hn": _pair_cos("g_pos", "g_hn", vecs, norms),
            "cos_pos_rev": _pair_cos("g_pos", "g_rev", vecs, norms),
            "cos_pos_ring": _pair_cos("g_pos", "g_ring", vecs, norms),
            "cos_hn_rev": _pair_cos("g_hn", "g_rev", vecs, norms),
        }
    return out


def run_v8in_instancenorm_swap_audit(
    v8in_model: Any,
    *,
    labeled_vols: Sequence[Any],
    hn_windows: Sequence[Any],
    device: str,
    tiles_per_scroll: int = 16,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Compare per-tile ``InstanceNorm3d`` vs scroll-level fixed ``(mu, sigma)`` gain control on ``v8in``."""
    import torch

    use_cuda = str(device).startswith("cuda")
    v8in_model.eval()
    norm_layer = v8in_model.normalization
    gamma = float(norm_layer.weight.detach().float().item()) if norm_layer.weight is not None else 1.0
    beta = float(norm_layer.bias.detach().float().item()) if norm_layer.bias is not None else 0.0
    eps = float(getattr(norm_layer, "eps", 1e-5))

    def _prep_tile(slab_24: np.ndarray) -> np.ndarray:
        return (np.clip(slab_24.astype(np.float32), 0.0, 200.0) / 255.0).astype(np.float32)

    def _run_both_modes(tiles_np: np.ndarray, mu_sc: float, sd_sc: float) -> tuple[np.ndarray, np.ndarray]:
        x = torch.from_numpy(tiles_np[:, None]).to(device)
        amp = torch.autocast("cuda", dtype=torch.float16) if use_cuda else nullcontext()
        with torch.inference_mode(), amp:
            # 1. Default per-tile InstanceNorm3d
            out_tile = v8in_model(x).float()[:, 0].cpu().numpy()
            # 2. Scroll-level fixed (mu_sc, sd_sc) gain control + exact learned affine (gamma, beta)
            x_fixed = ((x - mu_sc) / math.sqrt(sd_sc * sd_sc + eps)) * gamma + beta
            target = (v8in_model.input_upsample_depth, v8in_model.input_upsample_hw, v8in_model.input_upsample_hw)
            if tuple(x_fixed.shape[-3:]) != target:
                x_fixed = torch.nn.functional.interpolate(x_fixed, size=target, mode="trilinear", align_corners=False)
            feats = v8in_model.backbone(x_fixed)
            pooled = [torch.max(f, dim=2)[0] for f in feats]
            out_scroll = v8in_model.decoder(pooled).float()[:, 0].cpu().numpy()
        return out_tile, out_scroll

    trainer = _load_trainer_module()

    def _select_24(slab: np.ndarray) -> np.ndarray:
        if slab.shape[0] >= 24:
            return dm.select_central_layers(slab, 24, reverse=False)
        z_rs = trainer._resample_z_catmull_rom(slab, 24)
        return np.clip(np.rint(z_rs), 0.0, 255.0).astype(np.uint8)

    per_scroll: dict[str, Any] = {}
    by_lbl: dict[str, list[Any]] = {}
    for v in labeled_vols:
        by_lbl.setdefault(v.scroll, []).append(v)
    for sc, vols in sorted(by_lbl.items()):
        tiles, inks, sups = [], [], []
        for _ in range(int(tiles_per_scroll)):
            vol = vols[int(rng.integers(0, len(vols)))]
            pool = vol.ink_coords if (rng.random() < 0.5 and vol.ink_coords.shape[0] > 0) else vol.blank_coords
            if pool.shape[0] == 0:
                continue
            r, c = pool[int(rng.integers(0, pool.shape[0]))]
            r0, c0 = max(0, int(r) - 32), max(0, int(c) - 32)
            r1, c1 = min(vol.stack.shape[1], r0 + 64), min(vol.stack.shape[2], c0 + 64)
            if (r1 - r0) == 64 and (c1 - c0) == 64:
                tiles.append(_prep_tile(_select_24(vol.stack[:, r0:r1, c0:c1])))
                inks.append(vol.ink[r0:r1, c0:c1])
                sups.append(vol.supervision[r0:r1, c0:c1])
        if not tiles:
            continue
        arr = np.stack(tiles, axis=0)
        mu_sc, sd_sc = float(arr.mean()), float(arr.std()) + 1e-6
        t_fwd, s_fwd = _run_both_modes(arr, mu_sc, sd_sc)
        t_rev, s_rev = _run_both_modes(np.ascontiguousarray(arr[:, ::-1]), mu_sc, sd_sc)
        y_arr = np.stack(inks, axis=0)
        m_arr = np.stack(sups, axis=0)
        per_scroll[f"labeled:{sc}"] = {
            "n_tiles": len(tiles),
            "tile_std_p10_p50_p90": [round(float(v), 5) for v in np.quantile(arr.std(axis=(1, 2, 3)), [0.1, 0.5, 0.9])],
            "tile_in_auc": _safe_auc(t_fwd[m_arr], y_arr[m_arr]),
            "scroll_norm_auc": _safe_auc(s_fwd[m_arr], y_arr[m_arr]),
            "tile_in_rev_rate50": round(float((t_rev >= 0.0).mean()), 6),
            "scroll_norm_rev_rate50": round(float((s_rev >= 0.0).mean()), 6),
            "tile_in_rev_std": round(float(t_rev.std()), 4),
            "scroll_norm_rev_std": round(float(s_rev.std()), 4),
        }

    by_hn: dict[str, list[Any]] = {}
    for w in hn_windows:
        by_hn.setdefault(w.scroll, []).append(w)
    for sc, wins in sorted(by_hn.items()):
        tiles = []
        for _ in range(int(tiles_per_scroll)):
            win = wins[int(rng.integers(0, len(wins)))]
            st = win.stack[::-1] if win.polarity == "rev" else win.stack
            if win.sample_coords.shape[0] > 0:
                r, c = win.sample_coords[int(rng.integers(0, win.sample_coords.shape[0]))]
            else:
                r, c = win.row + win.window_px // 2, win.col + win.window_px // 2
            r0, c0 = max(0, int(r) - 32), max(0, int(c) - 32)
            r1, c1 = min(st.shape[1], r0 + 64), min(st.shape[2], c0 + 64)
            if (r1 - r0) == 64 and (c1 - c0) == 64:
                tiles.append(_prep_tile(_select_24(st[:, r0:r1, c0:c1])))
        if not tiles:
            continue
        arr = np.stack(tiles, axis=0)
        mu_sc, sd_sc = float(arr.mean()), float(arr.std()) + 1e-6
        t_fwd, s_fwd = _run_both_modes(arr, mu_sc, sd_sc)
        per_scroll[f"train_hn:{sc}"] = {
            "n_tiles": len(tiles),
            "tile_std_p10_p50_p90": [round(float(v), 5) for v in np.quantile(arr.std(axis=(1, 2, 3)), [0.1, 0.5, 0.9])],
            "tile_in_hn_rate50": round(float((t_fwd >= 0.0).mean()), 6),
            "scroll_norm_hn_rate50": round(float((s_fwd >= 0.0).mean()), 6),
            "tile_in_hn_p99": round(float(np.percentile(t_fwd, 99)), 4),
            "scroll_norm_hn_p99": round(float(np.percentile(s_fwd, 99)), 4),
        }
    return {"gamma": round(gamma, 5), "beta": round(beta, 5), "by_scroll": per_scroll}


def benchmark_null_calibrated_fusion(
    *,
    z_a: np.ndarray,
    z_b: np.ndarray,
    z_a_rev: np.ndarray,
    z_b_rev: np.ndarray,
    y: np.ndarray,
    scrolls: np.ndarray,
    source_kind: np.ndarray,
    clip_u_max: float = 6.0,
) -> dict[str, Any]:
    """Compare raw arithmetic, geometric mean, ``median0/MAD0`` null-cal arithmetic, and clipped ``R0^-1 d``."""
    za = np.asarray(z_a, dtype=np.float64)
    zb = np.asarray(z_b, dtype=np.float64)
    zar = np.asarray(z_a_rev, dtype=np.float64)
    zbr = np.asarray(z_b_rev, dtype=np.float64)
    yb = np.asarray(y, dtype=bool)
    sc_arr = np.asarray(scrolls)
    src_arr = np.asarray(source_kind)

    pa = _sigmoid(za)
    pb = _sigmoid(zb)

    # Per-scroll null-calibrated robust z-scores using strictly reversed-Z null (zero labels!)
    ua = np.zeros_like(za)
    ub = np.zeros_like(zb)
    ua_rev = np.zeros_like(zar)
    ub_rev = np.zeros_like(zbr)
    per_scroll_null_corr: dict[str, float | None] = {}

    for sc in sorted(set(sc_arr.tolist())):
        m = sc_arr == sc
        med_a = float(np.median(zar[m]))
        mad_a = 1.4826 * float(np.median(np.abs(zar[m] - med_a))) + 1e-6
        med_b = float(np.median(zbr[m]))
        mad_b = 1.4826 * float(np.median(np.abs(zbr[m] - med_b))) + 1e-6
        ua[m] = (za[m] - med_a) / mad_a
        ub[m] = (zb[m] - med_b) / mad_b
        ua_rev[m] = (zar[m] - med_a) / mad_a
        ub_rev[m] = (zbr[m] - med_b) / mad_b
        if ua_rev[m].std() > 1e-8 and ub_rev[m].std() > 1e-8:
            per_scroll_null_corr[sc] = round(float(np.corrcoef(ua_rev[m], ub_rev[m])[0, 1]), 5)
        else:
            per_scroll_null_corr[sc] = None

    # Global null correlation rho on reversed-Z null across all scrolls
    rho_null = (
        float(np.corrcoef(ua_rev, ub_rev)[0, 1])
        if (ua_rev.std() > 1e-8 and ub_rev.std() > 1e-8)
        else 0.0
    )
    rho_clamped = max(-0.90, min(0.90, rho_null))
    R0 = np.array([[1.0, rho_clamped], [rho_clamped, 1.0]], dtype=np.float64)

    # Clipped R0^-1 d fusion (fit d strictly LOSO across labeled scrolls for out-of-fold fairness!)
    uc_a = np.clip(ua, 0.0, float(clip_u_max))
    uc_b = np.clip(ub, 0.0, float(clip_u_max))
    r0_inv_d_score = np.zeros_like(za)
    weights_by_fold: dict[str, list[float]] = {}
    for sc in sorted(set(sc_arr.tolist())):
        tr_pos = (sc_arr != sc) & yb
        if tr_pos.any():
            d_vec = np.array([max(0.1, float(uc_a[tr_pos].mean())), max(0.1, float(uc_b[tr_pos].mean()))], dtype=np.float64)
        else:
            d_vec = np.array([1.0, 1.0], dtype=np.float64)
        w = np.linalg.solve(R0, d_vec)
        w = np.maximum(w, 0.0)
        if w.sum() <= 1e-12:
            w = np.array([0.5, 0.5], dtype=np.float64)
        w = w / w.sum()
        weights_by_fold[sc] = [round(float(w[0]), 4), round(float(w[1]), 4)]
        m = sc_arr == sc
        r0_inv_d_score[m] = w[0] * uc_a[m] + w[1] * uc_b[m]

    methods = {
        "argus_v2_only": za,
        "v8in_only": zb,
        "raw_arith": 0.5 * (pa + pb),
        "geom_mean": np.sqrt(np.clip(pa * pb, 0.0, 1.0)),
        "null_cal_arith": 0.5 * (ua + ub),
        "clipped_R0_inv_d": r0_inv_d_score,
    }

    lbl_m = src_arr != "train_hn"
    hn_m = (src_arr == "labeled_ink") | (src_arr == "train_hn")
    report: dict[str, Any] = {}
    for mname, sc_vals in methods.items():
        lbl_aucs = []
        for sc in sorted(set(sc_arr[lbl_m].tolist())):
            sm = lbl_m & (sc_arr == sc)
            a = _safe_auc(sc_vals[sm], yb[sm])
            if a is not None:
                lbl_aucs.append(a)
        hn_auc = _safe_auc(sc_vals[hn_m], yb[hn_m])
        # HN FPR at 80% labeled ink recall (scale-free comparison across all fusion rules!)
        pos_v = sc_vals[yb]
        hn_v = sc_vals[src_arr == "train_hn"]
        if pos_v.size > 0 and hn_v.size > 0:
            thr80 = float(np.quantile(pos_v, 0.20))
            hn_fpr_at_rec80 = round(float((hn_v >= thr80).mean()), 6)
        else:
            hn_fpr_at_rec80 = None
        report[mname] = {
            "labeled_macro_auc": round(float(np.mean(lbl_aucs)), 6) if lbl_aucs else None,
            "ink_vs_train_hn_auc": hn_auc,
            "train_hn_fpr_at_80pct_ink_recall": hn_fpr_at_rec80,
        }

    return {
        "global_null_correlation_rho": round(rho_null, 5),
        "per_scroll_null_correlation_rho": per_scroll_null_corr,
        "r0_inv_d_loso_weights": weights_by_fold,
        "methods": report,
    }


# ------------------------------------------------------------------------------------------
# Orchestration & Markdown Summary
# ------------------------------------------------------------------------------------------


def _format_summary_md(receipt: Mapping[str, Any]) -> str:
    lines = [
        f"# Rung #1 Unified LOSO Diagnostic Summary (`{receipt['run_id']}`)",
        "",
        f"- **Generated UTC:** `{receipt['created_utc']}`",
        f"- **Git Commit:** `{receipt['git_commit']}`",
        f"- **Device:** `{receipt['environment']['device']}` (`{receipt['environment'].get('gpu_name') or 'CPU'}`)",
        "- **Holdout Lock:** `PHerc1447` / `PHerc0841` / `PHerc0846A,B` / `10` val HNs = **0 reads**",
        "",
    ]
    exp1a = receipt.get("exp1a_physics_loso")
    if exp1a:
        pt = exp1a.get("point_level_loso", {}).get("summary", {})
        cc = exp1a.get("component_level_loso", {}).get("summary", {})
        lines.extend(
            [
                "## Exp 1A — 9-Scroll LOSO Physics Veto Audit",
                f"- **Point-Level (`z_0`-matched):** Monotone Veto recall>=95% `{pt.get('monotone_labeled_recall_ge95_folds')}`, HN FPR drop>=40% `{pt.get('monotone_hn_fpr_drop_ge40_folds')}`, mean HN ΔAUC=`{pt.get('monotone_mean_hn_delta_auc')}` | Tanh mean HN ΔAUC=`{pt.get('tanh_mean_hn_delta_auc')}` | Shuffled Control ΔAUC=`{pt.get('shuffled_control_mean_hn_delta_auc')}`",
                f"- **Component-Level (`z_0 >= 0`):** Monotone Veto recall>=95% `{cc.get('monotone_labeled_recall_ge95_folds')}`, HN FPR drop>=40% `{cc.get('monotone_hn_fpr_drop_ge40_folds')}`, mean HN ΔAUC=`{cc.get('monotone_mean_hn_delta_auc')}` | Tanh mean HN ΔAUC=`{cc.get('tanh_mean_hn_delta_auc')}`",
                "",
            ]
        )
    exp1b = receipt.get("exp1b_dinovol_loso")
    if exp1b:
        gv = exp1b.get("gate_verdict", {})
        t1 = exp1b.get("task1_ink_vs_same_scroll_blank", {})
        t2 = exp1b.get("task2_z0_matched_ink_vs_hn", {})
        sp = exp1b.get("subpatch_linear_readout_loso", {})
        lines.extend(
            [
                "## Exp 1B — Frozen DinoVol v2 (`352500` MIT) Double-LOSO Probe",
                f"- **Verdict:** **`{gv.get('status')}`** (`base_z0={gv.get('baseline_z0_macro_auc')}`, `task2_auc={gv.get('dinovol_task2_macro_auc')}`, `net_over_shuffled={gv.get('net_over_shuffled')}`, `additive_gain_over_physics={gv.get('additive_gain_over_physics')}`)",
                f"- **Task 1 (Ink vs Blank):** DinoVol=`{t1.get('dinovol_loso', {}).get('macro_auc')}` vs Trivial CT=`{t1.get('trivial_ct_summary_baseline_loso', {}).get('macro_auc')}` vs Shuffled=`{t1.get('within_scroll_shuffled_control_loso', {}).get('macro_auc')}`",
                f"- **Task 2 (`z_0`-matched Double-LOSO Ink vs HN):** Base-z0=`{t2.get('baseline_z0', {}).get('macro_auc')}` | TrivialCT=`{t2.get('trivial_ct_summary', {}).get('macro_auc')}` | DinoVol=`{t2.get('dinovol', {}).get('macro_auc')}` | Physics=`{t2.get('physics', {}).get('macro_auc')}` | Stacked=`{t2.get('dinovol_plus_physics', {}).get('macro_auc')}` | Shuffled=`{t2.get('shuffled_dinovol', {}).get('macro_auc')}`",
                f"- **Sub-Patch Linear Readout (`{sp.get('grid_hw')}`):** Macro LOSO AUC=`{sp.get('macro_auc')}`",
                "",
            ]
        )
    exp1c = receipt.get("exp1c_grad_and_fusion")
    if exp1c:
        fus = exp1c.get("null_calibrated_fusion", {})
        lines.extend(
            [
                "## Exp 1C — Gradient Conflict, `v8in` InstanceNorm Swap & 4-Way Fusion",
                f"- **Cross-Family Reversed-Z Null Correlation `rho`:** `{fus.get('global_null_correlation_rho')}`",
                "| Method | Labeled Macro AUC | Ink vs Train-HN AUC | Train-HN FPR @ 80% Ink Recall |",
                "|---|---:|---:|---:|",
            ]
        )
        for mname, row in (fus.get("methods") or {}).items():
            lines.append(
                f"| `{mname}` | {row.get('labeled_macro_auc')} | {row.get('ink_vs_train_hn_auc')} | {row.get('train_hn_fpr_at_80pct_ink_recall')} |"
            )
        lines.append("")
    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Rung #1 Unified Zero-Download Cross-Scroll Diagnostic Suite")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--run-id", default=None)
    p.add_argument("--cache-dir", type=Path, default=None)
    p.add_argument("--data-root", type=Path, default=None)
    p.add_argument("--train-manifest", type=Path, default=None)
    p.add_argument("--pooled-donor-manifest", type=Path, default=None)
    p.add_argument("--hard-neg-manifest", type=Path, default=None)
    p.add_argument("--hard-neg-meshes-dir", type=Path, default=None)
    p.add_argument("--hard-neg-meshes-tar", type=Path, default=None)
    p.add_argument("--hard-neg-stacks-dir", type=Path, default=None)
    p.add_argument("--protected-meshes-dir", type=Path, action="append", default=[])
    p.add_argument("--min-hardneg-distance-mm", type=float, default=3.0)
    p.add_argument("--blind-key", type=Path, action="append", default=[])
    p.add_argument("--blind-verdict", type=Path, action="append", default=[])
    p.add_argument("--hard-neg-val-meshes", default=",".join(sorted(LOCKED_VAL_HN_MESHES)))
    p.add_argument("--exclude-patch", action="append", default=[])
    p.add_argument("--exclude-hardneg-scrolls", default="")
    p.add_argument("--incumbent-checkpoint", default="argus_v3_ik_clean")
    p.add_argument("--v8in-checkpoint", default=None, help="Optional fine-tuned or stock v8in checkpoint for Exp 1C")
    p.add_argument("--dinovol-backbone", default=m3.DINOVOL_V2_PS8_PARIS4_SPEC)
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--eval-batch-size", type=int, default=16)
    p.add_argument("--v8in-batch-size", type=int, default=32)
    p.add_argument("--points-per-segment", type=int, default=3000)
    p.add_argument("--fusion-points-per-segment", type=int, default=200)
    p.add_argument("--dinovol-cubes-per-scroll", type=int, default=1200)
    p.add_argument("--z-shift-crops-per-scroll", type=int, default=12)
    p.add_argument("--grad-batches", type=int, default=8)
    p.add_argument(
        "--max-labeled-segments-per-scroll",
        type=int,
        default=0,
        help="Optional cap on labeled segments loaded per scroll (0 = all; e.g. 3 cuts --skip-exp1a scoring ~2x while covering all 5 scrolls)",
    )
    p.add_argument("--skip-exp1a", action="store_true")
    p.add_argument("--skip-exp1b", action="store_true")
    p.add_argument("--skip-exp1c", action="store_true")
    p.add_argument("--allow-download", action="store_true")
    p.add_argument("--synthetic-smoke", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def _score_volume_logits(
    det: sb.Detector,
    stack_zyx: np.ndarray,
    valid_hw: np.ndarray,
    eval_hw: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    pf, _cf = det.predict(stack_zyx, valid_hw, reverse=False, eval_hw=eval_hw, tta=1)
    pr, _cr = det.predict(stack_zyx, valid_hw, reverse=True, eval_hw=eval_hw, tta=1)
    return _prob_to_logit(pf), _prob_to_logit(pr)


def score_v8in_at_coords(
    v8in_model: Any,
    stack_zyx: np.ndarray,
    coords_rc: np.ndarray,
    *,
    device: str,
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Score centered ``64x64x24`` crops at ``coords_rc`` with ``v8in`` (handles ``21z->24z`` cleanly!).

    Avoids multi-hour dense ``stride=21`` full-canvas scans and handles 21-slice pooled
    donors via center-preserving Catmull-Rom ``21 -> 24`` Z resampling with exact
    ``[0, 200] / 255.0`` preprocessing. Returns ``(z_fwd [N], z_rev [N])`` center logits.
    """
    import torch

    trainer = _load_trainer_module()
    use_cuda = str(device).startswith("cuda")
    v8in_model.eval()
    st = np.asarray(stack_zyx, dtype=np.uint8)
    z_depth, h, w = st.shape
    coords = np.asarray(coords_rc, dtype=np.int64)
    n = int(coords.shape[0])
    if n == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)

    crops = np.empty((n, 24, 64, 64), dtype=np.float32)
    for i in range(n):
        r, c = int(coords[i, 0]), int(coords[i, 1])
        r0, r1 = r - 32, r + 32
        c0, c1 = c - 32, c + 32
        if r0 >= 0 and r1 <= h and c0 >= 0 and c1 <= w:
            sub = st[:, r0:r1, c0:c1]
        else:
            sub = np.pad(
                st[:, max(0, r0) : min(h, r1), max(0, c0) : min(w, c1)],
                ((0, 0), (max(0, -r0), max(0, r1 - h)), (max(0, -c0), max(0, c1 - w))),
                mode="reflect",
            )
        if z_depth >= 24:
            sub24 = dm.select_central_layers(sub, 24, reverse=False).astype(np.float32)
        else:
            sub24 = np.clip(np.rint(trainer._resample_z_catmull_rom(sub, 24)), 0.0, 255.0).astype(np.float32)
        crops[i] = np.clip(sub24, 0.0, 200.0) / 255.0

    z_fwd = np.zeros(n, dtype=np.float32)
    z_rev = np.zeros(n, dtype=np.float32)
    amp = torch.autocast("cuda", dtype=torch.float16) if use_cuda else nullcontext()
    with torch.inference_mode():
        for s0 in range(0, n, max(1, int(batch_size))):
            s1 = min(n, s0 + max(1, int(batch_size)))
            xf = torch.from_numpy(crops[s0:s1, None]).to(device, non_blocking=use_cuda)
            xr = torch.flip(xf, dims=[2])
            with amp:
                lf = v8in_model(xf).float()[:, 0, 31:34, 31:34].mean(dim=(1, 2))
                lr = v8in_model(xr).float()[:, 0, 31:34, 31:34].mean(dim=(1, 2))
            z_fwd[s0:s1] = lf.cpu().numpy()
            z_rev[s0:s1] = lr.cpu().numpy()
    return z_fwd, z_rev


def run_diagnostics(args: argparse.Namespace) -> dict[str, Any]:
    """Execute Rung #1 Unified Diagnostics (Exp 1A, 1B, 1C) with strict holdout locks."""
    import torch

    trainer = _load_trainer_module()
    started_utc = datetime.now(UTC).isoformat()
    wall_start = time.perf_counter()

    try:
        disk = storage.check_disk_guards(storage.load_storage_config())
        if not disk["ok"]:
            raise RuntimeError(f"Disk guard tripped: {disk}")
    except FileNotFoundError:
        pass

    # Enforce checkpoint & DinoVol firewalls upfront before loading any file
    if args.incumbent_checkpoint != "mock_unet":
        validate_rung1_checkpoint_firewall(str(args.incumbent_checkpoint))
    if args.v8in_checkpoint and args.v8in_checkpoint != "mock_v8in":
        validate_rung1_checkpoint_firewall(str(args.v8in_checkpoint))
    if not args.skip_exp1b and args.dinovol_backbone != "mock":
        validate_rung1_checkpoint_firewall(str(args.dinovol_backbone))

    use_cuda = (args.device == "cuda") or (args.device == "auto" and torch.cuda.is_available())
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested (--device cuda) but torch.cuda.is_available() is False")
    device_str = "cuda" if use_cuda else "cpu"
    device = torch.device(device_str)

    random.seed(int(args.seed))
    np.random.seed(int(args.seed))
    torch.manual_seed(int(args.seed))
    rng = np.random.default_rng(int(args.seed))

    run_id = args.run_id or f"rung1-diagnostics-{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
    run_dir = (Path(args.out_dir).resolve() / run_id).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir).resolve() if args.cache_dir else (Path(args.out_dir).resolve() / "train_cache_v2")
    cache_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load 5-scroll open labeled cohort + 24 train HNs ONLY (hard lock on 0846B & 10 val HNs!)
    if args.synthetic_smoke:
        tr_lbl, va_lbl, tr_hn, _va_hn = trainer.build_synthetic_smoke_data(seed=int(args.seed), hw=128)
        labeled_vols = [*tr_lbl, *va_lbl]
        hn_windows = list(tr_hn)
        for v in labeled_vols:
            validate_rung1_input_firewall(scroll=v.scroll, role="labeled", extra_texts=[v.seg_id])
        for w in hn_windows:
            validate_rung1_input_firewall(scroll=w.scroll, mesh=w.mesh, split=w.split, role="hard_neg_train", extra_texts=[w.source_id])
        max_per_sc = int(getattr(args, "max_labeled_segments_per_scroll", 0) or 0)
        if max_per_sc > 0:
            by_sc_v: dict[str, list[Any]] = {}
            for v in labeled_vols:
                by_sc_v.setdefault(v.scroll, []).append(v)
            labeled_vols = [
                v
                for sc_k in sorted(by_sc_v)
                for v in sorted(by_sc_v[sc_k], key=lambda item: item.seg_id)[:max_per_sc]
            ]
    else:
        hard_neg_meshes_dir = args.hard_neg_meshes_dir
        if args.hard_neg_meshes_tar is not None:
            tar_p = Path(args.hard_neg_meshes_tar).resolve()
            extract_dir = cache_dir / "hardneg_meshes_tar"
            extract_dir.mkdir(parents=True, exist_ok=True)
            with tarfile.open(tar_p, "r:*") as tf:
                tf.extractall(extract_dir, filter="data")
            hard_neg_meshes_dir = extract_dir

        labeled_specs = (
            json.loads(Path(args.train_manifest).read_text(encoding="utf-8"))
            if args.train_manifest is not None
            else list(trainer.DEFAULT_OPEN_LABELED_SEGMENTS)
        )
        if args.pooled_donor_manifest is not None:
            labeled_specs.extend(trainer.load_pooled_donor_manifest(Path(args.pooled_donor_manifest)))

        # Validate firewall on ALL candidate specs first, then apply optional deterministic per-scroll cap
        for spec in labeled_specs:
            validate_rung1_input_firewall(
                scroll=str(spec.get("scroll", "")),
                role="labeled",
                extra_texts=[str(spec.get("id", "")), str(spec.get("surface_volume_uri", ""))],
            )
        max_per_sc = int(getattr(args, "max_labeled_segments_per_scroll", 0) or 0)
        if max_per_sc > 0:
            by_sc_specs: dict[str, list[dict[str, Any]]] = {}
            for spec in labeled_specs:
                by_sc_specs.setdefault(str(spec.get("scroll", "")), []).append(spec)
            filtered_specs: list[dict[str, Any]] = []
            for sc_key in sorted(by_sc_specs):
                sc_list = sorted(by_sc_specs[sc_key], key=lambda s: str(s.get("id", "")))
                filtered_specs.extend(sc_list[:max_per_sc])
            labeled_specs = filtered_specs

        labeled_vols = []
        for spec in labeled_specs:
            sp = str(spec.get("split", "train")).strip().lower()
            t_v, v_v = trainer._load_or_cache_labeled_segment(
                spec,
                cache_dir=cache_dir,
                role_train=(sp != "val"),
                role_val=(sp == "val"),
            )
            if t_v is not None:
                labeled_vols.append(t_v)
            elif v_v is not None:
                labeled_vols.append(v_v)

        excluded_hn_scrolls = frozenset(s.strip() for s in str(args.exclude_hardneg_scrolls).split(",") if s.strip())
        excluded_patches = tuple(p.strip() for p in (args.exclude_patch or []) if str(p).strip())
        explicit_val_meshes = frozenset(
            {*LOCKED_VAL_HN_MESHES, *(m.strip() for m in str(args.hard_neg_val_meshes or "").split(",") if m.strip())}
        )
        if args.blind_key or args.blind_verdict:
            if len(args.blind_key) != len(args.blind_verdict):
                raise Rung1GuardError("--blind-key and --blind-verdict must be paired")

            def _res(p: Path) -> Path:
                if p.is_file():
                    return p
                if hard_neg_meshes_dir is not None and (Path(hard_neg_meshes_dir) / p).is_file():
                    return Path(hard_neg_meshes_dir) / p
                return p

            hn_specs, _audit = trainer.load_multi_pack_blind_hard_negatives(
                [(_res(k), _res(v)) for k, v in zip(args.blind_key, args.blind_verdict, strict=True)],
                val_meshes=explicit_val_meshes,
                excluded_scrolls=excluded_hn_scrolls,
                excluded_patches=excluded_patches,
            )
        else:
            hn_specs = (
                json.loads(Path(args.hard_neg_manifest).read_text(encoding="utf-8"))
                if args.hard_neg_manifest is not None
                else list(trainer.DEFAULT_WAVE1_HARD_NEGATIVES)
            )

        # Keep STRICTLY train-split HNs and enforce hard firewall on every single entry
        train_hn_specs = [s for s in hn_specs if str(s.get("split", "train")).lower() == "train"]
        for s in train_hn_specs:
            validate_rung1_input_firewall(
                scroll=str(s.get("scroll", "")),
                mesh=str(s.get("mesh", "")),
                split=str(s.get("split", "train")),
                role="hard_neg_train",
                extra_texts=[str(s.get("source_id", ""))],
            )
        if args.protected_meshes_dir:
            trainer.enforce_hardneg_3d_exclusion(
                train_hn_specs,
                [Path(p) for p in args.protected_meshes_dir],
                min_distance_mm=float(args.min_hardneg_distance_mm),
                hard_neg_meshes_dir=hard_neg_meshes_dir,
                data_root=args.data_root,
            )
        tr_hn, _va_hn = trainer.load_hard_negative_windows(
            train_hn_specs,
            data_root=args.data_root,
            cache_dir=cache_dir,
            hard_neg_stacks_dir=args.hard_neg_stacks_dir,
            hard_neg_meshes_dir=hard_neg_meshes_dir,
            excluded_scrolls=excluded_hn_scrolls,
            excluded_patches=excluded_patches,
        )
        hn_windows = list(tr_hn)

    # 2. Load incumbent model (argus_v2_step800 or tiny mock for offline synthetic smoke)
    if args.synthetic_smoke and args.incumbent_checkpoint in {"argus_v3_ik_clean", "mock_unet"}:
        f3d_cfg = m3.Full3DResUNetConfig.from_dict({"input_depth": 17, "widths": (8, 16), "blocks_per_stage": (1, 1)})
        inc_model = m3.build_full3d_gn_resunet(f3d_cfg).to(device).eval()
        inc_reader = {"model": inc_model, "family": m3.MODEL_TYPE_FULL3D_GN_RESUNET, "patch": 64, "depth": 17}
    else:
        inc_reader = trainer.load_init_checkpoint(
            str(args.incumbent_checkpoint),
            data_root=args.data_root,
            download_dir=cache_dir / "checkpoints",
            allow_download=bool(args.allow_download),
            device=device_str,
            allow_v8in=False,
        )
        inc_model = inc_reader["model"]
    inc_det = trainer._make_detector_from_reader(
        "incumbent", inc_reader, device=device_str, batch_size=int(args.eval_batch_size)
    )

    # Optional v8in model for Exp 1C (InstanceNorm swap + fast coordinate-crop 4-way fusion + grad conflict)
    v8_reader: dict[str, Any] | None = None
    if args.v8in_checkpoint:
        if args.synthetic_smoke and args.v8in_checkpoint == "mock_v8in":
            v8_m = dm._build_v8in_module().float().eval().to(device)
            v8_m.input_upsample_depth = 4
            v8_reader = {"model": v8_m, "family": "v8in", "patch": 64, "depth": 24, "stride": 64}
        else:
            v8_reader = trainer.load_init_checkpoint(
                str(args.v8in_checkpoint),
                data_root=args.data_root,
                download_dir=cache_dir / "checkpoints",
                allow_download=bool(args.allow_download),
                device=device_str,
                allow_v8in=True,
                trainable_v8in=False,
            )

    # 3. Score all 5 labeled scrolls & 24 train HNs with incumbent (shared by Exp 1A, 1B, 1C)
    print(
        f"[rung1] step 3/7 scoring {len(labeled_vols)} labeled segs + {len(hn_windows)} train HN windows "
        f"(skip_exp1a={args.skip_exp1a}, skip_exp1b={args.skip_exp1b}, skip_exp1c={args.skip_exp1c}) ...",
        flush=True,
    )
    scored_labeled: list[dict[str, Any]] = []
    scored_hn: list[dict[str, Any]] = []
    polarity_audit: list[dict[str, Any]] = []

    for idx_l, vol in enumerate(labeled_vols, 1):
        wanted = sb.grow(vol.supervision, 8)
        z0, zr = _score_volume_logits(inc_det, vol.stack, vol.valid, eval_hw=wanted)
        pol = audit_segment_polarity(
            vol.seg_id, vol.scroll, vol.stack, z0, zr, vol.valid, ink_hw=vol.ink, sup_hw=vol.supervision, source_polarity="fwd"
        )
        polarity_audit.append(pol)
        scored_labeled.append({"vol": vol, "z0": z0, "zrev": zr})
        if idx_l == len(labeled_vols) or idx_l % 5 == 0:
            print(
                f"[rung1] step 3/7 labeled {idx_l}/{len(labeled_vols)} ({vol.scroll}/{vol.seg_id}) wall={time.perf_counter() - wall_start:.1f}s",
                flush=True,
            )

    for idx_h, win in enumerate(hn_windows, 1):
        st = np.ascontiguousarray(win.stack[::-1]) if win.polarity == "rev" else win.stack
        r0, c0 = int(win.row), int(win.col)
        r1, c1 = min(st.shape[1], r0 + int(win.window_px)), min(st.shape[2], c0 + int(win.window_px))
        ev_mask = np.zeros(win.valid.shape, dtype=bool)
        ev_mask[r0:r1, c0:c1] = True
        z0, zr = _score_volume_logits(inc_det, st, win.valid, eval_hw=ev_mask)
        pol = audit_segment_polarity(
            win.source_id, win.scroll, st, z0, zr, win.valid & ev_mask, source_polarity=win.polarity
        )
        polarity_audit.append(pol)
        scored_hn.append({"win": win, "stack": st, "ev_mask": ev_mask, "z0": z0, "zrev": zr})
        if idx_h == len(hn_windows) or idx_h % 8 == 0:
            print(
                f"[rung1] step 3/7 train_hn {idx_h}/{len(hn_windows)} ({win.scroll}) wall={time.perf_counter() - wall_start:.1f}s",
                flush=True,
            )

    # 4. Collect spaced z0-matched sample pool shared across Exp 1A, 1B, 1C
    print(f"[rung1] step 4/7 sampling points/cubes/fusion wall={time.perf_counter() - wall_start:.1f}s ...", flush=True)
    pt_d_prof: list[np.ndarray] = []
    pt_feats: dict[str, list[np.ndarray]] = {k: [] for k in ("delta_z_vx", "c_gap_mean", "c_gap_min", "c_gap_tail_8_10", "roughness_z", "verso_bleed", "c2", "c4", "z0", "zrev", "pol_margin")}
    pt_y: list[np.ndarray] = []
    pt_scroll: list[np.ndarray] = []
    pt_src: list[np.ndarray] = []
    fus_z_a: list[np.ndarray] = []
    fus_z_a_rev: list[np.ndarray] = []
    fus_z_b: list[np.ndarray] = []
    fus_z_b_rev: list[np.ndarray] = []
    fus_y: list[np.ndarray] = []
    fus_scroll: list[np.ndarray] = []
    fus_src: list[np.ndarray] = []
    pt_cubes: list[Any] = []

    cc_d_prof: list[np.ndarray] = []
    cc_feats: dict[str, list[np.ndarray]] = {k: [] for k in pt_feats}
    cc_y: list[np.ndarray] = []
    cc_scroll: list[np.ndarray] = []
    cc_src: list[np.ndarray] = []

    pts_per_seg = max(32, int(args.points_per_segment))
    fus_pts_per_seg = max(8, int(args.fusion_points_per_segment))
    min_sp = 8 if args.synthetic_smoke else 16
    need_cubes = not args.skip_exp1b
    need_exp1a = not args.skip_exp1a

    # Balance DinoVol cube budget evenly across every labeled & train-HN scroll
    lbl_seg_counts: dict[str, int] = {}
    for item in scored_labeled:
        sc = item["vol"].scroll
        lbl_seg_counts[sc] = lbl_seg_counts.get(sc, 0) + 1
    hn_win_counts: dict[str, int] = {}
    for item in scored_hn:
        sc = item["win"].scroll
        hn_win_counts[sc] = hn_win_counts.get(sc, 0) + 1

    def _crop_cube_64(st: np.ndarray, ink_hw: np.ndarray | None, r: int, c: int) -> tuple[np.ndarray, np.ndarray]:
        z_idx = fi.select_layer_indices(st.shape[0], 17, offset=0, direction="forward")
        sub = st[z_idx]
        h, w = sub.shape[1], sub.shape[2]
        r0, r1 = r - 32, r + 32
        c0, c1 = c - 32, c + 32
        if r0 >= 0 and r1 <= h and c0 >= 0 and c1 <= w:
            cube = sub[:, r0:r1, c0:c1]
            im = ink_hw[r0:r1, c0:c1] if ink_hw is not None else np.zeros((64, 64), dtype=bool)
        else:
            pad_t = ((0, 0), (max(0, -r0), max(0, r1 - h)), (max(0, -c0), max(0, c1 - w)))
            cube = np.pad(sub[:, max(0, r0) : min(h, r1), max(0, c0) : min(w, c1)], pad_t, mode="reflect")
            if ink_hw is not None:
                im = np.pad(
                    ink_hw[max(0, r0) : min(h, r1), max(0, c0) : min(w, c1)],
                    ((max(0, -r0), max(0, r1 - h)), (max(0, -c0), max(0, c1 - w))),
                    mode="constant",
                )
            else:
                im = np.zeros((64, 64), dtype=bool)
        return vr.normalize_robust(cube.astype(np.float32)), np.asarray(im, dtype=bool)

    for item in scored_labeled:
        vol = item["vol"]
        z0, zr = item["z0"], item["zrev"]
        pos_mask = vol.valid & vol.supervision & vol.ink & (z0 >= -1.0)
        if int(pos_mask.sum()) < 16:
            pos_mask = vol.valid & vol.supervision & vol.ink
        blk_mask = vol.valid & vol.supervision & (~vol.ink)
        c_pos = _spaced_sample_coords(pos_mask, pts_per_seg // 2, min_stride=min_sp, rng=rng)
        c_blk_raw = _spaced_sample_coords(blk_mask, pts_per_seg, min_stride=min_sp, rng=rng)
        if c_pos.shape[0] > 0 and c_blk_raw.shape[0] > 0:
            keep_b = _match_z0_histogram(z0[c_pos[:, 0], c_pos[:, 1]], z0[c_blk_raw[:, 0], c_blk_raw[:, 1]], rng=rng)
            c_blk = c_blk_raw[keep_b]
        else:
            c_blk = c_blk_raw
        coords = np.vstack([c_pos, c_blk]) if (c_pos.size and c_blk.size) else (c_pos if c_pos.size else c_blk)
        if coords.shape[0] > 0:
            y_c = np.concatenate([np.ones(c_pos.shape[0], dtype=bool), np.zeros(c_blk.shape[0], dtype=bool)])
            src_c = np.concatenate(
                [np.full(c_pos.shape[0], "labeled_ink", dtype=object), np.full(c_blk.shape[0], "labeled_blank", dtype=object)]
            )
            seg_cube_budget = max(8, math.ceil(int(args.dinovol_cubes_per_scroll) / max(1, lbl_seg_counts[vol.scroll])))
            if need_exp1a:
                f = extract_physics_features_at_coords(vol.stack, z0, zr, vol.valid, coords)
                pt_d_prof.append(f["d_prof"])
                for k, lst in pt_feats.items():
                    lst.append(f[k])
                pt_y.append(y_c)
                pt_scroll.append(np.full(coords.shape[0], vol.scroll, dtype=object))
                pt_src.append(src_c)
                if need_cubes:
                    take_i = rng.choice(coords.shape[0], size=min(coords.shape[0], seg_cube_budget), replace=False)
                    chunk_idx = len(pt_y) - 1
                    for ii in take_i:
                        cu, im = _crop_cube_64(vol.stack, vol.ink, int(coords[ii, 0]), int(coords[ii, 1]))
                        pt_cubes.append((cu, im, int(ii), chunk_idx))
            elif need_cubes:
                # Fast --skip-exp1a path: compute local-crop physics strictly on sampled DinoVol cube coords only!
                take_i = rng.choice(coords.shape[0], size=min(coords.shape[0], seg_cube_budget), replace=False)
                f = extract_physics_features_at_coords(vol.stack, z0, zr, vol.valid, coords[take_i])
                pt_d_prof.append(f["d_prof"])
                for k, lst in pt_feats.items():
                    lst.append(f[k])
                pt_y.append(y_c[take_i])
                pt_scroll.append(np.full(take_i.size, vol.scroll, dtype=object))
                pt_src.append(src_c[take_i])
                chunk_idx = len(pt_y) - 1
                for local_k, ii in enumerate(take_i):
                    cu, im = _crop_cube_64(vol.stack, vol.ink, int(coords[ii, 0]), int(coords[ii, 1]))
                    pt_cubes.append((cu, im, int(local_k), chunk_idx))

            if v8_reader is not None and not args.skip_exp1c:
                fi_idx = rng.choice(coords.shape[0], size=min(coords.shape[0], fus_pts_per_seg), replace=False)
                fi_coords = coords[fi_idx]
                v8_f, v8_r = score_v8in_at_coords(
                    v8_reader["model"], vol.stack, fi_coords, device=device_str, batch_size=int(args.v8in_batch_size)
                )
                fus_z_a.append(z0[fi_coords[:, 0], fi_coords[:, 1]].astype(np.float32))
                fus_z_a_rev.append(zr[fi_coords[:, 0], fi_coords[:, 1]].astype(np.float32))
                fus_z_b.append(v8_f)
                fus_z_b_rev.append(v8_r)
                fus_y.append(y_c[fi_idx])
                fus_scroll.append(np.full(fi_idx.size, vol.scroll, dtype=object))
                fus_src.append(src_c[fi_idx])

        if need_exp1a:
            # Connected-component features (strictly needed for Exp 1A)
            cc = extract_fired_components_features(
                vol.stack, z0, zr, vol.valid, scroll=vol.scroll, ink_hw=vol.ink, sup_hw=vol.supervision, is_hn=False, min_area_px=8 if args.synthetic_smoke else 16
            )
            if cc["count"] > 0:
                cc_d_prof.append(cc["feats"]["d_prof"])
                for k, lst in cc_feats.items():
                    lst.append(cc["feats"][k])
                cc_y.append(cc["y"])
                cc_scroll.append(cc["scroll"])
                cc_src.append(cc["source_kind"])

    for item in scored_hn:
        win = item["win"]
        st, ev_m, z0, zr = item["stack"], item["ev_mask"], item["z0"], item["zrev"]
        valid_ev = win.valid & ev_m
        hn_m = valid_ev & (z0 >= -1.0)
        if int(hn_m.sum()) < 16 and int(valid_ev.sum()) >= 16:
            # Guardrail (#190): sample top-10% highest-z0 hard-negative pixels instead of uniform unfired background!
            thr90 = float(np.quantile(z0[valid_ev], 0.90))
            hn_m = valid_ev & (z0 >= thr90)
        if int(hn_m.sum()) < 16:
            hn_m = valid_ev
        coords = _spaced_sample_coords(hn_m, pts_per_seg // 2, min_stride=min_sp, rng=rng)
        if coords.shape[0] > 0:
            y_h = np.zeros(coords.shape[0], dtype=bool)
            src_h = np.full(coords.shape[0], "train_hn", dtype=object)
            hn_cube_budget = max(8, math.ceil(int(args.dinovol_cubes_per_scroll) / max(1, hn_win_counts[win.scroll])))
            if need_exp1a:
                f = extract_physics_features_at_coords(st, z0, zr, win.valid, coords)
                pt_d_prof.append(f["d_prof"])
                for k, lst in pt_feats.items():
                    lst.append(f[k])
                pt_y.append(y_h)
                pt_scroll.append(np.full(coords.shape[0], win.scroll, dtype=object))
                pt_src.append(src_h)
                if need_cubes:
                    take_i = rng.choice(coords.shape[0], size=min(coords.shape[0], hn_cube_budget), replace=False)
                    chunk_idx = len(pt_y) - 1
                    for ii in take_i:
                        cu, im = _crop_cube_64(st, None, int(coords[ii, 0]), int(coords[ii, 1]))
                        pt_cubes.append((cu, im, int(ii), chunk_idx))
            elif need_cubes:
                take_i = rng.choice(coords.shape[0], size=min(coords.shape[0], hn_cube_budget), replace=False)
                f = extract_physics_features_at_coords(st, z0, zr, win.valid, coords[take_i])
                pt_d_prof.append(f["d_prof"])
                for k, lst in pt_feats.items():
                    lst.append(f[k])
                pt_y.append(y_h[take_i])
                pt_scroll.append(np.full(take_i.size, win.scroll, dtype=object))
                pt_src.append(src_h[take_i])
                chunk_idx = len(pt_y) - 1
                for local_k, ii in enumerate(take_i):
                    cu, im = _crop_cube_64(st, None, int(coords[ii, 0]), int(coords[ii, 1]))
                    pt_cubes.append((cu, im, int(local_k), chunk_idx))

            if v8_reader is not None and not args.skip_exp1c:
                fi_idx = rng.choice(coords.shape[0], size=min(coords.shape[0], max(4, fus_pts_per_seg // 2)), replace=False)
                fi_coords = coords[fi_idx]
                v8_f, v8_r = score_v8in_at_coords(
                    v8_reader["model"], st, fi_coords, device=device_str, batch_size=int(args.v8in_batch_size)
                )
                fus_z_a.append(z0[fi_coords[:, 0], fi_coords[:, 1]].astype(np.float32))
                fus_z_a_rev.append(zr[fi_coords[:, 0], fi_coords[:, 1]].astype(np.float32))
                fus_z_b.append(v8_f)
                fus_z_b_rev.append(v8_r)
                fus_y.append(y_h[fi_idx])
                fus_scroll.append(np.full(fi_idx.size, win.scroll, dtype=object))
                fus_src.append(src_h[fi_idx])

        if need_exp1a:
            cc = extract_fired_components_features(
                st, z0, zr, win.valid & ev_m, scroll=win.scroll, is_hn=True, min_area_px=8 if args.synthetic_smoke else 16
            )
            if cc["count"] > 0:
                cc_d_prof.append(cc["feats"]["d_prof"])
                for k, lst in cc_feats.items():
                    lst.append(cc["feats"][k])
                cc_y.append(cc["y"])
                cc_scroll.append(cc["scroll"])
                cc_src.append(cc["source_kind"])

    # Concatenate flat point arrays (safe when both --skip-exp1a and --skip-exp1b are passed)
    if pt_d_prof:
        d_prof_all = np.vstack(pt_d_prof)
        feats_all = {k: np.concatenate(v) for k, v in pt_feats.items()}
        y_all = np.concatenate(pt_y)
        sc_all = np.concatenate(pt_scroll)
        src_all = np.concatenate(pt_src)
        offsets = np.cumsum([0] + [int(a.size) for a in pt_y[:-1]])
    else:
        d_prof_all = np.zeros((0, 9), dtype=np.float32)
        feats_all = {k: np.zeros(0, dtype=np.float32) for k in pt_feats}
        y_all = np.zeros(0, dtype=bool)
        sc_all = np.zeros(0, dtype=object)
        src_all = np.zeros(0, dtype=object)
        offsets = np.zeros(0, dtype=np.int64)
    print(
        f"[rung1] step 4/7 done: pts={y_all.size}, cubes={len(pt_cubes)}, fus_pts={sum(int(a.size) for a in fus_y)} "
        f"wall={time.perf_counter() - wall_start:.1f}s",
        flush=True,
    )

    # 5. Exp 1A — 9-Scroll LOSO Physics Veto (Point + Component + Extended Tail + Z-Shift Sweep)
    exp1a_report: dict[str, Any] | None = None
    if not args.skip_exp1a:
        print(f"[rung1] step 5/7 running Exp 1A wall={time.perf_counter() - wall_start:.1f}s ...", flush=True)
        pt_loso = evaluate_loso_physics_table(
            d_prof=d_prof_all,
            feats=feats_all,
            z0=feats_all["z0"],
            y=y_all,
            scrolls=sc_all,
            source_kind=src_all,
            rng=rng,
            level_name="point_z0_matched",
        )
        if cc_d_prof:
            cc_loso = evaluate_loso_physics_table(
                d_prof=np.vstack(cc_d_prof),
                feats={k: np.concatenate(v) for k, v in cc_feats.items()},
                z0=np.concatenate(cc_feats["z0"]),
                y=np.concatenate(cc_y),
                scrolls=np.concatenate(cc_scroll),
                source_kind=np.concatenate(cc_src),
                rng=rng,
                level_name="connected_component_fired",
            )
        else:
            cc_loso = {"level": "connected_component_fired", "count": 0, "summary": {}}

        # Extended +8..+10 air-gap tail check strictly on 25z/28z/31z scrolls
        tail_ok = np.isfinite(feats_all["c_gap_tail_8_10"]) & ((src_all == "labeled_ink") | (src_all == "train_hn"))
        tail_audit = {
            "n_valid_points": int(tail_ok.sum()),
            "ink_vs_hn_auc_universal_3_8": _safe_auc(-feats_all["c_gap_mean"][tail_ok], y_all[tail_ok]),
            "ink_vs_hn_auc_tail_8_10": _safe_auc(-feats_all["c_gap_tail_8_10"][tail_ok], y_all[tail_ok]),
        }

        z_sweep = run_z_shift_sweep(
            inc_model,
            labeled_vols=labeled_vols,
            hn_windows=hn_windows,
            device=device_str,
            patch_size=64 if args.synthetic_smoke else 128,
            crops_per_scroll=max(2, int(args.z_shift_crops_per_scroll)),
            rng=rng,
        )
        exp1a_report = {
            "n_points_total": int(y_all.size),
            "counts_by_source": {k: int((src_all == k).sum()) for k in ("labeled_ink", "labeled_blank", "train_hn")},
            "polarity_and_z_depth_audit": polarity_audit,
            "extended_gap_tail_8_10_audit": tail_audit,
            "point_level_loso": pt_loso,
            "component_level_loso": cc_loso,
            "z_shift_sweep": z_sweep,
        }
        (run_dir / "exp1a_physics_loso.json").write_text(json.dumps(exp1a_report, indent=2), encoding="utf-8")
        print(f"[rung1] step 5/7 Exp 1A written wall={time.perf_counter() - wall_start:.1f}s", flush=True)

    # 6. Exp 1B — Frozen DinoVol v2 (352500 MIT) LOSO Probe
    exp1b_report: dict[str, Any] | None = None
    if not args.skip_exp1b and pt_cubes:
        print(f"[rung1] step 6/7 running Exp 1B on {len(pt_cubes)} cubes wall={time.perf_counter() - wall_start:.1f}s ...", flush=True)
        if args.synthetic_smoke and args.dinovol_backbone == "mock":
            dino_cfg = m3.DinoVolBackboneConfig.tiny_mock(embed_dim=24, depth=2, num_heads=2, patch_size=(8, 8, 8))
            vit = m3.build_dinovol_3d_vit(dino_cfg).to(device).eval()
            dino_audit = {"backbone": "mock", "firewall_checked": True}
        else:
            d_path, d_sha, d_meta = m3.resolve_dinovol_backbone_path(
                str(args.dinovol_backbone),
                cache_dir=cache_dir / "checkpoints",
                allow_download=bool(args.allow_download),
            )
            if d_path is None or d_sha is None:
                raise Rung1GuardError(f"Failed to resolve DinoVol backbone {args.dinovol_backbone!r}")
            arch_overrides = (
                dict(d_meta["arch"])
                if isinstance(d_meta, Mapping) and isinstance(d_meta.get("arch"), Mapping)
                else {}
            )
            dino_cfg = m3.DinoVolBackboneConfig.from_dict(
                {
                    **arch_overrides,
                    "backbone_spec": str(args.dinovol_backbone),
                    "backbone_sha256": d_sha,
                    "freeze_backbone": True,
                    "lora_rank": 0,
                }
            )
            vit = m3.build_dinovol_3d_vit(dino_cfg)
            load_info = m3.load_dinovol_pretrained_weights(vit, d_path, expected_sha256=d_sha)
            vit = vit.to(device).eval()
            dino_audit = {**(d_meta or {}), **load_info, "path": str(d_path), "sha256": d_sha}

        cube_arr = np.stack([c[0] for c in pt_cubes], axis=0)
        ink_arr = np.stack([c[1] for c in pt_cubes], axis=0)
        flat_idx = np.array([int(offsets[c[3]] + c[2]) for c in pt_cubes], dtype=np.int64)
        exp1b_report = run_exp1b_dinovol_loso(
            vit_model=vit,
            cubes_zyx=cube_arr,
            ink_masks_hw=ink_arr,
            d_prof=d_prof_all[flat_idx],
            feats={k: v[flat_idx] for k, v in feats_all.items()},
            z0=feats_all["z0"][flat_idx],
            y_point=y_all[flat_idx],
            scrolls=sc_all[flat_idx],
            source_kind=src_all[flat_idx],
            device=device_str,
            batch_size=8 if args.synthetic_smoke else 64,
            pca_dim=16 if args.synthetic_smoke else 64,
            rng=rng,
        )
        exp1b_report["backbone_audit"] = dino_audit
        (run_dir / "exp1b_dinovol_loso.json").write_text(json.dumps(exp1b_report, indent=2), encoding="utf-8")
        print(
            f"[rung1] step 6/7 Exp 1B written verdict={exp1b_report['gate_verdict']['status']} "
            f"wall={time.perf_counter() - wall_start:.1f}s",
            flush=True,
        )

    # 7. Exp 1C — Gradient Conflict + v8in InstanceNorm Swap + 4-Way Null-Calibrated Fusion
    exp1c_report: dict[str, Any] | None = None
    if not args.skip_exp1c:
        print(f"[rung1] step 7/7 running Exp 1C wall={time.perf_counter() - wall_start:.1f}s ...", flush=True)
        n_gb = max(2, int(args.grad_batches))
        aug_inc = trainer.AugConfig(
            patch_size=64 if args.synthetic_smoke else int(inc_reader["patch"]),
            input_depth=int(inc_reader["depth"]),
            scale_prob=0.0,
            affine_prob=0.0,
            d4_prob=0.0,
            z_jitter=0,
            z_snap_prob=0.0,
            photometric_prob=0.0,
            norm_mode="robust_mad",
        )
        sup_b_inc = [
            trainer.sample_labeled_batch(labeled_vols, 2, aug_cfg=aug_inc, rng=rng, compute_ring_masks=True)
            for _ in range(n_gb)
        ]
        hn_b_inc = [
            trainer.sample_hardneg_batch(hn_windows, 2, aug_cfg=aug_inc, rng=rng)
            for _ in range(n_gb)
        ]
        grad_inc = measure_gradient_conflict_matrix(
            inc_model, family=str(inc_reader.get("family", "unet")), sup_batches=sup_b_inc, hn_batches=hn_b_inc, device=device_str
        )

        grad_v8 = None
        in_swap = None
        fusion_rep = None
        if v8_reader is not None:
            aug_v8 = trainer.AugConfig(
                patch_size=64,
                input_depth=24,
                scale_prob=0.0,
                affine_prob=0.0,
                d4_prob=0.0,
                z_jitter=0,
                z_snap_prob=0.0,
                photometric_prob=0.0,
                norm_mode="v8in_clip200",
            )
            sup_b_v8 = [
                trainer.sample_labeled_batch(labeled_vols, 1 if args.synthetic_smoke else 2, aug_cfg=aug_v8, rng=rng, compute_ring_masks=True)
                for _ in range(n_gb)
            ]
            hn_b_v8 = [
                trainer.sample_hardneg_batch(hn_windows, 1 if args.synthetic_smoke else 2, aug_cfg=aug_v8, rng=rng)
                for _ in range(n_gb)
            ]
            v8_m_grad = v8_reader["model"]
            v8_m_grad.requires_grad_(True)
            grad_v8 = measure_gradient_conflict_matrix(
                v8_m_grad, family="v8in", sup_batches=sup_b_v8, hn_batches=hn_b_v8, device=device_str
            )
            v8_m_grad.requires_grad_(False).eval()

            in_swap = run_v8in_instancenorm_swap_audit(
                v8_m_grad,
                labeled_vols=labeled_vols,
                hn_windows=hn_windows,
                device=device_str,
                tiles_per_scroll=4 if args.synthetic_smoke else 24,
                rng=rng,
            )
            if fus_z_b:
                fusion_rep = benchmark_null_calibrated_fusion(
                    z_a=np.concatenate(fus_z_a),
                    z_b=np.concatenate(fus_z_b),
                    z_a_rev=np.concatenate(fus_z_a_rev),
                    z_b_rev=np.concatenate(fus_z_b_rev),
                    y=np.concatenate(fus_y),
                    scrolls=np.concatenate(fus_scroll),
                    source_kind=np.concatenate(fus_src),
                )

        exp1c_report = {
            "gradient_conflict_incumbent": grad_inc,
            "gradient_conflict_v8in": grad_v8,
            "v8in_instancenorm_swap": in_swap,
            "null_calibrated_fusion": fusion_rep,
        }
        (run_dir / "exp1c_grad_and_fusion.json").write_text(json.dumps(exp1c_report, indent=2), encoding="utf-8")
        print(f"[rung1] step 7/7 Exp 1C written wall={time.perf_counter() - wall_start:.1f}s", flush=True)

    # 8. Master receipt, Markdown summary & SHA256SUMS.json
    finished_utc = datetime.now(UTC).isoformat()
    receipt: dict[str, Any] = {
        "schema": "vesuvius_rung1_diagnostics_v1",
        "run_id": run_id,
        "started_utc": started_utc,
        "created_utc": finished_utc,
        "wall_seconds": round(time.perf_counter() - wall_start, 2),
        "git_commit": _git_head(),
        "environment": {
            "device": device_str,
            "gpu_name": torch.cuda.get_device_name(0) if use_cuda else None,
            "torch_version": torch.__version__,
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
        },
        "holdout_locks": {
            "locked_confirmation_scrolls": sorted(LOCKED_CONFIRMATION_SCROLLS),
            "locked_val_hn_meshes": sorted(LOCKED_VAL_HN_MESHES),
            "pherc1447_touched": False,
            "pherc0841_touched": False,
            "pherc0846b_touched": False,
            "val_hn_touched": False,
            "labeled_scrolls_audited": sorted({v.scroll for v in labeled_vols}),
            "train_hn_scrolls_audited": sorted({w.scroll for w in hn_windows}),
            "train_hn_window_count": len(hn_windows),
        },
        "exp1a_physics_loso": exp1a_report,
        "exp1b_dinovol_loso": exp1b_report,
        "exp1c_grad_and_fusion": exp1c_report,
    }
    receipt_p = run_dir / "rung1_receipt.json"
    summary_p = run_dir / "RUNG1_SUMMARY.md"
    receipt_p.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    summary_p.write_text(_format_summary_md(receipt), encoding="utf-8")

    sums = {
        p.name: _sha256_file(p)
        for p in sorted(run_dir.iterdir())
        if p.is_file() and p.name != "SHA256SUMS.json"
    }
    (run_dir / "SHA256SUMS.json").write_text(json.dumps(sums, indent=2), encoding="utf-8")
    print(f"[rung1 done] run_id={run_id} wall={receipt['wall_seconds']}s out={run_dir}", flush=True)
    return receipt


def main(argv: list[str] | None = None) -> int:
    run_diagnostics(parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
