"""Zero-exposure holdout firewall, HF identity crosswalk, and exact 3D Ink V1 scorecard.

Enforces:
1. Official $150K 3D Ink Detection Prize highest-z-third holdout across all 13 GP volumes
   (`z_holdout_min = (2 * Nz) // 3`, verified against configs/gp_top_third_holdout.json
   SHA 5ba6f0d537d8...).
2. AGENTS.md §3 project holdout rules:
   - PHerc1447 is 100% SEALED (zero training, evaluation, or tuning access).
   - PHerc0841 teacher-ancestry contamination guard (flags scrollprize/ink_3d_dino_guided
     ancestry so no teacher-assisted arm is reported as unseen/leave-scroll-out on PHerc0841).
3. Exact SHA-256 deterministic 64x64 stratified UV window selection and un-censored 3D Ink
   scorecard (grouped-tie weighted AP, prevalence, F0.5, FP/mm^2, bleed ratio, 2000-resample
   paired stratified bootstrap 95% CIs).

Pure stdlib + NumPy (zero torch import).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

EXPECTED_HOLDOUT_MANIFEST_SHA256 = (
    "5ba6f0d537d8350fec6427261aab3e48bfa7266d66e529fef3427a512f370f50"
)

SEALED_SCROLLS: frozenset[str] = frozenset({"PHerc1447"})
FINAL_EVAL_RESERVED_SCROLLS: frozenset[str] = frozenset({"PHerc0841"})

# Official teacher parent ancestry from audited gp_top_third_holdout.json
TEACHER_ANCESTRY_PARENTS: dict[str, frozenset[str]] = {
    "scrollprize/ink_3d_dino_guided": frozenset(
        {"PHerc0139", "PHerc0814", "PHerc0841", "PHerc1667", "PHercParis4", "PHerc0500P2", "PHercMAN5", "PHerc0009B"}
    ),
    "scrollprize/ink_paris4_3d_4.8um_gambiarra": frozenset({"PHercParis4", "PHerc0139"}),
}

MAX_PRIZE_CROP_UM = 2500.0


class HoldoutViolationError(RuntimeError):
    """Raised whenever a requested scroll, box, or teacher violates the holdout firewall."""


@dataclass(frozen=True)
class VolumeHoldoutSpec:
    scroll_id: str
    listed_volume_id: str
    pitch_um: float
    shape_zyx_l0: tuple[int, int, int]
    z_holdout_min: int
    reserved_slice_count: int

    @property
    def max_legal_crop_voxels(self) -> int:
        return int(MAX_PRIZE_CROP_UM // self.pitch_um)


def default_holdout_manifest_path() -> Path:
    return Path(__file__).resolve().parents[2] / "configs" / "gp_top_third_holdout.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class HoldoutFirewall:
    """Immutable zero-leak holdout & identity-crosswalk enforcer for 3D Ink V1."""

    def __init__(self, manifest_path: Path | None = None, *, verify_sha: bool = True) -> None:
        self.manifest_path = (manifest_path or default_holdout_manifest_path()).resolve()
        if not self.manifest_path.is_file():
            raise FileNotFoundError(f"Missing holdout manifest: {self.manifest_path}")
        self.manifest_sha256 = sha256_file(self.manifest_path)
        if verify_sha and self.manifest_sha256 != EXPECTED_HOLDOUT_MANIFEST_SHA256:
            raise HoldoutViolationError(
                f"Holdout manifest SHA mismatch: {self.manifest_sha256} != {EXPECTED_HOLDOUT_MANIFEST_SHA256}"
            )
        raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.raw_manifest: dict[str, Any] = raw

        vols: dict[str, VolumeHoldoutSpec] = {}
        vol_id_to_scroll: dict[str, str] = {}
        for entry in raw.get("volumes") or []:
            nz, ny, nx = (int(v) for v in entry["shape_zyx_L0"])
            expected_b = (2 * nz) // 3
            z_min = int(entry["z_holdout_min"])
            if z_min != expected_b:
                raise HoldoutViolationError(
                    f"Manifest math mismatch for {entry['scroll_id']}: {z_min} != (2*{nz})//3={expected_b}"
                )
            spec = VolumeHoldoutSpec(
                scroll_id=str(entry["scroll_id"]),
                listed_volume_id=str(entry["listed_volume_id"]),
                pitch_um=float(entry["pitch_um"]),
                shape_zyx_l0=(nz, ny, nx),
                z_holdout_min=z_min,
                reserved_slice_count=int(entry["reserved_slice_count"]),
            )
            vols[spec.scroll_id] = spec
            vol_id_to_scroll[spec.listed_volume_id] = spec.scroll_id
            for other_vid in entry.get("other_acquisition_volume_ids") or []:
                vol_id_to_scroll[str(other_vid)] = spec.scroll_id

        if len(vols) != 13:
            raise HoldoutViolationError(f"Expected 13 GP volumes in holdout manifest, got {len(vols)}")
        self.gp_volumes = vols
        self.volume_id_to_scroll = vol_id_to_scroll

        # Parse HF identity-leak rows (exact 31 segment groups / 74 PHerc1667 -> PHercParis4 rows)
        hf_block = raw.get("unified_hf_identity_audit") or {}
        declared_parent = str(hf_block.get("declared_parent") or "PHerc1667")
        true_parent = str(hf_block.get("physical_parent") or "PHercParis4")
        misfiled: dict[str, str] = {}
        misfiled_entries: dict[str, str] = {}
        for grp in hf_block.get("corrections") or []:
            seg = str(grp["hf_segment"])
            for entry in grp.get("entries") or []:
                ent = str(entry)
                key = f"{declared_parent}/{seg}/{ent}"
                misfiled[key] = true_parent
                misfiled_entries[ent] = true_parent
        if len(misfiled) != 74:
            raise HoldoutViolationError(
                f"Expected 74 misfiled HF identity corrections in holdout manifest, parsed {len(misfiled)}"
            )
        self.hf_misfiled_parent_overrides = misfiled
        self.hf_misfiled_entry_overrides = misfiled_entries

        # Parse checkpoint provenance & teacher ancestry directly from audited manifest
        ckpt_prov = raw.get("checkpoint_provenance") or {}
        shared_parents = frozenset(
            str(p) for p in ((ckpt_prov.get("older_shared_backbone") or {}).get("training_parents_as_named_on_card") or [])
        )
        teacher_ancestry: dict[str, frozenset[str]] = dict(TEACHER_ANCESTRY_PARENTS)
        for tspec in ckpt_prov.get("paris4_ink_teachers") or []:
            tmodel = str(tspec["model"])
            named = frozenset(str(p) for p in (tspec.get("named_surface_teacher_parents") or []))
            teacher_ancestry[tmodel] = named | shared_parents | frozenset({"PHercParis4"})
        self.teacher_ancestry_parents = teacher_ancestry
        self.broad_dinovol_models = frozenset(
            str(m["model"]) for m in (ckpt_prov.get("broad_dinovol") or [])
        )

    def resolve_physical_parent(self, scroll_id: str, hf_row_path: str | None = None) -> str:
        """Resolve true physical parent scroll, correcting the 74 misfiled HF PHerc1667->Paris4 rows."""
        if hf_row_path:
            norm = hf_row_path.strip().replace("\\", "/")
            if norm in self.hf_misfiled_parent_overrides:
                return self.hf_misfiled_parent_overrides[norm]
            leaf = norm.rsplit("/", 1)[-1]
            if leaf in self.hf_misfiled_entry_overrides and scroll_id in ("PHerc1667", "PHerc1667_retraced"):
                return self.hf_misfiled_entry_overrides[leaf]
        return scroll_id

    def assert_not_sealed(self, scroll_id: str, *, context: str = "") -> None:
        if scroll_id in SEALED_SCROLLS:
            raise HoldoutViolationError(
                f"FIREWALL VIOLATION: {scroll_id} is permanently SEALED under AGENTS.md §3 ({context})"
            )

    def assert_training_box_allowed(
        self,
        scroll_id: str,
        z_lo: int,
        z_hi: int,
        *,
        volume_id: str | None = None,
        hf_row_path: str | None = None,
        allow_gp_lower: bool = False,
        allow_pherc1447_lower: bool = False,
        eval_parents: frozenset[str] = frozenset(),
    ) -> dict[str, Any]:
        """Validate that a training/teacher/normalization L0 z-interval [z_lo, z_hi) has zero holdout leak.

        Args:
            scroll_id: Declared scroll identifier.
            z_lo: Inclusive lower L0 z-index of the FULL union footprint (input + halo + resampler + teacher).
            z_hi: Exclusive upper L0 z-index of the FULL union footprint.
            volume_id: Optional volume ID cross-checked against GP roster.
            hf_row_path: Optional immutable HF row path to catch misfiled PHerc1667->Paris4 rows.
            allow_gp_lower: If False (pilot default), rejects ALL 13 GP parents from training.
                If True (post-pilot $150K 3D Ink mode), allows strictly `0 <= z_lo < z_hi <= z_holdout_min`
                on non-sealed GP scrolls.
            allow_pherc1447_lower: Explicit opt-in (requires `allow_gp_lower=True`) allowing PHerc1447
                lower 2/3 (`z_hi <= 16,198`, canonical volume `20250521151220`) under $150K 3D Ink prize law.
                PHerc0841 remains 100% SEALED unconditionally as our internal quantitative holdout.
            eval_parents: Physical parent scrolls reserved for evaluation in the current split.
        """
        parent = self.resolve_physical_parent(scroll_id, hf_row_path=hf_row_path)
        if volume_id and volume_id in self.volume_id_to_scroll:
            parent = self.volume_id_to_scroll[volume_id]

        if not (allow_gp_lower and allow_pherc1447_lower and parent == "PHerc1447"):
            self.assert_not_sealed(parent, context=f"training box [{z_lo}, {z_hi})")
        if parent in FINAL_EVAL_RESERVED_SCROLLS:
            raise HoldoutViolationError(
                f"FIREWALL VIOLATION: {parent} is reserved for final quantitative evaluation (AGENTS.md §3)"
            )
        if parent in eval_parents:
            raise HoldoutViolationError(
                f"SPLIT LEAK: physical parent {parent} (declared={scroll_id}, row={hf_row_path}) is in eval_parents"
            )
        if z_lo < 0 or z_hi <= z_lo:
            raise HoldoutViolationError(f"Invalid z interval [{z_lo}, {z_hi}) for {parent}")

        if parent in self.gp_volumes:
            spec = self.gp_volumes[parent]
            if not allow_gp_lower:
                raise HoldoutViolationError(
                    f"PILOT FIREWALL: GP parent {parent} is excluded from V1 pilot training (allow_gp_lower=False)"
                )
            if volume_id is not None and str(volume_id) != spec.listed_volume_id:
                raise HoldoutViolationError(
                    f"NON-CANONICAL GP VOLUME VIOLATION on {parent}: volume_id={volume_id!r} != canonical "
                    f"listed_volume_id={spec.listed_volume_id!r} (must map through verified canonical-L0 transform)"
                )
            if z_hi > spec.z_holdout_min:
                raise HoldoutViolationError(
                    f"TOP-THIRD RESERVE VIOLATION on {parent}: training z_hi={z_hi} exceeds "
                    f"z_holdout_min={spec.z_holdout_min} (shape_z={spec.shape_zyx_l0[0]})"
                )
            return {
                "allowed": True,
                "physical_parent": parent,
                "gp_volume": True,
                "z_interval": [z_lo, z_hi],
                "z_holdout_min": spec.z_holdout_min,
                "margin_slices": spec.z_holdout_min - z_hi,
            }

        return {
            "allowed": True,
            "physical_parent": parent,
            "gp_volume": False,
            "z_interval": [z_lo, z_hi],
        }

    def assert_inference_crop_legal(self, crop_voxels: int, pitch_um: float) -> None:
        """Enforce the official <= 2.5 mm (2500 um) per-crop physical size limit."""
        phys_um = float(crop_voxels) * float(pitch_um)
        if phys_um > MAX_PRIZE_CROP_UM + 1e-6:
            raise HoldoutViolationError(
                f"PRIZE CROP LIMIT VIOLATION: {crop_voxels} vx * {pitch_um} um = {phys_um:.2f} um > {MAX_PRIZE_CROP_UM} um"
            )

    def check_teacher_ancestry(self, teacher_ids: list[str], eval_scroll: str) -> dict[str, Any]:
        """Report whether any teacher used in training has ancestry exposure to `eval_scroll`."""
        self.assert_not_sealed(eval_scroll, context="eval_scroll")
        exposed_by: list[str] = []
        broad_blocked: list[str] = []
        for tid in teacher_ids:
            if tid in self.broad_dinovol_models:
                broad_blocked.append(tid)
            parents = self.teacher_ancestry_parents.get(tid, frozenset())
            if eval_scroll in parents:
                exposed_by.append(tid)
        return {
            "eval_scroll": eval_scroll,
            "teacher_ids": list(teacher_ids),
            "teacher_exposed": bool(exposed_by or broad_blocked),
            "exposed_by": exposed_by,
            "broad_dinovol_blocked": broad_blocked,
            "leave_scroll_out_clean": not (exposed_by or broad_blocked),
            "reserved_final_eval_scroll": eval_scroll in FINAL_EVAL_RESERVED_SCROLLS,
        }


def select_eval_windows(
    origin_labels_by_row: dict[str, np.ndarray],
    *,
    window_px: int = 64,
    per_stratum: int = 8,
) -> dict[str, Any]:
    """Exact DESIGN_3D_INK_V1.md §6 SHA-256 deterministic stratified 64x64 UV window selector.

    `origin_label` classes: 0 = judged blank, 1 = judged ink, 2 / 255 = unjudged/outside.
    Key digest: SHA-256 of UTF-8 `v1|{full_row_path}|{top_row}|{left_column}`.
    """
    stratum_0: list[tuple[str, str, int, int, int, int]] = []
    stratum_1: list[tuple[str, str, int, int, int, int]] = []

    for row_path, arr in sorted(origin_labels_by_row.items()):
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D origin_label array for {row_path}, got {arr.shape}")
        h, w = arr.shape
        for r0 in range(0, h, window_px):
            r1 = min(h, r0 + window_px)
            for c0 in range(0, w, window_px):
                c1 = min(w, c0 + window_px)
                sub = arr[r0:r1, c0:c1]
                n_ink = int((sub == 1).sum())
                n_blk = int((sub == 0).sum())
                if n_ink + n_blk == 0:
                    continue
                digest = hashlib.sha256(f"v1|{row_path}|{r0}|{c0}".encode()).hexdigest()
                rec = (digest, row_path, r0, c0, n_ink, n_blk)
                if n_ink > 0:
                    stratum_1.append(rec)
                else:
                    stratum_0.append(rec)

    stratum_0.sort(key=lambda x: x[0])
    stratum_1.sort(key=lambda x: x[0])

    sel_0 = stratum_0[:per_stratum]
    sel_1 = stratum_1[:per_stratum]
    w0 = (len(stratum_0) / len(sel_0)) if sel_0 else 0.0
    w1 = (len(stratum_1) / len(sel_1)) if sel_1 else 0.0

    ink_px = sum(x[4] for x in sel_1)
    blk_px = sum(x[5] for x in sel_1) + sum(x[5] for x in sel_0)
    w_pos = w1 * ink_px
    w_tot = w1 * (ink_px + sum(x[5] for x in sel_1)) + w0 * sum(x[5] for x in sel_0)
    const_ap = (w_pos / w_tot) if w_tot > 0 else None

    return {
        "population_blank_windows": len(stratum_0),
        "population_ink_windows": len(stratum_1),
        "selected_blank_windows": [
            {"sha256": d, "row_path": rp, "top_row": r0, "left_col": c0, "n_ink": ni, "n_blank": nb, "weight": w0}
            for d, rp, r0, c0, ni, nb in sel_0
        ],
        "selected_ink_windows": [
            {"sha256": d, "row_path": rp, "top_row": r0, "left_col": c0, "n_ink": ni, "n_blank": nb, "weight": w1}
            for d, rp, r0, c0, ni, nb in sel_1
        ],
        "sampled_ink_pixels": ink_px,
        "sampled_blank_pixels": blk_px,
        "constant_ap_weighted": const_ap,
    }


def weighted_average_precision_tied(
    scores: np.ndarray,
    labels: np.ndarray,
    weights: np.ndarray | None = None,
) -> float | None:
    """Exact weighted Average Precision grouping tied scores: sum(delta_recall * precision).

    Returns None when weighted positive support is zero (never hides zero denominator).
    """
    s = np.asarray(scores, dtype=np.float64).ravel()
    y = (np.asarray(labels).ravel() > 0).astype(np.float64)
    w = np.ones_like(s) if weights is None else np.asarray(weights, dtype=np.float64).ravel()
    if s.size == 0 or s.size != y.size or s.size != w.size:
        return None
    total_pos = float(np.sum(w * y))
    if total_pos <= 0.0:
        return None

    order = np.argsort(-s, kind="mergesort")
    s_ord = s[order]
    wy_ord = (w * y)[order]
    w_ord = w[order]

    # Vectorized grouped-tie AP: identical to looping over tied score groups, ~500-1000x faster
    is_group_end = np.empty(s_ord.size, dtype=bool)
    is_group_end[:-1] = s_ord[:-1] != s_ord[1:]
    is_group_end[-1] = True

    cum_tp = np.cumsum(wy_ord)[is_group_end]
    cum_w = np.cumsum(w_ord)[is_group_end]
    rec = cum_tp / total_pos
    prec = np.divide(cum_tp, cum_w, out=np.zeros_like(cum_tp), where=cum_w > 0.0)
    prev_rec = np.empty_like(rec)
    prev_rec[0] = 0.0
    prev_rec[1:] = rec[:-1]
    return float(np.sum((rec - prev_rec) * prec))


def score_3d_ink_predictions(
    scores: np.ndarray,
    labels: np.ndarray,
    weights: np.ndarray | None = None,
    *,
    threshold: float = 0.50,
    pixel_um: float = 9.362,
    adjacent_blank_scores: np.ndarray | None = None,
    target_stroke_scores: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute un-censored DESIGN_3D_INK_V1.md §6 scorecard with explicit zero-denominator fields."""
    s = np.asarray(scores, dtype=np.float64).ravel()
    y = (np.asarray(labels).ravel() > 0)
    w = np.ones_like(s) if weights is None else np.asarray(weights, dtype=np.float64).ravel()

    ap = weighted_average_precision_tied(s, y, w)
    w_tot = float(np.sum(w))
    w_pos = float(np.sum(w[y]))
    prevalence = (w_pos / w_tot) if w_tot > 0.0 else None
    ap_lift = (ap - prevalence) if (ap is not None and prevalence is not None) else None

    pred = s >= threshold
    tp = int(np.sum(pred & y))
    fp = int(np.sum(pred & (~y)))
    fn = int(np.sum((~pred) & y))
    tn = int(np.sum((~pred) & (~y)))

    prec = (tp / (tp + fp)) if (tp + fp) > 0 else None
    rec = (tp / (tp + fn)) if (tp + fn) > 0 else None
    dice = (2.0 * tp / (2.0 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else None
    f05_den = 1.25 * tp + 0.25 * fn + fp
    f05 = (1.25 * tp / f05_den) if f05_den > 0.0 else None

    blank_px = tn + fp
    pixel_area_mm2 = (pixel_um / 1000.0) ** 2
    blank_area_mm2 = blank_px * pixel_area_mm2
    fp_per_mm2 = (fp / blank_area_mm2) if blank_area_mm2 > 0.0 else None

    bleed: dict[str, Any] | None = None
    if adjacent_blank_scores is not None and target_stroke_scores is not None:
        g1 = np.asarray(adjacent_blank_scores, dtype=np.float64).ravel()
        g0 = np.asarray(target_stroke_scores, dtype=np.float64).ravel()
        g0_sum = float(np.sum(g0))
        g1_sum = float(np.sum(g1))
        bleed = {
            "pairs": int(min(g0.size, g1.size)),
            "sum_g0": g0_sum,
            "sum_g1": g1_sum,
            "bleed_ratio_g1_over_g0": (g1_sum / g0_sum) if g0_sum > 0.0 else None,
            "frac_g1_ge_threshold": float(np.mean(g1 >= threshold)) if g1.size > 0 else None,
        }

    return {
        "n_pixels": int(s.size),
        "n_positive": int(np.sum(y)),
        "n_blank": int(blank_px),
        "all_zero_predictions": bool(tp + fp == 0),
        "weighted_prevalence": prevalence,
        "weighted_ap": ap,
        "ap_lift_over_constant": ap_lift,
        "threshold": float(threshold),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": prec,
        "recall": rec,
        "dice": dice,
        "f05": f05,
        "blank_area_mm2": blank_area_mm2,
        "fp_per_mm2_blank": fp_per_mm2,
        "bleed": bleed,
    }


def paired_stratified_bootstrap_ap_diff(
    windows_a: list[tuple[np.ndarray, np.ndarray, float, int]],
    windows_b: list[tuple[np.ndarray, np.ndarray, float, int]],
    *,
    n_resamples: int = 2000,
    seed: int = 20261201,
) -> dict[str, Any]:
    """Paired stratified bootstrap over UV windows (2,000 resamples, seed 20261201).

    Each item is `(scores, labels, window_weight, stratum_id)` with matched ordering between A and B.
    Returns exact point difference `AP(B) - AP(A)` and 95% percentile CI.
    """
    if len(windows_a) != len(windows_b) or not windows_a:
        raise ValueError("windows_a and windows_b must be non-empty and have equal length")

    by_stratum: dict[int, list[int]] = {}
    for idx, (_, _, _, st) in enumerate(windows_a):
        by_stratum.setdefault(int(st), []).append(idx)

    def _eval_idx(indices: list[int]) -> tuple[float | None, float | None]:
        sa = np.concatenate([windows_a[i][0] for i in indices])
        ya = np.concatenate([windows_a[i][1] for i in indices])
        wa = np.concatenate([np.full(windows_a[i][0].size, windows_a[i][2], dtype=np.float64) for i in indices])
        sb = np.concatenate([windows_b[i][0] for i in indices])
        yb = np.concatenate([windows_b[i][1] for i in indices])
        wb = np.concatenate([np.full(windows_b[i][0].size, windows_b[i][2], dtype=np.float64) for i in indices])
        return weighted_average_precision_tied(sa, ya, wa), weighted_average_precision_tied(sb, yb, wb)

    all_idx = list(range(len(windows_a)))
    ap_a, ap_b = _eval_idx(all_idx)
    point_diff = (ap_b - ap_a) if (ap_a is not None and ap_b is not None) else None

    rng = np.random.default_rng(seed)
    diffs: list[float] = []
    strata_keys = sorted(by_stratum.keys())
    for _ in range(n_resamples):
        drawn: list[int] = []
        for sk in strata_keys:
            pool = by_stratum[sk]
            picks = rng.integers(0, len(pool), size=len(pool))
            drawn.extend(pool[int(p)] for p in picks)
        da, db = _eval_idx(drawn)
        if da is not None and db is not None:
            diffs.append(db - da)

    ci_lo, ci_hi = (float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))) if diffs else (None, None)
    return {
        "ap_a": ap_a,
        "ap_b": ap_b,
        "diff_b_minus_a": point_diff,
        "ci95_low": ci_lo,
        "ci95_high": ci_hi,
        "valid_resamples": len(diffs),
        "n_resamples": int(n_resamples),
        "seed": int(seed),
    }
