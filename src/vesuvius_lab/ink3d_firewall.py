"""Zero-exposure holdout firewall, HF identity crosswalk, and exact 3D Ink V1 scorecard.

Enforces:
1. Official $150K 3D Ink Detection Prize highest-z-third holdout across all 13 GP volumes
   (`z_holdout_min = (2 * Nz) // 3`, verified against configs/gp_top_third_holdout.json
   SHA 5ba6f0d537d8...).
2. AGENTS.md §3 project holdout rules:
   - PHerc0841 is 100% SEALED internal holdout (reserved for ONE locked final quantitative evaluation).
   - PHerc1447 lower-2/3 (< 16,198 - 32 in canonical native L0 coordinates) requires explicit opt-in
     (`allow_gp_lower=True` and `allow_pherc1447_lower=True`).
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
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

EXPECTED_HOLDOUT_MANIFEST_SHA256 = (
    "5ba6f0d537d8350fec6427261aab3e48bfa7266d66e529fef3427a512f370f50"
)

SEALED_SCROLLS: frozenset[str] = frozenset({"PHerc0841"})
FINAL_EVAL_RESERVED_SCROLLS: frozenset[str] = frozenset({"PHerc0841"})
# Phase B CONVERGED_GO whole-scroll blind control exclusions (excluded from ALL training & pseudo-labels)
WHOLE_SCROLL_CONTROL_EXCLUSIONS: frozenset[str] = frozenset(
    {"PHerc0846B", "PHerc0211", "PHerc0841", "PHerc0306B"}
)
# Excluded until physical disjointness from PHerc0846B is formally certified
CONDITIONAL_DISJOINT_EXCLUSIONS: frozenset[str] = frozenset({"PHerc0846A"})

SAFETY_MOAT_VOXELS: int = 32
MAX_PRIZE_CROP_VOXELS: int = 256
MAX_PRIZE_CROP_UM = 2500.0

PARENT_SCROLL_ALIASES: dict[str, str] = {
    "PHercParis4_Scroll1": "PHercParis4",
    "PHerc1667_retraced": "PHerc1667",
    "PHerc0343P": "PHerc0343",
    "0343P": "PHerc0343",
}

# Verified GP-13-free, blind-clean teacher SHA-256 whitelist for $150K 3D Ink Stage-0/1
ALLOWED_150K_TEACHER_SHAS: dict[str, str] = {
    "reader-v3": "ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a",
    "reader-v4": "d3bf96b910916d0a9653aaaf11d6033cbc17b3db32c0130a56084917fab8fecb",
    "dinovol_v2_ps8_with_paris4_352500": "e041ca870dd2570f8a44d1dd26db1197b3f74121f62023bc774fbc9d40e51a59",
}

# File SHA-256 of each broad DINOVOL checkpoint named in checkpoint_provenance.broad_dinovol: the Hugging Face LFS
# oid of that file at the pinned revision (read from the public tree API on 2026-12-05). All three saw every one of
# the 13 listed GP volumes, so all three stay blocked by default and are also recognised by these bytes when renamed.
BROAD_DINOVOL_FILE_SHA256: dict[str, str] = {
    "scrollprize/dinovol_8um_ps192_102126": "2354c493f050070e17ea0cda5cd3c1a6ebdde19a70a9c28bc9d368b80faabb86",
    "scrollprize/dinovol_ps8_9.6um_101626": "875306424046f69ac2767b1447ea99f9dbc6a9c7d28147d8a03ce0346e00dd77",
    "scrollprize/g256_compassrope_qknorm_step_781000": "63f87d6217e3fbb5534dd4d941ed2676ab6d5fe00b9dccbca5f682a5c6b1749b",
}

# The one broad DINOVOL release the opt-in `allow_exempt_dinovol_v3` admits: the v3 CompassRoPE 781k checkpoint, used
# under the prize's exception for official DINOVOL releases (PR #2836 arms). It is never zero-exposure and never
# leave-scroll-out clean on these scrolls, so held-out AP measured with it is not unseen-scroll generalisation.
EXEMPT_DINOVOL_V3_MODEL = "scrollprize/g256_compassrope_qknorm_step_781000"
EXEMPT_DINOVOL_V3_NOT_LEAVE_SCROLL_OUT: tuple[str, ...] = ("PHerc0139", "PHerc0814", "PHerc0306B", "PHerc0841")
EXEMPT_DINOVOL_V3_INK_SUPERVISED_ON: tuple[str, ...] = ("PHerc1447", "PHerc0841", "PHerc0846B")  # models_3d card note

BANNED_150K_CHECKPOINT_TOKENS: tuple[str, ...] = (
    "atlas-mini-h",
    "atlas_mini_h",
    "argus-v3-ik-clean",
    "argus_v3_ik_clean",
    "ink_3d_dino_guided",
    "argus_v2_step800",
    "r3_v2_step600",
    "argus_q4",
    "r3_q4",
    "v8in_q4",
)

BANNED_150K_CHECKPOINT_SHAS: frozenset[str] = frozenset(
    {
        "5ac94eaf94955df8e39e7158946565f711eb5bd523bdc21cbbabca8d9bd088e3",  # argus_v2_step800
        "94d76a2b83944ba2abc255199ea64008b031cbbec2213c59019e5bac5df5b8a4",  # r3_v2_step600
        "4cf97096ab2ed6854c15ed488c9b36f00c31444c6af62a47da0efccb90d8b69f",  # argus_q4_v2_s500
        "c86bd4991b09408dc4ce486a96807bb06c0fb95f025a4eedba3cf6b10c08221b",  # r3_q4_v1_s500
        "1728418433e5e2668fde1c02912a53af07ea37198284bdbc0eba84c40ae4ada4",  # v8in_q4_s500
        "6d1d0ebe25a4aabad7f434adb5cdc732fd1b1673c763e07a6969229e83617c60",  # argus-v3-ik-clean (unverified)
        "5a148c2c1bb730bfa683f2b3e3cdfc2000424003605e42300b527ff90118b303",  # ink_3d_dino_guided (saw 0841)
    }
)

# Official teacher parent ancestry from audited gp_top_third_holdout.json
TEACHER_ANCESTRY_PARENTS: dict[str, frozenset[str]] = {
    "scrollprize/ink_3d_dino_guided": frozenset(
        {"PHerc0139", "PHerc0814", "PHerc0841", "PHerc1667", "PHercParis4", "PHerc0500P2", "PHercMAN5", "PHerc0009B"}
    ),
    "scrollprize/ink_paris4_3d_4.8um_gambiarra": frozenset({"PHercParis4", "PHerc0139"}),
}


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
        misfiled_segments: dict[str, str] = {}
        for grp in hf_block.get("corrections") or []:
            seg = str(grp["hf_segment"])
            misfiled_segments[seg] = true_parent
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
        self.hf_misfiled_segment_overrides = misfiled_segments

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
        self.broad_dinovol_specs: dict[str, dict[str, Any]] = {
            str(m["model"]): dict(m) for m in (ckpt_prov.get("broad_dinovol") or [])
        }

    def _is_scroll_prefix(self, segment: str) -> bool:
        """True when a leading HF row-path segment names a scroll identifier or alias."""
        s = str(segment).strip()
        if not s:
            return False
        ns = PARENT_SCROLL_ALIASES.get(s, s)
        return (
            s in PARENT_SCROLL_ALIASES
            or ns in self.gp_volumes
            or ns in SEALED_SCROLLS
            or ns in WHOLE_SCROLL_CONTROL_EXCLUSIONS
            or ns in CONDITIONAL_DISJOINT_EXCLUSIONS
            or ns.lower().startswith("pherc")
        )

    def resolve_physical_parent(self, scroll_id: str, hf_row_path: str | None = None) -> str:
        """Resolve true physical parent scroll, normalizing aliases and correcting 74 misfiled HF rows.

        The 74 audited `PHerc1667 -> PHercParis4` misfiled-row overrides apply ONLY when `scroll_id`
        normalizes to `""` or `"PHerc1667"`. Any disagreement between a declared `scroll_id` and a
        leading scroll prefix in `hf_row_path` (or a misfiled `PHerc1667` row paired with a different
        declared scroll such as `PHerc0841`) raises `HoldoutViolationError`.
        """
        norm_scroll = PARENT_SCROLL_ALIASES.get(str(scroll_id).strip(), str(scroll_id).strip())
        if hf_row_path:
            norm = str(hf_row_path).strip().replace("\\", "/")
            parts = [p for p in norm.split("/") if p]
            leaf = parts[-1] if parts else ""
            if norm in self.hf_misfiled_parent_overrides:
                if norm_scroll in ("", "PHerc1667"):
                    return self.hf_misfiled_parent_overrides[norm]
                raise HoldoutViolationError(
                    f"CONFLICTING SOURCE IDENTITY: scroll_id={scroll_id!r} disagrees with hf_row_path={hf_row_path!r}"
                )
            if len(parts) >= 2 and self._is_scroll_prefix(parts[0]):
                first_norm = PARENT_SCROLL_ALIASES.get(parts[0], parts[0])
                if norm_scroll and first_norm != norm_scroll:
                    raise HoldoutViolationError(
                        f"CONFLICTING SOURCE IDENTITY: scroll_id={scroll_id!r} disagrees with hf_row_path={hf_row_path!r}"
                    )
                if not norm_scroll:
                    norm_scroll = first_norm
            if norm_scroll == "PHerc1667":
                if leaf in self.hf_misfiled_entry_overrides:
                    return self.hf_misfiled_entry_overrides[leaf]
                if (
                    len(parts) == 2
                    and PARENT_SCROLL_ALIASES.get(parts[0], parts[0]) == "PHerc1667"
                    and parts[1] in self.hf_misfiled_segment_overrides
                ):
                    return self.hf_misfiled_segment_overrides[parts[1]]
                if len(parts) == 1 and parts[0] in self.hf_misfiled_segment_overrides:
                    return self.hf_misfiled_segment_overrides[parts[0]]
        return norm_scroll

    def assert_not_sealed(
        self,
        scroll_id: str,
        *,
        context: str = "",
        allow_locked_final_eval_0841: bool = False,
    ) -> None:
        parent = self.resolve_physical_parent(scroll_id)
        if parent in SEALED_SCROLLS and not (parent == "PHerc0841" and allow_locked_final_eval_0841):
            raise HoldoutViolationError(
                f"FIREWALL VIOLATION: {parent} is permanently SEALED under AGENTS.md §3 ({context})"
            )

    def resolve_record_parent(
        self,
        scroll_id: str,
        *,
        volume_id: str | None = None,
        hf_row_path: str | None = None,
    ) -> str:
        """The physical parent of a bank record, from its declared scroll (aliases and misfiled HF rows resolved)
        and its volume ID. A listed volume decides the parent; a declared scroll that resolves to another parent
        is refused, and a record with no declared scroll takes its volume's parent."""
        parent = self.resolve_physical_parent(scroll_id, hf_row_path=hf_row_path)
        if volume_id and volume_id in self.volume_id_to_scroll:
            vol_parent = self.volume_id_to_scroll[volume_id]
            if str(scroll_id).strip() and parent != vol_parent:
                raise HoldoutViolationError(
                    f"CONFLICTING SOURCE IDENTITY: scroll_id={scroll_id!r} (resolved parent={parent!r}) "
                    f"disagrees with volume_id={volume_id!r} (parent={vol_parent!r})"
                )
            parent = vol_parent
        return parent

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
        allow_verified_pherc0846a: bool = False,
        safety_moat_voxels: int = SAFETY_MOAT_VOXELS,
        halo_voxels: int = 0,
        eval_parents: frozenset[str] = frozenset(),
    ) -> dict[str, Any]:
        """Validate that a training/teacher/normalization L0 z-interval [z_lo, z_hi) + halo has zero holdout leak.

        Enforces canonical native L0 pre-flip bounds `[z_lo - halo, z_hi + halo)` BEFORE any axis transform:
        - Sealed internal holdout: PHerc0841 blocked unconditionally.
        - Whole-scroll exclusions: PHerc0846B, PHerc0211, PHerc0841, PHerc0306B blocked unconditionally.
        - PHerc1447 lower-2/3 requires explicit `allow_gp_lower=True` AND `allow_pherc1447_lower=True`.
        - Conditional exclusion: PHerc0846A blocked unless `allow_verified_pherc0846a=True`.
        - Default 32-vx safety moat below `z_holdout_min = floor(2*Z/3)` on GP lower-2/3 volumes.
        """
        moat = int(safety_moat_voxels)
        if moat < SAFETY_MOAT_VOXELS:
            raise HoldoutViolationError(
                f"safety_moat_voxels must be >= {SAFETY_MOAT_VOXELS}, got {moat} "
                "(shrinking the 32-voxel GP holdout moat is forbidden)"
            )
        halo = int(halo_voxels)
        if halo < 0:
            raise HoldoutViolationError(f"halo_voxels must be >= 0, got {halo}")

        parent = self.resolve_record_parent(scroll_id, volume_id=volume_id, hf_row_path=hf_row_path)

        self.assert_not_sealed(parent, context=f"training box [{z_lo}, {z_hi})")
        if parent == "PHerc1447" and not (allow_gp_lower and allow_pherc1447_lower):
            raise HoldoutViolationError(
                f"FIREWALL VIOLATION: PHerc1447 lower-2/3 requires explicit allow_gp_lower=True and "
                f"allow_pherc1447_lower=True (training box [{z_lo}, {z_hi}))"
            )
        if parent in FINAL_EVAL_RESERVED_SCROLLS:
            raise HoldoutViolationError(
                f"FIREWALL VIOLATION: {parent} is reserved for final quantitative evaluation (AGENTS.md §3)"
            )
        if parent in WHOLE_SCROLL_CONTROL_EXCLUSIONS:
            raise HoldoutViolationError(
                f"WHOLE-SCROLL CONTROL EXCLUSION: {parent} is excluded from ALL training and pseudo-labels "
                f"(Phase B S0-FIREWALL; declared={scroll_id})"
            )
        if parent in CONDITIONAL_DISJOINT_EXCLUSIONS and not allow_verified_pherc0846a:
            raise HoldoutViolationError(
                f"CONDITIONAL EXCLUSION: {parent} is blocked until physical disjointness from PHerc0846B "
                "is verified (pass allow_verified_pherc0846a=True only after certification)"
            )
        norm_eval_parents = {self.resolve_physical_parent(ep) for ep in eval_parents}
        if parent in norm_eval_parents:
            raise HoldoutViolationError(
                f"SPLIT LEAK: physical parent {parent} (declared={scroll_id}, row={hf_row_path}) is in eval_parents"
            )
        if z_lo < 0 or z_hi <= z_lo:
            raise HoldoutViolationError(f"Invalid z interval [{z_lo}, {z_hi}) for {parent}")

        eff_z_lo = max(0, int(z_lo) - halo)
        eff_z_hi = int(z_hi) + halo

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
            safe_z_limit = spec.z_holdout_min - moat
            if eff_z_hi > safe_z_limit:
                raise HoldoutViolationError(
                    f"TOP-THIRD RESERVE VIOLATION on {parent}: native L0 z_hi+halo={z_hi}+{halo}={eff_z_hi} exceeds "
                    f"z_holdout_min - moat = {spec.z_holdout_min} - {moat} = {safe_z_limit} "
                    f"(shape_z={spec.shape_zyx_l0[0]})"
                )
            return {
                "allowed": True,
                "physical_parent": parent,
                "gp_volume": True,
                "z_interval": [int(z_lo), int(z_hi)],
                "halo_voxels": halo,
                "effective_z_interval": [eff_z_lo, eff_z_hi],
                "z_holdout_min": spec.z_holdout_min,
                "safety_moat_voxels": moat,
                "moat_margin_slices": safe_z_limit - eff_z_hi,
                "margin_slices": spec.z_holdout_min - eff_z_hi,
            }

        return {
            "allowed": True,
            "physical_parent": parent,
            "gp_volume": False,
            "z_interval": [int(z_lo), int(z_hi)],
            "halo_voxels": halo,
            "effective_z_interval": [eff_z_lo, eff_z_hi],
        }

    def assert_outside_reserved_top_third(
        self,
        scroll_id: str,
        z_lo: int,
        z_hi: int,
        *,
        volume_id: str | None = None,
        hf_row_path: str | None = None,
        halo_voxels: int = 0,
        safety_moat_voxels: int = SAFETY_MOAT_VOXELS,
        context: str = "",
    ) -> dict[str, Any]:
        """The reserve part of the training-box rule, for records that are read but never trained on (validation
        and evaluation crops): the same identity resolution (`resolve_record_parent`), no negative halo and no
        smaller moat; and on a Grand Prize scroll, the canonical volume (required here, not only checked when
        given) and a native L0 interval `[z_lo, z_hi)` whose end plus halo stays at or below
        `z_holdout_min - moat`. Records of other scrolls pass. Sealed scrolls and split rules are checked apart."""
        moat = int(safety_moat_voxels)
        if moat < SAFETY_MOAT_VOXELS:
            raise HoldoutViolationError(
                f"safety_moat_voxels must be >= {SAFETY_MOAT_VOXELS}, got {moat} "
                "(shrinking the 32-voxel GP holdout moat is forbidden)"
            )
        halo = int(halo_voxels)
        if halo < 0:
            raise HoldoutViolationError(f"halo_voxels must be >= 0, got {halo} ({context})")
        parent = self.resolve_record_parent(scroll_id, volume_id=volume_id, hf_row_path=hf_row_path)
        if parent not in self.gp_volumes:
            return {"physical_parent": parent, "gp_volume": False}
        spec = self.gp_volumes[parent]
        if z_lo < 0 or z_hi <= z_lo:
            raise HoldoutViolationError(f"{context}: invalid z interval [{z_lo}, {z_hi}) for {parent}")
        if volume_id is None or str(volume_id) != spec.listed_volume_id:
            raise HoldoutViolationError(
                f"NON-CANONICAL GP VOLUME VIOLATION in {context}: {parent} record has volume_id={volume_id!r}, "
                f"not the canonical {spec.listed_volume_id!r}"
            )
        eff_z_hi = int(z_hi) + halo
        safe_z_limit = spec.z_holdout_min - moat
        if eff_z_hi > safe_z_limit:
            raise HoldoutViolationError(
                f"TOP-THIRD RESERVE VIOLATION in {context}: {parent} z_hi+halo={z_hi}+{halo}={eff_z_hi} exceeds "
                f"z_holdout_min - moat = {spec.z_holdout_min} - {moat} = {safe_z_limit}"
            )
        return {
            "physical_parent": parent,
            "gp_volume": True,
            "z_interval": [int(z_lo), int(z_hi)],
            "halo_voxels": halo,
            "z_holdout_min": spec.z_holdout_min,
            "safety_moat_voxels": moat,
            "moat_margin_slices": safe_z_limit - eff_z_hi,
        }

    def assert_inference_crop_legal(
        self,
        crop_voxels: int | tuple[int, int, int],
        pitch_um: float,
        *,
        max_voxels: int = MAX_PRIZE_CROP_VOXELS,
    ) -> None:
        """Enforce BOTH max_dim <= max_voxels (256) AND physical size <= 2.5 mm (2500 um)."""
        if isinstance(crop_voxels, (tuple, list)):
            dims = tuple(int(v) for v in crop_voxels)
            if len(dims) != 3 or any(v <= 0 for v in dims):
                raise HoldoutViolationError(f"Invalid 3D crop shape: {crop_voxels!r}")
            max_dim = max(dims)
        else:
            max_dim = int(crop_voxels)
            if max_dim <= 0:
                raise HoldoutViolationError(f"Invalid crop_voxels={crop_voxels!r}")
        if max_dim > int(max_voxels):
            raise HoldoutViolationError(
                f"PRIZE CROP LIMIT VIOLATION: crop max_dim={max_dim} vx > max_voxels={int(max_voxels)} "
                "(<=256^3 Stage-0 guard; 384 raw-CT padding banned)"
            )
        pitch = float(pitch_um)
        if not math.isfinite(pitch) or pitch <= 0.0:
            raise HoldoutViolationError(
                f"PRIZE CROP LIMIT UNCHECKABLE: voxel pitch {pitch_um!r} um is not a positive finite number"
            )
        phys_um = float(max_dim) * pitch
        if phys_um > MAX_PRIZE_CROP_UM + 1e-6:
            raise HoldoutViolationError(
                f"PRIZE CROP LIMIT VIOLATION: {max_dim} vx * {pitch_um} um = {phys_um:.2f} um > {MAX_PRIZE_CROP_UM} um"
            )

    def assert_checkpoint_allowed_150k(
        self,
        name_or_path: str | Path,
        *,
        sha256: str | None = None,
        require_file: bool = False,
        allow_exempt_broad_dinovol: bool = False,
        allow_exempt_dinovol_v3: bool = False,
    ) -> dict[str, Any]:
        """Enforce Phase B $150K checkpoint provenance banlist & verified SHA-256 allowlist.

        The three broad DINOVOL releases are blocked by default, matched by model id, repo leaf, Hugging Face file
        name or pinned file SHA-256. `allow_exempt_dinovol_v3=True` admits exactly one of them, the v3 781k
        checkpoint, and only when `name_or_path` is a file whose bytes hash here to the pinned SHA-256 (a
        caller-supplied SHA-256 never earns the exemption); the receipt then says `exempt_under_pr2836`
        and marks the scrolls on which its results are not leave-scroll-out. `allow_exempt_broad_dinovol` keeps its
        old meaning (it skips the name block only; nothing outside the allowlist passes through it). Every receipt
        says whether its SHA-256 was hashed from the file (`sha256_source: "file"`) or taken on the caller's word
        (`"caller_supplied"`, when no file exists at `name_or_path`)."""
        raw_str = str(name_or_path).strip()
        low = raw_str.lower()
        for tok in BANNED_150K_CHECKPOINT_TOKENS:
            if tok in low:
                raise HoldoutViolationError(
                    f"BANNED $150K CHECKPOINT: {raw_str!r} matches forbidden asset token {tok!r}"
                )
        named_broad = self._broad_dinovol_by_name(low)
        v3_opt_in = bool(allow_exempt_dinovol_v3)
        v3_by_name = v3_opt_in and named_broad == EXEMPT_DINOVOL_V3_MODEL
        if named_broad is not None and not allow_exempt_broad_dinovol and not v3_by_name:
            self._refuse_broad_dinovol(raw_str, named_broad, v3_opt_in)  # cheap name block, before any hashing

        supplied_sha = sha256.strip().lower() if sha256 else None
        p = Path(raw_str)
        resolved_sha: str | None = None
        sha_source = "caller_supplied"
        if p.is_file():
            sha_source = "file"
            disk_sha = sha256_file(p).lower()
            if supplied_sha is not None and supplied_sha != disk_sha:
                raise HoldoutViolationError(
                    f"CHECKPOINT SHA MISMATCH: {raw_str!r} on-disk SHA ({disk_sha[:12]}) != "
                    f"supplied SHA ({supplied_sha[:12]})"
                )
            resolved_sha = disk_sha
        elif supplied_sha is not None:
            resolved_sha = supplied_sha

        if resolved_sha is None:
            raise HoldoutViolationError(
                f"UNVERIFIED $150K CHECKPOINT: {raw_str!r} requires an existing checkpoint file path "
                f"or verified sha256 in ALLOWED_150K_TEACHER_SHAS ({sorted(ALLOWED_150K_TEACHER_SHAS)})"
            )
        if require_file and sha_source != "file":
            raise HoldoutViolationError(
                f"CHECKPOINT FILE REQUIRED: {raw_str!r} is not an existing file on disk; "
                "caller-supplied SHA-256 without hashing an on-disk checkpoint file is refused (require_file=True)"
            )
        if resolved_sha in BANNED_150K_CHECKPOINT_SHAS:
            raise HoldoutViolationError(
                f"BANNED $150K CHECKPOINT SHA: {raw_str!r} ({resolved_sha[:12]}) is in BANNED_150K_CHECKPOINT_SHAS"
            )
        sha_broad = next((m for m, s in BROAD_DINOVOL_FILE_SHA256.items() if s == resolved_sha), None)
        broad = named_broad or sha_broad
        if broad is not None:
            if v3_opt_in and broad == EXEMPT_DINOVOL_V3_MODEL:
                pinned = BROAD_DINOVOL_FILE_SHA256[EXEMPT_DINOVOL_V3_MODEL]
                if resolved_sha != pinned:
                    raise HoldoutViolationError(
                        f"EXEMPT DINOVOL V3 SHA MISMATCH: {raw_str!r} ({resolved_sha[:12]}) is not the pinned "
                        f"{EXEMPT_DINOVOL_V3_MODEL} file ({pinned[:12]}); only those exact bytes are exempt"
                    )
                if sha_source != "file":
                    raise HoldoutViolationError(
                        f"EXEMPT DINOVOL V3 NEEDS THE FILE: {raw_str!r} is not a checkpoint file on disk, and the "
                        "exemption is granted only to bytes hashed here, never to a caller-supplied SHA-256; pass the "
                        "path of the downloaded file"
                    )
                return self._exempt_dinovol_v3_receipt(raw_str, resolved_sha, sha_source)
            if not allow_exempt_broad_dinovol:
                self._refuse_broad_dinovol(raw_str, broad, v3_opt_in)
        for canonical_name, allowed_sha in ALLOWED_150K_TEACHER_SHAS.items():
            if resolved_sha == allowed_sha:
                return {
                    "name": canonical_name,
                    "sha256": resolved_sha,
                    "sha256_source": sha_source,
                    "source": raw_str,
                    "exempt_under_pr2836": False,
                }
        raise HoldoutViolationError(
            f"UNVERIFIED $150K CHECKPOINT SHA: {raw_str!r} ({resolved_sha[:12]}) is not in "
            f"ALLOWED_150K_TEACHER_SHAS ({sorted(ALLOWED_150K_TEACHER_SHAS)})"
        )

    def _broad_dinovol_by_name(self, low: str) -> str | None:
        """The broad DINOVOL model a lower-cased name or path names: its model id, repo leaf or pinned file name."""
        for model in sorted(self.broad_dinovol_models):
            leaf = model.split("/")[-1].lower()
            fname = str((self.broad_dinovol_specs.get(model) or {}).get("filename") or "").lower()
            if model.lower() in low or leaf in low or (fname and fname in low):
                return model
        return None

    def _refuse_broad_dinovol(self, raw_str: str, model: str, v3_opt_in: bool) -> None:
        if model == EXEMPT_DINOVOL_V3_MODEL:
            hint = "pass allow_exempt_dinovol_v3=True (--allow-exempt-dinovol-v3) only for non-blind PR #2836 arms"
        elif v3_opt_in:
            hint = f"allow_exempt_dinovol_v3 admits only {EXEMPT_DINOVOL_V3_MODEL}, not this release"
        else:
            hint = f"no flag admits it; allow_exempt_dinovol_v3 covers only {EXEMPT_DINOVOL_V3_MODEL}"
        raise HoldoutViolationError(
            f"BROAD DINOVOL BLOCKED IN BLIND PILOT: {raw_str!r} matches GP-exposed {model!r} ({hint})"
        )

    def _exempt_dinovol_v3_receipt(self, raw_str: str, resolved_sha: str, sha_source: str) -> dict[str, Any]:
        spec = self.broad_dinovol_specs.get(EXEMPT_DINOVOL_V3_MODEL) or {}
        not_clean = "/".join(EXEMPT_DINOVOL_V3_NOT_LEAVE_SCROLL_OUT)
        return {
            "name": EXEMPT_DINOVOL_V3_MODEL.split("/")[-1],
            "sha256": resolved_sha,
            "sha256_source": sha_source,
            "source": raw_str,
            "exempt_under_pr2836": True,
            "zero_exposure": False,
            "hf_model": EXEMPT_DINOVOL_V3_MODEL,
            "hf_revision": spec.get("revision"),
            "hf_filename": spec.get("filename"),
            "manifest_data_pkl_sha256": spec.get("data_pkl_sha256"),
            "matched_listed_gp_volume_ids": spec.get("matched_listed_volume_ids"),
            "ink_supervised_on": list(EXEMPT_DINOVOL_V3_INK_SUPERVISED_ON),
            "leave_scroll_out_clean": {sid: False for sid in EXEMPT_DINOVOL_V3_NOT_LEAVE_SCROLL_OUT},
            "claim_rule": (
                "Allowed under the prize exception for official DINOVOL releases. Its pretraining saw every listed "
                f"GP volume, so held-out AP on {not_clean} from any model that uses it is never reported as "
                "unseen-scroll generalisation."
            ),
        }

    def check_teacher_ancestry(self, teacher_ids: list[str], eval_scroll: str) -> dict[str, Any]:
        """Pure metadata query reporting whether any teacher has ancestry exposure to `eval_scroll`."""
        parent = self.resolve_physical_parent(eval_scroll)
        exposed_by: list[str] = []
        broad_blocked: list[str] = []
        for tid in teacher_ids:
            if tid in self.broad_dinovol_models:
                broad_blocked.append(tid)
            parents = self.teacher_ancestry_parents.get(tid, frozenset())
            if parent in parents or eval_scroll in parents:
                exposed_by.append(tid)
        return {
            "eval_scroll": parent,
            "teacher_ids": list(teacher_ids),
            "teacher_exposed": bool(exposed_by or broad_blocked),
            "exposed_by": exposed_by,
            "broad_dinovol_blocked": broad_blocked,
            "leave_scroll_out_clean": not (exposed_by or broad_blocked),
            "sealed_scroll": parent in SEALED_SCROLLS,
            "reserved_final_eval_scroll": parent in FINAL_EVAL_RESERVED_SCROLLS,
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
