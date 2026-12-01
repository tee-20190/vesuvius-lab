"""Full-3D orthogonal ink-detection backbones & DinoVol 3D Foundation Fusion.

100% MIT architectures designed to eliminate the structural ceilings of
``Local3DStem2DUNet`` (shallow 5x5x5 voxel 3D stem) and stock ``ink_8um_v8in``
(``BatchNorm3d`` domain drift + tiny 64 px context + 64x trilinear bloat):

- **``Full3DGroupNormResUNet`` (``full3d_gn_resunet``, ~43.9M params):**
  Full-3D ``GroupNorm + SiLU + Dropout3d`` Residual U-Net (zero ``BatchNorm3d``)
  preserving full Z depth through anisotropic ``(1, 2, 2)`` spatial downsampling so every
  scale models 3D papyrus sheet curvature, orthogonal fiber lattices, and 113/116 keV
  surface-bright / deep-dark ink dipoles directly.
- **``DinoVolFull3DResUNet`` (``dinovol_full3d``, ~215.9M frozen/LoRA 3D ViT + ~49.6M Full-3D CNN):**
  Self-contained PyTorch implementation of ``ScrollPrize/dinovol`` v2 3D EVA ViT
  (``patch_size=8^3``, 3D mixed RoPE, SwiGLU, 4 register tokens; zero ``timm``/``einops``
  dependency) fusing multi-depth global scroll-physics patch tokens via gated FiLM +
  residual 3D injection into ``Full3DGroupNormResUNet`` + ``DepthAttentionCollapse``.
- **Holdout Firewall for DinoVol Backbones:** Explicitly approves 100% holdout-clean MIT
  pure-SSL ``scrollprize/dinovol_v2_ps8_with_paris4_352500`` (11 non-holdout non-prize
  scrolls; zero ink labels) and blocks holdout-contaminated v3 checkpoints
  (``dinovol_ps8_9.6um_101626``, ``dinovol_8um_ps192_102126``,
  ``g256_compassrope_qknorm_step_781000``, ``dinov2_ps8``) by slug, SHA-256, and dynamic
  embedded-config inspection.
- **Hecate-style ``DepthAttentionCollapse``** + optional 2-ch orthogonal fiber or 4-class
  (background / vertical fiber / horizontal fiber / ink) auxiliary factorization head.
- **Lazy ``torch`` imports** at function scope so pure-NumPy/SciPy CLI & tests never pull PyTorch.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage

MODEL_TYPE_FULL3D_GN_RESUNET = "full3d_gn_resunet"
MODEL_TYPE_DINOVOL_FULL3D = "dinovol_full3d"
MODEL_TYPE_COUPLED_H1 = "coupled_h1"
FULL3D_MODEL_TYPES = frozenset({MODEL_TYPE_FULL3D_GN_RESUNET, MODEL_TYPE_DINOVOL_FULL3D, MODEL_TYPE_COUPLED_H1})
WEIGHT_CONTAINERS = ("ema_model", "state_dict", "model_state_dict", "model")

DINOVOL_V2_PS8_PARIS4_SPEC = "dinovol_v2_ps8_paris4"
DINOVOL_V2_PS8_SUPCON3CLASS_SPEC = "dinovol_v2_ps8_supcon3class"

# Holdout-clean MIT DinoVol v2 pretrained backbones (verified directly from embedded data.pkl).
# ZERO PHerc1447, ZERO PHerc0841, ZERO PHerc0846A/B, ZERO 17 First Letters / 13 Grand Prize scrolls,
# ZERO ink-label supervision.
APPROVED_DINOVOL_BACKBONES: dict[str, dict[str, Any]] = {
    DINOVOL_V2_PS8_PARIS4_SPEC: {
        "repo_id": "scrollprize/dinovol_v2_ps8_with_paris4_352500",
        "filename": "dinovol_v2_ps8_paris4_step352500_teacher_backbone.pt",
        "sha256": "e041ca870dd2570f8a44d1dd26db1197b3f74121f62023bc774fbc9d40e51a59",
        "license": "MIT",
        "step": 352500,
        "normalization": "robust",
        "ink_supervision": False,
        "pretraining_scrolls": (
            "PHerc0009B",
            "PHerc0139",
            "PHerc0332",
            "PHerc0343P",
            "PHerc0500P2",
            "PHerc0814",
            "PHerc1299",
            "PHerc1451",
            "PHercMAN5",
            "PHercMANB",
            "PHercParis4",
        ),
        "arch": {
            "model_type": "v2",
            "input_channels": 1,
            "embed_dim": 864,
            "depth": 24,
            "num_heads": 16,
            "patch_size": (8, 8, 8),
            "mlp_ratio": 8.0 / 3.0,
            "qkv_bias": True,
            "qkv_fused": True,
            "swiglu_mlp": True,
            "scale_mlp": True,
            "num_reg_tokens": 4,
            "rope_type": "mixed",
            "rope_base": 100.0,
            "rope_normalize_coords": "separate",
        },
    },
    DINOVOL_V2_PS8_SUPCON3CLASS_SPEC: {
        "repo_id": "scrollprize/dinovol_v2_ps8_supcon3class_step362500",
        "filename": "frozen_dino_backbone__3class_supcon__step_362500.pt",
        "sha256": "164fce257b5fec80cb3ec134c3820a1e863ca132061130111a2df41f4c12af94",
        "license": "MIT",
        "step": 362500,
        "normalization": "robust",
        "ink_supervision": False,
        "pretraining_scrolls": (
            "PHerc0009B",
            "PHerc0139",
            "PHerc0332",
            "PHerc0343P",
            "PHerc0500P2",
            "PHerc0814",
            "PHerc1299",
            "PHerc1451",
            "PHercMAN5",
            "PHercMANB",
            "PHercParis4",
        ),
        "arch": {
            "model_type": "v2",
            "input_channels": 1,
            "embed_dim": 864,
            "depth": 24,
            "num_heads": 16,
            "patch_size": (8, 8, 8),
            "mlp_ratio": 8.0 / 3.0,
            "qkv_bias": True,
            "qkv_fused": True,
            "swiglu_mlp": True,
            "scale_mlp": True,
            "num_reg_tokens": 4,
            "rope_type": "mixed",
            "rope_base": 100.0,
            "rope_normalize_coords": "separate",
        },
    },
}

# Hard Holdout Firewall for DinoVol backbones verified from HF binary .pt headers + ScrollPrize/villa source:
# All v3 8-9um checkpoints enabled object_losses.ink_weight=0.1 + use_metadata_meshes=True over all 39
# scrolls including PHerc1447, PHerc0841, PHerc0846A, and PHerc0846B (loading their S3 ink-labels).
FORBIDDEN_DINOVOL_PATTERNS: dict[str, str] = {
    "dinovol_ps8_9.6um_101626": "v3 DinoVol supervised with object_losses.ink_weight=0.1 on PHerc1447/0841/0846B",
    "teacher_305k": "dinovol_ps8_9.6um_101626 weights (ink_weight=0.1 on PHerc1447/0841/0846B)",
    "dinovol_8um_ps192_102126": "v3 DinoVol supervised with object_losses.ink_weight=0.1 on PHerc1447/0841/0846B",
    "teacher_step_640000": "dinovol_8um_ps192_102126 weights (ink_weight=0.1 on PHerc1447/0841/0846B)",
    "g256_compassrope_qknorm_step_781000": "v3 CompassRoPE DinoVol supervised with ink_weight=0.1 on PHerc1447/0841/0846B",
    "g256_compass_qknorm": "g256_compassrope_qknorm weights (ink_weight=0.1 on PHerc1447/0841/0846B)",
    "scrollprize/dinov2_ps8": "v1 dinov2_ps8 pretrained on PHerc0841 & PHerc0846A 2.4um rescans",
    "dinov2_ps8.pt": "v1 dinov2_ps8 pretrained on PHerc0841 & PHerc0846A 2.4um rescans",
    "scrollprize/ink_3d_dino_guided": "ink_3d_dino_guided stage-1 teacher trained on reserved holdout PHerc0841",
    "ckpt_78k_fullsup": "ink_3d_dino_guided weights (stage-1 teacher trained on PHerc0841)",
}

FORBIDDEN_DINOVOL_SHA256S: dict[str, str] = {
    "875306424046f69ac2767b1447ea99f9dbc6a9c7d28147d8a03ce0346e00dd77": (
        "scrollprize/dinovol_ps8_9.6um_101626 teacher_305k.pt (ink_weight=0.1 on PHerc1447/0841/0846B)"
    ),
    "2354c493f050070e17ea0cda5cd3c1a6ebdde19a70a9c28bc9d368b80faabb86": (
        "scrollprize/dinovol_8um_ps192_102126 teacher_step_640000.pt (ink_weight=0.1 on PHerc1447/0841/0846B)"
    ),
    "63f87d6217e3fbb5534dd4d941ed2676ab6d5fe00b9dccbca5f682a5c6b1749b": (
        "scrollprize/g256_compassrope_qknorm_step_781000 (ink_weight=0.1 on PHerc1447/0841/0846B)"
    ),
    "6554b01b32a88bb8c45c2ff9f7fb2021289daae464cb692554eb5a07f326acaa": (
        "scrollprize/dinov2_ps8 dinov2_ps8.pt (pretrained on PHerc0841 & PHerc0846A 2.4um rescans)"
    ),
}

FORBIDDEN_DINOVOL_METADATA_TOKENS: tuple[str, ...] = (
    "pherc1447",
    "pherc_1447",
    "pherc0841",
    "pherc_0841",
    "pherc0846a",
    "pherc_0846a",
    "pherc0846b",
    "pherc_0846b",
    "20260319130212",
    "20260319102732",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def _iter_nested_strings(obj: Any) -> list[str]:
    out: list[str] = []
    stack: list[Any] = [obj]
    while stack:
        cur = stack.pop()
        if isinstance(cur, str):
            out.append(cur)
        elif isinstance(cur, Mapping):
            for k, v in cur.items():
                if isinstance(k, str):
                    out.append(k)
                stack.append(v)
        elif isinstance(cur, (list, tuple, set, frozenset)):
            stack.extend(cur)
    return out


def validate_dinovol_backbone_firewall(
    spec: str,
    *,
    expected_sha256: str | None = None,
    extra_texts: Sequence[str] = (),
    embedded_config: Mapping[str, Any] | None = None,
) -> None:
    """Hard Holdout Firewall for DinoVol backbones — refuses holdout-contaminated or ink-supervised SSL weights."""
    haystacks = [str(spec or ""), *[str(t) for t in extra_texts if t]]
    lowered = " ".join(haystacks).lower()
    for pat, reason in FORBIDDEN_DINOVOL_PATTERNS.items():
        if pat in lowered:
            raise ValueError(f"REFUSED DinoVol backbone ({pat!r}): {reason}")

    if expected_sha256 is not None:
        norm_sha = str(expected_sha256).strip().lower()
        for bad_sha, reason in FORBIDDEN_DINOVOL_SHA256S.items():
            if norm_sha == bad_sha or norm_sha.startswith(bad_sha):
                raise ValueError(f"REFUSED DinoVol backbone SHA-256 ({bad_sha[:16]}...): {reason}")

    if embedded_config is not None:
        # 1. Refuse ink-supervised contrastive object_losses inside any SSL backbone checkpoint
        for obj_losses in (
            embedded_config.get("object_losses"),
            (embedded_config.get("method") or {}).get("object_losses")
            if isinstance(embedded_config.get("method"), Mapping)
            else None,
        ):
            if isinstance(obj_losses, Mapping) and bool(obj_losses.get("enabled", False)):
                ink_w = float(obj_losses.get("ink_weight", 0.0) or 0.0)
                if ink_w > 0.0:
                    raise ValueError(
                        f"REFUSED DinoVol backbone: embedded config has object_losses.enabled=True "
                        f"with ink_weight={ink_w} (supervised ink contrastive leakage risk)"
                    )

        # 2. Refuse any holdout/anchor scroll or forbidden 2.4um rescan inside pretraining datasets/config
        cfg_strings = _iter_nested_strings(embedded_config)
        cfg_blob = " ".join(cfg_strings).lower()
        for tok in FORBIDDEN_DINOVOL_METADATA_TOKENS:
            if tok in cfg_blob:
                raise ValueError(
                    f"REFUSED DinoVol backbone: embedded pretraining config references forbidden holdout/rescan {tok!r}"
                )


def _assert_not_windows_c_drive_cache(path: Path) -> None:
    if os.name == "nt":
        resolved = Path(path).resolve()
        if str(resolved.drive).upper() == "C:":
            raise ValueError(
                f"REFUSED DinoVol weight cache on C: drive ({resolved}); pass a D:\\vesuvius_data\\... cache_dir"
            )


def resolve_dinovol_backbone_path(
    spec: str,
    *,
    cache_dir: Path | None,
    allow_download: bool = False,
) -> tuple[Path | None, str | None, dict[str, Any] | None]:
    """Resolve a holdout-clean DinoVol backbone path & pinned SHA-256 (returns ``(None, None, None)`` for mock/none)."""
    norm = str(spec or "").strip()
    if norm.lower() in {"", "none", "mock", "scratch"}:
        return None, None, None

    validate_dinovol_backbone_firewall(norm)

    if norm in APPROVED_DINOVOL_BACKBONES:
        entry = APPROVED_DINOVOL_BACKBONES[norm]
        expected_sha = str(entry["sha256"]).lower()
        validate_dinovol_backbone_firewall(norm, expected_sha256=expected_sha, extra_texts=[entry["repo_id"], entry["filename"]])
        if cache_dir is None:
            raise ValueError(f"cache_dir is required to resolve DinoVol backbone preset {norm!r}")
        target = Path(cache_dir).resolve() / "dinovol" / entry["filename"]
        if target.is_file():
            observed = _sha256_file(target)
            if observed != expected_sha:
                raise RuntimeError(f"Cached DinoVol backbone {target} SHA-256 {observed} != pinned {expected_sha}")
            return target, expected_sha, copy.deepcopy(entry)

        if not allow_download:
            raise FileNotFoundError(
                f"DinoVol backbone {norm!r} not cached at {target}; pass --allow-download with a non-C: --cache-dir"
            )
        _assert_not_windows_c_drive_cache(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/{entry['repo_id']}/resolve/main/{entry['filename']}"
        tmp = target.with_suffix(".pt.tmp")
        req = urllib.request.Request(url, headers={"User-Agent": "vesuvius-lab/dinovol-loader"})
        h = hashlib.sha256()
        with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as fh:
            for chunk in iter(lambda: resp.read(1 << 22), b""):
                fh.write(chunk)
                h.update(chunk)
        observed = h.hexdigest()
        if observed != expected_sha:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"Downloaded DinoVol backbone {url} SHA-256 {observed} != pinned {expected_sha}")
        tmp.replace(target)
        return target, expected_sha, copy.deepcopy(entry)

    # Local custom .pt file path (still audited by filename, SHA-256, and embedded-config firewall)
    local_path = Path(norm).resolve()
    validate_dinovol_backbone_firewall(str(local_path))
    if not local_path.is_file():
        raise FileNotFoundError(f"DinoVol backbone checkpoint not found: {local_path}")
    observed = _sha256_file(local_path)
    validate_dinovol_backbone_firewall(str(local_path), expected_sha256=observed)
    return local_path, observed, None


def choose_group_norm_groups(channels: int, max_groups: int = 32) -> int:
    """Return the largest divisor of ``channels`` that does not exceed ``max_groups``."""
    ch = int(channels)
    if ch < 1:
        raise ValueError(f"channels must be >= 1, got {channels!r}")
    cap = min(ch, max(1, int(max_groups)))
    for g in range(cap, 0, -1):
        if ch % g == 0:
            return g
    return 1


@dataclass(frozen=True)
class Full3DResUNetConfig:
    """Architecture configuration for :func:`build_full3d_gn_resunet` (~43.9M params at defaults)."""

    in_channels: int = 1
    out_channels: int = 1
    input_depth: int = 17
    widths: tuple[int, ...] = (32, 64, 128, 256, 384)
    blocks_per_stage: tuple[int, ...] = (2, 2, 3, 4, 3)
    dropout_per_stage: tuple[float, ...] = (0.0, 0.02, 0.05, 0.10, 0.15)
    max_gn_groups: int = 32
    aux_fiber_channels: int = 0
    grad_checkpointing: bool = False

    def validate(self) -> None:
        if self.in_channels < 1 or self.out_channels < 1:
            raise ValueError(f"in/out channels must be >= 1, got {(self.in_channels, self.out_channels)}")
        if self.input_depth < 1:
            raise ValueError(f"input_depth must be >= 1, got {self.input_depth}")
        if len(self.widths) < 2:
            raise ValueError(f"widths must have >= 2 stages, got {self.widths}")
        if len(self.blocks_per_stage) != len(self.widths):
            raise ValueError(
                f"blocks_per_stage length {len(self.blocks_per_stage)} != widths length {len(self.widths)}"
            )
        if len(self.dropout_per_stage) != len(self.widths):
            raise ValueError(
                f"dropout_per_stage length {len(self.dropout_per_stage)} != widths length {len(self.widths)}"
            )
        if any(int(w) < 1 for w in self.widths):
            raise ValueError(f"all widths must be >= 1, got {self.widths}")
        if any(int(b) < 1 for b in self.blocks_per_stage):
            raise ValueError(f"all blocks_per_stage must be >= 1, got {self.blocks_per_stage}")
        if any(not (0.0 <= float(d) < 1.0) for d in self.dropout_per_stage):
            raise ValueError(f"all dropout_per_stage must lie in [0, 1), got {self.dropout_per_stage}")
        if int(self.aux_fiber_channels) not in (0, 2, 4):
            raise ValueError(f"aux_fiber_channels must be 0, 2, or 4, got {self.aux_fiber_channels}")

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "widths": [int(w) for w in self.widths],
            "blocks_per_stage": [int(b) for b in self.blocks_per_stage],
            "dropout_per_stage": [float(d) for d in self.dropout_per_stage],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Full3DResUNetConfig:
        widths = tuple(int(v) for v in data.get("widths", (32, 64, 128, 256, 384)))
        default_blocks = (2, 2, 3, 4, 3)[: len(widths)]
        if len(default_blocks) < len(widths):
            default_blocks = default_blocks + (2,) * (len(widths) - len(default_blocks))
        default_drop = (0.0, 0.02, 0.05, 0.10, 0.15)[: len(widths)]
        if len(default_drop) < len(widths):
            default_drop = default_drop + (0.15,) * (len(widths) - len(default_drop))
        cfg = cls(
            in_channels=int(data.get("in_channels", 1)),
            out_channels=int(data.get("out_channels", 1)),
            input_depth=int(data.get("input_depth", 17)),
            widths=widths,
            blocks_per_stage=tuple(int(v) for v in data.get("blocks_per_stage", default_blocks)),
            dropout_per_stage=tuple(float(v) for v in data.get("dropout_per_stage", default_drop)),
            max_gn_groups=int(data.get("max_gn_groups", 32)),
            aux_fiber_channels=int(data.get("aux_fiber_channels", 0)),
            grad_checkpointing=bool(data.get("grad_checkpointing", False)),
        )
        cfg.validate()
        return cfg


@dataclass(frozen=True)
class DinoVolBackboneConfig:
    """3D EVA/DINOv2 ViT backbone configuration matching ``scrollprize/dinovol_v2_ps8_with_paris4_352500``."""

    model_type: str = "v2"
    input_channels: int = 1
    embed_dim: int = 864
    depth: int = 24
    num_heads: int = 16
    patch_size: tuple[int, int, int] = (8, 8, 8)
    mlp_ratio: float = 8.0 / 3.0
    qkv_bias: bool = True
    qkv_fused: bool = True
    swiglu_mlp: bool = True
    scale_mlp: bool = True
    num_reg_tokens: int = 4
    rope_type: str = "mixed"
    rope_base: float = 100.0
    rope_normalize_coords: str = "separate"
    tap_blocks: tuple[int, ...] = (11, 17, 23)
    freeze_backbone: bool = True
    lora_rank: int = 0
    lora_alpha: float = 16.0
    lora_dropout: float = 0.0
    lora_num_blocks: int = 6
    grad_checkpointing: bool = False
    backbone_spec: str = DINOVOL_V2_PS8_PARIS4_SPEC
    backbone_repo: str | None = "scrollprize/dinovol_v2_ps8_with_paris4_352500"
    backbone_filename: str | None = "dinovol_v2_ps8_paris4_step352500_teacher_backbone.pt"
    backbone_sha256: str | None = "e041ca870dd2570f8a44d1dd26db1197b3f74121f62023bc774fbc9d40e51a59"

    def validate(self) -> None:
        if self.input_channels < 1:
            raise ValueError(f"input_channels must be >= 1, got {self.input_channels}")
        if self.embed_dim < 6 or self.num_heads < 1:
            raise ValueError(f"invalid embed_dim/num_heads: {(self.embed_dim, self.num_heads)}")
        if self.embed_dim % self.num_heads != 0:
            raise ValueError(f"embed_dim={self.embed_dim} not divisible by num_heads={self.num_heads}")
        head_dim = self.embed_dim // self.num_heads
        if head_dim % 6 != 0:
            raise ValueError(f"3D RoPE requires head_dim divisible by 6 (2*ndim), got head_dim={head_dim}")
        if self.depth < 1:
            raise ValueError(f"depth must be >= 1, got {self.depth}")
        if len(self.patch_size) != 3 or any(int(p) < 1 for p in self.patch_size):
            raise ValueError(f"patch_size must be 3 positive ints, got {self.patch_size}")
        if self.rope_type not in {"mixed", "axial"}:
            raise ValueError(f"rope_type must be 'mixed' or 'axial', got {self.rope_type!r}")
        if self.rope_normalize_coords not in {"separate", "min", "max"}:
            raise ValueError(f"invalid rope_normalize_coords={self.rope_normalize_coords!r}")
        if not self.tap_blocks:
            raise ValueError("tap_blocks must be non-empty")
        if any(int(b) < 0 or int(b) >= self.depth for b in self.tap_blocks):
            raise ValueError(f"tap_blocks {self.tap_blocks} out of range [0, {self.depth - 1}]")
        if len({int(b) for b in self.tap_blocks}) != len(self.tap_blocks):
            raise ValueError(f"tap_blocks must not contain duplicates: {self.tap_blocks}")
        if self.lora_rank < 0:
            raise ValueError(f"lora_rank must be >= 0, got {self.lora_rank}")
        if self.lora_rank > 0 and self.lora_alpha <= 0.0:
            raise ValueError(f"lora_alpha must be > 0 when lora_rank > 0, got {self.lora_alpha}")
        if not (0.0 <= float(self.lora_dropout) < 1.0):
            raise ValueError(f"lora_dropout must lie in [0, 1), got {self.lora_dropout}")
        if self.lora_num_blocks < 0:
            raise ValueError(f"lora_num_blocks must be >= 0, got {self.lora_num_blocks}")

    def lora_block_indices(self) -> tuple[int, ...]:
        if self.lora_rank <= 0 or self.lora_num_blocks <= 0:
            return ()
        n_blocks = min(int(self.depth), int(self.lora_num_blocks))
        return tuple(range(int(self.depth) - n_blocks, int(self.depth)))

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "patch_size": [int(p) for p in self.patch_size],
            "tap_blocks": [int(b) for b in self.tap_blocks],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DinoVolBackboneConfig:
        depth = int(data.get("depth", 24))
        raw_taps = data.get("tap_blocks")
        if raw_taps is None:
            if depth >= 24:
                taps = (11, 17, 23)
            elif depth >= 3:
                taps = (depth // 3, (2 * depth) // 3, depth - 1)
            elif depth == 2:
                taps = (0, 1)
            else:
                taps = (0,)
        else:
            taps = tuple(sorted({int(b) for b in raw_taps}))
        ps_raw = data.get("patch_size", (8, 8, 8))
        ps = (int(ps_raw), int(ps_raw), int(ps_raw)) if isinstance(ps_raw, int) else tuple(int(v) for v in ps_raw)
        cfg = cls(
            model_type=str(data.get("model_type", "v2")),
            input_channels=int(data.get("input_channels", 1)),
            embed_dim=int(data.get("embed_dim", 864)),
            depth=depth,
            num_heads=int(data.get("num_heads", 16)),
            patch_size=ps,  # type: ignore[arg-type]
            mlp_ratio=float(data.get("mlp_ratio", 8.0 / 3.0)),
            qkv_bias=bool(data.get("qkv_bias", True)),
            qkv_fused=bool(data.get("qkv_fused", True)),
            swiglu_mlp=bool(data.get("swiglu_mlp", True)),
            scale_mlp=bool(data.get("scale_mlp", True)),
            num_reg_tokens=int(data.get("num_reg_tokens", 4)),
            rope_type=str(data.get("rope_type", "mixed")),
            rope_base=float(data.get("rope_base", 100.0)),
            rope_normalize_coords=str(data.get("rope_normalize_coords", "separate")),
            tap_blocks=taps,
            freeze_backbone=bool(data.get("freeze_backbone", True)),
            lora_rank=int(data.get("lora_rank", 0)),
            lora_alpha=float(data.get("lora_alpha", 16.0)),
            lora_dropout=float(data.get("lora_dropout", 0.0)),
            lora_num_blocks=int(data.get("lora_num_blocks", min(6, depth))),
            grad_checkpointing=bool(data.get("grad_checkpointing", False)),
            backbone_spec=str(data.get("backbone_spec", DINOVOL_V2_PS8_PARIS4_SPEC)),
            backbone_repo=data.get("backbone_repo"),
            backbone_filename=data.get("backbone_filename"),
            backbone_sha256=data.get("backbone_sha256"),
        )
        cfg.validate()
        return cfg

    @classmethod
    def tiny_mock(
        cls,
        *,
        embed_dim: int = 24,
        depth: int = 2,
        num_heads: int = 2,
        patch_size: tuple[int, int, int] = (4, 4, 4),
        freeze_backbone: bool = True,
        lora_rank: int = 0,
        lora_num_blocks: int = 1,
    ) -> DinoVolBackboneConfig:
        """Compact offline DinoVol v2 config for fast CPU unit tests & synthetic smoke runs."""
        taps = tuple(range(depth)) if depth <= 3 else (depth // 3, (2 * depth) // 3, depth - 1)
        cfg = cls(
            model_type="v2",
            input_channels=1,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            patch_size=patch_size,
            mlp_ratio=2.0,
            num_reg_tokens=2,
            tap_blocks=taps,
            freeze_backbone=freeze_backbone,
            lora_rank=lora_rank,
            lora_alpha=float(max(4, lora_rank * 2)) if lora_rank > 0 else 16.0,
            lora_num_blocks=min(depth, lora_num_blocks),
            backbone_spec="mock",
            backbone_repo=None,
            backbone_filename=None,
            backbone_sha256=None,
        )
        cfg.validate()
        return cfg


@dataclass(frozen=True)
class DinoVolFull3DConfig:
    """Joint architecture config for :func:`build_dinovol_full3d_resunet`."""

    unet: Full3DResUNetConfig = field(default_factory=Full3DResUNetConfig)
    dinovol: DinoVolBackboneConfig = field(default_factory=DinoVolBackboneConfig)
    fusion_dim: int = 256
    fusion_stages: tuple[int, ...] = (2, 3, 4)

    def validate(self) -> None:
        self.unet.validate()
        self.dinovol.validate()
        if self.unet.in_channels != self.dinovol.input_channels:
            raise ValueError(
                f"unet.in_channels={self.unet.in_channels} != dinovol.input_channels={self.dinovol.input_channels}"
            )
        if int(self.fusion_dim) < 4:
            raise ValueError(f"fusion_dim must be >= 4, got {self.fusion_dim}")
        n_stages = len(self.unet.widths)
        if not self.fusion_stages:
            raise ValueError("fusion_stages must be non-empty")
        if any(int(s) < 0 or int(s) >= n_stages for s in self.fusion_stages):
            raise ValueError(f"fusion_stages {self.fusion_stages} out of range [0, {n_stages - 1}]")
        if len({int(s) for s in self.fusion_stages}) != len(self.fusion_stages):
            raise ValueError(f"fusion_stages must not contain duplicates: {self.fusion_stages}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "unet": self.unet.to_dict(),
            "dinovol": self.dinovol.to_dict(),
            "fusion_dim": int(self.fusion_dim),
            "fusion_stages": [int(s) for s in self.fusion_stages],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DinoVolFull3DConfig:
        unet_cfg = Full3DResUNetConfig.from_dict(data.get("unet", {}))
        dino_cfg = DinoVolBackboneConfig.from_dict(data.get("dinovol", {}))
        n_stages = len(unet_cfg.widths)
        raw_fs = data.get("fusion_stages")
        if raw_fs is None:
            default_fs = tuple(range(max(0, n_stages - 3), n_stages))
        else:
            default_fs = tuple(sorted({int(s) for s in raw_fs}))
        cfg = cls(
            unet=unet_cfg,
            dinovol=dino_cfg,
            fusion_dim=int(data.get("fusion_dim", min(256, max(16, unet_cfg.widths[-1])))),
            fusion_stages=default_fs,
        )
        cfg.validate()
        return cfg


def compute_orthogonal_fiber_targets(
    slab_zyx: np.ndarray,
    valid_yx: np.ndarray,
    *,
    center_half_window: int = 2,
    smooth_sigma: float = 1.2,
) -> np.ndarray:
    """Compute deterministic 2-channel orthogonal papyrus fiber targets ``[2, H, W]`` in ``[0, 1]``.

    Channel 0 captures vertical fiber ridges (strong horizontal gradient ``|dI/dx| > |dI/dy|``);
    Channel 1 captures horizontal fiber ridges (strong vertical gradient ``|dI/dy| > |dI/dx|``).
    Soft targets are normalized per patch using robust 90th-percentile gradient energy so both
    real 9.362/8.640 um CT stacks and synthetic smoke stacks produce clean bounded supervision.
    """
    arr = np.asarray(slab_zyx, dtype=np.float32)
    if arr.ndim == 4 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D [Z, H, W] slab, got {arr.shape}")
    depth, height, width = arr.shape
    valid = np.asarray(valid_yx, dtype=bool)
    if valid.shape != (height, width):
        raise ValueError(f"valid_yx {valid.shape} != slab XY {(height, width)}")

    center = depth // 2
    lo = max(0, center - max(0, int(center_half_window)))
    hi = min(depth, center + max(0, int(center_half_window)) + 1)
    plane = arr[lo:hi].mean(axis=0)
    if smooth_sigma > 0.0:
        plane = ndimage.gaussian_filter(plane, sigma=float(smooth_sigma), mode="nearest")

    gx = ndimage.sobel(plane, axis=1, mode="nearest")
    gy = ndimage.sobel(plane, axis=0, mode="nearest")
    # Vertical fibers vary sharply along X (high gx^2); horizontal fibers vary sharply along Y (high gy^2)
    ix2 = ndimage.gaussian_filter(gx * gx, sigma=1.5, mode="nearest")
    iy2 = ndimage.gaussian_filter(gy * gy, sigma=1.5, mode="nearest")
    energy = ix2 + iy2
    eps = 1e-6

    v_coherence = np.clip((ix2 - iy2) / (energy + eps), 0.0, 1.0)
    h_coherence = np.clip((iy2 - ix2) / (energy + eps), 0.0, 1.0)

    if valid.any():
        scale = float(np.percentile(energy[valid], 90.0))
    else:
        scale = 0.0
    if scale <= eps:
        return np.zeros((2, height, width), dtype=np.float32)

    strength = np.clip(energy / (scale + eps), 0.0, 1.0)
    v_target = np.where(valid, np.sqrt(strength * v_coherence), 0.0).astype(np.float32)
    h_target = np.where(valid, np.sqrt(strength * h_coherence), 0.0).astype(np.float32)
    return np.ascontiguousarray(np.stack([v_target, h_target], axis=0), dtype=np.float32)


def build_fiber_ink_4class_targets(
    aux_fiber_2ch,
    ink_target,
    sup_mask,
    *,
    fiber_threshold: float = 0.35,
):
    """Build deterministic 4-class ``fiber_ink_4class`` targets ``[B, H, W]`` (int64) with ignore=-100.

    Classes mirror ``scrollprize/fiber_ink_4class_selfdistill``:
    ``0`` = background papyrus/void, ``1`` = vertical fiber, ``2`` = horizontal fiber, ``3`` = ink.
    Confirmed ink strictly overrides fiber; unsupervised pixels (``sup_mask <= 0.5``) are masked to
    ``-100`` so unannotated ink is never mislabeled as background or fiber.
    """
    import torch

    v_fib = aux_fiber_2ch[:, 0]
    h_fib = aux_fiber_2ch[:, 1]
    ink = ink_target[:, 0] > 0.5
    sup = sup_mask[:, 0] > 0.5

    max_fib = torch.maximum(v_fib, h_fib)
    cls = torch.zeros_like(v_fib, dtype=torch.long)
    is_fib = max_fib >= float(fiber_threshold)
    cls = torch.where(is_fib & (v_fib >= h_fib), torch.ones_like(cls), cls)
    cls = torch.where(is_fib & (h_fib > v_fib), torch.full_like(cls, 2), cls)
    cls = torch.where(ink, torch.full_like(cls, 3), cls)
    return torch.where(sup, cls, torch.full_like(cls, -100))


def _make_full3d_building_blocks():
    """Shared lazy-PyTorch Full-3D building blocks (``ResBlock3D`` & ``DepthAttentionCollapse``)."""
    import torch
    from torch import nn

    class ResBlock3D(nn.Module):
        def __init__(
            self,
            cin: int,
            cout: int,
            *,
            stride: tuple[int, int, int] = (1, 1, 1),
            dropout: float = 0.0,
            max_groups: int = 32,
        ) -> None:
            super().__init__()
            self.conv1 = nn.Conv3d(cin, cout, kernel_size=3, stride=stride, padding=1, bias=False)
            self.gn1 = nn.GroupNorm(choose_group_norm_groups(cout, max_groups), cout)
            self.act1 = nn.SiLU(inplace=True)
            self.drop = nn.Dropout3d(p=float(dropout)) if float(dropout) > 0.0 else nn.Identity()
            self.conv2 = nn.Conv3d(cout, cout, kernel_size=3, stride=1, padding=1, bias=False)
            self.gn2 = nn.GroupNorm(choose_group_norm_groups(cout, max_groups), cout)
            self.act2 = nn.SiLU(inplace=True)

            skip_ops: list[nn.Module] = []
            if stride != (1, 1, 1):
                skip_ops.append(nn.AvgPool3d(kernel_size=stride, stride=stride))
            if cin != cout:
                skip_ops.append(nn.Conv3d(cin, cout, kernel_size=1, stride=1, bias=False))
                skip_ops.append(nn.GroupNorm(choose_group_norm_groups(cout, max_groups), cout))
            self.skip = nn.Sequential(*skip_ops) if skip_ops else nn.Identity()

        def forward(self, x):
            identity = self.skip(x)
            out = self.act1(self.gn1(self.conv1(x)))
            out = self.drop(out)
            out = self.gn2(self.conv2(out))
            return self.act2(out + identity)

    class DepthAttentionCollapse(nn.Module):
        """Hecate-style learned per-pixel depth-attention collapse with explicit Z coordinate bias."""

        def __init__(self, in_channels: int, out_channels: int = 1, aux_fiber_channels: int = 0) -> None:
            super().__init__()
            self.attn_conv = nn.Conv3d(in_channels, 1, kernel_size=1)
            self.depth_coordinate_scale = nn.Parameter(torch.zeros(()))
            self.ink_head_3d = nn.Conv3d(in_channels, out_channels, kernel_size=1)
            self.fiber_head_3d = (
                nn.Conv3d(in_channels, aux_fiber_channels, kernel_size=1)
                if int(aux_fiber_channels) > 0
                else None
            )

        def forward(self, features):
            depth = int(features.shape[2])
            logits_3d = self.ink_head_3d(features)
            scores = self.attn_conv(features).float()
            if depth > 1:
                center = 0.5 * float(depth - 1)
                z_norm = (
                    torch.arange(depth, device=features.device, dtype=torch.float32) - center
                ) / max(center, 1.0)
                scores = scores + self.depth_coordinate_scale.float() * z_norm.view(1, 1, depth, 1, 1)
            weights = torch.softmax(scores, dim=2)
            logits_2d = (weights * logits_3d.float()).sum(dim=2)
            fiber_logits_2d = None
            if self.fiber_head_3d is not None:
                fiber_3d = self.fiber_head_3d(features)
                fiber_logits_2d = (weights * fiber_3d.float()).sum(dim=2)
            return logits_2d, logits_3d, weights, fiber_logits_2d

    return ResBlock3D, DepthAttentionCollapse


def build_full3d_gn_resunet(config: Full3DResUNetConfig | None = None):
    """Build a scratch-initialized ``Full3DGroupNormResUNet`` (lazy PyTorch import)."""
    import torch
    import torch.nn.functional as F
    from torch import nn
    from torch.utils.checkpoint import checkpoint as grad_checkpoint

    cfg = config if config is not None else Full3DResUNetConfig()
    cfg.validate()
    ResBlock3D, DepthAttentionCollapse = _make_full3d_building_blocks()

    class Full3DGroupNormResUNet(nn.Module):
        def __init__(self, arch_cfg: Full3DResUNetConfig) -> None:
            super().__init__()
            self.arch_config = arch_cfg
            self.input_depth = int(arch_cfg.input_depth)
            self.grad_checkpointing = bool(arch_cfg.grad_checkpointing)
            widths = list(arch_cfg.widths)
            blocks = list(arch_cfg.blocks_per_stage)
            drops = list(arch_cfg.dropout_per_stage)
            mg = int(arch_cfg.max_gn_groups)

            self.stem = nn.Sequential(
                nn.Conv3d(arch_cfg.in_channels, widths[0], kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(choose_group_norm_groups(widths[0], mg), widths[0]),
                nn.SiLU(inplace=True),
            )

            enc_stages: list[nn.Module] = []
            prev_c = widths[0]
            for idx, (w_c, n_blk, drop_p) in enumerate(zip(widths, blocks, drops, strict=True)):
                stride = (1, 1, 1) if idx == 0 else (1, 2, 2)
                stage_blocks = [
                    ResBlock3D(
                        prev_c if j == 0 else w_c,
                        w_c,
                        stride=stride if j == 0 else (1, 1, 1),
                        dropout=drop_p,
                        max_groups=mg,
                    )
                    for j in range(n_blk)
                ]
                enc_stages.append(nn.Sequential(*stage_blocks))
                prev_c = w_c
            self.encoder_stages = nn.ModuleList(enc_stages)

            dec_projs: list[nn.Module] = []
            dec_stages: list[nn.Module] = []
            for idx in range(len(widths) - 1, 0, -1):
                in_up = widths[idx]
                skip_c = widths[idx - 1]
                dec_projs.append(
                    nn.Sequential(
                        nn.Conv3d(in_up + skip_c, skip_c, kernel_size=1, bias=False),
                        nn.GroupNorm(choose_group_norm_groups(skip_c, mg), skip_c),
                        nn.SiLU(inplace=True),
                    )
                )
                dec_stages.append(
                    ResBlock3D(
                        skip_c,
                        skip_c,
                        stride=(1, 1, 1),
                        dropout=drops[idx - 1] * 0.5,
                        max_groups=mg,
                    )
                )
            self.decoder_projections = nn.ModuleList(dec_projs)
            self.decoder_stages = nn.ModuleList(dec_stages)

            self.depth_collapse = DepthAttentionCollapse(
                widths[0],
                out_channels=arch_cfg.out_channels,
                aux_fiber_channels=arch_cfg.aux_fiber_channels,
            )
            self._init_weights()

        def _init_weights(self) -> None:
            for mod in self.modules():
                if isinstance(mod, nn.Conv3d):
                    nn.init.kaiming_normal_(mod.weight, mode="fan_out", nonlinearity="relu")
                    if mod.bias is not None:
                        nn.init.zeros_(mod.bias)
                elif isinstance(mod, nn.GroupNorm):
                    if mod.weight is not None:
                        nn.init.ones_(mod.weight)
                    if mod.bias is not None:
                        nn.init.zeros_(mod.bias)
            # Mild negative prior bias on ink head (~p=0.12) for stable scratch startup
            nn.init.constant_(self.depth_collapse.ink_head_3d.bias, -2.0)

        def _run_stage(self, module: nn.Module, x):
            if self.grad_checkpointing and self.training and x.requires_grad:
                return grad_checkpoint(module, x, use_reentrant=False)
            return module(x)

        def forward(self, image, *, return_aux: bool = False):
            if image.ndim != 5 or image.shape[1] != self.arch_config.in_channels:
                raise ValueError(
                    f"expected [B, {self.arch_config.in_channels}, D, H, W], got {tuple(image.shape)}"
                )
            x = self.stem(image)
            skips = []
            for stage in self.encoder_stages:
                x = self._run_stage(stage, x)
                skips.append(x)

            x = skips[-1]
            for i, (proj, dec_stage) in enumerate(zip(self.decoder_projections, self.decoder_stages, strict=True)):
                skip = skips[-(i + 2)]
                if x.shape[2:] != skip.shape[2:]:
                    x = F.interpolate(x, size=skip.shape[2:], mode="trilinear", align_corners=False)
                x = torch.cat([x, skip], dim=1)
                x = self._run_stage(proj, x)
                x = self._run_stage(dec_stage, x)

            logits_2d, logits_3d, weights, fiber_logits_2d = self.depth_collapse(x)
            if return_aux:
                return {
                    "logits": logits_2d,
                    "logits_3d": logits_3d,
                    "depth_weights": weights,
                    "fiber_logits": fiber_logits_2d,
                }
            return logits_2d

    return Full3DGroupNormResUNet(cfg)


def build_dinovol_3d_vit(config: DinoVolBackboneConfig | None = None):
    """Build self-contained 3D EVA/DINOv2 ViT matching ``ScrollPrize/dinovol`` v2 checkpoints (zero ``timm``/``einops``)."""
    import torch
    import torch.nn.functional as F
    from torch import nn
    from torch.utils.checkpoint import checkpoint as grad_checkpoint

    cfg = config if config is not None else DinoVolBackboneConfig()
    cfg.validate()

    def _rope_rotate_half(x):
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)

    def _apply_rotary_embedding(x, sin, cos, *, prefix_tokens: int):
        x_dtype = x.dtype
        rope_dtype = sin.dtype
        x_prefix = x[..., :prefix_tokens, :]
        x_suffix = x[..., prefix_tokens:, :].to(dtype=rope_dtype)
        x_suffix = ((x_suffix * cos) + (_rope_rotate_half(x_suffix) * sin)).to(dtype=x_dtype)
        if prefix_tokens == 0:
            return x_suffix
        return torch.cat((x_prefix, x_suffix), dim=-2)

    class _BaseRope3D(nn.Module):
        def __init__(self, head_dim: int, *, base: float, normalize_coords: str) -> None:
            super().__init__()
            self.head_dim = int(head_dim)
            self.ndim = 3
            self.base = float(base)
            self.normalize_coords = str(normalize_coords)
            self.freqs_per_axis = self.head_dim // 6
            self.axis_dim = self.head_dim // 3
            periods = self.base ** (2.0 * torch.arange(self.freqs_per_axis, dtype=torch.float32) / self.axis_dim)
            self.register_buffer("periods", periods, persistent=True)

        def get_coords(self, shape: tuple[int, int, int]):
            device = self.periods.device
            dtype = self.periods.dtype
            if self.normalize_coords == "max":
                denom = float(max(shape))
                axes = [torch.arange(0.5, s, device=device, dtype=dtype) / denom for s in shape]
            elif self.normalize_coords == "min":
                denom = float(min(shape))
                axes = [torch.arange(0.5, s, device=device, dtype=dtype) / denom for s in shape]
            else:
                axes = [torch.arange(0.5, s, device=device, dtype=dtype) / float(s) for s in shape]
            coords = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3)
            return (2.0 * coords) - 1.0

    class AxialRope3D(_BaseRope3D):
        def get_embed_from_coords(self, coords):
            angles = 2.0 * math.pi * coords.float()[:, :, None] / self.periods.float()[None, None, :]
            angles = angles.flatten(1, 2).tile(2)
            return torch.sin(angles), torch.cos(angles)

    class MixedRope3D(_BaseRope3D):
        def __init__(self, head_dim: int, *, num_heads: int, base: float, normalize_coords: str) -> None:
            super().__init__(head_dim, base=base, normalize_coords=normalize_coords)
            self.num_heads = int(num_heads)
            self.num_pairs = self.head_dim // 2
            self.mix_frequencies = nn.Parameter(torch.zeros(self.num_heads, self.num_pairs, 3, dtype=torch.float32))
            self._init_axial()

        @torch.no_grad()
        def _init_axial(self) -> None:
            inv_p = self.periods.reciprocal()
            mix = torch.zeros_like(self.mix_frequencies)
            for axis in range(3):
                lo = axis * self.freqs_per_axis
                hi = lo + self.freqs_per_axis
                mix[:, lo:hi, axis] = inv_p
            self.mix_frequencies.copy_(mix)

        def get_embed_from_coords(self, coords):
            angles = 2.0 * math.pi * torch.einsum("td,hpd->htp", coords.float(), self.mix_frequencies.float())
            angles = angles.tile(2)
            return torch.sin(angles), torch.cos(angles)

    class PatchEmbed3D(nn.Module):
        def __init__(self, patch_size: tuple[int, int, int], in_channels: int, embed_dim: int) -> None:
            super().__init__()
            self.proj = nn.Conv3d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size, padding=0)

        def forward(self, x):
            return self.proj(x)

    class EvaAttention3D(nn.Module):
        def __init__(
            self,
            dim: int,
            *,
            num_heads: int,
            qkv_bias: bool,
            num_prefix_tokens: int,
            lora_rank: int = 0,
            lora_alpha: float = 16.0,
            lora_dropout: float = 0.0,
        ) -> None:
            super().__init__()
            self.num_heads = int(num_heads)
            self.head_dim = int(dim) // int(num_heads)
            self.num_prefix_tokens = int(num_prefix_tokens)
            self.qkv = nn.Linear(dim, dim * 3, bias=False)
            if qkv_bias:
                self.q_bias = nn.Parameter(torch.zeros(dim))
                self.register_buffer("k_bias", torch.zeros(dim), persistent=False)
                self.v_bias = nn.Parameter(torch.zeros(dim))
            else:
                self.q_bias = self.k_bias = self.v_bias = None
            self.proj = nn.Linear(dim, dim, bias=True)

            self.lora_rank = int(lora_rank)
            self.lora_scale = float(lora_alpha) / float(lora_rank) if self.lora_rank > 0 else 0.0
            if self.lora_rank > 0:
                self.lora_drop = nn.Dropout(p=float(lora_dropout)) if float(lora_dropout) > 0.0 else nn.Identity()
                self.lora_qkv_A = nn.Parameter(torch.empty(self.lora_rank, dim))
                self.lora_qkv_B = nn.Parameter(torch.zeros(dim * 3, self.lora_rank))
                self.lora_proj_A = nn.Parameter(torch.empty(self.lora_rank, dim))
                self.lora_proj_B = nn.Parameter(torch.zeros(dim, self.lora_rank))
                nn.init.kaiming_uniform_(self.lora_qkv_A, a=math.sqrt(5.0))
                nn.init.kaiming_uniform_(self.lora_proj_A, a=math.sqrt(5.0))
            else:
                self.lora_drop = None
                self.lora_qkv_A = self.lora_qkv_B = None
                self.lora_proj_A = self.lora_proj_B = None

        def forward(self, x, rope: tuple[Any, Any]):
            bsz, n_tok, channels = x.shape
            if self.q_bias is not None:
                qkv_bias = torch.cat((self.q_bias, self.k_bias.to(dtype=self.q_bias.dtype), self.v_bias))
                qkv = F.linear(x, self.qkv.weight, qkv_bias)
            else:
                qkv = self.qkv(x)
            if self.lora_rank > 0:
                xd = self.lora_drop(x)
                qkv = qkv + (F.linear(F.linear(xd, self.lora_qkv_A), self.lora_qkv_B) * self.lora_scale)

            qkv = qkv.reshape(bsz, n_tok, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
            q, k, v = qkv.unbind(0)
            sin, cos = rope
            q = _apply_rotary_embedding(q, sin, cos, prefix_tokens=self.num_prefix_tokens).type_as(v)
            k = _apply_rotary_embedding(k, sin, cos, prefix_tokens=self.num_prefix_tokens).type_as(v)
            out = F.scaled_dot_product_attention(q, k, v)
            out = out.transpose(1, 2).reshape(bsz, n_tok, channels)
            y = self.proj(out)
            if self.lora_rank > 0:
                od = self.lora_drop(out)
                y = y + (F.linear(F.linear(od, self.lora_proj_A), self.lora_proj_B) * self.lora_scale)
            return y

    class SwiGLU3D(nn.Module):
        """Exact ``timm.layers.SwiGLU`` drop-in (``fc1_g``, ``fc1_x``, ``norm``, ``fc2``)."""

        def __init__(self, dim: int, hidden: int, *, scale_mlp: bool) -> None:
            super().__init__()
            self.fc1_g = nn.Linear(dim, hidden, bias=True)
            self.fc1_x = nn.Linear(dim, hidden, bias=True)
            self.norm = nn.LayerNorm(hidden) if scale_mlp else nn.Identity()
            self.fc2 = nn.Linear(hidden, dim, bias=True)

        def forward(self, x):
            return self.fc2(self.norm(F.silu(self.fc1_g(x)) * self.fc1_x(x)))

    class EvaBlock3D(nn.Module):
        def __init__(self, arch_cfg: DinoVolBackboneConfig, *, use_lora: bool) -> None:
            super().__init__()
            dim = int(arch_cfg.embed_dim)
            num_heads = int(arch_cfg.num_heads)
            head_dim = dim // num_heads
            num_prefix = 1 + int(arch_cfg.num_reg_tokens)
            self.norm1 = nn.LayerNorm(dim)
            self.attn = EvaAttention3D(
                dim,
                num_heads=num_heads,
                qkv_bias=arch_cfg.qkv_bias,
                num_prefix_tokens=num_prefix,
                lora_rank=arch_cfg.lora_rank if use_lora else 0,
                lora_alpha=arch_cfg.lora_alpha,
                lora_dropout=arch_cfg.lora_dropout,
            )
            if arch_cfg.rope_type == "mixed":
                self.rope_embed = MixedRope3D(
                    head_dim,
                    num_heads=num_heads,
                    base=arch_cfg.rope_base,
                    normalize_coords=arch_cfg.rope_normalize_coords,
                )
            else:
                self.rope_embed = None
            self.norm2 = nn.LayerNorm(dim)
            hidden = int(dim * float(arch_cfg.mlp_ratio))
            self.mlp = SwiGLU3D(dim, hidden, scale_mlp=arch_cfg.scale_mlp)

        def forward(self, x, *, rope_coords=None, shared_rope=None):
            rope = self.rope_embed.get_embed_from_coords(rope_coords) if self.rope_embed is not None else shared_rope
            x = x + self.attn(self.norm1(x), rope=rope)
            x = x + self.mlp(self.norm2(x))
            return x

    class DinoVol3DViT(nn.Module):
        def __init__(self, arch_cfg: DinoVolBackboneConfig) -> None:
            super().__init__()
            self.backbone_config = arch_cfg
            self.patch_size = tuple(int(p) for p in arch_cfg.patch_size)
            self.embed_dim = int(arch_cfg.embed_dim)
            self.num_reg_tokens = int(arch_cfg.num_reg_tokens)
            self.num_prefix_tokens = 1 + self.num_reg_tokens
            self.tap_blocks = tuple(sorted(int(b) for b in arch_cfg.tap_blocks))
            self.grad_checkpointing = bool(arch_cfg.grad_checkpointing)

            self.cls_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
            self.reg_token = (
                nn.Parameter(torch.zeros(1, self.num_reg_tokens, self.embed_dim)) if self.num_reg_tokens > 0 else None
            )
            # Retained for strict 1:1 checkpoint parity with DinoVol v2 pretrained teacher weights; never trained.
            self.mask_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim), requires_grad=False)
            self.down_projection = PatchEmbed3D(self.patch_size, arch_cfg.input_channels, self.embed_dim)

            if arch_cfg.rope_type == "axial":
                self.rope_embed = AxialRope3D(
                    self.embed_dim // arch_cfg.num_heads,
                    base=arch_cfg.rope_base,
                    normalize_coords=arch_cfg.rope_normalize_coords,
                )
            else:
                self.rope_embed = None

            lora_set = set(arch_cfg.lora_block_indices())
            self.blocks = nn.ModuleList(
                [EvaBlock3D(arch_cfg, use_lora=(i in lora_set)) for i in range(int(arch_cfg.depth))]
            )
            self.norm = nn.LayerNorm(self.embed_dim)
            self._init_weights()

        def _init_weights(self) -> None:
            for name, m in self.named_modules():
                if isinstance(m, nn.Linear):
                    nn.init.trunc_normal_(m.weight, std=0.02)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
                elif isinstance(m, nn.Conv3d):
                    nn.init.kaiming_normal_(m.weight, a=1e-2)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
            nn.init.trunc_normal_(self.cls_token, std=0.02)
            if self.reg_token is not None:
                nn.init.trunc_normal_(self.reg_token, std=0.02)
            nn.init.zeros_(self.mask_token)

        @staticmethod
        def _pad_to_patch_multiple(x, patch_size: tuple[int, int, int]):
            _, _, d, h, w = x.shape
            pd = (patch_size[0] - (d % patch_size[0])) % patch_size[0]
            ph = (patch_size[1] - (h % patch_size[1])) % patch_size[1]
            pw = (patch_size[2] - (w % patch_size[2])) % patch_size[2]
            pd_lo, pd_hi = pd // 2, pd - (pd // 2)
            ph_lo, ph_hi = ph // 2, ph - (ph // 2)
            pw_lo, pw_hi = pw // 2, pw - (pw // 2)
            if pd or ph or pw:
                # F.pad order for 5D tensor [B, C, D, H, W] is (w_lo, w_hi, h_lo, h_hi, d_lo, d_hi)
                x = F.pad(x, (pw_lo, pw_hi, ph_lo, ph_hi, pd_lo, pd_hi), mode="replicate")
            return x, (d, h, w), (pd_lo, ph_lo, pw_lo)

        def _first_trainable_block(self) -> int:
            if not self.backbone_config.freeze_backbone:
                return 0
            lora_blocks = self.backbone_config.lora_block_indices()
            if lora_blocks:
                return int(min(lora_blocks))
            return len(self.blocks)

        def _run_block(self, blk: nn.Module, x, rope_coords, shared_rope):
            if self.grad_checkpointing and x.requires_grad and torch.is_grad_enabled():
                return grad_checkpoint(
                    lambda inp: blk(inp, rope_coords=rope_coords, shared_rope=shared_rope),
                    x,
                    use_reentrant=False,
                )
            return blk(x, rope_coords=rope_coords, shared_rope=shared_rope)

        def forward_multiscale(self, x):
            """Extract multi-depth 3D patch token grids ``[(B, C, Dz, Dh, Dw), ...]`` + pad geometry."""
            x_pad, orig_dhw, pad_lo = self._pad_to_patch_multiple(x, self.patch_size)
            padded_dhw = (int(x_pad.shape[2]), int(x_pad.shape[3]), int(x_pad.shape[4]))
            grid_dhw = (
                padded_dhw[0] // self.patch_size[0],
                padded_dhw[1] // self.patch_size[1],
                padded_dhw[2] // self.patch_size[2],
            )
            bsz = int(x_pad.shape[0])
            first_trainable = self._first_trainable_block()
            tap_set = set(self.tap_blocks)
            last_idx = len(self.blocks) - 1
            tapped: dict[int, Any] = {}

            # Run fully frozen prefix (patch embed + blocks < first_trainable) under no_grad to eliminate VRAM overhead
            if first_trainable > 0:
                with torch.no_grad():
                    tokens = self.down_projection(x_pad)
                    tokens = tokens.flatten(2).transpose(1, 2).contiguous()
                    cls = self.cls_token.expand(bsz, -1, -1)
                    if self.reg_token is not None:
                        tokens = torch.cat((cls, self.reg_token.expand(bsz, -1, -1), tokens), dim=1)
                    else:
                        tokens = torch.cat((cls, tokens), dim=1)

                    if self.rope_embed is not None:
                        rope_coords = None
                        shared_rope = self.rope_embed.get_embed_from_coords(self.rope_embed.get_coords(grid_dhw))
                    else:
                        rope_coords = self.blocks[0].rope_embed.get_coords(grid_dhw)
                        shared_rope = None

                    for idx in range(min(first_trainable, len(self.blocks))):
                        tokens = self.blocks[idx](tokens, rope_coords=rope_coords, shared_rope=shared_rope)
                        if idx in tap_set:
                            t_out = self.norm(tokens) if idx == last_idx else tokens
                            tapped[idx] = t_out[:, self.num_prefix_tokens :].detach()
            else:
                tokens = self.down_projection(x_pad)
                tokens = tokens.flatten(2).transpose(1, 2).contiguous()
                cls = self.cls_token.expand(bsz, -1, -1)
                if self.reg_token is not None:
                    tokens = torch.cat((cls, self.reg_token.expand(bsz, -1, -1), tokens), dim=1)
                else:
                    tokens = torch.cat((cls, tokens), dim=1)

                if self.rope_embed is not None:
                    rope_coords = None
                    shared_rope = self.rope_embed.get_embed_from_coords(self.rope_embed.get_coords(grid_dhw))
                else:
                    rope_coords = self.blocks[0].rope_embed.get_coords(grid_dhw)
                    shared_rope = None

            for idx in range(first_trainable, len(self.blocks)):
                tokens = self._run_block(self.blocks[idx], tokens, rope_coords, shared_rope)
                if idx in tap_set:
                    t_out = self.norm(tokens) if idx == last_idx else tokens
                    tapped[idx] = t_out[:, self.num_prefix_tokens :]

            grids = []
            dz, dh, dw = grid_dhw
            for idx in self.tap_blocks:
                tok = tapped[idx]
                grids.append(tok.transpose(1, 2).reshape(bsz, self.embed_dim, dz, dh, dw).contiguous())
            return grids, {
                "orig_dhw": orig_dhw,
                "padded_dhw": padded_dhw,
                "pad_lo": pad_lo,
                "grid_dhw": grid_dhw,
            }

        def forward(self, x):
            grids, _ = self.forward_multiscale(x)
            return grids[-1]

    return DinoVol3DViT(cfg)


def load_dinovol_pretrained_weights(
    vit_model,
    checkpoint_path: Path,
    *,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """Load & firewall-verify official ``scrollprize/dinovol`` v2 teacher backbone weights strictly."""
    import torch

    path = Path(checkpoint_path).resolve()
    validate_dinovol_backbone_firewall(str(path), expected_sha256=expected_sha256)
    observed = _sha256_file(path)
    if expected_sha256 is not None and observed != str(expected_sha256).strip().lower():
        raise RuntimeError(f"DinoVol backbone hash {observed} != pinned {expected_sha256}")
    validate_dinovol_backbone_firewall(str(path), expected_sha256=observed)

    # Official DinoVol checkpoints embed plain Python config dicts alongside teacher tensors;
    # inspect config against the holdout firewall before copying any weight into the model.
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, Mapping):
        raise TypeError(f"DinoVol checkpoint must be a mapping, got {type(payload).__name__}")
    raw_cfg = payload.get("config")
    if isinstance(raw_cfg, Mapping):
        validate_dinovol_backbone_firewall(str(path), expected_sha256=observed, embedded_config=raw_cfg)

    raw_teacher = payload.get("teacher")
    if not isinstance(raw_teacher, Mapping):
        raw_teacher = payload.get("evaluation_backbone") or payload.get("backbone") or payload.get("model")
    if not isinstance(raw_teacher, Mapping):
        raise TypeError(f"DinoVol checkpoint missing teacher/backbone weights: keys={list(payload.keys())[:10]}")

    # Support both slim teacher_backbone.pt (`teacher['backbone.*']`) and full checkpoint (`teacher['backbone']`)
    if isinstance(raw_teacher.get("backbone"), Mapping):
        source_sd = raw_teacher["backbone"]
    else:
        source_sd = raw_teacher

    cleaned: dict[str, Any] = {}
    ignored_head_keys = 0
    for k, v in source_sd.items():
        ks = str(k).removeprefix("module.")
        if ks.startswith("backbone."):
            ks = ks.removeprefix("backbone.")
        elif any(ks.startswith(p) for p in ("dino_head.", "ibot_head.", "contrastive_head.", "dense_head.", "region_head.")):
            ignored_head_keys += 1
            continue
        cleaned[ks] = v.detach().float() if hasattr(v, "detach") else v

    # Strictly verify 100% of non-LoRA backbone keys match; LoRA parameters remain at their clean init
    model_keys = set(vit_model.state_dict().keys())
    lora_keys = {k for k in model_keys if ".lora_" in k}
    expected_base_keys = model_keys - lora_keys
    provided_keys = set(cleaned.keys())
    missing_base = sorted(expected_base_keys - provided_keys)
    unexpected = sorted(provided_keys - expected_base_keys)
    if missing_base or unexpected:
        raise ValueError(
            f"DinoVol backbone state_dict mismatch: missing={missing_base[:8]} ({len(missing_base)}), "
            f"unexpected={unexpected[:8]} ({len(unexpected)})"
        )
    vit_model.load_state_dict(cleaned, strict=False)
    return {
        "path": str(path),
        "sha256": observed,
        "loaded_tensors": len(cleaned),
        "ignored_head_keys": ignored_head_keys,
        "lora_tensors_preserved": len(lora_keys),
        "step": payload.get("step"),
    }


def _align_dino_grid_to_stage(feat, meta: Mapping[str, Any], target_dhw: tuple[int, int, int]):
    """Pad-aware trilinear alignment of 3D DinoVol grid ``(B, C, Dz, Dh, Dw)`` to CNN stage ``(Ds, Hs, Ws)``."""
    import torch.nn.functional as F

    orig_d, orig_h, orig_w = (int(v) for v in meta["orig_dhw"])
    pad_d, pad_h, pad_w = (int(v) for v in meta["padded_dhw"])
    pd_lo, ph_lo, pw_lo = (int(v) for v in meta["pad_lo"])
    ds, hs, ws = (int(target_dhw[0]), int(target_dhw[1]), int(target_dhw[2]))

    # Exact voxel-center alignment along Z (Full-3D CNN always preserves Ds == orig_d)
    up_d = pad_d if ds == orig_d else max(ds, round(ds * pad_d / max(1, orig_d)))
    up_h = hs if pad_h == orig_h else max(hs, round(hs * pad_h / max(1, orig_h)))
    up_w = ws if pad_w == orig_w else max(ws, round(ws * pad_w / max(1, orig_w)))
    aligned = F.interpolate(feat, size=(up_d, up_h, up_w), mode="trilinear", align_corners=False)

    z0 = pd_lo if ds == orig_d else round(pd_lo * up_d / max(1, pad_d))
    y0 = 0 if pad_h == orig_h else round(ph_lo * up_h / max(1, pad_h))
    x0 = 0 if pad_w == orig_w else round(pw_lo * up_w / max(1, pad_w))
    z0 = min(max(0, z0), max(0, up_d - ds))
    y0 = min(max(0, y0), max(0, up_h - hs))
    x0 = min(max(0, x0), max(0, up_w - ws))
    return aligned[:, :, z0 : z0 + ds, y0 : y0 + hs, x0 : x0 + ws]


def build_dinovol_full3d_resunet(config: DinoVolFull3DConfig | None = None):
    """Build ``DinoVolFull3DResUNet`` fusing multi-scale 3D DinoVol ViT tokens into ``Full3DGroupNormResUNet``."""
    import torch
    import torch.nn.functional as F
    from torch import nn
    from torch.utils.checkpoint import checkpoint as grad_checkpoint

    cfg = config if config is not None else DinoVolFull3DConfig()
    cfg.validate()
    ResBlock3D, DepthAttentionCollapse = _make_full3d_building_blocks()

    class GatedFiLMFusion3D(nn.Module):
        """Gated multiplicative FiLM + additive 3D residual injection from DinoVol into a CNN stage."""

        def __init__(self, fusion_dim: int, stage_channels: int, *, max_groups: int = 32) -> None:
            super().__init__()
            gn_c = choose_group_norm_groups(stage_channels, max_groups)
            self.proj_add = nn.Sequential(
                nn.Conv3d(fusion_dim, stage_channels, kernel_size=1, bias=False),
                nn.GroupNorm(gn_c, stage_channels),
                nn.SiLU(inplace=True),
                nn.Conv3d(stage_channels, stage_channels, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(gn_c, stage_channels),
            )
            self.proj_film = nn.Conv3d(fusion_dim, stage_channels, kernel_size=1, bias=True)
            # Small non-zero gates (0.05) give smooth near-CNN startup while ensuring non-zero step-1 gradients everywhere
            self.alpha = nn.Parameter(torch.full((1, stage_channels, 1, 1, 1), 0.05))
            self.beta = nn.Parameter(torch.full((1, stage_channels, 1, 1, 1), 0.05))

        def forward(self, h_cnn, dino_aligned):
            film = torch.tanh(self.proj_film(dino_aligned))
            add = self.proj_add(dino_aligned)
            return h_cnn * (1.0 + self.beta * film) + self.alpha * add

    class DinoVolFull3DResUNet(nn.Module):
        def __init__(self, arch_cfg: DinoVolFull3DConfig) -> None:
            super().__init__()
            self.arch_config = arch_cfg
            self.unet_config = arch_cfg.unet
            self.dinovol_config = arch_cfg.dinovol
            self.input_depth = int(arch_cfg.unet.input_depth)
            self.grad_checkpointing = bool(arch_cfg.unet.grad_checkpointing)

            # 1. Self-contained 3D DinoVol ViT backbone
            self.dinovol = build_dinovol_3d_vit(arch_cfg.dinovol)
            n_taps = len(arch_cfg.dinovol.tap_blocks)
            mg = int(arch_cfg.unet.max_gn_groups)
            self.dino_tap_norms = nn.ModuleList(
                [nn.GroupNorm(1, arch_cfg.dinovol.embed_dim) for _ in range(n_taps)]
            )
            self.dino_adapter = nn.Sequential(
                nn.Conv3d(n_taps * arch_cfg.dinovol.embed_dim, arch_cfg.fusion_dim, kernel_size=1, bias=False),
                nn.GroupNorm(choose_group_norm_groups(arch_cfg.fusion_dim, mg), arch_cfg.fusion_dim),
                nn.SiLU(inplace=True),
            )

            # 2. Full-3D GroupNorm ResUNet backbone + gated multi-scale FiLM fusion hooks
            widths = list(arch_cfg.unet.widths)
            blocks = list(arch_cfg.unet.blocks_per_stage)
            drops = list(arch_cfg.unet.dropout_per_stage)
            self.fusion_stage_set = frozenset(int(s) for s in arch_cfg.fusion_stages)

            self.stem = nn.Sequential(
                nn.Conv3d(arch_cfg.unet.in_channels, widths[0], kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(choose_group_norm_groups(widths[0], mg), widths[0]),
                nn.SiLU(inplace=True),
            )

            enc_stages: list[nn.Module] = []
            prev_c = widths[0]
            for idx, (w_c, n_blk, drop_p) in enumerate(zip(widths, blocks, drops, strict=True)):
                stride = (1, 1, 1) if idx == 0 else (1, 2, 2)
                stage_blocks = [
                    ResBlock3D(
                        prev_c if j == 0 else w_c,
                        w_c,
                        stride=stride if j == 0 else (1, 1, 1),
                        dropout=drop_p,
                        max_groups=mg,
                    )
                    for j in range(n_blk)
                ]
                enc_stages.append(nn.Sequential(*stage_blocks))
                prev_c = w_c
            self.encoder_stages = nn.ModuleList(enc_stages)

            self.dino_fusions = nn.ModuleDict(
                {
                    str(s): GatedFiLMFusion3D(arch_cfg.fusion_dim, widths[s], max_groups=mg)
                    for s in sorted(self.fusion_stage_set)
                }
            )

            dec_projs: list[nn.Module] = []
            dec_stages: list[nn.Module] = []
            for idx in range(len(widths) - 1, 0, -1):
                in_up = widths[idx]
                skip_c = widths[idx - 1]
                dec_projs.append(
                    nn.Sequential(
                        nn.Conv3d(in_up + skip_c, skip_c, kernel_size=1, bias=False),
                        nn.GroupNorm(choose_group_norm_groups(skip_c, mg), skip_c),
                        nn.SiLU(inplace=True),
                    )
                )
                dec_stages.append(
                    ResBlock3D(
                        skip_c,
                        skip_c,
                        stride=(1, 1, 1),
                        dropout=drops[idx - 1] * 0.5,
                        max_groups=mg,
                    )
                )
            self.decoder_projections = nn.ModuleList(dec_projs)
            self.decoder_stages = nn.ModuleList(dec_stages)

            self.depth_collapse = DepthAttentionCollapse(
                widths[0],
                out_channels=arch_cfg.unet.out_channels,
                aux_fiber_channels=arch_cfg.unet.aux_fiber_channels,
            )
            self._init_cnn_and_fusion_weights()
            self.apply_freeze_policy()

        def _init_cnn_and_fusion_weights(self) -> None:
            for name, mod in self.named_modules():
                if name == "dinovol" or name.startswith("dinovol."):
                    continue
                if isinstance(mod, nn.Conv3d):
                    nn.init.kaiming_normal_(mod.weight, mode="fan_out", nonlinearity="relu")
                    if mod.bias is not None:
                        nn.init.zeros_(mod.bias)
                elif isinstance(mod, nn.GroupNorm):
                    if mod.weight is not None:
                        nn.init.ones_(mod.weight)
                    if mod.bias is not None:
                        nn.init.zeros_(mod.bias)
            nn.init.constant_(self.depth_collapse.ink_head_3d.bias, -2.0)

        def apply_freeze_policy(self) -> None:
            """Apply DinoVol freeze + LoRA policy without ever leaving unused ``mask_token`` trainable."""
            freeze_dino = bool(self.dinovol_config.freeze_backbone)
            for name, p in self.named_parameters():
                if name == "dinovol.mask_token":
                    p.requires_grad = False
                elif name.startswith("dinovol."):
                    if freeze_dino:
                        p.requires_grad = ".lora_" in name
                    else:
                        p.requires_grad = True
                else:
                    p.requires_grad = True
            if freeze_dino:
                self.dinovol.eval()

        def train(self, mode: bool = True):
            super().train(mode)
            if bool(self.dinovol_config.freeze_backbone):
                self.dinovol.eval()
                if mode and int(self.dinovol_config.lora_rank) > 0:
                    for blk in self.dinovol.blocks:
                        if blk.attn.lora_drop is not None:
                            blk.attn.lora_drop.train(True)
            return self

        def _run_stage(self, module: nn.Module, x):
            if self.grad_checkpointing and self.training and x.requires_grad:
                return grad_checkpoint(module, x, use_reentrant=False)
            return module(x)

        def forward(self, image, *, return_aux: bool = False):
            if image.ndim != 5 or image.shape[1] != self.unet_config.in_channels:
                raise ValueError(
                    f"expected [B, {self.unet_config.in_channels}, D, H, W], got {tuple(image.shape)}"
                )
            # 1. Extract multi-scale 3D DinoVol scroll-physics token grids
            dino_grids, dino_meta = self.dinovol.forward_multiscale(image)
            normed_grids = [norm(g) for norm, g in zip(self.dino_tap_norms, dino_grids, strict=True)]
            dino_fused = self.dino_adapter(torch.cat(normed_grids, dim=1))

            # 2. Full-3D GroupNorm ResUNet encoder with multi-scale FiLM + residual DinoVol injection
            x = self.stem(image)
            skips = []
            for idx, stage in enumerate(self.encoder_stages):
                x = self._run_stage(stage, x)
                if idx in self.fusion_stage_set:
                    d_aligned = _align_dino_grid_to_stage(
                        dino_fused, dino_meta, (int(x.shape[2]), int(x.shape[3]), int(x.shape[4]))
                    )
                    x = self.dino_fusions[str(idx)](x, d_aligned)
                skips.append(x)

            # 3. Full-3D decoder + Hecate DepthAttentionCollapse
            x = skips[-1]
            for i, (proj, dec_stage) in enumerate(zip(self.decoder_projections, self.decoder_stages, strict=True)):
                skip = skips[-(i + 2)]
                if x.shape[2:] != skip.shape[2:]:
                    x = F.interpolate(x, size=skip.shape[2:], mode="trilinear", align_corners=False)
                x = torch.cat([x, skip], dim=1)
                x = self._run_stage(proj, x)
                x = self._run_stage(dec_stage, x)

            logits_2d, logits_3d, weights, fiber_logits_2d = self.depth_collapse(x)
            if return_aux:
                return {
                    "logits": logits_2d,
                    "logits_3d": logits_3d,
                    "depth_weights": weights,
                    "fiber_logits": fiber_logits_2d,
                    "dino_grid_shape": tuple(dino_meta["grid_dhw"]),
                }
            return logits_2d

    return DinoVolFull3DResUNet(cfg)


def is_dinovol_frozen_base_key(key: str) -> bool:
    """True for frozen base DinoVol ViT state keys (excluded from slim external-pinned checkpoints/EMA)."""
    return key.startswith("dinovol.") and ".lora_" not in key


def extract_checkpoint_state_dict(model, *, external_pinned_dinovol: bool = False) -> dict[str, Any]:
    """Return detached CPU float state_dict (omitting frozen base DinoVol weights when externally pinned)."""
    state = model.state_dict()
    if external_pinned_dinovol:
        return {k: v.detach().float().cpu() for k, v in state.items() if not is_dinovol_frozen_base_key(k)}
    return {k: v.detach().float().cpu() for k, v in state.items()}


def _select_container(payload: Any, *, prefer_container: str | None = None) -> tuple[str, dict[str, Any]]:
    if not isinstance(payload, dict) or not payload:
        raise ValueError("checkpoint must be a non-empty mapping")
    if prefer_container is not None:
        if isinstance(payload.get(prefer_container), dict) and payload[prefer_container]:
            return prefer_container, payload[prefer_container]
        raise ValueError(f"checkpoint missing requested weight container {prefer_container!r}")
    for name in WEIGHT_CONTAINERS:
        if isinstance(payload.get(name), dict) and payload[name]:
            return name, payload[name]
    raise ValueError(f"checkpoint has no model state; expected one of {WEIGHT_CONTAINERS}")


# ------------------------------------------------------------------------------------------
# Coupled H1: Local-3D (128^2) x Mesoscopic-2.5D (384^2) AMP-Safe Multiplicative Conjunction
# ------------------------------------------------------------------------------------------

COUPLED_H1_CONTEXT_KINDS = frozenset({"villa_unet", "scratch_context1"})


@dataclass(frozen=True)
class CoupledH1Config:
    """Architecture config for ``coupled_h1`` (Local-3D core x Wider-Context 2.5D conjunction).

    Supports two clean context backbones without touching frozen ``diverse_models.py``:
      - ``context_kind="villa_unet"``: wraps a ``villa_reader.Local3DStem2DUNet`` (e.g. warm-started
        from ``r3_q4_v1_s250`` or ``argus_q4_v2_s250``) as the wider-context branch ``b``.
      - ``context_kind="scratch_context1"``: exact compact 6-stage GroupNorm 2.5D U-Net for strict
        zero-pretrained-ancestry LOSO pilots.

    During full-tile inference (``center_only=False``), ``local`` runs in batched ``core_size x core_size``
    sub-blocks (e.g. ``3x3`` ``128x128`` tiles inside a ``384x384`` patch), preserving exact training
    GroupNorm spatial statistics while emitting full ``[B, 1, H, W]`` drop-in logits at ~1.05x context speed.
    """

    input_depth: int = 17
    core_size: int = 128
    context_kind: str = "villa_unet"
    context_arch: dict[str, Any] | None = None
    context_widths: tuple[int, ...] = (8, 12, 16, 24, 32, 32)
    local_widths: tuple[int, int, int] = (16, 24, 32)
    local_norm_groups: int = 4
    grad_checkpointing: bool = False

    def __post_init__(self) -> None:
        if int(self.input_depth) < 1:
            raise ValueError(f"input_depth must be >= 1, got {self.input_depth!r}")
        if int(self.core_size) < 16 or int(self.core_size) % 4 != 0:
            raise ValueError(f"core_size must be >= 16 and divisible by 4, got {self.core_size!r}")
        kind = str(self.context_kind).strip().lower()
        if kind not in COUPLED_H1_CONTEXT_KINDS:
            raise ValueError(f"context_kind must be in {sorted(COUPLED_H1_CONTEXT_KINDS)}, got {self.context_kind!r}")
        if len(self.local_widths) != 3 or any(int(w) <= 0 for w in self.local_widths):
            raise ValueError(f"local_widths must have 3 positive ints, got {self.local_widths!r}")
        if int(self.local_norm_groups) <= 0:
            raise ValueError(f"local_norm_groups must be > 0, got {self.local_norm_groups!r}")
        if any(int(w) % int(self.local_norm_groups) != 0 for w in self.local_widths):
            raise ValueError(
                f"every local_widths entry {self.local_widths!r} must be divisible by "
                f"local_norm_groups={self.local_norm_groups}"
            )
        if kind == "scratch_context1":
            if len(self.context_widths) < 2 or any(int(w) <= 0 for w in self.context_widths):
                raise ValueError(f"context_widths must have >= 2 positive ints, got {self.context_widths!r}")
            if any(int(w) % 4 != 0 for w in self.context_widths):
                raise ValueError(f"context_widths {self.context_widths!r} must be divisible by 4 for GroupNorm(4)")

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_depth": int(self.input_depth),
            "core_size": int(self.core_size),
            "context_kind": str(self.context_kind).strip().lower(),
            "context_arch": copy.deepcopy(self.context_arch) if self.context_arch is not None else None,
            "context_widths": [int(w) for w in self.context_widths],
            "local_widths": [int(w) for w in self.local_widths],
            "local_norm_groups": int(self.local_norm_groups),
            "grad_checkpointing": bool(self.grad_checkpointing),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CoupledH1Config:
        raw_lw = data.get("local_widths", (16, 24, 32))
        lw = tuple(int(v) for v in raw_lw)
        if len(lw) != 3:
            raise ValueError(f"local_widths must have 3 values, got {raw_lw!r}")
        raw_cw = data.get("context_widths", (8, 12, 16, 24, 32, 32))
        cw = tuple(int(v) for v in raw_cw)
        raw_ca = data.get("context_arch")
        return cls(
            input_depth=int(data.get("input_depth", 17)),
            core_size=int(data.get("core_size", 128)),
            context_kind=str(data.get("context_kind", "villa_unet")).strip().lower(),
            context_arch=copy.deepcopy(dict(raw_ca)) if isinstance(raw_ca, Mapping) else None,
            context_widths=cw,
            local_widths=(lw[0], lw[1], lw[2]),
            local_norm_groups=int(data.get("local_norm_groups", 4)),
            grad_checkpointing=bool(data.get("grad_checkpointing", False)),
        )


def coupled_h1_fuse_logits(local_logits, context_logits):
    """Exact AMP-safe fp32 conjunction logit ``z = a + b - LSE(0, a, b)`` satisfying ``sigmoid(z) == sigmoid(a)*sigmoid(b)``."""
    import torch

    a = local_logits.float()
    b = context_logits.float()
    return a + b - torch.stack((torch.zeros_like(a), a, b), dim=0).logsumexp(dim=0)


def coupled_h1_center_crop(tensor, side: int):
    """Extract centered ``side x side`` spatial crop from ``[..., H, W]``."""
    h, w = int(tensor.shape[-2]), int(tensor.shape[-1])
    s = int(side)
    if s > h or s > w:
        raise ValueError(f"center crop side {s} exceeds tensor spatial size {(h, w)}")
    r0 = (h - s) // 2
    c0 = (w - s) // 2
    return tensor[..., r0 : r0 + s, c0 : c0 + s]


def build_coupled_h1_model(
    cfg: CoupledH1Config,
    *,
    context_module=None,
):
    """Build ``CoupledH1Model`` (lazy ``torch`` import)."""
    import torch
    import torch.nn.functional as F
    from torch import nn
    from torch.utils.checkpoint import checkpoint as grad_ckpt

    class ScratchContext1(nn.Module):
        def __init__(self, depth: int, widths: tuple[int, ...]):
            super().__init__()
            self.input_depth = int(depth)
            self.enc = nn.ModuleList()
            self.dec = nn.ModuleList()
            c = self.input_depth
            for w in widths:
                self.enc.append(
                    nn.Sequential(
                        nn.Conv2d(c, w, 3, stride=2, padding=1),
                        nn.GroupNorm(4, w),
                        nn.SiLU(),
                        nn.Conv2d(w, w, 3, stride=1, padding=1),
                        nn.GroupNorm(4, w),
                        nn.SiLU(),
                    )
                )
                c = w
            for i in range(len(widths) - 2, -1, -1):
                self.dec.append(
                    nn.Sequential(
                        nn.Conv2d(widths[i + 1] + widths[i], widths[i], 3, padding=1),
                        nn.SiLU(),
                    )
                )
            self.head = nn.Conv2d(widths[0], 1, 1)

        def forward(self, image):
            if image.ndim != 5 or image.shape[1] != 1 or image.shape[2] != self.input_depth:
                raise ValueError(f"expected [B, 1, {self.input_depth}, Y, X], got {tuple(image.shape)}")
            x = image[:, 0]
            levels = []
            h = x
            for layer in self.enc:
                h = layer(h)
                levels.append(h)
            for layer, skip in zip(self.dec, levels[-2::-1], strict=True):
                up = F.interpolate(h, size=skip.shape[-2:], mode="bilinear", align_corners=False)
                h = layer(torch.cat((up, skip), dim=1))
            return F.interpolate(self.head(h), size=x.shape[-2:], mode="bilinear", align_corners=False)

    w0, w1, w2 = (int(v) for v in cfg.local_widths)
    gn = int(cfg.local_norm_groups)
    depth = int(cfg.input_depth)
    core = int(cfg.core_size)

    if cfg.context_kind == "villa_unet":
        if context_module is None:
            raise ValueError("context_module is required when cfg.context_kind == 'villa_unet'")
        ctx = context_module
    else:
        ctx = ScratchContext1(depth=depth, widths=tuple(int(w) for w in cfg.context_widths))

    class CoupledH1Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.arch_config = cfg
            self.input_depth = depth
            self.core_size = core
            self.grad_checkpointing = bool(cfg.grad_checkpointing)
            self.context = ctx
            self.local = nn.Sequential(
                nn.Conv3d(1, w0, 3, padding=1),
                nn.GroupNorm(gn, w0),
                nn.SiLU(),
                nn.Conv3d(w0, w1, 3, stride=(1, 2, 2), padding=1),
                nn.GroupNorm(gn, w1),
                nn.SiLU(),
                nn.Conv3d(w1, w2, 3, stride=(1, 2, 2), padding=1),
                nn.GroupNorm(gn, w2),
                nn.SiLU(),
                nn.Conv3d(w2, w2, (1, 5, 5), padding=(0, 4, 4), dilation=(1, 2, 2)),
                nn.SiLU(),
                nn.Conv3d(w2, w2, (1, 5, 5), padding=(0, 4, 4), dilation=(1, 2, 2)),
                nn.SiLU(),
                nn.Conv3d(w2, 1, (depth, 1, 1)),
            )

        def forward_context(self, image):
            if self.grad_checkpointing and self.training:
                return grad_ckpt(self.context, image, use_reentrant=False)
            return self.context(image)

        def forward_local_block(self, x_block):
            h, w = int(x_block.shape[-2]), int(x_block.shape[-1])
            out = self.local(x_block).squeeze(2)
            return F.interpolate(out, size=(h, w), mode="bilinear", align_corners=False)

        def forward_local_tiled(self, image):
            bsz, _, dep, h, w = image.shape
            c = self.core_size
            pad_h = (c - (h % c)) % c
            pad_w = (c - (w % c)) % c
            pad_top = pad_h // 2
            pad_bot = pad_h - pad_top
            pad_left = pad_w // 2
            pad_right = pad_w - pad_left
            work = (
                F.pad(image, (pad_left, pad_right, pad_top, pad_bot, 0, 0), mode="replicate")
                if (pad_h or pad_w)
                else image
            )
            ph, pw = int(work.shape[-2]), int(work.shape[-1])
            gh, gw = ph // c, pw // c
            # [B, 1, D, gh, c, gw, c] -> [B*gh*gw, 1, D, c, c] so every block shares exact training GroupNorm size
            blocks = (
                work.reshape(bsz, 1, dep, gh, c, gw, c)
                .permute(0, 3, 5, 1, 2, 4, 6)
                .reshape(bsz * gh * gw, 1, dep, c, c)
            )
            loc_blocks = self.forward_local_block(blocks)
            loc_full = (
                loc_blocks.reshape(bsz, gh, gw, 1, c, c)
                .permute(0, 3, 1, 4, 2, 5)
                .reshape(bsz, 1, ph, pw)
            )
            if pad_h or pad_w:
                loc_full = loc_full[..., pad_top : pad_top + h, pad_left : pad_left + w]
            return loc_full

        def forward(
            self,
            image,
            *,
            return_branches: bool = False,
            center_only: bool = False,
            branch: str = "fused",
        ):
            if image.ndim != 5 or image.shape[1] != 1 or image.shape[2] != self.input_depth:
                raise ValueError(f"expected [B, 1, {self.input_depth}, Y, X], got {tuple(image.shape)}")
            br = str(branch).strip().lower()
            if br not in {"fused", "local", "context"}:
                raise ValueError(f"branch must be 'fused', 'local', or 'context', got {branch!r}")

            if center_only:
                x_core = coupled_h1_center_crop(image, self.core_size)
                a = self.forward_local_block(x_core).float()
                b_full = self.forward_context(image)
                b = coupled_h1_center_crop(b_full, self.core_size).float()
                z = coupled_h1_fuse_logits(a, b)
                if return_branches:
                    return {
                        "logits": z,
                        "local_logits": a,
                        "context_logits": b,
                        "context_full_logits": b_full,
                    }
                return z if br == "fused" else (a if br == "local" else b)

            if not return_branches:
                if br == "local":
                    return self.forward_local_tiled(image).float()
                if br == "context":
                    return self.forward_context(image).float()
            a = self.forward_local_tiled(image).float()
            b = self.forward_context(image).float()
            z = coupled_h1_fuse_logits(a, b)
            if return_branches:
                return {"logits": z, "local_logits": a, "context_logits": b}
            return z

    return CoupledH1Model()


def export_full3d_checkpoint(
    model,
    export_path: Path,
    *,
    step: int,
    patch_size: int = 128,
    training_meta: dict[str, Any] | None = None,
    ema_state: dict[str, Any] | None = None,
    verify_reload: bool = True,
    dinovol_backbone_path: Path | None = None,
    canonical_z_center: bool = False,
    canonical_z_target_offset: int = -2,
) -> dict[str, Any]:
    """Export a ``weights_only=True``-safe ``full3d_gn_resunet``, ``dinovol_full3d``, or ``coupled_h1`` checkpoint."""
    import torch

    export_path = Path(export_path)
    export_path.parent.mkdir(parents=True, exist_ok=True)
    arch_cfg = model.arch_config
    is_dinovol = isinstance(arch_cfg, DinoVolFull3DConfig)
    is_coupled_h1 = isinstance(arch_cfg, CoupledH1Config)

    if is_dinovol:
        dino_cfg = arch_cfg.dinovol
        use_external_pinned = bool(
            dino_cfg.freeze_backbone
            and dinovol_backbone_path is not None
            and dino_cfg.backbone_sha256 is not None
        )
        backbone_state_mode = "external_pinned" if use_external_pinned else "embedded"
        model_state = extract_checkpoint_state_dict(model, external_pinned_dinovol=use_external_pinned)
        model_type = MODEL_TYPE_DINOVOL_FULL3D
        input_depth = int(arch_cfg.unet.input_depth)
    elif is_coupled_h1:
        use_external_pinned = False
        backbone_state_mode = None
        model_state = {k: v.detach().float().cpu() for k, v in model.state_dict().items()}
        model_type = MODEL_TYPE_COUPLED_H1
        input_depth = int(arch_cfg.input_depth)
    else:
        use_external_pinned = False
        backbone_state_mode = None
        model_state = {k: v.detach().float().cpu() for k, v in model.state_dict().items()}
        model_type = MODEL_TYPE_FULL3D_GN_RESUNET
        input_depth = int(arch_cfg.input_depth)

    img_norm: dict[str, Any] = {
        "mode": "robust_mad",
        "percentile_lower": 1.0,
        "percentile_upper": 99.0,
    }
    if canonical_z_center:
        img_norm["canonical_z_center"] = True
        img_norm["canonical_z_target_offset"] = int(canonical_z_target_offset)

    cfg: dict[str, Any] = {
        "model_type": model_type,
        "crop_size": [input_depth, int(patch_size), int(patch_size)],
        "image_normalization": img_norm,
        "arch": arch_cfg.to_dict(),
    }
    if is_dinovol:
        cfg["dinovol_backbone_state_mode"] = backbone_state_mode
    if training_meta is not None:
        cfg["vesuvius_lab_training"] = json.loads(json.dumps(training_meta, default=str))

    payload: dict[str, Any] = {
        "model": model_state,
        "config": cfg,
        "step": int(step),
    }
    if ema_state is not None:
        if use_external_pinned:
            payload["ema_model"] = {
                k: v.detach().float().cpu() for k, v in ema_state.items() if not is_dinovol_frozen_base_key(k)
            }
        else:
            payload["ema_model"] = {k: v.detach().float().cpu() for k, v in ema_state.items()}

    tmp = export_path.with_suffix(".pth.tmp")
    torch.save(payload, tmp)
    tmp.replace(export_path)
    digest = _sha256_file(export_path)

    reload_info: dict[str, Any] = {"verified": False}
    if verify_reload:
        reloaded = load_full3d_model(
            export_path,
            expected_sha256=digest,
            device="cpu",
            backbone_path=dinovol_backbone_path,
        )
        reload_info = {
            "verified": True,
            "container": reloaded["container"],
            "patch": reloaded["patch"],
            "depth": reloaded["depth"],
            "aliases_ignored": 0,
            "arch": reloaded["arch"],
            "family": reloaded["family"],
        }
        if is_dinovol:
            reload_info["dinovol_backbone_state_mode"] = backbone_state_mode
    return {
        "path": str(export_path),
        "sha256": digest,
        "size_bytes": export_path.stat().st_size,
        "full3d_reload": reload_info,
        "villa_reader_reload": reload_info,
    }


def load_full3d_model(
    checkpoint: Path,
    expected_sha256: str | None = None,
    *,
    device: str = "cpu",
    prefer_container: str | None = None,
    grad_checkpointing: bool = False,
    backbone_cache_dir: Path | None = None,
    backbone_path: Path | None = None,
    allow_backbone_download: bool = False,
) -> dict[str, Any]:
    """Load & SHA-256-verify a ``full3d_gn_resunet``, ``dinovol_full3d``, or ``coupled_h1`` checkpoint."""
    import torch

    path = Path(checkpoint)
    observed = _sha256_file(path)
    if expected_sha256 is not None:
        expected_norm = str(expected_sha256).strip().lower()
        if observed != expected_norm:
            raise RuntimeError(f"checkpoint hash {observed} != pinned {expected_norm}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    cfg = payload.get("config", {})
    model_type = cfg.get("model_type")
    if model_type not in FULL3D_MODEL_TYPES:
        raise ValueError(f"expected model_type in {sorted(FULL3D_MODEL_TYPES)}, got {model_type!r}")
    container, state = _select_container(payload, prefer_container=prefer_container)
    img_norm = cfg.get("image_normalization") if isinstance(cfg, Mapping) else None
    canon_z_center = bool(img_norm.get("canonical_z_center", False)) if isinstance(img_norm, Mapping) else False
    canon_z_offset = int(img_norm.get("canonical_z_target_offset", -2)) if isinstance(img_norm, Mapping) else -2

    if model_type == MODEL_TYPE_COUPLED_H1:
        arch_dict = copy.deepcopy(dict(cfg.get("arch") or {}))
        arch_dict["grad_checkpointing"] = bool(grad_checkpointing)
        arch_cfg_h1 = CoupledH1Config.from_dict(arch_dict)
        crop_z, crop_y, crop_x = (int(v) for v in cfg.get("crop_size", [arch_cfg_h1.input_depth, 384, 384]))
        if crop_y != crop_x:
            raise ValueError(f"square patches only, got {cfg.get('crop_size')}")
        ctx_module = None
        if arch_cfg_h1.context_kind == "villa_unet":
            from . import villa_reader as vr

            ctx_prefix = "context."
            ctx_state = {
                k[len(ctx_prefix) :]: v for k, v in state.items() if k.startswith(ctx_prefix)
            }
            if not ctx_state:
                raise ValueError(f"coupled_h1 villa_unet checkpoint {path} missing 'context.*' tensors")
            ctx_module, inferred_ctx_arch = vr._build_ink_model(ctx_state, crop_z)
            arch_cfg_h1 = CoupledH1Config(
                input_depth=crop_z,
                core_size=arch_cfg_h1.core_size,
                context_kind="villa_unet",
                context_arch=inferred_ctx_arch,
                context_widths=arch_cfg_h1.context_widths,
                local_widths=arch_cfg_h1.local_widths,
                local_norm_groups=arch_cfg_h1.local_norm_groups,
                grad_checkpointing=bool(grad_checkpointing),
            )
        model = build_coupled_h1_model(arch_cfg_h1, context_module=ctx_module)
        model.load_state_dict({k: v.float() for k, v in state.items()}, strict=True)
        model = model.float().eval().to(device)
        return {
            "model": model,
            "family": MODEL_TYPE_COUPLED_H1,
            "patch": crop_y,
            "depth": crop_z,
            "container": container,
            "arch": arch_cfg_h1.to_dict(),
            "sha256": observed,
            "step": payload.get("step"),
            "aliases_ignored": 0,
            "checkpoint_path": str(path),
            "raw_config": copy.deepcopy(cfg),
            "canonical_z_center": canon_z_center,
            "canonical_z_target_offset": canon_z_offset,
        }

    if model_type == MODEL_TYPE_DINOVOL_FULL3D:
        arch_dict = copy.deepcopy(dict(cfg.get("arch") or {}))
        unet_dict = dict(arch_dict.get("unet") or {})
        dino_dict = dict(arch_dict.get("dinovol") or {})
        unet_dict["grad_checkpointing"] = bool(grad_checkpointing)
        dino_dict["grad_checkpointing"] = bool(grad_checkpointing)
        arch_dict["unet"] = unet_dict
        arch_dict["dinovol"] = dino_dict
        arch_cfg = DinoVolFull3DConfig.from_dict(arch_dict)
        validate_dinovol_backbone_firewall(
            arch_cfg.dinovol.backbone_spec,
            expected_sha256=arch_cfg.dinovol.backbone_sha256,
            extra_texts=[arch_cfg.dinovol.backbone_repo or "", arch_cfg.dinovol.backbone_filename or ""],
        )
        crop_z, crop_y, crop_x = (int(v) for v in cfg.get("crop_size", [arch_cfg.unet.input_depth, 128, 128]))
        if crop_y != crop_x:
            raise ValueError(f"square patches only, got {cfg.get('crop_size')}")

        model = build_dinovol_full3d_resunet(arch_cfg)
        state_mode = str(cfg.get("dinovol_backbone_state_mode", "embedded"))
        loaded_backbone_info: dict[str, Any] | None = None
        if state_mode == "external_pinned":
            if backbone_path is not None:
                resolved_bb = Path(backbone_path).resolve()
                bb_sha = arch_cfg.dinovol.backbone_sha256
            else:
                resolved_bb, bb_sha, _ = resolve_dinovol_backbone_path(
                    arch_cfg.dinovol.backbone_spec,
                    cache_dir=backbone_cache_dir,
                    allow_download=allow_backbone_download,
                )
            if resolved_bb is None:
                raise FileNotFoundError(
                    f"Checkpoint {path} uses external_pinned DinoVol backbone {arch_cfg.dinovol.backbone_spec!r}; "
                    "pass backbone_path or backbone_cache_dir."
                )
            loaded_backbone_info = load_dinovol_pretrained_weights(
                model.dinovol, resolved_bb, expected_sha256=bb_sha
            )
            # Verify strict coverage: frozen base keys + saved keys == full model keys
            all_keys = set(model.state_dict().keys())
            frozen_base = {k for k in all_keys if is_dinovol_frozen_base_key(k)}
            expected_saved = all_keys - frozen_base
            provided_saved = set(state.keys())
            missing = sorted(expected_saved - provided_saved)
            unexpected = sorted(provided_saved - expected_saved)
            if missing or unexpected:
                raise ValueError(
                    f"dinovol_full3d external_pinned state mismatch: missing={missing[:8]} ({len(missing)}), "
                    f"unexpected={unexpected[:8]} ({len(unexpected)})"
                )
            model.load_state_dict({k: v.float() for k, v in state.items()}, strict=False)
        else:
            model.load_state_dict({k: v.float() for k, v in state.items()}, strict=True)

        model = model.float().eval().to(device)
        return {
            "model": model,
            "family": MODEL_TYPE_DINOVOL_FULL3D,
            "patch": crop_y,
            "depth": crop_z,
            "container": container,
            "arch": arch_cfg.to_dict(),
            "sha256": observed,
            "step": payload.get("step"),
            "aliases_ignored": 0,
            "checkpoint_path": str(path),
            "raw_config": copy.deepcopy(cfg),
            "dinovol_backbone_state_mode": state_mode,
            "dinovol_backbone_info": loaded_backbone_info,
            "canonical_z_center": canon_z_center,
            "canonical_z_target_offset": canon_z_offset,
        }

    arch_dict = dict(cfg.get("arch") or {})
    arch_dict["grad_checkpointing"] = bool(grad_checkpointing)
    arch_cfg_f3d = Full3DResUNetConfig.from_dict(arch_dict)
    crop_z, crop_y, crop_x = (int(v) for v in cfg.get("crop_size", [arch_cfg_f3d.input_depth, 128, 128]))
    if crop_y != crop_x:
        raise ValueError(f"square patches only, got {cfg.get('crop_size')}")

    model = build_full3d_gn_resunet(arch_cfg_f3d)
    model.load_state_dict({k: v.float() for k, v in state.items()}, strict=True)
    model = model.float().eval().to(device)
    return {
        "model": model,
        "family": MODEL_TYPE_FULL3D_GN_RESUNET,
        "patch": crop_y,
        "depth": crop_z,
        "container": container,
        "arch": arch_cfg_f3d.to_dict(),
        "sha256": observed,
        "step": payload.get("step"),
        "aliases_ignored": 0,
        "checkpoint_path": str(path),
        "raw_config": copy.deepcopy(cfg),
        "canonical_z_center": canon_z_center,
        "canonical_z_target_offset": canon_z_offset,
    }
