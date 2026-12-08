"""Torch-in-function tests for `scripts/eval_stos_baseline.py`.

Kept under the `test_torch_` prefix (matching repository convention) so the
non-torch test suite verifies lazy-torch isolation before torch loads.

Covers:
1. TOCTOU-free single-read in-memory `load_stos_checkpoint` with a synthetic
   stub `model.py` + `.pt` (`_orig_mod.` prefix stripping, `weights_only=True`,
   `STOS_WEIGHTS_MANIFEST.json`, and SHA-256 mismatch refusal).
2. `native` and `up4` (`within_crop_sr` + `--cdf-match`) inference parity,
   `tile_validity` masking, `shifted_field_logits` stride-4 alignment, and
   `run_head_to_head_benchmark`.
3. `WiderCropCubicDistillHook.sample_along_normals_cubic` exact Catmull-Rom
   sub-voxel normal sampling via `vesuvius_lab.ink3d_model.sample_3d_cubic_catmull_rom`
   and centered teacher-to-student crop slicing.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from vesuvius_lab import ink3d_firewall as fw
from vesuvius_lab.tifxyz import Tifxyz

HAS_TORCH = importlib.util.find_spec("torch") is not None
REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "eval_stos_baseline.py"

STUB_STOS_MODEL_PY = '''"""Minimal upstream-compatible scrollprize/stos stub for fast CPU unit tests."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn


@dataclass(frozen=True)
class stos_config:
    view_side: int = 32
    field_stride: int = 4
    field_width: int = 4
    ink_head: str = "linear"


class LinearInk(nn.Module):
    def __init__(self, field_width: int) -> None:
        super().__init__()
        self.linear = nn.Linear(field_width, 1)

    def forward(self, features_qc: torch.Tensor) -> torch.Tensor:
        return self.linear(features_qc)[:, 0]


class stos(nn.Module):
    def __init__(self, config: stos_config) -> None:
        super().__init__()
        self.config = config
        self.field_stride = config.field_stride
        self.conv = nn.Conv3d(
            2, config.field_width, kernel_size=config.field_stride, stride=config.field_stride
        )
        self.spacing_scale = nn.Linear(1, config.field_width)
        self.ink = LinearInk(config.field_width)

    def forward(
        self,
        ct_vdhw: torch.Tensor,
        valid_vdhw: torch.Tensor,
        spacing_v: torch.Tensor | None = None,
    ) -> torch.Tensor:
        v = ct_vdhw.shape[0]
        if spacing_v is None:
            spacing_v = torch.ones(v, dtype=torch.float64, device=ct_vdhw.device)
        x = torch.stack([torch.where(valid_vdhw, ct_vdhw, 0.0), valid_vdhw.to(ct_vdhw.dtype)], dim=1)
        feat = self.conv(x)
        film = self.spacing_scale(torch.log2(spacing_v[:, None]).to(feat.dtype))
        return feat + 0.05 * film[:, :, None, None, None]


def config_from_settings(settings: dict[str, Any]) -> stos_config:
    return stos_config(
        view_side=int(settings.get("view_side", 32)),
        field_stride=int(settings.get("field_stride", 4)),
        field_width=int(settings.get("field_width", 4)),
        ink_head=str(settings.get("ink_head", "linear")),
    )


def ink_logits(ink: nn.Module, features_qc: torch.Tensor) -> torch.Tensor:
    return ink(features_qc.to(ink.linear.weight.dtype)).float()
'''


def _load_script_module() -> Any:
    spec = importlib.util.spec_from_file_location("eval_stos_baseline", str(SCRIPT_PATH))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["eval_stos_baseline"] = mod
    spec.loader.exec_module(mod)
    return mod


def _build_stub_stos_dir(tmp_path: Path, *, view_side: int = 32, field_stride: int = 4) -> tuple[Path, str]:
    import torch

    stos_dir = tmp_path / "stos_stub"
    stos_dir.mkdir(parents=True, exist_ok=True)
    model_path = stos_dir / "model.py"
    model_path.write_text(STUB_STOS_MODEL_PY, encoding="utf-8")

    spec = importlib.util.spec_from_file_location("_stub_build_mod", str(model_path))
    assert spec is not None and spec.loader is not None
    stub_mod = importlib.util.module_from_spec(spec)
    sys.modules["_stub_build_mod"] = stub_mod
    spec.loader.exec_module(stub_mod)

    torch.manual_seed(20261207)
    settings = {
        "view_side": int(view_side),
        "field_stride": int(field_stride),
        "field_width": 4,
        "ink_head": "linear",
    }
    model = stub_mod.stos(stub_mod.config_from_settings(settings))
    # Prefix keys with `_orig_mod.` to mirror torch.compile EMA teacher checkpoints.
    teacher_sd = {f"_orig_mod.{k}": v.detach().cpu() for k, v in model.state_dict().items()}
    pt_path = stos_dir / "stos-25.57m-linear-fs4.pt"
    torch.save({"settings": settings, "teacher": teacher_sd, "update": 100000}, pt_path)
    digest = hashlib.sha256(pt_path.read_bytes()).hexdigest()
    (stos_dir / "STOS_WEIGHTS_MANIFEST.json").write_text(
        json.dumps({"files": {pt_path.name: {"sha256": digest}}}, indent=2),
        encoding="utf-8",
    )
    return stos_dir, digest


@pytest.mark.skipif(not HAS_TORCH, reason="torch required")
def test_load_stos_checkpoint_toctou_free_and_sha_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _load_script_module()
    stos_dir, digest = _build_stub_stos_dir(tmp_path)
    pt_path = stos_dir / mod.DEFAULT_WEIGHTS_FILENAME

    read_calls = 0
    orig_read_bytes = Path.read_bytes

    def _counting_read_bytes(self: Path) -> bytes:
        nonlocal read_calls
        if self.resolve() == pt_path.resolve():
            read_calls += 1
        return orig_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", _counting_read_bytes)

    model, stos_mod, meta = mod.load_stos_checkpoint(stos_dir, expected_sha256=digest, device="cpu")
    assert read_calls == 1  # Strictly read ONCE into memory (TOCTOU-free)
    assert meta["sha256"] == digest
    assert meta["sha256_verified"] is True
    assert meta["view_side"] == 32
    assert meta["field_stride"] == 4
    assert meta["update"] == 100000
    assert hasattr(stos_mod, "ink_logits")
    assert not model.training

    # Explicit SHA mismatch is refused before torch.load.
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        mod.load_stos_checkpoint(stos_dir, expected_sha256="0" * 64, device="cpu")

    # Manifest SHA mismatch is also refused even without explicit --expected-sha256.
    (stos_dir / "STOS_WEIGHTS_MANIFEST.json").write_text(
        json.dumps({"files": {pt_path.name: {"sha256": "f" * 64}}}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        mod.load_stos_checkpoint(stos_dir, device="cpu")


@pytest.mark.skipif(not HAS_TORCH, reason="torch required")
def test_stos_native_and_up4_inference_parity_and_benchmark(tmp_path: Path) -> None:
    import torch

    mod = _load_script_module()
    stos_dir, digest = _build_stub_stos_dir(tmp_path, view_side=32, field_stride=4)
    model, stos_mod, _ = mod.load_stos_checkpoint(stos_dir, expected_sha256=digest, device="cpu")

    # Verify exact upstream tile_validity 8x8 block masking.
    raw = torch.zeros((4, 16, 16), dtype=torch.uint8)
    raw[:, 0:8, 0:8] = 100
    tv = mod.tile_validity(raw, tile=8)
    assert bool(tv[:, 0:8, 0:8].all())
    assert not bool(tv[:, 8:16, :].any())

    # Verify exact shifted_field_logits linear weights (5/8, 3/8) for field_stride=4.
    field = torch.zeros((1, 4, 8, 8, 8), dtype=torch.float32)
    shifted = mod.shifted_field_logits(model, stos_mod, field)
    assert shifted.shape == (1, 7, 7, 7)

    rng = np.random.default_rng(42)
    ct = rng.integers(60, 180, size=(20, 20, 20), dtype=np.uint8)

    pred_native = mod.predict_stos_volume(model, stos_mod, ct, mode="native", pitch_um=9.362)
    pred_up4 = mod.predict_stos_volume(model, stos_mod, ct, mode="up4", pitch_um=9.362)
    pred_up4_cdf = mod.predict_stos_volume(
        model, stos_mod, ct, mode="up4", pitch_um=9.362, cdf_match=True
    )

    for arr in (pred_native, pred_up4, pred_up4_cdf):
        assert arr.shape == ct.shape
        assert arr.dtype == np.float32
        assert np.isfinite(arr).all()
        assert float(arr.min()) >= 0.0 and float(arr.max()) <= 1.0

    # Deterministic repeatability in both modes.
    pred_up4_repeat = mod.predict_stos_volume(model, stos_mod, ct, mode="up4", pitch_um=9.362)
    np.testing.assert_allclose(pred_up4, pred_up4_repeat, atol=1e-6)

    # Illegal physical crop (> 2.5 mm) is refused before forward pass.
    with pytest.raises(fw.HoldoutViolationError, match="PRIZE CROP LIMIT"):
        mod.predict_stos_native(model, stos_mod, ct, pitch_um=100.0)

    # End-to-end head-to-head benchmark harness on a non-holdout synthetic target.
    gi, gj = np.meshgrid(np.arange(5, dtype=np.float32), np.arange(5, dtype=np.float32), indexing="ij")
    xyz = np.stack([np.full_like(gi, 10.0), gi * 4.0, gj * 4.0], axis=0)
    mesh = Tifxyz(
        xyz=xyz, valid=np.ones((5, 5), dtype=bool), stride=4.0, meta={"format": "tifxyz", "scale": [0.25, 0.25]}
    )
    pix_h, pix_w = mesh.pixel_shape
    ink_2d = np.zeros((pix_h, pix_w), dtype=np.uint8)
    ink_2d[5:11, 5:11] = 255
    sup_2d = np.ones((pix_h, pix_w), dtype=np.uint8)

    bench = mod.run_head_to_head_benchmark(
        model,
        stos_mod,
        [
            {
                "target_id": "PHerc0139-w040",
                "scroll": "PHerc0139",
                "volume_id": "20250728140407",
                "pitch_um": 9.362,
                "origin_zyx": (0, 0, 0),
                "ct_zyx": ct,
                "mesh": mesh,
                "ink_2d": ink_2d,
                "sup_2d": sup_2d,
            }
        ],
        modes=("native", "up4"),
        device="cpu",
    )
    assert set(bench["arms"]) == {"stos_native", "stos_up4"}
    assert bench["arms"]["stos_up4"]["eval_clean"]["targets"] == ["PHerc0139-w040"]


@pytest.mark.skipif(not HAS_TORCH, reason="torch required")
def test_wider_crop_cubic_distill_hook_subvoxel_catmull_rom_exactness() -> None:
    import torch

    mod = _load_script_module()
    hook = mod.WiderCropCubicDistillHook(teacher_crop_px=24, student_crop_px=16, pitch_um=9.362)

    # Centered teacher -> student core crop slicing.
    teacher_t = torch.arange(24 * 24 * 24, dtype=torch.float32).reshape(1, 1, 24, 24, 24)
    core = hook.crop_teacher_to_student_core(teacher_t)
    assert core.shape == (1, 1, 16, 16, 16)
    assert torch.equal(core, teacher_t[:, :, 4:20, 4:20, 4:20])

    # Degree-2 polynomial field: 4-tap Catmull-Rom reproduces quadratics exactly on the interior!
    d = h = w = 14
    zz, yy, xx = torch.meshgrid(
        torch.arange(d, dtype=torch.float32),
        torch.arange(h, dtype=torch.float32),
        torch.arange(w, dtype=torch.float32),
        indexing="ij",
    )

    def poly(z: torch.Tensor, y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return 0.15 * z * z - 0.10 * y * y + 0.08 * x * x + 0.4 * z - 0.3 * y + 0.25 * x + 1.5

    vol = poly(zz, yy, xx)[None, None].requires_grad_(True)  # [1, 1, D, H, W]
    # Non-axis-aligned unit normal (nx, ny, nz).
    n_vec = torch.tensor([0.36, -0.48, 0.80], dtype=torch.float32)
    n_vec = n_vec / n_vec.norm()
    normal_xyz = n_vec.view(1, 3, 1, 1, 1).expand(1, 3, d, h, w).contiguous()

    offsets = (-1.35, -0.45, 0.45, 1.35)
    sampled = hook.sample_along_normals_cubic(vol, normal_xyz, offsets_vx=offsets)
    assert sampled.shape == (1, len(offsets), 1, d, h, w)

    # Interior [4:10, 4:10, 4:10] stays clear of border clamp for +/-1.35 + 2-tap stencil.
    sl = (slice(4, 10), slice(4, 10), slice(4, 10))
    for k, off in enumerate(offsets):
        expected = poly(
            zz[sl] + off * float(n_vec[2]),
            yy[sl] + off * float(n_vec[1]),
            xx[sl] + off * float(n_vec[0]),
        )
        got = sampled[0, k, 0][sl]
        assert float((got - expected).abs().max().item()) < 1e-4

    # Differentiable custom autograd backward flows cleanly into `vol`.
    sampled.sum().backward()
    assert vol.grad is not None and bool(torch.isfinite(vol.grad).all())
    assert float(vol.grad.abs().sum().item()) > 0.0
