"""Independent ink-detection model adapters (v8-in ResNet3D-50 & Hecate 9.6um).

Pure-NumPy/SciPy preprocessing, tiling, blending, and isotropic spacing-resampling helpers live
at module scope so they run and test cleanly on the Windows workstation with zero PyTorch
installation. PyTorch ``nn.Module`` definitions and GPU inference routines import ``torch``
lazily inside functions so importing this module never pulls CUDA/PyTorch on ``C:``.

Upstream attributions (both MIT License):
  * ``ink_8um_v8in``: ``YoussefMoNader/ink-8um-v8in`` (commit ``d89166b4``)
  * ``hecate_9_6um``: ``scrollprize/hecate`` (commit ``9cb86e50``)
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage

# ------------------------------------------------------------------------------------------
# Registry & SHA-256 checkpoint download
# ------------------------------------------------------------------------------------------


def load_diverse_registry(path: str | Path) -> dict[str, Any]:
    """Load and lightly validate ``configs/models/diverse_ensemble_v1.json``."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if "models" not in data or not isinstance(data["models"], dict):
        raise ValueError(f"Invalid diverse model registry: {path}")
    return data


def verify_sha256(path: Path, expected_sha256: str) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    digest = h.hexdigest()
    if digest != expected_sha256.lower():
        raise RuntimeError(
            f"SHA-256 mismatch for {path}: got {digest}, expected {expected_sha256}"
        )
    return digest


def fetch_verified_checkpoint(spec: dict[str, Any], cache_dir: Path) -> Path:
    """Download a pinned Hugging Face weight file into ``cache_dir`` and verify its SHA-256."""
    from huggingface_hub import hf_hub_download

    cache_dir.mkdir(parents=True, exist_ok=True)
    local_path = Path(
        hf_hub_download(
            repo_id=spec["hf_repo"],
            filename=spec["filename"],
            revision=spec["revision"],
            cache_dir=str(cache_dir),
        )
    )
    verify_sha256(local_path, spec["sha256"])
    return local_path


# ------------------------------------------------------------------------------------------
# Pure-NumPy / SciPy preprocessing, tiling, blending, and isotropic resampling
# ------------------------------------------------------------------------------------------


def v8in_gaussian_kernel(size: int = 64, nsig: float = 1.0) -> np.ndarray:
    """2D normal-CDF Gaussian kernel matching ``YoussefMoNader/ink-8um-v8in`` (peak = 1.0)."""
    x = np.linspace(-nsig, nsig, size + 1, dtype=np.float64)
    erf_vec = np.vectorize(math.erf)
    cdf = 0.5 * (1.0 + erf_vec(x / math.sqrt(2.0)))
    k1d = np.diff(cdf)
    k2d = np.outer(k1d, k1d)
    k2d /= k2d.max()
    return k2d.astype(np.float32)


def _elliptical_footprint(diameter: int = 7) -> np.ndarray:
    """7x7 elliptical structuring element equivalent to ``cv2.MORPH_ELLIPSE``."""
    r = diameter // 2
    yy, xx = np.ogrid[-r : r + 1, -r : r + 1]
    return (xx * xx + yy * yy) <= (r * r + r * 0.25)


def v8in_coverage_mask(
    stack_zyx: np.ndarray, valid_mask: np.ndarray | None = None
) -> np.ndarray:
    """Boolean coverage mask: ``(max_z(stack) > 0)`` closed with a 7x7 ellipse."""
    raw = np.asarray(stack_zyx).max(axis=0) > 0
    if valid_mask is not None:
        raw = raw & np.asarray(valid_mask, dtype=bool)
    return ndimage.binary_closing(raw, structure=_elliptical_footprint(7))


def v8in_tile_positions(
    mask: np.ndarray,
    tile_size: int = 64,
    stride: int = 21,
    *,
    eval_mask: np.ndarray | None = None,
) -> list[tuple[int, int]]:
    """Top-left ``(y, x)`` coordinates of every ``tile_size`` square fully inside ``mask``.

    When ``eval_mask`` is supplied, restricts to tiles overlapping at least one ``True`` pixel
    of ``eval_mask``. Because ``v8-in`` normalizes and predicts each tile independently, this is
    bit-for-bit identical on every pixel of ``eval_mask`` while skipping irrelevant canvas regions.
    """
    inside = np.asarray(mask, dtype=bool)
    h, w = inside.shape
    if h < tile_size or w < tile_size:
        return []
    integral = np.pad(inside.astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    eval_int = (
        np.pad(np.asarray(eval_mask, dtype=bool).astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        if eval_mask is not None
        else None
    )
    target = tile_size * tile_size
    ys = range(0, h - tile_size + 1, stride)
    xs = range(0, w - tile_size + 1, stride)
    points: list[tuple[int, int]] = []
    for y in ys:
        y1 = y + tile_size
        for x in xs:
            x1 = x + tile_size
            total = integral[y1, x1] - integral[y, x1] - integral[y1, x] + integral[y, x]
            if total != target:
                continue
            if eval_int is not None:
                ov = eval_int[y1, x1] - eval_int[y, x1] - eval_int[y1, x] + eval_int[y, x]
                if ov == 0:
                    continue
            points.append((y, x))
    return points


def select_central_layers(
    stack_zyx: np.ndarray, depth: int, *, reverse: bool = False
) -> np.ndarray:
    """Select ``depth`` centered layers from a ``[Z, Y, X]`` stack, reversing full Z first if requested."""
    vol = np.asarray(stack_zyx)
    if vol.ndim != 3:
        raise ValueError(f"Expected 3D ZYX stack, got shape {vol.shape}")
    total_z = vol.shape[0]
    if total_z < depth:
        raise ValueError(f"Stack depth {total_z} < required {depth}")
    z0 = total_z // 2 - depth // 2
    if reverse:
        sl = slice(total_z - z0 - depth, total_z - z0)
        return np.ascontiguousarray(vol[sl][::-1])
    return np.ascontiguousarray(vol[z0 : z0 + depth])


def hecate_axis_starts(length: int, patch: int, stride: int) -> list[int]:
    """Tile start positions matching ``scrollprize/hecate`` ``axis_starts``."""
    return list(range(0, max(0, length - patch), stride)) + [max(0, length - patch)]


def hecate_hann_window(patch: int = 64) -> np.ndarray:
    """Floored 2D periodic=False Hann window matching ``scrollprize/hecate`` (min=0.001)."""
    n = np.arange(patch, dtype=np.float64)
    w1d = 0.5 - 0.5 * np.cos(2.0 * math.pi * n / max(patch - 1, 1))
    w2d = np.outer(w1d, w1d)
    w2d = w2d / max(float(w2d.max()), 1e-12)
    return np.clip(w2d, 0.001, 1.0).astype(np.float32)


def resample_stack_to_spacing(
    stack_zyx: np.ndarray,
    src_spacing_um: float,
    dst_spacing_um: float = 9.6,
    *,
    tolerance: float = 0.02,
) -> tuple[np.ndarray, bool]:
    """Resample an isotropic ``uint8 [Z, Y, X]`` stack to ``dst_spacing_um`` if mismatch > ``tolerance``.

    Returns ``(resampled_uint8, did_resample)``. Preserves ``uint8`` range ``[0, 255]`` using
    linear interpolation (order=1) so no Gibbs ringing artifacts are introduced around cracks.
    """
    vol = np.asarray(stack_zyx)
    if vol.ndim != 3:
        raise ValueError(f"Expected 3D ZYX stack, got {vol.shape}")
    ratio = float(src_spacing_um) / float(dst_spacing_um)
    if abs(ratio - 1.0) <= tolerance:
        return np.ascontiguousarray(vol.astype(np.uint8, copy=False)), False
    # Target dimensions scale by src / dst (finer voxels -> fewer voxels at coarser spacing)
    out_shape = tuple(max(1, round(s * ratio)) for s in vol.shape)
    zoom_factors = tuple(o / s for o, s in zip(out_shape, vol.shape))
    resampled = ndimage.zoom(vol.astype(np.float32), zoom_factors, order=1, prefilter=False)
    return np.ascontiguousarray(np.rint(np.clip(resampled, 0.0, 255.0)).astype(np.uint8)), True


def resize_map_2d(prob: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    """Bilinearly resize a float32 ``[H, W]`` probability map back to ``target_hw``."""
    arr = np.asarray(prob, dtype=np.float32)
    if arr.shape == tuple(target_hw):
        return arr
    zoom_factors = (target_hw[0] / arr.shape[0], target_hw[1] / arr.shape[1])
    out = ndimage.zoom(arr, zoom_factors, order=1, prefilter=False)
    return np.clip(out.astype(np.float32, copy=False), 0.0, 1.0)


# ------------------------------------------------------------------------------------------
# PyTorch Architecture Builders & GPU Inference (Lazy torch import — Colab GPU only)
# ------------------------------------------------------------------------------------------


def _build_v8in_module():
    """Construct ``InkDetector`` with exact state-dict parameter names for ``YoussefMoNader/ink-8um-v8in``."""
    import torch
    import torch.nn.functional as F
    from torch import nn

    def conv3x3x3(in_p: int, out_p: int, stride: int = 1):
        return nn.Conv3d(in_p, out_p, kernel_size=3, stride=stride, padding=1, bias=False)

    def conv1x1x1(in_p: int, out_p: int, stride: int = 1):
        return nn.Conv3d(in_p, out_p, kernel_size=1, stride=stride, bias=False)

    class Bottleneck(nn.Module):
        expansion = 4

        def __init__(self, in_planes, planes, stride=1, downsample=None):
            super().__init__()
            self.conv1 = conv1x1x1(in_planes, planes)
            self.bn1 = nn.BatchNorm3d(planes)
            self.conv2 = conv3x3x3(planes, planes, stride)
            self.bn2 = nn.BatchNorm3d(planes)
            self.conv3 = conv1x1x1(planes, planes * self.expansion)
            self.bn3 = nn.BatchNorm3d(planes * self.expansion)
            self.relu = nn.ReLU(inplace=True)
            self.downsample = downsample
            self.stride = stride

        def forward(self, x):
            residual = x
            out = self.relu(self.bn1(self.conv1(x)))
            out = self.relu(self.bn2(self.conv2(out)))
            out = self.bn3(self.conv3(out))
            if self.downsample is not None:
                residual = self.downsample(x)
            return self.relu(out + residual)

    class ResNet3DEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            layers = (3, 4, 6, 3)
            block_inplanes = (64, 128, 256, 512)
            self.in_planes = block_inplanes[0]
            self.conv1 = nn.Conv3d(1, self.in_planes, kernel_size=(7, 7, 7), stride=(1, 2, 2), padding=(3, 3, 3), bias=False)
            self.bn1 = nn.BatchNorm3d(self.in_planes)
            self.relu = nn.ReLU(inplace=True)
            self.maxpool = nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
            self.layer1 = self._make_layer(Bottleneck, block_inplanes[0], layers[0])
            self.layer2 = self._make_layer(Bottleneck, block_inplanes[1], layers[1], stride=2)
            self.layer3 = self._make_layer(Bottleneck, block_inplanes[2], layers[2], stride=2)
            self.layer4 = self._make_layer(Bottleneck, block_inplanes[3], layers[3], stride=2)
            self.out_channels = [p * Bottleneck.expansion for p in block_inplanes]

        def _make_layer(self, block, planes, blocks, stride=1):
            downsample = None
            if stride != 1 or self.in_planes != planes * block.expansion:
                downsample = nn.Sequential(
                    conv1x1x1(self.in_planes, planes * block.expansion, stride),
                    nn.BatchNorm3d(planes * block.expansion),
                )
            layers = [block(self.in_planes, planes, stride=stride, downsample=downsample)]
            self.in_planes = planes * block.expansion
            layers += [block(self.in_planes, planes) for _ in range(1, blocks)]
            return nn.Sequential(*layers)

        def forward(self, x):
            x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
            x1 = self.layer1(x)
            x2 = self.layer2(x1)
            x3 = self.layer3(x2)
            x4 = self.layer4(x3)
            return [x1, x2, x3, x4]

    class Decoder2D(nn.Module):
        def __init__(self, encoder_dims):
            super().__init__()
            self.convs = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Conv2d(encoder_dims[i] + encoder_dims[i - 1], encoder_dims[i - 1], 3, 1, 1, bias=False),
                        nn.BatchNorm2d(encoder_dims[i - 1]),
                        nn.ReLU(inplace=True),
                    )
                    for i in range(1, len(encoder_dims))
                ]
            )
            self.logit = nn.Conv2d(encoder_dims[0], 1, 1, 1, 0)

        def forward(self, feature_maps):
            fms = list(feature_maps)
            for i in range(len(fms) - 1, 0, -1):
                f_up = F.interpolate(fms[i], scale_factor=2, mode="bilinear")
                fms[i - 1] = self.convs[i - 1](torch.cat([fms[i - 1], f_up], dim=1))
            return self.logit(fms[0])

    class V8InDetector(nn.Module):
        def __init__(self):
            super().__init__()
            self.in_depth = 24
            self.tile_size = 64
            self.input_upsample_depth = 96
            self.input_upsample_hw = 256
            self.clip_max = 200
            self.normalization = nn.InstanceNorm3d(num_features=1, affine=True)
            self.backbone = ResNet3DEncoder()
            self.decoder = Decoder2D(encoder_dims=self.backbone.out_channels)

        def forward(self, x):
            if x.ndim == 4:
                x = x[:, None]
            x = self.normalization(x)
            target = (self.input_upsample_depth, self.input_upsample_hw, self.input_upsample_hw)
            if tuple(x.shape[-3:]) != target:
                x = F.interpolate(x, size=target, mode="trilinear", align_corners=False)
            features = self.backbone(x)
            pooled = [torch.max(f, dim=2)[0] for f in features]
            return self.decoder(pooled)

    return V8InDetector()


def load_v8in(ckpt_path: str | Path, device: Any = "cuda"):
    """Load ``YoussefMoNader/ink-8um-v8in`` ``model.safetensors`` with ``strict=True``."""
    from safetensors.torch import load_file

    model = _build_v8in_module()
    state = load_file(str(ckpt_path), device="cpu")
    model.load_state_dict(state, strict=True)
    return model.requires_grad_(False).eval().to(device)


def predict_v8in(
    model: Any,
    stack_zyx: np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
    eval_mask: np.ndarray | None = None,
    reverse: bool = False,
    stride: int = 21,
    batch_size: int = 64,
    blend_norm: str = "weight",
) -> tuple[np.ndarray, np.ndarray]:
    """Run ``ink_8um_v8in`` on a ``uint8 [Z, Y, X]`` stack (``Z >= 24``).

    Returns ``(prob_hw float32 in [0, 1], coverage_hw bool)``.
    ``blend_norm="weight"`` divides by accumulated Gaussian weights (unbiased probabilities);
    ``blend_norm="count"`` divides by overlapping tile count (matching upstream ``ink8um``).
    """
    import torch
    import torch.nn.functional as F

    if blend_norm not in ("weight", "count"):
        raise ValueError(f"Unsupported blend_norm={blend_norm!r}")
    device = next(model.parameters()).device
    tile_size = int(model.tile_size)
    clip_max = int(model.clip_max)
    sub = select_central_layers(stack_zyx, int(model.in_depth), reverse=reverse)
    sub = np.clip(sub, 0, clip_max).astype(np.uint8, copy=False)
    _, h, w = sub.shape
    mask = v8in_coverage_mask(sub, valid_mask=valid_mask)
    points = v8in_tile_positions(mask, tile_size=tile_size, stride=stride, eval_mask=eval_mask)
    numerator = np.zeros((h, w), dtype=np.float32)
    denom = np.zeros((h, w), dtype=np.float32)
    if not points:
        return numerator, np.zeros((h, w), dtype=bool)
    blend = v8in_gaussian_kernel(tile_size, 1.0)
    scale = np.float32(1.0 / 255.0)
    use_cuda = device.type == "cuda"

    with torch.inference_mode():
        for start in range(0, len(points), batch_size):
            batch_pts = points[start : start + batch_size]
            batch = np.stack(
                [sub[:, y : y + tile_size, x : x + tile_size] for y, x in batch_pts], axis=0
            )
            tiles = torch.from_numpy(batch).to(device=device, dtype=torch.float32, non_blocking=use_cuda)
            tiles.mul_(scale)
            with torch.autocast(device_type=device.type, enabled=use_cuda):
                logits = model(tiles)
            probs = torch.sigmoid(logits.float())
            if probs.shape[-2:] != (tile_size, tile_size):
                probs = F.interpolate(probs, size=(tile_size, tile_size), mode="bilinear")
            probs_np = probs[:, 0].cpu().numpy()
            for p, (y, x) in zip(probs_np, batch_pts):
                numerator[y : y + tile_size, x : x + tile_size] += p * blend
                denom[y : y + tile_size, x : x + tile_size] += blend if blend_norm == "weight" else 1.0
    covered = denom > 0
    out = np.divide(numerator, denom, out=np.zeros_like(numerator), where=covered)
    return np.clip(np.nan_to_num(out), 0.0, 1.0), covered


def _build_hecate_module(patch_size: tuple[int, int, int] = (16, 64, 64), sampling_um: float = 9.6):
    """Construct ``Hecate`` with exact state-dict parameter names for ``scrollprize/hecate``."""
    import torch
    import torch.nn.functional as F
    from torch import nn

    def conv3x3x3(in_p: int, out_p: int, stride: int = 1):
        return nn.Conv3d(in_p, out_p, kernel_size=3, stride=stride, padding=1, bias=False)

    def conv1x1x1(in_p: int, out_p: int, stride: int = 1):
        return nn.Conv3d(in_p, out_p, kernel_size=1, stride=stride, bias=False)

    class Bottleneck(nn.Module):
        expansion = 4

        def __init__(self, in_planes, planes, stride=1, downsample=None):
            super().__init__()
            self.conv1 = conv1x1x1(in_planes, planes)
            self.bn1 = nn.BatchNorm3d(planes)
            self.conv2 = conv3x3x3(planes, planes, stride)
            self.bn2 = nn.BatchNorm3d(planes)
            self.conv3 = conv1x1x1(planes, planes * self.expansion)
            self.bn3 = nn.BatchNorm3d(planes * self.expansion)
            self.relu = nn.ReLU(inplace=True)
            self.downsample = downsample
            self.stride = stride

        def forward(self, x):
            residual = x
            out = self.relu(self.bn1(self.conv1(x)))
            out = self.relu(self.bn2(self.conv2(out)))
            out = self.bn3(self.conv3(out))
            if self.downsample is not None:
                residual = self.downsample(x)
            return self.relu(out + residual)

    class ResNet(nn.Module):
        def __init__(self, layers=(3, 8, 36, 3), block_inplanes=(64, 128, 256, 512)):
            super().__init__()
            self.in_planes = block_inplanes[0]
            self.conv1 = nn.Conv3d(1, self.in_planes, kernel_size=(7, 7, 7), stride=(1, 2, 2), padding=(3, 3, 3), bias=False)
            self.bn1 = nn.BatchNorm3d(self.in_planes)
            self.relu = nn.ReLU(inplace=True)
            self.maxpool = nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
            self.layer1 = self._make_layer(Bottleneck, block_inplanes[0], layers[0])
            self.layer2 = self._make_layer(Bottleneck, block_inplanes[1], layers[1], stride=2)
            self.layer3 = self._make_layer(Bottleneck, block_inplanes[2], layers[2], stride=2)
            self.layer4 = self._make_layer(Bottleneck, block_inplanes[3], layers[3], stride=2)
            self.avgpool = nn.AdaptiveMaxPool3d((1, 1, 1))
            self.fc = nn.Linear(block_inplanes[3] * Bottleneck.expansion, 1039)

        def _make_layer(self, block, planes, blocks, stride=1):
            downsample = None
            if stride != 1 or self.in_planes != planes * block.expansion:
                downsample = nn.Sequential(
                    conv1x1x1(self.in_planes, planes * block.expansion, stride),
                    nn.BatchNorm3d(planes * block.expansion),
                )
            layers = [block(self.in_planes, planes, stride=stride, downsample=downsample)]
            self.in_planes = planes * block.expansion
            layers += [block(self.in_planes, planes) for _ in range(1, blocks)]
            return nn.Sequential(*layers)

        def forward(self, x):
            x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
            x1 = self.layer1(x)
            x2 = self.layer2(x1)
            x3 = self.layer3(x2)
            x4 = self.layer4(x3)
            return [x1, x2, x3, x4]

    class ResConvBlock3D(nn.Module):
        def __init__(self, in_ch, out_ch):
            super().__init__()
            self.conv1 = nn.Conv3d(in_ch, out_ch, 3, padding=1, bias=False)
            self.gn1 = nn.GroupNorm(min(32, out_ch), out_ch)
            self.conv2 = nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False)
            self.gn2 = nn.GroupNorm(min(32, out_ch), out_ch)
            self.shortcut = nn.Conv3d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch else nn.Identity()

        def forward(self, x):
            identity = self.shortcut(x)
            x = F.relu(self.gn1(self.conv1(x)), inplace=True)
            x = self.gn2(self.conv2(x))
            return F.relu(x + identity, inplace=True)

    class DepthAttentionCollapse(nn.Module):
        def __init__(self, in_ch):
            super().__init__()
            self.attn_conv = nn.Conv3d(in_ch, 1, 1)

    class AuxHead(nn.Module):
        def __init__(self, in_ch):
            super().__init__()
            self.pool = nn.AdaptiveAvgPool3d((1, None, None))
            self.conv = nn.Conv2d(in_ch, 1, 1)

    class Decoder3DUNet(nn.Module):
        def __init__(self, encoder_dims=(256, 512, 1024, 2048), decoder_dims=(64, 128, 256, 512)):
            super().__init__()
            self.deep_supervision = False
            self.channel_reduce = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Conv3d(enc_d, dec_d, 1, bias=False),
                        nn.GroupNorm(min(32, dec_d), dec_d),
                        nn.ReLU(inplace=True),
                    )
                    for enc_d, dec_d in zip(encoder_dims, decoder_dims)
                ]
            )
            self.decoder_blocks = nn.ModuleList(
                [
                    ResConvBlock3D(decoder_dims[i] + decoder_dims[i - 1], decoder_dims[i - 1])
                    for i in range(len(decoder_dims) - 1, 0, -1)
                ]
            )
            self.depth_collapse = DepthAttentionCollapse(decoder_dims[0])
            self.logit = nn.Conv2d(decoder_dims[0], 1, 1)
            self.aux_head_s2 = AuxHead(decoder_dims[2])
            self.aux_head_s1 = AuxHead(decoder_dims[1])

        def forward_features(self, feat_maps):
            feats = [self.channel_reduce[i](feat_maps[i]) for i in range(4)]
            x = feats[3]
            x = F.interpolate(x, size=feats[2].shape[2:], mode="trilinear", align_corners=False)
            x = self.decoder_blocks[0](torch.cat([x, feats[2]], dim=1))
            x = F.interpolate(x, size=feats[1].shape[2:], mode="trilinear", align_corners=False)
            x = self.decoder_blocks[1](torch.cat([x, feats[1]], dim=1))
            x = F.interpolate(x, size=feats[0].shape[2:], mode="trilinear", align_corners=False)
            x = self.decoder_blocks[2](torch.cat([x, feats[0]], dim=1))
            return x

    class RegressionModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = ResNet()
            self.decoder = Decoder3DUNet()
            self.normalization = nn.BatchNorm3d(num_features=1)

        def forward_features(self, x):
            if x.ndim == 4:
                x = x[:, None]
            return self.decoder.forward_features(self.backbone(self.normalization(x)))

    class HecateModel(nn.Module):
        def __init__(self, psize, s_um):
            super().__init__()
            self.patch_size = tuple(psize)
            if (s_um, self.patch_size) != (9.6, (16, 64, 64)):
                raise ValueError(f"Only Hecate 9.6um (16, 64, 64) is configured, got {(s_um, self.patch_size)}")
            self.sampling_um = float(s_um)
            self.margin = 0
            self.xy_stride = 1
            self.divisor = 255.0
            self.canonical = RegressionModel()
            self.canonical.backbone.conv1 = nn.Conv3d(1, 64, 3, padding=1, bias=False)
            self.canonical.backbone.maxpool = nn.Identity()
            self.depth_coordinate_scale = nn.Parameter(torch.zeros(()))

        def features_logits(self, image):
            features = self.canonical.forward_features(image)
            head = self.canonical.decoder.logit
            logits = F.conv3d(features.float(), head.weight.float().unsqueeze(2), head.bias.float())
            return features, logits.float()

        def forward(self, image, valid=None):
            features, logits = self.features_logits(image)
            scores = self.canonical.decoder.depth_collapse.attn_conv(features).float()
            half = scores.shape[2] // 2
            z = (torch.arange(scores.shape[2], device=scores.device, dtype=torch.float32) - half) / half
            scores = scores + self.depth_coordinate_scale * z.view(1, 1, -1, 1, 1)
            support = torch.ones_like(logits, dtype=torch.bool) if valid is None else valid.bool()
            weights = scores.masked_fill(~support, -1e4).softmax(2) * support
            weights = weights / weights.sum(2, keepdim=True).clamp_min(1e-8)
            prob = F.interpolate((weights * logits).sum(2).sigmoid(), size=image.shape[-2:], mode="bilinear", align_corners=False)
            eps = torch.finfo(torch.float32).eps
            return torch.logit(prob.clamp(eps, 1.0 - eps))

    return HecateModel(patch_size, sampling_um)


def load_hecate(ckpt_path: str | Path, device: Any = "cuda"):
    """Strictly load ``scrollprize/hecate`` ``hecate_9.6um.pth`` EMA checkpoint."""
    import torch

    payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    if payload.get("architecture_family") != "hecate" or payload.get("weight_source") != "ema_model":
        raise ValueError("Expected released Hecate EMA inference checkpoint")
    model = _build_hecate_module(
        tuple(payload["config"]["patch_size"]), float(payload["sampling_um"])
    )
    model.load_state_dict(payload["ema_model"], strict=True)
    return model.requires_grad_(False).eval().to(device)


def predict_hecate(
    model: Any,
    stack_zyx: np.ndarray,
    *,
    src_spacing_um: float,
    valid_mask: np.ndarray | None = None,
    eval_mask: np.ndarray | None = None,
    reverse: bool = False,
    stride: int = 32,
    batch_size: int = 32,
    precision: str = "bf16",
) -> tuple[np.ndarray, np.ndarray]:
    """Run ``hecate_9.6um`` on an isotropic ``uint8 [Z, Y, X]`` stack, resampling cleanly if needed.

    Returns ``(prob_hw float32 in [0, 1], coverage_hw bool)`` at native ``(Y, X)`` resolution.
    When ``eval_mask`` is supplied, only tiles intersecting ``eval_mask`` are evaluated (exact on
    every pixel inside ``eval_mask``).
    """
    import torch

    native_hw = (int(stack_zyx.shape[1]), int(stack_zyx.shape[2]))
    vol_in = np.asarray(stack_zyx, dtype=np.uint8)
    if valid_mask is not None:
        vol_in = vol_in.copy()
        vol_in[:, ~np.asarray(valid_mask, dtype=bool)] = 0

    vol_rs, did_resample = resample_stack_to_spacing(
        vol_in, src_spacing_um=src_spacing_um, dst_spacing_um=float(model.sampling_um), tolerance=0.02
    )
    d, p, _ = model.patch_size
    sub = select_central_layers(vol_rs, d, reverse=reverse)
    _, h, w = sub.shape
    eval_rs: np.ndarray | None = None
    if eval_mask is not None:
        em = np.asarray(eval_mask, dtype=bool)
        if did_resample:
            eval_rs = resize_map_2d(em.astype(np.float32), (h, w)) > 0.0
            eval_rs = ndimage.binary_dilation(eval_rs, iterations=2)
        else:
            eval_rs = em
    device = next(model.parameters()).device
    use_bf16 = precision == "bf16" and device.type == "cuda"

    win_np = hecate_hann_window(p)
    win_t = torch.from_numpy(win_np).to(device)
    origins = [(y, x) for y in hecate_axis_starts(h, p, stride) for x in hecate_axis_starts(w, p, stride)]
    if eval_rs is not None:
        origins = [(y, x) for y, x in origins if eval_rs[y : min(h, y + p), x : min(w, x + p)].any()]
    numerator = np.zeros((h, w), dtype=np.float32)
    denominator = np.zeros((h, w), dtype=np.float32)
    nonzero_mask = np.zeros((h, w), dtype=bool)

    with torch.inference_mode():
        for start in range(0, len(origins), batch_size):
            active: list[tuple[int, int, int, int]] = []
            patches: list[np.ndarray] = []
            for y, x in origins[start : start + batch_size]:
                ph, pw = min(p, h - y), min(p, w - x)
                denominator[y : y + ph, x : x + pw] += win_np[:ph, :pw]
                raw = sub[:, y : y + ph, x : x + pw]
                if not raw.any():
                    continue
                patch = np.zeros((d, p, p), dtype=np.uint8)
                patch[:, :ph, :pw] = raw
                patches.append(patch)
                active.append((y, x, ph, pw))
            if not patches:
                continue
            stacked = np.stack(patches, axis=0)
            raw_t = torch.from_numpy(stacked).to(device)
            support = (raw_t > 0).any(1)
            image = (raw_t.float() / float(model.divisor)).unsqueeze(1)
            valid = support[:, None, None].expand(-1, 1, d, -1, -1)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(image, valid)
                prob = logits.float().sigmoid()[:, 0]
            weighted = (prob * support * win_t).cpu().numpy()
            sup_np = support.cpu().numpy().astype(bool)
            for pred, sup, (y, x, ph, pw) in zip(weighted, sup_np, active):
                numerator[y : y + ph, x : x + pw] += pred[:ph, :pw]
                nonzero_mask[y : y + ph, x : x + pw] |= sup[:ph, :pw]

    prob_rs = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
    prob_rs = np.clip(np.nan_to_num(prob_rs), 0.0, 1.0)
    if did_resample:
        prob_native = resize_map_2d(prob_rs, native_hw)
        cov_native = resize_map_2d(nonzero_mask.astype(np.float32), native_hw) >= 0.5
        if valid_mask is not None:
            cov_native &= np.asarray(valid_mask, dtype=bool)
            prob_native[~cov_native] = 0.0
        return prob_native, cov_native
    if valid_mask is not None:
        nonzero_mask &= np.asarray(valid_mask, dtype=bool)
        prob_rs[~nonzero_mask] = 0.0
    return prob_rs, nonzero_mask
