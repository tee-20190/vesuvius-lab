"""Pure-PyTorch, S3-streaming ink-detection baseline for a sealed benchmark (Colab Pro+ Blackwell).

Runs public ``vesuvius_unet_3d_stem_2d`` checkpoints (``ink_9um`` / ``reader-v3`` / ``argus-v3``)
over the surface volumes of a frozen benchmark manifest, with two negative controls on every
segment (reversed depth order, shifted Z window), and writes ``metrics.json``,
``run_receipt.json``, uint8 TIFFs, inspection PNGs, and unlabeled blinded-review panels under
``--out-dir/<run_id>``.

Colab setup (stock Python 3.11/3.12 + CUDA PyTorch; no ``vc_reader`` / volume-cartographer build):

    !git clone <this repo> vesuvius
    %cd vesuvius
    !git checkout <commit>
    !pip install -q "zarr>=3.0,<4" "s3fs>=2024.10" "fsspec>=2024.10" \
        huggingface_hub tifffile scikit-learn pillow numpy timm einops
    !pip install -q --no-deps -e .

    # Step 1 (mandatory before held-out scoring): verify FP32 + FP16 parity & replay against villa
    !git init /content/villa
    !git -C /content/villa remote add origin https://github.com/ScrollPrize/villa.git
    !git -C /content/villa sparse-checkout set vesuvius
    !git -C /content/villa fetch --depth 1 --filter=blob:none origin c8f3ba45304f0a317a49a155929e30d294f201eb
    !git -C /content/villa checkout FETCH_HEAD
    !python scripts/colab_villa_parity_check.py \
        --manifest configs/benchmarks/cross_scroll_v2/manifest.json \
        --villa-src /content/villa/vesuvius/src \
        --out-dir /content/parity

    # Step 2: sealed holdout benchmark
    !python scripts/colab_blackwell_baseline.py \
        --manifest configs/benchmarks/cross_scroll_v2/manifest.json \
        --expected-freeze-digest <freeze_digest> \
        --expected-commit <commit> \
        --parity-receipt /content/parity/parity_receipt.json \
        --models ink_9um,reader_v3,argus_v3,argus_v3_ik_clean --zip

Never run this on the Windows workstation: PyTorch must not be installed on ``C:``. Locally,
``--dry-run`` verifies the freeze and prints the plan without importing torch or touching S3.

What matches ``ScrollPrize/villa@c8f3ba45`` (``ink_detection/inference/infer.py``), and how:

* network: rebuilt from the checkpoint's tensor names and shapes, every expected tensor loaded;
* normalization, centred 17-layer window, parent-grid tile schedule (including ``--roi``),
  Hann overlap-add, raw-empty tile skip: ``vesuvius_lab.flat_inference``;
* autocast dtype: the checkpoint's ``mixed_precision`` (``--amp auto``), as upstream.

Known differences from upstream, all recorded in the receipt:

* no low-resolution occupancy prescan (every tile is scheduled; empty ones are skipped the same);
* metrics use the float32 map (upstream only writes the truncated uint8 TIFF, saved here too);
* ``--tta 2|8`` is dihedral (ink-swarm convention); upstream offers mirror TTA only.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import io
import json
import math
import os
import platform
import random
import re
import secrets
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

try:
    from vesuvius_lab import benchmark, catalog, metrics, storage
    from vesuvius_lab import flat_inference as fi
    from vesuvius_lab.storage import free_space_gb, sha256_file
except ImportError as exc:  # pragma: no cover - environment guard
    raise SystemExit(
        "vesuvius_lab is not importable. From the repository root run:\n"
        "    pip install --no-deps -e .\n"
        f"({exc})"
    ) from exc

S3_OPTIONS = {"anon": True, "client_kwargs": {"region_name": "us-east-1"}}
RUNTIME_PACKAGES = (
    "torch",
    "numpy",
    "zarr",
    "s3fs",
    "fsspec",
    "huggingface_hub",
    "tifffile",
    "scikit-learn",
    "pillow",
)
WEIGHT_CONTAINERS = ("ema_model", "state_dict", "model_state_dict", "model")
ENCODER = "network.shared_encoder"
DECODER = "network.shared_decoder"
VILLA_PINNED_COMMIT = "c8f3ba45304f0a317a49a155929e30d294f201eb"
MIN_FREE_GB_FLOOR = 15.0
PARITY_FP32_TOLERANCES: dict[str, float] = {
    "depth_fusion_max_abs": 1e-5,
    "logits_max_abs": 1e-4,
    "probs_max_abs": 1e-5,
}
PARITY_FP16_TOLERANCES: dict[str, float] = {
    "depth_fusion_max_abs": 1e-3,
    "logits_max_abs": 5e-3,
    "probs_max_abs": 2e-3,
}
_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")


# ------------------------------------------------------------------------------------------
# Model: vesuvius_unet_3d_stem_2d (Local3DStem2DUNet + 2D residual-encoder U-Net)
# ------------------------------------------------------------------------------------------


def clean_state_dict(state: dict[str, Any]) -> dict[str, Any]:
    """Strip a uniform DataParallel ``module.`` prefix, as upstream does."""
    if state and all(str(key).startswith("module.") for key in state):
        return {str(key)[len("module.") :]: value for key, value in state.items()}
    return dict(state)


def canonical_alias_target(key: str) -> str | None:
    """Map the two known nnU-Net/villa alias naming schemes to their exact canonical tensor key.

    1. ``network.shared_decoder.encoder.<rest>`` -> ``network.shared_encoder.<rest>``
    2. ``<prefix>.all_modules.0.<param>`` -> ``<prefix>.conv.<param>`` and
       ``<prefix>.all_modules.1.<param>`` -> ``<prefix>.norm.<param>``
    """
    candidate = str(key)
    changed = False
    if candidate.startswith(f"{DECODER}.encoder."):
        candidate = candidate.replace(f"{DECODER}.encoder.", f"{ENCODER}.", 1)
        changed = True
    if ".all_modules.0." in candidate:
        candidate = candidate.replace(".all_modules.0.", ".conv.", 1)
        changed = True
    elif ".all_modules.1." in candidate:
        candidate = candidate.replace(".all_modules.1.", ".norm.", 1)
        changed = True
    return candidate if changed else None


def _indices(state: dict[str, Any], prefix: str) -> list[int]:
    found = {int(key[len(prefix) :].split(".", 1)[0]) for key in state if key.startswith(prefix)}
    if found != set(range(len(found))):
        raise ValueError(f"checkpoint keys under {prefix!r} are not a dense 0..n-1 sequence")
    return sorted(found)


def describe_architecture(state: dict[str, Any]) -> dict[str, Any]:
    """Read the network's shape from the checkpoint tensors (names follow villa's modules)."""
    try:
        stages = _indices(state, f"{ENCODER}.stages.")
        features = [
            int(state[f"{ENCODER}.stages.{i}.blocks.0.conv1.conv.weight"].shape[0]) for i in stages
        ]
        blocks = [len(_indices(state, f"{ENCODER}.stages.{i}.blocks.")) for i in stages]
        up = _indices(state, f"{DECODER}.transpconvs.")
        arch = {
            "stem_3d_channels": int(state["depth_fusion.features.0.weight"].shape[0]),
            "encoder_in_channels": int(state[f"{ENCODER}.stem.convs.0.conv.weight"].shape[1]),
            "stem_2d_channels": int(state[f"{ENCODER}.stem.convs.0.conv.weight"].shape[0]),
            "features_per_stage": features,
            "n_blocks_per_stage": blocks,
            "kernel_size": int(state[f"{ENCODER}.stem.convs.0.conv.weight"].shape[-1]),
            # A transposed conv's kernel equals the stride of the encoder stage it undoes.
            "strides": [1]
            + [int(state[f"{DECODER}.transpconvs.{i}.weight"].shape[-1]) for i in reversed(up)],
            "n_conv_per_stage_decoder": [
                len(_indices(state, f"{DECODER}.stages.{i}.convs.")) for i in up
            ],
            "out_channels": int(state["network.task_heads.ink.weight"].shape[0]),
        }
    except KeyError as exc:
        sample = ", ".join(sorted(state)[:6])
        raise ValueError(
            f"checkpoint is not a vesuvius_unet_3d_stem_2d state dict (missing {exc}); "
            f"first keys: {sample}"
        ) from exc
    if arch["encoder_in_channels"] != 2 * arch["stem_3d_channels"]:
        raise ValueError("2D encoder input must be attention + max pooled 3D stem features")
    if len(arch["strides"]) != len(features):
        raise ValueError("decoder depth does not match encoder depth")
    return arch


def build_ink_model(state: dict[str, Any], input_depth: int):
    """Construct the network described by ``state``. Returns ``(model, architecture)``."""
    import torch
    from torch import nn

    arch = describe_architecture(state)
    kernel = arch["kernel_size"]

    def has_bias(prefix: str) -> bool:
        return f"{prefix}.bias" in state

    class ConvNormAct(nn.Module):
        def __init__(self, cin, cout, k, *, stride=1, act=True, bias=True):
            super().__init__()
            self.conv = nn.Conv2d(cin, cout, k, stride=stride, padding=k // 2, bias=bias)
            self.norm = nn.InstanceNorm2d(cout, affine=True, eps=1e-5)
            self.act = nn.LeakyReLU(0.01, inplace=True) if act else nn.Identity()

        def forward(self, x):
            return self.act(self.norm(self.conv(x)))

    class BasicBlockD(nn.Module):
        """ResNet-D block: stride on conv1; skip = average pool (if strided) then 1x1 conv."""

        def __init__(self, prefix, cin, cout, stride):
            super().__init__()
            self.conv1 = ConvNormAct(
                cin, cout, kernel, stride=stride, bias=has_bias(f"{prefix}.conv1.conv")
            )
            self.conv2 = ConvNormAct(
                cout, cout, kernel, act=False, bias=has_bias(f"{prefix}.conv2.conv")
            )
            ops: list[nn.Module] = []
            if stride != 1:
                ops.append(nn.AvgPool2d(stride, stride))
            if cin != cout:
                index = len(ops)
                ops.append(
                    ConvNormAct(
                        cin, cout, 1, act=False, bias=has_bias(f"{prefix}.skip.{index}.conv")
                    )
                )
            self.skip = nn.Sequential(*ops) if ops else nn.Identity()
            self.nonlin2 = nn.LeakyReLU(0.01, inplace=True)

        def forward(self, x):
            return self.nonlin2(self.conv2(self.conv1(x)) + self.skip(x))

    class Stage(nn.Module):
        def __init__(self, prefix, cin, cout, n_blocks, stride):
            super().__init__()
            self.blocks = nn.Sequential(
                *[
                    BasicBlockD(
                        f"{prefix}.blocks.{j}",
                        cin if j == 0 else cout,
                        cout,
                        stride if j == 0 else 1,
                    )
                    for j in range(n_blocks)
                ]
            )

        def forward(self, x):
            return self.blocks(x)

    class Stem(nn.Module):
        def __init__(self, cin, cout):
            super().__init__()
            self.convs = nn.Sequential(
                ConvNormAct(cin, cout, kernel, bias=has_bias(f"{ENCODER}.stem.convs.0.conv"))
            )

        def forward(self, x):
            return self.convs(x)

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            features, blocks = arch["features_per_stage"], arch["n_blocks_per_stage"]
            self.stem = Stem(arch["encoder_in_channels"], arch["stem_2d_channels"])
            channels = [arch["stem_2d_channels"], *features]
            self.stages = nn.ModuleList(
                Stage(
                    f"{ENCODER}.stages.{i}", channels[i], features[i], blocks[i], arch["strides"][i]
                )
                for i in range(len(features))
            )

        def forward(self, x):
            x = self.stem(x)
            skips = []
            for stage in self.stages:
                x = stage(x)
                skips.append(x)
            return skips

    class DecoderStage(nn.Module):
        def __init__(self, prefix, cin, cout, n_convs):
            super().__init__()
            self.convs = nn.Sequential(
                *[
                    ConvNormAct(
                        cin if j == 0 else cout,
                        cout,
                        kernel,
                        bias=has_bias(f"{prefix}.convs.{j}.conv"),
                    )
                    for j in range(n_convs)
                ]
            )

        def forward(self, x):
            return self.convs(x)

    class Decoder(nn.Module):
        def __init__(self):
            super().__init__()
            features, strides = arch["features_per_stage"], arch["strides"]
            n = len(features)
            self.transpconvs = nn.ModuleList(
                nn.ConvTranspose2d(
                    features[n - 1 - i],
                    features[n - 2 - i],
                    strides[n - 1 - i],
                    strides[n - 1 - i],
                    bias=has_bias(f"{DECODER}.transpconvs.{i}"),
                )
                for i in range(n - 1)
            )
            self.stages = nn.ModuleList(
                DecoderStage(
                    f"{DECODER}.stages.{i}",
                    2 * features[n - 2 - i],
                    features[n - 2 - i],
                    arch["n_conv_per_stage_decoder"][i],
                )
                for i in range(n - 1)
            )

        def forward(self, skips):
            x = skips[-1]
            for i, (up, stage) in enumerate(zip(self.transpconvs, self.stages)):
                x = stage(torch.cat((up(x), skips[-(i + 2)]), dim=1))
            return x

    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            self.shared_encoder = Encoder()
            self.shared_decoder = Decoder()
            self.task_heads = nn.ModuleDict(
                {"ink": nn.Conv2d(arch["features_per_stage"][0], arch["out_channels"], 1)}
            )

        def forward(self, x):
            return self.task_heads["ink"](self.shared_decoder(self.shared_encoder(x)))

    class LocalDepthFusionStem(nn.Module):
        """BCZYX -> attention-weighted depth sum concatenated with depth max (2 * channels)."""

        def __init__(self, channels):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv3d(1, channels, kernel_size=3, padding=1, bias=False),
                nn.InstanceNorm3d(channels, affine=True),
                nn.LeakyReLU(negative_slope=1e-2, inplace=True),
                nn.Conv3d(channels, channels, kernel_size=3, padding=1, bias=False),
                nn.InstanceNorm3d(channels, affine=True),
                nn.LeakyReLU(negative_slope=1e-2, inplace=True),
            )
            self.attention_logits = nn.Conv3d(channels, 1, kernel_size=1)

        def forward(self, image):
            features = self.features(image)
            # Float32 softmax over depth keeps the attention stable under autocast (as upstream).
            weights = torch.softmax(self.attention_logits(features).float(), dim=2)
            attention = (features * weights.to(features.dtype)).sum(dim=2)
            return torch.cat([attention, features.amax(dim=2)], dim=1)

    class Local3DStem2DUNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.network = Network()
            self.input_depth = int(input_depth)
            self.depth_fusion = LocalDepthFusionStem(arch["stem_3d_channels"])

        def forward(self, image):
            if image.ndim != 5 or image.shape[1] != 1 or image.shape[2] != self.input_depth:
                raise ValueError(
                    f"expected [B, 1, {self.input_depth}, Y, X], got {tuple(image.shape)}"
                )
            return self.network(self.depth_fusion(image))

    return Local3DStem2DUNet(), arch


def classify_extra_keys(
    expected_keys: set[str],
    state: dict[str, Any],
    *,
    equal_fn,
) -> tuple[list[str], list[str]]:
    """Partition extra checkpoint keys into verified known aliases vs unexplained keys."""
    aliases, unexplained = [], []
    for key in sorted(set(state) - expected_keys):
        target = canonical_alias_target(key)
        if target is not None and target in expected_keys and equal_fn(state[key], state[target]):
            aliases.append(key)
        else:
            unexplained.append(key)
    return aliases, unexplained


def load_weights(model, state: dict[str, Any], *, allow_unexpected: bool) -> dict[str, Any]:
    """Load every model tensor from ``state``; tolerate only verified nnU-Net/villa aliases.

    An extra key is accepted as an alias ONLY if its name matches one of the two known
    nnU-Net/villa alias naming schemes (``.all_modules.0/1.`` or ``shared_decoder.encoder.``)
    AND its tensor has the exact same dtype, shape, and values as that canonical target.
    """
    import torch

    def _same_tensor(a, b) -> bool:
        return a.dtype == b.dtype and a.shape == b.shape and bool(torch.equal(a, b))

    expected = model.state_dict()
    missing = sorted(set(expected) - set(state))
    if missing:
        raise ValueError(f"checkpoint is missing {len(missing)} model tensors, e.g. {missing[:5]}")
    aliases, unexplained = classify_extra_keys(set(expected), state, equal_fn=_same_tensor)
    if unexplained and not allow_unexpected:
        raise ValueError(
            f"checkpoint has {len(unexplained)} tensors this network does not use, e.g. "
            f"{unexplained[:5]}. Pass --allow-unexpected-keys only after checking they are "
            "not part of the inference path."
        )
    model.load_state_dict({key: state[key].float() for key in expected}, strict=True)
    return {
        "loaded_tensors": len(expected),
        "alias_keys_ignored": len(aliases),
        "unexpected_keys_ignored": unexplained,
    }


def select_inference_weights(payload: Any) -> tuple[str, dict[str, Any]]:
    """Pick the state dict by upstream's priority order."""
    if not isinstance(payload, dict) or not payload:
        raise ValueError("checkpoint must be a non-empty mapping")
    for name in WEIGHT_CONTAINERS:
        if isinstance(payload.get(name), dict) and payload[name]:
            return name, payload[name]
    if all(hasattr(value, "shape") for value in payload.values()):
        return "<root>", payload
    raise ValueError(f"checkpoint has no model state; expected one of {WEIGHT_CONTAINERS}")


def read_inference_contract(config: Any, manifest: dict[str, Any]) -> dict[str, Any]:
    """Patch size, depth, normalization and AMP dtype from the checkpoint's training config."""
    frozen = manifest["inference"]
    config = config if isinstance(config, dict) else {}
    crop = config.get("crop_size") or config.get("patch_size")
    contract: dict[str, Any] = {
        "has_config": bool(config),
        "input_depth": int(crop[0]) if crop else int(frozen["input_depth"]),
        "patch_size": int(crop[1]) if crop else None,
        "mixed_precision": config.get("mixed_precision"),
    }
    if crop and int(crop[1]) != int(crop[2]):
        raise ValueError(f"flat inference needs square patches, got crop_size {crop}")
    if contract["input_depth"] != int(frozen["input_depth"]):
        raise ValueError(
            f"checkpoint input depth {contract['input_depth']} != frozen {frozen['input_depth']}"
        )
    norm = config.get("image_normalization", frozen["normalization"])
    norm = {"mode": norm} if isinstance(norm, str) else dict(norm or {})
    mode = {"robust": "robust_mad", "mad": "robust_mad"}.get(str(norm.get("mode")), norm.get("mode"))
    percentiles = (float(norm.get("percentile_lower", 1.0)), float(norm.get("percentile_upper", 99.0)))
    if mode != "robust_mad" or percentiles != (1.0, 99.0):
        raise ValueError(
            f"only robust_mad (1, 99) normalization is implemented; checkpoint uses {norm}"
        )
    pad_to = (config.get("model_config") or {}).get("input_pad_depth_to")
    if pad_to not in (None, contract["input_depth"]):
        raise ValueError(f"input_pad_depth_to={pad_to} is not supported by this runner")
    return contract


def resolve_amp_dtype(requested: str, mixed_precision: Any):
    """``auto`` follows the checkpoint's training precision; returns ``(dtype, label)``."""
    import torch

    choice = requested
    if requested == "auto":
        value = str(mixed_precision).strip().lower() if mixed_precision is not None else ""
        if value in {"fp16", "float16", "half"}:
            choice = "fp16"
        elif value in {"bf16", "bfloat16"}:
            choice = "bf16"
        elif value in {"no", "none", "false", "off", "disabled"}:
            choice = "off"
        else:
            choice = "default"
    table = {
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "default": None,
        "off": None,
    }
    return table[choice], choice


def effective_precision_info(amp_label: str, device_type: str) -> dict[str, Any]:
    """Explicit effective precision metadata (never claims FP16 when autocast is off on CPU)."""
    autocast_enabled = device_type == "cuda" and amp_label != "off"
    if not autocast_enabled:
        effective = "fp32"
    elif amp_label in {"fp16", "bf16"}:
        effective = amp_label
    else:
        effective = "cuda_autocast_default"
    return {
        "requested_amp": amp_label,
        "autocast_enabled": autocast_enabled,
        "effective_amp": effective,
    }


def fetch_checkpoint(name: str, spec: dict[str, Any], checkpoint_dir: Path) -> dict[str, Any]:
    """Download one pinned checkpoint and verify its SHA-256 against the frozen manifest."""
    from huggingface_hub import hf_hub_download

    path = Path(
        hf_hub_download(
            repo_id=spec["hf_repo"],
            filename=spec["filename"],
            revision=spec["revision"],
            local_dir=str(checkpoint_dir / name),
        )
    )
    observed = sha256_file(path)
    if spec["sha256"] is None:
        verified = False
    elif observed != spec["sha256"]:
        raise RuntimeError(
            f"{name}: SHA-256 mismatch for {spec['hf_repo']}/{spec['filename']}: "
            f"frozen {spec['sha256']}, downloaded {observed}"
        )
    else:
        verified = True
    return {
        "path": str(path),
        "hf_repo": spec["hf_repo"],
        "filename": spec["filename"],
        "revision": spec["revision"],
        "sha256": observed,
        "sha256_verified_against_freeze": verified,
        "size_bytes": path.stat().st_size,
    }


def load_model(name: str, record: dict[str, Any], manifest: dict[str, Any], args, device):
    import torch

    # weights_only=True: verified safe on all four pinned checkpoints (protocol 2 tensors only).
    payload = torch.load(record["path"], map_location="cpu", weights_only=True)
    container, state = select_inference_weights(payload)
    state = clean_state_dict(state)
    contract = read_inference_contract(payload.get("config"), manifest)
    patch_size = args.patch_size if args.patch_size is not None else contract["patch_size"]
    if patch_size is None:
        raise ValueError(f"{name}: checkpoint has no crop_size; pass --patch-size")
    model, arch = build_ink_model(state, contract["input_depth"])
    load_report = load_weights(model, state, allow_unexpected=args.allow_unexpected_keys)
    amp_dtype, amp_label = resolve_amp_dtype(args.amp, contract["mixed_precision"])
    precision = effective_precision_info(amp_label, device.type)
    model = model.to(device).eval()
    return {
        "name": name,
        "model": model,
        "patch_size": int(patch_size),
        "stride": fi.resolve_stride(patch_size, manifest["inference"]["overlap"]),
        "input_depth": contract["input_depth"],
        "amp_dtype": amp_dtype,
        "info": {
            "weights_container": container,
            "architecture": arch,
            "parameters": sum(p.numel() for p in model.parameters()),
            "patch_size": int(patch_size),
            "patch_size_source": "--patch-size" if args.patch_size is not None else "checkpoint config",
            "checkpoint_mixed_precision": contract["mixed_precision"],
            "amp": precision["effective_amp"],
            **precision,
            **load_report,
        },
    }


def make_predict(entry: dict[str, Any], device, tta: int):
    """Wrap a model as the ``batch -> probabilities`` callable the sliding-window driver uses."""
    import torch
    import torch.nn.functional as F

    model, amp_dtype = entry["model"], entry["amp_dtype"]
    use_autocast = bool(entry["info"]["autocast_enabled"])

    def forward(batch):
        logits = model(batch).float()
        if not torch.isfinite(logits).all():
            raise RuntimeError(f"{entry['name']}: model produced non-finite logits")
        probabilities = logits.sigmoid_()
        if probabilities.shape[-2:] != batch.shape[-2:]:
            probabilities = F.interpolate(
                probabilities, size=batch.shape[-2:], mode="bilinear", align_corners=False
            )
        if not torch.isfinite(probabilities).all():
            raise RuntimeError(f"{entry['name']}: model produced non-finite probabilities")
        return probabilities

    def predict(batch: np.ndarray) -> np.ndarray:
        tensor = torch.from_numpy(batch).to(device, non_blocking=device.type == "cuda")
        with torch.inference_mode(), torch.autocast(
            device.type, dtype=amp_dtype, enabled=use_autocast
        ):
            out = fi.tta_average(forward, tensor, tta)[:, 0].float().cpu().numpy()
        if not np.isfinite(out).all():
            raise RuntimeError(f"{entry['name']}: non-finite probabilities after TTA average")
        return out

    return predict


# ------------------------------------------------------------------------------------------
# S3 streaming, preflight, and content inventory verification
# ------------------------------------------------------------------------------------------


def _s3_fs():
    import s3fs

    return s3fs.S3FileSystem(**S3_OPTIONS)


def verify_s3_inventory(uri: str, expected: dict[str, Any], label: str) -> dict[str, Any]:
    """Verify every S3 object under ``uri`` matches its frozen ``(object_count, total_bytes, sha256)``."""
    fs = _s3_fs()
    prefix = uri.removeprefix("s3://").rstrip("/")
    raw = fs.find(prefix, detail=True)
    entries = [
        (key[len(prefix) :].lstrip("/"), int(info.get("size") or 0), str(info.get("ETag") or ""))
        for key, info in raw.items()
    ]
    observed = benchmark.inventory_digest(entries)
    for field in ("object_count", "total_bytes", "sha256"):
        if observed[field] != expected[field]:
            raise RuntimeError(
                f"S3 content inventory mismatch for {label} ({uri}): "
                f"{field} observed={observed[field]!r} != frozen={expected[field]!r}"
            )
    return observed


def preflight_runtime_and_s3(
    segments: list[tuple[str, dict[str, Any]]],
    manifest: dict[str, Any],
) -> dict[str, Any]:
    """Verify Zarr >= 3 and anonymous S3 CT/label readability BEFORE downloading checkpoints."""
    import zarr

    major = int(zarr.__version__.split(".")[0])
    if major < 3:
        raise RuntimeError(
            f"zarr {zarr.__version__} cannot read Zarr v3 sharded ink labels; "
            'run: pip install -U "zarr>=3.0,<4" "s3fs>=2024.10" "fsspec>=2024.10"'
        )
    level = manifest["inference"]["surface_volume_level"]
    first_tier, first_seg = segments[0]

    # Require and validate pinned CT & label levels across ALL selected segments BEFORE reading
    # ANY CT or label pixels.
    label_probe: tuple[str, dict[str, Any], str] | None = None
    for tier_name, seg in segments:
        sv_inv = seg.get("surface_volume_inventory")
        if not sv_inv or "level" not in sv_inv:
            raise RuntimeError(
                f"preflight: {seg['sample_id']}/{seg['long_id']} is missing pinned "
                "surface_volume_inventory.level; refusing to probe unpinned CT data"
            )
        if str(level) != str(sv_inv["level"]):
            raise RuntimeError(
                f"preflight: {seg['sample_id']}/{seg['long_id']} surface volume level {level!r} "
                f"!= frozen inventory level {sv_inv['level']!r}"
            )
        if manifest["tiers"][tier_name].get("requires_labels"):
            pinned_inv = (seg.get("labels") or {}).get("inventory")
            if not pinned_inv or "level" not in pinned_inv:
                raise RuntimeError(
                    f"preflight: {seg['sample_id']}/{seg['long_id']} is missing pinned "
                    "labels.inventory.level; refusing to probe unpinned labels"
                )
            base = seg["labels"]["uri"].rstrip("/")
            levels = label_levels(f"{base}/inklabels.zarr")
            native_hw = tuple(seg["surface_volume_shape_zyx"][1:])
            lvl, _, _ = fi.pick_label_level(levels, native_hw)
            if str(lvl) != str(pinned_inv["level"]):
                raise RuntimeError(
                    f"preflight: picked label level {lvl!r} != frozen inventory level "
                    f"{pinned_inv['level']!r}; refusing to probe an unverified label level"
                )
            if label_probe is None:
                label_probe = (tier_name, seg, lvl)

    # Both CT and label level pins verified: now probe one CT pixel and (if labeled) one label pixel.
    sv_arr = open_s3_array(first_seg["surface_volume_uri"], level)
    _ = np.asarray(sv_arr[0, :1, :1])
    report: dict[str, Any] = {
        "zarr_version": zarr.__version__,
        "ct_probe_segment": f"{first_tier}:{first_seg['sample_id']}/{first_seg['long_id']}",
        "ct_probe_shape": list(sv_arr.shape),
        "label_probe_segment": None,
    }
    if label_probe is not None:
        tier_name, seg, lvl = label_probe
        base = seg["labels"]["uri"].rstrip("/")
        lb_arr = open_s3_array(f"{base}/inklabels.zarr", lvl)
        _ = np.asarray(lb_arr[:1, :1])
        report["label_probe_segment"] = f"{tier_name}:{seg['sample_id']}/{seg['long_id']}"
        report["label_probe_level"] = lvl
    return report


def open_s3_array(uri: str, component: str = ""):
    import zarr

    url = uri.rstrip("/") + (f"/{component}" if component else "")
    return zarr.open_array(url, mode="r", storage_options=S3_OPTIONS)


def crop_roi(shape_hw: tuple[int, int], roi: list[int] | None) -> tuple[slice, slice]:
    """``--roi Y0,Y1,X0,X1`` as slices, checked against the segment's native grid."""
    if roi is None:
        return slice(None), slice(None)
    r0, r1, c0, c1 = fi.validate_roi_bounds(shape_hw, (roi[0], roi[1], roi[2], roi[3]))
    return slice(r0, r1), slice(c0, c1)


def compute_union_fetch_bounds(
    native_hw: tuple[int, int],
    roi: list[int] | None,
    model_grids: list[tuple[int, int]],
) -> tuple[int, int, int, int]:
    """Bounding box ``(y0, y1, x0, x1)`` covering every model's parent tiles intersecting ``roi``."""
    height, width = native_hw
    if roi is None:
        return 0, height, 0, width
    roi_bounds = fi.validate_roi_bounds(native_hw, (roi[0], roi[1], roi[2], roi[3]))
    boxes = [fi.roi_fetch_bounds(native_hw, patch, stride, roi_bounds) for patch, stride in model_grids]
    return (
        min(b[0] for b in boxes),
        max(b[1] for b in boxes),
        min(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )


def load_surface_volume(
    seg: dict[str, Any],
    level: str,
    fetch_bounds: tuple[int, int, int, int] | None = None,
) -> tuple[np.ndarray, tuple[int, int], dict[str, Any] | None]:
    """Verify frozen S3 inventory before and after streaming the ``[Z, H, W]`` uint8 slab."""
    verified_inv = None
    pinned_inv = seg.get("surface_volume_inventory")
    sv_uri = seg["surface_volume_uri"].rstrip("/") + f"/{level}"
    if pinned_inv:
        if str(level) != str(pinned_inv["level"]):
            raise RuntimeError(
                f"{seg['sample_id']}/{seg['long_id']}: requested surface volume level {level!r} "
                f"does not match frozen inventory level {pinned_inv['level']!r}"
            )
        verified_inv = verify_s3_inventory(
            sv_uri, pinned_inv, f"{seg['sample_id']}/{seg['long_id']} surface_volume/{level} (pre)"
        )
    array = open_s3_array(seg["surface_volume_uri"], level)
    expected = tuple(seg["surface_volume_shape_zyx"])
    if tuple(array.shape) != expected:
        raise RuntimeError(
            f"{seg['sample_id']}/{seg['long_id']}: surface volume shape {tuple(array.shape)} "
            f"differs from the frozen manifest {expected}; the data changed since the freeze"
        )
    if fetch_bounds is None:
        y0, y1, x0, x1 = 0, expected[1], 0, expected[2]
    else:
        y0, y1, x0, x1 = fetch_bounds
    volume = np.asarray(array[:, y0:y1, x0:x1])
    if volume.dtype != np.uint8:
        raise RuntimeError(f"expected a uint8 surface volume, got {volume.dtype}")
    if pinned_inv:
        verify_s3_inventory(
            sv_uri, pinned_inv, f"{seg['sample_id']}/{seg['long_id']} surface_volume/{level} (post)"
        )
    return volume, (y0, x0), verified_inv


def label_levels(uri: str) -> dict[str, tuple[int, int]]:
    """Shapes of every level of one OME-Zarr label pyramid."""
    import zarr

    if int(zarr.__version__.split(".")[0]) < 3:
        raise RuntimeError(
            f"zarr {zarr.__version__} cannot read the Zarr v3 sharded ink labels; "
            'run: pip install -U "zarr>=3"'
        )
    group = zarr.open_group(uri.rstrip("/"), mode="r", storage_options=S3_OPTIONS)
    attrs = dict(group.attrs)
    multiscales = (attrs.get("ome") or attrs)["multiscales"]
    paths = [dataset["path"] for dataset in multiscales[0]["datasets"]]
    return {path: tuple(int(v) for v in group[path].shape) for path in paths}


def _verify_label_inventories(
    base: str, pinned_inv: dict[str, Any], ident: str, phase: str
) -> dict[str, Any]:
    lvl_pin = str(pinned_inv["level"])
    verified: dict[str, Any] = {}
    for arr_name in ("inklabels", "supervision"):
        z_key = f"{arr_name}_zarr_json"
        l_key = f"{arr_name}_level_{lvl_pin}"
        verified[z_key] = verify_s3_inventory(
            f"{base}/{arr_name}.zarr/zarr.json", pinned_inv[z_key], f"{ident} {z_key} ({phase})"
        )
        verified[l_key] = verify_s3_inventory(
            f"{base}/{arr_name}.zarr/{lvl_pin}", pinned_inv[l_key], f"{ident} {l_key} ({phase})"
        )
    return verified


def load_labels(seg: dict[str, Any], roi: list[int] | None = None) -> dict[str, Any]:
    """Verify frozen label level & inventory (pre + post read), then resample onto native grid."""
    base = seg["labels"]["uri"].rstrip("/")
    ident = f"{seg['sample_id']}/{seg['long_id']}"
    native_hw = tuple(seg["surface_volume_shape_zyx"][1:])
    level, scale_y, scale_x = fi.pick_label_level(label_levels(f"{base}/inklabels.zarr"), native_hw)
    pinned_inv = seg["labels"].get("inventory")
    verified_inv: dict[str, Any] = {}
    if pinned_inv:
        pinned_level = str(pinned_inv["level"])
        if str(level) != pinned_level:
            raise RuntimeError(
                f"{ident}: picked label pyramid level {level!r} does not match frozen "
                f"inventory level {pinned_level!r}; refusing to score an unverified level"
            )
        verified_inv = _verify_label_inventories(base, pinned_inv, ident, "pre")
    rows, cols = crop_roi(native_hw, roi)
    arrays = {}
    for name in ("inklabels", "supervision"):
        source = np.asarray(open_s3_array(f"{base}/{name}.zarr", level)[:])
        arrays[name] = (fi.resample_nearest(source, native_hw) > 0)[rows, cols]
    if pinned_inv:
        _verify_label_inventories(base, pinned_inv, ident, "post")
    return {
        "ink": arrays["inklabels"],
        "region": arrays["supervision"],
        "info": {
            "label_level": level,
            "scale_native_over_label": [scale_y, scale_x],
            "n_ink_native": int((arrays["inklabels"] & arrays["supervision"]).sum()),
            "n_region_native": int(arrays["supervision"].sum()),
            "inventory_verified": bool(pinned_inv),
            "inventory": verified_inv or None,
        },
    }


def read_published_tiff(uri: str) -> np.ndarray:
    """A team-published uint8 prediction TIFF (LZW): tifffile if it can, else Pillow."""
    import fsspec

    with fsspec.open(uri, "rb", **S3_OPTIONS) as fh:
        data = fh.read()
    try:
        import tifffile

        return np.asarray(tifffile.imread(io.BytesIO(data)))
    except Exception:  # noqa: BLE001 - LZW needs imagecodecs, which is not installed here
        from PIL import Image

        Image.MAX_IMAGE_PIXELS = 400_000_000
        return np.asarray(Image.open(io.BytesIO(data)))


def published_parity(
    uri: str,
    maps: dict[str, np.ndarray],
    *,
    roi: list[int] | None = None,
    expected_native_hw: tuple[int, int] | None = None,
    expected_inventory: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare our uint8 forward and reverse maps with the team's published prediction.

    Informational cross-check only (activation parity is established beforehand by
    ``scripts/colab_villa_parity_check.py``). When ``roi`` is set, checks full TIFF dimensions
    against ``expected_native_hw`` before slicing to the same parent coordinates.
    """
    inv_verified = None
    if expected_inventory:
        try:
            inv_verified = verify_s3_inventory(uri, expected_inventory, f"published TIFF {uri}")
        except Exception as exc:  # noqa: BLE001
            return {
                "uri": uri,
                "available": False,
                "inventory_mismatch": True,
                "error": f"{type(exc).__name__}: {exc}",
            }
    try:
        published = read_published_tiff(uri)
    except Exception as exc:  # noqa: BLE001 - informational check
        return {"uri": uri, "available": False, "error": f"{type(exc).__name__}: {exc}"}
    full_shape = list(published.shape)
    if expected_native_hw is not None and tuple(published.shape[:2]) != tuple(expected_native_hw):
        return {
            "uri": uri,
            "available": True,
            "full_shape": full_shape,
            "expected_native_hw": list(expected_native_hw),
            "roi": roi,
            "inventory_verified": inv_verified is not None,
            "forward": {"comparable": False, "reason": "published full shape != native parent grid"},
            "reverse": {"comparable": False, "reason": "published full shape != native parent grid"},
        }
    if roi is not None:
        r0, r1, c0, c1 = fi.validate_roi_bounds(
            (published.shape[0], published.shape[1]), (roi[0], roi[1], roi[2], roi[3])
        )
        published = published[r0:r1, c0:c1]
    out: dict[str, Any] = {
        "uri": uri,
        "available": True,
        "full_shape": full_shape,
        "shape": list(published.shape),
        "roi": roi,
        "inventory_verified": inv_verified is not None,
    }
    for name in ("forward", "reverse"):
        ours = fi.to_uint8(maps[name])
        if ours.shape != published.shape:
            out[name] = {"comparable": False, "our_shape": list(ours.shape)}
            continue
        diff = np.abs(ours.astype(np.int16) - published.astype(np.int16))
        covered = (ours > 0) | (published > 0)
        out[name] = {
            "comparable": True,
            "mean_abs_diff_levels": float(diff[covered].mean()) if covered.any() else 0.0,
            "max_abs_diff_levels": int(diff.max()),
            "fraction_within_1_level": float((diff[covered] <= 1).mean()) if covered.any() else 1.0,
            "pearson": metrics.pearson(ours, published, covered),
        }
    comparable = [n for n in ("forward", "reverse") if out[n].get("comparable")]
    if comparable:
        out["closest_direction"] = min(comparable, key=lambda n: out[n]["mean_abs_diff_levels"])
    return out


# ------------------------------------------------------------------------------------------
# Planning (no torch, no network): shared by --dry-run and the real run
# ------------------------------------------------------------------------------------------


def plan_windows(depth: int, input_depth: int, z_offsets: list[int], shift: int) -> dict[str, Any]:
    """Every Z window one segment is run with. Raises if a requested z offset does not fit."""
    nominal_surface = depth // 2
    plan: dict[str, Any] = {
        "depth": depth,
        "nominal_surface_layer": nominal_surface,
        "feasible_offset_range": list(fi.feasible_offset_range(depth, input_depth)),
        "forward": [
            fi.select_layer_indices(depth, input_depth, offset=o).tolist() for o in z_offsets
        ],
        "reverse": [
            fi.select_layer_indices(depth, input_depth, offset=o, direction="reverse").tolist()
            for o in z_offsets
        ],
        "shifted": {},
    }
    for label, requested in (("shifted_minus", -abs(shift)), ("shifted_plus", abs(shift))):
        applied = fi.clamp_offset(depth, input_depth, requested)
        if applied == 0:
            plan["shifted"][label] = {
                "requested": requested,
                "applied": 0,
                "skipped": True,
                "off_sheet": False,
                "reason": "volume depth leaves no room to shift",
            }
            continue
        layers = fi.select_layer_indices(depth, input_depth, offset=applied).tolist()
        contains_surface = nominal_surface in layers
        plan["shifted"][label] = {
            "requested": requested,
            "applied": applied,
            "clamped": applied != requested,
            "skipped": False,
            "layers": layers,
            "contains_nominal_surface": contains_surface,
            "off_sheet": not contains_surface,
        }
    return plan


def select_segments(manifest: dict[str, Any], args) -> list[tuple[str, dict[str, Any]]]:
    chosen = []
    for tier_name, seg in benchmark.iter_segments(manifest):
        if args.tiers and tier_name not in args.tiers:
            continue
        ident = f"{seg['sample_id']}/{seg['long_id']}"
        if args.segments and not any(token in ident for token in args.segments):
            continue
        chosen.append((tier_name, seg))
    if not chosen:
        raise SystemExit("no segments selected: check --tiers / --segments")
    return chosen


# ------------------------------------------------------------------------------------------
# Rendering (labeled inspection panels + unlabeled blinded-review panels)
# ------------------------------------------------------------------------------------------


def _stretch(image: np.ndarray, low: float, high: float) -> np.ndarray:
    if high <= low:
        return np.zeros(image.shape, dtype=np.uint8)
    return (np.clip((image.astype(np.float32) - low) / (high - low), 0, 1) * 255).astype(np.uint8)


def _display_window(ct_slice: np.ndarray, forward: np.ndarray) -> tuple[float, float]:
    papyrus = ct_slice > 0
    inside = forward[papyrus] if papyrus.any() else forward.ravel()
    low, high = float(np.median(inside)), float(np.quantile(inside, 0.995))
    if high <= low:
        low, high = 0.0, 1.0
    return low, high


def save_inspection_png(
    path: Path,
    ct_slice: np.ndarray,
    panels: list[tuple[str, np.ndarray]],
    *,
    pixel_size_um: float,
    max_side: int = 1400,
) -> dict[str, Any]:
    """CT middle slice next to the forward map and its negative controls, with a 1 cm bar.

    Every probability panel uses the SAME display window (taken from the forward map), so a
    control that looks empty is empty rather than differently stretched.
    """
    from PIL import Image, ImageDraw

    papyrus = ct_slice > 0
    low, high = _display_window(ct_slice, panels[0][1])
    ct_values = ct_slice[papyrus] if papyrus.any() else ct_slice.ravel()
    ct_low, ct_high = (float(v) for v in np.percentile(ct_values, (1, 99)))

    height, width = ct_slice.shape
    scale = min(1.0, max_side / max(height, width))
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    images = [("CT middle slice", _stretch(ct_slice, ct_low, ct_high))]
    images += [(title, _stretch(image, low, high)) for title, image in panels]
    tiles = [(t, Image.fromarray(a).resize(size, Image.Resampling.BOX)) for t, a in images]

    title_h, gap = 20, 6
    stack_vertically = width >= height
    if stack_vertically:
        canvas = Image.new("L", (size[0], len(tiles) * (size[1] + title_h + gap)), 0)
    else:
        canvas = Image.new("L", (len(tiles) * (size[0] + gap), size[1] + title_h), 0)
    draw = ImageDraw.Draw(canvas)
    for index, (title, tile) in enumerate(tiles):
        x = 0 if stack_vertically else index * (size[0] + gap)
        y = index * (size[1] + title_h + gap) if stack_vertically else 0
        draw.text((x + 4, y + 4), title, fill=255)
        canvas.paste(tile, (x, y + title_h))
        if index == 0:
            bar = max(1, round(10_000.0 / pixel_size_um * scale))  # 1 cm in output pixels
            bx, by = x + 12, y + title_h + size[1] - 22
            draw.rectangle((bx - 2, by - 2, bx + bar + 2, by + 8), fill=0)
            draw.rectangle((bx, by, bx + bar, by + 6), fill=255)
            draw.text((bx, by - 16), "1 cm", fill=255)
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)
    return {"display_window": [low, high], "downscale": scale, "panels": [t for t, _ in images]}


def save_blinded_panels(
    blinded_dir: Path,
    ct_slice: np.ndarray,
    maps: dict[str, np.ndarray],
    *,
    sample_id: str,
    segment_id: str,
    model_name: str,
    max_side: int = 1400,
) -> list[dict[str, Any]]:
    """Write unlabeled individual PNGs with cryptographically random opaque IDs for blind review.

    No model name, scroll ID, or Forward/Reverse/Shifted label appears in the filename or pixels,
    and IDs cannot be inverted from the public seed or manifest. All conditions for one
    segment/model share the forward display window so controls are not contrast-amplified.
    """
    from PIL import Image

    low, high = _display_window(ct_slice, maps["forward"])
    height, width = ct_slice.shape
    scale = min(1.0, max_side / max(height, width))
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    blinded_dir.mkdir(parents=True, exist_ok=True)

    entries: list[dict[str, Any]] = []
    for condition, arr in sorted(maps.items()):
        token = secrets.token_hex(8)
        filename = f"panel_{token}.png"
        out_path = blinded_dir / filename
        img = Image.fromarray(_stretch(arr, low, high)).resize(size, Image.Resampling.BOX)
        img.save(out_path)
        entries.append(
            {
                "opaque_id": token,
                "file": f"blinded/{filename}",
                "sample_id": sample_id,
                "segment_id": segment_id,
                "model": model_name,
                "condition": condition,
                "display_window": [low, high],
            }
        )
    return entries


def save_tiff(path: Path, probability: np.ndarray) -> None:
    import tifffile

    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        tifffile.imwrite(path, fi.to_uint8(probability), compression="zlib")
    except Exception:  # noqa: BLE001 - fall back to an uncompressed TIFF
        tifffile.imwrite(path, fi.to_uint8(probability))


# ------------------------------------------------------------------------------------------
# One segment x one model
# ------------------------------------------------------------------------------------------


def array_sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def format_metric(value: float | None, spec: str = ".4f") -> str:
    return "NA" if value is None else format(value, spec)


def format_done_line(ident: str, model_name: str, record: dict[str, Any]) -> str:
    """Human-readable progress line that safely prints ``NA`` for empty/single-class ROIs."""
    line = f"[done] {ident} {model_name}: {record['seconds']['total']:.0f}s"
    if record["vram"]:
        line += f" peak VRAM {record['vram']['peak_allocated_mib']:.0f} MiB"
    if record["metrics"]:
        fwd = record["metrics"]["forward"]
        line += (
            f" | n={fwd['n_ink']}/{fwd['n_pixels']}"
            f" AUC {format_metric(fwd['auc'])}"
            f" bAcc {format_metric(fwd['bacc@0.5'])}"
            f" Dice {format_metric(fwd['dice_best'])}"
            f" bg@80 {format_metric(fwd['bg_at_80_recall'], '.3f')}"
            f" | reverse AUC {format_metric(record['reverse_depth_auc'])}"
        )
    return line


def run_segment_model(
    tier_name,
    seg,
    volume,
    fetch_origin: tuple[int, int],
    sv_inventory: dict[str, Any] | None,
    labels,
    entry,
    manifest,
    args,
    device,
    run_dir,
    blinded_key_entries: list[dict[str, Any]],
):
    import torch

    depth = volume.shape[0]
    native_hw = (int(seg["surface_volume_shape_zyx"][1]), int(seg["surface_volume_shape_zyx"][2]))
    roi_bounds = (
        fi.validate_roi_bounds(native_hw, (args.roi[0], args.roi[1], args.roi[2], args.roi[3]))
        if args.roi is not None
        else None
    )
    plan = plan_windows(depth, entry["input_depth"], args.z_offsets, args.control_shift)
    predict = make_predict(entry, device, args.tta)
    common = {
        "patch_size": entry["patch_size"],
        "stride": entry["stride"],
        "batch_size": entry["batch_size"],
        "workers": args.workers,
        "parent_hw": native_hw,
        "roi_bounds": roi_bounds,
        "fetch_origin": fetch_origin,
    }
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    timings: dict[str, float] = {}
    tiles: dict[str, int] = {}

    # Forward and reversed-depth maps, averaged over the requested z offsets.
    fetch_y0, fetch_x0 = fetch_origin
    if roi_bounds is not None:
        my0, my1, mx0, mx1 = fi.roi_fetch_bounds(
            native_hw, entry["patch_size"], entry["stride"], roi_bounds
        )
        model_slab_slice = (
            slice(my0 - fetch_y0, my1 - fetch_y0),
            slice(mx0 - fetch_x0, mx1 - fetch_x0),
        )
    else:
        model_slab_slice = (slice(None), slice(None))
    sums: dict[str, np.ndarray] = {}
    for offset, layers in zip(args.z_offsets, plan["forward"]):
        tick = time.perf_counter()
        window = volume[layers[0] : layers[-1] + 1]
        result, tiles = fi.sliding_window_predict(window, predict, reverse=True, **common)
        if tiles["tiles_evaluated"] + tiles["tiles_skipped_empty"] != tiles["tiles"]:
            raise RuntimeError(f"tile count reconciliation failed: {tiles}")
        model_has_data = bool(window[:, model_slab_slice[0], model_slab_slice[1]].any())
        if tiles["tiles"] > 0 and tiles["tiles_evaluated"] == 0 and model_has_data:
            raise RuntimeError(
                f"zero tiles evaluated on non-empty window for {seg['sample_id']}/{seg['long_id']}"
            )
        for name, value in result.items():
            sums[name] = sums[name] + value if name in sums else value
        timings[f"forward+reverse@z{offset:+d}"] = time.perf_counter() - tick
    maps = {name: (value / len(plan["forward"])).astype(np.float32) for name, value in sums.items()}

    # Shifted-Z control: forward order, window moved along the surface normal.
    for label, spec in plan["shifted"].items():
        if spec["skipped"]:
            continue
        tick = time.perf_counter()
        window = volume[spec["layers"][0] : spec["layers"][-1] + 1]
        result, _ = fi.sliding_window_predict(window, predict, reverse=False, **common)
        maps[label] = result["forward"]
        timings[label] = time.perf_counter() - tick

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    vram = (
        {
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        }
        if device.type == "cuda"
        else None
    )

    fetch_y0, fetch_x0 = fetch_origin
    if roi_bounds is not None:
        r0, r1, c0, c1 = roi_bounds
        ct_slice = volume[depth // 2, r0 - fetch_y0 : r1 - fetch_y0, c0 - fetch_x0 : c1 - fetch_x0]
    else:
        ct_slice = volume[depth // 2]
    papyrus = ct_slice > 0
    prediction_hashes = {
        name: {
            "float32_sha256": array_sha256(arr.astype(np.float32, copy=False)),
            "uint8_sha256": array_sha256(fi.to_uint8(arr)),
        }
        for name, arr in sorted(maps.items())
    }
    record: dict[str, Any] = {
        "tier": tier_name,
        "sample_id": seg["sample_id"],
        "segment": seg["long_id"],
        "model": entry["name"],
        "surface_volume_inventory_verified": sv_inventory is not None,
        "surface_volume_inventory": sv_inventory,
        "settings": {
            "patch_size": entry["patch_size"],
            "stride": entry["stride"],
            "batch_size": entry["batch_size"],
            "tta": args.tta,
            "z_offsets": args.z_offsets,
            "control_shift": args.control_shift,
            "roi": args.roi,
            "requested_amp": entry["info"]["requested_amp"],
            "effective_amp": entry["info"]["effective_amp"],
            "autocast_enabled": entry["info"]["autocast_enabled"],
            "amp": entry["info"]["effective_amp"],
        },
        "windows": plan,
        "tiles": tiles,
        "seconds": {"total": elapsed, **timings},
        "vram": vram,
        "prediction_sha256": prediction_hashes,
        "label_free": {n: metrics.label_free_stats(m, papyrus) for n, m in maps.items()},
        "correlation_with_forward": {
            n: metrics.pearson(maps["forward"], m, papyrus) for n, m in maps.items() if n != "forward"
        },
        "metrics": None,
        "outputs": {},
    }
    if labels is not None:
        scoring = manifest["scoring"]
        record["labels"] = labels["info"]
        record["metrics"] = {
            name: metrics.score_segment(
                value,
                labels["ink"],
                labels["region"],
                bacc_threshold=scoring["bacc_threshold"],
                dice_thresholds=scoring["dice_thresholds"],
                bg_recall=scoring["bg_recall"],
            )
            for name, value in maps.items()
        }
        record["reverse_depth_auc"] = record["metrics"]["reverse"]["auc"]
    uri = (seg.get("published_predictions") or {}).get(entry["name"])
    if uri and not args.skip_parity:
        pub_inv = (seg.get("published_predictions_inventory") or {}).get(entry["name"])
        record["published_parity"] = published_parity(
            uri,
            maps,
            roi=args.roi,
            expected_native_hw=native_hw,
            expected_inventory=pub_inv,
        )

    stem = f"{seg['sample_id']}_{seg['segment_id']}_{entry['name']}"
    if not args.no_png:
        panels = [("Forward ink", maps["forward"]), ("Reverse negative control", maps["reverse"])]
        panels += [
            (f"Shifted Z {plan['shifted'][label]['applied']:+d} control", maps[label])
            for label in ("shifted_minus", "shifted_plus")
            if label in maps
        ]
        png = run_dir / "png" / f"{stem}.png"
        record["render"] = save_inspection_png(
            png, ct_slice, panels, pixel_size_um=float(seg["pixel_size_um"])
        )
        record["outputs"]["png"] = png.relative_to(run_dir).as_posix()
        blinded = save_blinded_panels(
            run_dir / "blinded",
            ct_slice,
            maps,
            sample_id=seg["sample_id"],
            segment_id=seg["segment_id"],
            model_name=entry["name"],
        )
        blinded_key_entries.extend(blinded)
        # Never expose panel opaque IDs inside identified metrics.json (keeps blind review clean).
        record["outputs"]["blinded_panel_count"] = len(blinded)
    if not args.no_tif:
        for name, value in maps.items():
            tif = run_dir / "pred" / f"{stem}_{name}.tif"
            save_tiff(tif, value)
            record["outputs"][f"tif_{name}"] = tif.relative_to(run_dir).as_posix()
    return record


# ------------------------------------------------------------------------------------------
# Environment, receipts, parity-receipt link, CLI
# ------------------------------------------------------------------------------------------


def package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in RUNTIME_PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def repo_head() -> str | None:
    try:
        done = subprocess.run(
            ["git", "-C", str(repo_root()), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def validate_run_id(run_id: str) -> str:
    if not _RUN_ID_RE.fullmatch(run_id) or run_id in {".", ".."}:
        raise ValueError(
            f"invalid --run-id {run_id!r}: must match {_RUN_ID_RE.pattern} with no path separators"
        )
    return run_id


def check_workstation_guard(*, platform_name: str | None = None, os_name: str | None = None) -> None:
    """Refuse heavy PyTorch execution on the Windows workstation (INVARIANTS.md / AGENTS.md)."""
    p = (platform_name if platform_name is not None else platform.system()).lower()
    o = (os_name if os_name is not None else os.name).lower()
    if o == "nt" or p.startswith("win"):
        raise SystemExit(
            "Refusing to run heavy PyTorch inference on the Windows workstation. "
            "INVARIANTS.md / AGENTS.md: run this script on Google Colab Pro+ Blackwell "
            "(use --dry-run locally)."
        )


def check_target_free_space_before_mkdir(targets: list[Path], min_free_gb: float) -> dict[str, float]:
    """Check free space on each target path's drive BEFORE creating any directory."""
    if not math.isfinite(min_free_gb) or min_free_gb < MIN_FREE_GB_FLOOR:
        raise ValueError(
            f"min_free_gb={min_free_gb!r} must be finite and >= {MIN_FREE_GB_FLOOR} GB"
        )
    observed: dict[str, float] = {}
    for target in targets:
        free = free_space_gb(target)
        observed[str(target)] = round(free, 2)
        if not math.isfinite(free) or free < min_free_gb:
            raise SystemExit(
                f"{target}: only {free:.1f} GB free (< {min_free_gb:.1f} GB); "
                "refusing to create directories or write outputs"
            )
    return observed


def _verify_parity_mode_report(
    mode_name: str,
    report: Any,
    tolerances: dict[str, float],
    *,
    receipt_path: Path,
    model_name: str,
) -> None:
    if not isinstance(report, dict) or report.get("passed") is not True:
        raise ValueError(
            f"{receipt_path}: model {model_name!r} {mode_name} comparison missing or passed != true"
        )
    diffs = report.get("diffs")
    if not isinstance(diffs, dict):
        raise TypeError(f"{receipt_path}: model {model_name!r} {mode_name} missing diffs dict")
    # Every recorded difference (including mean_abs and any extra fields) must be finite and >= 0.
    for diff_key, diff_val in diffs.items():
        if (
            not isinstance(diff_val, (int, float))
            or isinstance(diff_val, bool)
            or not math.isfinite(diff_val)
            or float(diff_val) < 0.0
        ):
            raise ValueError(
                f"{receipt_path}: model {model_name!r} {mode_name}.{diff_key}={diff_val!r} "
                "must be a finite non-negative number"
            )
    for metric_key, max_allowed in tolerances.items():
        val = diffs.get(metric_key)
        if val is None:
            raise ValueError(
                f"{receipt_path}: model {model_name!r} {mode_name}.{metric_key} is missing"
            )
        if float(val) > max_allowed:
            raise ValueError(
                f"{receipt_path}: model {model_name!r} {mode_name}.{metric_key}={val:.3e} "
                f"exceeds tolerance {max_allowed:.3e}"
            )
        mean_key = metric_key.replace("_max_abs", "_mean_abs")
        mean_val = diffs.get(mean_key)
        if mean_val is None:
            raise ValueError(
                f"{receipt_path}: model {model_name!r} {mode_name}.{mean_key} is missing"
            )
        if float(mean_val) > float(val) + 1e-12:
            raise ValueError(
                f"{receipt_path}: model {model_name!r} {mode_name}.{mean_key}={mean_val:.3e} "
                f"exceeds {metric_key}={val:.3e}"
            )


def verify_parity_receipt(
    receipt_path: Path,
    *,
    expected_freeze_digest: str,
    required_models: list[str],
    expected_checkpoints: dict[str, Any],
    expected_code_sha256: dict[str, str],
) -> dict[str, Any]:
    """Strictly validate a pre-holdout Villa activation parity & deterministic replay receipt."""
    data = benchmark.load_json_strict(receipt_path)
    if not isinstance(data, dict):
        raise TypeError(f"{receipt_path}: parity receipt must be a JSON object")
    if data.get("all_passed") is not True:
        raise ValueError(f"{receipt_path}: parity receipt did not pass (all_passed != true)")
    if data.get("villa_commit") != VILLA_PINNED_COMMIT:
        raise ValueError(
            f"{receipt_path}: villa_commit {data.get('villa_commit')!r} != {VILLA_PINNED_COMMIT!r}"
        )
    if data.get("freeze_digest") != expected_freeze_digest:
        raise ValueError(
            f"{receipt_path}: freeze_digest {data.get('freeze_digest')!r} "
            f"!= manifest freeze {expected_freeze_digest!r}"
        )
    if data.get("code_sha256") != expected_code_sha256:
        raise ValueError(
            f"{receipt_path}: code_sha256 in parity receipt does not match current repository code "
            "(re-run scripts/colab_villa_parity_check.py on this commit)"
        )
    env = data.get("environment")
    if not isinstance(env, dict):
        raise TypeError(f"{receipt_path}: missing runtime environment metadata")
    if not str(env.get("device") or "").startswith("cuda") or not str(env.get("gpu") or "").strip():
        raise ValueError(f"{receipt_path}: parity receipt must be measured on a CUDA GPU runtime")
    if (
        env.get("cudnn_deterministic") is not True
        or env.get("cudnn_benchmark") is not False
        or env.get("cuda_matmul_allow_tf32") is not False
        or env.get("cudnn_allow_tf32") is not False
    ):
        raise ValueError(
            f"{receipt_path}: parity receipt backend determinism/TF32 flags do not match "
            "deployment settings (cudnn_deterministic=True, cudnn_benchmark=False, allow_tf32=False)"
        )

    per_model = data.get("models")
    if not isinstance(per_model, dict):
        raise TypeError(f"{receipt_path}: missing per-model parity measurements")
    verified_amp: dict[str, str] = {}
    for name in required_models:
        entry = per_model.get(name)
        if not isinstance(entry, dict) or entry.get("passed") is not True:
            raise ValueError(f"{receipt_path}: model {name!r} did not pass pre-holdout parity")
        if entry.get("replay_match") is not True:
            raise ValueError(f"{receipt_path}: model {name!r} did not pass deterministic replay")
        sha1 = entry.get("replay_run1_sha256")
        sha2 = entry.get("replay_run2_sha256")
        if (
            not isinstance(sha1, str)
            or not isinstance(sha2, str)
            or not _HEX64_RE.fullmatch(sha1)
            or not _HEX64_RE.fullmatch(sha2)
            or sha1 != sha2
        ):
            raise ValueError(
                f"{receipt_path}: model {name!r} replay hashes missing, malformed, or unequal"
            )
        if entry.get("effective_amp") != "fp16":
            raise ValueError(
                f"{receipt_path}: model {name!r} effective_amp={entry.get('effective_amp')!r}, "
                "expected 'fp16' on CUDA"
            )
        pinned_sha = (expected_checkpoints.get(name) or {}).get("sha256")
        if not pinned_sha or entry.get("checkpoint_sha256") != pinned_sha:
            raise ValueError(
                f"{receipt_path}: model {name!r} checkpoint_sha256 mismatch vs frozen manifest"
            )
        _verify_parity_mode_report(
            "fp32", entry.get("fp32"), PARITY_FP32_TOLERANCES, receipt_path=receipt_path, model_name=name
        )
        _verify_parity_mode_report(
            "deployment_amp",
            entry.get("deployment_amp"),
            PARITY_FP16_TOLERANCES,
            receipt_path=receipt_path,
            model_name=name,
        )
        verified_amp[name] = str(entry["effective_amp"])
    return {
        "path": str(receipt_path),
        "sha256": sha256_file(receipt_path),
        "villa_commit": data["villa_commit"],
        "gpu": env["gpu"],
        "models_verified": sorted(required_models),
        "verified_effective_amp": verified_amp,
    }


def deterministic_results_digest(records: list[dict[str, Any]]) -> str:
    """Timing-free, path-free canonical SHA-256 of scored metrics and prediction array hashes."""
    stripped = [
        {
            "tier": r["tier"],
            "sample_id": r["sample_id"],
            "segment": r["segment"],
            "model": r["model"],
            "tiles": r["tiles"],
            "prediction_sha256": r["prediction_sha256"],
            "label_free": r["label_free"],
            "correlation_with_forward": r["correlation_with_forward"],
            "metrics": r["metrics"],
            "reverse_depth_auc": r.get("reverse_depth_auc"),
        }
        for r in records
    ]
    return benchmark.canonical_sha256(stripped)


def upstream_self_check() -> dict[str, Any]:
    """Compare the NumPy reference blend map with torch's own Hann window, as upstream builds it."""
    import torch

    worst = 0.0
    for patch in (128, 384):
        window = torch.outer(
            torch.hann_window(patch, periodic=False, dtype=torch.float32),
            torch.hann_window(patch, periodic=False, dtype=torch.float32),
        )
        window /= torch.clamp(window.max(), min=torch.finfo(window.dtype).eps)
        reference = torch.clamp(window, min=0.001).numpy()
        worst = max(worst, float(np.abs(reference - fi.hann_importance_map(patch)).max()))
    if worst > 1e-6:
        raise RuntimeError(f"Hann blend map differs from torch's by {worst:.3g}")
    report: dict[str, Any] = {
        "hann_map_max_abs_diff_vs_torch": worst,
        "auc_max_abs_diff_vs_sklearn": None,
    }
    try:
        from sklearn.metrics import roc_auc_score
    except ImportError:
        return report
    # Tie-heavy synthetic scores: the case where a naive rank AUC goes wrong.
    rng = np.random.default_rng(0)
    truth = rng.random(20_000) < 0.3
    scores = np.round(rng.random(20_000) * 0.5 + truth * 0.2, 2)
    gap = abs(metrics.roc_auc(scores, truth) - float(roc_auc_score(truth, scores)))
    if gap > 1e-9:
        raise RuntimeError(f"roc_auc disagrees with scikit-learn by {gap:.3g}")
    report["auc_max_abs_diff_vs_sklearn"] = gap
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--manifest", required=True, type=Path, help="benchmark manifest.json")
    parser.add_argument(
        "--expected-freeze-digest",
        default=None,
        help="independently approved 64-hex FREEZE.json digest (required for reportable runs)",
    )
    parser.add_argument(
        "--expected-commit",
        default=None,
        help="independently approved 40-hex git HEAD commit (required for reportable runs)",
    )
    parser.add_argument(
        "--parity-receipt",
        type=Path,
        default=None,
        help="parity_receipt.json from scripts/colab_villa_parity_check.py (required for reportable runs)",
    )
    parser.add_argument("--models", default="", help="comma-separated checkpoint names (default: all)")
    parser.add_argument("--tiers", default="", help="comma-separated tier names (default: all)")
    parser.add_argument("--segments", default="", help="comma-separated substrings of sample/long_id")
    parser.add_argument("--z-offsets", default="0", help="e.g. 0 or -2,0,2 (maps are averaged)")
    parser.add_argument("--tta", type=int, default=1, choices=fi.TTA_CHOICES)
    parser.add_argument(
        "--control-shift",
        type=int,
        default=None,
        help="shifted-Z control distance in layers (default: frozen manifest value)",
    )
    parser.add_argument(
        "--patch-size",
        type=int,
        default=None,
        help="override the checkpoint's training patch size (marks run non-primary)",
    )
    parser.add_argument(
        "--roi",
        default=None,
        metavar="Y0,Y1,X0,X1",
        help="smoke test on a parent-grid crop of every segment (results not reportable)",
    )
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--amp", default="auto", choices=("auto", "fp16", "bf16", "off"))
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, default=Path("/content/outputs"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("/content/checkpoints"))
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--min-free-gb", type=float, default=MIN_FREE_GB_FLOOR)
    parser.add_argument("--no-png", action="store_true")
    parser.add_argument("--no-tif", action="store_true")
    parser.add_argument("--zip", action="store_true", help="bundle the run directory as <run_id>.zip")
    parser.add_argument(
        "--skip-parity",
        action="store_true",
        help="do not compare with the team's published prediction TIFFs",
    )
    parser.add_argument("--allow-unexpected-keys", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="verify the freeze and print the plan; no torch, S3 or writes",
    )
    # argparse reads "-2,0,2" as an unknown flag; glue it to its option so the documented
    # `--z-offsets -2,0,2` works as typed.
    tokens = list(sys.argv[1:] if argv is None else argv)
    for index in range(len(tokens) - 2, -1, -1):
        if tokens[index] == "--z-offsets":
            tokens[index : index + 2] = [f"--z-offsets={tokens[index + 1]}"]
    args = parser.parse_args(tokens)
    args.models = [m for m in args.models.split(",") if m]
    args.tiers = [t for t in args.tiers.split(",") if t]
    args.segments = [s for s in args.segments.split(",") if s]
    try:
        args.z_offsets = [int(v) for v in args.z_offsets.split(",") if v.strip()]
    except ValueError:
        parser.error("--z-offsets must be comma-separated integers")
    if not args.z_offsets or len(set(args.z_offsets)) != len(args.z_offsets):
        parser.error("--z-offsets must be a non-empty list of distinct integers")
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("--batch-size must be >= 1")
    if args.patch_size is not None and args.patch_size < 1:
        parser.error("--patch-size must be >= 1")
    if args.workers < 1:
        parser.error("--workers must be >= 1")
    if not math.isfinite(args.min_free_gb) or args.min_free_gb < MIN_FREE_GB_FLOOR:
        parser.error(f"--min-free-gb must be finite and >= {MIN_FREE_GB_FLOOR}")
    if args.expected_freeze_digest is not None and not _HEX64_RE.fullmatch(
        args.expected_freeze_digest
    ):
        parser.error("--expected-freeze-digest must be 64 lowercase hex characters")
    if args.expected_commit is not None and not _HEX40_RE.fullmatch(args.expected_commit):
        parser.error("--expected-commit must be 40 lowercase hex characters")
    if args.run_id is not None:
        try:
            validate_run_id(args.run_id)
        except ValueError as exc:
            parser.error(str(exc))
    if args.roi is not None:
        try:
            args.roi = [int(v) for v in args.roi.split(",")]
        except ValueError:
            parser.error("--roi must be four comma-separated integers")
        if len(args.roi) != 4:
            parser.error("--roi must be four comma-separated integers")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    # 1. The freeze is verified before anything is downloaded, loaded or scored.
    manifest, freeze = benchmark.load_frozen_manifest(args.manifest)
    git_state = benchmark.git_freeze_state(args.manifest)
    frozen_shift = int(manifest["negative_controls"]["shifted_z"]["requested_shift_layers"])
    if args.control_shift is None:
        args.control_shift = frozen_shift
    if args.control_shift <= 0:
        raise SystemExit("--control-shift must be positive: the shifted-Z control is mandatory")
    unknown = [m for m in args.models if m not in manifest["checkpoints"]]
    if unknown:
        raise SystemExit(f"unknown models {unknown}; registry has {sorted(manifest['checkpoints'])}")
    model_names = args.models or list(manifest["checkpoints"])
    segments = select_segments(manifest, args)
    input_depth = int(manifest["inference"]["input_depth"])
    plans = {
        f"{seg['sample_id']}/{seg['long_id']}": plan_windows(
            seg["surface_volume_shape_zyx"][0], input_depth, args.z_offsets, args.control_shift
        )
        for _, seg in segments
    }

    if args.expected_freeze_digest and freeze["freeze_digest"] != args.expected_freeze_digest:
        raise SystemExit(
            f"Freeze digest mismatch: FREEZE.json has {freeze['freeze_digest']}, "
            f"expected {args.expected_freeze_digest}"
        )
    if args.expected_commit and git_state.get("head") != args.expected_commit:
        raise SystemExit(
            f"Git commit mismatch: HEAD is {git_state.get('head')}, expected {args.expected_commit}"
        )

    primary = manifest["inference"]["primary_setting"]
    reasons: list[str] = []
    if git_state["state"] != "committed":
        reasons.append(f"git seal state is not committed ({git_state['state']})")
    if not args.expected_freeze_digest:
        reasons.append("--expected-freeze-digest not supplied to pin an approved freeze")
    if not args.expected_commit:
        reasons.append("--expected-commit not supplied to pin the approved repository commit")
    if not args.parity_receipt:
        reasons.append("--parity-receipt not supplied (pre-holdout Villa parity not linked)")
    if args.z_offsets != primary["z_offsets"] or args.tta != primary["tta"]:
        reasons.append("not the frozen primary setting (z_offsets / tta)")
    if args.control_shift != frozen_shift:
        reasons.append(
            f"--control-shift {args.control_shift} overrides frozen manifest shift {frozen_shift}"
        )
    if args.patch_size is not None:
        reasons.append("--patch-size overrides the checkpoint's patch size")
    if args.roi is not None:
        reasons.append("--roi scores a sub-region crop rather than the whole segment")
    if args.amp != "auto":
        reasons.append("--amp overrides the checkpoint's mixed precision")
    if args.allow_unexpected_keys:
        reasons.append("--allow-unexpected-keys was set")
    if any("surface_volume_inventory" not in seg for _, seg in segments):
        reasons.append("manifest does not pin S3 surface-volume content inventories")
    if any(
        manifest["tiers"][tier].get("requires_labels") and "inventory" not in (seg.get("labels") or {})
        for tier, seg in segments
    ):
        reasons.append("manifest does not pin S3 label content inventories")

    control_limitation = {
        "shifted_z_is_off_sheet": False,
        "requested_shift_layers": args.control_shift,
        "frozen_shift_layers": frozen_shift,
        "note": manifest["negative_controls"]["shifted_z"]["limitation"],
    }
    expected_code_paths = {
        "scripts/colab_blackwell_baseline.py": Path(__file__),
        "src/vesuvius_lab/benchmark.py": Path(benchmark.__file__),
        "src/vesuvius_lab/catalog.py": Path(catalog.__file__),
        "src/vesuvius_lab/flat_inference.py": Path(fi.__file__),
        "src/vesuvius_lab/metrics.py": Path(metrics.__file__),
        "src/vesuvius_lab/storage.py": Path(storage.__file__),
    }
    checkout_error: str | None = None
    try:
        checkout_root = benchmark.verify_single_checkout(
            args.manifest, expected_paths=expected_code_paths
        )
        code_digests = benchmark.code_file_digests(checkout_root)
    except benchmark.FreezeError as exc:
        checkout_root = None
        code_digests = {}
        checkout_error = str(exc)
        reasons.append(f"single-checkout verification failed: {checkout_error}")

    if args.dry_run:
        print(
            json.dumps(
                {
                    "benchmark_id": manifest["benchmark_id"],
                    "freeze_digest": freeze["freeze_digest"],
                    "freeze_git_state": git_state,
                    "single_checkout_verified": checkout_error is None,
                    "code_sha256": code_digests,
                    "models": model_names,
                    "segments": [f"{tier}:{seg['sample_id']}/{seg['long_id']}" for tier, seg in segments],
                    "windows": plans,
                    "control_limitation": control_limitation,
                    "reportable": not reasons,
                    "not_reportable_because": reasons,
                },
                indent=2,
                allow_nan=False,
            )
        )
        return 0

    # 2. Hard gates BEFORE touching PyTorch, S3, checkpoints, or the filesystem.
    check_workstation_guard()
    if checkout_error is not None:
        raise SystemExit(
            f"Refusing to evaluate held-out data: {checkout_error}\n"
            "Manifest, runner script, and installed vesuvius_lab package must resolve to one "
            "clean git checkout."
        )
    if git_state["state"] != "committed":
        raise SystemExit(
            f"Refusing to evaluate held-out data: git seal state is {git_state['state']!r}.\n"
            f"{git_state['detail']}\n"
            "INVARIANTS.md rule 3 requires both FREEZE.json and the executed scoring code to be "
            "cleanly committed in git before reading held-out inputs."
        )
    missing_admission = [
        flag
        for flag, value in (
            ("--expected-freeze-digest", args.expected_freeze_digest),
            ("--expected-commit", args.expected_commit),
            ("--parity-receipt", args.parity_receipt),
        )
        if not value
    ]
    if missing_admission:
        raise SystemExit(
            "Refusing to read held-out data without mandatory pre-holdout admission gates: "
            + ", ".join(missing_admission)
            + ". Run scripts/colab_villa_parity_check.py first and pass all three flags "
            "(use --dry-run for local planning)."
        )
    try:
        parity_link = verify_parity_receipt(
            args.parity_receipt,
            expected_freeze_digest=freeze["freeze_digest"],
            required_models=model_names,
            expected_checkpoints=manifest["checkpoints"],
            expected_code_sha256=code_digests,
        )
    except (benchmark.FreezeError, TypeError, ValueError, OSError) as exc:
        raise SystemExit(f"Invalid --parity-receipt: {exc}") from exc

    run_id = validate_run_id(
        args.run_id or f"{manifest['benchmark_id']}-{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
    )
    out_root = args.out_dir.resolve()
    ckpt_root = args.checkpoint_dir.resolve()
    run_dir = (out_root / run_id).resolve()
    if run_dir.parent != out_root:
        raise SystemExit(f"Resolved run directory {run_dir} escapes --out-dir {out_root}")
    disk_free = check_target_free_space_before_mkdir([out_root, ckpt_root], args.min_free_gb)

    try:
        import torch
    except ImportError as exc:
        raise SystemExit(
            "PyTorch is not installed. This runner is meant for a Colab GPU runtime; "
            "do not install PyTorch on the Windows workstation's C: drive."
        ) from exc

    # Verify live CUDA GPU matches the pre-holdout parity receipt BEFORE touching S3 or writing.
    use_cuda = args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but CUDA is unavailable")
    device = torch.device("cuda" if use_cuda else "cpu")
    if device.type != "cuda":
        raise SystemExit(
            "Sealed evaluation requires a CUDA GPU matching the pre-holdout parity receipt "
            "(CPU disables FP16 autocast)."
        )
    live_gpu = torch.cuda.get_device_name(0)
    if live_gpu != parity_link["gpu"]:
        raise SystemExit(
            f"Target GPU mismatch: live GPU {live_gpu!r} != parity receipt GPU "
            f"{parity_link['gpu']!r}. Re-run scripts/colab_villa_parity_check.py on this runtime."
        )

    # 3. Early Zarr v3 + S3 preflight BEFORE downloading checkpoints or creating outputs.
    preflight = preflight_runtime_and_s3(segments, manifest)
    print(f"[preflight] ok: zarr {preflight['zarr_version']}", flush=True)

    out_root.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=False)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    started_utc = datetime.now(UTC).isoformat()
    wall_start = time.perf_counter()
    self_check = upstream_self_check()

    # 4. Checkpoints: pinned revision, SHA-256 verified against the frozen manifest.
    checkpoints, models = {}, []
    for name in model_names:
        checkpoints[name] = fetch_checkpoint(name, manifest["checkpoints"][name], ckpt_root)
        if not checkpoints[name]["sha256_verified_against_freeze"]:
            reasons.append(f"{name}: no SHA-256 pinned in the manifest")
        entry = load_model(name, checkpoints[name], manifest, args, device)
        verified_amp = parity_link["verified_effective_amp"][name]
        if entry["info"]["effective_amp"] != verified_amp:
            raise SystemExit(
                f"{name}: runtime effective_amp={entry['info']['effective_amp']!r} differs from "
                f"parity-verified effective_amp={verified_amp!r}"
            )
        entry["batch_size"] = (
            args.batch_size
            if args.batch_size is not None
            else max(1, min(32, (8 * 384 * 384) // entry["patch_size"] ** 2))
        )
        checkpoints[name]["model"] = entry["info"]
        models.append(entry)
        print(
            f"[model] {name}: patch {entry['patch_size']} stride {entry['stride']} "
            f"amp {entry['info']['effective_amp']} (autocast={entry['info']['autocast_enabled']}) "
            f"params {entry['info']['parameters']:,}",
            flush=True,
        )

    # 5. Segments x models.
    records: list[dict[str, Any]] = []
    blinded_key_entries: list[dict[str, Any]] = []
    level = manifest["inference"]["surface_volume_level"]
    model_grids = [(entry["patch_size"], entry["stride"]) for entry in models]
    for tier_name, seg in segments:
        ident = f"{seg['sample_id']}/{seg['long_id']}"
        tick = time.perf_counter()
        native_hw = (int(seg["surface_volume_shape_zyx"][1]), int(seg["surface_volume_shape_zyx"][2]))
        fetch_bounds = compute_union_fetch_bounds(native_hw, args.roi, model_grids)
        volume, fetch_origin, sv_inv = load_surface_volume(seg, level, fetch_bounds)
        labels = None
        if manifest["tiers"][tier_name].get("requires_labels"):
            labels = load_labels(seg, args.roi)
        print(
            f"[data] {ident}: slab {volume.shape} origin {fetch_origin} in {time.perf_counter() - tick:.0f}s"
            + (f", labels level {labels['info']['label_level']}" if labels else ""),
            flush=True,
        )
        for entry in models:
            record = run_segment_model(
                tier_name,
                seg,
                volume,
                fetch_origin,
                sv_inv,
                labels,
                entry,
                manifest,
                args,
                device,
                run_dir,
                blinded_key_entries,
            )
            records.append(record)
            print(format_done_line(ident, entry["name"], record), flush=True)
        del volume, labels

    # 6. Reports (all written with allow_nan=False).
    if blinded_key_entries:
        blinded_key_path = run_dir / "blinded_key.json"
        blinded_key_path.write_text(
            json.dumps(
                {
                    "note": "Keep this key sealed until blind visual inspection of blinded/*.png is complete.",
                    "benchmark_id": manifest["benchmark_id"],
                    "run_id": run_id,
                    "panels": blinded_key_entries,
                },
                indent=2,
                allow_nan=False,
            ),
            encoding="utf-8",
        )

    det_digest = deterministic_results_digest(records)
    metrics_payload = {
        "benchmark_id": manifest["benchmark_id"],
        "run_id": run_id,
        "freeze_digest": freeze["freeze_digest"],
        "freeze_git_state": git_state,
        "repo_head": git_state["head"],
        "code_sha256": code_digests,
        "reportable": not reasons,
        "not_reportable_because": reasons,
        "control_limitation": control_limitation,
        "protocol_comparison": manifest.get("protocol_comparison"),
        "deterministic_results_sha256": det_digest,
        "results": records,
    }
    metrics_path = run_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(metrics_payload, indent=2, allow_nan=False), encoding="utf-8"
    )
    receipt = {
        "run_id": run_id,
        "benchmark_id": manifest["benchmark_id"],
        "freeze_digest": freeze["freeze_digest"],
        "expected_freeze_digest": args.expected_freeze_digest,
        "expected_commit": args.expected_commit,
        "freeze_verified_before_scoring": True,
        "freeze_git_state": git_state,
        "repo_head": git_state["head"],
        "code_sha256": code_digests,
        "pre_holdout_villa_parity": parity_link,
        "preflight": preflight,
        "disk_free_gb_before_run": disk_free,
        "reportable": not reasons,
        "not_reportable_because": reasons,
        "control_limitation": control_limitation,
        "protocol_comparison": manifest.get("protocol_comparison"),
        "started_utc": started_utc,
        "finished_utc": datetime.now(UTC).isoformat(),
        "wall_seconds": time.perf_counter() - wall_start,
        "argv": sys.argv[1:] if argv is None else list(argv),
        "settings": {
            "models": model_names,
            "segments": [f"{tier}:{seg['sample_id']}/{seg['long_id']}" for tier, seg in segments],
            "z_offsets": args.z_offsets,
            "tta": args.tta,
            "control_shift": args.control_shift,
            "roi": args.roi,
            "seed": args.seed,
            "overlap": manifest["inference"]["overlap"],
            "blend_mode": manifest["inference"]["blend_mode"],
        },
        "checkpoints": checkpoints,
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "packages": package_versions(),
            "device": str(device),
            "gpu": torch.cuda.get_device_name(0) if use_cuda else None,
            "gpu_total_vram_mib": (
                torch.cuda.get_device_properties(0).total_memory / 2**20 if use_cuda else None
            ),
            "cuda": torch.version.cuda,
            "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
            "cuda_matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
        },
        "upstream_parity": {
            "reference": manifest["inference"]["reference"],
            "self_check": self_check,
            "known_differences": [
                "no low-resolution occupancy prescan; raw-empty tiles are skipped identically",
                "metrics are computed on the float32 map, not the truncated uint8 TIFF",
                "--tta 2|8 is dihedral (ink-swarm); upstream offers mirror TTA only",
                "reverse control flips the normalized patch instead of re-normalizing it",
            ],
        },
        "deterministic_results_sha256": det_digest,
        "metrics_sha256": sha256_file(metrics_path),
    }
    (run_dir / "run_receipt.json").write_text(
        json.dumps(receipt, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(f"[out] {run_dir} (reportable: {receipt['reportable']})", flush=True)
    if args.zip:
        if (run_dir / "blinded").is_dir():
            blinded_archive = shutil.make_archive(
                str(run_dir.parent / f"{run_id}_blinded_review"),
                "zip",
                root_dir=run_dir / "blinded",
            )
            print(
                f"[out] {blinded_archive}  -> reviewer-only unlabeled panels (no key/metrics)",
                flush=True,
            )
        archive = shutil.make_archive(str(run_dir), "zip", root_dir=run_dir)
        print(f"[out] {archive}  -> full archival bundle (contains blinded_key.json)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
