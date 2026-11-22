"""Pure-PyTorch, S3-streaming ink-detection baseline for a sealed benchmark (Colab Pro+ Blackwell).

Runs public ``vesuvius_unet_3d_stem_2d`` checkpoints (``ink_9um`` / ``reader-v3`` / ``argus-v3``)
over the surface volumes of a frozen benchmark manifest, with two negative controls on every
segment (reversed depth order, shifted Z window), and writes ``metrics.json``,
``run_receipt.json``, uint8 TIFFs and inspection PNGs under ``--out-dir/<run_id>``.

Colab setup (stock Python 3.11/3.12 + CUDA PyTorch; no ``vc_reader`` / volume-cartographer build):

    !git clone <this repo> vesuvius && cd vesuvius && git checkout <commit>
    !pip install -q zarr s3fs fsspec huggingface_hub tifffile scikit-learn pillow numpy
    !pip install -q --no-deps -e .
    !python scripts/colab_blackwell_baseline.py \
        --manifest configs/benchmarks/cross_scroll_v1/manifest.json \
        --models ink_9um,reader_v3,argus_v3,argus_v3_ik_clean --zip

Never run this on the Windows workstation: PyTorch must not be installed on ``C:``. Locally,
``--dry-run`` verifies the freeze and prints the plan without importing torch or touching S3.

What matches ``ScrollPrize/villa@c8f3ba45`` (``ink_detection/inference/infer.py``), and how:

* network: rebuilt from the checkpoint's tensor names and shapes, every expected tensor loaded;
* normalization, centred 17-layer window, tile schedule, Hann overlap-add, raw-empty tile skip:
  ``vesuvius_lab.flat_inference`` (unit-tested NumPy reference of the upstream code);
* autocast dtype: the checkpoint's ``mixed_precision`` (``--amp auto``), as upstream.

Known differences from upstream, all recorded in the receipt:

* no low-resolution occupancy prescan (every tile is scheduled; empty ones are skipped the same);
* metrics use the float32 map (upstream only writes the truncated uint8 TIFF, saved here too);
* ``--tta 2|8`` is dihedral (ink-swarm convention); upstream offers mirror TTA only.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import io
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

try:
    from vesuvius_lab import benchmark, metrics
    from vesuvius_lab import flat_inference as fi
    from vesuvius_lab.storage import sha256_file
except ImportError as exc:  # pragma: no cover - environment guard
    raise SystemExit(
        "vesuvius_lab is not importable. From the repository root run:\n"
        "    pip install --no-deps -e .\n"
        f"({exc})"
    ) from exc

S3_OPTIONS = {"anon": True, "client_kwargs": {"region_name": "us-east-1"}}
RUNTIME_PACKAGES = (
    "torch", "numpy", "zarr", "s3fs", "fsspec", "huggingface_hub", "tifffile", "scikit-learn",
    "pillow",
)
WEIGHT_CONTAINERS = ("ema_model", "state_dict", "model_state_dict", "model")
ENCODER = "network.shared_encoder"
DECODER = "network.shared_decoder"


# ------------------------------------------------------------------------------------------
# Model: vesuvius_unet_3d_stem_2d (Local3DStem2DUNet + 2D residual-encoder U-Net)
# ------------------------------------------------------------------------------------------


def clean_state_dict(state: dict[str, Any]) -> dict[str, Any]:
    """Strip a uniform DataParallel ``module.`` prefix, as upstream does."""
    if state and all(str(key).startswith("module.") for key in state):
        return {str(key)[len("module.") :]: value for key, value in state.items()}
    return dict(state)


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
                        f"{prefix}.blocks.{j}", cin if j == 0 else cout, cout, stride if j == 0 else 1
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
                Stage(f"{ENCODER}.stages.{i}", channels[i], features[i], blocks[i], arch["strides"][i])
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
                        cin if j == 0 else cout, cout, kernel, bias=has_bias(f"{prefix}.convs.{j}.conv")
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


def load_weights(model, state: dict[str, Any], *, allow_unexpected: bool) -> dict[str, Any]:
    """Load every model tensor from ``state``; tolerate only byte-identical alias keys.

    nnU-Net-style checkpoints repeat tensors under alias names (``.all_modules.``, the decoder's
    reference to the encoder). Those are accepted when they equal a tensor that was loaded.
    Anything else that is missing or unexpected stops the run instead of silently leaving
    weights at their random initialisation.
    """
    import torch

    expected = model.state_dict()
    missing = sorted(set(expected) - set(state))
    if missing:
        raise ValueError(f"checkpoint is missing {len(missing)} model tensors, e.g. {missing[:5]}")
    by_shape: dict[tuple[int, ...], list[str]] = {}
    for key in expected:
        by_shape.setdefault(tuple(state[key].shape), []).append(key)
    aliases, unexplained = [], []
    for key in sorted(set(state) - set(expected)):
        value = state[key]
        twins = by_shape.get(tuple(getattr(value, "shape", ())), [])
        if any(torch.equal(value, state[twin]) for twin in twins):
            aliases.append(key)
        else:
            unexplained.append(key)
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
        "fp16": torch.float16, "bf16": torch.bfloat16, "default": None, "off": None,
    }
    return table[choice], choice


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

    # weights_only=True: third-party checkpoints are never unpickled as arbitrary code.
    payload = torch.load(record["path"], map_location="cpu", weights_only=True)
    container, state = select_inference_weights(payload)
    state = clean_state_dict(state)
    contract = read_inference_contract(payload.get("config"), manifest)
    patch_size = args.patch_size or contract["patch_size"]
    if patch_size is None:
        raise ValueError(f"{name}: checkpoint has no crop_size; pass --patch-size")
    model, arch = build_ink_model(state, contract["input_depth"])
    load_report = load_weights(model, state, allow_unexpected=args.allow_unexpected_keys)
    amp_dtype, amp_label = resolve_amp_dtype(args.amp, contract["mixed_precision"])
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
            "patch_size_source": "--patch-size" if args.patch_size else "checkpoint config",
            "checkpoint_mixed_precision": contract["mixed_precision"],
            "amp": amp_label,
            **load_report,
        },
    }


def make_predict(entry: dict[str, Any], device, tta: int):
    """Wrap a model as the ``batch -> probabilities`` callable the sliding-window driver uses."""
    import torch
    import torch.nn.functional as F

    model, amp_dtype = entry["model"], entry["amp_dtype"]
    use_autocast = device.type == "cuda" and entry["info"]["amp"] != "off"

    def forward(batch):
        probabilities = model(batch).float().sigmoid_()
        if probabilities.shape[-2:] != batch.shape[-2:]:
            probabilities = F.interpolate(
                probabilities, size=batch.shape[-2:], mode="bilinear", align_corners=False
            )
        return probabilities

    def predict(batch: np.ndarray) -> np.ndarray:
        tensor = torch.from_numpy(batch).to(device, non_blocking=device.type == "cuda")
        with torch.inference_mode(), torch.autocast(
            device.type, dtype=amp_dtype, enabled=use_autocast
        ):
            return fi.tta_average(forward, tensor, tta)[:, 0].float().cpu().numpy()

    return predict


# ------------------------------------------------------------------------------------------
# S3 streaming
# ------------------------------------------------------------------------------------------


def open_s3_array(uri: str, component: str = ""):
    import zarr

    url = uri.rstrip("/") + (f"/{component}" if component else "")
    return zarr.open_array(url, mode="r", storage_options=S3_OPTIONS)


def crop_roi(shape_hw: tuple[int, int], roi: list[int] | None) -> tuple[slice, slice]:
    """``--roi Y0,Y1,X0,X1`` as slices, checked against the segment's native grid."""
    if roi is None:
        return slice(None), slice(None)
    y0, y1, x0, x1 = roi
    if not (0 <= y0 < y1 <= shape_hw[0] and 0 <= x0 < x1 <= shape_hw[1]):
        raise SystemExit(f"--roi {roi} is empty or outside the segment grid {shape_hw}")
    return slice(y0, y1), slice(x0, x1)


def load_surface_volume(seg: dict[str, Any], level: str, roi: list[int] | None = None) -> np.ndarray:
    """Stream the ``[Z, H, W]`` uint8 surface volume into RAM (a few hundred MB when whole)."""
    array = open_s3_array(seg["surface_volume_uri"], level)
    expected = tuple(seg["surface_volume_shape_zyx"])
    if tuple(array.shape) != expected:
        raise RuntimeError(
            f"{seg['sample_id']}/{seg['long_id']}: surface volume shape {tuple(array.shape)} "
            f"differs from the frozen manifest {expected}; the data changed since the freeze"
        )
    rows, cols = crop_roi(expected[1:], roi)
    volume = np.asarray(array[:, rows, cols])
    if volume.dtype != np.uint8:
        raise RuntimeError(f"expected a uint8 surface volume, got {volume.dtype}")
    return volume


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


def load_labels(seg: dict[str, Any], roi: list[int] | None = None) -> dict[str, Any]:
    """Ink labels and supervision mask resampled onto the native surface-volume grid."""
    base = seg["labels"]["uri"].rstrip("/")
    native_hw = tuple(seg["surface_volume_shape_zyx"][1:])
    level, scale_y, scale_x = fi.pick_label_level(label_levels(f"{base}/inklabels.zarr"), native_hw)
    rows, cols = crop_roi(native_hw, roi)
    arrays = {}
    for name in ("inklabels", "supervision"):
        source = np.asarray(open_s3_array(f"{base}/{name}.zarr", level)[:])
        arrays[name] = (fi.resample_nearest(source, native_hw) > 0)[rows, cols]
    return {
        "ink": arrays["inklabels"],
        "region": arrays["supervision"],
        "info": {
            "label_level": level,
            "scale_native_over_label": [scale_y, scale_x],
            "n_ink_native": int((arrays["inklabels"] & arrays["supervision"]).sum()),
            "n_region_native": int(arrays["supervision"].sum()),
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


def published_parity(uri: str, maps: dict[str, np.ndarray]) -> dict[str, Any]:
    """Compare our uint8 forward and reverse maps with the team's published prediction.

    Informational only: the published run's direction and TTA are not recorded, so the closer
    of the two directions is reported rather than asserted.
    """
    try:
        published = read_published_tiff(uri)
    except Exception as exc:  # noqa: BLE001 - optional check must never abort a run
        return {"uri": uri, "available": False, "error": f"{type(exc).__name__}: {exc}"}
    out: dict[str, Any] = {"uri": uri, "available": True, "shape": list(published.shape)}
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
            plan["shifted"][label] = {"requested": requested, "applied": 0, "skipped": True,
                                      "reason": "volume depth leaves no room to shift"}
            continue
        layers = fi.select_layer_indices(depth, input_depth, offset=applied).tolist()
        plan["shifted"][label] = {
            "requested": requested,
            "applied": applied,
            "clamped": applied != requested,
            "skipped": False,
            "layers": layers,
            "contains_nominal_surface": nominal_surface in layers,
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
# Rendering
# ------------------------------------------------------------------------------------------


def _stretch(image: np.ndarray, low: float, high: float) -> np.ndarray:
    if high <= low:
        return np.zeros(image.shape, dtype=np.uint8)
    return (np.clip((image.astype(np.float32) - low) / (high - low), 0, 1) * 255).astype(np.uint8)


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
    forward = panels[0][1]
    inside = forward[papyrus] if papyrus.any() else forward.ravel()
    low, high = float(np.median(inside)), float(np.quantile(inside, 0.995))
    if high <= low:
        low, high = 0.0, 1.0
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


def run_segment_model(tier_name, seg, volume, labels, entry, manifest, args, device, run_dir):
    import torch

    depth = volume.shape[0]
    plan = plan_windows(depth, entry["input_depth"], args.z_offsets, args.control_shift)
    predict = make_predict(entry, device, args.tta)
    common = {
        "patch_size": entry["patch_size"],
        "stride": entry["stride"],
        "batch_size": entry["batch_size"],
        "workers": args.workers,
    }
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    timings: dict[str, float] = {}
    tiles: dict[str, int] = {}

    # Forward and reversed-depth maps, averaged over the requested z offsets.
    sums: dict[str, np.ndarray] = {}
    for offset, layers in zip(args.z_offsets, plan["forward"]):
        tick = time.perf_counter()
        window = volume[layers[0] : layers[-1] + 1]
        result, tiles = fi.sliding_window_predict(window, predict, reverse=True, **common)
        for name, value in result.items():
            sums[name] = sums[name] + value if name in sums else value
        timings[f"forward+reverse@z{offset:+d}"] = time.perf_counter() - tick
    maps = {name: value / len(plan["forward"]) for name, value in sums.items()}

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

    ct_slice = volume[depth // 2]
    papyrus = ct_slice > 0
    record: dict[str, Any] = {
        "tier": tier_name,
        "sample_id": seg["sample_id"],
        "segment": seg["long_id"],
        "model": entry["name"],
        "settings": {
            "patch_size": entry["patch_size"],
            "stride": entry["stride"],
            "batch_size": entry["batch_size"],
            "tta": args.tta,
            "z_offsets": args.z_offsets,
            "amp": entry["info"]["amp"],
        },
        "windows": plan,
        "tiles": tiles,
        "seconds": {"total": elapsed, **timings},
        "vram": vram,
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
        record["published_parity"] = published_parity(uri, maps)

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
    if not args.no_tif:
        for name, value in maps.items():
            tif = run_dir / "pred" / f"{stem}_{name}.tif"
            save_tiff(tif, value)
            record["outputs"][f"tif_{name}"] = tif.relative_to(run_dir).as_posix()
    return record


# ------------------------------------------------------------------------------------------
# Environment, receipts, CLI
# ------------------------------------------------------------------------------------------


def package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in RUNTIME_PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def repo_head() -> str | None:
    try:
        done = subprocess.run(
            ["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=30, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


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
    parser.add_argument("--models", default="", help="comma-separated checkpoint names (default: all)")
    parser.add_argument("--tiers", default="", help="comma-separated tier names (default: all)")
    parser.add_argument("--segments", default="", help="comma-separated substrings of sample/long_id")
    parser.add_argument("--z-offsets", default="0", help="e.g. 0 or -2,0,2 (maps are averaged)")
    parser.add_argument("--tta", type=int, default=1, choices=fi.TTA_CHOICES)
    parser.add_argument("--control-shift", type=int, default=None,
                        help="shifted-Z control distance in layers (default: frozen manifest value)")
    parser.add_argument("--patch-size", type=int, default=None,
                        help="override the checkpoint's training patch size (marks run non-primary)")
    parser.add_argument("--roi", default=None, metavar="Y0,Y1,X0,X1",
                        help="smoke test on a crop of every segment (results not reportable)")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--amp", default="auto", choices=("auto", "fp16", "bf16", "off"))
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, default=Path("/content/outputs"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("/content/checkpoints"))
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--min-free-gb", type=float, default=10.0)
    parser.add_argument("--no-png", action="store_true")
    parser.add_argument("--no-tif", action="store_true")
    parser.add_argument("--zip", action="store_true", help="bundle the run directory as <run_id>.zip")
    parser.add_argument("--skip-parity", action="store_true",
                        help="do not compare with the team's published prediction TIFFs")
    parser.add_argument("--allow-dirty-freeze", action="store_true",
                        help="run although the sealed files are not committed (results not reportable)")
    parser.add_argument("--allow-unexpected-keys", action="store_true")
    parser.add_argument("--dry-run", action="store_true",
                        help="verify the freeze and print the plan; no torch, S3 or writes")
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
    if args.control_shift is None:
        args.control_shift = int(manifest["negative_controls"]["shifted_z"]["requested_shift_layers"])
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

    primary = manifest["inference"]["primary_setting"]
    reasons = []
    if git_state["state"] != "committed":
        reasons.append(f"sealed files are not committed in git ({git_state['state']})")
    if args.z_offsets != primary["z_offsets"] or args.tta != primary["tta"]:
        reasons.append("not the frozen primary setting (z_offsets / tta)")
    if args.patch_size:
        reasons.append("--patch-size overrides the checkpoint's patch size")
    if args.roi:
        reasons.append("--roi scores a crop on its own tile grid, not the whole segment")
    if args.amp != "auto":
        reasons.append("--amp overrides the checkpoint's mixed precision")
    if args.allow_unexpected_keys:
        reasons.append("--allow-unexpected-keys was set")

    if args.dry_run:
        print(json.dumps({
            "benchmark_id": manifest["benchmark_id"],
            "freeze_digest": freeze["freeze_digest"],
            "freeze_git_state": git_state,
            "models": model_names,
            "segments": [f"{tier}:{seg['sample_id']}/{seg['long_id']}" for tier, seg in segments],
            "windows": plans,
            "reportable": not reasons,
            "not_reportable_because": reasons,
        }, indent=2))
        return 0

    if git_state["state"] == "dirty" and not args.allow_dirty_freeze:
        raise SystemExit(
            "The sealed benchmark files differ from git HEAD or are untracked:\n"
            f"{git_state['detail']}\n"
            "INVARIANTS.md rule 3: commit FREEZE.json before scoring a held-out split. "
            "(--allow-dirty-freeze runs anyway and marks the results not reportable.)"
        )

    try:
        import torch
    except ImportError as exc:
        raise SystemExit(
            "PyTorch is not installed. This runner is meant for a Colab GPU runtime; "
            "do not install PyTorch on the Windows workstation's C: drive."
        ) from exc

    # 2. Disk guard, seeds, device.
    run_id = args.run_id or f"{manifest['benchmark_id']}-{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
    run_dir = args.out_dir / run_id
    for target in (args.out_dir, args.checkpoint_dir):
        target.mkdir(parents=True, exist_ok=True)
        free_gb = shutil.disk_usage(target).free / 2**30
        if free_gb < args.min_free_gb:
            raise SystemExit(f"{target}: only {free_gb:.1f} GB free (< {args.min_free_gb} GB)")
    run_dir.mkdir(parents=True, exist_ok=False)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    use_cuda = args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but CUDA is unavailable")
    device = torch.device("cuda" if use_cuda else "cpu")
    started_utc = datetime.now(UTC).isoformat()
    wall_start = time.perf_counter()
    self_check = upstream_self_check()

    # 3. Checkpoints: pinned revision, SHA-256 verified against the frozen manifest.
    checkpoints, models = {}, []
    for name in model_names:
        checkpoints[name] = fetch_checkpoint(name, manifest["checkpoints"][name], args.checkpoint_dir)
        if not checkpoints[name]["sha256_verified_against_freeze"]:
            reasons.append(f"{name}: no SHA-256 pinned in the manifest")
        entry = load_model(name, checkpoints[name], manifest, args, device)
        entry["batch_size"] = args.batch_size or max(
            1, min(32, (8 * 384 * 384) // entry["patch_size"] ** 2)
        )
        checkpoints[name]["model"] = entry["info"]
        models.append(entry)
        print(f"[model] {name}: patch {entry['patch_size']} stride {entry['stride']} "
              f"amp {entry['info']['amp']} params {entry['info']['parameters']:,}", flush=True)

    # 4. Segments x models.
    records: list[dict[str, Any]] = []
    level = manifest["inference"]["surface_volume_level"]
    for tier_name, seg in segments:
        ident = f"{seg['sample_id']}/{seg['long_id']}"
        tick = time.perf_counter()
        volume = load_surface_volume(seg, level, args.roi)
        labels = None
        if manifest["tiers"][tier_name].get("requires_labels"):
            labels = load_labels(seg, args.roi)
        print(f"[data] {ident}: volume {volume.shape} in {time.perf_counter() - tick:.0f}s"
              + (f", labels level {labels['info']['label_level']}" if labels else ""), flush=True)
        for entry in models:
            record = run_segment_model(
                tier_name, seg, volume, labels, entry, manifest, args, device, run_dir
            )
            records.append(record)
            line = f"[done] {ident} {entry['name']}: {record['seconds']['total']:.0f}s"
            if record["vram"]:
                line += f" peak VRAM {record['vram']['peak_allocated_mib']:.0f} MiB"
            if record["metrics"]:
                fwd = record["metrics"]["forward"]
                line += (f" | AUC {fwd['auc']:.4f} bAcc {fwd['bacc@0.5']:.4f} "
                         f"Dice {fwd['dice_best']:.4f} bg@80 {fwd['bg_at_80_recall']:.3f} "
                         f"| reverse AUC {record['reverse_depth_auc']:.4f}")
            print(line, flush=True)
        del volume, labels

    # 5. Reports.
    metrics_path = run_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps({"benchmark_id": manifest["benchmark_id"], "run_id": run_id,
                    "freeze_digest": freeze["freeze_digest"], "results": records}, indent=2),
        encoding="utf-8",
    )
    receipt = {
        "run_id": run_id,
        "benchmark_id": manifest["benchmark_id"],
        "freeze_digest": freeze["freeze_digest"],
        "freeze_verified_before_scoring": True,
        "freeze_git_state": git_state,
        "repo_head": repo_head(),
        "reportable": not reasons,
        "not_reportable_because": reasons,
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
            "cudnn_deterministic": True,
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
        "metrics_sha256": sha256_file(metrics_path),
    }
    (run_dir / "run_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"[out] {run_dir} (reportable: {receipt['reportable']})", flush=True)
    if args.zip:
        archive = shutil.make_archive(str(run_dir), "zip", root_dir=run_dir)
        print(f"[out] {archive}  -> copy to D:\\vesuvius_data\\outputs\\", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
