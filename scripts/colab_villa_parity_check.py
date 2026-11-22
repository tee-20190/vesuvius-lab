"""Pre-holdout Villa activation parity and deterministic replay gate (Colab Pro+ Blackwell).

Loads every pinned checkpoint from a frozen benchmark manifest into BOTH:
1. our standalone ``colab_blackwell_baseline.build_ink_model()`` network, and
2. pinned ``ScrollPrize/villa@c8f3ba45`` (``vesuvius.ink_detection.models.model.make_model``),

and compares intermediate ``depth_fusion`` outputs, final raw logits, and sigmoid probabilities on
fixed synthetic non-held-out inputs in both FP32 and deployment FP16 (CUDA autocast), against
pre-declared tolerances. Also runs two identical passes per model to verify byte-exact
deterministic replay on the target GPU runtime.

Run this BEFORE ``scripts/colab_blackwell_baseline.py`` so any activation-parity or determinism
issue is caught without touching PHerc0841 or any held-out scroll. Pass the resulting
``parity_receipt.json`` to ``colab_blackwell_baseline.py --parity-receipt``.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import json
import math
import platform
import random
import subprocess
import sys
import time
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

try:
    from vesuvius_lab import benchmark, catalog, metrics, storage
    from vesuvius_lab import flat_inference as fi
except ImportError as exc:  # pragma: no cover - environment guard
    raise SystemExit(
        "vesuvius_lab is not importable. From the repository root run:\n"
        "    pip install --no-deps -e .\n"
        f"({exc})"
    ) from exc

VILLA_PINNED_COMMIT = "c8f3ba45304f0a317a49a155929e30d294f201eb"


def load_baseline_module() -> ModuleType:
    """Import ``scripts/colab_blackwell_baseline.py`` by file path without mutating ``sys.path``."""
    runner_path = Path(__file__).resolve().parent / "colab_blackwell_baseline.py"
    spec = importlib.util.spec_from_file_location("colab_blackwell_baseline", runner_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"unable to load runner module from {runner_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_villa_commit(villa_src: Path, expected_commit: str = VILLA_PINNED_COMMIT) -> str:
    """Confirm ``villa_src`` comes from a clean checkout of the pinned ``ScrollPrize/villa`` commit."""
    villa_src = Path(villa_src).resolve()
    pkg_dir = villa_src / "vesuvius"
    if not pkg_dir.is_dir():
        raise ValueError(f"--villa-src {villa_src} does not contain a 'vesuvius' package directory")
    done = subprocess.run(
        ["git", "-C", str(villa_src), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if done.returncode != 0:
        raise ValueError(f"--villa-src {villa_src} is not a valid git checkout: {done.stderr.strip()}")
    commit = done.stdout.strip()
    if commit != expected_commit:
        raise ValueError(
            f"--villa-src commit {commit!r} does not match pinned ScrollPrize/villa commit "
            f"{expected_commit!r}"
        )
    status = subprocess.run(
        ["git", "-C", str(villa_src), "status", "--porcelain", "--", "vesuvius"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if status.returncode != 0 or status.stdout.strip():
        raise ValueError(f"--villa-src has uncommitted modifications:\n{status.stdout.strip()}")
    return commit


def import_villa_model_api(villa_src: Path) -> tuple[Any, Any]:
    """Import pinned villa ``InkConfig`` and ``make_model`` without ``sys.path`` hacks or ``vc_reader``.

    Registers a minimal namespace stub for top-level ``vesuvius`` pointing directly at
    ``villa_src/vesuvius``, bypassing ``vesuvius/__init__.py`` (which eagerly imports ``data``).
    """
    pkg_dir = Path(villa_src).resolve() / "vesuvius"
    if not pkg_dir.is_dir():
        raise ValueError(f"missing vesuvius package under {villa_src}")
    stub = ModuleType("vesuvius")
    stub.__path__ = [str(pkg_dir)]  # type: ignore[attr-defined]
    stub.__package__ = "vesuvius"
    stub.__file__ = str(pkg_dir / "__init__.py")
    sys.modules["vesuvius"] = stub
    cfg_mod = importlib.import_module("vesuvius.ink_detection.config")
    model_mod = importlib.import_module("vesuvius.ink_detection.models.model")
    return cfg_mod.InkConfig, model_mod.make_model


def make_synthetic_input_batch(input_depth: int, patch_size: int, *, seed: int, batch_size: int = 2) -> np.ndarray:
    """Deterministic non-held-out CT-like uint8 crops normalized with ``robust_mad_normalize``."""
    rng = np.random.default_rng(seed)
    patches = []
    for _ in range(batch_size):
        raw = rng.normal(loc=125.0, scale=35.0, size=(input_depth, patch_size, patch_size))
        raw_u8 = np.clip(np.round(raw), 1, 255).astype(np.uint8)
        patches.append(fi.robust_mad_normalize(raw_u8))
    return np.ascontiguousarray(np.stack(patches, axis=0)[:, None], dtype=np.float32)


def _extract_villa_logits(outputs: Any):
    if isinstance(outputs, Mapping):
        logits = outputs["ink"]
    else:
        logits = outputs
    if isinstance(logits, (list, tuple)):
        logits = logits[0]
    return logits


def _compare_mode(
    ours_model,
    villa_model,
    x_tensor,
    *,
    device,
    amp_dtype,
    use_autocast: bool,
    tolerances: dict[str, float],
) -> dict[str, Any]:
    import torch

    with torch.inference_mode(), torch.autocast(
        device.type, dtype=amp_dtype, enabled=use_autocast
    ):
        ours_fused = ours_model.depth_fusion(x_tensor).float()
        villa_fused = villa_model.depth_fusion(x_tensor).float()
        ours_logits = ours_model(x_tensor).float()
        villa_logits = _extract_villa_logits(villa_model(x_tensor)).float()
        ours_probs = torch.sigmoid(ours_logits)
        villa_probs = torch.sigmoid(villa_logits)

    for label, tensor in (
        ("ours_fused", ours_fused),
        ("villa_fused", villa_fused),
        ("ours_logits", ours_logits),
        ("villa_logits", villa_logits),
        ("ours_probs", ours_probs),
        ("villa_probs", villa_probs),
    ):
        if not torch.isfinite(tensor).all():
            raise RuntimeError(f"non-finite values in {label}")

    diffs = {
        "depth_fusion_max_abs": float((ours_fused - villa_fused).abs().max().item()),
        "depth_fusion_mean_abs": float((ours_fused - villa_fused).abs().mean().item()),
        "logits_max_abs": float((ours_logits - villa_logits).abs().max().item()),
        "logits_mean_abs": float((ours_logits - villa_logits).abs().mean().item()),
        "probs_max_abs": float((ours_probs - villa_probs).abs().max().item()),
        "probs_mean_abs": float((ours_probs - villa_probs).abs().mean().item()),
    }
    passed = (
        diffs["depth_fusion_max_abs"] <= tolerances["depth_fusion_max_abs"]
        and diffs["logits_max_abs"] <= tolerances["logits_max_abs"]
        and diffs["probs_max_abs"] <= tolerances["probs_max_abs"]
    )
    return {
        "passed": passed,
        "tolerances": dict(tolerances),
        "diffs": diffs,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--manifest", required=True, type=Path, help="frozen benchmark manifest.json")
    parser.add_argument(
        "--villa-src",
        required=True,
        type=Path,
        help="path to pinned ScrollPrize/villa@c8f3ba45 vesuvius/src directory",
    )
    parser.add_argument("--models", default="", help="comma-separated checkpoint names (default: all)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("/content/checkpoints"))
    parser.add_argument("--out-dir", type=Path, default=Path("/content/parity"))
    parser.add_argument("--min-free-gb", type=float, default=15.0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    args.models = [m for m in args.models.split(",") if m]
    if not math.isfinite(args.min_free_gb) or args.min_free_gb < 15.0:
        parser.error("--min-free-gb must be finite and >= 15.0")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    runner = load_baseline_module()
    fp32_tol = runner.PARITY_FP32_TOLERANCES
    fp16_tol = runner.PARITY_FP16_TOLERANCES

    manifest, freeze = benchmark.load_frozen_manifest(args.manifest)
    git_state = benchmark.git_freeze_state(args.manifest)
    villa_commit = verify_villa_commit(args.villa_src)
    unknown = [m for m in args.models if m not in manifest["checkpoints"]]
    if unknown:
        raise SystemExit(f"unknown models {unknown}; registry has {sorted(manifest['checkpoints'])}")
    model_names = args.models or list(manifest["checkpoints"])

    expected_code_paths = {
        "scripts/colab_villa_parity_check.py": Path(__file__),
        "scripts/colab_blackwell_baseline.py": Path(runner.__file__),
        "src/vesuvius_lab/benchmark.py": Path(benchmark.__file__),
        "src/vesuvius_lab/catalog.py": Path(catalog.__file__),
        "src/vesuvius_lab/flat_inference.py": Path(fi.__file__),
        "src/vesuvius_lab/metrics.py": Path(metrics.__file__),
        "src/vesuvius_lab/storage.py": Path(storage.__file__),
    }
    checkout_root = benchmark.verify_single_checkout(
        args.manifest, expected_paths=expected_code_paths
    )
    code_digests = benchmark.code_file_digests(checkout_root)

    if args.dry_run:
        print(
            json.dumps(
                {
                    "benchmark_id": manifest["benchmark_id"],
                    "freeze_digest": freeze["freeze_digest"],
                    "freeze_git_state": git_state,
                    "villa_commit": villa_commit,
                    "code_sha256": code_digests,
                    "models": model_names,
                    "fp32_tolerances": fp32_tol,
                    "fp16_tolerances": fp16_tol,
                },
                indent=2,
                allow_nan=False,
            )
        )
        return 0

    runner.check_workstation_guard()
    if git_state["state"] != "committed":
        raise SystemExit(
            f"Refusing to run pre-holdout parity check on {git_state['state']!r} checkout.\n"
            f"{git_state['detail']}\n"
            "Commit all code and FREEZE.json before generating parity_receipt.json."
        )
    out_dir = args.out_dir.resolve()
    ckpt_dir = args.checkpoint_dir.resolve()
    runner.check_target_free_space_before_mkdir([out_dir, ckpt_dir], args.min_free_gb)

    try:
        import torch
    except ImportError as exc:
        raise SystemExit("PyTorch is required; run this parity check on Colab GPU.") from exc

    use_cuda = args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but CUDA is unavailable")
    device = torch.device("cuda" if use_cuda else "cpu")
    if device.type != "cuda":
        raise SystemExit(
            "Pre-holdout parity check requires CUDA so deployment FP16 autocast is verified "
            "on the target GPU runtime."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    ink_config_cls, villa_make_model = import_villa_model_api(args.villa_src)

    started_utc = datetime.now(UTC).isoformat()
    wall_start = time.perf_counter()
    model_results: dict[str, Any] = {}
    all_passed = True

    dummy_args = argparse.Namespace(patch_size=None, amp="auto", allow_unexpected_keys=False)

    for name in model_names:
        ckpt = runner.fetch_checkpoint(name, manifest["checkpoints"][name], ckpt_dir)
        entry = runner.load_model(name, ckpt, manifest, dummy_args, device)
        payload = torch.load(ckpt["path"], map_location="cpu", weights_only=True)
        _, state = runner.select_inference_weights(payload)
        state = runner.clean_state_dict(state)

        villa_cfg = ink_config_cls.from_mapping(payload["config"])
        villa_model = villa_make_model(villa_cfg)
        incompat = villa_model.load_state_dict(state, strict=False)
        if incompat.missing_keys:
            raise RuntimeError(
                f"{name}: villa model missing keys during parity load: {incompat.missing_keys[:5]}"
            )
        if incompat.unexpected_keys:
            raise RuntimeError(
                f"{name}: villa model has unexpected keys during parity load: "
                f"{incompat.unexpected_keys[:5]}"
            )
        villa_model = villa_model.to(device).eval()

        batch_np = make_synthetic_input_batch(
            entry["input_depth"], entry["patch_size"], seed=args.seed, batch_size=2
        )
        batch_sha256 = hashlib.sha256(batch_np.tobytes()).hexdigest()
        x_tensor = torch.from_numpy(batch_np).to(device)

        fp32_report = _compare_mode(
            entry["model"],
            villa_model,
            x_tensor,
            device=device,
            amp_dtype=None,
            use_autocast=False,
            tolerances=fp32_tol,
        )
        fp16_report = _compare_mode(
            entry["model"],
            villa_model,
            x_tensor,
            device=device,
            amp_dtype=entry["amp_dtype"],
            use_autocast=bool(entry["info"]["autocast_enabled"]),
            tolerances=fp16_tol,
        )

        # Deterministic replay on the target runtime: two fresh-seeded calls must hash identically.
        predict = runner.make_predict(entry, device, tta=1)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        run1 = predict(batch_np)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        run2 = predict(batch_np)
        sha1 = runner.array_sha256(run1.astype(np.float32, copy=False))
        sha2 = runner.array_sha256(run2.astype(np.float32, copy=False))
        replay_match = sha1 == sha2

        passed = bool(fp32_report["passed"] and fp16_report["passed"] and replay_match)
        all_passed = all_passed and passed
        model_results[name] = {
            "passed": passed,
            "checkpoint_sha256": ckpt["sha256"],
            "patch_size": entry["patch_size"],
            "input_depth": entry["input_depth"],
            "effective_amp": entry["info"]["effective_amp"],
            "synthetic_input_sha256": batch_sha256,
            "fp32": fp32_report,
            "deployment_amp": fp16_report,
            "replay_run1_sha256": sha1,
            "replay_run2_sha256": sha2,
            "replay_match": replay_match,
        }
        print(
            f"[parity] {name}: passed={passed} "
            f"fp32_logits_max={fp32_report['diffs']['logits_max_abs']:.2e} "
            f"amp_logits_max={fp16_report['diffs']['logits_max_abs']:.2e} "
            f"replay_match={replay_match}",
            flush=True,
        )
        del villa_model, entry, x_tensor
        torch.cuda.empty_cache()

    receipt = {
        "benchmark_id": manifest["benchmark_id"],
        "freeze_digest": freeze["freeze_digest"],
        "freeze_git_state": git_state,
        "repo_head": git_state["head"],
        "villa_commit": villa_commit,
        "code_sha256": code_digests,
        "seed": args.seed,
        "all_passed": all_passed,
        "started_utc": started_utc,
        "finished_utc": datetime.now(UTC).isoformat(),
        "wall_seconds": time.perf_counter() - wall_start,
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "device": str(device),
            "gpu": torch.cuda.get_device_name(0),
            "cuda": torch.version.cuda,
            "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
            "cuda_matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
        },
        "models": model_results,
    }
    out_path = out_dir / "parity_receipt.json"
    out_path.write_text(json.dumps(receipt, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[parity] wrote {out_path} (all_passed={all_passed})", flush=True)
    return 0 if all_passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
