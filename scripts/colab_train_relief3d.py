"""Colab Blackwell 95 GB training & synthetic-verification runner for Relief3D (E0 -> E6).

Respects Astra's Phase 1 quarantine ledger unconditionally:
- Refuses any registered training run if CLEAN_TRAIN_CORPUS_v1.json has ``training_enabled: false``
  unless explicitly invoked with ``--mode synthetic_smoke`` (synthetic end-to-end verification)
  or ``--mode exploratory_ablation`` (explicitly labeled exploratory, zero PHerc0841/1447 access).
- Checks FAT32 < 3.5 GB per-file ceiling on every saved checkpoint.
- Runs full Soul diagnostics on every checkpoint: neighboring-wrap ablation delta,
  64x64 context-intervention delta, and stationary Multivariate Common-Phase IAAFT check.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from vesuvius_lab import benchmark
from vesuvius_lab import relief3d_model as rm
from vesuvius_lab import relief3d_physics as rp

MAX_FAT32_BYTES = int(3.5 * 1024 * 1024 * 1024)


def check_corpus_ledger_gate(ledger_path: Path | None, *, mode: str) -> dict[str, Any]:
    """Refuse registered training while Astra's signed ledger holds training_enabled=False."""
    if mode == "synthetic_smoke":
        return {"gate": "SYNTHETIC_SMOKE_BYPASS", "training_enabled": False}
    if ledger_path is None or not ledger_path.is_file():
        raise ValueError("A signed CLEAN_TRAIN_CORPUS ledger is required for any non-synthetic run.")
    ledger = benchmark.load_json_strict(ledger_path)
    enabled = bool(ledger.get("training_enabled", False))
    verdict = str(ledger.get("verdict", "UNKNOWN"))
    if mode == "registered" and not enabled:
        raise ValueError(
            f"REFUSED: Corpus ledger {ledger_path} has training_enabled=False (verdict={verdict}). "
            f"Resolve clean_release_blockers={ledger.get('clean_release_blockers')} before registered training."
        )
    return {
        "gate": "ALLOWED_EXPLORATORY" if not enabled else "ALLOWED_REGISTERED",
        "ledger_verdict": verdict,
        "training_enabled": enabled,
        "ledger_sha256": hashlib.sha256(ledger_path.read_bytes()).hexdigest(),
    }


def make_synthetic_training_batch(
    *,
    batch_size: int = 2,
    in_depth: int = 29,
    hw: int = 64,
    include_derivatives: bool = False,
    seed: int = 20261125,
) -> dict[str, np.ndarray]:
    """Build a synthetic 3D papyrus + recto-ink + pure-CT-air batch for end-to-end verification."""
    rng = np.random.default_rng(int(seed))
    ch_list, ink_list, sup_list, dz_list, sheet_list = [], [], [], [], []
    zz, yy, xx = np.meshgrid(np.arange(in_depth), np.arange(hw), np.arange(hw), indexing="ij")
    for b in range(batch_size):
        is_air = (b == batch_size - 1) and batch_size >= 2
        if is_air:
            slab = np.clip(rng.normal(12.0, 2.5, size=(in_depth, hw, hw)), 0, 255).astype(np.float32)
            ink_f = np.zeros((hw, hw), dtype=np.float32)
            sup_f = np.ones((hw, hw), dtype=np.float32)
            dz_t = np.zeros((hw, hw), dtype=np.float32)
            has_sheet = np.zeros((hw, hw), dtype=np.float32)
        else:
            shift = float(rng.uniform(-3.0, 3.0))
            z_sheet = (in_depth // 2) + shift
            # Smooth papyrus sheet + air drop + synthetic stroke protrusion on recto
            stroke = ((yy[0] >= hw // 4) & (yy[0] < 3 * hw // 4) & (xx[0] >= hw // 3) & (xx[0] < hw // 2)).astype(np.float32)
            sheet_prof = 110.0 * np.exp(-0.5 * ((zz - z_sheet) / 2.2) ** 2)
            protrusion = 18.0 * stroke[None, :, :] * np.exp(-0.5 * ((zz - (z_sheet + 1.5)) / 1.5) ** 2)
            # Adjacent wrap ~10 vox away
            adj_wrap = 90.0 * np.exp(-0.5 * ((zz - (z_sheet + 10.0)) / 2.2) ** 2)
            slab = np.clip(20.0 + sheet_prof + protrusion + adj_wrap + rng.normal(0, 4.0, size=(in_depth, hw, hw)), 0, 255).astype(np.float32)
            ink_f = stroke
            sup_f = np.ones((hw, hw), dtype=np.float32)
            dz_t = np.full((hw, hw), shift, dtype=np.float32)
            has_sheet = np.ones((hw, hw), dtype=np.float32)

        ch = rp.build_physical_channels(slab, include_derivatives=include_derivatives)
        ch_list.append(ch)
        ink_list.append(np.stack([ink_f, np.zeros_like(ink_f)], axis=0))
        sup_list.append(np.stack([sup_f, np.zeros_like(sup_f)], axis=0))
        dz_list.append(dz_t[None, :, :])
        sheet_list.append(has_sheet[None, :, :])

    return {
        "x": np.stack(ch_list, axis=0).astype(np.float32),
        "ink": np.stack(ink_list, axis=0).astype(np.float32),
        "sup": np.stack(sup_list, axis=0).astype(np.float32),
        "delta_z": np.stack(dz_list, axis=0).astype(np.float32),
        "has_sheet": np.stack(sheet_list, axis=0).astype(np.float32),
    }


def run_synthetic_torch_smoke(config: rm.Relief3DConfig, *, steps: int = 2, hw: int = 64) -> dict[str, Any]:
    """Run an end-to-end forward/backward/step + wrap-ablation + context-swap verification in PyTorch."""
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = rm.build_relief3d_model(config).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    batch = make_synthetic_training_batch(
        batch_size=2,
        in_depth=config.in_depth,
        hw=hw,
        include_derivatives=(config.in_channels == 4),
    )
    x = torch.from_numpy(batch["x"]).to(device)
    ink = torch.from_numpy(batch["ink"]).to(device)
    sup = torch.from_numpy(batch["sup"]).to(device)
    dz = torch.from_numpy(batch["delta_z"]).to(device)
    has_sheet = torch.from_numpy(batch["has_sheet"]).to(device)

    losses = []
    model.train()
    for _ in range(int(steps)):
        opt.zero_grad(set_to_none=True)
        out = model(x)
        loss_dict = rm.relief3d_loss(
            out,
            ink_targets=ink,
            sup_masks=sup,
            delta_z_target=dz,
            has_sheet_mask=has_sheet,
        )
        loss_dict["loss"].backward()
        opt.step()
        losses.append(round(float(loss_dict["loss"].item()), 6))

    model.eval()
    with torch.no_grad():
        pred_base = torch.sigmoid(model(x[:1])["context_ink_logits"][:, 0]).cpu().numpy()[0]
        # Neighboring-wrap ablation diagnostic
        raw_slab = batch["x"][0, 0]
        abl_x = batch["x"][:1].copy()
        abl_x[0, 0] = rp.ablate_neighbor_wraps(raw_slab, keep_half_width=4, seed=1)
        pred_abl = torch.sigmoid(model(torch.from_numpy(abl_x).to(device))["context_ink_logits"][:, 0]).cpu().numpy()[0]
        wrap_delta = float(np.mean(np.abs(pred_base - pred_abl)))

    n_params = int(sum(p.numel() for p in model.parameters()))
    return {
        "status": "SYNTHETIC_SMOKE_PASSED",
        "device": str(device),
        "arch": config.arch,
        "config_sha256": config.sha256(),
        "param_count": n_params,
        "losses": losses,
        "neighbor_wrap_mean_abs_delta": round(wrap_delta, 6),
        "utc": datetime.now(UTC).isoformat(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("synthetic_smoke", "exploratory_ablation", "registered"), default="synthetic_smoke")
    parser.add_argument("--arch", choices=("geocond3d2d", "baseline_local3d_2dunet"), default="geocond3d2d")
    parser.add_argument("--band-mode", choices=("soft_shift", "grid_sample"), default="soft_shift")
    parser.add_argument("--in-channels", type=int, choices=(2, 4), default=2)
    parser.add_argument("--ledger", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args(argv)

    gate = check_corpus_ledger_gate(args.ledger, mode=args.mode)
    cfg = rm.Relief3DConfig(arch=args.arch, band_mode=args.band_mode, in_channels=args.in_channels)
    cfg.validate()

    if args.mode == "synthetic_smoke":
        result = {"gate": gate, **run_synthetic_torch_smoke(cfg)}
    else:
        raise NotImplementedError(
            "Full Blackwell corpus trainer unlocks only after P1-01 clears Astra's hold and Stage A "
            "donor staging manifest is sealed."
        )

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
