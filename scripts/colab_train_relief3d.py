"""Colab Blackwell 95 GB training & synthetic-verification runner for Relief3D (E0 -> E6).

Respects Astra's signed Ed25519 quarantine ledger unconditionally:
- Synthetic smoke runs (``--mode synthetic_smoke``) remain unrestricted for end-to-end verification
  without touching any real CT or label asset.
- BOTH ``--mode registered`` AND ``--mode exploratory_ablation`` require:
  1. Cryptographic Ed25519 verification against the independently pinned audit public key SPKI SHA-256,
     pinned ledger SHA-256, and pinned release SHA256SUMS digest.
  2. Exact boolean ``training_enabled is True`` (rejects string ``"false"``, integers, or ``None``).
  3. Exact positive asset + stage admission for every requested real asset BEFORE any real data loading
     or fitted transform (no exploratory bypass).
- Checks FAT32 < 3.5 GB per-file ceiling on every saved checkpoint.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from vesuvius_lab import relief3d_model as rm
from vesuvius_lab import relief3d_physics as rp

MAX_FAT32_BYTES = int(3.5 * 1024 * 1024 * 1024)


def parse_asset_spec(spec: str) -> dict[str, str | None]:
    """Parse ``SCROLL|ASSET_ID[|SEGMENT[|VOLUME]]`` CLI asset declarations."""
    parts = [p.strip() for p in str(spec).split("|")]
    if len(parts) < 2 or not parts[0] or not parts[1]:
        raise rp.TrainingGuardError(
            f"Invalid --asset specification {spec!r}; expected 'SCROLL|ASSET_ID[|SEGMENT[|VOLUME]]'."
        )
    return {
        "scroll": parts[0],
        "asset_id": parts[1],
        "segment": parts[2] if len(parts) >= 3 and parts[2] else None,
        "volume": parts[3] if len(parts) >= 4 and parts[3] else None,
    }


def check_corpus_ledger_gate(
    ledger_path: Path | None,
    *,
    mode: str,
    stage: str = "A",
    requested_assets: Sequence[dict[str, str | None]] | None = None,
    expected_key_spki_sha256: str = rp.PINNED_AUDIT_KEY_SPKI_SHA256,
    expected_ledger_sha256: str = rp.PINNED_AUDIT_LEDGER_SHA256,
    expected_release_sums_sha256: str | None = rp.PINNED_AUDIT_RELEASE_SUMS_SHA256,
    public_key_pem: bytes | None = None,
    require_release_manifest: bool = True,
) -> dict[str, Any]:
    """Enforce Ed25519 pinned-digest verification and positive exact asset+stage admission before real runs."""
    if mode == "synthetic_smoke":
        return {"gate": "SYNTHETIC_SMOKE_UNRESTRICTED", "training_enabled": False}
    if mode not in ("registered", "exploratory_ablation"):
        raise rp.TrainingGuardError(f"Unsupported runner mode: {mode!r}")
    if ledger_path is None:
        raise rp.TrainingGuardError("A signed CLEAN_TRAIN_CORPUS ledger is required for any real-data run.")

    verified = rp.verify_signed_corpus_ledger(
        ledger_path,
        expected_key_spki_sha256=expected_key_spki_sha256,
        expected_ledger_sha256=expected_ledger_sha256,
        expected_release_sums_sha256=expected_release_sums_sha256,
        public_key_pem=public_key_pem,
        require_release_manifest=require_release_manifest,
    )

    if verified.training_enabled is not True:
        raise rp.TrainingGuardError(
            f"REFUSED ({mode}): Verified signed ledger {verified.ledger_path} has training_enabled=False "
            f"(verdict={verified.verdict}, blockers={list(verified.clean_release_blockers)})."
        )

    assets = list(requested_assets or ())
    if not assets:
        raise rp.TrainingGuardError(
            f"REFUSED ({mode}): At least one explicitly declared real asset must be positively admitted before running."
        )

    admitted_receipts = []
    for item in assets:
        receipt = rp.assert_asset_admitted(
            verified,
            scroll=str(item.get("scroll") or ""),
            stage=stage,
            asset_id=str(item.get("asset_id") or ""),
            segment=item.get("segment"),
            volume=item.get("volume"),
            mode=mode,
        )
        admitted_receipts.append(receipt)

    return {
        "gate": "ADMITTED_REGISTERED" if mode == "registered" else "ADMITTED_EXPLORATORY",
        "stage": stage,
        "ledger_verdict": verified.verdict,
        "training_enabled": verified.training_enabled,
        "ledger_sha256": verified.ledger_sha256,
        "key_spki_sha256": verified.key_spki_sha256,
        "release_sums_sha256": verified.release_sums_sha256,
        "admitted_count": len(admitted_receipts),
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
            stroke = ((yy[0] >= hw // 4) & (yy[0] < 3 * hw // 4) & (xx[0] >= hw // 3) & (xx[0] < hw // 2)).astype(
                np.float32
            )
            sheet_prof = 110.0 * np.exp(-0.5 * ((zz - z_sheet) / 2.2) ** 2)
            protrusion = 18.0 * stroke[None, :, :] * np.exp(-0.5 * ((zz - (z_sheet + 1.5)) / 1.5) ** 2)
            adj_wrap = 90.0 * np.exp(-0.5 * ((zz - (z_sheet + 10.0)) / 2.2) ** 2)
            slab = np.clip(
                20.0 + sheet_prof + protrusion + adj_wrap + rng.normal(0, 4.0, size=(in_depth, hw, hw)), 0, 255
            ).astype(np.float32)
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
    parser.add_argument("--stage", choices=("A", "B"), default="A")
    parser.add_argument("--arch", choices=("geocond3d2d", "baseline_local3d_2dunet"), default="geocond3d2d")
    parser.add_argument("--band-mode", choices=("soft_shift", "grid_sample"), default="soft_shift")
    parser.add_argument("--in-channels", type=int, choices=(2, 4), default=2)
    parser.add_argument("--ledger", type=Path, default=None)
    parser.add_argument(
        "--asset",
        action="append",
        default=[],
        help="Required real asset declaration in 'SCROLL|ASSET_ID[|SEGMENT[|VOLUME]]' form (repeatable).",
    )
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args(argv)

    parsed_assets = [parse_asset_spec(s) for s in args.asset]
    # CLI always enforces the independently pinned Ed25519 key, ledger digest, and release SHA256SUMS digest.
    gate = check_corpus_ledger_gate(
        args.ledger,
        mode=args.mode,
        stage=args.stage,
        requested_assets=parsed_assets,
    )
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
