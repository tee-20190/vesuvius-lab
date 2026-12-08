"""CPU torch diagnostics for the flat Stage-1 ink loss (low memory, 64^3 crops, existing model/loss).

Modes
-----
grads    Per-term gradient norms of the weighted loss terms, grouped by module (shared trunk, each
         head, ink MLP), for a fresh model and for each checkpoint given; the cosine between the
         ink terms' trunk gradient and the geometry terms' trunk gradient; and the in-crop AUC of
         the recto-face ink logit against the labels.
overfit  Train the existing model with the existing loss on a few FIXED crops (no augmentation),
         AdamW at a constant learning rate, and log every term plus the recto-logit AUC on those
         crops. Both train-crop metrics and held-out crop metrics at `step` are evaluated BEFORE
         `clip_grad_norm_` and `opt.step()` so `step == 0` reflects true pre-update weights.

Crops are cut from shards the way `ink3d_pilot.sample_random_subcrop` does (anchored on an ink
voxel when prefer_ink), but only the needed keys are decoded and only the crop is converted to
float32, so memory stays small. Torch is imported lazily inside functions.

Usage:
  uv run python scripts/stage1_ink_torch_diag.py grads --shard <npz>:<ink|neg|blank> --out <json>
  uv run python scripts/stage1_ink_torch_diag.py overfit --shard <npz>:<ink|neg|blank> --out <json>
"""

from __future__ import annotations

import argparse
import io
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

KEYS_U8 = ("ink", "ink_mask", "recto", "recto_mask", "normal_signed_mask")
TRUNK = ("stem", "enc", "dec", "pre_unpack", "native_refine")
GEOMETRY_TERMS = ("l_mid", "l_axis", "l_side", "l_off", "l_res", "l_lc")
INK_TERMS = ("l_ink", "l_verso", "l_verso_rot90", "l_soft")


def cut_crop(
    path: Path, crop: int, rng: np.random.Generator, prefer_ink: bool | None
) -> tuple[dict[str, np.ndarray], list[int]]:
    with np.load(path, allow_pickle=False) as z:
        ink = z["ink_u8"]
        im = z["ink_mask_u8"]
        d, h, w = ink.shape
        step = 4
        mask_sub = im[::step, ::step, ::step] >= 13  # ink_mask > 0.05
        ink_sub = ink[::step, ::step, ::step] >= 128  # ink > 0.5
        if prefer_ink is True:
            cand = np.argwhere(mask_sub & ink_sub)
        elif prefer_ink is False:
            cand = np.argwhere(mask_sub & ~ink_sub)
        else:
            cand = np.argwhere(mask_sub)
        if len(cand) == 0:
            cand = np.argwhere(mask_sub)
        c = int(crop)
        if len(cand) > 0:
            cz, cy, cx = cand[int(rng.integers(0, len(cand)))] * step
            jit = max(1, c // 4)
            z0 = max(0, min(d - c, int(cz) - c // 2 + int(rng.integers(-jit, jit + 1))))
            y0 = max(0, min(h - c, int(cy) - c // 2 + int(rng.integers(-jit, jit + 1))))
            x0 = max(0, min(w - c, int(cx) - c // 2 + int(rng.integers(-jit, jit + 1))))
        else:
            z0, y0, x0 = (int(rng.integers(0, s - c + 1)) for s in (d, h, w))
        sl = (slice(z0, z0 + c), slice(y0, y0 + c), slice(x0, x0 + c))
        sample: dict[str, np.ndarray] = {"ct": z["ct_u8"][sl].astype(np.float32)}
        sample["normal_xyz"] = (
            z["normal_xyz_i8"][(slice(None), *sl)].astype(np.float32) / 127.0
        ).astype(np.float32)
        for k in KEYS_U8:
            sample[k] = (z[f"{k}_u8"][sl].astype(np.float32) / 255.0).astype(np.float32)
    return sample, [z0, y0, x0]


def rank_auc(score: np.ndarray, y: np.ndarray) -> float | None:
    from scipy.stats import rankdata

    pos = y > 0.5
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 < 50 or n0 < 50:
        return None
    r = rankdata(score)
    return round(float((r[pos].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)), 4)


def build_pieces(specs: list[str], crop: int, seed: int) -> list[dict[str, Any]]:
    import torch  # noqa: F401  (imported lazily so the torch path is checked early)

    from vesuvius_lab import ink3d_pilot as pilot

    pieces: list[dict[str, Any]] = []
    for i, spec in enumerate(specs):
        path_s, _, kind = spec.rpartition(":")
        if kind not in ("ink", "neg", "blank", "any"):
            raise SystemExit(f"bad --shard spec {spec!r}: use <path>:<ink|neg|blank|any>")
        rng = np.random.default_rng(seed + 101 * i)
        prefer = True if kind == "ink" else (False if kind == "neg" else None)
        sample, origin = cut_crop(Path(path_s), crop, rng, prefer)
        batch = pilot._sample_to_torch_batch(sample, use_physics_channels=False, device="cpu")
        pieces.append(
            {
                "shard": Path(path_s).name,
                "kind": kind,
                "origin_zyx": origin,
                "batch": batch,
                "is_blank": kind == "blank",
            }
        )
    return pieces


def oracle_geometry(out: dict[str, Any], batch: dict[str, Any], model: Any, offset_vx: float) -> dict[str, Any]:
    """Replace predicted axis/offsets by the bank's signed normal + fixed offset, keeping ink scoring unchanged."""
    import torch

    from vesuvius_lab import ink3d_paired_face as pf

    n = batch["normal_xyz"].float()
    n_len = torch.linalg.norm(n, dim=1, keepdim=True)
    axis = torch.where(n_len > 0.5, n / n_len.clamp_min(1e-6), out["axis_xyz"].detach().float())
    offs = torch.full_like(out["face_offsets"], float(offset_vx))
    ct_norm = pf.normalize_crop_otsu_p1_p99(batch["ct"])
    lp, lm = pf.score_paired_faces_from_raw_ct(ct_norm, axis, offs, out["appearance"], model.ink_mlp)
    return {**out, "axis_xyz": axis, "face_offsets": offs, "logit_plus": lp, "logit_minus": lm}


def loss_terms(
    model: Any,
    piece: dict[str, Any],
    cfg: Any,
    *,
    oracle_offset_vx: float | None = None,
) -> tuple[dict[str, Any], Any, dict[str, Any], dict[str, int]]:
    from vesuvius_lab import ink3d_stage1_trainer as st1

    out = model(piece["batch"]["ct"], apply_narrow_writeout=False)
    if oracle_offset_vx is not None:
        out = oracle_geometry(out, piece["batch"], model, oracle_offset_vx)
    terms: dict[str, Any] = {}
    support: dict[str, int] = {}
    total, _ = st1.compute_paired_face_loss(
        out,
        piece["batch"],
        is_blank_shard=piece["is_blank"],
        label_smoothing=cfg.label_smoothing,
        centerline_brier_nnpu=cfg.centerline_brier_nnpu,
        use_verso_90_negatives=cfg.use_verso_90_negatives,
        ink_mlp=model.ink_mlp,
        terms_out=terms,
        support_out=support,
    )
    return out, total, terms, support


def recto_logit_and_labels(
    out: dict[str, Any], batch: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float | None]:
    import torch

    n = batch["normal_xyz"].float()
    n_len = torch.linalg.norm(n, dim=1, keepdim=True)
    nn_ = n / n_len.clamp_min(1e-6)
    s_dot = (out["axis_xyz"].float().detach() * nn_).sum(dim=1, keepdim=True)
    m = (
        (batch["ink_mask"] > 0.5)
        & (batch["normal_signed_mask"] > 0.5)
        & (n_len > 0.5)
        & (s_dot.abs() > 1e-6)
    )
    lr_ = torch.where(s_dot > 0, out["logit_plus"], out["logit_minus"]).detach()
    lv_ = torch.where(s_dot > 0, out["logit_minus"], out["logit_plus"]).detach()
    y = batch["ink"] > 0.5
    abs_cos = float(s_dot[m].abs().mean()) if bool(m.any()) else None
    return lr_[m].numpy(), lv_[m].numpy(), y[m].numpy(), abs_cos


def group_of(name: str) -> str:
    top = name.split(".", 1)[0]
    return "trunk" if top in TRUNK else top


def grad_report(model: Any, pieces: list[dict[str, Any]], cfg: Any) -> dict[str, Any]:
    import torch

    from vesuvius_lab import ink3d_stage1_trainer as st1

    weights = st1.PAIRED_FACE_LOSS_WEIGHTS
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    params = [p for _, p in named]
    trunk_idx = [i for i, (n, _) in enumerate(named) if group_of(n) == "trunk"]
    per_piece: list[dict[str, Any]] = []
    for pc in pieces:
        model.zero_grad(set_to_none=True)
        out, total, terms, support = loss_terms(model, pc, cfg)
        lr_, lv_, y, abs_cos = recto_logit_and_labels(out, pc["batch"])
        row: dict[str, Any] = {
            "shard": pc["shard"],
            "kind": pc["kind"],
            "origin_zyx": pc["origin_zyx"],
            "support": {k: int(v) for k, v in support.items()},
            "terms": {k: round(float(v.detach()), 5) for k, v in terms.items()},
            "recto_logit_mean": round(float(lr_.mean()), 4) if lr_.size else None,
            "recto_logit_std": round(float(lr_.std()), 4) if lr_.size else None,
            "verso_logit_mean": round(float(lv_.mean()), 4) if lv_.size else None,
            "recto_logit_auc": rank_auc(lr_, y) if lr_.size else None,
            "ink_prevalence_band": round(float(y.mean()), 4) if y.size else None,
            "mean_abs_cos_axis_vs_label_normal_in_band": (
                None if abs_cos is None else round(abs_cos, 4)
            ),
            "grad_norm_by_group": {},
        }
        trunk_vecs: dict[str, Any] = {}
        for t, wt in weights.items():
            if (
                float(wt) == 0.0
                or t not in terms
                or not terms[t].requires_grad
                or int(support.get(t, 0)) == 0
            ):
                continue
            gs = torch.autograd.grad(
                float(wt) * terms[t], params, retain_graph=True, allow_unused=True
            )
            sq: dict[str, float] = {}
            for (n, _), g in zip(named, gs, strict=True):
                if g is None:
                    continue
                sq[group_of(n)] = sq.get(group_of(n), 0.0) + float(g.double().pow(2).sum())
            row["grad_norm_by_group"][t] = {
                k: float(f"{math.sqrt(v):.4g}") for k, v in sorted(sq.items()) if v > 0
            }
            trunk_vecs[t] = torch.cat(
                [
                    (gs[i] if gs[i] is not None else torch.zeros_like(params[i]))
                    .reshape(-1)
                    .double()
                    for i in trunk_idx
                ]
            )
        ink_list = [trunk_vecs[t] for t in INK_TERMS if t in trunk_vecs]
        geo_list = [trunk_vecs[t] for t in GEOMETRY_TERMS if t in trunk_vecs]
        ink_v = torch.stack(ink_list).sum(dim=0) if ink_list else None
        geo_v = torch.stack(geo_list).sum(dim=0) if geo_list else None
        if ink_v is not None and geo_v is not None:
            row["trunk_norm_ink_terms"] = float(f"{float(ink_v.norm()):.4g}")
            row["trunk_norm_geometry_terms"] = float(f"{float(geo_v.norm()):.4g}")
            row["trunk_cos_ink_vs_geometry"] = round(
                float(torch.dot(ink_v, geo_v) / (ink_v.norm() * geo_v.norm() + 1e-30)), 4
            )
        per_piece.append(row)
        del out, total, terms
    return {"pieces": per_piece}


def make_model(widths: tuple[int, ...], seed: int, ckpt: Path | None) -> Any:
    import torch

    from vesuvius_lab import ink3d_paired_face as pf

    torch.manual_seed(seed)
    model = pf.build_paired_face_student_3d(widths=widths, separate_ink_decoder=False)
    model.use_grad_checkpoint = False
    if ckpt is not None:
        buf = Path(ckpt).read_bytes()
        obj = torch.load(io.BytesIO(buf), map_location="cpu", weights_only=True)
        sd = obj
        if isinstance(obj, dict):
            for key in ("model_state_dict", "state_dict", "model", "ema_state_dict"):
                if key in obj and isinstance(obj[key], dict):
                    sd = obj[key]
                    break
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if missing or unexpected:
            raise SystemExit(
                f"{ckpt}: state dict mismatch, missing={list(missing)[:5]} "
                f"unexpected={list(unexpected)[:5]}"
            )
    return model


def run_grads(args: Any, cfg: Any, widths: tuple[int, ...]) -> dict[str, Any]:
    pieces = build_pieces(args.shard, args.crop, args.seed)
    res: dict[str, Any] = {"mode": "grads", "crop": args.crop, "models": []}
    for ck in [None, *args.ckpt]:
        model = make_model(widths, args.seed, ck)
        model.train()
        t0 = time.monotonic()
        rep = grad_report(model, pieces, cfg)
        rep["model"] = "fresh_init" if ck is None else str(ck)
        rep["seconds"] = round(time.monotonic() - t0, 1)
        res["models"].append(rep)
        print(json.dumps({"model": rep["model"], "seconds": rep["seconds"]}))
        for row in rep["pieces"]:
            gi = row["grad_norm_by_group"]
            print(
                json.dumps(
                    {
                        "shard": row["shard"],
                        "kind": row["kind"],
                        "l_ink": row["terms"].get("l_ink"),
                        "recto_auc": row["recto_logit_auc"],
                        "recto_mean": row["recto_logit_mean"],
                        "prev": row["ink_prevalence_band"],
                        "cos_ink_geo": row.get("trunk_cos_ink_vs_geometry"),
                        "trunk_ink": row.get("trunk_norm_ink_terms"),
                        "trunk_geo": row.get("trunk_norm_geometry_terms"),
                        "ink_mlp_from_l_ink": gi.get("l_ink", {}).get("ink_mlp"),
                        "app_from_l_ink": gi.get("l_ink", {}).get("appearance_head"),
                    }
                )
            )
            sys.stdout.flush()
        del model
    return res


def _eval_held_pieces(
    model: Any,
    held_pieces: list[dict[str, Any]],
    cfg: Any,
    *,
    oracle_offset_vx: float | None,
) -> dict[str, Any]:
    import torch

    hl: list[np.ndarray] = []
    hy: list[np.ndarray] = []
    hink = 0.0
    with torch.no_grad():
        for pc in held_pieces:
            out_h, _, terms_h, _ = loss_terms(model, pc, cfg, oracle_offset_vx=oracle_offset_vx)
            hink += float(terms_h["l_ink"]) / len(held_pieces)
            a_, _, b_, _ = recto_logit_and_labels(out_h, pc["batch"])
            hl.append(a_)
            hy.append(b_)
            del out_h, terms_h
    per_crop = [rank_auc(a_, b_) for a_, b_ in zip(hl, hy, strict=True)]
    mixed = [x for x in per_crop if x is not None]
    return {
        "held_l_ink": round(hink, 5),
        "held_recto_auc": rank_auc(np.concatenate(hl), np.concatenate(hy)),
        "held_recto_auc_per_crop": per_crop,
        "held_recto_auc_mean_mixed": round(float(np.mean(mixed)), 4) if mixed else None,
    }


def run_overfit(args: Any, cfg: Any, widths: tuple[int, ...]) -> dict[str, Any]:
    import torch

    from vesuvius_lab import ink3d_stage1_trainer as st1

    pieces = build_pieces(args.shard, args.crop, args.seed)
    held_pieces = (
        build_pieces(args.held_shard, args.crop, args.seed + 50021) if args.held_shard else []
    )
    model = make_model(widths, args.seed, args.ckpt[0] if args.ckpt else None)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=cfg.weight_decay)
    weights = st1.PAIRED_FACE_LOSS_WEIGHTS
    hist: list[dict[str, Any]] = []
    t0 = time.monotonic()
    for step in range(args.steps + 1):
        log_now = step % args.log_every == 0 or step == args.steps
        opt.zero_grad(set_to_none=True)
        acc = {k: 0.0 for k in weights}
        lr_all: list[np.ndarray] = []
        y_all: list[np.ndarray] = []
        cos_all: list[float] = []

        # 1. Evaluate training pieces (with backward when step < args.steps, no_grad at final eval).
        if step < args.steps:
            for pc in pieces:
                out, total, terms, _ = loss_terms(
                    model, pc, cfg, oracle_offset_vx=args.oracle_offset_vx
                )
                obj = total if args.objective == "full" else terms["l_ink"]
                (obj / len(pieces)).backward()
                for k in weights:
                    if k in terms:
                        acc[k] += float(terms[k].detach()) / len(pieces)
                if log_now and not pc["is_blank"]:
                    lr_, _, y, abs_cos = recto_logit_and_labels(out, pc["batch"])
                    lr_all.append(lr_)
                    y_all.append(y)
                    if abs_cos is not None:
                        cos_all.append(abs_cos)
                del out, total, terms
        else:
            with torch.no_grad():
                for pc in pieces:
                    out, total, terms, _ = loss_terms(
                        model, pc, cfg, oracle_offset_vx=args.oracle_offset_vx
                    )
                    for k in weights:
                        if k in terms:
                            acc[k] += float(terms[k].detach()) / len(pieces)
                    if log_now and not pc["is_blank"]:
                        lr_, _, y, abs_cos = recto_logit_and_labels(out, pc["batch"])
                        lr_all.append(lr_)
                        y_all.append(y)
                        if abs_cos is not None:
                            cos_all.append(abs_cos)
                    del out, total, terms

        # 2. Evaluate held-out pieces BEFORE clip_grad_norm_ and opt.step() so step==0 is pure init.
        held = (
            _eval_held_pieces(model, held_pieces, cfg, oracle_offset_vx=args.oracle_offset_vx)
            if (log_now and held_pieces)
            else {}
        )

        # 3. Apply optimizer step after pre-update metrics have been captured.
        if step < args.steps:
            gn: float | None = float(
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
            )
            opt.step()
        else:
            gn = None

        if log_now:
            auc = rank_auc(np.concatenate(lr_all), np.concatenate(y_all)) if lr_all else None
            row = {
                "step": step,
                **{k: round(v, 5) for k, v in acc.items()},
                "recto_auc_train_crops": auc,
                "mean_abs_cos_axis": round(float(np.mean(cos_all)), 4) if cos_all else None,
                **held,
                "grad_norm": None if gn is None else round(gn, 4),
                "elapsed_s": round(time.monotonic() - t0, 1),
            }
            hist.append(row)
            summary_keys = (
                "step",
                "l_ink",
                "l_verso",
                "l_soft",
                "l_axis",
                "l_mid",
                "l_side",
                "recto_auc_train_crops",
                "held_l_ink",
                "held_recto_auc",
                "held_recto_auc_per_crop",
                "held_recto_auc_mean_mixed",
                "mean_abs_cos_axis",
                "grad_norm",
                "elapsed_s",
            )
            print(json.dumps({k: row.get(k) for k in summary_keys}))
            sys.stdout.flush()
    return {
        "mode": "overfit",
        "objective": args.objective,
        "lr": args.lr,
        "steps": args.steps,
        "crop": args.crop,
        "oracle_offset_vx": args.oracle_offset_vx,
        "pieces": [{k: p[k] for k in ("shard", "kind", "origin_zyx")} for p in pieces],
        "held_pieces": [{k: p[k] for k in ("shard", "kind", "origin_zyx")} for p in held_pieces],
        "history": hist,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("grads", "overfit"))
    ap.add_argument("--shard", nargs="+", required=True, help="<path>:<ink|neg|blank|any>")
    ap.add_argument("--ckpt", nargs="*", type=Path, default=[])
    ap.add_argument(
        "--held-shard", nargs="*", default=[], help="overfit only: <path>:<kind> for held-out crops"
    )
    ap.add_argument("--crop", type=int, default=64)
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--objective", choices=("full", "ink"), default="full")
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument(
        "--oracle-offset-vx",
        type=float,
        default=None,
        help="overfit only: score the faces along the bank's signed normal at this fixed offset",
    )
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    import torch

    from vesuvius_lab import ink3d_stage1_trainer as st1

    torch.set_num_threads(int(args.threads))
    cfg = st1.Stage1PairedFaceConfig()
    widths = tuple(cfg.widths)
    res = run_grads(args, cfg, widths) if args.mode == "grads" else run_overfit(args, cfg, widths)
    res["torch"] = torch.__version__
    res["threads"] = int(args.threads)
    args.out.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
