"""Blind visual check packs for 3D ink checkpoints: render, plan, score, or list the default targets.

render  Predict each target's firewall-legal ROI with every given PairedFaceStudent3D checkpoint (and,
        with --arm-t, the Arm T baseline), project the recto (0 um), verso-bleed (-28 um) and
        neighbour-wrap (+48 um) slabs, and write unmarked >=512 px panels plus seamless matched null
        controls into reader slots under C:\\vesuvius_readers\\<pack_id>\\. ANSWER_KEY.json,
        RUN_RECEIPT.json, float maps and contact sheets go to <data_root>\\outputs\\<pack_id>\\,
        outside the readers tree.
plan    Resolve meshes, CT metadata, firewall checks, recto signs and panel windows; read no CT voxels.
score   Join reader verdict.json files to ANSWER_KEY.json and summarise them (descriptive only).
targets List the built-in targets.

Example (Phase 1B harvest, CPU):
  uv run python scripts/render_ink3d_blind_check.py render ^
      --checkpoint ema=D:\\...\\paired_face_ema.pth --arm-t --device cpu
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from vesuvius_lab import ink3d_blind_check as bc
from vesuvius_lab import storage


def _pairs(values: list[str] | None, what: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in values or []:
        name, sep, value = item.partition("=")
        if not sep or not name.strip() or not value.strip():
            raise SystemExit(f"--{what} expects NAME=VALUE, got {item!r}")
        if name.strip() in out:
            raise SystemExit(f"--{what} given twice for {name.strip()!r}")
        out[name.strip()] = value.strip()
    return out


def _data_root(arg: str | None) -> Path:
    if arg:
        return storage.validate_workstation_data_root(Path(arg))
    return storage.load_storage_config().data_root


def _targets(args: argparse.Namespace) -> list[bc.BlindTarget]:
    names = [n.strip() for n in (args.targets or "").split(",") if n.strip()] or None
    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    targets = bc.select_targets(groups=groups, names=names, include_pherc0306b=args.include_pherc0306b)
    centers = {}
    for name, value in _pairs(args.center, "center").items():
        parts = [p.strip() for p in value.split(",")]
        if len(parts) != 3:
            raise SystemExit(f"--center {name}= expects z,y,x")
        centers[name] = tuple(int(float(p)) for p in parts)
    return bc.apply_target_overrides(targets, meshes=_pairs(args.mesh, "mesh"), centers_zyx=centers)


def _recto_signs(args: argparse.Namespace) -> dict[str, int]:
    signs = {}
    for name, value in _pairs(args.recto_sign, "recto-sign").items():
        if value not in ("+1", "1", "-1"):
            raise SystemExit(f"--recto-sign {name}= expects +1 or -1, got {value!r}")
        signs[name] = -1 if value == "-1" else 1
    return signs


def _add_target_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("--groups", default=",".join(bc.DEFAULT_GROUPS), help=f"comma list from {bc.TARGET_GROUPS}")
    p.add_argument("--targets", default="", help="comma list of target names (overrides --groups)")
    p.add_argument("--include-pherc0306b", action="store_true", help="opt in to the PHerc0306B blind control")
    p.add_argument("--mesh", action="append", metavar="NAME=PATH", help="use this tifxyz folder for a target")
    p.add_argument("--center", action="append", metavar="NAME=Z,Y,X", help="centre a target here (L0 voxels)")
    p.add_argument("--recto-sign", action="append", metavar="NAME=+1|-1", help="override the geometric recto sign")
    p.add_argument(
        "--roi-size",
        type=int,
        default=bc.DEFAULT_ROI_SIZE,
        help=f"cubic ROI edge in voxels (multiple of 16; default {bc.DEFAULT_ROI_SIZE})",
    )
    p.add_argument(
        "--panel-px",
        type=int,
        default=bc.DEFAULT_PANEL_PX,
        help=f"largest panel edge in render pixels (>= {bc.MIN_LEGIBLE_PANEL_PX} unless --allow-subletter-panel-px)",
    )
    p.add_argument(
        "--allow-subletter-panel-px",
        action="store_true",
        default=False,
        help=f"explicitly allow panel_px < {bc.MIN_LEGIBLE_PANEL_PX} px (for synthetic tests only)",
    )
    p.add_argument("--block-px", type=int, default=32, help="panel window size alignment step in pixels")
    p.add_argument(
        "--edge-margin-vx",
        type=int,
        default=32,
        help="keep every slab tap this far inside the ROI; render raises it to the checkpoints' (crop - core) / 2",
    )
    p.add_argument("--data-root", default=None, help="defaults to configs/storage.toml or VESUVIUS_DATA_DIR")
    p.add_argument(
        "--skip-unavailable",
        action="store_true",
        help="skip (and record) targets that cannot be planned; never a known-answer target or a firewall refusal",
    )


def _cmd_targets(_: argparse.Namespace) -> int:
    for t in bc.TARGETS:
        centre = f"zyx={t.center_zyx}" if t.center_zyx else f"uv_rc={t.center_uv_rc}"
        print(f"{t.name:22s} {t.group:17s} {t.scroll:11s} vol={t.volume_id} {t.pitch_um}um {centre}  {t.note}")
    return 0


def _cmd_plan(args: argparse.Namespace) -> int:
    data_root = _data_root(args.data_root)
    planned, skipped = bc.plan_targets(
        _targets(args),
        data_root=data_root,
        firewall=bc.fw.HoldoutFirewall(),
        roi_size=args.roi_size,
        panel_px=args.panel_px,
        block_px=args.block_px,
        edge_margin_vx=args.edge_margin_vx,
        recto_sign_overrides=_recto_signs(args),
        skip_unavailable=args.skip_unavailable,
        allow_blind_opt_in=args.include_pherc0306b,
        allow_subletter_panel_px=args.allow_subletter_panel_px,
        log=lambda msg: print(msg, file=sys.stderr, flush=True),
    )
    payload = {"schema": bc.PLAN_SCHEMA, "targets": [plan.summary() for plan, _ in planned], "skipped_targets": skipped}
    text = json.dumps(payload, indent=2, default=bc._json_default)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


def _build_arms(args: argparse.Namespace, data_root: Path) -> list[Any]:
    arms: list[Any] = []
    ckpt_cache = (
        None
        if args.no_checkpoint_cache
        else (Path(args.checkpoint_cache_dir) if args.checkpoint_cache_dir else data_root / "cache" / "ink3d_blind_check" / "paired_face_volumes")
    )
    for item in args.checkpoint or []:
        name, sep, path = item.partition("=")
        if not sep:
            name, path = "", item
        arms.append(
            bc.PairedFaceArm(
                Path(path.strip()),
                name=name.strip() or None,
                device=args.device,
                crop_size=args.crop_size,
                core_size=args.core_size,
                stride=args.stride,
                soft_gate=args.soft_gate,
                use_bf16=args.bf16,
                cache_dir=ckpt_cache,
            )
        )
    if args.arm_t:
        from vesuvius_lab import ink3d_arm_t as arm_t

        paths = []
        for model in [m.strip() for m in args.arm_t_models.split(",") if m.strip()]:
            if model not in arm_t.ALLOWED_ARM_T_MODELS:
                raise SystemExit(f"Arm T model {model!r} is not cleared; choose from {sorted(arm_t.ALLOWED_ARM_T_MODELS)}")
            path = data_root / arm_t.ALLOWED_ARM_T_MODELS[model]["default_rel"]
            if not path.is_file():
                raise SystemExit(f"Arm T checkpoint {model} is not at {path}")
            paths.append(path)
        cache = None if args.no_arm_t_cache else (Path(args.arm_t_cache_dir) if args.arm_t_cache_dir else data_root / "cache" / "ink3d_blind_check" / "arm_t_volumes")
        arms.append(
            bc.ArmTArm(
                paths,
                device=args.device,
                ensemble_mode=args.arm_t_ensemble,
                crop_size=args.arm_t_crop,
                stride=args.arm_t_stride,
                cache_dir=cache,
            )
        )
    if not arms:
        raise SystemExit("give at least one --checkpoint or --arm-t")
    return arms


def _reader_slots(args: argparse.Namespace) -> list[str]:
    return [s.strip() for s in args.reader_slots.split(",") if s.strip()]


def _cmd_render(args: argparse.Namespace, argv: list[str]) -> int:
    data_root = _data_root(args.data_root)
    targets = _targets(args)
    # Check the pack id, slots, output folders and target identities before any checkpoint is loaded.
    pack_id = args.pack_id or bc.default_pack_id()
    key_root = Path(args.key_root) if args.key_root else data_root / "outputs"
    bc.check_pack_layout(pack_id, _reader_slots(args), Path(args.readers_root), key_root / pack_id)
    firewall = bc.fw.HoldoutFirewall()
    for target in targets:
        bc.check_target_identity(target, firewall, allow_blind_opt_in=args.include_pherc0306b)
    arms = _build_arms(args, data_root)
    result = bc.render_blind_pack(
        arms,
        targets,
        data_root=data_root,
        readers_root=Path(args.readers_root),
        key_root=key_root,
        pack_id=pack_id,
        roi_size=args.roi_size,
        panel_px=args.panel_px,
        block_px=args.block_px,
        display_scale=args.display_scale,
        edge_margin_vx=args.edge_margin_vx,
        reader_slots=_reader_slots(args),
        recto_sign_overrides=_recto_signs(args),
        seed=args.seed,
        firewall=firewall,
        skip_unavailable=args.skip_unavailable,
        allow_blind_opt_in=args.include_pherc0306b,
        allow_subletter_panel_px=args.allow_subletter_panel_px,
        argv=argv,
        log=lambda msg: print(msg, flush=True),
    )
    print(json.dumps(result, indent=2, default=bc._json_default))
    return 0


def _cmd_score(args: argparse.Namespace) -> int:
    report = bc.score_blind_pack(Path(args.key), [Path(v) for v in args.verdict], baseline_arm=args.baseline_arm)
    text = json.dumps(report, indent=2)
    if args.out:
        out = Path(args.out)
        if out.exists():
            raise SystemExit(f"{out} exists; scores are never overwritten")
        out.write_text(text, encoding="utf-8")
    brief = {k: v for k, v in report.items() if k != "readers"}
    brief["readers"] = [
        {k: rd[k] for k in ("reader_slot", "reader_id", "model_family", "assignment_id_checked", "missing_panels")}
        | {"summary": rd["summary"]}
        for rd in report["readers"]
    ]
    print(json.dumps(brief, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("targets", help="list the built-in targets")

    plan = sub.add_parser("plan", help="plan targets without reading CT voxels or running a model")
    _add_target_options(plan)
    plan.add_argument("--out", default=None, help="also write the plan JSON here")

    render = sub.add_parser("render", help="render a blind pack")
    _add_target_options(render)
    render.add_argument("--checkpoint", action="append", metavar="[NAME=]PATH", help="Stage 1 paired-face checkpoint")
    render.add_argument("--arm-t", action="store_true", help="add the Arm T baseline (reader-v3 + reader-v4)")
    render.add_argument("--arm-t-models", default="reader-v3,reader-v4")
    render.add_argument("--arm-t-ensemble", choices=("mean", "gmean", "max"), default="mean")
    render.add_argument("--arm-t-crop", type=int, default=256)
    render.add_argument("--arm-t-stride", type=int, default=128)
    render.add_argument("--arm-t-cache-dir", default=None)
    render.add_argument("--no-arm-t-cache", action="store_true")
    render.add_argument(
        "--checkpoint-cache-dir",
        default=None,
        help="default: <data_root>/cache/ink3d_blind_check/paired_face_volumes (a stopped render resumes from it)",
    )
    render.add_argument("--no-checkpoint-cache", action="store_true")
    render.add_argument("--crop-size", type=int, default=None, help="default: the checkpoint's crop_size_infer")
    render.add_argument("--core-size", type=int, default=None, help="default: the checkpoint's core_size_infer")
    render.add_argument("--stride", type=int, default=None, help="default: the checkpoint's stride_infer")
    render.add_argument("--soft-gate", action=argparse.BooleanOptionalAction, default=None)
    render.add_argument("--bf16", action="store_true")
    render.add_argument("--device", default="cpu")
    render.add_argument("--display-scale", type=int, default=bc.DEFAULT_DISPLAY_SCALE)
    render.add_argument("--readers-root", default=str(bc.DEFAULT_READERS_ROOT))
    render.add_argument("--key-root", default=None, help="default: <data_root>/outputs")
    render.add_argument("--pack-id", default=None)
    render.add_argument("--reader-slots", default="reader_a,reader_b")
    render.add_argument("--seed", type=int, default=None)

    score = sub.add_parser("score", help="score reader verdicts against ANSWER_KEY.json")
    score.add_argument("--key", required=True)
    score.add_argument("--verdict", action="append", required=True)
    score.add_argument("--baseline-arm", default=None, help="default: the incumbent Arm T arm when the pack has one")
    score.add_argument("--out", default=None)

    args = parser.parse_args(argv)
    if args.command == "targets":
        return _cmd_targets(args)
    if args.command == "plan":
        return _cmd_plan(args)
    if args.command == "render":
        return _cmd_render(args, argv)
    return _cmd_score(args)


if __name__ == "__main__":
    import faulthandler

    # A native crash in a long CPU render (exit 139 / access violation) then prints the Python stack.
    if not faulthandler.is_enabled():
        faulthandler.enable()
    raise SystemExit(main())
