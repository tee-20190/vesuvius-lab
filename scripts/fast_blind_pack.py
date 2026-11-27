"""CLI to build or score a lean Gate-3 fast blind triage pack."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from vesuvius_lab import fast_blind as fb
from vesuvius_lab import storage


def _queued_default_panels(data_root: Path) -> list[fb.PanelSpec]:
    """Assemble the 12 queued Gate-2 windows (9 PHerc1203 + 3 PHerc0813) + matched controls + PHerc0846B anchors."""
    outputs = data_root / "outputs"
    p1203 = outputs / "pherc1203-grown-cpu-read-20261126"
    p0813 = outputs / "eligible-growth-batch2-pherc0813-pherc0358-20261127" / "pipeline" / "out" / "maps"
    p0846b = outputs / "cpu-reader-parity-pherc0846b-20261126" / "run2-villa-mask"
    p0846b_fwd = (
        p0846b
        / "PHerc0846B-s20mm-b03-g08-t2-01-grow20261020153902-grow20261021205750_reader-v3_raw_cpu.tif"
    )
    p0846b_rev = (
        p0846b
        / "PHerc0846B-s20mm-b03-g08-t2-01-grow20261020153902-grow20261021205750_reader-v3_raw_cpu_reversed.tif"
    )

    candidates = [
        # PHerc0813 (3 windows — batch 2)
        ("PHerc0813_z11800_f70_r0_c0", "PHerc0813", "PHerc0813_z11800_f70",
         p0813 / "PHerc0813_z11800_f70_forward_reader-v3_raw.tif",
         p0813 / "PHerc0813_z11800_f70_reversed_reader-v3_raw.tif", 0, 0),
        ("PHerc0813_z11800_f70_r512_c0", "PHerc0813", "PHerc0813_z11800_f70",
         p0813 / "PHerc0813_z11800_f70_forward_reader-v3_raw.tif",
         p0813 / "PHerc0813_z11800_f70_reversed_reader-v3_raw.tif", 512, 0),
        ("PHerc0813_z6800_f70_r512_c512", "PHerc0813", "PHerc0813_z6800_f70",
         p0813 / "PHerc0813_z6800_f70_forward_reader-v3_raw.tif",
         p0813 / "PHerc0813_z6800_f70_reversed_reader-v3_raw.tif", 512, 512),
        # PHerc1203 (9 windows — organizer meshes)
        ("20250925165041633_r512_c0", "PHerc1203", "auto_grown_20250925165041633",
         p1203 / "auto_grown_20250925165041633" / "forward_reader-v3_raw.tif",
         p1203 / "auto_grown_20250925165041633" / "reversed_reader-v3_raw.tif", 512, 0),
        ("20250925165041633_r512_c512", "PHerc1203", "auto_grown_20250925165041633",
         p1203 / "auto_grown_20250925165041633" / "forward_reader-v3_raw.tif",
         p1203 / "auto_grown_20250925165041633" / "reversed_reader-v3_raw.tif", 512, 512),
        ("20250925165041633_r0_c512", "PHerc1203", "auto_grown_20250925165041633",
         p1203 / "auto_grown_20250925165041633" / "forward_reader-v3_raw.tif",
         p1203 / "auto_grown_20250925165041633" / "reversed_reader-v3_raw.tif", 0, 512),
        ("20251005231446965_r2048_c0", "PHerc1203", "auto_grown_20251005231446965",
         p1203 / "auto_grown_20251005231446965" / "forward_reader-v3_raw.tif",
         p1203 / "auto_grown_20251005231446965" / "reversed_reader-v3_raw.tif", 2048, 0),
        ("20251005231446965_r2048_c512", "PHerc1203", "auto_grown_20251005231446965",
         p1203 / "auto_grown_20251005231446965" / "forward_reader-v3_raw.tif",
         p1203 / "auto_grown_20251005231446965" / "reversed_reader-v3_raw.tif", 2048, 512),
        ("20251005231446965_r2048_c1024", "PHerc1203", "auto_grown_20251005231446965",
         p1203 / "auto_grown_20251005231446965" / "forward_reader-v3_raw.tif",
         p1203 / "auto_grown_20251005231446965" / "reversed_reader-v3_raw.tif", 2048, 1024),
        ("20251005230830031_r2048_c0", "PHerc1203", "auto_grown_20251005230830031",
         p1203 / "auto_grown_20251005230830031" / "forward_reader-v3_raw.tif",
         p1203 / "auto_grown_20251005230830031" / "reversed_reader-v3_raw.tif", 2048, 0),
        ("20251005230830031_r1536_c0", "PHerc1203", "auto_grown_20251005230830031",
         p1203 / "auto_grown_20251005230830031" / "forward_reader-v3_raw.tif",
         p1203 / "auto_grown_20251005230830031" / "reversed_reader-v3_raw.tif", 1536, 0),
        ("20251005230830031_r512_c0", "PHerc1203", "auto_grown_20251005230830031",
         p1203 / "auto_grown_20251005230830031" / "forward_reader-v3_raw.tif",
         p1203 / "auto_grown_20251005230830031" / "reversed_reader-v3_raw.tif", 512, 0),
    ]

    panels: list[fb.PanelSpec] = []
    # 12 candidate forward windows
    for sid, scroll, mesh, fwd, _, r, c in candidates:
        panels.append(fb.PanelSpec(sid, "candidate_forward", fwd, r, c, scroll=scroll, mesh=mesh))

    # 6 matched depth-reversed controls (one per distinct mesh + PHerc0846B reversed)
    rev_picks = [candidates[0], candidates[1], candidates[2], candidates[3], candidates[6], candidates[9]]
    for sid, scroll, mesh, _, rev, r, c in rev_picks:
        panels.append(fb.PanelSpec(f"{sid}__reversed", "control_reversed", rev, r, c, scroll=scroll, mesh=mesh))
    panels.append(
        fb.PanelSpec(
            "PHerc0846B_r2560_c2048__reversed", "control_reversed", p0846b_rev, 2560, 2048,
            scroll="PHerc0846B", mesh="awarded_surface", note="reversed control of awarded passage",
        )
    )

    # 3 tile-shuffled negative controls (preserving exact density/histogram of top forward candidates)
    for idx, (sid, scroll, mesh, fwd, _, r, c) in enumerate([candidates[0], candidates[3], candidates[6]]):
        panels.append(
            fb.PanelSpec(
                f"{sid}__shuffled128", "control_shuffled", fwd, r, c,
                scroll=scroll, mesh=mesh, shuffle_block_px=128, shuffle_seed=20261127 + idx,
            )
        )

    # 4 known-answer PHerc0846B positive anchors covering the 5 awarded letter groups
    for sid, r, c, note in [
        ("PHerc0846B_pos_yellow_green", 512, 2048, "covers yellow + green awarded groups"),
        ("PHerc0846B_pos_magenta_orange", 2048, 2048, "covers magenta + orange awarded groups"),
        ("PHerc0846B_pos_orange_blue", 2560, 2048, "covers magenta/orange/blue awarded passage (rank 3)"),
        ("PHerc0846B_pos_yellow_top", 0, 2560, "covers yellow/green top-ranked claim window (rank 2)"),
    ]:
        panels.append(
            fb.PanelSpec(
                sid, "positive_anchor", p0846b_fwd, r, c,
                scroll="PHerc0846B", mesh="awarded_surface", note=note,
            )
        )
    return panels


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_bq = sub.add_parser("build-queued", help="Build fast blind triage pack for the 12 queued Gate-2 windows.")
    p_bq.add_argument("--pack-id", default="fast_triage_20261127")
    p_bq.add_argument("--readers-root", type=Path, default=Path("C:/vesuvius_readers"))
    p_bq.add_argument("--data-root", type=Path, default=None)
    p_bq.add_argument("--scale", type=float, default=0.5)
    p_bq.add_argument("--seed", type=int, default=None)

    p_sc = sub.add_parser("score", help="Score completed reader verdict JSON files against key.json.")
    p_sc.add_argument("--key", type=Path, required=True)
    p_sc.add_argument("verdicts", type=Path, nargs="+")
    p_sc.add_argument("--out", type=Path, default=None)

    args = parser.parse_args(argv)
    if args.cmd == "build-queued":
        cfg = storage.load_storage_config()
        disk = storage.check_disk_guards(cfg)
        if not disk["ok"]:
            raise SystemExit(f"Disk guard tripped: {disk}")
        data_root = args.data_root or cfg.data_root
        panels = _queued_default_panels(data_root)
        missing = [str(p.map_path) for p in panels if not p.map_path.is_file()]
        if missing:
            raise SystemExit(f"Missing map files: {missing[:5]}")
        report = fb.build_fast_blind_pack(
            args.pack_id,
            panels,
            readers_root=args.readers_root,
            key_dir=data_root / "outputs" / args.pack_id,
            scale=args.scale,
            seed=args.seed,
        )
        print(json.dumps(report, indent=2))
        return 0

    if args.cmd == "score":
        report = fb.score_fast_blind_pack(args.key, args.verdicts)
        text = json.dumps(report, indent=2)
        print(text)
        if args.out is not None:
            args.out.write_text(text, encoding="utf-8")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
