"""Command-line interface for vesuvius-lab."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict

from .catalog import fetch_live_metadata, load_or_fetch_catalog, parse_catalog, save_catalog
from .storage import check_disk_guards, ensure_data_dirs, load_storage_config
from .stream import render_scroll_preview


def _cmd_doctor(_args: argparse.Namespace) -> int:
    cfg = load_storage_config()
    status = check_disk_guards(cfg)
    dirs = ensure_data_dirs(cfg, enforce_guards=False)
    report = {
        "disk_guards": status,
        "data_dirs": {k: str(v) for k, v in dirs.items()},
        "metadata_url": cfg.metadata_url,
    }
    print(json.dumps(report, indent=2))
    return 0 if status["ok"] else 2


def _cmd_catalog(args: argparse.Namespace) -> int:
    cfg = load_storage_config()
    if args.save or args.refresh:
        raw = fetch_live_metadata(cfg)
        summaries = parse_catalog(raw)
        saved_path = save_catalog(cfg, summaries, raw_metadata=raw)
        print(f"Saved live catalog ({len(summaries)} samples) -> {saved_path}\n")
    else:
        summaries = load_or_fetch_catalog(cfg, refresh=False)

    filtered = summaries
    if args.first_letters_only:
        filtered = [s for s in filtered if s.first_letters_candidate]
    if args.aws_only:
        filtered = [s for s in filtered if s.has_aws_open_data]

    header = f"{'Sample ID':<16} {'Type':<10} {'Vols':>4} {'Segs':>4} {'Min um':>8} {'AWS':>4} {'SurfPred':>8} {'FirstLet':>8}"
    print(header)
    print("-" * len(header))
    for s in filtered:
        um_str = f"{s.primary_pixel_size_um:.3f}" if s.primary_pixel_size_um is not None else "n/a"
        print(
            f"{s.sample_id:<16} {s.sample_type:<10} {s.num_volumes:>4} {s.num_segments:>4} "
            f"{um_str:>8} {('YES' if s.has_aws_open_data else 'no'):>4} "
            f"{('YES' if s.has_surface_prediction else 'no'):>8} "
            f"{('TARGET' if s.first_letters_candidate else '-'):>8}"
        )
    print(f"\nShowing {len(filtered)} of {len(summaries)} total samples.")
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    cfg = load_storage_config()
    summaries = load_or_fetch_catalog(cfg, refresh=args.refresh)
    match = next((s for s in summaries if s.sample_id.lower() == args.sample_id.lower()), None)
    if match is None:
        print(f"Sample {args.sample_id!r} not found in catalog.", file=sys.stderr)
        return 1
    print(json.dumps(asdict(match), indent=2))
    return 0


def _cmd_preview(args: argparse.Namespace) -> int:
    cfg = load_storage_config()
    summaries = load_or_fetch_catalog(cfg, refresh=args.refresh)
    match = next((s for s in summaries if s.sample_id.lower() == args.sample_id.lower()), None)
    if match is None:
        print(f"Sample {args.sample_id!r} not found in catalog.", file=sys.stderr)
        return 1
    res = render_scroll_preview(
        cfg,
        match,
        volume_id=args.volume_id,
        level=args.level,
        axis=args.axis,
        slice_index=args.slice_index,
    )
    print(json.dumps(asdict(res), indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vesuvius-lab",
        description="Cloud-first Vesuvius Challenge research workbench.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="Check D: storage routing and C: free-space guards.")
    p_doc.set_defaults(func=_cmd_doctor)

    p_cat = sub.add_parser("catalog", help="List Vesuvius Challenge scrolls from AWS Open Data.")
    p_cat.add_argument("--save", action="store_true", help="Fetch fresh live metadata and save to D:.")
    p_cat.add_argument("--refresh", action="store_true", help="Force live metadata refresh.")
    p_cat.add_argument("--first-letters-only", action="store_true", help="Filter to First Letters targets.")
    p_cat.add_argument("--aws-only", action="store_true", help="Filter to anonymous AWS Open Data scrolls.")
    p_cat.set_defaults(func=_cmd_catalog)

    p_ins = sub.add_parser("inspect", help="Show full volume & surface-prediction metadata for one scroll.")
    p_ins.add_argument("sample_id", help="Scroll ID, e.g. PHerc0125 or PHerc0211.")
    p_ins.add_argument("--refresh", action="store_true")
    p_ins.set_defaults(func=_cmd_inspect)

    p_prev = sub.add_parser("preview", help="Stream a single 2D OME-Zarr cross-section slice to D:.")
    p_prev.add_argument("sample_id", help="Scroll ID, e.g. PHerc0125.")
    p_prev.add_argument("--volume-id", default=None, help="Specific volume ID (optional).")
    p_prev.add_argument("--level", type=int, default=3, help="OME-Zarr pyramid level (default: 3).")
    p_prev.add_argument("--axis", choices=("z", "y", "x"), default="z", help="Slice axis (default: z).")
    p_prev.add_argument("--slice-index", type=int, default=None, help="Index along axis (default: middle).")
    p_prev.add_argument("--refresh", action="store_true")
    p_prev.set_defaults(func=_cmd_preview)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
