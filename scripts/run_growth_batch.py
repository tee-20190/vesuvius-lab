"""Workstation CLI for planning, packing, and summarizing Track B grow-and-read batches."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from vesuvius_lab import storage
from vesuvius_lab import surface_growth as sg

REPO_ROOT = Path(__file__).resolve().parents[1]


def _default_cache_root() -> Path:
    return storage.load_storage_config().data_root / "cache" / "growth2-inputs"


def _cmd_plan_scrolls(args: argparse.Namespace) -> int:
    cache_root = args.cache_root or _default_cache_root()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    outlines, all_seeds, all_attempts = {}, {}, []
    for idx, scroll in enumerate(args.scrolls):
        offset_deg = (180.0 * idx) % 360.0
        res = sg.pick_scroll_seeds(
            scroll,
            cache_root=cache_root,
            offset_deg=offset_deg,
            z_fractions=tuple(args.z_fractions),
            radial_fractions=tuple(args.radial_fractions),
        )
        outlines[scroll] = res["outline"]
        all_seeds.update(res["seeds"])
        all_attempts.extend(res["attempts"])
        ok = sum(1 for v in res["seeds"].values() if v is not None)
        print(f"[plan-scrolls] {scroll}: {ok}/{len(res['seeds'])} valid seeds (axis={res['outline']['axis_source']})")

    seeds_path = out_dir / "seeds.json"
    seeds_path.write_text(
        json.dumps({"study": args.study_id, "outlines": outlines, "seeds": all_seeds, "attempts": all_attempts}, indent=1),
        encoding="utf-8",
    )
    protocol = sg.build_growth_protocol(
        args.study_id, all_seeds, generations=args.generations, rng_seed=args.rng_seed
    )
    proto_path = out_dir / "protocol.json"
    proto_path.write_text(json.dumps(protocol, indent=1), encoding="utf-8")
    print(f"Wrote {seeds_path} and {proto_path} ({len(protocol['seeds']['xyz'])} seeds)")
    return 0


def _cmd_plan_lead_expansion(args: argparse.Namespace) -> int:
    cache_root = args.cache_root or _default_cache_root()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    res = sg.pick_lead_expansion_seeds(
        args.patch_dir,
        args.scroll,
        cache_root=cache_root,
        extended_generations=args.extended_generations,
        edge_generations=args.edge_generations,
    )
    (out_dir / "seeds.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    protocol = sg.build_growth_protocol(
        args.study_id,
        res["seeds"],
        generations=args.edge_generations,
        generations_by_seed=res["generations_by_seed"],
        standing=f"Exploratory lead expansion around {args.patch_dir.name} on {args.scroll}.",
    )
    proto_path = out_dir / "protocol.json"
    proto_path.write_text(json.dumps(protocol, indent=1), encoding="utf-8")
    print(f"Wrote {proto_path} ({len(protocol['seeds']['xyz'])} seeds; gens={res['generations_by_seed']})")
    return 0


def _cmd_pack_pipeline(args: argparse.Namespace) -> int:
    batch_dir = args.batch_dir.resolve()
    protocol = json.loads((batch_dir / "protocol.json").read_text(encoding="utf-8"))
    patch_root = args.patch_root or (batch_dir / "colab_out" / "patches")
    cache_root = args.cache_root or _default_cache_root()
    scroll_of = protocol["seeds"]["scroll"]
    axis_files = {sc: cache_root / f"{sc}-umbilicus.json" for sc in protocol["scrolls"]}
    shifts = list(range(-args.max_shift, args.max_shift + 1))

    if args.prior_dir:
        new_map = {p.name: p for p in patch_root.iterdir() if p.is_dir() and (p / "x.tif").is_file()}
        prior_map: dict[str, Path] = {}
        for pd in args.prior_dir:
            for p in Path(pd).iterdir():
                if p.is_dir() and (p / "x.tif").is_file():
                    prior_map[f"{pd.name}/{p.name}"] = p
        overlap = sg.compute_patch_overlaps(new_map, prior_map)
        (batch_dir / "overlap.json").write_text(json.dumps(overlap, indent=1), encoding="utf-8")
        print(f"Overlap check complete -> {batch_dir / 'overlap.json'}")

    info = sg.build_pipeline_job_tarball(
        batch_dir / "pipeline_job_staging",
        patch_root,
        scroll_of,
        axis_files,
        REPO_ROOT,
        shifts=shifts,
        min_gate1_diff=args.min_gate1_diff,
        min_gate1_ratio=args.min_gate1_ratio,
        tarball_path=batch_dir / "jobp.tar.gz",
    )
    print(json.dumps(info, indent=2))
    return 0


def _cmd_summarize(args: argparse.Namespace) -> int:
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    scroll_of = protocol["seeds"]["scroll"]
    res = sg.summarize_pipeline_output(args.out_dir, args.patch_root, scroll_of)
    print((args.out_dir / "summary_table.md").read_text(encoding="utf-8"))
    print((args.out_dir / "gates_table.md").read_text(encoding="utf-8"))
    print(
        f"Summary: {len(res['summary']['patches'])} patches | "
        f"Gate 1 pass: {res['gates']['gate1_pass']}/{res['gates']['windows']} | "
        f"Gate 2 pass: {res['gates']['gate2_pass']}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ps = sub.add_parser("plan-scrolls", help="Pick validated seeds and write protocol.json for eligible scrolls.")
    p_ps.add_argument("study_id")
    p_ps.add_argument("scrolls", nargs="+")
    p_ps.add_argument("--out-dir", type=Path, required=True)
    p_ps.add_argument("--cache-root", type=Path, default=None)
    p_ps.add_argument("--generations", type=int, default=75)
    p_ps.add_argument("--rng-seed", type=int, default=1)
    p_ps.add_argument("--z-fractions", type=float, nargs="+", default=[1.0 / 3.0, 2.0 / 3.0])
    p_ps.add_argument("--radial-fractions", type=float, nargs="+", default=[0.35, 0.70])
    p_ps.set_defaults(func=_cmd_plan_scrolls)

    p_le = sub.add_parser("plan-lead-expansion", help="Generate 4 edge seeds + 150-gen center seed around a lead patch.")
    p_le.add_argument("study_id")
    p_le.add_argument("scroll")
    p_le.add_argument("patch_dir", type=Path)
    p_le.add_argument("--out-dir", type=Path, required=True)
    p_le.add_argument("--cache-root", type=Path, default=None)
    p_le.add_argument("--extended-generations", type=int, default=150)
    p_le.add_argument("--edge-generations", type=int, default=75)
    p_le.set_defaults(func=_cmd_plan_lead_expansion)

    p_pp = sub.add_parser("pack-pipeline", help="Run optional 3D overlap check and pack self-contained jobp.tar.gz.")
    p_pp.add_argument("batch_dir", type=Path)
    p_pp.add_argument("--patch-root", type=Path, default=None)
    p_pp.add_argument("--cache-root", type=Path, default=None)
    p_pp.add_argument("--max-shift", type=int, default=4, help="Gate 1 sweep half-width (default 4 -> -4..+4; use 8 for lead expansion).")
    p_pp.add_argument("--min-gate1-diff", type=float, default=0.0, help="Skip Gate-1 sweep on windows with fwd-rev diff below this (e.g. 0.01 for fast screening).")
    p_pp.add_argument("--min-gate1-ratio", type=float, default=0.0, help="Skip Gate-1 sweep on windows with fwd/rev ratio below this (e.g. 1.5 for fast screening).")
    p_pp.add_argument("--prior-dir", type=Path, action="append", default=[])
    p_pp.set_defaults(func=_cmd_pack_pipeline)

    p_sum = sub.add_parser("summarize", help="Generate summary.json, summary_table.md, gates_summary.json, and gates_table.md.")
    p_sum.add_argument("out_dir", type=Path)
    p_sum.add_argument("patch_root", type=Path)
    p_sum.add_argument("protocol", type=Path)
    p_sum.set_defaults(func=_cmd_summarize)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
