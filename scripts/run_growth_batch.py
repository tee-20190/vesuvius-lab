"""Workstation CLI for planning, packing, and summarizing Track B grow-and-read batches."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from vesuvius_lab import ct_quality as cq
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

    center_window_rc = None
    if args.center_window_row is not None or args.center_window_col is not None:
        if args.center_window_row is None or args.center_window_col is None:
            raise ValueError("Both --center-window-row and --center-window-col must be specified together.")
        center_window_rc = (int(args.center_window_row), int(args.center_window_col))

    res = sg.pick_lead_expansion_seeds(
        args.patch_dir,
        args.scroll,
        cache_root=cache_root,
        edge_inset_nodes=args.edge_inset_nodes,
        extended_generations=args.extended_generations,
        edge_generations=args.edge_generations,
        center_window_rc=center_window_rc,
        edge_mode=args.edge_mode,
    )
    (out_dir / "seeds.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    valid_seed_count = sum(1 for v in res["seeds"].values() if v and "xyz" in v)
    use_anti_drift = not args.legacy_params
    win_tag = f" around r{center_window_rc[0]}_c{center_window_rc[1]}" if center_window_rc else ""
    protocol = sg.build_growth_protocol(
        args.study_id,
        res["seeds"],
        generations=args.edge_generations,
        generations_by_seed=res["generations_by_seed"],
        rng_seed=args.rng_seed,
        standing=(
            f"Exploratory anti-drift outward lead expansion around {args.patch_dir.name}{win_tag} "
            f"on {args.scroll} (4 {args.edge_mode} edges @ {args.edge_generations} gen + continuous "
            f"center @ {args.extended_generations} gen, ~{res['expected_center_area_cm2']:.1f} cm^2)."
            if use_anti_drift
            else f"Exploratory lead expansion around {args.patch_dir.name} on {args.scroll}."
        ),
        use_drift_resistant_params=use_anti_drift,
        seed_params=res["seed_params"] if use_anti_drift else None,
        max_parallel=min(args.max_parallel, max(1, valid_seed_count)),
    )
    proto_path = out_dir / "protocol.json"
    proto_path.write_text(json.dumps(protocol, indent=1), encoding="utf-8")
    print(
        f"Wrote {proto_path} ({len(protocol['seeds']['xyz'])} seeds; "
        f"anti_drift={use_anti_drift}; gens={res['generations_by_seed']})"
    )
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


def _cmd_rank_scrolls(args: argparse.Namespace) -> int:
    data_root = storage.load_storage_config().data_root
    cache_root = args.cache_root or _default_cache_root()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    scrolls = list(args.scrolls) if args.scrolls else sorted(sg.ELIGIBLE_VOLUME_SPECS)
    print(f"[rank-scrolls] Scanning {len(scrolls)} eligible scrolls + PHerc0846B anchor (workers={args.workers})...", flush=True)
    anchor_scan = cq.scan_scroll_ct_quality(
        cq.AWARDED_ANCHOR_SPEC.scroll,
        cache_root=cache_root,
        include_m7=True,
        max_workers=args.workers,
        allow_calibration_anchor=True,
    )
    print(
        f"  [anchor] PHerc0846B: ct_laminar={anchor_scan['summary']['mean_ct_laminar_score']:.1f} "
        f"seed_q={anchor_scan['summary']['mean_seed_quality_score']:.1f} "
        f"clean={100*anchor_scan['summary']['clean_seed_slab_share']:.0f}%",
        flush=True,
    )

    scans: list[dict] = []
    for sc in scrolls:
        res = cq.scan_scroll_ct_quality(sc, cache_root=cache_root, include_m7=True, max_workers=args.workers)
        scans.append(res)
        s = res["summary"]
        print(
            f"  {sc:<12} ({res['pixel_um']:.3f} um): rank={s['composite_rank_score']:5.1f} "
            f"seed_q={s['mean_seed_quality_score']:5.1f}/{s['p75_seed_quality_score']:5.1f} "
            f"ct={s['mean_ct_laminar_score']:5.1f} crush={s['mean_crush_level']:4.1f} "
            f"clean={100*s['clean_seed_slab_share']:3.0f}% est_cm2={s['est_clean_sheet_cm2']:6.0f}",
            flush=True,
        )

    scans.sort(key=lambda r: -float(r["summary"]["composite_rank_score"]))
    selected_top = cq.select_top_scrolls_dual_scale(
        scans, total_top=args.top_n, min_per_voxel_size=args.min_per_scale
    )

    prior_records = cq.collect_existing_patch_metrics(data_root)
    calibration = cq.calibrate_scorer_against_patches(
        prior_records, cache_root=cache_root, max_workers=args.workers
    )
    report = {
        "study": args.study_id,
        "anchor_scan": anchor_scan,
        "ranked_scrolls": scans,
        "selected_top_scrolls": selected_top,
        "calibration": calibration,
    }
    json_path = out_dir / "scroll_laminar_ranking.json"
    md_path = out_dir / "scroll_laminar_ranking.md"
    json_path.write_text(json.dumps(report, indent=1), encoding="utf-8")
    md_path.write_text(cq.format_ranking_markdown(report), encoding="utf-8")
    print(f"Wrote {json_path} and {md_path}")
    print("Top selected:", [f"{r['scroll']} ({r['pixel_um']} um)" for r in selected_top])
    return 0


def _cmd_plan_ct_guided(args: argparse.Namespace) -> int:
    data_root = storage.load_storage_config().data_root
    cache_root = args.cache_root or _default_cache_root()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    priority_z_range = None
    if args.priority_z_min is not None or args.priority_z_max is not None:
        if args.priority_z_min is None or args.priority_z_max is None:
            raise ValueError("Both --priority-z-min and --priority-z-max must be specified together.")
        priority_z_range = (float(args.priority_z_min), float(args.priority_z_max))

    extra_kw: dict = {}
    if args.z_fractions:
        extra_kw["z_fractions"] = tuple(float(v) for v in args.z_fractions)
    if args.radial_fractions:
        extra_kw["radial_fractions"] = tuple(float(v) for v in args.radial_fractions)
    if args.bearings_per_ring:
        extra_kw["bearings_per_ring"] = tuple(int(v) for v in args.bearings_per_ring)

    manifest: list[dict] = []
    for scroll in args.scrolls:
        prior_map = sg.discover_prior_patches(data_root, scroll=scroll)
        res = sg.pick_ct_guided_seeds(
            scroll,
            cache_root=cache_root,
            prior_patches=prior_map,
            planned_protocols=args.exclude_protocol,
            target_area_cm2=args.target_area_cm2,
            generations=args.generations,
            max_seeds=args.max_seeds,
            min_seed_quality=args.min_seed_quality,
            fallback_min_seed_quality=args.fallback_min_seed_quality,
            max_abs_nz=args.max_abs_nz,
            min_m7_plan=args.min_m7_plan,
            prior_clearance_voxels=args.prior_clearance_voxels,
            min_seed_euclidean_voxels=args.min_seed_euclidean_voxels,
            min_normal_wrap_voxels=args.min_normal_wrap_voxels,
            min_tangential_voxels=args.min_tangential_voxels,
            priority_z_range=priority_z_range,
            priority_z_bonus=args.priority_z_bonus,
            seed_prefix=args.seed_prefix,
            max_workers=args.workers,
            **extra_kw,
        )
        sc_dir = out_dir if (args.flat_out and len(args.scrolls) == 1) else (out_dir / scroll)
        sc_dir.mkdir(parents=True, exist_ok=True)
        (sc_dir / "seeds.json").write_text(json.dumps(res, indent=1), encoding="utf-8")

        master_proto = sg.build_growth_protocol(
            f"{args.study_id}-{scroll.lower()}",
            res["seeds"],
            generations=args.generations,
            rng_seed=args.rng_seed,
            standing=(
                f"Exploratory CT-guided high-density clean-sheet growth on {scroll} "
                f"(target {args.target_area_cm2:.0f} cm^2; 3D KD-tree deduplicated against "
                f"{res['prior_patches_checked']} prior patches + "
                f"{res['planned_seeds_excluded']} planned seeds; drift-resistant VC3D params)."
            ),
            use_drift_resistant_params=not args.legacy_params,
            seed_params=res["seed_params"],
            max_parallel=args.max_parallel,
        )
        master_path = sc_dir / "protocol.json"
        master_path.write_text(json.dumps(master_proto, indent=1), encoding="utf-8")

        chunk_paths: list[str] = []
        if args.chunk_size > 0 and len(res["seeds"]) > args.chunk_size:
            chunks_dir = sc_dir / "waves"
            chunks_dir.mkdir(parents=True, exist_ok=True)
            for old_wp in chunks_dir.glob("wave*_protocol.json"):
                old_wp.unlink()
            waves = sg.partition_balanced_waves(list(res["seeds"].items()), args.chunk_size)
            for wave_idx, wave_items in enumerate(waves):
                wave_num = wave_idx + 1
                sub_seeds = dict(wave_items)
                sub_params = {k: res["seed_params"][k] for k in sub_seeds if k in res["seed_params"]}
                sub_proto = sg.build_growth_protocol(
                    f"{args.study_id}-{scroll.lower()}-wave{wave_num}",
                    sub_seeds,
                    generations=args.generations,
                    rng_seed=args.rng_seed,
                    standing=master_proto["standing"],
                    use_drift_resistant_params=not args.legacy_params,
                    seed_params=sub_params,
                    max_parallel=min(args.max_parallel, len(sub_seeds)),
                )
                wp = chunks_dir / f"wave{wave_num}_protocol.json"
                wp.write_text(json.dumps(sub_proto, indent=1), encoding="utf-8")
                chunk_paths.append(str(wp))

        entry = {
            "scroll": scroll,
            "volume_id": res["volume_id"],
            "pixel_um": res["pixel_um"],
            "seeds": len(res["seeds"]),
            "expected_area_cm2": res["expected_total_area_cm2"],
            "prior_patches_checked": res["prior_patches_checked"],
            "rejected_prior_overlap": res["rejected_prior_overlap"],
            "planned_seeds_excluded": res["planned_seeds_excluded"],
            "rejected_planned_overlap": res["rejected_planned_overlap"],
            "master_protocol": str(master_path),
            "wave_protocols": chunk_paths,
        }
        manifest.append(entry)
        print(
            f"[plan-ct-guided] {scroll}: {len(res['seeds'])} seeds -> ~{res['expected_total_area_cm2']:.1f} cm^2 "
            f"(prior dedup: {res['prior_patches_checked']} patches / {res['rejected_prior_overlap']} rej; "
            f"planned dedup: {res['planned_seeds_excluded']} seeds / {res['rejected_planned_overlap']} rej) -> {master_path}",
            flush=True,
        )

    (out_dir / "plans_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return 0


def _cmd_qc_patches(args: argparse.Namespace) -> int:
    rows: dict[str, dict] = {}
    passed = 0
    for pdir in sorted(p for p in args.patch_root.iterdir() if p.is_dir() and (p / "x.tif").is_file()):
        scroll = next((sc for sc in sg.ELIGIBLE_VOLUME_SPECS if pdir.name.startswith(sc)), args.scroll)
        vox = sg.ELIGIBLE_VOLUME_SPECS[scroll].pixel_um if scroll in sg.ELIGIBLE_VOLUME_SPECS else args.pixel_um
        qc = sg.assess_patch_geometry(pdir, pixel_um=vox)
        rows[pdir.name] = {"scroll": scroll, "pixel_um": vox, **qc}
        passed += int(qc["qc_pass"])
        status = "PASS" if qc["qc_pass"] else f"FAIL ({', '.join(qc['qc_reasons'])})"
        print(
            f"  {pdir.name:<34} area={qc['area_cm2']:5.2f} ar={qc['area_ratio']:.3f} "
            f"stp90={qc['step_p90']:5.2f} bend={qc['bend_deg_med']:4.1f}/{qc['bend_deg_p90']:4.1f} -> {status}"
        )
    print(f"Geometric QC: {passed}/{len(rows)} patches passed")
    if args.out is not None:
        args.out.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return 0


def _default_upgraded_protocol_path(src: Path, suffix: str) -> Path:
    stem = src.stem
    if stem.endswith("_protocol"):
        base = stem.removesuffix("_protocol")
        return src.with_name(f"{base}_{suffix}_protocol{src.suffix}")
    return src.with_name(f"{stem}_{suffix}{src.suffix}")


def _cmd_upgrade_protocol(args: argparse.Namespace) -> int:
    if args.out is not None and len(args.protocols) != 1:
        raise ValueError("--out can only be used with a single input protocol.")
    if args.in_place and args.out is not None:
        raise ValueError("Cannot combine --in-place with --out.")

    for src in args.protocols:
        proto = json.loads(src.read_text(encoding="utf-8"))
        upgraded = sg.upgrade_growth_protocol(
            proto,
            weight_preset=args.preset,
            grid_cache_bytes=args.grid_cache_bytes,
            openblas_num_threads=args.openblas_num_threads,
            study_suffix=None if args.in_place else f"-{args.suffix}",
        )
        dst = src if args.in_place else (args.out or _default_upgraded_protocol_path(src, args.suffix))
        dst.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(upgraded, indent=1)
        dst.write_text(payload, encoding="utf-8")
        lf_sha = hashlib.sha256(dst.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        gp = upgraded["grower"]["params"]
        print(
            f"[upgrade-protocol] {src} -> {dst} ({len(upgraded['seeds']['xyz'])} seeds; "
            f"preset={args.preset}; straight={gp['straight_weight']} snap={gp['snap_weight']} "
            f"sdir={gp['sdir_weight']}; lf_sha256={lf_sha})"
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

    p_le = sub.add_parser(
        "plan-lead-expansion",
        help="Generate 4 anti-drift cardinal edge seeds + 150-200 gen center seed around a lead patch.",
    )
    p_le.add_argument("study_id")
    p_le.add_argument("scroll")
    p_le.add_argument("patch_dir", type=Path)
    p_le.add_argument("--out-dir", type=Path, required=True)
    p_le.add_argument("--cache-root", type=Path, default=None)
    p_le.add_argument("--extended-generations", type=int, default=175)
    p_le.add_argument("--edge-generations", type=int, default=75)
    p_le.add_argument("--edge-inset-nodes", type=int, default=8)
    p_le.add_argument("--edge-mode", choices=("cardinal", "north_fan"), default="cardinal")
    p_le.add_argument("--center-window-row", type=int, default=None)
    p_le.add_argument("--center-window-col", type=int, default=None)
    p_le.add_argument("--max-parallel", type=int, default=5)
    p_le.add_argument("--rng-seed", type=int, default=1)
    p_le.add_argument("--legacy-params", action="store_true", help="Disable anti-drift weights & per-seed bboxes.")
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

    p_rs = sub.add_parser("rank-scrolls", help="Scan CT laminar-sheet quality across all 17 eligible scrolls + calibrate against PHerc0846B & prior patches.")
    p_rs.add_argument("--study-id", default="ct-scout-laminar-ranking")
    p_rs.add_argument("--out-dir", type=Path, required=True)
    p_rs.add_argument("--cache-root", type=Path, default=None)
    p_rs.add_argument("--scrolls", nargs="*", default=None, help="Optional subset of eligible scrolls (default: all 17).")
    p_rs.add_argument("--top-n", type=int, default=4)
    p_rs.add_argument("--min-per-scale", type=int, default=1)
    p_rs.add_argument("--workers", type=int, default=8)
    p_rs.set_defaults(func=_cmd_rank_scrolls)

    p_cg = sub.add_parser("plan-ct-guided", help="Generate CT-guided high-density clean-sheet protocol.json plans (100-500+ cm^2/scroll).")
    p_cg.add_argument("study_id")
    p_cg.add_argument("scrolls", nargs="+")
    p_cg.add_argument("--out-dir", type=Path, required=True)
    p_cg.add_argument("--cache-root", type=Path, default=None)
    p_cg.add_argument("--target-area-cm2", type=float, default=200.0)
    p_cg.add_argument("--generations", type=int, default=75)
    p_cg.add_argument("--max-seeds", type=int, default=36)
    p_cg.add_argument("--min-seed-quality", type=float, default=78.0)
    p_cg.add_argument("--fallback-min-seed-quality", type=float, default=70.0)
    p_cg.add_argument("--max-abs-nz", type=float, default=0.42)
    p_cg.add_argument("--min-m7-plan", type=float, default=0.90)
    p_cg.add_argument("--prior-clearance-voxels", type=float, default=120.0)
    p_cg.add_argument("--min-seed-euclidean-voxels", type=float, default=220.0)
    p_cg.add_argument("--min-normal-wrap-voxels", type=float, default=120.0)
    p_cg.add_argument("--min-tangential-voxels", type=float, default=1600.0)
    p_cg.add_argument("--priority-z-min", type=float, default=None)
    p_cg.add_argument("--priority-z-max", type=float, default=None)
    p_cg.add_argument("--priority-z-bonus", type=float, default=15.0)
    p_cg.add_argument("--z-fractions", type=float, nargs="+", default=None)
    p_cg.add_argument("--radial-fractions", type=float, nargs="+", default=None)
    p_cg.add_argument("--bearings-per-ring", type=int, nargs="+", default=None)
    p_cg.add_argument("--seed-prefix", default="ct")
    p_cg.add_argument("--exclude-protocol", type=Path, action="append", default=[])
    p_cg.add_argument("--flat-out", action="store_true", help="Write single-scroll outputs directly into --out-dir.")
    p_cg.add_argument("--chunk-size", type=int, default=8, help="Also emit Colab-friendly N-seed wave sub-protocols (0 to disable).")
    p_cg.add_argument("--max-parallel", type=int, default=8)
    p_cg.add_argument("--rng-seed", type=int, default=1)
    p_cg.add_argument("--workers", type=int, default=8)
    p_cg.add_argument("--legacy-params", action="store_true", help="Use upstream default VC3D weights instead of drift-resistant weights.")
    p_cg.set_defaults(func=_cmd_plan_ct_guided)

    p_qc = sub.add_parser("qc-patches", help="Zero-GPU geometric drift/buckling QC on grown tifxyz patches before GPU reading.")
    p_qc.add_argument("patch_root", type=Path)
    p_qc.add_argument("--scroll", default=None)
    p_qc.add_argument("--pixel-um", type=float, default=9.362)
    p_qc.add_argument("--out", type=Path, default=None)
    p_qc.set_defaults(func=_cmd_qc_patches)

    p_up = sub.add_parser(
        "upgrade-protocol",
        help="Upgrade existing protocol.json file(s) to pinned VC3D cc0c530 AppImage, recalibrated loss weights, and 8 GiB grid cache env.",
    )
    p_up.add_argument("protocols", type=Path, nargs="+")
    p_up.add_argument("--preset", choices=sorted(sg.VC3D_WEIGHT_PRESETS), default="balanced")
    p_up.add_argument("--suffix", default="cc0c530", help="Output filename/study tag when not using --in-place or --out.")
    p_up.add_argument("--out", type=Path, default=None)
    p_up.add_argument("--in-place", action="store_true")
    p_up.add_argument("--grid-cache-bytes", type=int, default=sg.VC3D_GRID_CACHE_BYTES)
    p_up.add_argument("--openblas-num-threads", type=int, default=sg.VC3D_OPENBLAS_NUM_THREADS)
    p_up.set_defaults(func=_cmd_upgrade_protocol)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
