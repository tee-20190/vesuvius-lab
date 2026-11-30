"""Command-line interface for vesuvius-lab."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from .benchmark import (
    FreezeError,
    check_manifest_against_metadata,
    git_freeze_state,
    load_frozen_manifest,
    write_freeze,
)
from .catalog import fetch_live_metadata
from .prizes import (
    PRIZE_LISTS_SOURCE,
    PRIZE_LISTS_VERIFIED,
    load_or_fetch_catalog,
    parse_catalog,
    save_catalog,
    validate_prize_volume,
)
from .storage import check_disk_guards, ensure_data_dirs, load_storage_config
from .stream import render_scroll_preview


def _unreachable_data_root(data_root: Path) -> str | None:
    """Why the drive that holds the data root cannot be reached, or ``None`` when it can.

    The data root lives on an external disk that can be absent after a restart. The disk guard
    then has no disk to measure, and ``doctor`` should say so rather than end in a traceback.
    """
    anchor = data_root.anchor
    if anchor and not Path(anchor).exists():
        return f"the drive {anchor} that holds the data root {data_root} is not attached"
    return None


def _cmd_doctor(_args: argparse.Namespace) -> int:
    cfg = load_storage_config()
    try:
        status = check_disk_guards(cfg)
    except OSError as error:
        why = _unreachable_data_root(cfg.data_root) or f"the disk guards could not measure free space ({error})"
        report = {
            "disk_guards": {"ok": False, "data_root": str(cfg.data_root), "error": why},
            "data_dirs": {"root": str(cfg.data_root)},
            "dirs_created": False,
            "metadata_url": cfg.metadata_url,
        }
        print(json.dumps(report, indent=2, allow_nan=False))
        print(f"doctor: {why}. Reconnect or power on the data drive and run doctor again; nothing was created.", file=sys.stderr)
        return 2
    if status["ok"]:
        dirs = {k: str(v) for k, v in ensure_data_dirs(cfg, enforce_guards=True).items()}
    else:
        # Never create directories when disk safety guards fail (INVARIANTS.md rule 2).
        dirs = {"root": str(cfg.data_root)}
    report = {
        "disk_guards": status,
        "data_dirs": dirs,
        "dirs_created": bool(status["ok"]),
        "metadata_url": cfg.metadata_url,
    }
    print(json.dumps(report, indent=2, allow_nan=False))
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
    if args.grand_prize_only:
        filtered = [s for s in filtered if s.grand_prize_candidate]
    if args.aws_only:
        filtered = [s for s in filtered if s.has_aws_open_data]

    header = (
        f"{'Sample ID':<16} {'Type':<10} {'Vols':>4} {'Segs':>4} {'Min um':>8} {'AWS':>4} "
        f"{'SurfPred':>8} {'FirstLet':>8} {'GrandPrz':>8}"
    )
    print(header)
    print("-" * len(header))
    for s in filtered:
        um_str = f"{s.primary_pixel_size_um:.3f}" if s.primary_pixel_size_um is not None else "n/a"
        print(
            f"{s.sample_id:<16} {s.sample_type:<10} {s.num_volumes:>4} {s.num_segments:>4} "
            f"{um_str:>8} {('YES' if s.has_aws_open_data else 'no'):>4} "
            f"{('YES' if s.has_surface_prediction else 'no'):>8} "
            f"{('TARGET' if s.first_letters_candidate else '-'):>8} "
            f"{('TARGET' if s.grand_prize_candidate else '-'):>8}"
        )
    print(f"\nShowing {len(filtered)} of {len(summaries)} total samples.")
    print(
        f"Prize eligibility per {PRIZE_LISTS_SOURCE}, verified {PRIZE_LISTS_VERIFIED}. "
        "'Min um' may be a higher-resolution rescan that is NOT the prize volume: "
        "use `prize-check`."
    )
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
        prize_track=args.prize_track,
    )
    print(json.dumps(asdict(res), indent=2, allow_nan=False))
    return 0


def _cmd_prize_check(args: argparse.Namespace) -> int:
    try:
        validate_prize_volume(args.sample_id, args.volume_id, args.track)
    except ValueError as exc:
        print(f"NOT ELIGIBLE: {exc}", file=sys.stderr)
        return 2
    print(
        f"ELIGIBLE: {args.sample_id} volume {args.volume_id} for {args.track} "
        f"(per {PRIZE_LISTS_SOURCE}, verified {PRIZE_LISTS_VERIFIED})."
    )
    return 0


def _cmd_freeze_write(args: argparse.Namespace) -> int:
    status = check_disk_guards(load_storage_config())
    if not status["ok"]:
        print(
            f"FREEZE NOT WRITTEN: disk safety guard tripped "
            f"(C: free={status['c_drive_free_gb']} GB < {status['c_drive_min_gb']} GB or "
            f"data drive free={status['data_drive_free_gb']} GB < {status['data_drive_min_gb']} GB).",
            file=sys.stderr,
        )
        return 2
    try:
        out_path = write_freeze(args.benchmark_dir, force=args.force)
    except FreezeError as exc:
        print(f"FREEZE NOT WRITTEN: {exc}", file=sys.stderr)
        return 2
    print(f"Wrote {out_path}. Commit it before scoring any held-out segment.")
    return 0


def _cmd_freeze_verify(args: argparse.Namespace) -> int:
    try:
        manifest, freeze = load_frozen_manifest(args.benchmark_dir)
    except FreezeError as exc:
        print(f"FREEZE VERIFICATION FAILED: {exc}", file=sys.stderr)
        return 2
    git_state = git_freeze_state(args.benchmark_dir)
    pin_problems: list[str] = []
    if args.expected_digest and freeze["freeze_digest"] != args.expected_digest:
        pin_problems.append(
            f"freeze_digest {freeze['freeze_digest']} != expected {args.expected_digest}"
        )
    if args.expected_commit and git_state.get("head") != args.expected_commit:
        pin_problems.append(
            f"git HEAD {git_state.get('head')} != expected {args.expected_commit}"
        )
    git_ok = git_state["state"] == "committed" or args.allow_uncommitted
    report = {
        "benchmark_id": freeze["benchmark_id"],
        "freeze_digest": freeze["freeze_digest"],
        "files": freeze["files"],
        "sealed": freeze["sealed"],
        "git": git_state,
        "pin_problems": pin_problems,
        "verified": not pin_problems and git_ok,
    }
    exit_code = 0 if (not pin_problems and git_ok) else 2
    if args.check_catalog:
        raw_path = load_storage_config().data_root / "catalog" / "metadata_raw.json"
        if not raw_path.is_file():
            print(f"--check-catalog: {raw_path} not found (run `catalog --save`).", file=sys.stderr)
            return 2
        problems = check_manifest_against_metadata(
            manifest, json.loads(raw_path.read_text(encoding="utf-8"))
        )
        report["catalog_check"] = {"metadata": str(raw_path), "problems": problems}
        if problems:
            report["verified"] = False
            exit_code = 2
    print(json.dumps(report, indent=2, allow_nan=False))
    for msg in pin_problems:
        print(f"ERROR: {msg}", file=sys.stderr)
    if git_state["state"] != "committed":
        level = "WARNING" if args.allow_uncommitted else "ERROR"
        print(
            f"{level}: git seal state is {git_state['state']!r} "
            f"(benchmark_clean={git_state['benchmark_clean']}, repo_clean={git_state['repo_clean']}). "
            "Commit both the sealed files and scoring code before evaluating held-out data.",
            file=sys.stderr,
        )
    return exit_code


def _disk_guard_allows_writing(what: str) -> bool:
    """INVARIANTS.md rule 2: no command writes while a disk safety guard is tripped."""
    status = check_disk_guards(load_storage_config())
    if not status["ok"]:
        print(
            f"{what} NOT WRITTEN: disk safety guard tripped "
            f"(C: free={status['c_drive_free_gb']} GB, data drive free={status['data_drive_free_gb']} GB).",
            file=sys.stderr,
        )
    return bool(status["ok"])


def _cmd_stage1_freeze(args: argparse.Namespace) -> int:
    from . import stage1

    if not _disk_guard_allows_writing("FREEZE"):
        return 2
    try:
        out_path = stage1.write_freeze(args.stage_dir, force=args.force)
    except (stage1.Stage1Error, FreezeError) as exc:
        print(f"FREEZE NOT WRITTEN: {exc}", file=sys.stderr)
        return 2
    print(f"Wrote {out_path}. Commit it before any candidate output is produced.")
    return 0


def _cmd_stage1_verify(args: argparse.Namespace) -> int:
    from . import stage1

    try:
        manifest, freeze = stage1.load_sealed(args.stage_dir)
    except (stage1.Stage1Error, FreezeError) as exc:
        print(f"STAGE 1 SEAL VERIFICATION FAILED: {exc}", file=sys.stderr)
        return 2
    git_state = git_freeze_state(args.stage_dir)
    problems: list[str] = []
    if args.expected_digest and freeze["freeze_digest"] != args.expected_digest:
        problems.append(f"freeze_digest {freeze['freeze_digest']} != expected {args.expected_digest}")
    if args.expected_commit and git_state.get("head") != args.expected_commit:
        problems.append(f"git HEAD {git_state.get('head')} != expected {args.expected_commit}")
    git_ok = git_state["state"] == "committed" or args.allow_uncommitted
    report = {
        "stage_id": manifest["stage_id"],
        "freeze_digest": freeze["freeze_digest"],
        "sealed": freeze["sealed"],
        "git": git_state,
        "pin_problems": problems,
        "verified": not problems and git_ok,
    }
    print(json.dumps(report, indent=2, allow_nan=False))
    for message in problems:
        print(f"ERROR: {message}", file=sys.stderr)
    if git_state["state"] != "committed":
        print(
            f"{'WARNING' if args.allow_uncommitted else 'ERROR'}: git seal state is {git_state['state']!r}; "
            "commit the seal and the code before running the stage.",
            file=sys.stderr,
        )
    return 0 if report["verified"] else 2


def _report_verdict_error(exc: Exception) -> int:
    problems = getattr(exc, "problems", [str(exc)])
    print(f"VERDICT REJECTED ({len(problems)} problem(s)); the key stays sealed:", file=sys.stderr)
    for problem in problems:
        print(f"  - {problem}", file=sys.stderr)
    return 2


def _cmd_verdict_validate(args: argparse.Namespace) -> int:
    """Check a draft or final verdict. Read-only: it never writes, commits or opens the key."""
    from . import blind_review

    try:
        receipt = blind_review.validate_verdict(args.bundle, args.verdict)
    except blind_review.VerdictError as exc:
        return _report_verdict_error(exc)
    print(json.dumps(receipt, indent=2, allow_nan=False))
    print("Valid. Nothing was committed: lock a reader's FINAL file with verdict-commit.", file=sys.stderr)
    return 0


def _cmd_verdict_roster(args: argparse.Namespace) -> int:
    from . import blind_review, stage1

    try:
        if not _disk_guard_allows_writing("READER ROSTER"):
            return 2
        declared = blind_review.declare_roster(args.bundle, args.readers, custody=args.custody)
    except (ValueError, OSError, KeyError, stage1.Stage1Error) as exc:
        return _report_verdict_error(exc)
    print(json.dumps(declared, indent=2, allow_nan=False))
    return 0


def _cmd_verdict_commit(args: argparse.Namespace) -> int:
    from . import blind_review, stage1

    try:
        if not _disk_guard_allows_writing("READER COMMITMENT"):
            return 2
        receipt = blind_review.commit_verdict(args.bundle, args.verdict, custody=args.custody)
    except (ValueError, OSError, KeyError, stage1.Stage1Error) as exc:
        return _report_verdict_error(exc)
    print(json.dumps(receipt, indent=2, allow_nan=False))
    if args.receipt:
        try:
            with blind_review.FileLock(str(args.receipt) + ".lock"):
                blind_review.write_immutable(
                    args.receipt, json.dumps(receipt, indent=2, sort_keys=True).encode()
                )
        except (blind_review.VerdictError, OSError) as exc:
            print(f"Commitment receipt refused: {exc}", file=sys.stderr)
            return 2
    return 0


def _cmd_verdict_seal(args: argparse.Namespace) -> int:
    from . import blind_review, stage1

    try:
        if not _disk_guard_allows_writing("PRE-UNSEAL STATEMENT"):
            return 2
        sealed = blind_review.seal_votes(args.bundle, custody=args.custody)
    except (ValueError, OSError, KeyError, stage1.Stage1Error) as exc:
        return _report_verdict_error(exc)
    print(json.dumps(sealed, indent=2, allow_nan=False))
    print(
        "Votes sealed; the key is still closed. Before stage1-advance, record the "
        f"pre_unseal_statement_sha256 {sealed['pre_unseal_statement_sha256']} in the stage's declared "
        "anchor log and pass a reference to that record as --anchor.",
        file=sys.stderr,
    )
    return 0


def _cmd_anchor_verify(args: argparse.Namespace) -> int:
    from . import blind_review, stage1

    try:
        report = blind_review.verify_anchor(
            args.bundle, custody=args.custody, issuance_sha256=args.issuance_sha256,
            pre_unseal_sha256=args.pre_unseal_sha256,
        )
    except (ValueError, OSError, KeyError, TypeError, stage1.Stage1Error) as exc:
        print(f"ANCHOR VERIFICATION FAILED: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, allow_nan=False))
    print(
        "Offline checks passed. Not verifiable offline: see not_verifiable_offline; confirm in your own "
        "retained copy of the anchor log that these are the first records for this run id.",
        file=sys.stderr,
    )
    return 0


def _cmd_verdict_score(args: argparse.Namespace) -> int:
    from . import blind_review, stage1

    try:
        manifest, freeze = stage1.load_sealed(args.stage_dir)
        if manifest["manifest_format"] != 6:
            raise stage1.Stage1Error("unsealing requires the bound v6 review protocol")
        if not _disk_guard_allows_writing("ADVANCE DECISION"):
            return 2
        decision = blind_review.unseal_and_score(
            args.bundle, args.verdict, manifest, freeze, args.pixel_receipt,
            custody=args.custody, anchor=args.anchor,
        )
        stage1.verify_signature(decision, decision["decision_public_key"])
        out = Path(args.custody).resolve() / blind_review.LEDGER_NAME / blind_review.DECISION_NAME
        if args.out and args.out.resolve() != out:
            with blind_review.FileLock(str(args.out) + ".lock"):
                blind_review.write_immutable(args.out, blind_review.decision_bytes(decision))
        print(
            json.dumps(
                {
                    "advance": decision["advance"],
                    "passing_readers": decision["passing_readers"],
                    "decision": str(out),
                    "pre_unseal_statement_sha256": decision["pre_unseal_statement_sha256"],
                    "external_anchor": decision["external_anchor"],
                },
                indent=2,
            )
        )
        return 0 if decision["advance"] else 3
    except (
        blind_review.VerdictError,
        stage1.Stage1Error,
        FreezeError,
        OSError,
        ValueError,
        KeyError,
        TypeError,
        ArithmeticError,
    ) as exc:
        print(f"STAGE 1 DECISION REFUSED: {exc}", file=sys.stderr)
        return 2


def _cmd_render_review(args: argparse.Namespace) -> int:
    from . import review_viewer

    if not _disk_guard_allows_writing("REVIEW DASHBOARD"):
        return 2
    try:
        report = review_viewer.render_review_dashboard(
            args.run_dir,
            out_path=args.out,
            inline_images=bool(args.inline_images),
            title=args.title,
        )
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"RENDER REVIEW FAILED: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


def _cmd_retrieval_b1_roster(args: argparse.Namespace) -> int:
    from . import retrieval_eval

    if not _disk_guard_allows_writing("B1 ROSTER"):
        return 2
    try:
        out = retrieval_eval.declare_b1_roster(args.bundle, args.readers, ledger_dir=args.ledger)
    except (OSError, ValueError, KeyError) as exc:
        print(f"B1 ROSTER REFUSED: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(out, indent=2, allow_nan=False))
    return 0


def _cmd_retrieval_b1_commit(args: argparse.Namespace) -> int:
    from . import retrieval_eval

    if not _disk_guard_allows_writing("B1 COMMIT"):
        return 2
    try:
        out = retrieval_eval.commit_b1_response(args.bundle, args.response, ledger_dir=args.ledger)
    except (OSError, ValueError, KeyError) as exc:
        print(f"B1 COMMIT REFUSED: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(out, indent=2, allow_nan=False))
    return 0


def _cmd_retrieval_b1_seal(args: argparse.Namespace) -> int:
    from . import retrieval_eval

    if not _disk_guard_allows_writing("B1 BALLOT SEAL"):
        return 2
    try:
        out = retrieval_eval.seal_b1_ballot(args.bundle, ledger_dir=args.ledger)
    except (OSError, ValueError, KeyError) as exc:
        print(f"B1 SEAL REFUSED: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(out, indent=2, allow_nan=False))
    return 0


def _cmd_retrieval_b1_score(args: argparse.Namespace) -> int:
    from . import hunt_state, retrieval_eval

    if args.out is not None and not _disk_guard_allows_writing("B1 SCORE"):
        return 2
    try:
        out = retrieval_eval.finalize_retrieval_b1_verdict(
            args.bundle,
            key_path=args.key,
            commitment_path=args.commitment,
            ledger_dir=args.ledger,
            eval_spec_path=args.eval_spec,
            summary_path=args.summary,
        )
        if args.out is not None:
            hunt_state.atomic_write_json(args.out, out)
    except (OSError, ValueError, KeyError, FreezeError) as exc:
        print(f"B1 SCORE REFUSED: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(out, indent=2, allow_nan=False))
    verdict = out.get("final_spec_verdict")
    if isinstance(verdict, dict):
        return 0 if verdict.get("verdict_passed") else 3
    return 0 if out["b1_review"]["passed"] else 3


def _cmd_campaign_status(args: argparse.Namespace) -> int:
    from . import surface_growth as sg

    cfg = load_storage_config()
    report = sg.campaign_status(cfg.data_root)
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
        return 0
    header = (
        f"{'Scroll':<12} {'Status':<15} {'um':>5} {'Umb':>4} "
        f"{'Patches':>7} {'Area cm2':>9} {'Best 384x':>9} {'G1':>4} {'G2':>4}"
    )
    print(header)
    print("-" * len(header))
    for scroll, row in report["scrolls"].items():
        r_str = f"{row['best_whole_ratio_384']:.2f}" if row["best_whole_ratio_384"] is not None else "-"
        print(
            f"{scroll:<12} {row['status']:<15} {row['pixel_um']:>5.3f} "
            f"{('yes' if row['has_umbilicus'] else 'no'):>4} {row['patches_read']:>7} "
            f"{row['area_cm2_read']:>9.1f} {r_str:>9} {row['gate1_pass']:>4} {row['gate2_pass']:>4}"
        )
    print(
        f"\nTouched: {report['touched_scrolls']}/{report['eligible_scrolls']} eligible scrolls | "
        f"Gate-3 queue: {report['total_gate2_queued_windows']} windows | "
        f"Untouched ({len(report['untouched_scrolls'])}): {', '.join(report['untouched_scrolls'])}"
    )
    return 0


def _cmd_torch_env(args: argparse.Namespace) -> int:
    from . import villa_reader as vr

    cfg = load_storage_config()
    paths = vr.find_cached_cpu_torch_paths(cfg.data_root)
    if not paths:
        print(
            f"No cached CPU PyTorch found under {cfg.data_root / 'cache' / 'uv_cpu_audit' / 'archive-v0'}.",
            file=sys.stderr,
        )
        return 2
    py_path = vr.cached_cpu_torch_pythonpath(data_root=cfg.data_root, include_existing=False)
    if args.shell == "json":
        print(json.dumps({"pythonpath": py_path, "paths": [str(p) for p in paths]}, indent=2))
    elif args.shell == "bash":
        print(f'export PYTHONPATH="{py_path}:$PYTHONPATH"')
    else:
        print(f'$env:PYTHONPATH = "{py_path};$env:PYTHONPATH"')
    return 0


def _cmd_fast_blind_score(args: argparse.Namespace) -> int:
    from . import fast_blind as fb

    try:
        report = fb.score_fast_blind_pack(
            args.key,
            args.verdicts,
            max_adhesion_hn_ge2=args.max_adhesion_hn_ge2,
        )
    except (OSError, ValueError, KeyError) as exc:
        print(f"FAST BLIND SCORE FAILED: {exc}", file=sys.stderr)
        return 2
    text = json.dumps(report, indent=2, allow_nan=False)
    print(text)
    if args.out is not None:
        if not _disk_guard_allows_writing("FAST BLIND VERDICT"):
            return 2
        args.out.write_text(text, encoding="utf-8")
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
    p_cat.add_argument("--grand-prize-only", action="store_true", help="Filter to Grand Prize targets.")
    p_cat.add_argument("--aws-only", action="store_true", help="Filter to anonymous AWS Open Data scrolls.")
    p_cat.set_defaults(func=_cmd_catalog)

    p_ins = sub.add_parser("inspect", help="Show full volume & surface-prediction metadata for one scroll.")
    p_ins.add_argument("sample_id", help="Scroll ID, e.g. PHerc0125 or PHerc0211.")
    p_ins.add_argument("--refresh", action="store_true")
    p_ins.set_defaults(func=_cmd_inspect)

    p_prev = sub.add_parser("preview", help="Stream a single 2D OME-Zarr cross-section slice to D:.")
    p_prev.add_argument("sample_id", help="Scroll ID, e.g. PHerc0125.")
    p_prev.add_argument("--volume-id", default=None, help="Specific volume ID (optional).")
    p_prev.add_argument(
        "--prize-track",
        default=None,
        choices=("first_letters", "grand_prize"),
        help="Enforce prize volume & URI eligibility for this track before streaming.",
    )
    p_prev.add_argument("--level", type=int, default=3, help="OME-Zarr pyramid level (default: 3).")
    p_prev.add_argument("--axis", choices=("z", "y", "x"), default="z", help="Slice axis (default: z).")
    p_prev.add_argument("--slice-index", type=int, default=None, help="Index along axis (default: middle).")
    p_prev.add_argument("--refresh", action="store_true")
    p_prev.set_defaults(func=_cmd_preview)

    p_prize = sub.add_parser(
        "prize-check", help="Check that a scroll volume is the eligible one for a prize track."
    )
    p_prize.add_argument("sample_id", help="Scroll ID, e.g. PHerc1203.")
    p_prize.add_argument("volume_id", help="Volume ID, e.g. 20250820131727.")
    p_prize.add_argument("--track", required=True, choices=("first_letters", "grand_prize"))
    p_prize.set_defaults(func=_cmd_prize_check)

    p_fw = sub.add_parser("freeze-write", help="Seal a benchmark directory with FREEZE.json.")
    p_fw.add_argument("benchmark_dir", type=Path, help="e.g. configs/benchmarks/cross_scroll_v2")
    p_fw.add_argument("--force", action="store_true", help="Replace an existing FREEZE.json.")
    p_fw.set_defaults(func=_cmd_freeze_write)

    p_fv = sub.add_parser("freeze-verify", help="Strictly verify a benchmark against FREEZE.json.")
    p_fv.add_argument("benchmark_dir", type=Path, help="e.g. configs/benchmarks/cross_scroll_v2")
    p_fv.add_argument(
        "--check-catalog",
        action="store_true",
        help="Also check every manifest URI against the cached AWS catalog metadata.",
    )
    p_fv.add_argument(
        "--expected-digest",
        default=None,
        help="Fail unless FREEZE.json freeze_digest matches this 64-hex SHA-256.",
    )
    p_fv.add_argument(
        "--expected-commit",
        default=None,
        help="Fail unless git HEAD matches this 40-hex commit SHA.",
    )
    p_fv.add_argument(
        "--allow-uncommitted",
        action="store_true",
        help="Allow dirty/unknown git state (for pre-commit local hash inspection only).",
    )
    p_fv.set_defaults(func=_cmd_freeze_verify)

    p_sf = sub.add_parser("stage1-freeze", help="Seal a Stage 1 directory (manifest.json) with FREEZE.json.")
    p_sf.add_argument("stage_dir", type=Path, help="e.g. configs/stage1/herculex_pherc0139_w040_v3")
    p_sf.add_argument("--force", action="store_true", help="Replace an existing FREEZE.json.")
    p_sf.set_defaults(func=_cmd_stage1_freeze)

    p_sv = sub.add_parser("stage1-verify", help="Strictly verify a Stage 1 directory against FREEZE.json.")
    p_sv.add_argument("stage_dir", type=Path)
    p_sv.add_argument("--expected-digest", default=None, help="Fail unless freeze_digest matches this SHA-256.")
    p_sv.add_argument("--expected-commit", default=None, help="Fail unless git HEAD matches this commit.")
    p_sv.add_argument("--allow-uncommitted", action="store_true", help="Allow a dirty tree (inspection only).")
    p_sv.set_defaults(func=_cmd_stage1_verify)

    p_vv = sub.add_parser(
        "verdict-validate",
        help="Check a draft or final verdict 1-to-1 against a blinded bundle. Read-only: commits nothing.",
    )
    p_vv.add_argument("bundle", type=Path, help="<run_id>_blinded_review.zip")
    p_vv.add_argument("verdict", type=Path, help="the reader's verdict JSON")
    p_vv.set_defaults(func=_cmd_verdict_validate)

    p_vr = sub.add_parser(
        "verdict-roster",
        help="Declare, once, the named independent readers of a bundle. Only they can ever commit.",
    )
    custody_help = "the run's custody folder <custody-dir>/<run_id>_CUSTODY (the only signer and ledger)"
    p_vr.add_argument("bundle", type=Path, help="<run_id>_blinded_review.zip")
    p_vr.add_argument("readers", nargs="+", help="reader IDs exactly as the readers will write them")
    p_vr.add_argument("--custody", type=Path, required=True, help=custody_help)
    p_vr.set_defaults(func=_cmd_verdict_roster)

    p_vc = sub.add_parser(
        "verdict-commit",
        help="Lock a declared reader's FINAL verdict bytes, immutably, before the votes are sealed.",
    )
    p_vc.add_argument("bundle", type=Path, help="<run_id>_blinded_review.zip")
    p_vc.add_argument("verdict", type=Path, help="the reader's final verdict JSON")
    p_vc.add_argument("--custody", type=Path, required=True, help=custody_help)
    p_vc.add_argument("--receipt", type=Path, default=None, help="also write the commitment receipt here")
    p_vc.set_defaults(func=_cmd_verdict_commit)

    p_vl = sub.add_parser(
        "verdict-seal",
        help="Close the ballot and sign the pre-unseal statement to anchor externally. The key stays closed.",
    )
    p_vl.add_argument("bundle", type=Path, help="<run_id>_blinded_review.zip")
    p_vl.add_argument("--custody", type=Path, required=True, help=custody_help)
    p_vl.set_defaults(func=_cmd_verdict_seal)

    p_vs = sub.add_parser(
        "verdict-score",
        aliases=["stage1-advance"],
        help="Verify custody, pixel evidence and the sealed ballot, record the anchor, open the key, sign the decision.",
    )
    p_vs.add_argument("bundle", type=Path)
    p_vs.add_argument(
        "verdict",
        type=Path,
        nargs="+",
        help="one committed verdict per declared reader (verdict-roster, verdict-commit, verdict-seal)",
    )
    p_vs.add_argument("--custody", type=Path, required=True, help=custody_help)
    p_vs.add_argument("--pixel-receipt", type=Path, required=True, help="the signed run_receipt.json (metrics.json beside it)")
    p_vs.add_argument("--stage-dir", type=Path, required=True, help="the sealed Stage 1 directory")
    p_vs.add_argument(
        "--anchor", required=True,
        help="reference to the anchor-log record of the pre-unseal SHA-256 (recorded, not verified, in the decision)",
    )
    p_vs.add_argument("--out", type=Path, default=None, help="also write the signed decision here")
    p_vs.set_defaults(func=_cmd_verdict_score)

    p_av = sub.add_parser(
        "stage1-anchor-verify",
        help="Auditor: check a custody copy (no signer needed) against the first-recorded anchor digests. Read-only.",
    )
    p_av.add_argument("bundle", type=Path, help="<run_id>_blinded_review.zip")
    p_av.add_argument("--custody", type=Path, required=True, help="a copy of <run_id>_CUSTODY with its ledger/")
    p_av.add_argument("--issuance-sha256", required=True, help="the first CUSTODY.json digest recorded for the run")
    p_av.add_argument("--pre-unseal-sha256", required=True, help="the first pre-unseal digest recorded for the run")
    p_av.set_defaults(func=_cmd_anchor_verify)

    p_rr = sub.add_parser(
        "render-review",
        help="Generate a zero-dependency local HTML visual review dashboard for a Step 3A hunt or Step 3B deep-verify dir.",
    )
    p_rr.add_argument("run_dir", type=Path, help="Extracted Step 3A or Step 3B output directory containing summary.json")
    p_rr.add_argument("--out", type=Path, default=None, help="Output HTML path (default: <run_dir>/review.html)")
    p_rr.add_argument("--inline-images", action="store_true", help="Embed PNGs as base64 data URIs for a single portable HTML file")
    p_rr.add_argument("--title", default=None, help="Optional custom page title")
    p_rr.set_defaults(func=_cmd_render_review)

    p_b1r = sub.add_parser(
        "retrieval-b1-roster",
        help="Declare >=2 independent blind readers for a retrieval blinded_review.zip before committing responses.",
    )
    p_b1r.add_argument("bundle", type=Path, help="blinded_review.zip")
    p_b1r.add_argument("readers", nargs="+", help="Distinct reader IDs")
    p_b1r.add_argument("--ledger", type=Path, required=True, help="B1 ledger directory")
    p_b1r.set_defaults(func=_cmd_retrieval_b1_roster)

    p_b1c = sub.add_parser(
        "retrieval-b1-commit",
        help="Validate and immutably commit one declared reader's blind B1 response JSON before sealing.",
    )
    p_b1c.add_argument("bundle", type=Path, help="blinded_review.zip")
    p_b1c.add_argument("response", type=Path, help="Reader response JSON (schema retrieval_b1_response_v1)")
    p_b1c.add_argument("--ledger", type=Path, required=True, help="B1 ledger directory")
    p_b1c.set_defaults(func=_cmd_retrieval_b1_commit)

    p_b1s = sub.add_parser(
        "retrieval-b1-seal",
        help="Seal the B1 ballot once all declared readers have committed, before opening blind_key.json.",
    )
    p_b1s.add_argument("bundle", type=Path, help="blinded_review.zip")
    p_b1s.add_argument("--ledger", type=Path, required=True, help="B1 ledger directory")
    p_b1s.set_defaults(func=_cmd_retrieval_b1_seal)

    p_b1x = sub.add_parser(
        "retrieval-b1-score",
        help="Verify the sealed B1 ballot & commitment, open blind_key.json, and score the dual-reader verdict.",
    )
    p_b1x.add_argument("bundle", type=Path, help="blinded_review.zip")
    p_b1x.add_argument("--key", type=Path, required=True, help="Sealed blind_key.json")
    p_b1x.add_argument("--commitment", type=Path, required=True, help="blind_commitment.json")
    p_b1x.add_argument("--ledger", type=Path, required=True, help="B1 ledger directory")
    p_b1x.add_argument("--eval-spec", type=Path, required=True, help="Frozen evaluation spec JSON")
    p_b1x.add_argument("--summary", type=Path, default=None, help="Optional retrieval_summary.json to produce full final verdict")
    p_b1x.add_argument("--out", type=Path, default=None, help="Optional output JSON path for the scored verdict")
    p_b1x.set_defaults(func=_cmd_retrieval_b1_score)

    p_cs = sub.add_parser(
        "campaign-status",
        help="Show grow-and-read progress and Gate-3 queue across all 17 First Letters eligible scrolls.",
    )
    p_cs.add_argument("--json", action="store_true", help="Emit structured JSON instead of a table.")
    p_cs.set_defaults(func=_cmd_campaign_status)

    p_te = sub.add_parser(
        "torch-env",
        help="Print PYTHONPATH wiring for the cached CPU PyTorch on D: (zero C: installation).",
    )
    p_te.add_argument("--shell", choices=("powershell", "bash", "json"), default="powershell")
    p_te.set_defaults(func=_cmd_torch_env)

    p_fbs = sub.add_parser(
        "fast-blind-score",
        help="Unseal and score fast blind triage verdict JSONs against a private key.json.",
    )
    p_fbs.add_argument("--key", type=Path, required=True, help="Path to private key.json on D:")
    p_fbs.add_argument("verdicts", type=Path, nargs="+", help="One or more reader verdict JSON files")
    p_fbs.add_argument(
        "--max-adhesion-hn-ge2",
        type=int,
        default=None,
        help="Optional max score>=2 calls allowed on control_adhesion_hn before failing calibration (default: track-only).",
    )
    p_fbs.add_argument("--out", type=Path, default=None, help="Optional output JSON path")
    p_fbs.set_defaults(func=_cmd_fast_blind_score)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
