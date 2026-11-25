"""Plan, issue, release and score a reader pack v2. No GPU.

    python scripts/reader_pack_v2.py plan    --issue <issue.json>
    python scripts/reader_pack_v2.py freeze  --audit "<the audit that cleared the rule>"
    python scripts/reader_pack_v2.py issue   --issue <issue.json> --run-id <id>
    python scripts/reader_pack_v2.py release --run-dir <run> --reader a --canary <answer>.json --family <model family>
    python scripts/reader_pack_v2.py check   --run-dir <run> --reader a --verdict <verdict>.json
    python scripts/reader_pack_v2.py score   --run-dir <run> --verdict a=<file> --verdict b=<file>

The rule is ``configs/reviews/reader_pack_v2/rule.json``. An issue file names the reader slots, the
one detector, and every source with its pinned renders, mesh and glyph key. ``plan`` reads the
sources, cuts the panels in memory and plays the made-up readers, and writes nothing; it works on
an unfrozen rule. ``issue`` needs the rule frozen and writes ``<data root>/outputs/<run id>/``.
``release`` records one reader's canary answer and, if it passed, puts the held ZIPs into that
reader's folder. ``score`` opens the key, and only when every released reader has answered.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from vesuvius_lab import benchmark, storage
from vesuvius_lab import reader_pack_v2 as v2
from vesuvius_lab.reader_pack import PackError

REPO = Path(__file__).resolve().parents[1]
DEFAULT_RULE_DIR = REPO / "configs" / "reviews" / "reader_pack_v2"


def _named(pairs: list[str], what: str) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for pair in pairs:
        name, _, path = pair.partition("=")
        if not (name and path) or name in out:
            raise PackError(f"--{what} takes reader=path once per reader, got {pair!r}")
        out[name] = Path(path)
    return out


def _loaded(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any], Path]:
    loaded = v2.load_rule(Path(args.rule_dir))
    issue = benchmark.load_json_strict(Path(args.issue))
    v2.validate_issue(loaded["rule"], issue)
    root = Path(args.data_root) if args.data_root else storage.load_storage_config().data_root
    return loaded, issue, root


def cmd_plan(args: argparse.Namespace) -> int:
    loaded, issue, root = _loaded(args)
    rule = loaded["rule"]
    digest = v2.issue_sha256(loaded["sha256"], issue)
    panels = v2.assemble(rule, issue, v2.load_rasters(rule, issue, root), digest)
    review = [{**panel, "panel_id": f"plan-{index:04d}"} for index, panel in enumerate(panels["review"])]
    for panel in review:  # every review PNG is stored uncompressed: one length for all of them
        panel["statistics"] = {**panel["statistics"], "png_bytes": float(len(v2.png_bytes(panel["image"], 0)))}
    table = v2.made_up_readers(review, rule["scoring"], v2.seed_of(digest, "made-up readers"))
    forward = [panel for panel in review if panel["role"] == v2.FORWARD]
    print(
        json.dumps(
            {
                "rule_sha256": loaded["sha256"],
                "rule_frozen": loaded["frozen"],
                "issue_sha256": digest,
                "model": issue["model"],
                "readers": issue["readers"],
                "review_panels_per_reader": len(review),
                "context_panels_per_reader": len(panels["context"]),
                "by_role": dict(sorted(Counter(panel["role"] for panel in [*review, *panels["context"]]).items())),
                "windows_by_source": dict(sorted(Counter(panel["source"] for panel in forward).items())),
                "keyed_letters": sum(len(panel["key"]) for panel in forward),
                "made_up_readers_played": len(table["readers"]),
                "made_up_readers_qualifying": sorted(name for name, row in table["readers"].items() if row["qualifies"]),
                "power": v2.power_table(rule["scoring"], len(forward), [panel["key"] for panel in forward]),
            },
            indent=1,
        )
    )
    return 0


def cmd_freeze(args: argparse.Namespace) -> int:
    print(json.dumps(v2.freeze_rule(Path(args.rule_dir), audit=args.audit), indent=1, sort_keys=True))
    return 0


def cmd_issue(args: argparse.Namespace) -> int:
    loaded, issue, root = _loaded(args)
    run_dir = (Path(args.out_dir) if args.out_dir else root / "outputs") / args.run_id
    issued = v2.issue_pack(loaded, issue, v2.load_rasters(loaded["rule"], issue, root), run_dir, run_id=args.run_id)
    print(json.dumps(issued, indent=1, sort_keys=True))
    print(f"\nIssued to {run_dir}")
    for slot, record in issued["readers"].items():
        print(f"  reader {slot}: {run_dir / 'issue' / f'reader_{slot}'}  ({record['canary_zip']} and READER_BRIEF.txt only)")
    print(f"  held back until each canary is recorded: {run_dir / 'held'}")
    print(f"  sealed key: {run_dir / 'sealed'}")
    return 0


def cmd_release(args: argparse.Namespace) -> int:
    session = v2.release(Path(args.run_dir), args.reader, Path(args.canary), family=args.family)
    print(json.dumps(session, indent=1, sort_keys=True))
    return 0 if session["canary"]["passed"] else 3


def cmd_check(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir)
    issued = benchmark.load_json_strict(run_dir / v2.ISSUED_NAME)
    if args.reader not in issued["readers"]:
        raise PackError(f"no reader slot {args.reader!r} in this pack: {sorted(issued['readers'])}")
    public = issued["readers"][args.reader]
    held = run_dir / "held" / f"reader_{args.reader}"
    checked = []
    for given, name in ((args.verdict, public["review_zip"]), (args.context, public["context_zip"])):
        if given is None:
            continue
        if name is None:
            raise PackError(f"reader {args.reader} was issued no context ZIP")
        v2.checked_verdict(held / name, Path(given).read_bytes(), public["reader_id"])
        checked.append(name)
    if not checked:
        raise PackError("give --verdict, --context or both")
    print(json.dumps({"reader": args.reader, "complete_and_well_formed": checked, "scored": False}, indent=1))
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir)
    scored = v2.score_run(run_dir, _named(args.verdict, "verdict"), _named(args.context, "context"))
    out = v2.write_scored(run_dir, scored, Path(args.out) if args.out else None)
    for slot, row in scored["readers"].items():
        if not row["released"]:
            print(f"reader {slot} ({row['family']}): canary FAILED, never given the review ZIP; not qualified")
            continue
        reading, false_calls = row["reading"], row["false_calls"]
        print(
            f"reader {slot} ({row['family']}): canary passed; {reading['glyphs_read']} of {reading['keyed_glyphs']} keyed "
            f"letters read in {reading['windows_read']} windows, re-pairing p = {reading['repairing_p']:.4f}; "
            f"a control called in {false_calls['windows_with_a_called_control']} of {false_calls['windows']} windows "
            f"({false_calls['windows_allowed']} allowed); {'qualified' if row['qualified'] else 'not qualified'}"
        )
    print(f"format qualified: {scored['format_qualified']} (families: {', '.join(scored['qualified_families']) or 'none'})")
    print(f"scored key written to {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    def with_issue(name: str, help_text: str) -> argparse.ArgumentParser:
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument("--rule-dir", default=str(DEFAULT_RULE_DIR))
        sub.add_argument("--issue", required=True, help="the issue's sources file")
        sub.add_argument("--data-root", default=None, help="default: the configured data root")
        return sub

    plan = with_issue("plan", "cut the panels in memory, play the made-up readers, write nothing")
    plan.set_defaults(run=cmd_plan)
    freeze = commands.add_parser("freeze", help="seal the rule once an audit has cleared it")
    freeze.add_argument("--rule-dir", default=str(DEFAULT_RULE_DIR))
    freeze.add_argument("--audit", required=True, help="where the audit that cleared the rule is recorded")
    freeze.set_defaults(run=cmd_freeze)
    issue = with_issue("issue", "write the reader folders, the held ZIPs and the sealed key")
    issue.add_argument("--out-dir", default=None, help="default: <data root>/outputs")
    issue.add_argument("--run-id", required=True)
    issue.set_defaults(run=cmd_issue)
    release = commands.add_parser("release", help="record a reader's canary answer; hand over the review ZIP if it passed")
    release.add_argument("--run-dir", required=True)
    release.add_argument("--reader", required=True)
    release.add_argument("--canary", required=True)
    release.add_argument("--family", required=True, help="the model family of this reader session")
    release.set_defaults(run=cmd_release)
    check = commands.add_parser("check", help="validate a verdict's format and reader id; scores nothing")
    check.add_argument("--run-dir", required=True)
    check.add_argument("--reader", required=True)
    check.add_argument("--verdict", default=None)
    check.add_argument("--context", default=None)
    check.set_defaults(run=cmd_check)
    score = commands.add_parser("score", help="open the key and score every released reader")
    score.add_argument("--run-dir", required=True)
    score.add_argument("--verdict", action="append", default=[], metavar="READER=PATH")
    score.add_argument("--context", action="append", default=[], metavar="READER=PATH")
    score.add_argument("--out", default=None)
    score.set_defaults(run=cmd_score)
    args = parser.parse_args(argv)
    try:
        return args.run(args)
    except PackError as error:
        print(f"REFUSED: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
