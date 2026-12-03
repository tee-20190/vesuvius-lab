"""CLI for the sanctioned Vesuvius Discord + ScrollPrize/villa FTS5 Intelligence Engine."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from vesuvius_lab.discord_intel import (
    default_intel_dir,
    get_intel_stats,
    ingest_discord_payload,
    search_intel,
    sync_scrollprize_github,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--intel-dir",
        type=Path,
        default=None,
        help="Override intelligence directory (default: D:\\vesuvius_data\\discord_intel).",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_gh = sub.add_parser("sync-github", help="Sync ScrollPrize/villa docs, open issues, and PRs.")
    p_gh.add_argument("--repo", default="ScrollPrize/villa")
    p_gh.add_argument("--issue-limit", type=int, default=80)
    p_gh.add_argument("--pr-limit", type=int, default=80)

    p_in = sub.add_parser(
        "ingest-json", help="Ingest harvested Discord channel/message JSON files."
    )
    p_in.add_argument("json_paths", type=Path, nargs="+")

    p_sr = sub.add_parser("search", help="Full-text search across Discord + GitHub intel.")
    p_sr.add_argument("query", type=str)
    p_sr.add_argument("--source", choices=("all", "discord", "github"), default="all")
    p_sr.add_argument("--organizer-only", action="store_true")
    p_sr.add_argument("--limit", type=int, default=25)

    sub.add_parser("stats", help="Print indexed channel, message, and GitHub counts.")

    args = parser.parse_args(argv)
    intel_dir = args.intel_dir or default_intel_dir()

    if args.cmd == "sync-github":
        res = sync_scrollprize_github(
            intel_dir,
            repo=args.repo,
            issue_limit=args.issue_limit,
            pr_limit=args.pr_limit,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "ingest-json":
        summary = []
        for path in args.json_paths:
            payload = json.loads(path.read_text(encoding="utf-8"))
            res = ingest_discord_payload(intel_dir, payload)
            summary.append({"path": str(path), **res})
        print(json.dumps(summary, indent=2))
        return 0

    if args.cmd == "search":
        hits = search_intel(
            intel_dir,
            args.query,
            source=args.source,
            limit=args.limit,
            organizer_only=args.organizer_only,
        )
        print(json.dumps(hits, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "stats":
        print(json.dumps(get_intel_stats(intel_dir), indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
