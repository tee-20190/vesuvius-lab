"""CLI for the Multi-Round Anonymized Blind Convergence Council & Manual Apex Prompt Pack."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from vesuvius_lab.frontier_council import (
    CouncilConfig,
    assert_cli_model_allowed,
    build_manual_apex_prompt,
    preflight_cli_council,
    run_automated_council,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pre = sub.add_parser("preflight", help="Check CLI auth and verify allowed models.")
    p_pre.add_argument("--claude-model", default="opus")
    p_pre.add_argument("--codex-model", default="gpt-6.2-sol")
    p_pre.add_argument("--gemini-model", default="gemini-4-neon")
    p_pre.add_argument(
        "--owner-approved-apex",
        action="store_true",
        help="ONLY pass when owner explicitly authorized Fable/Astra/Carbon CLI use for this run.",
    )

    p_run = sub.add_parser(
        "run-cli",
        help="Run automated multi-round blind council (default: Opus 5.5 + GPT-6.2 Sol + Gemini 4 Neon medium).",
    )
    p_run.add_argument("--council-dir", type=Path, required=True)
    p_run.add_argument("--brief", type=Path, required=True)
    p_run.add_argument("--slug", default="phase_b")
    p_run.add_argument("--max-rounds", type=int, default=3)
    p_run.add_argument("--claude-model", default="opus")
    p_run.add_argument("--claude-effort", default="medium")
    p_run.add_argument("--codex-model", default="gpt-6.2-sol")
    p_run.add_argument("--codex-effort", default="medium")
    p_run.add_argument("--gemini-model", default="gemini-4-neon")
    p_run.add_argument("--gemini-effort", default="medium")
    p_run.add_argument(
        "--owner-approved-apex",
        action="store_true",
        help="ONLY pass when owner explicitly authorized Fable/Astra/Carbon CLI use for this run.",
    )
    p_run.add_argument("--no-gemini", action="store_true")

    p_man = sub.add_parser(
        "emit-manual",
        help="Generate a self-contained unanchored copy-paste prompt for Fable / Astra / Carbon.",
    )
    p_man.add_argument("--brief", type=Path, required=True)
    p_man.add_argument("--out", type=Path, required=True)

    args = parser.parse_args(argv)

    if args.cmd == "preflight":
        cfg = CouncilConfig(
            claude_model=args.claude_model,
            codex_model=args.codex_model,
            gemini_model=args.gemini_model,
            allow_apex_cli=bool(args.owner_approved_apex),
        )
        res = preflight_cli_council(cfg)
        print(json.dumps(res, indent=2))
        return 0 if res.get("all_required_ready") else 1

    if args.cmd == "run-cli":
        allow_apex = bool(args.owner_approved_apex)
        assert_cli_model_allowed(args.claude_model, allow_apex_cli=allow_apex)
        assert_cli_model_allowed(args.codex_model, allow_apex_cli=allow_apex)
        assert_cli_model_allowed(args.gemini_model, allow_apex_cli=allow_apex)
        cfg = CouncilConfig(
            claude_model=args.claude_model,
            claude_effort=args.claude_effort,
            codex_model=args.codex_model,
            codex_effort=args.codex_effort,
            gemini_model=args.gemini_model,
            gemini_effort=args.gemini_effort,
            allow_apex_cli=allow_apex,
            max_rounds=args.max_rounds,
            include_gemini=not args.no_gemini,
        )
        res = run_automated_council(
            council_dir=args.council_dir,
            brief_path=args.brief,
            council_slug=args.slug,
            config=cfg,
        )
        print(json.dumps(res, indent=2))
        return 0 if res.get("converged") else 2

    if args.cmd == "emit-manual":
        brief_text = args.brief.read_text(encoding="utf-8")
        prompt_text = build_manual_apex_prompt(brief_text)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(prompt_text, encoding="utf-8", newline="\n")
        print(json.dumps({"out": str(args.out), "chars": len(prompt_text)}, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
