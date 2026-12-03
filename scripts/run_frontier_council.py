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
    p_pre.add_argument("--include-gemini-cli", action="store_true")
    p_pre.add_argument(
        "--owner-approved-apex",
        action="store_true",
        help="ONLY pass when owner explicitly authorized Fable/Astra/Carbon CLI use for this run.",
    )

    p_run = sub.add_parser(
        "run-cli",
        help="Run automated multi-round blind council (default: Opus 5.5 + GPT-6.2 Sol medium + native Gemini seed).",
    )
    p_run.add_argument("--council-dir", type=Path, required=True)
    p_run.add_argument("--brief", type=Path, required=True)
    p_run.add_argument("--slug", default="phase_b")
    p_run.add_argument("--max-rounds", type=int, default=3)
    p_run.add_argument("--timeout-seconds", type=int, default=600)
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
    g_group = p_run.add_mutually_exclusive_group()
    g_group.add_argument("--include-gemini-cli", action="store_true")
    g_group.add_argument(
        "--no-gemini",
        action="store_true",
        help="Default behavior (kept for CLI compatibility); disables standalone gemini CLI.",
    )
    p_run.add_argument(
        "--seed-proposal",
        action="append",
        default=[],
        help="Seed a Round-1 proposal from a file using NAME=PATH (e.g. gemini=round1_gemini.md).",
    )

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
            include_gemini=bool(args.include_gemini_cli),
        )
        res = preflight_cli_council(cfg)
        print(json.dumps(res, indent=2))
        return 0 if res.get("all_required_ready") else 1

    if args.cmd == "run-cli":
        allow_apex = bool(args.owner_approved_apex)
        include_gemini = bool(args.include_gemini_cli)
        assert_cli_model_allowed(args.claude_model, allow_apex_cli=allow_apex)
        assert_cli_model_allowed(args.codex_model, allow_apex_cli=allow_apex)
        if include_gemini:
            assert_cli_model_allowed(args.gemini_model, allow_apex_cli=allow_apex)
        seed_proposals: dict[str, str] = {}
        for spec in args.seed_proposal:
            if "=" not in spec:
                raise ValueError(f"--seed-proposal must use NAME=PATH format, got: {spec!r}")
            name, path_str = spec.split("=", 1)
            name = name.strip()
            if not name:
                raise ValueError(f"--seed-proposal missing author name: {spec!r}")
            seed_proposals[name] = Path(path_str).read_text(encoding="utf-8")
        cfg = CouncilConfig(
            claude_model=args.claude_model,
            claude_effort=args.claude_effort,
            codex_model=args.codex_model,
            codex_effort=args.codex_effort,
            gemini_model=args.gemini_model,
            gemini_effort=args.gemini_effort,
            allow_apex_cli=allow_apex,
            max_rounds=args.max_rounds,
            timeout_seconds=args.timeout_seconds,
            include_gemini=include_gemini,
        )
        res = run_automated_council(
            council_dir=args.council_dir,
            brief_path=args.brief,
            council_slug=args.slug,
            config=cfg,
            seed_proposals=seed_proposals or None,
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
