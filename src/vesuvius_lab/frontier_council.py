"""Multi-Round Anonymized Blind Convergence Council & Manual Apex Prompt Generator.

Enforces the Owner Two-Tier Model Routing Law:
  - Default automated CLI tier: Claude Opus 5.5 (medium), Codex GPT-6.2 Sol (medium),
    and Gemini 4 Neon (medium).
  - Apex tier (Fable, Astra, Carbon): Blocked on CLI by default; permitted in CLI ONLY
    with explicit per-run owner permission (--owner-approved-apex / allow_apex_cli=True),
    or via manual copy-paste prompts (emit-manual).
"""

from __future__ import annotations

import json
import os
import random
import re
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

APEX_CLI_MODEL_TOKENS: tuple[str, ...] = ("fable", "astra", "carbon")
BANNED_CLI_MODEL_TOKENS: tuple[str, ...] = APEX_CLI_MODEL_TOKENS
DISALLOWED_IMPLICIT_ALIASES: frozenset[str] = frozenset({"auto", "default"})
DEFAULT_CLAUDE_EXE = r"C:\Users\15516\.local\bin\claude.exe"
DEFAULT_NODE_EXE = r"C:\Program Files\nodejs\node.exe"
DEFAULT_CODEX_JS = r"C:\Users\15516\AppData\Roaming\npm\node_modules\@openai\codex\bin\codex.js"
DEFAULT_CODEX_PS1 = r"C:\Users\15516\AppData\Roaming\npm\codex.ps1"
DEFAULT_GEMINI_PS1 = r"C:\Users\15516\AppData\Roaming\npm\gemini.ps1"
DEFAULT_READERS_ROOT = Path(r"C:\vesuvius_readers")

_PROPOSAL_LABELS: tuple[str, ...] = (
    "Proposal Alpha",
    "Proposal Beta",
    "Proposal Gamma",
    "Proposal Delta",
    "Proposal Epsilon",
)
_VENDOR_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:anthropic|claude(?:-[a-z0-9.-]+)?|opus(?:\s*5\.5)?|fable(?:\s*5\.\d)?|sonnet)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:openai|codex|chatgpt|gpt-[0-9a-z.-]+|gpt\s*6(?:\.\d)?(?:\s*(?:astra|sol|pro))?|astra|sol)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:google\s+deepmind|antigravity|gemini-[0-9a-z.-]+|"
        r"gemini(?:[-\s]*4)?(?:[-\s]*(?:carbon|neon|flash))?)\b"
        r"|(?<!amorphous\s)(?<!elemental\s)(?<!pure\s)\b(?:carbon|neon)\b"
        r"(?!\s*(?:ink|black|pigment|layer|particles?|density|contrast|signal|trace|deposit|"
        r"soot|coat|film|based|atom|fiber|papyrus|simd|intrinsics|-based)\b)",
        re.IGNORECASE,
    ),
)


@dataclass(frozen=True)
class CouncilConfig:
    claude_model: str = "opus"
    claude_effort: str = "medium"
    codex_model: str = "gpt-6.2-sol"
    codex_effort: str = "medium"
    gemini_model: str = "gemini-4-neon"
    gemini_effort: str = "medium"
    allow_apex_cli: bool = False
    max_rounds: int = 3
    timeout_seconds: int = 600
    include_gemini: bool = False
    readers_root: Path = DEFAULT_READERS_ROOT


def assert_cli_model_allowed(model_name: str, *, allow_apex_cli: bool = False) -> None:
    """Guardrail: reject implicit aliases always; require explicit owner permission for apex CLI."""
    low = (model_name or "").strip().lower()
    if not low:
        raise ValueError("CLI model name must be non-empty.")
    if low in DISALLOWED_IMPLICIT_ALIASES:
        raise ValueError(
            f"Implicit alias {model_name!r} is disallowed on CLI because it may resolve to an "
            "unapproved apex model (Fable/Astra/Carbon). Pass an explicit model."
        )
    if not allow_apex_cli:
        for apex_tok in APEX_CLI_MODEL_TOKENS:
            if apex_tok in low:
                raise ValueError(
                    f"Apex model {model_name!r} (matched {apex_tok!r}) requires explicit owner "
                    "permission (--owner-approved-apex / allow_apex_cli=True) for CLI use. "
                    "Default CLI tier is Opus 5.5 / GPT-6.2 Sol / Gemini 4 Neon (medium)."
                )


def scrub_vendor_markers(text: str) -> str:
    """Strip model/vendor self-references so Round 2+ reviewers stay blind."""
    cleaned = text or ""
    for pat in _VENDOR_PATTERNS:
        cleaned = pat.sub("[REDACTED_MODEL]", cleaned)
    return cleaned


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def _atomic_write_json(path: Path, payload: Any) -> None:
    _atomic_write_text(path, json.dumps(payload, indent=2, ensure_ascii=True) + "\n")


def _extract_json_block(text: str) -> dict[str, Any]:
    raw = (text or "").strip()
    if not raw:
        return {"verdict": "ITERATE", "parse_error": "empty_response", "raw_text": ""}
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", raw, flags=re.DOTALL)
    for block in reversed(fenced):
        try:
            parsed = json.loads(block)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(raw[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    return {"verdict": "ITERATE", "parse_error": "non_json_response", "raw_text": raw[:4000]}


def stage_anonymized_round(
    *,
    council_slug: str,
    round_num: int,
    brief_text: str,
    proposals_by_author: dict[str, str],
    reviewers: list[str],
    council_dir: Path,
    readers_root: Path = DEFAULT_READERS_ROOT,
) -> dict[str, Any]:
    """Stage clean-room directories with anonymized, per-reviewer shuffled proposals."""
    author_keys = sorted(proposals_by_author.keys())
    staged_dirs: dict[str, Path] = {}
    author_map: dict[str, dict[str, str]] = {}
    anonymized_texts: dict[str, str] = {}

    for reviewer in reviewers:
        clean_dir = readers_root / f"council_{council_slug}" / f"round_{round_num}" / reviewer
        clean_dir.mkdir(parents=True, exist_ok=True)
        stale_anon = clean_dir / "ANONYMIZED_PROPOSALS.md"
        if stale_anon.exists():
            stale_anon.unlink()
        _atomic_write_text(clean_dir / "BRIEF.md", brief_text)

        if author_keys:
            rng = random.SystemRandom()
            shuffled = list(author_keys)
            rng.shuffle(shuffled)

            mapping: dict[str, str] = {}
            sections = [
                f"# Anonymized Proposals for Blind Cross-Examination (Round {round_num})",
                "",
                (
                    "Authorship has been stripped and order randomized. Evaluate strictly on "
                    "physics, prize compliance, compute realism, and decisive falsification gates."
                ),
                "",
            ]
            for idx, author in enumerate(shuffled):
                label = (
                    _PROPOSAL_LABELS[idx]
                    if idx < len(_PROPOSAL_LABELS)
                    else f"Proposal {idx + 1}"
                )
                mapping[label] = author
                body = scrub_vendor_markers(proposals_by_author[author])
                sections.append(f"## {label}\n\n{body}\n")
            anon_doc = "\n".join(sections)
            _atomic_write_text(clean_dir / "ANONYMIZED_PROPOSALS.md", anon_doc)
            author_map[reviewer] = mapping
            anonymized_texts[reviewer] = anon_doc

        staged_dirs[reviewer] = clean_dir

    _atomic_write_json(council_dir / f"author_map_round_{round_num}.json", author_map)
    return {
        "staged_dirs": staged_dirs,
        "author_map": author_map,
        "anonymized_texts": anonymized_texts,
    }


def run_claude_cli(
    prompt: str,
    clean_dir: Path,
    *,
    model: str = "opus",
    effort: str = "medium",
    allow_apex_cli: bool = False,
    timeout_seconds: int = 600,
    claude_exe: str = DEFAULT_CLAUDE_EXE,
) -> dict[str, Any]:
    assert_cli_model_allowed(model, allow_apex_cli=allow_apex_cli)
    cmd = [
        claude_exe,
        "-p",
        "--model",
        model,
        "--effort",
        effort,
        "--safe-mode",
        "--restricted",
        "--no-session-persistence",
        "--tools",
        "",
        "--output-format",
        "json",
    ]
    try:
        proc = subprocess.run(
            cmd,
            input=prompt,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=str(clean_dir),
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "returncode": -1, "error": f"timeout after {timeout_seconds}s", "text": ""}
    if proc.returncode != 0:
        return {
            "ok": False,
            "returncode": proc.returncode,
            "error": (proc.stderr or proc.stdout or "")[-800:],
            "text": "",
        }
    outer = _extract_json_block(proc.stdout)
    if outer.get("is_error"):
        return {
            "ok": False,
            "returncode": proc.returncode,
            "error": str(outer.get("result") or proc.stdout)[-800:],
            "text": "",
        }
    result_text = str(outer.get("result") or proc.stdout)
    return {
        "ok": True,
        "returncode": 0,
        "text": result_text,
        "meta": {"model": model, "effort": effort},
    }


def run_codex_cli(
    prompt: str,
    clean_dir: Path,
    *,
    model: str = "gpt-6.2-sol",
    effort: str = "medium",
    allow_apex_cli: bool = False,
    timeout_seconds: int = 600,
    node_exe: str = DEFAULT_NODE_EXE,
    codex_js: str = DEFAULT_CODEX_JS,
) -> dict[str, Any]:
    assert_cli_model_allowed(model, allow_apex_cli=allow_apex_cli)
    clean_dir = Path(clean_dir).resolve()
    out_file = clean_dir / "_codex_last_msg.txt"
    if out_file.exists():
        out_file.unlink()
    cmd = [
        node_exe,
        codex_js,
        "exec",
        "-m",
        model,
        "-c",
        f'model_reasoning_effort="{effort}"',
        "-s",
        "read-only",
        "--ignore-user-config",
        "--ignore-rules",
        "--disable",
        "plugins",
        "--disable",
        "memories",
        "--ephemeral",
        "--skip-git-repo-check",
        "-C",
        str(clean_dir),
        "-o",
        str(out_file),
        "-",
    ]
    try:
        proc = subprocess.run(
            cmd,
            input=prompt,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=str(clean_dir),
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "returncode": -1, "error": f"timeout after {timeout_seconds}s", "text": ""}
    text = out_file.read_text(encoding="utf-8", errors="replace") if out_file.is_file() else ""
    if out_file.exists():
        out_file.unlink()
    if proc.returncode != 0 or not text.strip():
        return {
            "ok": False,
            "returncode": proc.returncode,
            "error": (proc.stderr or proc.stdout or "")[-800:],
            "text": text,
        }
    return {
        "ok": True,
        "returncode": 0,
        "text": text,
        "meta": {"model": model, "effort": effort},
    }


def run_gemini_cli(
    prompt: str,
    clean_dir: Path,
    *,
    model: str = "gemini-4-neon",
    effort: str = "medium",
    allow_apex_cli: bool = False,
    timeout_seconds: int = 300,
    gemini_ps1: str = DEFAULT_GEMINI_PS1,
) -> dict[str, Any]:
    assert_cli_model_allowed(model, allow_apex_cli=allow_apex_cli)
    cmd = [
        "powershell.exe",
        "-NoProfile",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        gemini_ps1,
        "-m",
        model,
        "-p",
        prompt,
        "--approval-mode",
        "plan",
        "-o",
        "json",
    ]
    try:
        proc = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=str(clean_dir),
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "returncode": -1, "error": f"timeout after {timeout_seconds}s", "text": ""}
    if proc.returncode != 0:
        return {
            "ok": False,
            "returncode": proc.returncode,
            "error": (proc.stderr or proc.stdout or "")[-800:],
            "text": "",
        }
    outer = _extract_json_block(proc.stdout)
    text = str(outer.get("response") or outer.get("result") or proc.stdout)
    return {
        "ok": True,
        "returncode": 0,
        "text": text,
        "meta": {"model": model, "effort": effort},
    }


def preflight_cli_council(
    config: CouncilConfig | None = None,
    *,
    claude_exe: str = DEFAULT_CLAUDE_EXE,
    node_exe: str = DEFAULT_NODE_EXE,
    codex_js: str = DEFAULT_CODEX_JS,
    gemini_ps1: str = DEFAULT_GEMINI_PS1,
) -> dict[str, Any]:
    cfg = config or CouncilConfig()
    assert_cli_model_allowed(cfg.claude_model, allow_apex_cli=cfg.allow_apex_cli)
    assert_cli_model_allowed(cfg.codex_model, allow_apex_cli=cfg.allow_apex_cli)
    if cfg.include_gemini:
        assert_cli_model_allowed(cfg.gemini_model, allow_apex_cli=cfg.allow_apex_cli)

    status: dict[str, Any] = {
        "checked_at_utc": datetime.now(UTC).isoformat(),
        "routing_policy": {
            "cli_allowed": {
                "claude": f"{cfg.claude_model} ({cfg.claude_effort})",
                "codex": f"{cfg.codex_model} ({cfg.codex_effort})",
                "gemini": (
                    f"{cfg.gemini_model} ({cfg.gemini_effort})"
                    if cfg.include_gemini
                    else "antigravity_native_subagent"
                ),
            },
            "apex_cli_tokens_requiring_owner_permission": list(APEX_CLI_MODEL_TOKENS),
            "allow_apex_cli": cfg.allow_apex_cli,
        },
        "clis": {},
    }

    # Claude auth status
    try:
        c_proc = subprocess.run(
            [claude_exe, "auth", "status"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            check=False,
        )
        c_json = _extract_json_block(c_proc.stdout)
        status["clis"]["claude"] = {
            "ready": bool(c_json.get("loggedIn")),
            "auth_status": c_json,
            "fix_hint": "" if c_json.get("loggedIn") else "Run: claude auth login",
        }
    except (OSError, subprocess.SubprocessError) as exc:
        status["clis"]["claude"] = {"ready": False, "error": str(exc)}

    # Codex version check via direct node.exe codex.js
    try:
        x_proc = subprocess.run(
            [node_exe, codex_js, "--version"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            check=False,
        )
        status["clis"]["codex"] = {
            "ready": x_proc.returncode == 0,
            "version": (x_proc.stdout or "").strip(),
            "model": cfg.codex_model,
            "effort": cfg.codex_effort,
        }
    except (OSError, subprocess.SubprocessError) as exc:
        status["clis"]["codex"] = {"ready": False, "error": str(exc)}

    # Gemini: native Antigravity subagent by default; optional CLI check only if requested
    if not cfg.include_gemini:
        status["clis"]["gemini"] = {
            "ready": True,
            "mode": "antigravity_native_subagent",
            "note": (
                "No standalone gemini CLI required; use Antigravity native Gemini subagent "
                "+ --seed-proposal"
            ),
        }
    else:
        try:
            g_proc = subprocess.run(
                [
                    "powershell.exe",
                    "-NoProfile",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-File",
                    gemini_ps1,
                    "-m",
                    cfg.gemini_model,
                    "-p",
                    "Reply OK",
                    "--approval-mode",
                    "plan",
                    "-o",
                    "json",
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=20,
                check=False,
            )
            g_ok = g_proc.returncode == 0
            status["clis"]["gemini"] = {
                "ready": g_ok,
                "returncode": g_proc.returncode,
                "fix_hint": "" if g_ok else "Run: gemini (complete Google OAuth login)",
            }
        except (OSError, subprocess.SubprocessError) as exc:
            status["clis"]["gemini"] = {"ready": False, "error": str(exc)}

    status["all_required_ready"] = bool(
        status["clis"]["claude"].get("ready") and status["clis"]["codex"].get("ready")
    )
    return status


def _round1_prompt(brief_text: str) -> str:
    return (
        "All required materials are provided inline below (no external file reads needed). "
        "You are an independent first-principles scientific architect. Do NOT reference any AI "
        "vendor or model name. Produce a concrete, quantitative, high-EV proposal covering:\n"
        "1. #1 $150,000 3D Ink Detection Prize (Jan 10, 2027) — exact architecture, tensor "
        "geometry within <=2.5mm crops, supervision/data plan, and how to eliminate verso/adjacent-"
        "sheet bleed while producing crisp readable Greek strokes (not 40px blobs).\n"
        "2. $20,000 Monthly Open-Source Progress Prize — the most useful open-source deliverable "
        "for the community, released early in December.\n"
        "3. Staged Compute & Falsification Schedule (0 CU -> <=30 CU -> 100-800 CU scale-up) "
        "with hard visual + quantitative kill/go gates on PHerc0846B and PHerc0211.\n"
        "4. Top 3 Failure Modes that could still sink your proposal and how to falsify them first.\n\n"
        "=== BEGIN BRIEF.md ===\n"
        f"{brief_text.strip()}\n"
        "=== END BRIEF.md ===\n"
    )


def _round_n_prompt(round_num: int, brief_text: str, anonymized_proposals_text: str) -> str:
    return (
        f"All required materials for Round {round_num} are provided inline below (no external "
        "file reads needed). You are a blind, adversarial scientific reviewer. Tear apart every "
        "math, physics, prize-compliance, data-leakage, or compute flaw across all anonymized "
        "proposals, merge the strongest elements into ONE decisive unified specification, and "
        "vote.\n\n"
        "Respond with a single valid JSON object ONLY (no surrounding prose) containing keys:\n"
        '  "verdict": "CONVERGED_GO" or "ITERATE",\n'
        '  "rationale": string,\n'
        '  "fatal_flaws_found": [string, ...],\n'
        '  "synthesized_plan_3d_ink": string,\n'
        '  "synthesized_plan_20k_progress": string,\n'
        '  "falsification_gates": [string, ...],\n'
        '  "estimated_cu": number\n'
        'Vote "CONVERGED_GO" ONLY if the synthesized plan has zero unresolved prize-rule or '
        "physics blockers and clear, reachable kill/go gates.\n\n"
        "=== BEGIN BRIEF.md ===\n"
        f"{brief_text.strip()}\n"
        "=== END BRIEF.md ===\n\n"
        "=== BEGIN ANONYMIZED_PROPOSALS.md ===\n"
        f"{anonymized_proposals_text.strip()}\n"
        "=== END ANONYMIZED_PROPOSALS.md ===\n"
    )


def run_automated_council(
    *,
    council_dir: Path,
    brief_path: Path,
    council_slug: str,
    config: CouncilConfig | None = None,
    runners: dict[str, Callable[[str, Path], dict[str, Any]]] | None = None,
    seed_proposals: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Run multi-round anonymized blind convergence across Opus 5.5 + GPT-6.2 Sol (+ seeded Gemini)."""
    cfg = config or CouncilConfig()
    assert_cli_model_allowed(cfg.claude_model, allow_apex_cli=cfg.allow_apex_cli)
    assert_cli_model_allowed(cfg.codex_model, allow_apex_cli=cfg.allow_apex_cli)
    if cfg.include_gemini:
        assert_cli_model_allowed(cfg.gemini_model, allow_apex_cli=cfg.allow_apex_cli)

    council_dir = Path(council_dir)
    council_dir.mkdir(parents=True, exist_ok=True)
    brief_text = Path(brief_path).read_text(encoding="utf-8")

    active_runners: dict[str, Callable[[str, Path], dict[str, Any]]]
    if runners is not None:
        active_runners = dict(runners)
    else:
        active_runners = {
            "claude": lambda p, d: run_claude_cli(
                p,
                d,
                model=cfg.claude_model,
                effort=cfg.claude_effort,
                allow_apex_cli=cfg.allow_apex_cli,
                timeout_seconds=cfg.timeout_seconds,
            ),
            "codex": lambda p, d: run_codex_cli(
                p,
                d,
                model=cfg.codex_model,
                effort=cfg.codex_effort,
                allow_apex_cli=cfg.allow_apex_cli,
                timeout_seconds=cfg.timeout_seconds,
            ),
        }
        if cfg.include_gemini:
            active_runners["gemini"] = lambda p, d: run_gemini_cli(
                p,
                d,
                model=cfg.gemini_model,
                effort=cfg.gemini_effort,
                allow_apex_cli=cfg.allow_apex_cli,
                timeout_seconds=cfg.timeout_seconds,
            )

    reviewers = list(active_runners.keys())
    history: list[dict[str, Any]] = []
    converged = False

    # Round 1: Independent divergent proposals (+ optional pre-seeded proposals e.g. native Gemini)
    r1_stage = stage_anonymized_round(
        council_slug=council_slug,
        round_num=1,
        brief_text=brief_text,
        proposals_by_author={},
        reviewers=reviewers,
        council_dir=council_dir,
        readers_root=cfg.readers_root,
    )
    proposals: dict[str, str] = {}
    if seed_proposals:
        reviewer_lowers = {r.lower() for r in reviewers}
        for author, text in seed_proposals.items():
            if author.strip().lower() in reviewer_lowers:
                raise ValueError(
                    f"Seed proposal author {author!r} collides with active reviewer {reviewers}."
                )
            cleaned_seed = (text or "").strip()
            if cleaned_seed:
                proposals[author] = cleaned_seed
                _atomic_write_text(council_dir / f"round1_{author}.md", cleaned_seed)

    r1_results: dict[str, Any] = {}
    r1_prompt = _round1_prompt(brief_text)
    for rev in reviewers:
        res = active_runners[rev](r1_prompt, r1_stage["staged_dirs"][rev])
        r1_results[rev] = res
        if res.get("ok") and str(res.get("text") or "").strip():
            proposals[rev] = str(res["text"])
            _atomic_write_text(council_dir / f"round1_{rev}.md", proposals[rev])
    history.append({"round": 1, "stage": "divergent", "ok_reviewers": sorted(proposals.keys())})

    if "claude" not in proposals or "codex" not in proposals:
        summary = {
            "council_slug": council_slug,
            "converged": False,
            "reason": "Missing required Round 1 output from claude or codex.",
            "history": history,
            "round1_results": r1_results,
        }
        _atomic_write_json(council_dir / "COUNCIL_SUMMARY.json", summary)
        return summary

    # Rounds 2..max_rounds: Anonymized blind cross-examination & convergence vote
    for rnum in range(2, max(2, cfg.max_rounds) + 1):
        stage = stage_anonymized_round(
            council_slug=council_slug,
            round_num=rnum,
            brief_text=brief_text,
            proposals_by_author=proposals,
            reviewers=reviewers,
            council_dir=council_dir,
            readers_root=cfg.readers_root,
        )
        verdicts: dict[str, dict[str, Any]] = {}
        next_proposals: dict[str, str] = {}
        for rev in reviewers:
            rn_prompt = _round_n_prompt(rnum, brief_text, stage["anonymized_texts"][rev])
            res = active_runners[rev](rn_prompt, stage["staged_dirs"][rev])
            if res.get("ok"):
                parsed = _extract_json_block(str(res.get("text") or ""))
                verdicts[rev] = parsed
                _atomic_write_json(council_dir / f"round{rnum}_{rev}_verdict.json", parsed)
                next_proposals[rev] = json.dumps(parsed, indent=2, ensure_ascii=True)
            else:
                verdicts[rev] = {"verdict": "ERROR", "error": res.get("error", "")}

        def _is_valid_go(v: dict[str, Any]) -> bool:
            return (
                v.get("verdict") == "CONVERGED_GO"
                and bool(str(v.get("synthesized_plan_3d_ink") or "").strip())
                and bool(str(v.get("synthesized_plan_20k_progress") or "").strip())
                and bool(v.get("falsification_gates"))
            )

        claude_go = _is_valid_go(verdicts.get("claude", {}))
        codex_go = _is_valid_go(verdicts.get("codex", {}))
        history.append(
            {
                "round": rnum,
                "verdicts": {k: v.get("verdict") for k, v in verdicts.items()},
                "claude_and_codex_converged": bool(claude_go and codex_go),
            }
        )
        if claude_go and codex_go:
            converged = True
            break
        if next_proposals:
            proposals = next_proposals

    summary = {
        "council_slug": council_slug,
        "converged": converged,
        "rounds_completed": len(history),
        "history": history,
        "completed_at_utc": datetime.now(UTC).isoformat(),
    }
    _atomic_write_json(council_dir / "COUNCIL_SUMMARY.json", summary)
    return summary


def build_manual_apex_prompt(brief_text: str) -> str:
    """Wrap an unanchored brief into a clean copy-paste prompt for Fable / Astra / Carbon."""
    header = (
        "# Independent Blind Architecture & Strategy Prompt (Round 1 — Zero Anchoring)\n\n"
        "You are an independent first-principles scientific & ML systems architect advising a "
        "research team competing for the **Vesuvius Challenge `$150,000` 3D Ink Detection Prize "
        "(Deadline: Jan 10, 2027)** and **`$20,000` Monthly Open-Source Progress Prizes**.\n\n"
        "Another independent frontier AI family is receiving this exact same problem packet in "
        "parallel. In Round 2, all proposals will be anonymized and cross-examined adversarially "
        "until independent reviewers converge on ONE decisive, high-conviction execution plan.\n\n"
        "## Rules for Your Response\n"
        "- **Think big from first principles.** Do NOT default to timid incremental tweaks if a "
        "stronger physics, representation, or scale-up paradigm dominates within the 38-day window "
        "and `3,273 + 2,000/mo` Colab GPU compute budget.\n"
        "- **Respect every hard prize rule and empirical falsification below.** Do not re-propose "
        "dead ends already falsified on real scans unless you identify a concrete physical mechanism "
        "that breaks the failure mode.\n"
        "- **Do NOT mention your model name or AI vendor** (so your response can be blind-judged "
        "verbatim in Round 2).\n\n"
        "## Required Output Sections\n"
        "1. **Core `$150,000` 3D Ink Detection Architecture & Supervision Plan:** Exact input/output "
        "tensor geometry (`<= 2.5 mm` single crop, `0` external mesh, universal weights), how you "
        "exploit legal high-res / IR / `DINOVOL` / multi-scroll data without touching GP-13 "
        "highest-z thirds, how you eliminate verso/neighbor-sheet bleed, and how you get **crisp, "
        "papyrologist-readable Greek strokes** (not `40-50 px` probability clouds) on native "
        "`8.64-9.362 um` scrolls.\n"
        "2. **Synergistic December `$20,000` Open-Source Progress Prize Strategy:** Either an "
        "early-December open-source release directly spun out of Track 1 OR one uncrowded high-pain "
        "unwrapping target (`9 um` `vc_wgraph` OOM / `8-9 um` `kollesis`), with zero collision "
        "against the listed open `ScrollPrize/villa` PRs.\n"
        "3. **Staged Compute & Falsification Schedule (`0 CU` -> `<= 30 CU` -> `100-800+ CU`):** "
        "Exact cloud offloading plan (`30 TB` Drive + `CPU-hm` + `G4` 96 GB Blackwell / `H100` / "
        "`A100`) and hard quantitative + visual Greek-stroke kill/go gates on `PHerc0846B` and "
        "`PHerc0211` before touching any GP-13 reserved top-third.\n"
        "4. **Top 3 Failure Modes That Could Sink Your Own Proposal** — and the cheapest decisive "
        "experiment to test each one first.\n\n"
        "---\n\n"
    )
    return header + brief_text.strip() + "\n"
