"""Unit tests for vesuvius_lab.frontier_council (stdlib-only, zero torch)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from vesuvius_lab.frontier_council import (
    CouncilConfig,
    assert_cli_model_allowed,
    build_manual_apex_prompt,
    run_automated_council,
    run_codex_cli,
    scrub_vendor_markers,
    stage_anonymized_round,
)


@pytest.mark.parametrize(
    "apex_model",
    ["fable", "claude-fable-5-2", "gpt-6.2-astra", "ASTRA", "gemini-4-carbon", "Carbon"],
)
def test_apex_models_blocked_by_default_but_allowed_with_owner_permission(apex_model: str) -> None:
    with pytest.raises(ValueError, match="owner permission"):
        assert_cli_model_allowed(apex_model, allow_apex_cli=False)
    assert_cli_model_allowed(apex_model, allow_apex_cli=True)


@pytest.mark.parametrize("implicit_alias", ["auto", "default"])
def test_implicit_aliases_always_rejected(implicit_alias: str) -> None:
    with pytest.raises(ValueError, match="disallowed"):
        assert_cli_model_allowed(implicit_alias, allow_apex_cli=False)
    with pytest.raises(ValueError, match="disallowed"):
        assert_cli_model_allowed(implicit_alias, allow_apex_cli=True)


@pytest.mark.parametrize("allowed", ["opus", "claude-opus-5-5", "gpt-6.2-sol", "gemini-4-neon"])
def test_allowed_medium_cli_models_pass(allowed: str) -> None:
    assert_cli_model_allowed(allowed)


def test_scrub_vendor_markers_and_stage_anonymized_round(tmp_path: Path) -> None:
    cleaned = scrub_vendor_markers(
        "Claude Fable 5.2, Opus, gpt-6.2-astra, Gemini-2.5-pro, and gemini-4-carbon are hidden."
    )
    for leaked in ("Fable", "Opus", "astra", "carbon", "gpt-6.2", "gemini", "2.5-pro"):
        assert leaked.lower() not in cleaned.lower()
    assert "[REDACTED_MODEL]" in cleaned

    chem = scrub_vendor_markers(
        "Detect carbon ink, amorphous carbon pigment, carbon-based relief, and NEON SIMD."
    )
    for preserved in ("carbon ink", "amorphous carbon", "carbon-based", "NEON SIMD"):
        assert preserved in chem
    assert "[REDACTED_MODEL]" not in chem
    assert "[REDACTED_MODEL]" in scrub_vendor_markers("carbon inkjet is not preserved.")

    council_dir = tmp_path / "council"
    readers_root = tmp_path / "readers"
    staged = stage_anonymized_round(
        council_slug="test_slug",
        round_num=2,
        brief_text="# Brief\nFacts only.",
        proposals_by_author={
            "claude": "Claude proposes DINOVOL + 3D UNet.",
            "codex": "OpenAI Codex proposes IR-aligned supervision.",
            "gemini": "Gemini proposes multi-scale foliation.",
        },
        reviewers=["claude", "codex"],
        council_dir=council_dir,
        readers_root=readers_root,
    )
    assert set(staged["staged_dirs"].keys()) == {"claude", "codex"}
    anon_text = (staged["staged_dirs"]["claude"] / "ANONYMIZED_PROPOSALS.md").read_text(
        encoding="utf-8"
    )
    assert "Proposal Alpha" in anon_text
    assert "Proposal Beta" in anon_text
    assert "Proposal Gamma" in anon_text
    assert "OpenAI" not in anon_text
    assert "Claude" not in anon_text
    assert "Gemini" not in anon_text
    assert (council_dir / "author_map_round_2.json").is_file()


def test_automated_council_requires_both_claude_and_codex_go(tmp_path: Path) -> None:
    brief = tmp_path / "BRIEF.md"
    brief.write_text("# Problem\nSolve 3D ink.", encoding="utf-8")
    council_dir = tmp_path / "out"
    calls = {"claude": 0, "codex": 0}
    seen_round2_prompts: list[str] = []

    def fake_claude(prompt: str, clean_dir: Path) -> dict:
        calls["claude"] += 1
        if calls["claude"] == 1:
            assert "Solve 3D ink." in prompt
            return {"ok": True, "text": "Proposal from reviewer 1"}
        if calls["claude"] == 2:
            seen_round2_prompts.append(prompt)
        return {
            "ok": True,
            "text": json.dumps(
                {
                    "verdict": "CONVERGED_GO",
                    "rationale": "Solid physics.",
                    "fatal_flaws_found": [],
                    "synthesized_plan_3d_ink": "DINOVOL ps256 -> 3D UNet",
                    "synthesized_plan_20k_progress": "Open-source release",
                    "falsification_gates": ["PHerc0846B strokes"],
                    "estimated_cu": 120,
                }
            ),
        }

    def fake_codex(prompt: str, clean_dir: Path) -> dict:
        calls["codex"] += 1
        if calls["codex"] == 1:
            assert "Solve 3D ink." in prompt
            return {"ok": True, "text": "Proposal from reviewer 2"}
        # Iterate in round 2, converge in round 3
        verdict = "ITERATE" if calls["codex"] == 2 else "CONVERGED_GO"
        return {
            "ok": True,
            "text": json.dumps(
                {
                    "verdict": verdict,
                    "rationale": "Need bleed check" if verdict == "ITERATE" else "Ready",
                    "fatal_flaws_found": [],
                    "synthesized_plan_3d_ink": "DINOVOL ps256 -> 3D UNet + anti-bleed",
                    "synthesized_plan_20k_progress": "Open-source release",
                    "falsification_gates": ["PHerc0846B strokes", "PHerc0211 bleed < 0.1"],
                    "estimated_cu": 150,
                }
            ),
        }

    cfg = CouncilConfig(max_rounds=3, include_gemini=False, readers_root=tmp_path / "readers")
    res = run_automated_council(
        council_dir=council_dir,
        brief_path=brief,
        council_slug="unit_test",
        config=cfg,
        runners={"claude": fake_claude, "codex": fake_codex},
        seed_proposals={"gemini": "Gemini seeded multi-scale carbon ink proposal"},
    )
    assert res["converged"] is True
    assert res["rounds_completed"] == 3
    assert (council_dir / "COUNCIL_SUMMARY.json").is_file()
    assert (council_dir / "round1_gemini.md").is_file()
    assert seen_round2_prompts
    assert "Proposal Gamma" in seen_round2_prompts[0]
    assert "carbon ink" in seen_round2_prompts[0]
    assert "Gemini" not in seen_round2_prompts[0]

    with pytest.raises(ValueError, match="collides with active reviewer"):
        run_automated_council(
            council_dir=council_dir,
            brief_path=brief,
            council_slug="unit_test_collide",
            config=cfg,
            runners={"claude": fake_claude, "codex": fake_codex},
            seed_proposals={"Claude": "Colliding seed"},
        )

    manual = build_manual_apex_prompt(brief.read_text(encoding="utf-8"))
    assert "Do NOT mention your model name" in manual
    assert "Solve 3D ink." in manual


def test_run_codex_cli_disables_plugins_and_memories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured_cmd: list[str] = []

    class DummyCompleted:
        returncode = 0
        stdout = ""
        stderr = ""

    def fake_run(cmd: list[str], **kwargs: object) -> DummyCompleted:
        captured_cmd.extend(cmd)
        out_idx = cmd.index("-o") + 1
        Path(cmd[out_idx]).write_text("cleanroom reply", encoding="utf-8")
        return DummyCompleted()

    monkeypatch.setattr("vesuvius_lab.frontier_council.subprocess.run", fake_run)
    res = run_codex_cli("Inspect brief", tmp_path)
    assert res["ok"] is True
    assert res["text"] == "cleanroom reply"
    for flag in ("--ignore-user-config", "--ignore-rules", "--ephemeral"):
        assert flag in captured_cmd
    disable_pairs = [
        (captured_cmd[i], captured_cmd[i + 1])
        for i in range(len(captured_cmd) - 1)
        if captured_cmd[i] == "--disable"
    ]
    assert ("--disable", "plugins") in disable_pairs
    assert ("--disable", "memories") in disable_pairs

