# AGENTS.md / CLAUDE.md

Evergreen governance for all agents (Antigravity, Claude, Codex) in `vesuvius-lab` (`C:\dev\projects\active\vesuvius`). `AGENTS.md` and `CLAUDE.md` are maintained byte-identical.

## 1. Irreversible Boundaries & Human Authority

- **Privacy & secrets:** This repository and its research notes are private. Never leak secrets, credentials, tokens, cookies, or private project files into public repositories or external chats.
- **Owner confirmation:** Require explicit human owner confirmation before any public release, external post/message, `git push`, spend, or irreversible deletion.
- **Live override & honesty:** The owner's live instruction in chat overrides any document in this repository. Never fabricate, hand-draw, or overclaim scroll readings.

## 2. Firewall, Evaluation Integrity & Provenance

- **Sealed holdouts:** Enforce `src/vesuvius_lab/ink3d_firewall.py` on every run. Never access `PHerc0841`, `C:\dev\review_*`, or `D:\blind_reviews\*`.
- **Reserved & control splits:** Keep GP-13 top-third regions (`configs/gp_top_third_holdout.json`, 32-vx moat) and blind controls (`PHerc0846B`, `PHerc0211`, `PHerc0306B`) strictly out of training.
- **Hash-bound provenance:** Pin released checkpoints and inference configs via `WEIGHTS.json` and `ALLOWED_150K_TEACHER_SHAS`; always load checkpoints with `weights_only=True`.

## 3. Compute Discipline & Blind Visual Review

- **0-CU falsification first:** Before launching any Colab GPU VM, pass `0-CU` CPU/physics falsification and pre-register a pass/kill bar in `research/ledger.jsonl`.
- **Colab execution & staging:** Launch Colab jobs via WSL `Ubuntu-22.04` `/home/tee-/.local/bin/colab` with `MSYS_NO_PATHCONV=1`; stage bulk archives on `CPU-hm` in `< 3.5 GiB` / `64 MiB`-chunk SHA-256-verified parts.
- **Blind visual review gate:** Require opposite-vendor isolated blind review (`SHIP` / `REVISE` / `DROP`) on `>= 512 px` multi-letter panels mixed with seamless matched null/control regions (no tile-shuffled controls).

## 4. Engineering, Git, Storage & Documentation Hygiene

- **Single-branch-owner git law:** One owner per branch; changes reach `main` via reviewed PRs only. Re-read files before editing, never revert unrelated dirty changes, and never destructively prune branches or worktrees.
- **Sequential & isolated pytest:** Run pytest sequentially (`-n0`); run `tests/test_stage1_runner.py` and `tests/test_torch_*.py` in isolated invocations via `uv run vesuvius-lab torch-env`.
- **Windows script discipline:** Prefer file-based scripts (PowerShell syntax, no apostrophe bash heredocs) and never pass `python -I`, which strips unpacked `D:\` torch `PYTHONPATH`.
- **Storage & dirty-bit guards:** Keep `C:\ >= 40 GiB` free (no multi-GB weights/datasets on `C:\`). Route data to `D:\vesuvius_data` (`FAT32`, `< 4 GiB` max single file, no symlinks/ACLs) and verify `fsutil dirty query D:` reports `NOT Dirty` before writing to `D:\`.
- **Anti-orphan docs rule:** Keep durable specs, strategy memos, and audits inside `<repo>/docs/` rather than orphaned in scratch, brain, or Downloads folders.

## 5. Context Map (Single Source of Truth for Mutable State)

All fast-changing experiment results, PR states, CU budgets, and milestone dates live **exclusively** in `NOW.md` and `research/ledger.jsonl` (never here):

- **[NOW.md](NOW.md)** — Live tactical status, active blockers, PR states, CU budgets, and milestone ladder (read at startup; update in place).
- **[research/ledger.jsonl](research/ledger.jsonl)** — Append-only experimental history rendered into [research/INDEX.md](research/INDEX.md) and summarized in [research/FINDINGS.md](research/FINDINGS.md).
- **[DIRECTION.md](DIRECTION.md)** — Broad, long-term mission and scientific compass (rarely changes).
- **[docs/](docs/)** — Deep reference (`prize-rules.md`, `code-map.md`, `data-map.md`, `RESEARCH_INDEX.md`, `research/`, `strategy/`).
