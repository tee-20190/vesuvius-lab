# AGENTS.md — Operating Contract (`vesuvius-lab`)

Our mission is to decipher every Herculaneum scroll and share reliable readings openly, so people everywhere can study the texts and use the recovered knowledge to benefit humanity. Show the evidence for each reading and mark uncertain letters.

Simplicity and execution velocity are king. Keep this repository clean, modular, verification-first, and free of self-imposed bureaucracy.

## 1. Storage & Hardware Rules (Non-Negotiable)
- **Code lives here:** `C:\dev\projects\active\vesuvius` (git-tracked, lightweight, zero data/weights).
- **ALL data, Zarr caches, slices, outputs, and checkpoints live in `D:\vesuvius_data`** (configured via `configs/storage.toml` or `VESUVIUS_DATA_DIR`). Tiny unmarked blind-reader folders (<50 MB) may live on NTFS `C:\vesuvius_readers\` for cross-agent sandboxing, never inside the repo.
- **Never install PyTorch / CUDA wheels or download multi-GB volumes onto `C:`.**
- **Local CPU PyTorch is enabled from `D:` cache:** `torch 2.10.0+cpu` (cp313) lives unpacked in `D:\vesuvius_data\cache\uv_cpu_audit\archive-v0`. Wire it cleanly via `uv run vesuvius-lab torch-env` (sets `PYTHONPATH`; zero `C:` installation, zero `sys.path.insert`). Use it freely for parity checks, single-patch reads, unit verification, and fast stress-bench slices.
- **Heavy VC3D growth, multi-patch GPU reads, and training run on Google Colab Pro+** (`scripts/colab_pipeline/colab_driver.py`), streaming directly from `s3://vesuvius-challenge-open-data` (`us-east-1`, `--no-sign-request`).
- **Colab Ultra Top-Tier GPU & Off-GPU Staging Policy (Non-Negotiable):**
  - **Top-Tier GPU Mandate:** Always run GPU training/inference strictly on top-tier Colab Ultra GPUs (**`G4` Blackwell 96GB / `H100` / `A100-hm` / `A100` ONLY**) — run paced retries on HTTP 503 rather than falling back to `L4` or `T4`.
  - **Zero CPU Work on GPU VMs:** **NEVER** run CPU S3 crop-bank caching or CPU VC3D growth on GPU VMs — always pre-build compact `uint8/int8` shard banks and run VC3D growth on `0.26 CU/hr` **`CPU-hm`** VMs first, so top-tier GPUs run at `>= 85%` pure GPU utilization.
  - **`colab-cli 0.7.4` `--high-mem` guard:** **NEVER pass `--high-mem` on `G4` (95 GB Blackwell), `H100`, or `L4`** (`colab_cli/client.py:92` omits `G4`/`H100` from `HIGH_MEM_ONLY_ACCELERATORS`, causing spurious HTTP 400); pass `--high-mem` ONLY on `A100`, `T4`, or `CPU`.
  - Saturate up to 3 concurrent Colab Ultra slots whenever independent jobs are queued (sequential WSL `colab_driver.py` calls, `<= 7`-min heartbeats, SHA-256 verification before extract/stop, `0` idle VMs).
- Run `uv run vesuvius-lab doctor` before any heavy job; refuse execution if `C:` drops below `15 GB` free.

## 2. Anti-Sprawl Repo Rules
- **Promote working pipelines immediately.** Production code lives in `src/vesuvius_lab/` (`villa_reader.py`, `surface_growth.py`, `fast_blind.py`, `stress_bench.py`) and `scripts/colab_pipeline/` — never leave recurring workflows trapped in `D:\vesuvius_data\outputs\` or `%TEMP%` scratchpads.
- **No `sys.path.insert` hacks and no vendored third-party packages.** Manage dependencies cleanly in `pyproject.toml` via `uv`.
- **Verify SHA-256 before stopping any Colab runtime.** Always use `scripts/colab_pipeline/colab_driver.py` for grow/pipeline fetches so every downloaded tarball is hash-verified before extraction or `colab stop`.

## 2a. Branches & GitHub Maintenance
- **`main` is the trunk.** It always holds the current plan (`DIRECTION.md`), this contract, and current production code. Start every session on `main`.
- **Never switch the shared checkout's branch.** Do work on a short-lived branch in a git worktree (`git worktree add -b <agent>/<topic> .git/<agent>-worktrees/<topic> main`).
- **Smart Tiered `pytest` & `ruff` Gate (no merge commits, no history rewrites on `main`):**
  - **Docs-only PRs** (`*.md` only, `0` `.py`/`.toml` files): `git diff --name-only` + `uv run --no-sync ruff check .` ONLY (`0` pytest runs).
  - **Code PRs:** Author runs `uv run ruff check .` + lazy-torch `uv run pytest tests/test_stage1_runner.py -q` + targeted module tests + full `torch-env pytest -q` once on the branch tip. `auditor` verifies diff/AST + `ruff` + lazy-torch `test_stage1_runner.py` + targeted module tests, re-running the full suite ONLY when touching shared core modules (`villa_reader.py`, `ct_sampling.py`, `diverse_models.py`) or resolving real merge conflicts — NEVER for trivial file-disjoint linear rebases.
- **Sync GitHub immediately & clean up (`0` drift at closeout):** Immediately after every audited fast-forward merge onto `main`, fast-forward `lead/v1-herculex-and-hunt` to `main` (until legacy Colab scripts referencing it are retired), push BOTH `main` and `lead/v1-herculex-and-hunt` to `origin` (`tee-20190/vesuvius-lab`), and immediately remove merged worktrees and short-lived branches.

## 3. Multi-Model Division of Labor & Blind Convergence Council
- **Primary Engine & ML/Detector Builders (`Antigravity` / `Gemini 4 Carbon & Neon` and `Codex` / `GPT-6.2 Astra`):** Own all engine code, Colab GPU pipelines, **all Track A PyTorch training/optimizer/hyperparameter/dataloader & benchmark gating code**, stress diagnostics, and fast blind pack generation. **Do not put Claude/Anthropic models in the loop on PyTorch training/optimizer/dataloader code** (avoids frontier-ML guardrail friction observed in repo history).
- **Multi-Round Blind Convergence Council (`Claude Fable 5.2 / Opus 5.5` + `Codex GPT-6.2 Astra` + `Gemini 4 Carbon`):** Before any major Colab campaign (`>= 25 CU`) or `$20K` Monthly Progress Prize build, run anonymized clean-room divergent design + cross-examination rounds via local `claude.exe` (`--safe-mode --restricted`) and `codex exec` (`-s read-only --ephemeral`) until **both** blind `Claude` and blind `Codex` independently vote **`CONVERGED_GO`** on the spec and falsification gate. `Claude` also contributes non-ML geometry/open-source tooling (`$20K` Progress), Discord synthesis, and isolated blind visual reading (`C:\vesuvius_readers\`, proven 4/4 calibrated, 0/184 FP).
- **Adversarial Auditor (`Codex` / `GPT-6.2 Astra`):** Enforces `$150K` 3D Ink reserved-third firewall (`configs/gp_top_third_holdout.json` `5ba6f0d5`: highest-z third `>= z_holdout_min` strictly untouched across all 13 GP scrolls; `PHerc1447` lower 2/3 `z < 16,198` open; `PHerc0841` 100% sealed internal holdout; 5 GP-tainted HN checkpoints `argus_v2_step800`/`r3_v2_step600`/`*_q4_*` banned from `$150K 3D Ink`), verifies SHA-256 receipts, audits ML diffs, and enforces the 2-Family Blind Release Firewall before any public push.

## 4. Scientific, Prize, & Anti-Bureaucracy Rules
- **Never overclaim ink or letters.** Candidate letters must pass **blind cross-model visual review** + **cross-scroll / depth-control validation** + **prize-rule provenance** (100% programmatic from the eligible CT volume, zero manual painting, zero higher-resolution rescan data).
- **Two-tier blind review (no keyholder deadlock):**
  1. **Exploratory Fast Blind Triage (`scripts/fast_blind_pack.py`):** Every lead passing Gate 1 + Gate 2 goes straight into a ~22–26-panel linear grayscale pack mixing candidates, matched reversed + non-candidate tile-shuffled controls (preventing histogram pairing), and `PHerc0846B` known-answer positive anchors for immediate 2-family blind review.
  2. **Formal Prize Verification (`reader_pack_v2.py` + `blind_review.py`):** Reserved strictly for candidates that pass Fast Blind consensus and are headed for a prize claim or formal holdout benchmark.
- **No uncalibrated walls, silent drift, or `HOLD`-only traps:**
  - Every gate must carry a known-answer derivation and a reachable pass condition. Never build a bench whose only possible outcomes are `HOLD` and `INCONCLUSIVE`.
  - Never censor measured metrics behind underived sample-count floors — warn explicitly (`--report-all` / `support_warnings`) and print the real numbers.
  - **Anti-silent-drift training receipts (applies to every model):** Every Track A training run and benchmark must log a machine-readable receipt with exact resolved hyperparameters (`lr`, optimizer, loss, batch size, augmentation, seed, trainable vs. frozen parameter counts, dataset SHA-256, and raw un-censored metrics). Cross-check training diffs before spending GPU CU.
  - **Freeze formal prize claims and final holdout evaluations, NEVER exploratory search or model iteration.**
- **3-File Startup Contract, Arsenal Reference & Persistent Memory (Keep `AGENTS.md <= 60` lines, `CURRENT_STATE.md <= 40` lines):** Active dual focus = **`$150K` 3D Ink (`2027-01-10`) + `$20K` Monthly Progress Prizes**. Every fresh session reads (1) `AGENTS.md`, (2) `D:\vesuvius_data\outputs\RESEARCH_INDEX.md`, and (3) `D:\vesuvius_data\outputs\CURRENT_STATE.md` at Step 0; consult **`docs/FRONTIER_ARSENAL.md`** (`PRIVATE_INTERNAL`) whenever planning compute, CLI multi-agent councils, `$400/mo` API credit batch jobs, `30 TB` Drive / `CPU-hm` offloading, or sanctioned Discord intelligence ingestion. Immediately upon verifying any experiment, falsified dead end, breakthrough, blocker, or deliverable, append to `D:\vesuvius_data\outputs\RESEARCH_LEDGER.jsonl` and re-run `uv run python D:\vesuvius_data\outputs\render_research_index.py`; overwrite `D:\vesuvius_data\outputs\CURRENT_STATE.md` in place at closeout. Entries tagged `PRIVATE_INTERNAL` must NEVER enter public repositories (`vesuvius-dec-open-source/`) or external web chats.
