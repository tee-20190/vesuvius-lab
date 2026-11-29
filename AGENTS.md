# AGENTS.md — Operating Contract (`vesuvius-lab`)

Our mission is to decipher every Herculaneum scroll and share reliable readings openly, so people everywhere can study the texts and use the recovered knowledge to benefit humanity. Show the evidence for each reading and mark uncertain letters.

Simplicity and execution velocity are king. Keep this repository clean, modular, verification-first, and free of self-imposed bureaucracy.

## 1. Storage & Hardware Rules (Non-Negotiable)
- **Code lives here:** `C:\dev\projects\active\vesuvius` (git-tracked, lightweight, zero data/weights).
- **ALL data, Zarr caches, slices, outputs, and checkpoints live in `D:\vesuvius_data`** (configured via `configs/storage.toml` or `VESUVIUS_DATA_DIR`). Tiny unmarked blind-reader folders (<50 MB) may live on NTFS `C:\vesuvius_readers\` for cross-agent sandboxing, never inside the repo.
- **Never install PyTorch / CUDA wheels or download multi-GB volumes onto `C:`.**
- **Local CPU PyTorch is enabled from `D:` cache:** `torch 2.10.0+cpu` (cp313) lives unpacked in `D:\vesuvius_data\cache\uv_cpu_audit\archive-v0`. Wire it cleanly via `uv run vesuvius-lab torch-env` (sets `PYTHONPATH`; zero `C:` installation, zero `sys.path.insert`). Use it freely for parity checks, single-patch reads, unit verification, and fast stress-bench slices.
- **Heavy VC3D growth, multi-patch GPU reads, and training run on Google Colab Pro+** (`scripts/colab_pipeline/colab_driver.py`), streaming directly from `s3://vesuvius-challenge-open-data` (`us-east-1`, `--no-sign-request`).
- **Colab Ultra Max-Velocity Policy:**
  - Always prioritize top-tier Colab Ultra GPUs FIRST (**`A100` / `H100` / `Blackwell` [highest available] -> `G4` -> `L4` -> `T4-hm` -> `T4`**) — optimize for wall-clock velocity over penny-pinching CU when surplus CU is available.
  - Saturate up to 3 concurrent Colab Ultra slots whenever independent jobs are queued (sequential WSL `colab_driver.py` calls, `<= 7`-min heartbeats, SHA-256 verification before extract/stop, `0` idle VMs).
  - Offload heavy reads, evals, and training off local CPU to top-tier Colab GPUs.
- Run `uv run vesuvius-lab doctor` before any heavy job; refuse execution if `C:` drops below `15 GB` free.

## 2. Anti-Sprawl Repo Rules
- **Promote working pipelines immediately.** Production code lives in `src/vesuvius_lab/` (`villa_reader.py`, `surface_growth.py`, `fast_blind.py`, `stress_bench.py`) and `scripts/colab_pipeline/` — never leave recurring workflows trapped in `D:\vesuvius_data\outputs\` or `%TEMP%` scratchpads.
- **No `sys.path.insert` hacks and no vendored third-party packages.** Manage dependencies cleanly in `pyproject.toml` via `uv`.
- **Verify SHA-256 before stopping any Colab runtime.** Always use `scripts/colab_pipeline/colab_driver.py` for grow/pipeline fetches so every downloaded tarball is hash-verified before extraction or `colab stop`.

## 2a. Branches
- **`main` is the trunk.** It always holds the current plan (`DIRECTION.md`), this contract, and current production code. Start every session on `main`.
- **Never switch the shared checkout's branch.** Do work on a short-lived branch in a git worktree (`git worktree add -b <agent>/<topic> .git/<agent>-worktrees/<topic> main`).
- **Fast-forward `main` only after full `pytest` and `ruff check .` pass** on the exact branch tip. No merge commits and no history rewrites on `main`.
- `lead/v1-herculex-and-hunt` tracks `main` only until legacy Colab scripts referencing it are retired.

## 3. Multi-Model Division of Labor
- **Primary Engine & ML/Detector Builders (`Antigravity` / `Gemini 4 Neon` and `Codex` / `GPT-6.2 Astra`):** Own all engine code, Track B VC3D scroll unwrapping campaigns, Colab GPU pipelines, **all Track A PyTorch detector R&D/training/hyperparameter & loss code**, stress diagnostics, and fast blind pack generation. Ship working code and real scroll coverage; never stall execution on unrequested ceremony or doc churn. **Do not put Claude/Anthropic models in the loop on ML training code, optimizer/hyperparameter configs, data loaders, or benchmark gating logic** (avoids frontier-ML guardrail friction and conservative deadlock loops observed in repo history).
- **Adversarial Auditor (`Codex` / `GPT-6.2 Astra`):** Enforces holdout integrity (`PHerc1447` sealed; `PHerc0841` reserved for final quantitative evaluation), verifies SHA-256 `FREEZE.json` on formal benchmarks/prize claims, audits model-authored ML diffs for silent hyperparameter/config drift or accidental weight freezing, hunts data leakage and pareidolia, and verifies prize-rule compliance.
- **Blind Visual Readers (Multi-Family — `Claude`, `Codex`, `Gemini`):** Fresh isolated sessions, one per distinct model family, receiving ONLY an unmarked reader folder (`C:\vesuvius_readers\<pack_id>\reader_*`) with zero access to keys, code, or repo state. **Claude's active project role is strictly isolated blind visual reading** (proven calibrated 4/4 on `PHerc0846B` with 0 false `3`s in Wave 1; skepticism is an asset when sandboxed to images) and optional read-only critique. Working sessions are never blind.
- **Repo-Blind Reviewer (`ChatGPT Web` / `GPT-6 Pro`):** Experimental design and papyrological sanity checks.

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
