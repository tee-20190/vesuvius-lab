# AGENTS.md — Operating Contract (`vesuvius-lab`)

Simplicity is king. Keep this repository clean, modular, and verification-first.

## 1. Storage & Hardware Rules (Non-Negotiable)
- **Code lives here:** `C:\dev\projects\active\vesuvius` (git-tracked, lightweight, zero data/weights).
- **ALL data, Zarr caches, slices, outputs, and checkpoints live in `D:\vesuvius_data`** (configured via `configs/storage.toml` or `VESUVIUS_DATA_DIR`).
- **Never install PyTorch / CUDA wheels or download multi-GB volumes onto `C:`.** Heavy 3D segmentation and ink-detection training runs on **Google Colab Pro+ Blackwell (95 GB VRAM)** streaming directly from `s3://vesuvius-challenge-open-data` (`us-east-1`, `--no-sign-request`) or caching to `D:\vesuvius_data`.
- Run `uv run vesuvius-lab doctor` before any new heavy job; refuse execution if `C:` drops below `15 GB` free.

## 2. Anti-Sprawl Repo Rules
- **No append-only `work/<dated_folder>/` sprawl.** Put reusable code in `src/vesuvius_lab/`, declarative run configs in `configs/`, tests in `tests/`, and throwaway experiment outputs strictly in `D:\vesuvius_data\outputs\<run_id>\`.
- **No `sys.path.insert` hacks and no vendored third-party packages.** Manage dependencies cleanly in `pyproject.toml` via `uv`.

## 3. Multi-Model Division of Labor
- **Claude Code (`Opus` / `Fable`):** Primary builder — clean Python/PyTorch modules, Colab Blackwell training pipelines, VC3D/surface-unwrapping integration, and automated unit tests on branches.
- **Codex (`GPT-6.2 Astra` / `critic`):** Adversarial auditor — enforces cross-scroll holdout integrity, checks SHA-256 `FREEZE.json` before evaluating held-out scrolls, hunts data leakage / memorized letter hallucinations, verifies prize-rule compliance.
- **Antigravity (`Gemini 4 Neon` / `Carbon`):** Web/ecosystem reconnaissance (`ScrollPrize/villa`, `scrollprize.org`, Discord/blog breakthroughs), 3D/slice visual inspection, canary-tested blind visual review of candidate ink renders, and interactive web viewer builds.
- **ChatGPT Web (`GPT-6 Pro`):** Repo-blind outside reviewer for experimental design and papyrological sanity checks.

## 4. Scientific & Prize Honesty Rules
- **Never overclaim ink or letters.** Carbonized papyrus fiber noise and crackle routinely fool eyes and models (pareidolia). Candidate letters must pass **blind cross-model visual review** + **cross-scroll generalization validation** + **prize-rule provenance** (100% programmatic from CT volume, zero manual painting/interpolation).
- Every held-out scroll benchmark requires a SHA-256 `FREEZE.json` committed *before* scoring.
