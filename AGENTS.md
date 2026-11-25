# AGENTS.md — Operating Contract (`vesuvius-lab`)

Our mission is to decipher every Herculaneum scroll and share reliable readings openly, so people everywhere can study the texts and use the recovered knowledge to benefit humanity. Show the evidence for each reading and mark uncertain letters.

Simplicity is king. Keep this repository clean, modular, and verification-first.

## 1. Storage & Hardware Rules (Non-Negotiable)
- **Code lives here:** `C:\dev\projects\active\vesuvius` (git-tracked, lightweight, zero data/weights).
- **ALL data, Zarr caches, slices, outputs, and checkpoints live in `D:\vesuvius_data`** (configured via `configs/storage.toml` or `VESUVIUS_DATA_DIR`).
- **Never install PyTorch / CUDA wheels or download multi-GB volumes onto `C:`.** Heavy 3D segmentation and ink-detection training runs on **Google Colab Pro+ Blackwell (95 GB VRAM)** streaming directly from `s3://vesuvius-challenge-open-data` (`us-east-1`, `--no-sign-request`) or caching to `D:\vesuvius_data`.
- Run `uv run vesuvius-lab doctor` before any new heavy job; refuse execution if `C:` drops below `15 GB` free.

## 2. Anti-Sprawl Repo Rules
- **No append-only `work/<dated_folder>/` sprawl.** Put reusable code in `src/vesuvius_lab/`, declarative run configs in `configs/`, tests in `tests/`, and throwaway experiment outputs strictly in `D:\vesuvius_data\outputs\<run_id>\`.
- **No `sys.path.insert` hacks and no vendored third-party packages.** Manage dependencies cleanly in `pyproject.toml` via `uv`.

## 2a. Branches
- **`main` is the trunk.** It always holds the current plan (`DIRECTION.md`), this contract and the current code. Start every session on `main`.
- **Never switch the shared checkout's branch.** Do your work on a short-lived branch in your own worktree (the tool's "new worktree" option, or `git worktree add -b <agent>/<topic> .git/<agent>-worktrees/<topic> main`).
- **Only the lead fast-forwards `main`,** after the full test suite passes on the branch. No merge commits and no history rewrites on `main`.
- `lead/v1-herculex-and-hunt` is a second name for the same commit, kept only until the Colab scripts that name it are retired.

## 3. Multi-Model Division of Labor
- **Claude Code (`Opus` / `Fable`):** Direction and primary builder (user decision 2026-11-23) — owns the plan of record in `DIRECTION.md` and assigns its steps; clean Python/PyTorch modules, CPU benchmarks, Colab pipelines, VC3D/surface-unwrapping integration, and automated unit tests on branches.
- **Codex (`GPT-6.2 Astra` / `critic`):** Adversarial auditor — enforces cross-scroll holdout integrity, checks SHA-256 `FREEZE.json` before evaluating held-out scrolls, hunts data leakage / memorized letter hallucinations, verifies prize-rule compliance.
- **Antigravity (`Gemini 4 Neon` / `Carbon`):** Reconnaissance and GPU execution — web/ecosystem reconnaissance (`ScrollPrize/villa`, `scrollprize.org`, Discord/blog breakthroughs), the Colab runs that `DIRECTION.md` specifies, 3D/slice visual inspection, and interactive web viewer builds. It sees labels and predictions, so it is never a blind reader (user decision 2026-11-23).
- **ChatGPT Web (`GPT-6 Pro`):** Repo-blind outside reviewer for experimental design and papyrological sanity checks.
- **Blind readers:** fresh isolated sessions, one per model family, that receive only the issued review ZIP and pass a canary bundle first. No working session above is ever blind.

## 4. Scientific & Prize Honesty Rules
- **Never overclaim ink or letters.** Carbonized papyrus fiber noise and crackle routinely fool eyes and models (pareidolia). Candidate letters must pass **blind cross-model visual review** + **cross-scroll generalization validation** + **prize-rule provenance** (100% programmatic from CT volume, zero manual painting/interpolation).
- Every held-out scroll benchmark requires a SHA-256 `FREEZE.json` committed *before* scoring.

## 5. Measure Before You Freeze
- **Use the upstream tool as designed before rebuilding it.** Read what a dependency already ships (HerculeX: written-face detection, published-mesh bench, spot rebuild and depth sweep) and measure against it before writing a replacement.
- **Nothing is frozen until it has run.** A runner is sealed only after its entry point has finished one end-to-end run on a synthetic fixture, through to the final verdict, inside the test suite.
- **Every gate carries its derivation:** what the reference itself scores, and what a label-only or geometry-only null scores.
- **No GPU run that cannot pass.** Before a registered run, compute every bound that needs no inference (`scripts/u5_coverage_ceiling.py` is the pattern) and do not launch a run whose outcome geometry already decides.
- **Freeze claims, not exploration.** Exploratory work is labelled exploratory, lives in `D:\vesuvius_data\outputs\`, and never moves a frozen threshold.
