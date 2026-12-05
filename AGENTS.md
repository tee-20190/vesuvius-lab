# AGENTS.md: operating rules for `vesuvius-lab`

Our mission is to decipher every Herculaneum scroll and share reliable readings openly, so people everywhere can study the texts. Show the evidence for each reading and mark uncertain letters. Keep things simple and fast: a clean, modular, verification-first repository, with no process for its own sake. These rules were rewritten for readability on 4 December 2026. Every hard rule is kept, with one deliberate change: NOW.md, which replaces `CURRENT_STATE.md`, may run to 70 lines instead of 40. The startup files now live in this repository instead of on `D:`. The previous wording is in [docs/archive/AGENTS_2026-12-03.md](docs/archive/AGENTS_2026-12-03.md); if you find a rule there that this file lost, tell tee.

## 0. Start of every session

1. Read [README.md](README.md), then [NOW.md](NOW.md) (the current state and open decisions), then [research/FINDINGS.md](research/FINDINGS.md) (what we know, and what is ruled out). Read [PLAN.md](PLAN.md) before planning work, and [docs/FRONTIER_ARSENAL.md](docs/FRONTIER_ARSENAL.md) (private) before planning compute, councils, API batch jobs, Drive or CPU offloading, or Discord intelligence work.
2. The current focus is the $150K 3D Ink Detection Prize (deadline 10 January 2027), then the $20K Monthly Progress Prizes.
3. When you verify a result, a dead end, a blocker, a decision or a deliverable, record it in the same change: append one line to [research/ledger.jsonl](research/ledger.jsonl) (use `supersedes` to retire an entry it contradicts, or `corrects` to flag one point in an entry that otherwise stands), run `uv run python scripts/render_research_index.py`, and update NOW.md if the state changed. The change reaches `main` only through a pull request (section 2a).
4. The old state files on `D:` (`CURRENT_STATE.md`, `RESEARCH_INDEX.md`, `RESEARCH_LEDGER.jsonl`) are superseded. Do not write to them.
5. Ledger entries and documents marked `PRIVATE_INTERNAL`, and the documents built from them (NOW.md, PLAN.md, `research/`, `docs/`), never go into a public repository (such as `vesuvius-dec-open-source/`) or an external web chat. A public release is built from an explicit list of files.
6. Keep this file within 60 lines and NOW.md within 70. History belongs in the ledger, not in either.

## 1. Storage and hardware (non-negotiable)

- Code lives in `C:\dev\projects\active\vesuvius`: git-tracked, lightweight, no data and no weights.
- All data, Zarr caches, slices, outputs and checkpoints live in `D:\vesuvius_data` (set by `configs/storage.toml` or `VESUVIUS_DATA_DIR`). Small unmarked blind-reader folders (under 50 MB) may live in `C:\vesuvius_readers\` (NTFS, so sessions can be sandboxed), never inside the repository.
- Never install PyTorch or CUDA wheels, or download multi-GB volumes, onto `C:`.
- CPU PyTorch (`torch 2.10.0+cpu`, cp313) is unpacked in `D:\vesuvius_data\cache\uv_cpu_audit\archive-v0`. Wire it with `uv run vesuvius-lab torch-env` (it sets `PYTHONPATH`; nothing installed on `C:`, no `sys.path.insert`). Use it freely for parity checks, single-patch reads, unit checks and quick stress-bench slices.
- Heavy work (VC3D growth, multi-patch GPU reads, training) runs on Google Colab through `scripts/colab_pipeline/colab_driver.py`, streaming from `s3://vesuvius-challenge-open-data` (`us-east-1`, `--no-sign-request`).
- Colab GPUs: top tier only, `G4` (Blackwell 96 GB), `H100`, `A100-hm` or `A100`. On HTTP 503, retry at a measured pace; never fall back to `L4` or `T4`.
- No CPU work on GPU machines. Never run S3 crop-bank caching or VC3D growth on a GPU VM. Build compact `uint8`/`int8` shard banks and run growth on `CPU-hm` VMs (0.26 CU an hour) first, so GPUs run at 85% utilization or more.
- `colab-cli` 0.8.0: never pass `--high-mem` with `G4`, `H100` or `L4` (its `client.py:95` omits `G4` and `H100` from `HIGH_MEM_ONLY_ACCELERATORS`, which causes HTTP 400). Pass `--high-mem` only with `A100`, `T4` or `CPU`.
- When independent jobs are queued, fill up to 3 Colab Ultra slots at once rather than leave one idle: sequential WSL `colab_driver.py` calls, heartbeats every 7 minutes or less, SHA-256 checks before extracting or stopping, and no idle VMs.
- Run `uv run vesuvius-lab doctor` before any heavy job. Refuse to run if `C:` has under 15 GB free.

## 2. Keep the repository clean

- Promote working pipelines immediately: production code goes in `src/vesuvius_lab/` and `scripts/colab_pipeline/`. Never leave a recurring workflow in `D:\vesuvius_data\outputs\` or a temp folder.
- No `sys.path.insert` hacks and no vendored third-party packages. Manage dependencies in `pyproject.toml` with `uv`.
- Verify SHA-256 before stopping any Colab runtime. Always fetch grow and pipeline results through `colab_driver.py`, so every tarball is hash-checked before extraction or `colab stop`.

## 2a. Branches and GitHub

- `main` is the trunk. It always holds the current state and plan (NOW.md, PLAN.md), these rules and the current production code. Start every session in the shared checkout on `main`, and never switch that checkout's branch: run `git fetch origin` and `git status -sb`; if `main` is only behind `origin/main`, run `git merge --ff-only origin/main`; if it is ahead or has diverged, or the merge is refused, change nothing and tell tee. Do new work on a short-lived branch in a worktree made from GitHub's `main` (`git worktree add --no-track -b <agent>/<topic> .git/<agent>-worktrees/<topic> origin/main`), push it with `git push -u origin <agent>/<topic>`, and open a pull request from it.
- **Changes reach `main` only through a pull request** on `origin` (`tee-20190/vesuvius-lab`). Never push to `main`, and never merge or fast-forward a branch into it yourself, however small or urgent the change. GitHub does not enforce this here (a private repository on the free plan), so it holds only while every session keeps it. Before a pull request goes to tee, it gets an independent review from Codex, an Antigravity Gemini session or a separate Claude session (never the session that wrote it). Whoever ran the review posts it on the pull request, naming the model and the commit it read, and the author posts a response. Blocking findings are fixed, or accepted by tee as named exceptions, and anything pushed after the reviewed commit is reviewed again or listed on the pull request for tee.
- Checks before a pull request is reviewed or merged (`main` gets no merge commits and no history rewrites):
  - Documents only (`*.md`, plus `research/ledger.jsonl` and the generated `research/INDEX.md` and `docs/outputs-catalog.md`): `git diff --name-only`, `uv run --no-sync ruff check .`, and `uv run python scripts/render_research_index.py --check`. No pytest.
  - Code: the author runs `uv run ruff check .`, `uv run pytest tests/test_stage1_runner.py -q`, the targeted module tests, and the full `torch-env` `pytest -q` once on the branch tip. The auditor checks the diff, ruff, `test_stage1_runner.py` and the targeted tests, and reruns the full suite only for changes to shared core modules (`villa_reader.py`, `ct_sampling.py`, `diverse_models.py`) or real merge conflicts, never for a trivial rebase of unrelated files.
- A pull request merges only on tee's say-so, by tee or whoever tee names for it, with "Squash and merge". Never delete a branch, local or on `origin`, merged or not; once its pull request has merged, remove a worktree only with a plain `git worktree remove` (never `--force`), after `git status --ignored` there shows nothing worth keeping. A pull request stacked on another is moved onto `main` by its author once the parent merges: `git rebase --onto origin/main <parent's last commit>`, push with `--force-with-lease`, and retarget it to `main`. Afterwards the session that opened it fast-forwards `lead/v1-herculex-and-hunt` to `origin/main` and pushes it, never with force, for as long as tee keeps that mirror (no tracked script reads it), and reports a rejected push to tee.

## 3. Who does what

- **Gemini (Antigravity: Gemini 4 Carbon and Neon)** leads and, with **Codex (GPT-6.2 Astra)**, owns all engine code, Colab GPU pipelines, all training, optimizer, hyperparameter, data-loader and benchmark-gating code, stress diagnostics, and fast blind pack generation. Do not put Claude or other Anthropic models on PyTorch training, optimizer or data-loader code.
- **Codex** is also the adversarial auditor. It enforces the $150K firewall: the highest-z third of all 13 Grand Prize scrolls (at or above `z_holdout_min` in `configs/gp_top_third_holdout.json`, hash `5ba6f0d5`) stays untouched; PHerc1447's lower two thirds (`z < 16,198`) are open (the code opens them only when both `allow_gp_lower` and `allow_pherc1447_lower` are set); PHerc0841 is sealed as an internal holdout (the firewall's training check refuses it; evaluating it only once, at freeze, is a process rule the code does not count); the 5 tainted hard-negative checkpoints (`argus_v2_step800`, `r3_v2_step600`, `*_q4_*`) are banned from the $150K prize, and `ink3d_firewall.py` also bans `atlas-mini-h`, `argus-v3-ik-clean` and `ink_3d_dino_guided` and accepts only the teachers on its allow list. Codex verifies SHA-256 receipts, audits ML diffs, and runs the two-family blind release review before anything goes public.
- **Claude** builds non-ML geometry and open-source tools, synthesizes Discord intelligence, writes documents, and reads blind in isolated sessions under `C:\vesuvius_readers\`.
- **tee** decides the gates and relays between sessions.
- **The council** (`scripts/run_frontier_council.py`): before any Colab campaign of 25 CU or more, or any $20K Progress Prize build, run anonymized clean-room design and cross-examination until blind Claude and blind Codex each vote `CONVERGED_GO`.
- **Models for automated CLI calls:** by default Opus 5.5 at medium effort (`claude.exe --model opus --effort medium --tools ""`) and GPT-6.2 Sol at medium (`node.exe codex.js exec -m gpt-6.2-sol -c 'model_reasoning_effort="medium"'`). Gemini 4 Neon runs inside Antigravity subagents (`--seed-proposal`; no standalone `gemini` CLI). Fable, Astra and Carbon run from the CLI only with tee's explicit permission for that run (`--owner-approved-apex`), or through manual prompts (`emit-manual`).

## 4. Science and prize rules

- Never overclaim ink or letters. A candidate letter needs blind cross-model visual review (more than one model family), cross-scroll / depth-control validation with off-surface negative controls (as REVIEW.md requires), and prize-rule provenance: made entirely by program from the eligible CT volume, with no manual painting and no higher-resolution rescan data.
- Blind review has two tiers:
  1. Fast blind triage (`scripts/fast_blind_pack.py`): every lead that passes Gates 1 and 2 goes into a pack of about 22 to 26 linear greyscale panels, mixing candidates, matched reversed controls, tile-shuffled non-candidate controls, and PHerc0846B known-answer anchors, for blind review by two model families.
  2. Formal verification (`reader_pack_v2.py` and `blind_review.py`): only for candidates that passed fast blind consensus and are headed for a prize claim or a formal holdout benchmark.
- Every gate needs a known-answer derivation and a pass condition that can actually be reached. Never build a bench whose only possible outcomes are `HOLD` and `INCONCLUSIVE`.
- Never hide measured numbers behind sample-count floors nobody derived. Warn (`--report-all`, `support_warnings`) and print the real numbers.
- Every training run and benchmark logs a machine-readable receipt: resolved hyperparameters (learning rate, optimizer, loss, batch size, augmentation, seed), trainable and frozen parameter counts, dataset SHA-256, and raw uncensored metrics. Cross-check training diffs before spending GPU units.
- Freeze formal prize claims and final holdout evaluations. Never freeze exploratory search or model iteration.
