# Claude Projects (Beta) Live Inspection, Capabilities Guide & Vesuvius Coordinator Handoff

> **Updated:** `2026-12-05 11:21 EST` (after live signed-in inspection of `https://claude.ai/cowork/projects` and `https://claude.ai/code/project/chan_011zWEGXHrqk2a28p6CivdKD`)
> **Repo Trunk (`main` == `lead/v1-herculex-and-hunt` == `origin`):** `27f2309` (`0` drift; `ruff` = `0`; lazy-torch `60/60` PASS; `0` active Colab VMs yet; `D:\vesuvius_data` mounted & accessible)

---

## 1. What Claude `Projects (beta)` Are & What They Can (and Cannot) Do

Verified from both Anthropic's 2026 documentation and live inspection of your signed-in **`tee · Ultra`** workspace (`https://claude.ai/cowork/projects` and `https://claude.ai/code/project/...`):

### Observed UI & Architecture (`Claude` / `Code` Unified Projects Beta)
- **Top-Level Navigation:** Left sidebar provides `New`, `Search`, `Projects`, `Artifacts`, `Scheduled`, `Design`, `Plugins`, `More`, plus `Pinned` projects and `Recents`; top-left mode toggle switches between **`Claude`** (Chat/Cowork) and **`Code`**. All 5 of your Projects open into `/code/project/<chan_id>`.
- **Inside a Project Workspace:**
  - **Center Pane — Coordinator Chat (`Fable 5.2`):** A persistent project-lead session (`Ask Claude...`). You feed high-level goals or task batches; it scopes work, decides what to answer inline vs. delegate, spawns parallel worker threads, tracks GitHub PRs, and flags blockers.
  - **Right Pane — `Threads` & `Context` Tabs:**
    - **`Threads` tab:** Shows an **Artifacts carousel** at top followed by status buckets: **`Waiting on you`** (human approval/unblock queue), **`Working`** (active green badge), **`Idle`**, and **`Resolved`**.
    - **`Context` tab & `Project settings` (gear):** Holds static **Project Instructions (`<= 16,000` chars)** inherited by every thread, shared dynamic **Project Memory**, project files/knowledge, connected GitHub repos, and Cloud vs. Local environment config.
  - **`Scheduled` (Sidebar):** Supports recurring/timed automations alongside ad-hoc threads.

### Execution Modes & Best Practices

| Feature | How It Works | Strengths & Watchouts on `vesuvius-lab` |
|---|---|---|
| **Parallel Cloud Threads** | Isolated Anthropic-hosted Linux sandboxes cloned from `tee-20190/vesuvius-lab` on `claude/project-thread-<id>` branches; keep running even if your laptop sleeps. | Great for pure-code PRs, docs, compliance exporters, and Zarr I/O wrappers. **Cannot** see `D:\vesuvius_data`, `30 TB` Drive `gdrive`, `C:\vesuvius_readers\`, or Colab CLI. |
| **Local Threads (`Remote Control`)** | Runs directly on your Windows machine inside isolated git worktrees (`.git/claude-worktrees/<slug>`) via Claude Desktop (`Claude.exe`) / `claude remote-control`. | **Your Vesuvius Coordinator is actively using this right now** (4 live worktrees verified locally). Has full access to `D:\vesuvius_data`, `.venv`, `gdrive`, and `codex`/Antigravity CLIs while PC is awake. |
| **Static Instructions vs. Dynamic Memory** | Static Instructions (`<= 16,000` chars) are hard startup rules; Project Memory evolves organically across threads. | Put hard guardrails (firewall, `C:`/`D:` limits, CLI tier law, review caps) in **Project Instructions**, and explicitly prune stale items from **Project Memory** so threads don't repeat finished work. |
| **Routing Triggers** | Coordinator auto-routes requests unless told otherwise. | Tag tasks explicitly: `[Local Remote Control]`, `[Cloud Thread]`, or `[Coordinator Direct — Keep in Main Conversation]`. |
| **Quota Burn & Guardrail Watchouts** | Each active thread is a full session; 4-round external review loops (like PR #2) burn weekly `Claude Ultra` tokens fast. Also remember `AGENTS.md §3`: avoid putting Claude in the loop on complex PyTorch optimizer/loss iteration if ML-guardrail friction appears, and keep Antigravity vs. Claude on disjoint files/worktrees. | Cap automated CLI review loops at **2 rounds max** unless a concrete Critical defect remains; keep Colab GPU & local worktrees strictly coordinated so two agents never touch the same branch or VM. |

---

## 2. Live Inventory Verified Right Now (`2026-12-05 11:20 EST`)

### All 5 Projects in Your `Projects (beta)` Account
1. **Vesuvius** — `https://claude.ai/code/project/chan_011zWEGXHrqk2a28p6CivdKD` (`Running`, updated `2m` ago)
2. **Local Business Campaign** — `https://claude.ai/code/project/chan_01TFwcPpAEqhihttKZSDAsAa` (`9h` ago)
3. **Lake George** — `https://claude.ai/code/project/chan_01QG2VQecYWLJMXNiV3iuch2` (`9h` ago)
4. **Ashton Benefits** — `https://claude.ai/code/project/chan_01XYwx3ixvbNQLJyfaFFa4no` (`13h` ago)
5. **Archaeology/LiDAR** — `https://claude.ai/code/project/chan_01YVxKaaa28h2k4AdGMog9NE` (`14h` ago)

*(Note: After reading the Vesuvius Threads panel and recent Coordinator chat, the active tab timed out under live streaming and a fresh tab triggered a `claude://` desktop deep-link redirect blocked by browser policy, so `Resolved · 3`, the `Context` tab, `Project settings`, and the other 4 projects were not opened.)*

### Live State of Your **Vesuvius** Project (`chan_011zWEGXHrqk2a28p6CivdKD`) + Local Git/Colab Check
You **already pasted our Phase 1B + Workstream A/C execution prompt into the Vesuvius Coordinator (`Fable 5.2`) ~18 minutes ago**, merged **PR #2** (`27f2309`), and reconnected `D:\vesuvius_data`! Here is the exact live state across the UI and your local machine:

| Item | Live Status | Verified Evidence |
|---|---|---|
| **`Working · 1`:** `Run Phase 1B GPU baseline` (`18m`) | **ACTIVE RIGHT NOW** | `"Workstream B: launch kit ready (bank split and hash-checked, exact-blob code archive, per-..."` — Local worktree `.git/claude-worktrees/zroi-cli-and-release` (`claude/project-thread-dels4k`) is live on `27f2309`; `colab status` shows `0` active GPU VMs yet (about to launch!). |
| **`Waiting on you · 1`:** `Wire new model into training` (`4h`) | **WAITING FOR PUSH OK** | `"OK to push PR 1 update (commit 2eaa78b)"` — Local worktree `.git/claude-worktrees/pr1-refresh` sits at `2eaa78b` on `claude/project-thread-vqlr3a`. |
| **`Idle · 1`:** `Check 3D ink prize requirements` (`8h`) | **IDLE (3 DECISIONS OPEN)** | Produced `3D Ink Detection Prize rules vs. where we stand.md` (already triaged in Antigravity!). |
| **`Resolved · 3`** | **COMPLETED** | Includes merged **PR #2** (`claude/project-thread-k6gb9k` -> `main@27f2309`; local worktree `.git/claude-worktrees/k6gb9k` can now be removed cleanly). |

---

## 3. Copy-Paste Static `Project Instructions` (Paste into `Vesuvius` -> `Project settings` / `Context`)

Put these hard rules in static Project Instructions so every future thread inherits them automatically without memory drift:

```markdown
# Vesuvius Lab — Claude Project Operating Contract (Hard Rules)

## 1. Mission, Deadline & Strategic Locks
- Target: $150,000 3D Ink Detection Prize (deadline: Sunday, 2027-01-10 23:59 PT; target public open-license release: 2027-01-08/09).
- Locked Owner Decisions (2026-12-05):
  - Skip December $20K Monthly Progress Prize (protects $150K signed-polarity/abstention IP; Jan 8-9 release competes in Jan $20K).
  - Stage-1 sequenced inside <=50.0 CU cap (49.48 CU remaining; Phase 1B clean baseline <=12-15 CU first, then isolated 1-variable Phase 1C A/Bs).
  - Pull PR #2836-exempt DINOVOL 781k distillation forward to ~Dec 8-9 strictly AFTER Phase 1B clean baseline lands (explicit `--allow-exempt-dinovol-v3` opt-in; never claim unseen AP on `PHerc0139`/`0814`).
  - Dev scan-transfer checks use unreserved lower-2/3 slabs of the 13 GP scrolls; reserve at most ONE read-only frozen-weight sanity check during the Jan 2-4 dry run.

## 2. Storage, Colab GPU & Holdout Firewall Laws (Non-Negotiable)
- Code lives in `C:\dev\projects\active\vesuvius` (ZERO data, ZERO weights, ZERO PyTorch wheels on `C:`). Keep `C: >= 40 GB` free.
- All data/outputs live in `D:\vesuvius_data` (FAT32: EVERY single file MUST stay `< 4,000,000,000` bytes).
- Colab Ultra GPU policy: Top-tier ONLY (`G4` Blackwell 96GB / `H100` / `A100` — NEVER fall back to `L4`/`T4`; NEVER pass `--high-mem` on `G4`, `H100`, or `L4`; `0` CPU S3 crop-caching on GPU VMs; verify SHA-256 before `colab stop`; `0` idle VMs).
- Holdout Firewall (`configs/gp_top_third_holdout.json` SHA `5ba6f0d5`):
  - `PHerc0841` = 100% SEALED internal holdout (ONE locked final eval Dec 30-31).
  - `PHerc0846B`, `PHerc0211`, `PHerc0306B` = whole-scroll blind controls excluded from ALL training.
  - All 13 GP scrolls' highest-z third (`z >= (2*N)//3` plus non-shrinkable 32-vx safety moat) strictly untouched for training/pseudo-labels.
- EduceLab Data License (`data.aws.ash2txt.org` 2023 DLS scans: `PHercParis4`, `PHerc1667`, `Frag1`): NEVER redistribute raw CT voxel bytes in any public dataset/release — publish crop coordinates, derived masks, SHA-256 manifests, and deterministic fetch scripts only.
- NEVER copy `PRIVATE_INTERNAL` files (Discord intel DB, `docs/FRONTIER_ARSENAL.md`, private ledgers, secrets/tokens) into public repos or external web chats.

## 3. Git, Review & CLI Model Routing Laws
- Always branch from latest `origin/main` in an isolated worktree; NEVER switch the primary checkout's branch or rewrite `main`. Clean up merged worktrees promptly (`git worktree remove` + `git branch -d`).
- Keep `main` and `lead/v1-herculex-and-hunt` synced on `origin` with `0` drift after every merge.
- Automated CLI sub-reviews MUST use Workhorse tier ONLY (`claude --model opus --effort medium`; `codex exec -m gpt-6.2-sol -c 'model_reasoning_effort="medium"'`). NEVER invoke `fable`, `astra`, or `carbon` via CLI without explicit per-run owner permission.
- Cap automated external PR review loops at 2 rounds max (fix concrete Bucket-1 defects; do not burn weekly quota on 4-round cosmetic loops).
- Never claim checks passed without citing exact command output (`ruff check .`, targeted `pytest`, `git rev-parse --short HEAD`).
```

---

## 4. Copy-Paste Master Handoff Task List for Your Vesuvius Coordinator

Because your Coordinator is **already running** Workstream A (`D:` backup), Workstream B (`Run Phase 1B GPU baseline`), and Workstream C (`zroi-cli-and-release` on `dels4k`), this task list **avoids duplicating any in-flight work**, clears your current `"Waiting on you"` / `"Idle"` items cleanly, and queues the exact next-wave roadmap to `2027-01-09`:

```markdown
Here is the synchronized master handoff and full task list through the Jan 10, 2027 $150K 3D Ink deadline. Do NOT restart or duplicate the already in-flight `Run Phase 1B GPU baseline` (Workstreams A/B/C on `zroi-cli-and-release` / `dels4k`). Execute the items below cleanly around the active run:

---

### Immediate Unblocks & Decisions (Close Out Existing Queue First)

1. **[Approve `Waiting on you` — `Wire new model into training` (`commit 2eaa78b` on PR #1)]**
   - Before pushing `2eaa78b` to PR #1 (`claude/project-thread-vqlr3a`), verify it includes `EXP-20261204-MAIN-037` + merged PR #2 (`27f2309`), updates `docs/prize-rules.md` with the missing live clauses from the Dec 5 audit (dev-time inspection, reproducibility, thin-slab no-bleed, overlapping-crop blending exception, cross-resolution same-region rule, Google Form GitHub link, EduceLab non-redistribution), and keeps `AGENTS.md <= 60` lines.
   - Push `2eaa78b` to PR #1 for final review, and immediately delete the stale already-merged local worktree `.git/claude-worktrees/k6gb9k` (`git worktree remove` + `git branch -d claude/project-thread-k6gb9k`).

2. **[Coordinator Direct — Keep in Main Conversation, No Thread] Close Out the 3 Open Calls from `Idle: Check 3D ink prize requirements` in Project Memory:**
   - **Data License (Locked):** Zero retraining needed — our public release will NEVER redistribute raw 2023 DLS EduceLab CT bytes (`PHercParis4`, `PHerc1667`, `Frag1`); it will publish exact crop coordinates, normal signs, derived masks/pseudo-labels, SHA-256 manifests, and our deterministic fetch-and-build script (already being built in Workstream C).
   - **Exempt DINOVOL `781k` Timing (Locked):** Pull forward from Dec 16 to **~Dec 8-9**, strictly *after* the current Phase 1B clean baseline finishes and is scored, gated behind `--allow-exempt-dinovol-v3` (never claim unseen `PHerc0139`/`0814` AP on `781k`; judge on anti-bleed + blind visual letter legibility).
   - **Dev Inspection of Reserved Regions (Locked):** Keep Dec 5-28 iterations off reserved top-thirds by checking scan-physics transfer on **unreserved lower-2/3 slabs** of the 13 GP scrolls (`8.64 um` & `9.362 um`), plus ONE isolated read-only sanity check during the Jan 2-4 frozen-weight dry run.
   - **Draft a concise 3-line human Discord post for `#ink-detection`** covering ONLY the 2 genuinely unresolved organizer points (do NOT re-ask the 7 points already answered in `vesuvius_intel.sqlite` by Paul/sean/Forrest):
     1. Preferred output format/dtype/layout & CLI flags for the submitted `z-ROI` inference script (e.g., L0-aligned `uint8` `[0..255]` OME-Zarr).
     2. Confirmation that publishing crop coordinates, derived masks, SHA-256 manifests, and a deterministic fetch script linking to `data.aws.ash2txt.org` satisfies the open training-data requirement without redistributing EduceLab raw CT volumes.

3. **[Local Remote Control — After Workstream A Drive Backup Receipt Lands] Safe `D:` Drive Repair Checklist (`Waiting on tee`):**
   - Once `CAMPAIGN_BRAIN_BACKUP_RECEIPT.json` is verified on `30 TB` Drive (`1VnD9pysb5lqYGaGthZJh2XHqdn35FLVY`), verify no active file handles hold `D:`, give tee the exact admin PowerShell `chkdsk D: /f` procedure, and re-verify `Get-Volume D` shows `HealthStatus: Healthy` afterward.

---

### Next-Wave Parallel Engineering & Verification Backlog (Queue Behind In-Flight Workstreams A/B/C)

4. **[Local Remote Control] Priority P0 (Ready Before Phase 1B Harvest): Automated Blind Visual Panel Packager (`scripts/render_ink3d_blind_check.py`)**
   - Build a non-ML evaluation packager that takes any `PairedFaceStudent3D` checkpoint (`raw_final`, `ema`, `soup`), runs `predict_z_roi_paired_face` (`<= 256^3`), and projects thin slabs at `0 um` (recto), `-28 um` (verso bleed), and `+48 um` (neighbor-wrap bleed) onto:
     - Frozen known-answer controls (`PHerc0846B_apanta`, `PHerc0211_crop1711`; keep `PHerc0306B` opt-in blind and `PHerc0841` blocked unless locked final eval).
     - Unreserved **lower-2/3 slabs** (`z < z_holdout_min - 32`, verified by `HoldoutFirewall`) of `8.64 um` (`PHerc0268`, `PHerc0800`, `PHerc1218`) and `9.362 um` (`PHerc0125`, `PHerc0813`) GP scrolls to measure scan-physics transfer before touching any reserved region.
   - Export randomized unmarked linear grayscale PNGs + tile-shuffled negative controls + `ANSWER_KEY.json` into a cleanroom folder under `C:\vesuvius_readers\` so isolated blind `Claude` + `Codex` readers can score Phase 1B immediately when GPU harvest lands (applying our hard stop rule if Phase 1B is not visibly sharper than Arm T).

5. **[Local Remote Control] Priority P1 (Dec 6-8, `0` GPU CU / `CPU-hm` Only): Stage Modern `9 um` Donor Shards & `+/- 1667` Bank Configs for Phase 1C A/B #1**
   - Pre-audit physical recto-normal orientation (`ink3d_orientation_audit.py`) and `HoldoutFirewall` compliance (`PHerc0343P -> PHerc0343` alias, `>= 32`-vx moat) for modern `9 um` donors (`PHerc0343`, `PHerc0500P2`, and legal lower-2/3 `PHerc0125`).
   - Stage compact `uint8` `det=+1` shards strictly on `0.26 CU/hr` `CPU-hm` -> `30 TB` Drive (`1VnD9pysb5lqYGaGthZJh2XHqdn35FLVY`), keeping `< 4 GiB` FAT32 safety and exact SHA-256 receipts, so Phase 1C GPU jobs spend `0` GPU CU on S3 caching.

6. **[Cloud Thread] Priority P1 (Target Dec 12-18 — Pull Packaging Forward!): Clean Private-Until-Jan-8 Submission Repo Skeleton & Reproducibility CI**
   - Build a clean, zero-history, MIT-licensed submission package scaffold (`vesuvius-3d-ink-submission/` layout + `docs/submission_writeup_skeleton.md` + `scripts/check_public_release_embargo.py`) containing ONLY clean training/inference code, `scripts/predict_z_roi.py`, EduceLab-safe `PUBLIC_TRAINING_DATA_MANIFEST.json` + `TRAINING_REGIONS.md`, and pinned dependencies (`0` `PRIVATE_INTERNAL` strings, `0` raw EduceLab CT bytes, `0` `volume.properties.transforms` references).
   - Keep the submission GitHub repo **private** until Jan 8-9 to protect IP, then flip public after final audit.

7. **[Milestone / `Scheduled` Gatekeeping — Dec 8 through Jan 9]: Sequenced Experiment & Release Runbook**
   - **Dec 6-7 (Phase 1B Gate):** Harvest Phase 1B GPU baseline (`<= 12-15 CU`), run Task 4 blind visual read on `PHerc0846B` + `eval_clean` (`w040`/`w044`) + anti-bleed scorecard. Stop & re-plan if not visibly sharper than Arm T.
   - **Dec 8-15 (Phase 1C + Pulled-Forward Stage-2 `781k`):** Strictly 1-variable-at-a-time A/Bs (keep each change ONLY if dev scorecard + blind visual read both improve):
     - A/B #1: Modern donor swap (`+0343/+0500P2`, `+/-1667`).
     - A/B #2: `--separate-ink-decoder` + `--centerline-brier-nnpu`.
     - A/B #3: `--use-verso-90-negatives`.
     - A/B #4 (Stage-2 pulled forward): Offline GP-clean `e041ca87` vs. `PR #2836`-exempt `g256_compassrope_qknorm_step_781000` (`--allow-exempt-dinovol-v3`) + optional Radon/FBP `Paris4` (`20260411134726`) if dev gate clears.
     - Zero-train inference A/B: `stride=192` disjoint Voronoi vs. `stride=160` cosine weighted tiling (`strict_single_crop=False`, allowed by `34_prizes.md`).
   - **Dec 20:** Minimal compliant end-to-end submission package + `1,024`-tile `<= 150 ms/tile` benchmark verified for AWS `L4` (24 GB VRAM) / `L40` / `H100` (zero Blackwell-only FP4 deps).
   - **Dec 30-31:** Freeze final weights -> execute **ONE locked final eval on sealed `PHerc0841`** (`allow_locked_final_eval_0841=True`) + confirm `0` `volume.properties.transforms` dependencies before Dec 31 upstream cutover.
   - **Jan 2-4:** Full `L4` 24 GB VRAM streaming `predict_z_roi.py` dry run + ONE isolated read-only frozen-weight visual sanity check on lower-2/3 and minimal judged-volume slabs.
   - **Jan 5-7:** 2-Family Blind Compliance & Embargo Audit (Workhorse `Opus 5.5` + `GPT-6.2 Sol` checking coordinates, EduceLab zero-redistribution, `0` `PRIVATE_INTERNAL` strings, and clean-environment rebuild from the submission repo).
   - **Jan 8-9:** Flip submission repo public under MIT license + submit official Google Form (`24-48h` safety buffer before `2027-01-10 23:59 PT`).

### Execution Rules for This Handoff
- Keep automated CLI review loops capped at **2 rounds max** per PR (Workhorse tier `Opus 5.5` / `GPT-6.2 Sol` medium only).
- Do NOT launch Phase 1C or Stage-2 GPU runs until tee reviews the harvested Phase 1B scorecard and blind `PHerc0846B` panels.
- Flush every verified milestone to the research ledger and re-render the index in the same turn.
```
