# Code map

What each part of the code is for, and which parts the current campaign uses. Nothing was moved: modules from closed tracks stay where they are, because tests and frozen configs import them. "Current" means used by the $150K 3D Ink campaign.

## `src/vesuvius_lab/`

### Current: the $150K 3D Ink track

| Module | What it does |
|---|---|
| `ink3d_paired_face.py` | The Stage 1 model: the compact paired-face 3D student and its geometry field (Phase B design) |
| `ink3d_zroi_stream.py` | Streams a z range of a local, HTTPS or S3 OME-Zarr volume through the Stage 1 model in legal crops, for the judges' inference script (on `main` since 5 December, `edaec25`, MAIN-040; public/lab split & `WEIGHTS.json` check integrated from PR #6 `3a05d7a`) |
| `ink3d_blind_check.py` | Blind visual panel packager and scorer for 3D ink checkpoints (`PairedFaceStudent3D` + Arm T), integrated from PR #5 (`da035e5`) and hardened |
| `geometry/` | Pure NumPy/SciPy geometry kernels (`holonomy_solver.py`, `arap_flatten.py`) extracted from frozen `vesuvius-dec-open-source` for 2027 column assembly |
| `ink3d_stage1_trainer.py` | Its trainer (on `main` since 5 December, `1d2ed4a`): the multi-head loss, a sampler balanced across physical scrolls, 90-degree rotations only (det = +1), EMA and checkpoint soup, the clean dev scorecard with PHerc0139-w045 reported apart. Pull request 2 (merged on 5 December, `27f2309`) added checkpoint reload, a real-gradient audit and per-piece draw counts |
| `ink3d_orientation_audit.py` | Decides which way each bank segment's surface normal must point (the written face), from two witnesses: the mesh geometry and the reader-v3 depth response |
| `ink3d_arm_t.py` | Arm T: ink inference inside one raw crop, with no mesh and no training |
| `ink3d_arm_s_data.py` | Builds the compact training shards on CPU machines (the Stage 1 bank) |
| `ink3d_dataset.py` | Crop cache, surface-to-volume label rasterizer, slab evaluator |
| `ink3d_firewall.py` | Holdout firewall (reserved regions, PHerc0841, control scrolls), banned checkpoints, the exempt DINOVOL v3 gate (`--allow-exempt-dinovol-v3`, on the file's hash only), the 3D ink scorecard |
| `ink3d_model.py`, `ink3d_pilot.py`, `ink3d_physics.py` | The V1/V2 pilot model, its runner with training receipts, and physics input channels |

### Shared foundations

| Module | What it does |
|---|---|
| `storage.py` | Routes all data to `D:\vesuvius_data`, guards free space, writes SHA-256 receipts |
| `catalog.py`, `prizes.py` | The live AWS scroll catalog and which volume each prize accepts |
| `stream.py`, `tifxyz.py`, `ct_sampling.py` | Streaming CT chunks, surface mesh files, sampling CT along normals |
| `villa_reader.py` | The parity-checked 2D ink reader (matches the PHerc0846B finder), surface renderer, screening gates |
| `metrics.py`, `benchmark.py` | Pixel metrics, and sealed benchmarks with `FREEZE.json` hashes |
| `cli.py` | The `vesuvius-lab` command |

### How we work: agents, blind review, intelligence

| Module | What it does |
|---|---|
| `fast_blind.py` | Fast blind review packs: candidates mixed with controls and known-answer anchors, scored per reader |
| `reader_pack_v2.py`, `blind_review.py`, `reader_pack.py` | Formal blind reader packs for prize claims |
| `frontier_council.py` | The anonymized blind council (Claude, Codex, Gemini) for big decisions |
| `discord_intel.py` | The searchable Discord and GitHub database |

### First Letters and surface route (closed 2 December; kept because it may return)

`surface_growth.py` (growing surfaces with the organizers' grower), `metal_detector.py` (full-scroll screening), `ct_quality.py` (CT sheet quality ranking), `stress_bench.py` (detector stress bench), `hunter.py`, `hunt_state.py`, `deep_verify.py`, `review_viewer.py`, `diverse_models.py`, `models_3d.py`, `mesh_audit.py`, `award_surface.py`, `registration.py`.

### Closed tracks, kept for the record

| Track | Modules |
|---|---|
| Stage 1 HerculeX reader gate (21 to 24 Nov) | `stage1.py`, `herculex_driver.py`, `herculex_guard.py`, `controls.py`, `flat_inference.py`, `sampling_study.py` |
| U5 retrieval evaluation on PHerc0841 | `retrieval_eval.py`, `coverage_ceiling.py`, `paired_density.py`, `surface_continuity.py` |
| Paris 4 title hunt (parked) | `paris4_title_hunt.py` |

## `scripts/`

| Script | Status |
|---|---|
| `colab_pipeline/job_stage1_paired_face.py` | Current: trains the Stage 1 paired-face model on the signed bank on Colab, then evaluates it (`--dry-test` runs it on synthetic data on CPU). Since pull request 2, every run also reloads its saved checkpoints and records whether they match |
| `predict_z_roi.py`, `lab_predict_z_roi.py` | Current: public judges' inference script (`WEIGHTS.json`-checked, no lab holdout lock) and private lab entry point enforcing the holdout seal (MAIN-040; PR #6 `3a05d7a`) |
| `render_ink3d_blind_check.py` | Current: renders unmarked blind panels and scores reader verdicts for 3D ink checkpoints (PR #5 `da035e5`) |
| `eval_stos_baseline.py` | Current: `0-CU` MIT `scrollprize/stos` benchmark (`native` + within-crop `up4`) vs Arm T with slab-thickness/bleed sweeps and Jan 10 ladder hooks |
| `maintenance/post_chkdsk_offload_and_stos_fetch.ps1` | Current: dirty-bit-gated, SHA-256-verified post-`chkdsk` `15.23 GiB` offload to `D:` and MIT `scrollprize/stos` weights fetch |
| `export_public_training_manifest.py` | Current: writes the public list of training regions, with coordinates, normal signs and SHA-256s and no raw CT (MAIN-040) |
| `verify_and_sign_stage1_bank.py`, `colab_pipeline/colab_bank_transfer.py` | Current: sign the Stage 1 bank (each piece's normal toward the written face, det = +1), and move large archives in FAT32-safe parts with SHA-256 checks |
| `colab_pipeline/job_ka3d_build_bank.py`, `job_ka3d_arm_t.py`, `job_ink3d_pilot.py` | Current: build the bank, run Arm T, run the older 3D pilot (the V1/V2 model, `ink3d_model.py`) on Colab. Since pull request 2, `job_ink3d_pilot.py --pilot-version paired_face` hands over to the Stage 1 job, and the older versions refuse a signed bank |
| `stage1_cpu_wiring_check.py` | With pull request 2: the 0-CU CPU check that a real bank piece feeds its targets, every head gets a real gradient, and saved checkpoints reload bit for bit |
| `run_stage0_diagnostics.py` | Current: Stage 0 diagnostics and control panel freeze |
| `colab_pipeline/colab_driver.py` | Current: starts Colab jobs and checks SHA-256 before extracting or stopping |
| `run_frontier_council.py`, `sync_vesuvius_intel.py` | Current: the council and the Discord database |
| `render_research_index.py`, `catalog_outputs.py` | Current: regenerate `research/INDEX.md` and `docs/outputs-catalog.md` |
| `fast_blind_pack.py`, `reader_pack.py`, `reader_pack_v2.py` | Blind review packs |
| `run_growth_batch.py`, `colab_pipeline/` grow, metal detector and pipeline jobs, `colab_pipeline/train_ink_detector.py` | First Letters route (closed) |
| `colab_stage1_herculex.py`, `colab_w040_*.py`, `stage1_reference_probe.py`, `u5_*.py`, `colab_blackwell_baseline.py`, `colab_villa_parity_check.py`, `colab_gpu_parity_check.py`, `colab_step2_benchmark.py`, `colab_blind_retrieval_eval.py`, `colab_hunt_scroll.py`, `colab_deep_verify_candidate.py`, `colab_p1_stress_audit.py`, `colab_bootstrap.py` | Closed tracks, 21 to 27 November |
| `colab_pipeline/job_paris4_title_hunt.py` | Paris 4 (parked) |

Governance, branch ownership, and engineering hygiene rules live in [AGENTS.md](../AGENTS.md).

## Branches

`main` is the trunk and holds everything current; `lead/v1-herculex-and-hunt` mirrors it while tee keeps that mirror (no tracked script reads it; currently at `edaec25`). On the night of 4 December Gemini's cleanup (MAIN-037) removed older local worktrees/branches while preserving the 6 salvaged Dec 4 commits in the 4 local `archive/*` rescue tags and the `D:` git bundle, and on 5 December Phase 1A landed on `main` (`1d2ed4a`). Reconciled locally on 7 December 2026 (unpushed — awaiting owner review; zero branches or tags deleted):

| Branch | State | Suggestion |
|---|---|---|
| `claude/project-thread-vqlr3a` | Pull request 1 (reorganization), squash-merged into `main` as `6a65375` on 5 December; superseded `pr1-refresh` worktree metadata removed cleanly (`95df4a5` tree identical to `6a65375`), branch kept intact | Nothing to do; branches are never deleted |
| `claude/project-thread-k6gb9k` | Pull request 2 (Stage 1 wiring checks), merged into `main` as `27f2309` on 5 December; branch kept on GitHub | Nothing to do; branches are never deleted ([AGENTS.md](../AGENTS.md)) |
| `claude/project-thread-c1t41l` | Pull request 3 (release scaffold, `c80ec65`/`f07a45c`): **CLOSED / DO NOT MERGE (4 reproduced `--final` fail-open leaks)** | Close PR #3 on GitHub on tee's go-ahead; never merge (branch kept for audit record) |
| `claude/project-thread-5i51o4` | Pull request 4 (`d3ae7d4`, governance / `CLAUDE-009`): `CLAUDE-009` and non-superseded `PLAN.md` + `docs/code-map.md` updates integrated onto local `main`; branch kept intact | Keep branch intact; close superseded PR after local `main` reconciliation is reviewed |
| `claude/project-thread-58ppbr` | Pull request 5 (`da035e5`, blind panel packager): linearly cherry-picked onto local `main` (`99a4e1c`..`0a9bfa9`) and hardened; `blind-check` worktree and branch kept intact | Keep branch and worktree intact until post-push review |
| `claude/project-thread-dels4k` | Workstream C (`edaec25`, MAIN-040) + Pull request 6 (`3a05d7a`, public CLI / `lab_predict_z_roi.py` / `WEIGHTS.json` check): linearly cherry-picked onto local `main` (`819c966`..`9c56c8e`); `zroi-public-cli` worktree, branch, and tag `archive/claude-project-thread-dels4k-20261205` kept intact | Keep branch, worktree, and rescue tag intact |
| `claude/ledger-sync-main-041-046` | `ledger-sync` (`dfe337c`): ledger entries `MAIN-041..046` reconciled into `research/ledger.jsonl` on local `main`; `ledger-sync` worktree and branch kept intact | Keep branch and worktree intact until post-push review |
| `antigravity/stage1-prep-and-hygiene` | Merged into `main` as `1d2ed4a` on 5 December, then deleted | Nothing to do |
| `carbon/relief3d-engine` | Deleted on 4 December; its 3 commits (Relief3D engine, 25 Nov) are kept by the local tag `archive/carbon-relief3d-engine` and in the git bundle below | Keep rescue tag; push tag only on tee's go |
| `codex/paris4-title-replay` | Deleted on 4 December; its 2 commits (Paris 4 detector check, 25 Nov) are kept by the local tag `archive/codex-paris4-title-replay` and in the bundle | The same |
| `sprint3/pherc1203-unwrap` | Deleted on 4 December; its commit (PHerc1203 polar unwrapper, 22 Nov) is kept by the local tag `archive/sprint3-pherc1203-unwrap` and in the bundle | The same |
| `claude/funny-elion-1352ab`, `codex/hx5-awarded-surface`, `codex/nov24-prize-and-evidence-audit`, `codex/surface-continuity-audit`, `codex/u5-paired-ct-surfaces` | Deleted on 4 December with their worktrees; nothing lost, since each change is on `main` (checked with `git cherry` before the deletion) | Nothing to do |
| `land-codex`, `pr1-refresh`, `u5-ceiling-step1` worktrees | Empty `.git/claude-worktrees/land-codex` (0 files, pruned) and superseded `.git/claude-worktrees/pr1-refresh` (identical to `6a65375`, removed via `git worktree remove`) cleaned on 7 December; `u5-ceiling-step1` removed on 4 December. Remaining active worktrees (`blind-check`, `ledger-sync`, `zroi-public-cli`), all branches, and all 4 `archive/*` tags remain intact | Nothing to do |
| `origin/sprint3b/herculex-pilot` | Fully merged; deleted from GitHub by Gemini's cleanup | Nothing to do |

The bundle is `D:\vesuvius_data\cache\git_archive_bundles_20261204\historical_nov22_25_branches.bundle` (with `ARCHIVE_MANIFEST.json`): it holds the three deleted branches above and `main` as of `3162a0d`, and its branch heads match the 4 local `archive/*` tags (`archive/carbon-relief3d-engine`, `archive/claude-project-thread-dels4k-20261205`, `archive/codex-paris4-title-replay`, `archive/sprint3-pherc1203-unwrap`). It lives only on `D:`. Pushing the archive tags or `main` needs tee's go, and nothing on GitHub is deleted ([AGENTS.md](../AGENTS.md)).
