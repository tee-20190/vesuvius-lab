# Code map

What each part of the code is for, and which parts the current campaign uses. Nothing was moved: modules from closed tracks stay where they are, because tests and frozen configs import them. "Current" means used by the $150K 3D Ink campaign.

## `src/vesuvius_lab/`

### Current: the $150K 3D Ink track

| Module | What it does |
|---|---|
| `ink3d_paired_face.py` | The Stage 1 model: the compact paired-face 3D student and its geometry field (Phase B design) |
| `ink3d_zroi_stream.py` | Streams a z range of a local, HTTPS or S3 OME-Zarr volume through the Stage 1 model in legal crops, for the judges' inference script (on `main` since 5 December, `edaec25`, MAIN-040) |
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
| `predict_z_roi.py` | Current: the judges' inference script: a whole volume or a z range in, an OME-Zarr ink map aligned with the CT and a receipt out (MAIN-040) |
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

Training, optimizer and data-loader code belongs to Gemini and Codex (see [AGENTS.md](../AGENTS.md) section 3).

## Branches

`main` is the trunk and holds everything current; `lead/v1-herculex-and-hunt` mirrors it while tee keeps that mirror (no tracked script reads it); it is at `edaec25`, one commit behind since pull request 1's merge. On the night of 4 December Gemini's cleanup (MAIN-037) removed every other local worktree and branch, and on 5 December it merged its own branch into `main` (`1d2ed4a`). Checked 5 December 2026, afternoon:

| Branch | State | Suggestion |
|---|---|---|
| `claude/project-thread-vqlr3a` | This reorganization, pull request 1, squash-merged into `main` as `6a65375` on 5 December | Nothing to do; it stays, since branches are never deleted |
| `claude/project-thread-k6gb9k` | The Stage 1 wiring checks, pull request 2, merged into `main` as `27f2309` on 5 December; its worktree and local branch were removed that day, and the branch is still on GitHub | Nothing to do; it stays, since branches are never deleted ([AGENTS.md](../AGENTS.md) section 2a) |
| `claude/project-thread-dels4k` | Workstream C (z-ROI inference, the training-region manifest, the DINOVOL v3 gate), merged into `main` as `edaec25` on 5 December; worktree and branch removed, kept by the local tag `archive/claude-project-thread-dels4k-20261205` (MAIN-040) | Nothing to do |
| `claude/project-thread-c1t41l` | The release scaffold, pull request 3, open; its independent review asked for fixes | Merge after the fixes, their independent review and tee's say-so |
| `claude/project-thread-58ppbr` | The blind panel packager, in progress, no pull request yet | Review it when its pull request opens |
| `antigravity/stage1-prep-and-hygiene` | Merged into `main` as `1d2ed4a` on 5 December, then deleted | Nothing to do |
| `carbon/relief3d-engine` | Deleted on 4 December; its 3 commits (Relief3D engine, 25 Nov) are kept by the local tag `archive/carbon-relief3d-engine` and in the git bundle below | Push the tag to GitHub, or tee decides to drop it |
| `codex/paris4-title-replay` | Deleted on 4 December; its 2 commits (Paris 4 detector check, 25 Nov) are kept by the local tag `archive/codex-paris4-title-replay` and in the bundle | The same |
| `sprint3/pherc1203-unwrap` | Deleted on 4 December; its commit (PHerc1203 polar unwrapper, 22 Nov) is kept by the local tag `archive/sprint3-pherc1203-unwrap` and in the bundle | The same |
| `claude/funny-elion-1352ab`, `codex/hx5-awarded-surface`, `codex/nov24-prize-and-evidence-audit`, `codex/surface-continuity-audit`, `codex/u5-paired-ct-surfaces` | Deleted on 4 December with their worktrees; nothing lost, since each change is on `main` (checked with `git cherry` before the deletion) | Nothing to do |
| `u5-ceiling-step1` worktree | Removed on 4 December; the untracked folder it held is gone | Nothing to do |
| `origin/sprint3b/herculex-pilot` | Fully merged; deleted from GitHub by Gemini's cleanup | Nothing to do |

The bundle is `D:\vesuvius_data\cache\git_archive_bundles_20261204\historical_nov22_25_branches.bundle` (with `ARCHIVE_MANIFEST.json`): it holds the three deleted branches above and `main` as of `3162a0d`, and its branch heads match the archive tags (checked 5 December). It lives only on `D:`. Pushing the archive tags needs tee's go, and nothing on GitHub is deleted ([AGENTS.md](../AGENTS.md) section 2a).
