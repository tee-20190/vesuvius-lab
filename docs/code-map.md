# Code map

What each part of the code is for, and which parts the current campaign uses. Nothing was moved: modules from closed tracks stay where they are, because tests and frozen configs import them. "Current" means used by the $150K 3D Ink campaign.

## `src/vesuvius_lab/`

### Current: the $150K 3D Ink track

| Module | What it does |
|---|---|
| `ink3d_paired_face.py` | The Stage 1 model: the compact paired-face 3D student and its geometry field (Phase B design). Not yet wired into any trainer; only synthetic tests run it (checked 4 December) |
| `ink3d_arm_t.py` | Arm T: ink inference inside one raw crop, with no mesh and no training |
| `ink3d_arm_s_data.py` | Builds the compact training shards on CPU machines (the Stage 1 bank) |
| `ink3d_dataset.py` | Crop cache, surface-to-volume label rasterizer, slab evaluator |
| `ink3d_firewall.py` | Holdout firewall (reserved regions, PHerc0841, control scrolls), banned checkpoints, the 3D ink scorecard |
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
| `colab_pipeline/job_ka3d_build_bank.py`, `job_ka3d_arm_t.py`, `job_ink3d_pilot.py` | Current: build the bank, run Arm T, run the 3D pilot on Colab. The pilot job is the one that loads the Stage 1 bank, and it trains the older V1/V2 model (`ink3d_model.py`) |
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

`main` is the trunk and holds everything current; `lead/v1-herculex-and-hunt` is kept equal to it for older Colab scripts. On the night of 4 December another session's cleanup removed every other local worktree and branch. Checked 5 December 2026:

| Branch | State | Suggestion |
|---|---|---|
| `claude/project-thread-vqlr3a` | This reorganization, pull request 1; on GitHub only (its local worktree was removed) | Merge after review, then delete |
| `antigravity/stage1-prep-and-hygiene` | No commits beyond `main`; its worktree (`.git/antigravity-worktrees/stage1-prep-and-hygiene`) holds uncommitted Stage 1 work: a paired-face trainer, an orientation audit, firewall and bank edits, and edits to README.md and DIRECTION.md | Its owner commits it; whichever of it and this reorganization lands second needs a merge |
| `carbon/relief3d-engine` | Deleted on 4 December; its 3 commits (Relief3D engine, 25 Nov) are kept only by the local tag `archive/carbon-relief3d-engine` | Push the tag to GitHub, or tee decides to drop it |
| `codex/paris4-title-replay` | Deleted on 4 December; its 2 commits (Paris 4 detector check, 25 Nov) are kept only by the local tag `archive/codex-paris4-title-replay` | The same |
| `sprint3/pherc1203-unwrap` | Deleted on 4 December; its commit (PHerc1203 polar unwrapper, 22 Nov) is kept only by the local tag `archive/sprint3-pherc1203-unwrap` | The same |
| `claude/funny-elion-1352ab`, `codex/hx5-awarded-surface`, `codex/nov24-prize-and-evidence-audit`, `codex/surface-continuity-audit`, `codex/u5-paired-ct-surfaces` | Deleted on 4 December with their worktrees; nothing lost, since each change is on `main` (checked with `git cherry` before the deletion) | Nothing to do |
| `u5-ceiling-step1` worktree | Removed on 4 December; the untracked folder it held is gone | Nothing to do |
| `origin/sprint3b/herculex-pilot` | Fully merged; on GitHub only | Delete on GitHub |

Pushing the archive tags, or deleting anything on GitHub, needs tee's go.
