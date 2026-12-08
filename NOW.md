# NOW.md

_Live tactical snapshot — updated 7 December 2026. Keep concise (~40 lines) and overwrite in place as state moves. Broad mission lives in [DIRECTION.md](DIRECTION.md); history lives in [research/ledger.jsonl](research/ledger.jsonl)._

## Current status

- **Active target:** `$150K` 3D Ink Detection Prize (deadline **10 January 2027**).
- **`main` reconciled & pushed (`origin/main` at `26c708f` + all 4 `archive/*` rescue tags pushed to GitHub on 7 Dec 2026; zero branches or tags deleted):**
  - **Ledger & index:** `79` entries (`68` current) cleanly rendered in [research/INDEX.md](research/INDEX.md) — reconciled `MAIN-041..046`, `CLAUDE-009`, and `EXP-20261205-SWEEP-001`.
  - **PRs integrated:** Linearly integrated `PR #4` (`CLAUDE-009` / governance), `PR #5` (`ink3d_blind_check.py`), and `PR #6` (public `predict_z_roi.py` / `lab_predict_z_roi.py` / `WEIGHTS.json` gate) onto local `main`.
  - **PR #3 quarantined:** `PR #3` (`claude/project-thread-c1t41l`) marked **CLOSED / DO NOT MERGE** due to 4 reproduced `--final` fail-open leaks.
  - **Worktrees & rescue tags:** Removed empty `land-codex` and superseded `pr1-refresh` worktrees; kept `blind-check`, `ledger-sync`, `zroi-public-cli`, all branches, and all 4 `archive/*` tags intact.
  - **Hardening:** **5 bugs closed** across blind-check packaging, firewall/CLI guards, and runtime hygiene.
  - **Docs consolidation:** **27 rescued specs + Dec 5 sweep** indexed in [docs/RESEARCH_INDEX.md](docs/RESEARCH_INDEX.md).
  - **Geometry consolidation:** Pure NumPy/SciPy **holonomy rogue-edge + ARAP isometric flattening kernels** (`src/vesuvius_lab/geometry/`) extracted from frozen `vesuvius-dec-open-source`.
- **Dec 5 Discord intel sweep ([EXP-20261205-SWEEP-001](research/INDEX.md#EXP-20261205-SWEEP-001)):**
  - **4 binding `@Paul` unlocks** documented in [docs/prize-rules.md](docs/prize-rules.md): (1) precomputed/auto-computed umbilicus allowed at inference; (2) `2.5 mm` crop limit is inference-only; (3) within-crop resampling/upsampling/SR allowed; (4) specifiable preferred slab thickness (with cross-section adjacent-sheet bleed check).
  - **MIT `scrollprize/stos` benchmark staged:** `0-CU` benchmark (`25.57M` 3D U-Net, 0 GP-13 overlap; `native` + within-crop `up4` vs `Arm T`) and Jan 10 ladder hooks ready at `scripts/eval_stos_baseline.py`.
- **Verified baseline signals:**
  - Zero-training `Arm T` locates ink (`PHerc0846B AP 0.736`, `PHerc0211 AP 0.846`, diffuse blobs); `V2.0` cross-scroll `PHerc0139-w040 AP 0.677`.
  - Phase 1B paired-face baseline (`MAIN-038`, `10.66 CU`) was null; `MAIN-041`/`043`/`046` falsified LR-only fixes on CPU at `0 CU`.

## Compute, storage & blockers

- **Colab balance:** `~3,261.15 CU` (**`0 CU` spent** during this pass).
- **Dirty `D:\` blocker:** `Volume - D: is Dirty` — keep `D:\` strictly read-only until admin runs elevated `chkdsk D: /f`.
- **Post-`chkdsk` automation ready:** `scripts/maintenance/post_chkdsk_offload_and_stos_fetch.ps1` (dirty-bit fail-closed, SHA-256 verified) offloads **`15.23 GiB`** off `C:\` (`13.54 GiB` `paris4-title-hunt\build` + `1.69 GiB` `paired_face_volumes`) and fetches MIT `scrollprize/stos` weights + code.
- **Pending owner sign-offs & external checks:** 3-sentence Branch A `2.4 µm` other-scroll lineage question posted in Discord `#general` on 7 Dec 2026 (awaiting organizer reply; see [docs/RESEARCH_INDEX.md](docs/RESEARCH_INDEX.md)). Remaining owner actions: (i) elevated Administrator `chkdsk D: /f` (until `fsutil dirty query D:` prints `NOT Dirty`) followed by `scripts/maintenance/post_chkdsk_offload_and_stos_fetch.ps1`, and (ii) closing quarantined GitHub `PR #3` (plus closing `#4–#6` as integrated in `26c708f`).

## Jan 10 execution ladder

1. **Now (`0 CU`) — `stos` vs `Arm T`:** After `chkdsk D: /f` and `post_chkdsk_offload_and_stos_fetch.ps1`, run `scripts/eval_stos_baseline.py` (`native` & `up4`, slab-thickness & bleed-through sweep) on `PHerc0846B` and `PHerc0139` clean dev.
2. **Dec 18 lift gate (`<= 12 CU`):** Run pre-registered `<= 12 CU` IR supervision check (`Frag1` + `stos` sparse scribble shares) and `2.5D -> 3D` wider-crop (`> 2.5 mm` training-only teacher) + cubic-spline distillation (`sample_3d_cubic_catmull_rom`); keep only changes clearing dev lift + opposite-vendor blind review.
3. **Dec 28 scaled run:** Scale the winning recipe across clean multi-scroll donors, verify legible strokes on `>= 512 px` blind panels with seamless matched controls, freeze weights, and run the single locked `PHerc0841` evaluation.
4. **Jan 8 public reproducibility & final dry-run:** Clean rebuild from submission repo, end-to-end `scripts/predict_z_roi.py` dry-run (`<= 2.5 mm` locality + `WEIGHTS.json` check), dual-family embargo audit, and Google Form submission ahead of **10 Jan**.
