# NOW.md

_Live tactical snapshot — updated 7 December 2026. Keep concise (<=40 lines) and overwrite in place as state moves. Broad mission lives in [DIRECTION.md](DIRECTION.md); history lives in [research/ledger.jsonl](research/ledger.jsonl)._

## Current status

- **Active target:** `$150K` 3D Ink Detection Prize (deadline **10 January 2027**); 2027 `$1M` Grand Prize Branch A now unlocked.
- **Trunk & governance (`origin/main` synced; `0` open PRs on `tee-20190/vesuvius-lab`; `4` `archive/*` tags pushed; `0` branches/tags deleted):**
  - **Ledger & index:** `81` entries (`70` current) cleanly rendered in [research/INDEX.md](research/INDEX.md) — includes [RULES-001](research/INDEX.md#EXP-20261207-RULES-001) and [MAIN-047](research/INDEX.md#EXP-20261207-MAIN-047).
  - **PRs & consolidation:** PRs `#4`–`#6` integrated & closed; PR `#3` quarantined & closed (`4` `--final` fail-open leaks); `5` bugs closed; `29` docs indexed in [docs/RESEARCH_INDEX.md](docs/RESEARCH_INDEX.md); holonomy + ARAP geometry kernels in `src/vesuvius_lab/geometry/`.
- **Dec 7 binding rule unlocks ([EXP-20261207-RULES-001](research/INDEX.md#EXP-20261207-RULES-001), [docs/prize-rules.md](docs/prize-rules.md)):**
  - **2027 Grand Prize Branch A unlocked:** `@Paul` replied binding `"yes"` (`msg:1579656323388416152`) clearing `reader-v3`/`m7` trained on other scrolls' `2.4 µm` rescans for `PHerc0211` (`20250821151803`) with zero hi-res `PHerc0211` data.
  - **`ScrollPrize/villa` PR `#2912` (`7b71d139`) codified:** `CC BY-NC 4.0` allowed for 3D Ink; all HF `DINOVOL`, non-reserved `ATLAS-15k @ fabd0c5` (`atlas-mini-h` still banned), `reader-v3`/`v4`, `scrollprize/ink_9um`, `m7`, and ImageNet cleared; `2.5 mm` inference-only, umbilicus + blending exceptions, specifiable slab thickness, and no segments/ROIs at submission.
- **`0-CU` MIT `scrollprize/stos` vs `Arm T` benchmark ([EXP-20261207-MAIN-047](research/INDEX.md#EXP-20261207-MAIN-047), [report](docs/research/STOS_0CU_BASELINE_20261207.md)):**
  - **`stos-25.57m-linear-fs4.pt` (`25.57M`, SHA `6f6e11ce85b8...`, `0` GP-13 overlap, `312.7s` CPU, `0.00 CU`, `roi_side=96`, `up4_step_vx=31`):**
  - **`PHerc0139-w040` (`eval_clean`, in-domain):** `stos_up4` crushes `Arm T` — `wAP 0.919` (`+0.124` lift, `4.5x` Arm T's `+0.027`), `clAUC 0.824` (`+0.315`), `versoR 0.439` (`-0.458`), `airR 0.070` (`6.9x` lower); `stos_native 0.865`; `arm_t 0.822`; `stos_up4_cdf` collapsed (`0.676`, `-0.119`).
  - **`PHerc0846B_apanta` (`known_answer`, unseen):** `stos_native 0.588` (`+0.165`, `clAUC 0.920`); `stos_up4 0.452` (`recto_mean 0.013`) hit by `standardization="none"` intensity shift; `stos_up4_cdf 0.666` (rejected due to `0139` collapse); `arm_t 0.877` (`reader-v3` proxy overlap caveat).
  - **Prior baselines:** `Arm T` full-crop `PHerc0846B AP 0.736` / `PHerc0211 AP 0.846`; `V2.0` `PHerc0139-w040 AP 0.677`; Phase 1B (`MAIN-038`, `10.66 CU`) null (`MAIN-041`/`043`/`046`).

## Compute & storage health

- **Colab balance:** `~3,261.15 CU` (**`0.00 CU` spent** across reconciliation, rules sync, and `MAIN-047`).
- **Storage clean & verified:** `fsutil dirty query D:` = **`NOT Dirty`** (`D:` free **`1,245.39 GiB`**); full **`15.23 GiB`** SHA-256 offload completed (`paris4-title-hunt\build` + `paired_face_volumes` removed from `C:`, both `OFFLOAD_MANIFEST.json` `verified_100pc: true`) -> **`C:` free `68.46 GiB`**.
- **MIT `scrollprize/stos` staged:** SHA-pinned (`6f6e11ce85b8...`, `97.65 MiB`, `5/5` files verified) in `D:\vesuvius_data\external\stos_20261205\`.

## Jan 10 execution ladder

1. **Dec 18 Gate 1 (`<= 12 CU`) — `stos` warm-start + intensity robustness + IR/scribble loss:** Warm-start from `stos-25.57m-linear-fs4.pt` (`25.57M`, FiLM), **drop** per-`32^3` `--cdf-match`, add intensity/contrast augmentation (or papyrus-masked standardization), and train on `9 µm` clean scrolls with `stos` `CATEGORY_SHARES` sparse BCE + `Frag1` IR loss.
2. **Dec 18 Gate 2 — `2.5D -> 3D` wider-crop cubic distillation:** Add training-only wider teacher crops (`> 2.5 mm`, legal under `7b71d139`) + `sample_3d_cubic_catmull_rom` distillation (`<= 2.5 mm` student); promote only changes clearing unseen-scroll lift + opposite-vendor blind review.
3. **Dec 28 scaled run:** Scale the winning recipe across clean multi-scroll donors, verify legible strokes on `>= 512 px` blind panels with seamless matched controls, freeze weights, and execute the single locked `PHerc0841` evaluation.
4. **Jan 8 reproducibility & final dry-run:** Clean rebuild from submission repo, end-to-end `scripts/predict_z_roi.py` dry-run (`<= 2.5 mm` locality + `WEIGHTS.json` check), dual-family embargo audit, and Google Form submission ahead of **10 Jan**.
