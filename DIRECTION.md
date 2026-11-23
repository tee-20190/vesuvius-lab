# DIRECTION.md — Vesuvius Challenge North Star

**Project:** `vesuvius-lab`  
**Started:** `2026-11-21`  
**Repo:** `C:\dev\projects\active\vesuvius` | **Data Root:** `D:\vesuvius_data`

---

## North Star

**Uncover real, papyrologist-verified ancient Greek/Latin text inside unopened 79 AD Herculaneum scrolls — and solve the cross-scroll generalization & automated 3D unwrapping bottlenecks at prize-winning open-source quality.**

This project intentionally levels up beyond 2D terrestrial LiDAR detection (`DISCOVERYBREAKTHROUGH`) into **3D volumetric synchrotron micro-CT unwrapping and micro-topography ("crackle") ink detection** — running cloud-first on AWS Open Data OME-Zarr (`s3://vesuvius-challenge-open-data`) and Google Colab Pro+ GPUs (**NVIDIA L4 24 GB** for daily validation/hunting and **Blackwell 95 GB** when allocated), with zero local `C:` disk sprawl.

---

## Active 2026–2027 Prize Tracks (`scrollprize.org`)

1. **Track 1 — First Letters Prizes (`$50,000` per scroll; `$350,000` remaining across up to 7 scrolls):**
   - **Target:** First team to programmatically uncover **>= 10 legible letters within a single 4 cm^2 area** of an eligible unread scroll, open-sourcing code, data, weights, and results.
   - **Eligible scroll volumes (19) — exact `(sample_id, volume_id)` list from `scrollprize.org/prizes`, verified `2026-11-21`. Each scroll is eligible through this one volume only. Source of truth in code: `FIRST_LETTERS_ELIGIBLE_VOLUMES` in `src/vesuvius_lab/catalog.py`; check any pair with `uv run vesuvius-lab prize-check <sample> <volume> --track first_letters`.**

     | Scroll | Volume | Pixel size / energy | Also Grand Prize |
     |---|---|---|---|
     | `PHerc0125` | `20250821151825` | `9.362 um` / `113 keV` | yes |
     | `PHerc0175A` | `20250521115057` | `8.640 um` / `116 keV` | no |
     | `PHerc0175B` | `20250521125822` | `8.640 um` / `116 keV` | no |
     | `PHerc0191` | `20250821151635` | `9.362 um` / `113 keV` | yes |
     | `PHerc0257` | `20250821151750` | `9.362 um` / `113 keV` | yes |
     | `PHerc0268` | `20251110183117` | `8.640 um` / `116 keV` | yes |
     | `PHerc0358` | `20250821151737` | `9.362 um` / `113 keV` | yes |
     | `PHerc0483A` | `20250521140913` | `8.640 um` / `116 keV` | no |
     | `PHerc0483B` | `20251124083638` | `8.640 um` / `116 keV` | no |
     | `PHerc0490A` | `20250521151210` | `8.640 um` / `116 keV` | no |
     | `PHerc0490B` | `20250521151215` | `8.640 um` / `116 keV` | no |
     | `PHerc0800` | `20250521135224` | `8.640 um` / `116 keV` | yes |
     | `PHerc0813` | `20250821151723` | `9.362 um` / `113 keV` | yes |
     | `PHerc0826` | `20250821151701` | `9.362 um` / `113 keV` | yes |
     | `PHerc0846A` | `20250728152254` | `9.362 um` / `113 keV` | no |
     | `PHerc0846B` | `20250804142305` | `9.362 um` / `113 keV` | no |
     | `PHerc1203` | `20250820131727` | `9.362 um` / `113 keV` | yes |
     | `PHerc1218` | `20250521120456` | `8.640 um` / `116 keV` | yes |
     | `PHerc1545` | `20250821151648` | `9.362 um` / `113 keV` | yes |

     Only `PHerc0800` has public segments (`6`); the other 18 have none yet. All 19 have a precomputed `surface-prediction-zarr`.
   - **`PHerc1203` target volume is `20250820131727` (`9.362 um`), not the 2.4 um rescan.** `PHerc1203` `20260319130212` and `PHerc0846A` `20260319102732` (both `2.403 um`, `77 keV`) are on AWS Open Data but are **not prize volumes**; `validate_prize_volume` rejects them. Grand Prize rule: "Data derived from higher resolution scans of the submitted scroll volume cannot be used."
   - **Not First Letters targets:** `PHerc1447` and `PHerc0211` are Grand Prize only. First Letters have already been found on `PHerc0211`, `PHerc0306B` and `PHerc0343`; they serve as blind-reproduction anchors in `configs/benchmarks/cross_scroll_v1` (`CLAIMED_RECENT_FIRST_LETTERS`).
   - **Submission rule to design for:** "Ink model outputs of this region should not overlap with any training data used."
   - **Why This Matches Our Exact Superpower:** Ink on carbonized papyrus has near-zero X-ray density contrast and appears primarily via **micro-topography surface relief ("crackle")**. Models trained on Scroll 4 (`PHerc1667`) struggle to generalize to new scrolls — the exact cross-domain micro-relief generalization problem we already solved in LiDAR, elevated to 3D.

2. **Track 2 — Monthly Open-Source Progress Prizes (`$20,000` guaranteed every month):**
   - **Target:** Ship clean, reproducible open-source tooling, automated surface-tracing improvements, or generalist cross-scroll ink-detection benchmarks/weights integrated with `ScrollPrize/villa` (`vesuvius` + `VC3D`).
   - **Role:** Fastest concrete external feedback loop + non-dilutive monthly cash milestone while pushing toward First Letters and Grand Prize.

3. **Track 3 — Title Prize (`$50,000` on `PHerc. Paris. 4` / Scroll 1):**
   - **Target:** Uncover and verify the work's title / end-title (*subscriptio*) inside `PHerc. Paris. 4`, 100% programmatically from synchrotron micro-CT data with open-source code and reproducible provenance.

4. **Track 4 — 2027 Grand Prize (`$1,000,000` total: `$800k / $100k / $50k / $50k`; Deadline `2027-06-25`):**
   - **Target:** Fully digitally unroll and read a complete eligible scroll with **`<= 8 hours` of human input**, **`>= 70%` letter-by-letter legibility** per counted column, 100% programmatic from CT data, permissive open-source release.
   - **Eligible scroll volumes (13), verified `2026-11-21` (`GRAND_PRIZE_ELIGIBLE_VOLUMES`):** the 11 scrolls marked "yes" above through the same volumes, plus `PHerc0211` `20250821151803` (`9.362 um` / `113 keV`) and `PHerc1447` `20250521151220` (`8.640 um` / `116 keV`).
   - **No higher-resolution data:** nothing derived from a higher-resolution scan of the submitted scroll may be used, so the `2.403 um` `PHerc1203` volume is off-limits for a `PHerc1203` Grand Prize entry.

---

## Disciplined Execution Phases (Status: `2026-11-23`)

### Phase 0 — Day-1 Cloud-First Verification (Hours 0–48)
- [x] Initialize clean git repo (`C:\dev\projects\active\vesuvius`) + heavy data root (`D:\vesuvius_data`).
- [x] Fetch & index live 45-sample AWS Open Data catalog (`s3://vesuvius-challenge-open-data`, CC BY-NC 4.0).
- [x] Stream real OME-Zarr multiscale cross-section slices from an eligible unread scroll (`PHerc0125`) directly to `D:\vesuvius_data\slices\` without downloading the full volume.
- [x] Review official `ScrollPrize/villa` codebase (`vesuvius/ink_detection` + `VC3D` + Hugging Face `scrollprize` & community SOTA checkpoints: `argus-v3`, `argus-v3-ik-clean`, `reader-v3`) and verify exact unclaimed First Letters scroll statuses on `scrollprize.org/prizes` & `/winners` (`2026-11-21`).

### Phase 1 — Baseline Reproduction, Parity & Pre-Registered End-to-End Validation (Active)
- [x] Freeze & run sealed **`cross_scroll_v2`** on Google Colab (`PHerc0841` 3 segments; `argus_v3`, `argus_v3_ik_clean`, `reader_v3`, `ink_9um` — verified `r = 0.999995` parity against official AWS S3 `argus-v3` renders; zero-exposure Family A U-Net reaches `0.85–0.92` aligned AUC vs `0.52–0.56` reversed).
- [x] Run Step 1 live HerculeX surface-fitting & air-gap control benchmark on `PHerc0139 w040`, plus pooled direct-HTTPS S3 chunk prefetching (`36–40 ch/s` / `~80 MB/s`) and vectorized CUDA trilinear sampling (`10x` speedup on L4).
- [x] Independent audit & scientific reset (`2026-11-23`): closed ranker symmetric-noise & delamination/recto-fiber cloud false positives (`hunter.py` now scores random two-face blobs `< 15/100` and single-sided `120–300 px` clouds `< 15/100`), fixed `v8-in` 3-px border erosion & dropped coverage masks across all runners, hardened `ct_sampling.py` disk cache with SHA-256 integrity & `.absent` TTL, and built a 5-min real-GPU parity suite (`scripts/colab_gpu_parity_check.py`).
- [x] Run the 5-min real-GPU parity suite (`scripts/colab_gpu_parity_check.py`) on Colab L4 verifying CUDA vs CPU CT sampling and upstream vs port parity for `hecate_9_6um`, `ink_8um_v8in`, and `studio_softloss_20261023` (passed on clean `65c2f48`; identical CT support, max 1-level rounding diff in 1 of 884,736 voxels).
- [ ] Run pre-registered **`PHerc0841 U5` dense HerculeX-vs-published + 5-patch sparse label + blind shortlist + dual committed blind-reader validation** (`configs/evals/pherc0841_u5_v3/spec.json`, zero-exposure Family A U-Net primary, reusing independently SHA-256-verified `3,374`-piece HerculeX `U5` export) BEFORE prospectively scoring `PHerc1447` (`cross_scroll_v3`) or scaling unread-scroll hunts.
- [x] Inspect existing precomputed `surface-prediction-zarr` layers (`surface-m7-L0-th0.2.zarr`) across all 19 eligible unread scrolls (`D:\vesuvius_data\slices\unclaimed_19_first_letters_contact_sheet.png`) to rank scroll scan quality, wrap separation, and crush severity (`#1 PHerc1203` jackpot band `z0 = 9,000–14,500`, `#2 PHerc0813`, `#3 PHerc0358`, `#4 PHerc0191`).

### Phase 2 — First Monthly Prize / First Letters Push (Gated on Phase 1 Decision Rule)
- [ ] Execute the pre-registered Phase 1 branching decision:
  - **PASS:** Freeze `cross_scroll_v3` on `PHerc1447 U4` (explicitly disclosing prior recon metadata exposure: three level-3 CT cross-sections, `w058`/`w060` label counts, and published Argus/Reader model-card numbers, preserving the first prospective score seal on the frozen HerculeX-plus-ranker pipeline) and scale verified zero-exposure hunting across unclaimed First Letters scrolls (`PHerc0846A`, `PHerc0175A`, `PHerc1203`, etc.).
  - **FAIL on dense surface recovery:** Halt unread-scroll hunting and pivot directly to `surface-prediction-zarr` / surface-aware fine-tuning (fixing the true bottleneck first).
  - **PASS dense/P1, FAIL ranker:** Iterate candidate ranking on `PHerc0841 U5` and confirm prospectively on frozen `PHerc1447` before scaling.
- [ ] Require blind multi-model visual verification (and zero papyrological hallucination) before submitting any Monthly Progress, Title, or First Letters entry.
