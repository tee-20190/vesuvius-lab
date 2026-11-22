# DIRECTION.md — Vesuvius Challenge North Star

**Project:** `vesuvius-lab`  
**Started:** `2026-11-21`  
**Repo:** `C:\dev\projects\active\vesuvius` | **Data Root:** `D:\vesuvius_data`

---

## North Star

**Uncover real, papyrologist-verified ancient Greek/Latin text inside unopened 79 AD Herculaneum scrolls — and solve the cross-scroll generalization & automated 3D unwrapping bottlenecks at prize-winning open-source quality.**

This project intentionally levels up beyond 2D terrestrial LiDAR detection (`DISCOVERYBREAKTHROUGH`) into **3D volumetric synchrotron micro-CT unwrapping and micro-topography ("crackle") ink detection** — running cloud-first on AWS Open Data OME-Zarr (`s3://vesuvius-challenge-open-data`) and Blackwell 95 GB GPUs, with zero local `C:` disk sprawl.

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

3. **Track 3 — 2027 Grand Prize (`$1,000,000` total: `$800k / $100k / $50k / $50k`; Deadline `2027-06-25`):**
   - **Target:** Fully digitally unroll and read a complete eligible scroll with **`<= 8 hours` of human input**, **`>= 70%` letter-by-letter legibility** per counted column, 100% programmatic from CT data, permissive open-source release.
   - **Eligible scroll volumes (13), verified `2026-11-21` (`GRAND_PRIZE_ELIGIBLE_VOLUMES`):** the 11 scrolls marked "yes" above through the same volumes, plus `PHerc0211` `20250821151803` (`9.362 um` / `113 keV`) and `PHerc1447` `20250521151220` (`8.640 um` / `116 keV`).
   - **No higher-resolution data:** nothing derived from a higher-resolution scan of the submitted scroll may be used, so the `2.403 um` `PHerc1203` volume is off-limits for a `PHerc1203` Grand Prize entry.

---

## Disciplined Execution Phases

### Phase 0 — Day-1 Cloud-First Verification (Hours 0–48)
- [x] Initialize clean git repo (`C:\dev\projects\active\vesuvius`) + heavy data root (`D:\vesuvius_data`).
- [x] Fetch & index live 45-sample AWS Open Data catalog (`s3://vesuvius-challenge-open-data`, CC BY-NC 4.0).
- [x] Stream real OME-Zarr multiscale cross-section slices from an eligible unread scroll (`PHerc0125`) directly to `D:\vesuvius_data\slices\` without downloading the full volume.
- [x] Review official `ScrollPrize/villa` codebase (`vesuvius/ink_detection` + `VC3D` + Hugging Face `scrollprize` & community SOTA checkpoints: `argus-v3`, `argus-v3-ik-clean`, `reader-v3`) and verify exact unclaimed First Letters scroll statuses on `scrollprize.org/prizes` & `/winners` (`2026-11-21`).

### Phase 1 — Baseline Reproduction & Cross-Scroll Holdout Benchmark (Days 3–14)
- [x] Freeze the sealed cross-scroll holdout **`cross_scroll_v2`** (`configs/benchmarks/cross_scroll_v2/manifest.json` + SHA-256 `FREEZE.json`, superseding `cross_scroll_v1` prior to any GPU scoring; checked by `uv run vesuvius-lab freeze-verify configs/benchmarks/cross_scroll_v2 --check-catalog`):
  - **Quantitative benchmark tier:** `PHerc0841` native `9.366 um` / `113 keV`, 3 segments (pinned S3 chunk + label inventories), scored against team ink labels (`registration=transferred`, `annotated_on=unknown`; pixel AUC, bAcc@0.5, descriptive best Dice, descriptive background at 80% recall, reversed-depth AUC).
  - **Qualitative blind-reproduction tier:** the claimed First Letters segments of `PHerc0343` (same-scroll fragment `PHerc0343P` inherited/trained exposure documented; qualitative pipeline reproduction only), `PHerc0211`, and `PHerc0306B` (no labels, blinded visual review only).
  - **Pinned checkpoints:** `scrollprize/ink_9um`, `domenicor046/reader-v3`, `ruiconte/argus-v3`, `l1t-w1n/argus-v3-ik-clean` (Hugging Face revision, SHA-256, and verified training-ledger provenance).
- [ ] Run pre-holdout Villa activation parity & deterministic replay gate (`scripts/colab_villa_parity_check.py`) on Google Colab Pro+ Blackwell against pinned `ScrollPrize/villa@c8f3ba45` before touching any held-out segment.
- [ ] Run the sealed `cross_scroll_v2` baselines on Google Colab Pro+ Blackwell with `scripts/colab_blackwell_baseline.py` (pure PyTorch, streams from AWS S3 `us-east-1`, verifies frozen S3 content inventories and `--parity-receipt`; reversed-depth, shifted-Z controls, and unlabeled blinded-review panels). Runner hardened and unit-tested; **not yet run on GPU**.
- [ ] Build a true off-sheet negative control. The public surface volumes are only 28–31 layers deep, so a shifted 17-layer window still contains the surface (`off_sheet: false`); INVARIANTS rule 5(b) needs a surface volume re-rendered away from the sheet.
- [x] Inspect existing precomputed `surface-prediction-zarr` layers (`surface-m7-L0-th0.2.zarr`) across all 19 eligible unread scrolls (`D:\vesuvius_data\slices\unclaimed_19_first_letters_contact_sheet.png`) to rank scroll scan quality, wrap separation, and crush severity (`#1 PHerc1203` jackpot band `z0 = 9,000–14,500`, `#2 PHerc0813`, `#3 PHerc0358`, `#4 PHerc0191`).

### Phase 2 — First Monthly Prize / First Letters Push (Days 15–60)
- [ ] Target **one concrete bottleneck** where cross-model iteration + Blackwell compute can beat baseline cleanly:
  - **Option A (Generalist Cross-Scroll Ink):** Domain-invariant 3D micro-topography / multi-scale surface-crackle representations + physics/deformation augmentation beating `reader-v3` on sealed leave-one-scroll-out validation, then run blind inference on top clean wraps of an unclaimed eligible scroll.
  - **Option B (Automated Wrapping / Sheet-Tracing Bridge):** Automated ML bridge-repair across crushed/fused papyrus zones in `VC3D` / winding-field pipelines, cutting human tracing hours toward the `<= 8h` Grand Prize bar.
- [ ] Require blind multi-model visual verification (and zero papyrological hallucination) before submitting any Monthly Progress or First Letters entry.
