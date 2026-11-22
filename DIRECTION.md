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
   - **Priority Eligible Unclaimed Targets (verified live in AWS Open Data `metadata.min.json` on `2026-11-21` — confirm live status on `scrollprize.org` before locking):**
     - **Standout Ultra-High-Res Zero-Segment Target:** `PHerc1203` (`2.403 um`, `2` volumes, `0` segments, precomputed `surface-prediction-zarr` on AWS!).
     - **Zero-Segment Unread Candidates (`8.640–9.362 um`, all with precomputed `surface-prediction-zarr`):** `PHerc0125`, `PHerc0191`, `PHerc0257`, `PHerc0268`, `PHerc0358`, `PHerc0813`, `PHerc0826`, `PHerc1218`, `PHerc1545`.
     - **Partially Segmented Candidates:** `PHerc0800` (`6` segments, `8.640 um`), `PHerc1447` (`18` segments, `8.640 um`).
     - **Recently Claimed Cross-Scroll Validation Anchors:** `PHerc0343` (claimed Oct 2026, Erwin Nieuwlaar) and `PHerc0211` (claimed Nov 2026, Priyank Aranke) — ideal held-out ground-truth targets for testing generalist cross-scroll ink detection!
   - **Why This Matches Our Exact Superpower:** Ink on carbonized papyrus has near-zero X-ray density contrast and appears primarily via **micro-topography surface relief ("crackle")**. Models trained on Scroll 4 (`PHerc1667`) struggle to generalize to new scrolls — the exact cross-domain micro-relief generalization problem we already solved in LiDAR, elevated to 3D.

2. **Track 2 — Monthly Open-Source Progress Prizes (`$20,000` guaranteed every month):**
   - **Target:** Ship clean, reproducible open-source tooling, automated surface-tracing improvements, or generalist cross-scroll ink-detection benchmarks/weights integrated with `ScrollPrize/villa` (`vesuvius` + `VC3D`).
   - **Role:** Fastest concrete external feedback loop + non-dilutive monthly cash milestone while pushing toward First Letters and Grand Prize.

3. **Track 3 — 2027 Grand Prize (`$1,000,000` total: `$800k / $100k / $50k / $50k`; Deadline `2027-06-25`):**
   - **Target:** Fully digitally unroll and read a complete eligible scroll with **`<= 8 hours` of human input**, **`>= 70%` letter-by-letter legibility** per counted column, 100% programmatic from CT data, permissive open-source release.

---

## Disciplined Execution Phases

### Phase 0 — Day-1 Cloud-First Verification (Hours 0–48)
- [x] Initialize clean git repo (`C:\dev\projects\active\vesuvius`) + heavy data root (`D:\vesuvius_data`).
- [x] Fetch & index live 45-sample AWS Open Data catalog (`s3://vesuvius-challenge-open-data`, CC BY-NC 4.0).
- [x] Stream real OME-Zarr multiscale cross-section slices from an eligible unread scroll (`PHerc0125`) directly to `D:\vesuvius_data\slices\` without downloading the full volume.
- [ ] Review official `ScrollPrize/villa` codebase (`vesuvius/ink_detection` + `VC3D` + Hugging Face `scrollprize` canonical checkpoints) and verify exact unclaimed First Letters scroll statuses on `scrollprize.org` & Vesuvius Discord.

### Phase 1 — Baseline Reproduction & Cross-Scroll Holdout Benchmark (Days 3–14)
- [ ] Run canonical baseline (`vesuvius` / `reader-v3` / official Hugging Face weights) on Google Colab Pro+ Blackwell (95 GB VRAM) streaming directly from AWS S3 (`us-east-1`).
- [ ] Freeze a strict **leave-one-scroll-out cross-scroll generalization benchmark (`FREEZE.json`)** across already-read scrolls/fragments (`PHercParis4`, `PHerc1667`, `PHerc0332`, `PHerc0343`, fragments) so zero scroll-memorization or leakage can sneak in.
- [ ] Inspect existing precomputed `surface-prediction-zarr` layers (`surface-m7-L0-th0.2.zarr`) on eligible unread scrolls (`PHerc0125`, `PHerc0191`, `PHerc0257`, etc.) to rank scroll scan quality, wrap separation, and crush severity.

### Phase 2 — First Monthly Prize / First Letters Push (Days 15–60)
- [ ] Target **one concrete bottleneck** where cross-model iteration + Blackwell compute can beat baseline cleanly:
  - **Option A (Generalist Cross-Scroll Ink):** Domain-invariant 3D micro-topography / multi-scale surface-crackle representations + physics/deformation augmentation beating `reader-v3` on sealed leave-one-scroll-out validation, then run blind inference on top clean wraps of an unclaimed eligible scroll.
  - **Option B (Automated Wrapping / Sheet-Tracing Bridge):** Automated ML bridge-repair across crushed/fused papyrus zones in `VC3D` / winding-field pipelines, cutting human tracing hours toward the `<= 8h` Grand Prize bar.
- [ ] Require blind multi-model visual verification (and zero papyrological hallucination) before submitting any Monthly Progress or First Letters entry.
