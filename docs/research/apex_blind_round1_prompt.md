# Independent Blind Architecture & Strategy Prompt (Round 1 — Zero Anchoring)

You are an independent first-principles scientific & ML systems architect advising a research team competing for the **Vesuvius Challenge `$150,000` 3D Ink Detection Prize (Deadline: Jan 10, 2027)** and **`$20,000` Monthly Open-Source Progress Prizes**.

Another independent frontier AI family is receiving this exact same problem packet in parallel. In Round 2, all proposals will be anonymized and cross-examined adversarially until independent reviewers converge on ONE decisive, high-conviction execution plan.

## Rules for Your Response
- **Think big from first principles.** Do NOT default to timid incremental tweaks if a stronger physics, representation, or scale-up paradigm dominates within the 38-day window and `3,273 + 2,000/mo` Colab GPU compute budget.
- **Respect every hard prize rule and empirical falsification below.** Do not re-propose dead ends already falsified on real scans unless you identify a concrete physical mechanism that breaks the failure mode.
- **Do NOT mention your model name or AI vendor** (so your response can be blind-judged verbatim in Round 2).

## Required Output Sections
1. **Core `$150,000` 3D Ink Detection Architecture & Supervision Plan:** Exact input/output tensor geometry (`<= 2.5 mm` single crop, `0` external mesh, universal weights), how you exploit legal high-res / IR / `DINOVOL` / multi-scroll data without touching GP-13 highest-z thirds, how you eliminate verso/neighbor-sheet bleed, and how you get **crisp, papyrologist-readable Greek strokes** (not `40-50 px` probability clouds) on native `8.64-9.362 um` scrolls.
2. **Synergistic December `$20,000` Open-Source Progress Prize Strategy:** Either an early-December open-source release directly spun out of Track 1 OR one uncrowded high-pain unwrapping target (`9 um` `vc_wgraph` OOM / `8-9 um` `kollesis`), with zero collision against the listed open `ScrollPrize/villa` PRs.
3. **Staged Compute & Falsification Schedule (`0 CU` -> `<= 30 CU` -> `100-800+ CU`):** Exact cloud offloading plan (`30 TB` Drive + `CPU-hm` + `G4` 96 GB Blackwell / `H100` / `A100`) and hard quantitative + visual Greek-stroke kill/go gates on `PHerc0846B` and `PHerc0211` before touching any GP-13 reserved top-third.
4. **Top 3 Failure Modes That Could Sink Your Own Proposal** — and the cheapest decisive experiment to test each one first.

---

# Clean-Room Problem & Evidence Brief — Vesuvius Challenge (`2026-12-03`)

> **Purpose:** Unanchored, self-contained technical packet for independent first-principles architecture & campaign design. All constraints, organizer rulings, community datasets, and empirical measurements below are verified ground truth as of `2026-12-03`.

---

## 1. Dual Prize Objectives & Hard Official Rules (`ScrollPrize/villa/scrollprize.org/docs/34_prizes.md`)

### Target #1 — `$150,000` 3D Ink Detection Prize (Deadline: `2027-01-10 23:59 PT` — 38 Days Remaining)
- **Task:** Detect carbon ink directly inside raw 3D synchrotron micro-CT volumes **without relying on an external segmentation or mesh**.
- **Strict Inference Constraints:**
  - Single 3D crop input **at most `2.5 mm` per side** (`256 x 256 x 256` voxels at `9 um` is explicitly permitted).
  - Zero dependence on any external segmentation, mesh, or voxels outside the crop (you **may** predict intermediate surfaces/fibers inside the same crop).
  - Post-processing may use ONLY within-crop information, EXCEPT simple averaging/weighted blending of overlapping adjacent crop predictions.
  - **One single universal model** (one set of weights & settings) applied unchanged across all evaluation scrolls (no per-scroll tuning).
- **Judging & Evaluation Mechanics:**
  - Evaluated on the **highest-z third** of each of the `13` Grand Prize `8-9 um` scroll volumes (`floor(2*Z/3)` in the zarr; verified exact by organizer `sean` on `2026-12-02`: *"The highest z coordinates in the zarr"*).
  - **Qualifying Bar:** `>= 10` consecutive legible Greek/Latin letters (on 1 or 2 consecutive lines) in `>= 5` of the `13` reserved scroll regions; among qualifiers, most total readable text (complete words, sentences, columns > isolated letters) wins. Partial/best-effort award clause exists if no submission hits the full bar.
  - **Single-Sheet Recto Localization (Critical):** *"We evaluate predictions within a thin slab around the recto, and strongly favour ink that is well localised to a single sheet, without bleeding onto neighbouring sheets."* Organizer `Forrest` (`#general`, `2026-12-02`) confirmed judges composite 3D ink across a thin slab of layers in front/behind the `tifxyz` recto mesh — meaning **false detections on verso or neighboring wraps ruin readability**, whereas `±3-4 vx` sheet-tracking error is tolerated if ink is clean and single-sheet localized.
- **Holdout Firewall & Explicit Legal Unlocks (`PR #2830`, `PR #2836`, `Paul` & `sean` Dec 2 Discord):**
  - **STRICT BAN:** Zero training, fine-tuning, self-supervised pretraining, distillation, pseudo-labels, or manual labels drawn from the GP-13 highest-z thirds (or any scan at any resolution physically overlapping those top-thirds). *(The 13 GP scrolls are `PHerc0125`, `PHerc0191`, `PHerc0211`, `PHerc0257`, `PHerc0268`, `PHerc0358`, `PHerc0800`, `PHerc0813`, `PHerc0826`, `PHerc1203`, `PHerc1218`, `PHerc1447`, `PHerc1545`.)*
  - **EXPLICIT `DINOVOL` EXEMPTION (`PR #2836`, merged `2026-12-02`):** ALL official Vesuvius Challenge `DINOVOL` checkpoints on `huggingface.co/scrollprize` are **exempt from the reserved-third ban** — they may be used as teacher, initialization, or component even if pretrained on reserved regions.
  - **EXPLICIT PRETRAINED COMPONENT CLEARANCE (`Paul`, `2026-12-02`):** Pretrained community surface/ink models trained outside reserved regions may be used **without retraining**; `reader-v3` and `reader-v4` (trained strictly on non-GP scrolls `0139, 0009B, 0172, 0500P2, 0814, 1667, Paris4, 0343P`) are explicitly cleared.
  - **EXPLICIT HIGH-RESOLUTION DATA UNLOCK (`34_prizes.md` verbatim):** ***"All other data, at any resolution, is yours to use however you like."*** This explicitly permits training on `2.4 um` `PHerc0846A` (non-GP), `2.4/1.129 um` `PHerc. Paris. 4`, `3.24 um` `PHerc1667`, `0.55/2.215 um` `PHerc0500P2`, `PHerc0139`, `PHerc0009B`, `PHerc0814`, `PHerc0846B`, lower 2/3 (`< floor(2*Z/3)`) of GP-13 scrolls (including `2.4 um` `PHerc1203` strictly below its z-cut), and optical IR fragments (`Frag1..Frag5` + 7 new IR fragments being scanned this week!).
  - **Internal Holdout Hygiene:** Keep `PHerc0841` sealed for final internal checks; note that a community `#robots` audit flagged that released `DINOVOL` checkpoints saw `27/28` open ink labels during pretraining (verify which scrolls are truly unseen before trusting `DINOVOL` local val numbers).

### Target #2 — `$20,000` Monthly Open-Source Progress Prizes (`34_prizes.md` + `Paul` Nov 2026 Awards)
- **Structure:** **`$20,000` guaranteed EVERY month** to the Best Submission of the Month (`$590K/yr` pool with `$20K / $10K / $5K / $2.5K / $1K` tiers).
- **What Actually Wins vs. What Gets Rejected:**
  - **Wins `$20K` / `$5K`:** Early-month releases of **core unwrapping or ink-detection models/pipelines** that the community & Annotation Team immediately adopt (Oct `$20K`: Jaime Lomeli-Rodriguez `HercUNet`/`HercuViT`; Oct `$5K`: Domenico Russo `reader-v3`; and on `2026-11-22`, 8 days before month-end, `Paul` posted: *"so far this month there's no clear front-runner for the $20K top prize..."*).
  - **Rejected / Low EV:** Standalone analytic, auditing, or evaluation tools are **explicitly discouraged** (`34_prizes.md`); small bug-fix payouts (`$250-$500`) are being tightened further (`Paul`, `2026-11-13`).
- **Live Uncrowded High-Demand Gaps Surfaced in Discord (`2026-12-01..03`) — Zero Collision With Open `villa` PRs (`#2802..#2854`):**
  1. **Early-Dec Open-Source 3D Ink / `DINOVOL`-to-`3D-UNet` Anti-Bleed Suite** (100% synergistic with Track #1).
  2. **`9 um` Scalable Global Fiber Winding Graph Solver (`vc_wgraph`):** `Swedisch_Fish` & `waldkauz` (`#show-and-tell`, `2026-12-03`) reported `vc_wgraph extract` **OOM-kills at `278 GB` RAM** on `9.362 um` `PHerc0358` because it was only tuned/tested on `2.4 um` data (only minor config PR `#2852` exists).
  3. **Automated `8-9 um` `kollesis` (Double-Layer Papyrus Seam) Detector:** `Qual`, `Abd Elilah`, and `waldkauz` (`#general`, `2026-12-02`) flagged `kollesis` as an unsolved bottleneck that turns 3D ink renders into blobby clouds when unsegmented (`2.4 um -> 9 um` supervision open).
  - **Already Covered by Active Competitor PRs/Repos (DO NOT DUPLICATE):** Remote flat-ink chunk cache (`#2838`), `render_ink` cache (`#2846`), `finalize_outputs` sparse/RAM limits (`#2832/#2833`), `extract_sparse_ome_zarr`/`tifs_to_ome_zarr`/`labels_to_zarr`/`intensity_properties`/`lasagna` speedups (`#2821-#2826`), `vc_reader` NEON/WAL/CA (`#2837/#2814/#2850`), `reader-v4` loader (`#2802`), native 3D ink resume journal (`#2818`), `GrowPatch` direction fields (`#2827`), `spiral-fitting` `grad_mag` loss & aarch64 GPU (`#2840/#2843`), `Trace2CP` overlap (`#2847`), `ElaiWK` anti-bleed eval script, `ATLAS 15k` (`Qual`), `ScrollFiesta!` (`Hari Seldon`), `winding-field` (`LimeGS`).

---

## 2. Compute, Storage & Engineering Envelope

- **Cloud Compute (Google Colab Ultra):** **`3,272.73 CU` banked right now + `+2,000 CU/month` automatic replenishment (90-day rollover)**!
  - Top-tier GPUs: **`G4` NVIDIA Blackwell (`96 GB` VRAM)**, **`H100` (`80 GB`)**, **`A100` (`40/80 GB`)**, up to **3 concurrent slots**.
  - Dirt-cheap off-GPU Linux workers: **`CPU-hm` (`8 vCPU`, `53.5 GB` RAM, `0.26 CU/hr` — `10 CU` = `38 hours` right next to AWS S3 `us-east-1`!)**.
  - **Hardware Law:** NEVER run CPU S3 crop caching or VC3D growth on GPU VMs (previous run wasted `63%` of billed A100 hours on CPU S3 I/O). Pre-stage compact `uint8/int8` shard banks once on `CPU-hm` onto **`30 TB` Google Drive (`colab drivemount`, confirmed same account)** so top-tier GPUs train at `>= 85%` pure GPU utilization with zero S3 wait!
- **Local Workstation:** Windows `12-thread CPU`, `15.9 GB` RAM, CPU-only (`C: 20 GB` free, `D: 1.29 TB` free). Strictly used as the **Air-Traffic Control Tower** + lightweight verification/blind reading.

---

## 3. Live Synchrotron Physics & Organizer/Community Intelligence (`Dec 2-3, 2026`)

- **Imaging Physics (`37_2026_open_problems.md`):**
  - GP target scans are **native `8.640-9.362 um` isotropic voxels, `110-116 keV`, `~1.2 m` propagation distance** (high phase contrast, but severe beam decohesion "haze" in densely compressed carbonized fiber lumen regions).
  - Rescans are **`2.4 um`, `78 keV`, `22 cm` propagation distance** (cleaner layer separation, less haze). Downscaled `9.6 um` `Paris 4` retains higher sharpness than native `9 um` ESRF scans (`Jason`, `#general`, `2026-12-02`) — domain gap between downscaled `2.4 um` and native `8-9 um` is real!
  - Carbon ink on carbonized papyrus has near-zero attenuation contrast; signal lives in **micro-topography ("crackle"/surface relief), phase-shift fringes, local texture, and strict recto-vs-verso asymmetry** (`10 um` features dead at `0.00006` MTF; `30-50 um` survives `0.388-0.712`; `250-800 um` envelope `0.987-0.999`).
- **Organizer 3D Ink Insights (`sean` & `Jordi`, `#general`, `2026-12-02`):**
  - `Jordi`: Extruding 2D labels back into 3D volumes only produced coarse "probability clouds." *"The game changer was when with DINO we obtained thousands of accurate 3D labels 'for free'... because dino tokenizes the image/volume, so eventually you have embeddings that are 'pixelated', and a UNet is able to take over, and learn the fine details from that supervision. We are talking about DINO ViT here. I don't think we ever tried a DINO on top of a CNN."*
  - `sean`: *"I think the best starting point would be to take the `dinovol` model I trained (the `ps256` one) and instead change the training to be more ink focused. Right now its more surface/fiber focused, but I had it more ink focused early on and it seemed to work reasonably well for ink just in the PCA."*
- **Open Community Datasets & Tools Ready Immediately (Filter Strictly `< z_holdout_min` on GP-13):**
  1. Official `huggingface.co/scrollprize` `DINOVOL` checkpoints (incl. `ps256`; explicitly exempt via `PR #2836`).
  2. `PR #2835` (`Fragment IR alignment`, merged `2026-12-02` by `Paul`: `register_ir.py`, `optimise_mosaic.py`) + **7 new fragments with IR imagery being scanned this week** (`Paul`, `2026-12-02`) — fixes severe fragment-to-CT label misalignment (`Forrest`/`Qual`, `2026-12-01`) and enables **continuous IR density supervision** directly on CT.
  3. `ATLAS 15k` recto surface dataset (`14,678` patches across `28` scrolls at `8-9 um`) + `atlas-mini-h` (`DINOVOL` surface fine-tune beating `surface_m7_nnunet` in dense `PHerc0358`, `Qual`, `2026-11-27`).
  4. Unified multi-source Herculaneum ink labels (`VSkinox` / `vincentl065` on HF) + `praveenperera/afv-v2-fibers` (all 20 prize scrolls) + cleared `reader-v3` & `reader-v4`.

---

## 4. Raw Empirical Ledger Facts (Proven Signals & Falsified Dead Ends — Zero Spin)

### Proven Measurements on Real `8-9 um` Scrolls
1. **Known-Answer Positive Controls Already Cached:** `PHerc0846B` awarded passage (`apanta`, non-GP `9.362 um`) and `PHerc0211_crop1711` (`z=[8100..8740]`, `39.4 mm` below GP cut `12,944`) + `PHerc0139-w040` + `PHerc0814`.
2. **In-Crop 3D Local Geometry Works Without External Meshes:** Fitting a 5-parameter quadratic sheet foliation inside a raw `256^3` (`2.40 mm`) `PHerc0846B` cube matched the unseen awarded mesh to `MAE = 1.85 vx` (`17.4 um`), `p50 = 1.43 vx`. Feeding those local projections into cleared stock 2.5D teachers (`reader-v3/v4/argus-v3-ik-clean`, zero training, `~12 CU` A100) localized ink on `PHerc0846B_apanta` (`AP = 0.7359`, `+0.525` lift, `Dice = 0.659`, dropping `-0.221` at `+48 um`) and `PHerc0211_crop1711` (`AP = 0.3262`, `4.12x` prev, `+48 um` halved to `0.166`) — **HOWEVER**, visual inspection showed **~40-50 px blurry blobs over a `~0.34` grey floor** (unreadable to human/blind readers), traced to 4-way max across orientations + `s_stride=4` / `±28 um` splatting + unpadded `256 px` crop edges.
3. **Analytic Custom-Autograd 3D Catmull-Rom + `15.8M` `160^3` GroupNorm ResUNet:** Cut `160^3` VRAM from `46.09 GB -> 2.78 GB` (`15.3/40.9 GB` training VRAM), achieving our first cross-scroll raw-3D signal on unseen `PHerc0139-w040` (`AP = 0.6765`, `+0.213` lift in `306` updates).
4. **Polarity, Chirality & Regularization Signals:**
   - **Drop Z-flip & enforce upright recto handedness (`det = +1`):** `59.4%` of VC3D patches have `det = -1` horizontal mirror-reversal; dropping Z-flip improves `9 um` ink (`Jmsteph` Nov 28).
   - **Blank-surround shift:** Pure 2.5D models lose `23.6%-30.9%` of unseen `PHerc0814` TPs when outer surround is blanked; protected-core blank-surround augmentation slashed shift `8.4x` and lifted retention `+10.7 pp`.
   - **Checkpoint weight averaging:** Reported to lift held-out `9 um` ink AUC from `0.839 -> 0.923` (`#ink-detection`).
   - **Zero-label physical crackle/relief baseline:** Achieved `0.7115-0.7554` AUC (`3.4-3.65x` fwd/rev) with zero trained weights on `PHerc0846B`/`PHerc0139`, exposing blank recto burnishing baseline (`+0.0226`) and fused-verso contamination on `PHerc0211`.

### Permanently Falsified Dead Ends (DO NOT REPEAT!)
1. **Tiny scratch 3D U-Nets (`732K` `96^3`) on `~56` blocks:** Memorized training blocks (`0.90-0.96 AP`) and collapsed to chance (`0.40 AP`) `1.5 mm` away. Root causes quantified: `56`-block memorization, `44.6%` mesh normal drift, `84.13%` bright neighbor wraps mislabeled `recto=0`, and severe label misalignments (`PHerc0009B` `[-5,-8]` UV shift; `HF65` up to `286 px` shift in `Issue #2370`; `vc_transform_geom` `7.4 px` shift in `Issue #2243`).
2. **Multiplicative `h * k` (surface-prob × ink-prob) head:** Hurt cross-scroll `PHerc0139` (`-0.0272 AP`) because mislabeled bright neighbor wraps crushed `h * k < 0.5`; raw `k.sigmoid()` beat `h * k` consistently.
3. **Frozen `DinoVol v2` (`260M` ViT) linear probe:** Cross-scroll Double-LOSO `0.6899` vs shuffled `0.8472` (`net = -0.1574`, pure scroll-ID bias).
4. **Naive fiber background subtraction (`Jmsteph` Nov 29):** Subtracting deeper-layer median (`6-10 vx` away) hurt `-3 pts` on `PHerc0846A`; in-plane straight-fiber softening was flat (`±1 pt`).
5. **Standalone handcrafted CT physics hard vetoes & naive domain-invariance losses (`GRL`/`V-REx`/`GroupDRO`/`Fishr`/`clDice`):** Univariate AUCs `0.385-0.554` (chance) and no cross-scroll gain.
6. **Cold-start tiny 3D branch multiplied into warm 2.5D backbone (`500` steps):** `31x` recall collapse on unseen `PHerc0846B`.
7. **Correlated 2.5D false positives on crushed/adhered papyrus:** Across 15 blind First Letters waves (`0/184` negative-control FPs across calibrated blind readers), stock 2.5D models produced high-ratio false positives on adhered/delaminated pockets (and note our 5 fine-tuned First Letters HN checkpoints touched GP-13 top-thirds and are **STRICTLY BANNED** from `$150K` 3D Ink).

---

## 5. Verified Factual Clarifications (Official Submission Mechanics & Provenance Audit)

### 5.1 Official `$150,000` Submission Format & Exact Reserved-Domain Tile Counts
- **Verbatim `34_prizes.md` Submission Rule:** Entrants do **NOT** upload multi-TB pre-computed predictions across all 13 GP scrolls. Instead:
  - *"Include: code, model weights, a script that runs inference on a whole volume or on a z-range of one (z-ROI), instructions for running it, and a short write-up of your method. List every volume and region used in training, with coordinates, so we can verify none overlaps a reserved region."*
  - *"Your submission does not need to be open source when you submit it, but to be eligible, your code, model weights and training data must be publicly released under an open license by the deadline."*
  - *"We may also evaluate on additional unreleased data."*
- **Implication:** Judges execute the submitted `z-ROI` inference script + weights directly. Exact bounding geometry from `configs/gp_top_third_holdout.json` (`5ba6f0d5`) across all 13 GP reserved top-thirds (`[floor(2*Z/3), Z-1]`) is **`6,035,426,819,934` voxels (`6.035 TB` uint8) = `1,505,939` tiles at stride `160` (`885,064` tiles at stride `192`)**. Fast per-crop throughput and bounded memory remain essential for judge execution and dev validation, **without** a multi-TB Google Drive top-third upload bottleneck.

### 5.2 Audited Checkpoint & Dataset Provenance (`configs/gp_top_third_holdout.json` `5ba6f0d5`)
- **`scrollprize/dinovol_v2_ps8_with_paris4_352500` (`sha256: e041ca87`):** `gp13_intersection = []`; published training parents are strictly `PHerc0009B, 0500P2, 0814, 1299, 0343P, 0332, 0139, MAN5, 1451, MANB, Paris4` — **zero exposure to `PHerc0846B`, `PHerc0211`, or `PHerc0841`**.
- **`scrollprize/ink_3d_dino_guided` (`sha256: 5a148c2c`):** Includes **`PHerc0841`** in `named_surface_teacher_parents` (excludes `PHerc0846B` and `PHerc0211`).
- **Newer Oct 2026 `scrollprize` `DINOVOL` checkpoints (`dinovol_8um_ps192_102126`, `dinovol_ps8_9.6um_101626`, `g256_compassrope_qknorm_step_781000`):** `data.pkl` lists all 13 GP canonical CT paths — **explicitly prize-legal via `PR #2836`**, though non-blind to unlabeled GP-13 CT exposure.
- **`vincentl065/herculaneum-ink-labels` (`rev 65dec0e2`) identity audit:** `74` of `81` `retraced_9um` rows declared under `PHerc1667` physically belong to `PHercParis4` (splits MUST group by true physical parent).
- **`PHerc1203` `2.403 um` rescan (`20260319130212`):** Registered coarse `L0` z-envelope `[7819, 11918]` sits `733` slices below `PHerc1203` `z_holdout_min = 12,651`.
- **Unverified Third-Party Assets Excluded by Default:** `atlas-mini-h` (community fine-tune on `ATLAS 15k`, NOT covered by `PR #2836`) and `argus-v3-ik-clean` (not on Paul's written cleared list) remain excluded unless explicitly cleared in writing.

### 5.3 Convergence Vote Scope (`Stage 0 + Bounded Stage 1 Pilot`, Scale-Up Strictly Gated)
- Large scale-up funding (`100-800+ CU`) is **NOT** pre-committed unconditionally; it is strictly withheld behind passing the bounded initial pilot (`Stage 0 + Stage 1`, `<= 50 CU` total) on blind native legibility, wrong-face bleed reduction, and measured end-to-end throughput.
- In Round 2+, vote **`CONVERGED_GO`** if the concrete **Stage-0 + Bounded Stage-1 Falsification Pilot + Conditional Scale-Up Gate** has zero unresolved prize-rule or physics blockers and clear, reachable kill/go gates (do NOT vote `ITERATE` solely because Stage 1 has not yet been executed).
