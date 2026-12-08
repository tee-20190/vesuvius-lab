# Phase B Blind Convergence Council — Unified Synthesis & Execution Plan

> **Status:** **UNANIMOUS BLIND `CONVERGED_GO`** (`Claude Opus 5.5` + `Codex GPT-6.2 Sol`, incorporating clean-room `Gemini 4 Neon` Round-1 design) | **Colab Spend:** `0.00 CU/hr` (`0` active VMs, `3,272.73 CU` banked + `2,000 CU/mo`) | **Code Trunk:** `main@b87fd10` (`0` drift)
> **Source Logs:** [v1 COUNCIL_SUMMARY.json](file:///D:/vesuvius_data/outputs/council_20261203_phase_b/COUNCIL_SUMMARY.json) (`3` rounds: `Claude GO`, `Codex ITERATE`) &rarr; [v2 COUNCIL_SUMMARY.json](file:///D:/vesuvius_data/outputs/council_20261203_phase_b_v2/COUNCIL_SUMMARY.json) (`2` rounds: **`Claude CONVERGED_GO` + `Codex CONVERGED_GO`**)

---

## 1. Executive Summary & Convergence Trail

Across **5 anonymized clean-room rounds** (Phase B v1: 3 rounds; Phase B v2: 2 rounds after adding verbatim `34_prizes.md` submission rules and `configs/gp_top_third_holdout.json` provenance facts), three independent model families (`Claude Opus 5.5`, `Codex GPT-6.2 Sol`, `Gemini 4 Neon`) independently invented competing architectures, cross-examined every physics/rule/compute flaw under vendor-scrubbed anonymization, and converged unanimously on ONE bounded, high-EV execution plan:

| Pass | Rounds | `Claude Opus 5.5` (`medium`) | `Codex GPT-6.2 Sol` (`medium`) | Key Outcome |
| --- | :---: | :---: | :---: | --- |
| **Phase B v1** ([BRIEF.md](file:///D:/vesuvius_data/outputs/council_20261203_phase_b/BRIEF.md)) | 3 | `CONVERGED_GO` | `ITERATE` | Caught 20+ fatal rule, leakage, memory, & tile-count bugs; exposed missing `34_prizes.md` submission & `0841`/`DINOVOL` facts |
| **Phase B v2** ([BRIEF_V2.md](file:///D:/vesuvius_data/outputs/council_20261203_phase_b_v2/BRIEF_V2.md)) | 2 | **`CONVERGED_GO`** | **`CONVERGED_GO`** | **Unanimous `CONVERGED_GO`** on compact paired-face 3D CNN + bounded `<= 50 CU` Stage-0/Stage-1 falsification pilot (`100+ CU` scale strictly gated) |

---

## 2. Critical Landmines Defused Before Spending `0.01 CU`

> [!IMPORTANT]
> Running blind multi-round adversarial review at `0.00 CU/hr` prevented multiple **disqualifying prize-rule violations**, **severe validation leaks**, and **100&times; compute/memory miscalculations**.

### A. Prize-Rule & Eligibility Disqualifiers Caught
1. **Jan 11 Open-Source Release = Disqualification:** `34_prizes.md` requires code, weights, **and training data** publicly released under an open license **BY `Jan 10, 2027 23:59 PT`**. Target public release: **Jan 9** (24-hour safety buffer).
2. **Judges Execute Our `z-ROI` Script (No `6 TB` Prediction Upload Needed):** Verbatim `34_prizes.md` requires submitting `code + weights + whole-volume/z-ROI script + instructions + write-up + training coordinate list`. Exact GP-13 reserved top-third bounding volume from [gp_top_third_holdout.json](file:///C:/dev/projects/active/vesuvius/configs/gp_top_third_holdout.json) is **`6,035,426,819,934` voxels (`6.035 TB` uint8) = `1,505,939` stride-160 tiles (`885,064` stride-192 tiles)** &rarr; fast per-crop runtime (`<= 150 ms/tile`) and bounded VRAM/RAM are mission-critical for judge execution, with **zero** multi-TB Google Drive top-third staging bottleneck.
3. **Strict `<= 2.5 mm` Crop Cap Across Every Path (Including Fallback):** A `320^3` padded diagnostic/fallback spans `3.00 mm` at `9.362 um` &rarr; **banned**. Every inference path MUST use **`256^3`** (`2.212–2.397 mm <= 2.5 mm`).
4. **Unverified Third-Party Checkpoints Excluded:** `atlas-mini-h` (community `ATLAS 15k` fine-tune; NOT covered by `PR #2836`'s official `huggingface.co/scrollprize` `DINOVOL` exemption) and `argus-v3-ik-clean` (not on Paul's written cleared list) are excluded by default.
5. **Single Universal Checkpoint Law:** No cross-architecture output blends (`0.8 Hybrid + 0.2 PureCNN` rejected), no voxel-spacing scalar input (scroll-ID shortcut), and no per-scroll intensity statistics.

### B. Validation & Teacher Leakage Bugs Caught
1. **Whole-Scroll Control Exclusions:** Exclude **ALL of `PHerc0846B` and ALL of `PHerc0211`** (not just a `±3 mm` moat!) from every training, calibration, and pseudo-label tier. Exclude `2.4 um` `PHerc0846A` until physical disjointness from `0846B` is verified.
2. **Audited Checkpoint Provenance ([gp_top_third_holdout.json](file:///C:/dev/projects/active/vesuvius/configs/gp_top_third_holdout.json)):**
   - **ONLY clean `DINOVOL` teacher for blind validation:** `scrollprize/dinovol_v2_ps8_with_paris4_352500` (`e041ca87`: `gp13_intersection = []`, excludes `0846B`, `0211`, AND `0841`).
   - **Excluded:** `scrollprize/ink_3d_dino_guided` (`5a148c2c`, saw `PHerc0841` in surface-teacher parents) and all 5 legacy First Letters HN checkpoints.
   - **Non-blind diagnostics only:** `PHerc0139-w040` and `PHerc0814` (inside `reader-v3/v4` & `e041ca87` training parents).
   - **Physical-parent split correction:** `74` of `81` `vincentl065` `retraced_9um` rows declared as `PHerc1667` physically belong to `PHercParis4`.
3. **Mandatory `det = +1` Label Canonicalization:** `59.4%` of VC3D-derived patches have `det = -1` horizontal mirror-reversal; canonicalizing labels to `det = +1` *before* training is mandatory alongside `det = +1` rotations.
4. **Control Reference Integrity:** `PHerc0846B` `ΑΠΑΝΤΑ` is a **6-letter** engineering control (not 8), and `PHerc0211_crop1711` must have a certified/sequestered continuous 10-letter reference (or predeclared legal scroll-disjoint fallback) frozen *before* opening candidate renders.

### C. Physics, Memory & Throughput Traps Defused
1. **Runtime ViT + All-Voxel Sampling Killed for Inference:** Global attention over `256^3` at `ps8` (`1.07B` token pairs/head/layer) plus all-voxel 9-tap `grid_sample` (`1.21B` values = `2.42 GB` in `bf16` for 1 tensor) would blow up judge execution by `20–100×`. Moving `e041ca87` to an **offline training-only feature teacher** and evaluating the paired-face raw-CT sampler **only at mid-sheet ridge anchors** slashes runtime to **`<= 150 ms/tile` (`~31–37` H100-hrs for all reserved regions)**.
2. **Unconstrained Normal Confidence & Hard `h*k` Replaced:** Explicitly supervise face resolvability (`1` separable, `0` fused/adhered), enforce axis-reversal + face-swap equivariance, write narrow `<= ±2 vx` bands at uniquely owned recto anchors, and **abstain (`0`) on unresolved fused contacts** (counting abstentions explicitly against recall).
3. **Standalone December `Kollesis3D` Killed:** Independently rejected by both `Claude` and `Codex` due to lack of validated `8–9 um` ground-truth seam labels before mid-December.

---

## 3. Converged `$150,000` 3D Ink Architecture (`Compact Paired-Face 3D Student`)

```mermaid
flowchart LR
    X["Raw CT Crop 1x256^3 uint8 (<=2.40 mm) + Otsu Crop-Local Norm"] --> P["Lossless 2^3 Pack (8x128^3)"]
    P --> E["5-Stage GroupNorm Depthwise 3D ResUNet (32/48/80/128/192)"]
    E --> D["Skip Decoder -> Unpack 16x256^3 Native Slab Head"]
    D --> G["Geometry: Mid-Sheet Ridge, Axis, 2 Face Offsets, Recto Side, Resolvability"]
    G --> A["Local Ridge Anchors + Raw 1-vx Normal/Tangent CT Taps (Both Faces)"]
    A --> I["Paired-Face Pointwise Ink MLP (Recto vs Verso Logits + Ranking Loss)"]
    I --> W["Unique-Owner Narrow Writeout (<= +/-2 vx, Abstain=0 on Unresolved)"]
    W --> B["Stride-160 (192^3 Core, 32 vx Context) Cosine Overlap Blend"]
    T["Offline Teacher Only: Audited DINOVOL e041ca87 (Zero GP-13/0846B/0211/0841)"] -. "Stage-1 A/B Feature Match (16^3/32^3)" .-> E
```

- **Core Input/Output Contract:** Single `SHA-256`-locked checkpoint and config across all 13 scrolls; `1 × 256^3` uint8 input (`2.21–2.40 mm`), crop-local Otsu non-air percentile normalization + finite-boundary validity mask, **stride-160** retaining central `192^3` (`>= 32 vx` real context margin on every face, resolving Codex's `16 vx` margin critique against blank-surround shift; stride-192 tested in A/B), deterministic cosine overlap blending with denominator normalization, **zero** external mesh, **zero** runtime ViT/teacher, **zero** occupancy skips (until zero-ink-drop validated), and **zero** TTA unless throughput stays `<= 150 ms/tile`.
- **Anti-Bleed & Crispness Mechanism:** Native `1 vx` raw-CT sampling at both predicted faces around mid-sheet anchors (no `s_stride=4`, no 4-way orientation-max, no `±28 um` splat, no `h*k` multiplication), paired recto-vs-verso ranking loss + verified blank/crushed hard negatives + unlabeled neighbor rectos marked `IGNORE` + projected-2D stroke-edge Dice/BCE.

---

## 4. Bounded Staged Compute & Falsification Schedule (`<= 50 CU` Committed Cap)

> [!NOTE]
> **Hard Budget Firewall:** Only **Stage 0 + Stage 1 (`<= 45–50 CU` total)** is authorized upon approval. All **Stage 2 (`100 -> 300 -> 800 CU`)** scale-up tranches remain strictly locked behind Stage 1 passing blind reading, wrong-face spill, and throughput gates.

| Stage | Window | Budget | Work & Offloading (`CPU-hm` &rarr; `30 TB` Drive &rarr; `G4`/`H100`/`A100`) | Hard Kill / Go Gates |
| --- | --- | :---: | --- | --- |
| **Stage 0: Lock, Firewall & `0-CU` Diagnostics** | `Dec 3–5` | **`0 GPU CU`** (`<= 5 CU` `CPU-hm`) | 1. CI firewall vs [gp_top_third_holdout.json](file:///C:/dev/projects/active/vesuvius/configs/gp_top_third_holdout.json) (`5ba6f0d5`), open-license manifest, `det=+1` label canonicalization, whole-scroll exclusions (`0846B`, `0211`, `0841`), physical-parent split (`1667->Paris4`).<br>2. **`S0-RENDERER` (`0 GPU CU`):** Re-render cached `reader-v3/v4` on `0846B`/`0211` at `s_stride=1`, no orientation-max, `32+ vx` pad, `±2 vx` shell.<br>3. **`S0-POLARITY` (`0 GPU CU`):** Structure-tensor recto/verso test stratified by `T_local < 12 vx` vs `>= 12 vx`.<br>4. Synthetic multi-wrap tests (axis-reversal+face-swap, `±2 vx` writeout, shifted-grid blending) + `PHerc1203` `2.4 <-> 9 um` fit check + freeze certified `0211` (or legal fallback) 10-letter reference. | `0` firewall violations; `S0-RENDERER` diagnoses blob root cause (target width `<= 15 px`, floor `<= 0.12`); synthetic shifted-grid F1 loss `<= 0.03`; certified positive & negative control panels frozen before opening candidate renders. |
| **Stage 1: Bounded Falsification Pilot** | `Dec 5–10` | **`<= 45–50 CU` total** (incl. Stage-0 `CPU-hm` staging) | Pre-stage compact `uint8` shards on `CPU-hm` &rarr; Drive (`>= 85%` GPU util). Train **Paired-Face 3D Student** head-to-head: **(a) teacher-free native core** vs **(b) offline `e041ca87` coarse feature transfer**, plus writeout ablation + reference-geometry diagnostic + `1,024`-tile sustained `z-ROI` throughput benchmark. | **ALL REQUIRED FOR SCALE-UP:**<br>• **Blind Reading (`2/3` readers, unprompted):** `ΑΠΑΝΤΑ` (`6/6`) on `0846B` + `10` consecutive letters on `0211` (or predeclared fallback) + **`0` false words** on `>= 10` blank/crushed/wrong-face negatives.<br>• **Spill & Crispness:** At `>= 65%` stroke recall, `>= 70%` less wrong-face spill vs frozen baseline, wrong-face area `<= 15%` of recto area, stroke width `0.75–1.5×` ref, AP `>= 0.70` (`0846B`) / `>= 0.32` (`0211`), mid-sheet MAE `<= 2.0 / 2.5 vx`.<br>• **Throughput:** Sustained `<= 150 ms/tile` (`<= 48 GB` VRAM, `<= 32 GB` RAM), shifted-grid F1 loss `<= 0.03`.<br>• **Kill Rule:** Fail after 1 diagnosed correction within `50 CU` cap &rarr; withhold scale funding. |
| **Stage 2: Conditional Scale-Up & Freeze** | `Dec 11 – Jan 9` | **`100 -> 300 -> 800 CU`** (gated tranches) | **100 CU:** Expand to `~8k` crops across `>= 8` audited parents + hard negatives + `PHerc1203`/IR calibrated transfer (kept only on native dev gain).<br>**300–800 CU:** Scale native coverage, EMA + checkpoint averaging (same architecture).<br>**Freeze & Unseal `PHerc0841` once** (no feedback after unseal) &rarr; clean-install `z-ROI` rehearsal &rarr; **public open-license release by `Jan 9`** (before `Jan 10 23:59 PT`). | `100 CU` &rarr; `300 CU`: `>= 10` consecutive blind-read letters on `>= 3`–`5` additional held-out legal native parents with `0` negative FPs + retained spill/throughput.<br>**Final:** Zero `0841` regression + 100% automated compliance check. |

---

## 5. Three Owner Decisions Needed Before Launching Stage 0

1. **Decision 1 — Apex Model Review Pass vs. Immediate `0-CU` Stage 0 Start:**
   - **Option A (Recommended):** Start **`0-CU` Stage 0** immediately (firewall CI, `0-CU` `S0-RENDERER` blob diagnostic, `S0-POLARITY`, certified `0211`/fallback panel audit) — zero GPU spend — and run an Apex check only if Stage 0 uncovers a surprise.
   - **Option B:** Before starting Stage 0, run one **Apex blind review (`Claude Fable` + `GPT-6.2 Astra` + `Gemini 4 Carbon`)** either by authorizing `--owner-approved-apex` on CLI or by pasting the refreshed [apex_blind_round1_prompt.md](file:///C:/Users/15516/.gemini/antigravity/brain/4500a41e-5698-4bf4-9224-c3726c2f88ea/apex_blind_round1_prompt.md).
2. **Decision 2 — December `\$20,000` Monthly Progress Prize Strategy (Only Remaining Split Between `Claude` & `Codex`):**
   - **Option A (`Claude` + Lead Owner Recommendation — Zero Early Ink-Weight Leak):** Release **`rvsf-9um`** around **Dec 10–12** — the open-source **Recto-Verso Sheet Field & face-ownership geometry half** of our exact Stage-1 model (**withholding the ink head until our mandatory Jan 9 public release**). Zero competitive ink-weight leak 4 weeks before Jan 10, 100% on the `\$150K` critical path, core unwrapping/anti-bleed model with `z-ROI` OME-Zarr CLI + VC3D overlays (fallback: check `PR #2852` on `vc_wgraph` OOM using CPU-only only if `rvsf-9um` misses its `>= 92%` face-side accuracy / `<= 2.0–2.5 vx` MAE release bar).
   - **Option B (`Codex` Recommendation — Early Pilot Ink Release):** Open-source the full Stage-1 **crop-local recto ink detector + pilot weights** around **Dec 9** for maximum December `\$20K` adoption impact, keeping only final Stage-2 scaled weights private until Jan 9.
   - **Option C (`100%` `\$150K` Focus in December):** Skip a separate December `\$20K` packaging push and concentrate 100% of engineering cycles on winning `\$150K` on Jan 10 (still open-sourcing everything by Jan 9, which also qualifies for January's `\$20K` Progress Prize).
3. **Decision 3 — Stage-1 Pilot Budget & `e041ca87` Teacher Arm:**
   - **Recommended:** Lock a hard **`<= 50 CU` combined Stage-0 + Stage-1 cap** (`~5–8 CU` `CPU-hm` staging + `~35–42 CU` `G4`/`H100` training/eval/throughput) comparing the exact same compact paired-face 3D student **(1) teacher-free** vs **(2) offline `e041ca87` coarse feature transfer**, keeping `e041ca87` only if it beats teacher-free on blind native controls without raising blank errors.
