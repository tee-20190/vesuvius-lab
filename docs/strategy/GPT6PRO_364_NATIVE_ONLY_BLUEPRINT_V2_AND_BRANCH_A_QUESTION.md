# GPT-6-Pro `#364` — Native-Only Blueprint v2 (`[295]`/`[296]`) & Branch A Organizer Clarification Question

> **Provenance:** Extracted read-only from ChatGPT export archive (`conversations-003.json` index `[63]`, conversation `#364` `Nativeonly Blueprint Review`, id `6b0e0813-6090-83e9-9ca9-ee151e46b6b9`, date `2026-11-30` / `2026-12-01` variants `[295]`–`[296]`, model `gpt-6-pro`), `domain_packets/07b_lidar_archaeology_oct21_to_nov_and_vesuvius.md`, and `merged/unlinked_complete.md` (`bf_unlinked_05`).
> **Companion verbatim reports:** [`NATIVE_ONLY_2027_GP_BOOTSTRAP_BLUEPRINT.md`](NATIVE_ONLY_2027_GP_BOOTSTRAP_BLUEPRINT.md) (`[294]`), [`../research/CROSS_SCROLL_INK_BREAKTHROUGH_HYPOTHESES.md`](../research/CROSS_SCROLL_INK_BREAKTHROUGH_HYPOTHESES.md) (`[293]`).

## Verbatim 3-Sentence Branch A Discord Organizer Clarification Question (Draft Only — Unsent)

### Primary Variant (`NATIVE_ONLY_2027_GP_BOOTSTRAP_BLUEPRINT.md` §12 & `#364`)

> The 2027 rules permit public pretrained models but prohibit higher-resolution data from the submitted scroll. For PHerc0211 volume `20250821151803` at 9.362 µm, may we use models such as `reader-v3` or `m7` if trained on other scrolls’ 2.4 µm rescans, provided no higher-resolution PHerc0211 information enters the pipeline? Please publish a binding clarification covering pretrained weights, transferred training labels, and model-produced intermediate geometry.

### Companion Conditional-`m7` Variant (`#363` Turn 2 / `[296]` `NATIVE_ONLY_2027_GP_BOOTSTRAP_BLUEPRINT(1).md`, Dec 1)

*Note: This companion variant adds an explicit condition on `m7` because its lineage remains `UNPROVEN_LINEAGE`, avoiding any assertion that `m7` is known to have a rescan ancestor:*

> Does the 2027 Grand Prize’s restriction on higher-resolution data from the submitted scroll permit pretrained models whose higher-resolution training data, labels or pseudo-labels come exclusively from other scrolls? Specifically, may we use Reader V3—or m7 if its documented ancestry meets that condition—to infer on PHerc0211 volume `20250821151803`, while preserving the required training/prediction separation? Please publish an official clarification stating whether this permission also covers intermediate teachers, distillation and fine-tuning.

## Dec 1 Unlinked Backfill Variants (`[295]` & `[296]`)

- **[295]** `CROSS_SCROLL_INK_BREAKTHROUGH_HYPOTHESES(1).md` | 2026-12-01 | 50105 B | Vesuvius Challenge / Cross-Scroll Ink Detection
  Preregistered experimental design (prepared 2026-11-30; no new training runs) proposing three strict-native, random-init pilots capped at 29 CU each: H1 (multiscale local-3D × mesoscopic-2.5D conjunction with a protected-core context intervention), H2 (target-sheet ownership via normal-origin covariance), and H3 (controlled acquisition-consistency training). Records empirical constraints and killed methods (handcrafted detectors, frozen DinoVol v2, GRL/V-REx/GroupDRO/Fishr, entropy TTA, clDice, scratch 64² 3D U-Nets), statistical bounds from 0/4 reader adhesion panels and 102.36× selectivity, frozen protocol/compute gates, and compact PyTorch reference cores.

- **[296]** `NATIVE_ONLY_2027_GP_BOOTSTRAP_BLUEPRINT(1).md` | 2026-12-01 | 41330 B | Vesuvius Challenge / 2027 Grand Prize Bootstrap (PHerc0211)
  Clean-lineage bootstrap blueprint targeting PHerc0211 volume `20250821151803` (9.362 µm, 113 keV, ESRF Grenoble) under 2027 Grand Prize rules and a strict internal ban on rescan ancestry in weights, masks, pseudo-labels, or teachers. Inventories verified native-only training corpora (admitting original 2023 Kaggle Fragments 1–3 and frozen native-era PHercParis4/PHerc172 artifacts), outlines a geometry-first + masked 3D slab SSL pipeline (28-CU comparison budget) with physical pitch/energy caveats and readiness gates, and drafts an unsent organizer clarification question regarding cross-scroll rescan-trained models (Reader V3, m7).

## Archive Digest (`07b`, `#364`)

### [#364] 2026-11-30 — Nativeonly Blueprint Review
- **Meta**: Model=`gpt-6-pro` | Turns=`8` | Shared=`False` | Attachments=`None`
- **Project / Domain**: Vesuvius Challenge 2027 Grand Prize (Native-Only Bootstrap Blueprint & Cross-Scroll Generalization Hypotheses)
- **User Request / Input**: Identical to Turn 11 of #363, the user requested `NATIVE_ONLY_2027_GP_BOOTSTRAP_BLUEPRINT.md` and `CROSS_SCROLL_INK_BREAKTHROUGH_HYPOTHESES.md` to audit truly native-only public label corpora, design a random-init `7.91 -> 9.362 um` training/SSL pipeline for `PHerc0211` (`20250821151803`, `113 keV`), draft a 3-sentence Discord question to organizers, and specify 3 ranked `< 30 CU` falsifiable ML/physics hypotheses to eliminate `9.362 um` wrap-adhesion false positives.
- **Key Findings, Outputs, Decisions & Numbers**:
  - **Rules & Catalog Verification**: Verified on `scrollprize.org/prizes#2027-grand-prize` that public pretrained models from *other* scrolls are permitted while higher-res data from the *submitted scroll* are banned, and that `>= 70%` letter-by-letter legibility is required **in each counted column** (`<= 8h` target unrolling/input). Confirmed `PHerc0211` (scan `20250720140115`, eligible volume `20250821151803`, `9.362 um`, `113 keV`, ESRF Grenoble; BM18/acquisition date `UNVERIFIED`) is eligible while `PHerc1667` is absent.
  - **Native-Only Label Corpus Audit**: Classified `CONFIRMED_NATIVE_ONLY_LABELS` as 2023 Kaggle Fragments 1–3 IR-aligned masks (`4 um` nominal vs `~3.2 um` paper acquisition flagged), Youssef Nader's pinned `Vesuvius-First-Letters` `labels.zip` (`d94cbd8c13bd0ada4bce1594ef3d81e86b17c1ff`, `2023-10-12T14:14:32Z`), and Farritor/Nader/Schilliger pinned GP `all_labels` (`5b7333cc99a4750697ee7f4acf327730eb88e713`, `2024-02-05T09:26:51Z`, `46` mask files). Marked `8 um` Kaggle corpus, `PHerc1667`/`PHerc0332` ink masks, and `PHerc172` current maps/masks `UNVERIFIED` (`PHercParis4` Sep 2019 vs 2023 scan date conflict preserved), and marked `reader-v2` dense labels (`PHerc0139`/`0814`/`0009B`) plus `PHerc0211` (Nov 15, 2026 scratch init on transferred high-res labels) and `PHerc0846B` (Nov 24, 2026 `reader-v3`) First Letters outputs `CONTAINS_RESCAN_TRANSFERRED_LABELS`.
  - **Physics Bridge, SSL & Go/No-Go Gate**: Specified `7.91 -> 9.362 um` anti-aliased spatial resampling (`s0/s1 = 0.844905`, `s1/s0 = 1.183565`), rejected scalar energy scaling, admitted unlabeled `9.362 um / 113 keV` scans of `PHerc0139` and `PHerc0814` (keeping `PHerc0009B` `8.64 um / 116 keV` separate and `PHerc0211` sealed), and designed masked 3D residual SSL (`17x128x128`, 60% full-depth masking of `8x8` blocks, `L_masked_residual + 0.1 L_view + 0.1 L_variance + 0.01 L_covariance`, gated by `>= +0.03` recall in both folds and `<= 0.02` letter loss). Marked required `cm²` `UNVERIFIED` with a nested ladder `A ∈ {0.5, 1, 2, 4, 8, 16, 32} cm²` (`60 CU` tranche), `222 CU` total sequential cap (`28 CU` H1 pilot, `40 CU` SSL, `40 CU` seed confirmation), an internal expansion gate of `>= 0.80` point-estimate letter recovery (`95%` lower bound `>= 0.70`) per column, and a **No-go for prize-readiness today / Go for bounded H1 pilot** verdict.
  - **Ranked Breakthrough Hypotheses (`< 30 CU` each, unexecuted)**: Evaluated on two outer target folds (`PHerc0846B`, `PHerc0211`) requiring `>= 60` independent hard-negative sites (`0/60` gives `4.87%` one-sided 95% upper bound vs `52.71%` for `0/4`) and `>= 30` true-text blocks per target (else `BLOCKED`), calibrated at `80%` recall, with `<100`-line PyTorch cores: **#1 (28 CU)** independent local-3D (`17x128x128`) × wider-2.5D (`17x384x384`) fusion trained via `B_M(a,y) + B_M(b,y)` with no shared trunk and scored as `σ(a)σ(b)` (`>= 50%` adhesion FPR drop); **#2 (28 CU)** oriented sheet ownership (`L_base + 0.5 E softplus(1 - d_y(a_0 - a_j)) + 0.1 E (a_0 - a_0^R)^2`, `>= 50%` adjacent-wrap FPR drop, `>= +0.15` ownership accuracy over shuffled null); **#3 (26 CU)** central-evidence invariance (`128^2 x 17` core preserved under outer-annulus swap, `0.5[B_M(b,y)+B_M(b^ctx,y)] + 0.1 E(b-b^ctx)^2`, `>= 25%` lower isolated-ink FNR and adhesion FPR, `>= 0.5` source-logit-SD drop on central blank replacement).
  - **Deliverables & Organizer Question**: Delivered `NATIVE_ONLY_2027_GP_BOOTSTRAP_BLUEPRINT.md` and `CROSS_SCROLL_INK_BREAKTHROUGH_HYPOTHESES.md` as Library artifacts (`libfile_fde3_f-6c8a78cd766c8191a79fb4e3111dcf95_593705f08fb48191bf4534baf6bb71d8` and `libfile_fde3_f-174f97566b3481918f892ea6c87ed327_593705f08fb48191bf4534baf6bb71d8`), plus an unsent 3-sentence Discord question asking whether `reader-v3` or `m7` trained on other scrolls' `2.4 um` rescans are permitted for `PHerc0211` `20250821151803` inference across weights, transferred labels, and intermediate geometry.

## Full `gpt-6-pro` Synthesis (`#364`)

## Deliverables completed

1. [NATIVE_ONLY_2027_GP_BOOTSTRAP_BLUEPRINT.md](https://chatgpt.com/library?file_id=libfile_fde3_f-6c8a78cd766c8191a79fb4e3111dcf95_593705f08fb48191bf4534baf6bb71d8&account_id=personal)
2. [CROSS_SCROLL_INK_BREAKTHROUGH_HYPOTHESES.md](https://chatgpt.com/library?file_id=libfile_fde3_f-174f97566b3481918f892ea6c87ed327_593705f08fb48191bf4534baf6bb71d8&account_id=personal)

**My recommendation is to proceed with a bounded native-only pilot, beginning with independent local-3D × wider-context 2.5D fusion.** The clean label seed is nonempty. What remains unproven is whether that seed supports sufficient native ESRF sensitivity, specificity, and surface coverage to reach the Grand Prize requirement.

The reports contain the provenance decisions, exact source URLs and verified Git pins, physical resampling equations, training objectives, implementation cores, budget accounting, and numerical pass/kill gates. Your experimental results are treated as established. **No new model training or performance experiment was performed**; the calculations and Python syntax were checked.

---

## 1. The most consequential verified findings

### The published restriction is narrower than the internal policy

The current rules explicitly allow public resources and pretrained models from other scrolls, while excluding higher-resolution information derived from the submitted scroll. Your blanket exclusion of rescan ancestry from **every** training scroll is therefore stricter than the apparent published restriction. The current legibility criterion is **70% of preserved characters in each counted column**, identified letter by letter; PHerc0211 is eligible, while PHerc1667 is absent from the current list.

That distinction could materially change the engineering strategy, but an organizer clarification is still needed before treating an interpretation as binding. The exact three-sentence question appears below and in the blueprint.

### `20250821151803` is the eligible volume ID—not the acquisition ID

The official PHerc0211 catalog distinguishes these fields:

| Field | Verified value |
|---|---|
| Scan identifier | `20250720140115` |
| Eligible volume identifier | `20250821151803` |
| Released voxel pitch | **9.362 µm** |
| Energy | **113 keV** |
| Facility | **ESRF Grenoble** |

The inspected metadata does not directly establish the exact calendar acquisition date, original release date, or **BM18 specifically for that scan**. Those fields are marked **`UNVERIFIED`** in the report. A timestamp-like identifier is not independently verified acquisition chronology.

### Random initialization does not establish native-only supervision

The official **November 15, 2026 PHerc0211 First Letters announcement** explicitly describes a scratch-trained detector whose labels included high-resolution model predictions and released labels transferred onto coarse native surfaces. Its training history therefore fails the strict internal policy despite random initial weights and native-resolution inference.

The official **November 24, 2026 PHerc0846B announcement** identifies `reader-v3` as the winning reader. Its author documents continued training from `reader-v2`, whose native-input training data include finer-scan teacher maps. Those outputs retain that ancestry if reused as pseudo-labels.

**The practical implication:** native CT inputs, hand corrections, and expert approval of an output do not independently certify a native-only training mask.

---

## 2. The native-only label seed is real, but smaller than the apparent public corpus

The audit separates historical label provenance from pixel correctness, registration quality, and independent area.

| Dataset or artifact | Classification | Evidence and limitation |
|---|---|---|
| Original 2023 Kaggle training Fragments 1–3, IR-aligned masks | **`CONFIRMED_NATIVE_ONLY_LABELS`** for the original releases | Original IR supervision is independent of later forbidden rescans; arbitrary current mirrors still need identity checks. |
| Youssef Nader’s pinned First Letters `labels.zip` | **`CONFIRMED_NATIVE_ONLY_LABELS`** | Label-adding commit dated **2023-10-12**. Historical iterative annotations, not uniformly independent physical ground truth. |
| Farritor/Nader/Schilliger pinned GP `all_labels` | **`CONFIRMED_NATIVE_ONLY_LABELS`** | Initial commit dated **2024-02-05**; **46 mask files** verified in the public Git tree. |
| Separate claimed native Kaggle “8 µm dataset” | **`UNVERIFIED`** | No independent acquisition/package established. A downsample adds no independent area. |
| Alleged original PHerc1667 / PHerc0332 ink-mask corpora | **`UNVERIFIED`** | Original native CT is verified; that does not establish corresponding clean ink labels. |
| PHerc172 current maps and masks | **`UNVERIFIED`** | Same-scan prediction does not establish the teacher’s ancestry. |
| Generic modern curated ink-label folders | **`UNVERIFIED`** collection-wide | Per-artifact lineage is required. |
| Specific reader-v2 dense labels for PHerc0139, PHerc0814, PHerc0009B | **`CONTAINS_RESCAN_TRANSFERRED_LABELS`** | Explicit finer-scan teacher-map transfer is documented. |
| PHerc0211 / PHerc0846B First Letters predictions, if converted into labels | **`CONTAINS_RESCAN_TRANSFERRED_LABELS`** transitively | Independently created native-only masks for those regions remain **`UNVERIFIED`**. |

The original fragment supervision is documented by the official competition and EduceLab paper. The historical First Letters and GP releases are linked by the organizers and their authors. The native-volume versus ink-label distinction for PHerc1667/PHerc0332, and the transferred-label distinction for the modern datasets, are supported by the current catalogs and author documentation.

### The two useful immutable starting points

- **First Letters labels:** [pinned `labels.zip`](https://github.com/younader/Vesuvius-First-Letters/blob/d94cbd8c13bd0ada4bce1594ef3d81e86b17c1ff/labels.zip), commit `d94cbd8c13bd0ada4bce1594ef3d81e86b17c1ff`, recorded **2023-10-12T14:14:32Z**.
- **GP labels:** [pinned `all_labels`](https://github.com/younader/Vesuvius-Grandprize-Winner/tree/5b7333cc99a4750697ee7f4acf327730eb88e713/all_labels), commit `5b7333cc99a4750697ee7f4acf327730eb88e713`, recorded **2024-02-05T09:26:51Z**.

Those hashes and timestamps were returned by the public GitHub API. The **46** figure means Git-tracked mask artifacts. It does **not** mean 46 independent regions, and it provides no defensible cm² total. Binary masks still need native-volume pairing, physical-grid verification, quality review, and overlap removal.

The historical labels may have been refined using models with generic external pretraining. That does not establish later rescan ancestry. The proposed new models nevertheless start without any external pretrained weights.

### Two metadata corrections affect the physical bridge

**PHercParis4 chronology is inconsistent across authoritative sources.** The original EduceLab paper reports September 2019 DLS acquisition, while the current catalog describes 2023 acquisition and uses 2023 scan identifiers. The report preserves that discrepancy as **`UNVERIFIED`**, rather than inventing an explanation.

**“4 µm Kaggle” is not sufficient metrology for an exact transform.** The official competition describes nominal 4 µm data; the original paper describes approximately 3.2 µm fragment acquisition. Exact tangent/depth spacing of each historical surface stack must be checked before resampling. An independently acquired 8 µm Kaggle package was not verified.

---

## 3. The native-only bootstrap architecture

### A. Exact coordinate resampling, approximate acquisition matching

For verified source and destination spacings,

\[
s_0=7.91\ \mu\mathrm m,\qquad s_1=9.362\ \mu\mathrm m,
\]

the output sample-count factor is

\[
\frac{s_0}{s_1}=0.8449049348429822.
\]

The source-coordinate increment per output sample is

\[
\frac{s_1}{s_0}=1.1835651074589129.
\]

For cell-centered samples with a common physical boundary origin,

\[
i(j)=\left(j+\frac12\right)\frac{s_1}{s_0}-\frac12.
\]

The blueprint specifies an explicit finite antialias filter before interpolation and preserves the physical affine rather than changing spacing to fit rounded array dimensions. Masks are transformed as physical coverage, with unknown supervision kept unknown.

At genuinely isotropic 9.362 µm tangent sampling:

| Window | Physical side length | Nominal surface area |
|---|---:|---:|
| 64² | 0.599168 mm | 0.0035900 cm² |
| 128² | 1.198336 mm | 0.0143601 cm² |
| 384² | 3.595008 mm | 0.1292408 cm² |

These are derived values. A distorted flattened mesh requires its surface Jacobian instead of nominal voxel area.

**The energy bridge cannot be made exact with a scalar.** Propagation contrast depends on refractive-index components, propagation distance, detector response, and phase retrieval. Diamond’s phase-retrieval documentation makes those dependencies explicit; attenuation also depends on composition and photon energy.

The proposed bridge therefore uses:

- A fixed robust normalization rule.
- Source-only estimates of effective blur and noise spectra.
- Bounded blur, gain, offset, and correlated-noise perturbations.
- An unperturbed native view retained during training.
- No guessed deconvolution or synthetic sharpening.
- No fitted PHerc0211 preprocessing or target adaptation.

Native PHerc0139 and PHerc0814 acquisitions can contribute unlabeled examples of the 9.362 µm / 113 keV acquisition family, without importing their rescan-derived ink labels. PHerc0009B must be treated separately: its coarse native acquisition is 8.64 µm / 116 keV.

### B. First SSL task: masked native residual reconstruction

My first SSL candidate is **masked 3D residual reconstruction with paired physically bounded nuisance views**.

The design is specific:

1. Sample audited native surface slabs.
2. Map physical axes onto the canonical grid.
3. Use 17 normal-depth samples and a 128² tangent field.
4. Subtract a fixed low-pass component to form a native residual.
5. Mask 60% of 8×8 tangent blocks through the entire depth.
6. Reconstruct only masked native residuals.
7. Encourage matched features under independently sampled blur/noise/intensity perturbations, with variance/covariance terms to prevent collapse.

In compact form,

\[
\mathcal L_{\mathrm{SSL}}
=
\mathcal L_{\mathrm{masked\ residual}}
+0.1\mathcal L_{\mathrm{view}}
+0.1\mathcal L_{\mathrm{variance}}
+0.01\mathcal L_{\mathrm{covariance}}.
\]

MAE and VICReg are methodological precedents for those ingredients, **not evidence of scroll performance and not sources of weights**.

Why this task first? It preserves spatially aligned local material structure while making acquisition intensity statistics less useful. Full-depth masking also reduces copying from nearly identical adjacent slices.

Its main risk is straightforward: it may learn papyrus texture or noise rather than ink. Consequently, the acceptance criterion is **downstream native ink recovery at a matched label budget**, not reconstruction quality.

The proposed SSL gate requires at least **0.03 absolute improvement in held-out ink recall** at the predefined hard-negative ceiling, in both folds, without more than **0.02 loss in letter recovery**. Otherwise retain the simpler supervised random-init baseline.

### C. Keep target data out of the training chain

For the final PHerc0211 model, exclude PHerc0211 from:

- Supervised training and pseudo-labeling.
- Self-supervised pretraining.
- Calibration fitting and early stopping.
- Learned acquisition normalization.
- Model-assisted annotation used to update the detector.

Apply the same exclusion to each held-out scroll in scientific evaluation. Audit surface models, meshes, normals, and other learned geometric intermediates as well as ink weights.

That last point matters: clean ink weights on an inadmissible learned surface do not constitute a clean end-to-end pipeline under the adopted policy.

---

## 4. The three ranked breakthrough hypotheses

The central scientific answer is that **the four human/VLM judgments do not uniquely identify the successful inductive bias**. A reader may use shape, fiber continuation, surface ownership, or letter priors. If the VLM saw only 2D images, its success cannot establish direct use of 3D ownership.

The following hypotheses turn plausible explanations into controlled tests.

### #1 — Independent local-3D support × wider 2.5D context

**Mechanism.** An adhesion ridge may look stroke-like over a wider field while lacking the local volumetric evidence associated with ink. Conversely, local texture may trigger a small detector without spatially coherent writing. Requiring both kinds of support can reject different error classes.

Use independent randomly initialized branches:

\[
a=L_\theta(X_{17\times128\times128}),
\qquad
b=C_\phi(X_{17\times384\times384}),
\]

each predicting the same central 64² region.

Train

\[
\mathcal L_1
=
\mathcal B_M(a,y)+\mathcal B_M(b,y),
\]

and evaluate

\[
s_1=\sigma(a)\sigma(b).
\]

There is **no shared trunk, teacher, or product-loss gradient**. Each branch learns from the same admissible labels independently. The product is a ranking score; it is not assumed to be a calibrated posterior.

**Decisive experiment.** Train 2,000 joint updates per outer fold. Evaluate context alone, local alone, and product from the same run. Select each score’s threshold independently on source calibration at 80% known-ink recall.

**Proposed PASS, in both target folds:**

- At least **50% lower adhesion/junction site FPR** than context alone.
- No more than **0.03 absolute loss of known-ink recall**.
- No more than **0.02 absolute loss of letter recovery**.
- Adequate baseline errors and a paired confidence interval excluding no improvement.

**KILL after adequate optimization:** the FPR advantage disappears at comparable sensitivity, either fold has no improvement, or either loses more than **0.05 letter recovery**.

**Budget: 28 CU**, including both branches, calibration, benchmarking, and inference.

This ranks first because it directly extends your strongest positive observation. The supplied pretrained models’ complementarity is the motivation; the experiment asks whether clean random-init models reproduce it.

### #2 — Oriented sheet ownership

**Mechanism.** A response should belong to a particular physical interface. Contact ridges and fiber junctions may produce strong structures at the wrong depth or across neighboring interfaces. The model should learn that association from native geometry and verified labels.

Extract paired slabs around independently traced interfaces. Add signed physical normal coordinates and validity channels. Let local logits be \(a_0,a_j\), and let \(d_y=y_0-y_j\) specify which independently labeled interface contains ink.

The treatment adds

\[
\mathcal L_2
=
\mathcal L_{\mathrm{base}}
+
0.5\,\mathbb E_{\mathrm{verified\ pairs}}
\operatorname{softplus}\!\left(1-d_y(a_0-a_j)\right)
+
0.1\,\mathbb E_M(a_0-a_0^R)^2.
\]

Both control and treatment receive the same ordinary target/neighbor BCE. Thus the comparison tests the ownership constraint rather than simply supplying extra negative labels.

**Critical reversal distinction:** \(a_0^R\) represents the same physical surface after reversing all depth-indexed samples and their attached coordinate information. Its prediction should remain consistent. Reversing CT alone while leaving geometry unchanged is a different, deliberately inconsistent-input diagnostic.

Neither a reversed slab nor an adjacent wrap is automatically blank.

**Proposed PASS:**

- At least **50% lower adjacent-wrap FPR** in each target fold.
- Recall and letter-loss limits of **0.03 / 0.02**.
- Ownership accuracy at least **0.15 above the shuffled-label null**.
- No more than **0.05 accuracy change** under consistent role/normal reparameterization.

**KILL:** performance depends on interface index or normal convention, false positives merely move to another verified-blank interface, or the result requires falsely treating all reversed/neighboring inputs as negatives.

**Budget: 28 CU**, covering four paired-arm runs at 1,000 updates each plus evaluation.

This is the most specific new physical hypothesis. Its principal prerequisite is reliable native interface correspondence and blank/ink supervision.

### #3 — Central-evidence invariance to surrounding ink occupancy

**Mechanism.** Your B=128 result suggests that surrounding ink occupancy can suppress otherwise useful local evidence. The corresponding failure could also promote an adhesion structure when its surroundings resemble dense writing.

Keep the central 128² × 17 CT block unchanged while replacing the outside annulus with matched native training-source context. Predict only the central 64².

For original and intervened logits \(b,b^{ctx}\),

\[
\mathcal L_3
=
\frac12\left[
\mathcal B_M(b,y)+\mathcal B_M(b^{ctx},y)
\right]
+
0.1\,\mathbb E_M(b-b^{ctx})^2.
\]

The control has the same architecture, center samples, labels, and forward-pass count. The treatment difference is the context intervention.

A separate counterfactual replaces the **central CT** with verified blank CT. The response must fall; otherwise invariance may merely reflect reliance on context or letter priors.

**Proposed PASS as a joint breakthrough:**

- At least **25% lower natural isolated-ink site FNR** in both folds.
- At least **25% lower natural adhesion-site FPR** in both folds.
- No more than **0.03 overall ink-recall loss** or **0.02 letter-recovery loss**.
- At least **50% lower context sensitivity**.
- Central-CT replacement reduces the mean response by at least **0.5 source-calibration logit SD units**.

The SD normalization prevents arbitrary logit rescaling from masquerading as robustness.

**KILL:** improvements occur only on synthetic composites, adhesion FPR rises more than **0.05**, or replacing central CT barely changes the response.

**Budget: 26 CU.**

This ranks third because the occupancy shortcut is well motivated, but its ability to cure adhesion errors is less certain. A recall gain without adhesion improvement is recorded as a partial benefit.

---

## 5. What makes these tests scientifically decisive?

The reports define two outer exclusions: all PHerc0846B in one fold, all PHerc0211 in the other. Inner calibration uses other native sources. Physical overlaps, alternate renders, and shared parent specimens are handled before tiling.

The proposed evaluation minimum is **60 independent hard-negative sites and 30 true-text blocks per held-out target**, with additional ownership/isolated-ink strata for H2/H3. These are **required allocations, not verified available dataset counts**.

If those references cannot be established independently under the native-only policy, the result is **BLOCKED**. Undertraining produces **INCONCLUSIVE**. Neither should be reported as scientific falsification.

The hard-negative event is defined inside the verified artifact polygon and valid geometry: a connected above-threshold component of at least nine pixels. Raw maxima, pixel FPR, and alternative component-size thresholds are also retained.

The importance of independent sites is quantitative:

\[
0/4\quad\Rightarrow\quad
\text{one-sided 95% upper FPR bound }=52.71\%,
\]

whereas

\[
0/60\quad\Rightarrow\quad
4.87\%.
\]

Those are derived bounds conditional on representative independent sampling. Four correctly rejected patches remain a useful observation; they do not establish population FPR \(=0\).

Finally, **once target results influence development, that target becomes a development scroll**. Fresh regions restore a regional holdout, not an unseen-scroll generalization claim. The reports explicitly preserve that distinction.

---

## 6. Data efficiency, compute, and the honest go/no-go decision

### Required labeled cm²: `UNVERIFIED`

An exact required area cannot be inferred from the supplied AUCs, selectivity ratio, or four hard negatives.

The proposed nested learning-curve ladder is:

\[
A\in\{0.5,1,2,4,8,16,32\}\ \mathrm{cm}^2.
\]

These are experimental allocations, not claims about available corpus size or predicted sufficiency. Measure unique physical area after deduplication, and separately report ink area, known-background area, unknown area, characters, text blocks, and independent specimens.

Only a **tested** area that passes the evaluation gate becomes an empirical requirement for that evaluation distribution. Extrapolated requirements remain `UNVERIFIED`.

### CU budgets are spending caps, not invented completion estimates

Actual Colab hardware and rate must be measured. Google’s documentation makes availability and limits variable; it does not establish a fixed GPU-specific price schedule for these experiments.

The budget calculation is

\[
C_{\mathrm{forecast}}
=
\frac{r}{3600}
\left(\sum_i N_it_i+t_{\mathrm{setup}}\right),
\]

using observed CU/hour \(r\) and measured times including accumulation, extra views, data waiting, calibration, and inference.

| Stage | Proposed ceiling |
|---|---:|
| First H1 pilot | **28 CU** |
| Native SSL plus matched downstream comparison | **40 CU** |
| H2 | **28 CU** |
| H3 | **26 CU** |
| Further-seed confirmation | **40 CU** |
| Source learning-curve tranche | **60 CU** |

The first decision allocation is **28 CU**. The full listed research allocations total **222 CU**, released sequentially. Full-scroll fitting, annotation, transport/storage, independent reading, and final inference remain separately unverified costs.

For a 28-CU experiment, the measured completion forecast must fit within **24 CU**, leaving four units of reserve. If it cannot, the specified experiment is compute-infeasible on that runtime; shortening it and interpreting an undertrained failure would invalidate the test.

### Go/no-go recommendation

**Go now:** establish the physically paired historical seed and trustworthy native holdouts, then run H1.

**Go to a larger investment only after:** gains survive both target folds, faint writing is preserved, hard negatives are controlled, and representative column-level reading supports the result.

The blueprint’s stronger internal investment gate asks for **at least 0.80 point-estimate letter recovery and a one-sided 95% lower bound of at least 0.70 in each evaluated column**. Those are proposed marginal confidence gates, not organizer requirements or a simultaneous whole-scroll guarantee.

**No-go for a prize-readiness claim today:** representative native character ground truth, full-surface coverage, and an eight-hour-compatible unrolling process have not been demonstrated by the evidence supplied. A successful ink pilot would resolve only one part of that problem.

---

## 7. The organizer question—exactly three sentences

> The 2027 rules permit public pretrained models but prohibit higher-resolution data from the submitted scroll. For PHerc0211 volume `20250821151803` at 9.362 µm, may we use models such as `reader-v3` or `m7` if trained on other scrolls’ 2.4 µm rescans, provided no higher-resolution PHerc0211 information enters the pipeline? Please publish a binding clarification covering pretrained weights, transferred training labels, and model-produced intermediate geometry.

This is drafted only; no message was sent.

**The first engineering milestone is a versioned native seed plus an independent native evaluation set, followed by the 28-CU H1 test.** That creates a path toward your own auditable native-only checkpoint while preserving a clear distinction between promising architectural evidence and demonstrated Grand Prize feasibility.
