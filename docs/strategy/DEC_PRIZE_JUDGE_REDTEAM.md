# December 2026 Progress Prize blueprint: adversarial judge review

**Review date:** 29 November 2026, America/New_York.  
**Role:** skeptical technical and papyrological reviewer; this is an independent assessment, not a statement on behalf of the prize panel.  
**Scope:** public sources and only PHerc. Paris. 4, 172, 139, 1667, 0846B, 0211, 0009B and 0814. No local repository, unpublished result, CT dataset or private experiment log was inspected.  
**Evidence status:** public rules and upstream changes were checked remotely; the proposed PRs and experimental numbers are supplied claims or future targets. No implementation or benchmark was executed for this report.

## 1. Judgment before the detailed review

**Entry A is a plausible useful contribution, but $2,500–$5,000+ is an aspiration, not an evidence-based forecast. Entry B can become a serious Best Submission candidate only if it demonstrates materially better trustworthy reading surfaces than current upstream methods under matched budgets. Its feature list alone is insufficient.**

Three verified findings require immediate changes to the blueprint:

1. **VC3D `17502fd` already includes PR #2486.** The public comparison places it twelve commits after that merge. Treat the fix as the common upstream baseline, not as Entry B's novelty.[J4]
2. **A CT registration pipeline already merged as PR #2505 on 16 November 2026.** A2 must establish a remaining local mask/coordinate problem and integrate with that work, rather than claim model-free registration as a new capability.[J5]
3. **The complete package cannot be described as “100% MIT.”** At the supplied pin, Volume Cartographer has GPL-3.0-or-later notices. Public CT data have separate terms. An independently authored MIT orchestration layer is a narrower, potentially defensible claim.[J10][J11]

Also remove the unsupported attribution **“PR #2486 16× diagonal straightness recalibration.”** The merged fix restores omitted constraint terms and protects parallel solves; the maintainer explicitly rejects a simple uniform weight-equivalence claim. If a separate 16× tuning change is yours, identify it and test it as a separate experimental treatment.[J4]

## 2. Rules: what is published and what remains a planning assumption

The current program offers one $20,000 Best Submission award monthly, with other discretionary awards. Early release, actual use and demonstrated real-data benefit matter. The rules discourage standalone auditing/evaluation tools and ask entrants to bundle small contributions.[J1] This is a discouragement, not a categorical “Anti-Audit” ban.

As checked on 29 November, the live form is still **November 2026**, and the page's next deadline is 30 November, 11:59 p.m. Pacific. **Do not state that a December form or a 31 December deadline has already been published.** December 5–7 and December 10–14 are the proposed release windows; recheck the live form before submitting.[J1][J2]

The form asks for the submitter/team, public contribution links, data used, the improvement in reading capability, what becomes possible and the evidence. Its terms require permissive release to accept an award and payment information within 30 days of announcement; review remains discretionary. The Discord-name field on this monthly form is optional.[J2]

**Practical separation:** release the monthly tools and reproducible public demonstrations early. The separate title-discovery prize has its own publication conditions; a future title claim should not be casually folded into a public tool launch. Nothing in this report authorizes a submission, announcement, maintainer message or form entry.

## 3. Five reasons to downgrade the entries

| Rank | Skeptical judge's objection | Exposure | What would answer it |
|---|---|---|---|
| **1** | **The claimed contribution overlaps existing work or upstream fixes.** A2 has not established its incremental benefit over the merged registration pipeline; B packages an already corrected VC3D and existing QA/export functions. | A2 and B | Compare against #2505, corrected VC3D, pinned HerculeX Trace and ScrollFiesta. Attribute upstream components and show the incremental effect of your controller. |
| **2** | **The evidence rewards the optimizer rather than reading.** NCC is maximized and then reported as success; Dice uses shifted labels as truth; mesh area grows while validity or sheet identity deteriorates. | A2 and B | Held-out CT landmarks, fixed support, unique accepted surface area, blind reading and a frozen downstream ink model. |
| **3** | **The visual improvement may be manufactured by presentation or surface selection.** A1 crops difficult regions, cubic ringing looks sharper, autofocus follows bright artifacts, and B snaps to the wrong interface. | A1 and B | Common physical ROI, full-footprint views, raw CT cross-sections, normal/face validation, displacement maps and explicit abstentions. |
| **4** | **This is a wrapper or audit product without a demonstrated advance in actual use.** Zero QA flags, a notebook and known-word recovery do not establish that someone can read more of a scroll. | All, especially B | A controller that prevents a documented failure and enables new verified contiguous surface or reduces operator time; external reproduction and actual use. |
| **5** | **The package overstates its readiness or rights.** “100% MIT,” unpinned dependencies, unverified CLI assumptions, selective seeds, ambiguous form timing and assistant-authored attestations undermine trust. | Both | Component license/provenance inventory, exact pins, complete runs including failures, clean-environment reproduction, the correct live form and genuine human review. |

These objections are cumulative. A correct bug fix can still receive a modest award; an impressive image can still lack reliable attribution; a merged PR does not by itself establish a particular prize tier.

## 4. Existing work that the submission must acknowledge

### 4.1 The corrected VC3D baseline

The full proposed base is:

`17502fdecc41d2575fd709312516b7c0d146a710`.

PR #2486 merged on 27 November as `ff995b38a54906d491dd6d16bbd58a8319954b18`. The public comparison confirms that the base already contains it.[J4] Its original description still contains stale tuning advice; the subsequent maintainer review and author acknowledgment explicitly correct that advice.

For a weighted residual `r=w·e`, a squared objective contains `w²·e²`. Halving `w` quarters that term; increasing `w` sixteenfold would multiply that term by 256, unless the implementation defines the parameter differently. More fundamentally, restoring different directions/centers changes the objective, so no uniform rescaling recreates the former incomplete one.[J4]

**Decision:** every main ablation arm uses the same corrected base. A pre-fix comparison belongs in an appendix as historical context. If an additional recalibration is proposed, declare whether 16× describes residual amplitude, squared loss, an empirical count, or something else; publish its isolated sweep on development regions. It must not be silently applied only to B's treatment arm.

### 4.2 A2 versus the merged registration pipeline

PR #2505 merged on 16 November and estimates affine alignment plus a smooth bend using dense correlation. It validates on reviewed held-out patches and compares affine/bend variants.[J5] This does not prove that the supplied September mask artifact is fixed, but it changes the baseline against which A2 must be judged.

| Public comparison from #2505 | Old atlas median / p90 error | New bend median / p90 error | Units |
|---|---:|---:|---|
| PHerc. 139, `20260102150214 → 20250728140407` | 6.72 / 12.14 | 1.13 / 1.80 | Finer-scan voxels |
| PHerc. 0814, `20260309142202 → 20250804134230` | 4.23 / 11.66 | 1.25 / 2.43 | Finer-scan voxels |

These are upstream-reported numbers, not measurements made here. They are also not numerically interchangeable with the proposed NCC or Dice improvements.

The surviving case for A2 is a **specific residual local raster/mask displacement in a currently used consumer**, after applying the correct scan transforms. Diagnose the layer at which it arises: volume registration, voxel-center convention, pyramid mapping, surface extraction, image rasterization or label placement. Correcting the wrong layer can compensate for one sample while breaking others.

### 4.3 Entry B versus public alternatives

The official awards history includes a $20,000 ScrollFiesta award for a pipeline already providing Zarr-to-tifxyz, CT snapping and spiral constraints. It also separately recognizes windcheck and TIFXYZ Doctor. Later incremental improvements received smaller awards; recent useful merged villa fixes include awards in the hundreds.[J7] These are comparators, not a pricing formula.

HerculeX already describes normal-aligned sampling, recto selection, winding reconciliation and end-to-end outputs. Its current README mentions version 1.6, so “Trace 1.5” must resolve to an exact archived commit before comparison.[J8]

| Proposed component | Novelty judgment before new evidence | Potential contribution worth claiming |
|---|---|---|
| `resume_opt="local"` at staged generations | Existing capability/configuration | A reproducible anchoring policy that avoids a measured failure and consistently grows more valid sheet. |
| `VC_GRID_CACHE_BYTES=8GiB` | Resource setting | A measured deployment/performance benefit, separated from geometric improvement. |
| windcheck + tifxyz-doctor | Existing diagnostic tools | Automatic decisions that prevent bad growth and recover safely, with incremental evidence over manual use. |
| Rollback and seed consensus | Engineering pattern | A precisely specified failure detector/controller with better outcomes and acceptable overhead. |
| CT peak snapper | Overlaps surface-refinement prior art | A trustworthy oriented, bounded correction that improves frozen-model reading beyond geometry-only metrics. |
| tifxyz/spiral-fitting/exporters | Interoperability | Lossless, verified handoff that removes a real obstacle for another user. |
| Colab | Distribution | Independent reproduction at a documented resource budget. |

The strongest central claim is therefore: **“At a fixed budget, this controller produces more independently verified single-sheet reading surface, with less manual repair, on difficult public regions.”** Architecture novelty is helpful, but a reproducible practical advance can justify a strong submission without inventing a new mathematical method.

## 5. Entry A: technical proof and framing

### 5.1 A1 — separate image fidelity, geometry and presentation

“Blur-free” is not a defensible generic description of cubic interpolation. Cubic resampling can preserve detail better than repeated resampling in a particular workflow, but can also overshoot or ring. Call the result **reduced resampling loss** only when measured. A direct 3D autofocus step additionally changes which physical depths are sampled; it is not simply a display enhancement.

| A1 claim | Required real-data evidence | Failure that should block the claim |
|---|---|---|
| Stage-1 `order=3` improves detail | Same source voxels, physical ROI, transform, output pitch and contrast; fiber/stroke profiles and difference image; record prefilter/boundary behavior | Apparent sharpness comes from ringing, clipping or a different crop. |
| Stage-2 direct 3D Zarr autofocus improves sampling | Fixed objective/window and bounded depth range; depth map, local normal stack, peak confidence and raw slices; frozen ink-model comparison | It maximizes model confidence or noise on the evaluation text; it jumps to a neighboring surface. |
| `pos_z_down` / `neg_z_down` 180° fix | An explicit orientation truth table with observed physical landmarks for each mode; image plus transformed axes/normal; forward/inverse mapping | Reading-direction intuition alone determines orientation; rotation and reflection are confused. |
| `1.42×` upright crop removes wedges | Full canvas plus crop polygon on source/mesh, retained cm², excluded cm², equal-support before/after | Hard papyrus vanishes from the benchmark without being charged as lost coverage. |
| Symmetric `--independent-control` | Baseline reproduces current upstream settings; all optional treatments independently toggleable; identical physical support and output conventions | “Control” silently receives a different interpolation, crop, autofocus or contrast normalization. |

If 1.42× means zooming in and retaining `1/1.42` of each original dimension, only **49.59%** of the original rectangular area remains. That is conditional arithmetic, not a finding about the unseen implementation. A larger rotated canvas or a different crop definition has different accounting. Publish the actual transform and measure physical retained area.

Minimum A1 comparison set on PHerc. 0846B and PHerc. 0211:

| Configuration | Interpolation / sampling treatment | Purpose |
|---|---|---|
| A1-0 | Current upstream, frozen settings | Honest reference. |
| A1-1 | Cubic change only | Attribute interpolation effect. |
| A1-2 | Direct 3D autofocus only | Attribute depth-selection effect. |
| A1-3 | Both changes | Identify interaction. |
| Orientation check | Each direction flag before/after, with unchanged physical content | Verify correctness separately from sharpness. |
| Crop check | Full footprint and crop shown for every variant | Prevent selection bias. |

Keep orientation/presentation consistent for the image-quality comparison while retaining a separate before/after proof of the orientation bug. Report runtime, peak memory and bytes read under both cold and warm cache conditions. Include the input footprint and normalization in image captions.

### 5.2 A2 — make the unit of contribution a repair

The supplied PHerc. 0814 NCC **−0.023→+0.779** and PHerc. 139 Dice **0.86→0.996** are promising user-reported results. They are not independently verified here. A judge should ask what image pair, masks, resolution and transformation produced each number, and whether the final metric was optimized directly.

For a translation `(dy,dx)`, the intended non-wrapping semantics should be explicit:

`M_out[y,x] = M_in[y−dy,x−dx]` when the source index exists, otherwise zero.

Apply the same transform convention to `ink` and `valid`; never wrap an edge. For ink values `I`, validity `V`, and input-domain mask `D`, use the conceptual invariant:

`V_out = shift(V) AND shift(D)`; `I_out = shift(I)`, then mask unsupported pixels.

The actual implementation must distinguish integer translation from subpixel transforms. Binary labels require nearest-neighbor or a justified occupancy representation; an interpolated confidence image needs a separately propagated validity policy. For fractional transforms, validity must reflect the actual interpolation footprint, not merely a rounded shift. Preserve original arrays and transform provenance.

Required safeguards:

- Estimate alignment from CT structure, not the ground-truth ink label or desired transcription.
- Divide registration-development patches from held-out landmark patches. Report uncertainty and abstain for flat/ambiguous NCC peaks or repetitive sheet patterns.
- Evaluate on a fixed physical region and also report full-footprint coverage. Do not improve Dice merely by shifting hard labels outside the valid mask.
- Confirm the paired surfaces belong to the same sheet; a strong NCC on a similar neighboring layer is not a correct registration.
- Exercise positive/negative X/Y shifts, zero shift, all four boundaries and unequal resolution conventions using real-scroll crops. Focused unit checks may supplement this, but cannot replace the real-data proof.
- Verify the correction is applied once. Store source/target coordinate frames and a transform identifier so a downstream loader cannot double-correct an already repaired artifact.

**Minimum A2 evidence table:**

| Dataset / artifact | Current transforms | Proposed local shift, px and µm | NCC fit set | NCC held-out set | Landmark median / p95 error | Dice on fixed support | Valid area retained | Frozen downstream gain |
|---|---|---|---|---|---|---|---|---|
| PHerc. 0814, exact September artifact | Must identify | Not measured here | Supplied figure needs provenance | Required | Required | If applicable | Required | Required |
| PHerc. 139, exact paired artifact | Must identify | Not measured here | Required | Required | Required | Supplied 0.86→0.996 needs provenance | Required | Required |
| One unaffected public control from the allowlist | Correct current transform | Expected zero/abstain | Required | Required | No regression | No regression | No artificial gain | No regression |

The most persuasive downstream result is improved held-out ink recovery after repairing the training/inference path while all other settings remain fixed. If retraining is unaffordable, show a concrete corrected render/label consumer and independent anatomical alignment; be candid that training benefit remains unmeasured.

## 6. Entry B: the four-arm experiment that isolates the claimed advance

### 6.1 Freeze the comparison before seeing the results

Use the same corrected VC3D pin, starting surface, original anchors, target ROI, surface/ink models, voxel level, growth cap, flattening and rendering settings in every arm. **Anchor constraints and permitted motion must also be identical, not merely the starting anchor coordinates.** If the ordinary baseline cannot express the proposed persistent constraints, label B1 “staging plus anchoring” and attribute B1−B0 to that combined treatment; do not call it a pure scheduling effect. Tune on development regions, then freeze a separate evaluation manifest.

The proposed progression `0→65→115→165→215` has a 65-generation initial stage followed by 50-generation intervals. Define whether these are **absolute generation counters** or increments. Specify exactly what is resumed, what is fixed and what is recomputed; “anchored resume” is not a complete algorithm.

At each checkpoint, document:

- Immutable original anchor vertices and permitted displacement tolerances.
- Which frontier/interior variables may move during `resume_opt="local"`.
- The QA decision, rejected cells and checkpoint hash.
- The last verified checkpoint used by `--rewind-gen`; restored optimizer, RNG and metadata state.
- Maximum retries, reduced-step policy and the point at which the controller abstains.

Rollback must return to a checkpoint known to precede the failure. Renaming an output directory or restoring geometry without the corresponding state is not a verified resume operation. A passing result after unlimited retries cannot be compared with one unassisted baseline run.

### 6.2 Main ablation table

| Arm | Corrected VC3D / upstream fix | Scheduled local resumes | Automated QA, rollback and acceptance policy | Regularized oriented-normal snap | Question answered |
|---|---|---|---|---|---|
| **B0 — current upstream** | Yes | Current ordinary workflow | No new controller | No | What does the user already have? |
| **B1 — schedule-only** | Same | `65,115,165,215`, with the same declared anchor policy | No new automatic intervention; retain failure logs | No | Does staging alone explain the gain? |
| **B2 — controlled growth** | Same | Same | Yes, fixed policy and retry cap | No | Does the proposed controller add value beyond staging? |
| **B3 — complete method** | Same | Same | Same as B2 | Yes, fixed bounds and abstention | Does snapping add trustworthy geometry/reading? |

Run the same three RNG seeds for each arm. **The primary B0–B3 contrasts compare corresponding individual-seed runs; three-seed consensus is not included in B2 or B3's primary per-run results.** Report consensus as a separate equal-budget comparison against a preregistered selection/aggregation of three baseline runs. Publish the consensus and baseline-selection rules before evaluation, without selecting on the held-out reading results. The B1→B2 comparison measures the combined single-run controller package; it does not separately establish every detector's effect. Use targeted leave-one-component-out runs only for components on which a specific novelty claim depends.

**Proposed minimum development-independent evaluation:** three physically distinct ROIs per scroll, two scrolls, four arms, three seeds = **72 runs**. Include ordinary, fold/frontier and crushed regions; select them before running. This is a recommended evidence budget, not a prize rule. If resources permit fewer, report the reduced coverage and avoid extrapolating from one favorable patch.

Three seeds measure algorithmic instability; they are not three independent specimens. Confidence intervals should use paired spatial blocks/ROIs, with clustering acknowledged, not millions of pixels treated as independent observations. With only two scrolls, broad generalization remains unproven.

### 6.3 Budget matching

Publish both:

1. **Fixed-budget comparison:** same elapsed/compute allowance; charge all QA, retries, consensus runs, rendering and I/O to the treatment.
2. **Target-quality comparison:** time, compute and operator minutes to reach the same accepted area/readability criterion, counting failures.

If B uses three trajectories for consensus, the reference should receive the same total compute allowance and a declared selection rule. Give each method the same starting information. Separately account for setup, anchor placement, manual repairs and parameter tuning.

`VC_GRID_CACHE_BYTES=8GiB` is a deployment choice. Test it separately if claiming a speed advantage. Report cold/warm cache, total machine RAM, peak resident memory, peak VRAM, local disk, bytes transferred and hardware. Do not assume an 8 GiB cache fits every Colab environment or improves geometry by itself.

### 6.4 External baselines: compare capability on the same public task

The four-arm study establishes internal attribution. It does not establish superiority over other available pipelines. Add a separate comparison on at least one preselected difficult ROI from each evaluation scroll, using the same inspection and resource accounting. Extend that comparison if its results carry the headline claim.

| External baseline | Version / inputs to freeze | Fair-comparison requirement |
|---|---|---|
| HerculeX Trace | Exact 1.5 release commit and the current usable version if materially different | Same scan, ROI and available model/input information; state whether its native multi-piece output is compared as a union or a connected component. |
| ScrollFiesta | Exact source/build/model pins | Include its native refinement and supported output path; measure accepted unique area rather than comparing feature lists. |
| `spiral-fitting` | Exact source pin, initialization, winding constraints and existing surfaces | Charge manual constraint creation and preparation time; do not provide gold target geometry to one method alone. |

Allow each method a documented, reasonable development tuning budget. Report failure to run or unsupported input separately from a measured quality loss. A configuration chosen to cripple a competitor does not establish a practical advance.

## 7. Metrics that withstand adversarial review

### 7.1 Area is a physical quantity with exclusions

Measure mesh area in three dimensions with the correct coordinate units. For each valid triangle:

`area_mm2 = 0.5 × ||(p1−p0) × (p2−p0)||`, with positions converted to mm; divide by 100 for cm².

Keep separate totals for:

- Raw mesh area.
- Unique physical area after overlap/duplicate removal.
- Area supported by the correct single sheet and acceptable local distortion.
- Inpainted-only or geometrically interpolated area.
- Area passing independent inspection and usable for reading.
- Newly accepted area outside the starting surface and prior verified coverage.

Do not infer surface area from a PNG rectangle, pixel upsampling, sheet duplication or a convex envelope. A warped mesh can inflate area; a smoother flattened image can hide that inflation.

The proposed PHerc. 0846B growth **19.69→40–80 cm²** corresponds arithmetically to **2.03–4.06×** only if numerator and denominator measure the same accepted physical quantity. Those endpoints are not measured in this review. The PHerc. 0211 **150–300 cm²** figure is a target without a supplied matched baseline, so no improvement ratio can be asserted.

### 7.2 Zero flags do not prove sheet correctness

windcheck detects particular intersection failures; tifxyz-doctor detects specified mesh problems. A smooth surface can follow the wrong parallel sheet without self-intersection or a sharp jump. Three seeds can agree on the same wrong model prediction.

Require a blinded physical review of complete trajectories through difficult locations, along with stratified random cross-sections and all automated alarms. Report “zero detected crossings among the inspected/tested locations,” not “zero possible errors.”

If zero errors occur in `n` genuinely independent samples, the approximate one-sided 95% upper rate is `3/n`. Thus roughly 300 independent samples would be needed even for a nominal <1% bound. Adjacent CT slices are correlated, so they do not automatically provide 300 independent samples. Do not attach that bound to a conveniently sampled visual montage.

### 7.3 Readability must add information beyond known controls

The awarded public phrases in PHerc. 0846B and PHerc. 0211 are useful regression controls.[J7] The supplied “all five α̣παντα groups” needs a location manifest; the public winner listing alone does not verify five distinct groups. Distinguish independent physical occurrences from repeated views or appearances of the same location.

Keep the exact supplied strings as control labels, with uncertain letters preserved. Do not silently restore accents or missing letters to improve scores. Have at least two independent qualified readers review randomized, identically presented windows without method labels or expected transcriptions. Resolve disagreements through a third reader where practical.

Report letters/strokes judged legible, uncertainty, readable lines and previously unreadable areas. **Use legible-character fractions only on fixed windows with an independently established reference transcript or character count.** For newly exposed text, there is no defensible total-character denominator: report conservative confident/uncertain glyph counts, readable lines and accepted cm² per preregistered physical window. Compare quality on shared physical support and report additional readable coverage separately. A frozen ink model is needed to isolate geometry; if the model changes, add a separate controlled comparison. Recovery of known awarded words is not evidence of newly recovered text. A strong B submission needs improvement in newly exposed, held-out physical regions as well.

### 7.4 The snapper must operate along the sheet normal

On a crushed sheet, global CT Z is not the local depth direction. Define displacement as `p'=p+δn`, with an oriented local normal `n`. A recto-oriented peak cannot be assumed from brightness alone. A maintainer's public discussion explicitly warns that gradient peaks need not be the recto and that ink may lie slightly away from an interface.[J9]

Use independently determined face orientation, bounded displacement, smoothness regularization and an uncertainty threshold. A conservative proposed bound is below both a declared subvoxel cap and a fraction of independently estimated local inter-sheet separation; publish the actual values. Reject multi-peak/close-contact cases rather than forcing a peak choice. “Subvoxel” must name which voxel scale.

Show signed displacement, normal confidence, ambiguity/abstention, nearest-sheet separation and original-versus-snapped cross-sections. Measure physical surface placement and frozen-model reading separately. An improved interface-distance score alone is not improved ink localization.

### 7.5 Inpainting: retain the actual distinction

At the specified VC3D pin, `flatboi --inpaint` fills invalid **surface geometry cells** using `inpaintSurfaceHoles`; it is not automatically a text-painting operation.[J12] It can still create apparent coverage unsupported by traced data.

Retain the original validity mask and publish a filled-cell mask. Exclude filled-only cells from the primary accepted/new-readable area until independently checked against the CT. Provide an inpainting-off result and trace its effect on flattening, not just on image appearance. This permits legitimate geometric interpolation without presenting interpolated surface as independently recovered papyrus.

## 8. Exact quantitative tables and figures for the review packet

### 8.1 Main result table — fill every cell; leave no failures out

Use one row per scroll/ROI/arm/seed in the machine-readable supplement, and a grouped version below in the report.

| Scroll / frozen ROI | Arm | Unique valid cm² | Independently accepted cm² | New accepted cm² | Largest verified connected component cm² | Inspected sheet errors / inspected opportunities | Blind legible / reference characters on controls; confident / uncertain counts on new text | Operator min | End-to-end time | Peak RAM / VRAM | Failures / retries |
|---|---|---:|---:|---:|---:|---|---|---:|---:|---|---|
| PHerc. 0846B / each of 3 ROIs | B0–B3, all seeds | To measure | To measure | To measure | To measure | To measure | To measure | To measure | To measure | To measure | To measure |
| PHerc. 0211 / each of 3 ROIs | B0–B3, all seeds | To measure | To measure | To measure | To measure | To measure | To measure | To measure | To measure | To measure | To measure |

Never substitute an attractive pooled mean for per-scroll failures. Include total valid overlap, removed duplicate area and inpainted area in the supplement.

### 8.2 Attribution and quality tables

| Contrast | Primary effect | Required uncertainty / tradeoff |
|---|---|---|
| B1−B0 | Added accepted area / reduced operator minutes from staging | Paired ROI distribution, all seeds, actual compute difference. |
| B2−B1 | Added accepted area / fewer failures from automatic control | QA and retry overhead; rejected good regions; persistent blind spots. |
| B3−B2 | Surface-placement and readability change from snapping | Displacement distribution; abstentions; signed regression cases. |
| B3 versus current pinned external baselines | Practical advance beyond available tools | Matched input information, budget, ROI and validation rules; any unavailable comparison labeled. |

| Geometry / image audit | Minimum reported quantities |
|---|---|
| Flattening distortion | Area-weighted distribution of edge-length distortion or metric singular values; median, p95, p99 and thresholded area. |
| Sheet identity | Reviewed continuous cross-sections, sheet-jump counts, agreement/disagreement and unreviewed regions. |
| Surface fidelity | Independent CT landmark distances or another justified physical reference; avoid using the optimized score as its own truth. |
| Ink/readability | Frozen-model metric on held-out labels where available, plus blinded reading and uncertainty. |
| Coverage | Initial, gross final, unique final, rejected, inpainted and accepted new area. |
| Robustness | Every seed, ROI and failed attempt; sensitivity to the most consequential controller thresholds. |

### 8.3 Suggested internal gates for a credible top-tier case

These are deliberately demanding **recommendations**, not official scoring thresholds and not a guarantee of a $20,000 award:

- **Effect:** the median accepted-area gain at fixed budget should reach approximately 2× on PHerc. 0846B if retaining the headline 40–80 cm² goal. Report all per-ROI effects and a matched PHerc. 0211 baseline; reject a headline supported by only one fortunate run.
- **Quality:** do not accept increased area accompanied by material degradation in sheet identity or blinded readability. On shared fixed windows with reference character counts, predeclare a practical non-inferiority margin, such as five percentage points in legible-character fraction, and explain uncertainty if the sample is too small to resolve it. Use counts/coverage, not an invented fraction, on previously unread text.
- **Known-text controls:** each declared public reference group remains recoverable or has a disclosed failure. This is regression evidence, not new reading.
- **New reading:** show previously unusable physical regions becoming legible in independent review. Publish conservative counts, locations and uncertainty; do not require a desired phrase.
- **Utility:** at least two independent users should reproduce a run, with at least one using the output in a real segmentation/reading workflow. This is a proposed adoption target, not a formal minimum.
- **Reproducibility:** a fresh environment reproduces the geometry/quality conclusions using the released manifest and tolerances. Bitwise identity is only claimed if actually established.

If a 2× area increase is unavailable but a large, reliable operator-time reduction is demonstrated at equal quality, that can be the main claim. Change the headline to match the strongest measured result.

### 8.4 Required visual overlays — exact content

| Figure | Contents | What the judge should be able to determine |
|---|---|---|
| **F1: full physical footprint** | B0–B3 on the same CT ROI; initial surface outline; unique accepted area; excluded/cropped/inpainted cells; cm scale | Whether the apparent gain is real coverage or presentation. |
| **F2: cross-section stack** | Same sampled slices, original CT grayscale; each method's surface overlay; local normals and sheet labels; sequential views through the hard fold | Whether a mesh stays on the intended sheet. |
| **F3: growth and rollback** | Overlays at generations 0/65/115/165/215; bad frontier, detector signal, rejected checkpoint and accepted rollback continuation | What the controller actually prevents and recovers. |
| **F4: snapper physical evidence** | Before/after surfaces, signed normal-displacement map, peak profiles, uncertainty/abstention mask, close-contact examples | Whether snapping respects recto and avoids neighboring interfaces. |
| **F5: seed consensus** | Three independent outputs and their agreement/disagreement mask; conservative accepted result; runtime accounting | Whether consensus adds evidence or only hides variability. |
| **F6: raw fibers and text** | Raw surface render, frozen ink prediction, identical-pitch baseline; matched contrast and scale; separate transcription panel | Whether fibers and writing improve without annotation leaking into the image. |
| **F7: flattened geometry** | Area/edge distortion heatmap, tears/seams, true borders and inpainted cells | Whether flattening conceals stretch, duplication or missing support. |
| **F8: A2 registration** | CT checkerboard or alternating views; held-out landmark vectors; label contours before/after; common valid support and lost border | Whether label alignment follows anatomy rather than the optimization target. |

Include at least one failure and one abstention. Supply both full-resolution unannotated images and annotated explanatory overlays. An overlay is a diagnostic illustration; the underlying reading evidence must remain available without drawn letters.

## 9. PR framing and maintainer acceptance in Weeks 1–2

### 9.1 Follow the actual contribution policy

The public guidelines require a human-encountered problem in a real scroll workflow, real before/after evidence and personal code review. For LLM-assisted PRs, they explicitly require **human-written commentary** explaining usefulness.[J3] The PR template asks the submitter to personally verify that its example/proof was produced by that PR.[J3a]

The outlines below are planning aids. **The human author must write the relevance narrative from their own actual experience and make the verification attestation themselves.** Do not paste assistant-produced prose and describe it as satisfying that authorship requirement.

### 9.2 A1 framing

**Suggested title:** “Preserve surface-render detail and correct orientation in [the actual affected workflow].”

The opening should identify the task being attempted, the affected public scroll and the observed failure. Then explain the minimal behavioral change and the usable output it enables. Move interpolation order, cache behavior and detailed flags below the first paragraph.

Separate the orientation correction, resampling change, direct-volume autofocus and presentation crop into reviewable commits. If they touch different subsystems or lack a shared failure reproduction, split PR A1 rather than insisting that the prize plan must equal exactly two PRs. Bundle small contributions in Entry A's eventual prize submission.

**A1 merge-readiness checklist:**

- [ ] Exact current upstream revision and actively used consumer identified.
- [ ] Reproduction on PHerc. 0846B and PHerc. 0211, with publicly accessible input/mesh identifiers.
- [ ] Minimal failing command and actual observed result recorded.
- [ ] Before/after figures use the same physical footprint; crop losses are quantified.
- [ ] Both orientation conventions have explicit physical ground truth.
- [ ] Interpolation and autofocus effects are isolated, including ringing/noise and depth-selection failures.
- [ ] Default behavior, compatibility and optional flags are documented; no unrelated refactor.
- [ ] Direct Zarr reading handles chunk boundaries and produces bounded memory/I/O on the real example.
- [ ] The baseline/control path reproduces upstream and has symmetric treatment toggles.
- [ ] Focused regression checks and the relevant upstream checks pass; human has reviewed the patch.

### 9.3 A2 framing

**Suggested title:** “Correct residual cross-resolution mask alignment in [the affected consumer], preserving valid support.”

Explain the actual mask displacement experienced during reading/training, how it affects that consumer, and the corrected behavior. State explicitly how #2505/current atlas transforms are used and why a local residual correction remains necessary. The cross-resolution artifact's date is provenance, not proof that the current pipeline is still wrong.

**A2 merge-readiness checklist:**

- [ ] Reproduce the failure after applying current transforms; preserve the original September artifact and checksum.
- [ ] Identify the exact frame/convention causing the error and its physical displacement in µm.
- [ ] Reuse existing registration/transform infrastructure; document the narrow capability not already provided.
- [ ] Opt-in correction leaves unaffected workflows unchanged and abstains when confidence is inadequate.
- [ ] Ink and validity masks receive the same non-wrapping coordinate operation.
- [ ] Integer/subpixel interpolation, padding and out-of-bounds semantics are explicit.
- [ ] Held-out landmarks and fixed-support measurements validate alignment independently of NCC fitting.
- [ ] A currently unaffected real-scroll control shows no regression.
- [ ] Source arrays remain recoverable; transform provenance prevents double correction.
- [ ] Downstream output is demonstrably more useful, and a maintainer can reproduce it without a large download.

### 9.4 Review schedule that increases the chance of a timely merge

| Date window, Eastern calendar dates | Deliverable | Decision |
|---|---|---|
| **Nov 30–Dec 2** | Reproduce failures against current upstream; pin data; resolve #2505 overlap; correct novelty/license statements | Drop or narrow a claim that no longer survives current upstream. |
| **Dec 3–4** | Small reviewable diffs; real-data figures; independent-control evidence; human-written motivation | Do not open a broad PR merely to preserve a launch date. |
| **Dec 5–7** | Public A release/PRs with complete evidence; usable B preview if ready | Record exact release revisions and substantive user feedback. |
| **Dec 7–10** | Address reviewer comments in focused changes; rerun only affected proof; maintain compatibility | Avoid accumulating unrelated features during review. |
| **Dec 10–14** | B release with predeclared ablations, controls, provenance and clean-environment demo | If results are incomplete, publish the useful scope and qualify the prize ambition. |
| **Remainder of December, before the actual published deadline** | External reruns, defect fixes and measured adoption; freeze final result manifest | Submit A as a bundle; submit B separately only for distinct substantial work, cross-referencing shared components. |

No plan can guarantee a maintainer's review time or merge. The controllable variables are clarity, narrow scope, reproduction cost, demonstrable usefulness and responsive follow-up. This report does not send messages or create PRs.

## 10. Licensing and packaging fixes before December 5

### 10.1 Replace the blanket license claim

Recommended description, conditional on actual authorship/provenance:

**Original orchestration and postprocessing code is MIT licensed. External software, model weights, scan data and derived sample assets retain their own documented terms.**

| Component | Verified issue or required check | Release action |
|---|---|---|
| New independently authored controller | MIT is possible if provenance supports it | Keep authorship and third-party adaptation records. |
| VC3D / Volume Cartographer at the proposed pin | Component NOTICE specifies GPL-3.0-or-later despite root MIT | Preserve notices; determine source/distribution obligations for any shipped binary or modified component.[J10] |
| Public CT assets | Default CC-BY-NC 4.0 unless an asset says otherwise | Record exact license and dataset-specific citation; do not relabel crops/data as MIT.[J11] |
| Models and labels | License is asset-specific; public download is not a blanket redistribution grant | Pin each weight/label release and record its terms separately. |
| Optional ScrollFiesta-related code | Public notices identify research-only/commercial-redistribution restrictions in dependencies | Benchmark independently; do not copy or bundle dependencies under a blanket MIT label.[J13] |
| Docker image / binary bundle | May redistribute components whose terms differ from the wrapper | Include notices, corresponding-source plan where required, exact build inputs and allowed redistribution scope. |

Using subprocesses does not automatically settle the legal status of a combined distribution. Do not copy GPL implementation into files labeled MIT. A practical starting package can contain original controller code plus explicit instructions for separately obtaining upstream tools, with all terms identified; any binary distribution needs its own review. These are concrete provenance issues, not a reason to halt independent MIT development.

The monthly form's permissive-license condition and the existing GPL backend require precise disclosure. Do not promise to relicense code you do not own. Keep the submitted original contribution and the inherited runtime clearly identified, and resolve any uncertainty about the award condition before accepting it.[J2][J10]

### 10.2 Reproducibility manifest

The release should include a human-readable manifest plus a machine-readable equivalent containing:

- Full source commit SHAs, release tags and exact build options for each component.
- Public sample/scan IDs; source object identifiers and immutable versions or content hashes where available; shape, dtype, axes, voxel pitch and pyramid level.
- Transform direction, coordinate order, voxel-center convention, units, orientation, recto/verso convention and transform hashes.
- Starting surfaces/anchors, their hashes and original-validity masks.
- Model identifiers, weight hashes, training provenance, spatial split and inference parameters.
- Growth schedule, generation semantics, loss parameters, snap bounds, QA thresholds, retry limits and all RNG seeds.
- Resource limits, hardware, operating-system/environment locks, cold/warm cache and download accounting.
- Every run's exit status, accepted/rejected checkpoints, failures, final artifacts and metric script version.
- Output tifxyz metadata/units, flattened scale, mesh and render provenance, inpaint/crop/validity masks and license/citation entries.

A directory named `20260918` is not by itself an immutable data version. Record exact assets. If a URL is mutable, record its checksum and the date retrieved. Do not expose credentials in notebooks or logs.

### 10.3 Verify literal CLI compatibility before release

The blueprint's option spellings and runtime behavior have not been executed here. At the pinned revision, explicitly verify `resume_opt`, `--rewind-gen`, `--rng-seed`, `VC_GRID_CACHE_BYTES`, `vc_grow_seg_from_segments`, the `spiral-fitting` handoff and the rendering direction flags. Identify which are existing upstream options and which must be implemented by the new wrapper. Check whether the cache parser accepts a string such as `8GiB` or requires an integer byte count. Record supported help/configuration output and one real successful invocation per required path. A command-shaped proposal is not evidence that the upstream CLI supports it.

### 10.4 The Colab demonstration must demonstrate the claimed task

Make a small bounded public ROI the default. Fetch only required chunks; identify expected download size, disk/RAM/VRAM, wall time and CPU/GPU assumptions. Pin dependencies and avoid silently resolving the latest upstream version.

Run the notebook in a fresh environment with no developer cache. Verify the actual growth, QA and export sequence—not merely a viewer loading precomputed outputs. Precomputed outputs are useful as a clearly labeled fallback. Record whether the promised 8 GiB cache, native dependencies and exporter builds are compatible with the tested runtime.

Show that an external user can import the exported surface into the intended consumer and reproduce its coordinate location and scale. A successful file write is not proof of a correct coordinate handoff.

## 11. Submission strategy and realistic award positioning

### Entry A

Bundle the small upstream contributions into one monthly entry. Lead with the real reading/rendering problems repaired, the public proof and the current adoption. List PR status accurately: opened, reviewed, merged and used are different states. If A2 only identifies data anomalies and has no deployed repair, the present anti-audit preference makes it a much weaker component.

A $2,500–$5,000+ case needs unusually consequential benefit or use relative to ordinary maintenance. Public recent awards show that correctness PRs can be valued at a few hundred dollars.[J7] Do not describe the desired tier as a likely outcome based on PR count.

### Entry B

Keep a distinct submission only if B has a substantial independent result. Cross-reference A where it is a dependency; do not count the same images, code or gain as two independent contributions.

For the four required contribution questions, prepare an evidence outline:

| Question | Evidence to place beside the answer |
|---|---|
| Which data? | Only PHerc. 0846B and PHerc. 0211 evaluation manifests, with exact scans/ROIs and public sources; supplementary controls limited to the allowlist. |
| How does reading become more likely? | Valid new surface, improved readable region or reduced operator work at equal quality. |
| What becomes possible? | A documented hard region that the current baseline cannot complete within the budget, or a reproducible reduction in intervention. |
| What proves it? | Four-arm tables, raw CT/mesh overlays, blinded reading, complete runs and external reproduction. |

No collection of numeric thresholds makes a comparative discretionary award “undeniable.” The proper ambition is a submission that makes a skeptical judge's alternative explanations difficult to sustain. If B yields only a usable wrapper, known-word regression and modest engineering improvements, it can still deserve a progress award; its present evidence would not justify promising the top tier.

## 12. Prelaunch decision list

Before **December 5**, resolve these in order:

1. Remove the #2486/16× novelty claim and pin the full corrected baseline.
2. Diagnose A2 against #2505 and current transforms; retain only a demonstrated residual problem.
3. Replace “100% MIT” with a correct component-level description.
4. Define crop area, oriented-normal snapping, inpainting exclusions and unique accepted area.
5. Freeze real ROIs, controls, baselines, seeds, budgets and the four-arm protocol.
6. Mark all supplied metrics as measured-with-artifacts, unverified, or targets; never combine those categories.
7. Have the human author reproduce the real failures, review the patch and write the required relevance narrative.
8. Release the useful narrow work and a small reproducible demo; collect substantive adoption evidence during the month.
9. Recheck the live December form/deadline and distinguish A's shared maintenance from B's independent advance.

**Recommended strategic allocation:** spend less effort adding more named components and more effort proving a valid new reading surface, a fair baseline and external usability. Those three outcomes carry the strongest answer to both the wrapper objection and the current preference for contributions that directly help read the scrolls.

## Public sources and verification notes

Public GitHub API/file reads were used where the web renderer could not fetch a PR. No repository was cloned or inspected locally. The benchmark tables above are specifications; none represents an experiment run for this review.

- **[J1]** Vesuvius Challenge, [Open Prizes](https://scrollprize.org/prizes), monthly program, checked 29 November 2026.
- **[J2]** [Live November 2026 Progress Prizes form](https://docs.google.com/forms/d/e/1FAIpQLSeB6MC_--4UCCEGc3zalX57-uE4puRcE_vJoYJCrEt4uYaaaw/viewform), fields and terms as retrieved on the review date. Recheck the live destination for December.
- **[J3]** ScrollPrize/villa, [CONTRIBUTING.md](https://github.com/ScrollPrize/villa/blob/main/CONTRIBUTING.md), real-scroll proof and AI-assisted contribution guidance.
- **[J3a]** ScrollPrize/villa, [PR template](https://github.com/ScrollPrize/villa/blob/main/.github/pull_request_template.md), including personal verification.
- **[J4]** [PR #2486](https://github.com/ScrollPrize/villa/pull/2486); [maintainer correction](https://github.com/ScrollPrize/villa/pull/2486#issuecomment-7141302471); [author acknowledgment](https://github.com/ScrollPrize/villa/pull/2486#issuecomment-7143154722); [public ancestry comparison](https://github.com/ScrollPrize/villa/compare/ff995b38a54906d491dd6d16bbd58a8319954b18...17502fd); [full baseline commit](https://github.com/ScrollPrize/villa/commit/17502fdecc41d2575fd709312516b7c0d146a710). Checked through public remote API/file reads. The PR body includes stale advice that the later review corrects.
- **[J5]** [PR #2505, volume-registration](https://github.com/ScrollPrize/villa/pull/2505); [public metadata](https://api.github.com/repos/ScrollPrize/villa/pulls/2505). Merged 16 November 2026; its comparison metrics are upstream-reported.
- **[J7]** Vesuvius Challenge, [Winners](https://scrollprize.org/winners), July–October tool awards and the published PHerc. 0846B/0211 control readings. Only allowlisted scroll material is used in this review.
- **[J8]** [HerculeX README](https://github.com/adambetka2/HerculeX/blob/main/README.md), public remote read of features/version discussion; [ScrollFiesta public repository](https://github.com/Hob3rMallow/scrollfiesta_public). A benchmark must replace mutable `main` with exact pins.
- **[J9]** [Villa issue #192](https://github.com/ScrollPrize/villa/issues/192), especially the 13 August 2026 comment explaining why interface-gradient proximity is not ink/recto ground truth.
- **[J10]** Volume Cartographer at the specified pin: [LICENSE](https://github.com/ScrollPrize/villa/blob/17502fdecc41d2575fd709312516b7c0d146a710/volume-cartographer/LICENSE) and [NOTICE](https://github.com/ScrollPrize/villa/blob/17502fdecc41d2575fd709312516b7c0d146a710/volume-cartographer/NOTICE); compare [villa root license](https://github.com/ScrollPrize/villa/blob/main/LICENSE).
- **[J11]** Vesuvius Challenge, [Data formats, licensing and citation](https://scrollprize.org/data), including asset-specific exceptions.
- **[J12]** [Pinned flatboi.cpp](https://github.com/ScrollPrize/villa/blob/17502fdecc41d2575fd709312516b7c0d146a710/volume-cartographer/libs/flatboi/flatboi.cpp), inspected remotely for `--inpaint` and `inpaintSurfaceHoles` semantics.
- **[J13]** ScrollFiesta, [third-party notices](https://github.com/Hob3rMallow/scrollfiesta_public/blob/main/THIRD_PARTY_LICENSES.md), including GCoptimization and Triangle restrictions.

