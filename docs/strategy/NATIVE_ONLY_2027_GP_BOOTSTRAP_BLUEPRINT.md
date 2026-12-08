# Native-only 2027 Grand Prize bootstrap blueprint

**Decision date: 2026-11-30. Target: public PHerc0211, eligible volume `20250821151803`.**

## Executive decision

**Proceed with a bounded native-only research pilot. Do not yet commit to a claim of 70% whole-scroll legibility.** The absence of a certified pretrained checkpoint does not imply an absence of usable supervision: original fragment IR labels and pinned 2023–2024 PHercParis4 label releases provide a defensible seed. The most consequential remaining unknown is whether a model trained from random initialization on that seed retains useful ink sensitivity on independently evaluated native ESRF data.

The first experiment should train independent local-3D and wider-context 2.5D branches and test their multiplicative support score. It directly tests whether the supplied architectural-complementarity result survives the stricter training policy. Add native-only self-supervision only if a paired downstream comparison demonstrates value. Surface ownership and context-occupancy interventions are the next two experiments, specified in the companion report.

**There is no defensible exact labeled-area requirement or guaranteed Colab cost-to-prize in the available evidence.** This document supplies exact coordinate transforms, explicit proposed learning-curve sizes, runtime-metered spending limits, and decision gates instead of inventing those quantities. No training experiment or whole-scroll reconstruction was executed for this report.

### Evidence conventions and scope

- **VERIFIED:** supported by a directly checked public primary source; URLs appear in the source register.
- **UNVERIFIED:** acquisition date, artifact version, grid mapping, ancestry, quantity, or performance not established by the inspected evidence. Missing evidence is not proof of contamination.
- **PROPOSED:** a design choice, budget ceiling, threshold, or experimental hypothesis, not a measured result.
- **DERIVED:** arithmetic or statistical reasoning from explicitly stated inputs.
- **USER-ESTABLISHED:** the supplied experimental results and previous 53-repository census. Those results are accepted here, not claimed to have been independently reproduced or re-audited.

Only PHerc0846B, PHerc0211, PHerc0139, PHerc0009B, PHerc0814, PHercParis4, PHerc1667, PHerc172, PHerc0332, and the original 2023 Kaggle fragments enter the proposed corpus. `PHerc0172` in official URLs is the catalog spelling of the allowed PHerc172. No other scroll is proposed for training, validation, or generalization analysis.

## 1. Current target and rule boundary

The live rules list PHerc0211 `20250821151803`; PHerc1667 is absent. First place is $800,000 within a $1 million pool. They require complete recto unrolling, allowing a limited disconnected-outer-patch exception, and at least 70% individually legible preserved characters **per counted column**. Human input is capped at eight documented hours; training/prediction overlap is forbidden. Public other-scroll resources are permitted, but the exact prohibition is: **“Data derived from higher resolution scans of the submitted scroll volume cannot be used.”** [S01]

The internal all-scroll rescan exclusion is stricter than that target-specific wording. This interpretation is not an organizer ruling. The deadline is June 25, 2027, 11:59 p.m. Pacific, as independently stated in the official FAQ. [S02]

### Target metadata: distinguish scan ID from volume ID

| Field | PHerc0211 | PHerc0846B | Evidence status |
|---|---|---|---|
| Scan identifier | `20250720140115` | `20250719185515` | VERIFIED catalog fields |
| Native released volume identifier | `20250821151803` | `20250804142305` | VERIFIED catalog fields |
| Released voxel pitch | 9.362 µm | 9.362 µm | VERIFIED |
| Energy | 113 keV | 113 keV | VERIFIED |
| Facility | ESRF Grenoble | ESRF Grenoble | VERIFIED |
| Beamline specifically BM18 for this exact acquisition | UNVERIFIED | UNVERIFIED | Inspected rows identify ESRF, not a beamline-specific acquisition log |
| Exact acquisition calendar date/time | UNVERIFIED | UNVERIFIED | Do not decode an identifier and call it independently verified |
| Exact volume publication date | UNVERIFIED | UNVERIFIED | Volume IDs are not release certificates |

Sources: official object pages [S03–S04]. A released voxel pitch is not a measurement of optical resolution or detector sampling. In particular, neither a pyramid level nor a coarse export of a forbidden fine scan qualifies merely because its final voxel size is near 9 µm.

## 2. Operational definition of native-only

For this blueprint, admissible roots are approved original native acquisitions, original allowed fragment IR photographs, independently native annotations, and the pinned pre-rescan legacy label artifacts listed in §3.1. Further learned derivatives must stay entirely within that admissible chain. The legacy-label allowance does not authorize importing historical model weights. The original Kaggle fragment acquisition is an explicit legacy exception to the 7.91–9.362 µm scroll-input range; it is not permission to import later finer rescans.

No 2.4 µm / 1.129 µm rescan, resampled rescan, transferred mask, teacher prediction, distillation target, model-selected annotation, or learned geometric intermediate derived from such a rescan enters training. Apply the restriction transitively. A hand correction does not remove a rescan teacher's ancestry. A model trained from random weights on transferred labels is still inadmissible.

All **new** encoders, decoders, projectors, auxiliary heads, and calibrators start randomly or from checkpoints produced by this logged native-only pipeline. Do not load ImageNet, video, DINO, ink, surface, winding, or VLM checkpoints. Historical label authors having used generic external pretraining is a different question: a mask fixed before the prohibited rescans can still be independent of those rescans. Banning every historical annotation ever touched by any pretrained model would be a further policy, not one silently imposed here.

This definition addresses information ancestry. It does not certify a label as correct, a mesh as well aligned, or a recovered character as legible.

## 3. Public labeled-corpus audit

The audit covers the requested dataset families and relevant supplemental public label pointers. It is not a claim to have inspected every community server byte or historical Discord attachment. Dataset sizes and unique usable cm² remain **UNVERIFIED** until actual pixels, geometry, confidence masks, and overlaps are checked.

### 3.1 Historical admissible seed

| Dataset or exact snapshot | Public date evidence | Classification | What the evidence actually permits |
|---|---|---|---|
| Original 2023 Kaggle **training Fragment 1** IR-aligned ink mask | Original 2023 competition; dataset paper first submitted **2023-04-04**. Individual mask upload day UNVERIFIED. | `CONFIRMED_NATIVE_ONLY_LABELS` for the original release | IR-based supervision independent of the later forbidden rescans. Current mirror bytes require identity verification. [S05–S07] |
| Original 2023 Kaggle **training Fragment 2** IR-aligned ink mask | Same provenance and date limitations | `CONFIRMED_NATIVE_ONLY_LABELS` for the original release | Do not treat fragments from the same parent papyrus as independent scroll domains. [S05–S07] |
| Original 2023 Kaggle **training Fragment 3** IR-aligned ink mask | Same provenance and date limitations | `CONFIRMED_NATIVE_ONLY_LABELS` for the original release | Keep original IR masks separate from later model-generated masks. [S05–S07] |
| PHercParis4, Youssef Nader First Letters `labels.zip`, commit `d94cbd8c13bd0ada4bce1594ef3d81e86b17c1ff` | Git label-adding commit **2023-10-12T14:14:32Z**; official announcement **2023-10-12** | `CONFIRMED_NATIVE_ONLY_LABELS` for that pinned artifact | Historical native-scroll iterative annotations; pair with original native surfaces. Not all pixels are independently hand-observed physical truth. [S08–S09] |
| PHercParis4, Farritor/Nader/Schilliger GP `all_labels`, commit `5b7333cc99a4750697ee7f4acf327730eb88e713` | Git initial commit **2024-02-05T09:26:51Z**; official winner announcement **2024-02-05** | `CONFIRMED_NATIVE_ONLY_LABELS` for that pinned snapshot | **46 Git-tracked mask files**, verified through the public API. This is a file count, not 46 independent regions, nor a labeled-area measurement. [S10–S12] |

The GP repository describes iterative label expansion and cleaning. Its download mapping refers to historical PHercParis4 surfaces. The pinned masks predate the later listed fine rescans. This is affirmative historical provenance, not certification of a modern folder with a similar name. Native-volume pairing, grid validation, pixel-quality review, and physical overlap removal remain required before training. The first-letters ZIP and GP masks may overlap; do not add their areas naively. [S09–S13,S35]

The GP label snapshot is a joint team release. No separately authenticated Julian Schilliger ink-mask corpus was established beyond that joint release; his segmentation work is not an extra ink-label dataset.

### 3.2 Candidates that cannot be admitted as clean labels

| Candidate | Checked public timing / acquisition evidence | Classification and reason |
|---|---|---|
| Separate native Kaggle **8 µm** acquisition/package | Exact acquisition and package release date UNVERIFIED | `UNVERIFIED`. A documented downsample of an approved original is permissible, but adds no independent acquisition or surface area. [S05–S07] |
| Luke Farritor's separate First Letters Drive ZIP | Historical existence in **2023-10-12** announcement; linked archive snapshot dated **2024-12-25** | `UNVERIFIED` for the current downloadable payload/version. The inspected external ZIP link did not expose verifiable bytes. Prefer pinned joint masks. [S08,S14] |
| Supplemental Scroll 1 masks attributed to Anton Repushko, Nicola Bodill, or Sean Johnson | Historical organizer links; some server entries display 2023 dates | `UNVERIFIED` at current artifact level. Directory modification dates and Discord links do not establish an immutable label lineage. Deduplicate against GP masks if later verified. [S15–S16] |
| PHerc1667 alleged original 2023 ink masks | Original 7.91 µm / 53 keV DLS volume `20231117161658` verified; exact acquisition day UNVERIFIED | `UNVERIFIED` as ink labels. A native volume and tentative model outputs are not an established supervised ink corpus. Modern readable text cannot silently be transferred back. [S15,S17] |
| PHerc0332 alleged original 2023 ink masks | Original 7.91 µm / 53 keV DLS volume `20231117143551` verified; exact acquisition day UNVERIFIED | `UNVERIFIED` as ink labels. The official page reports segmentation without recovered text; fiber/surface labels are different targets. [S18] |
| PHerc172 current native maps / masks | 7.91 µm / 53 keV DLS scan `20241024131838`; exact mask release date UNVERIFIED | `UNVERIFIED`. A same-scan teacher map does not establish the teacher's training ancestry. [S19,S20] |
| July 2026 organizer `ink-labels` collection, restricted to allowed objects | Catalog heading **2026-07**; per-mask creation dates UNVERIFIED | `UNVERIFIED` collection-wide. The README describes iterative labeling but lacks a complete per-mask acquisition/teacher ledger. Specific documented transfers below are positively excluded. [S21–S22] |
| Specific reader-v2 dense-label subsets for PHerc0139, PHerc0814, PHerc0009B | Author README checked 2026-11-30; exact label publication dates UNVERIFIED | `CONTAINS_RESCAN_TRANSFERRED_LABELS`. Explicit finer-scan teacher maps are registered to native inputs; 9B is **8.64 µm / 116 keV**, not 9.362 µm / 113 keV. [S20] |
| PHerc0211 First Letters output **if reused as labels** | Official announcement **2026-11-15**; independent mask creation dates UNVERIFIED | `CONTAINS_RESCAN_TRANSFERRED_LABELS` transitively. The winning scratch-trained model used transferred high-resolution predictions/labels, including allowed PHerc0814 and PHerc0009B sources. Independently native-only masks for the target remain `UNVERIFIED`. [S23] |
| PHerc0846B First Letters output **if reused as labels** | Official announcement **2026-11-24**; independent mask creation dates UNVERIFIED | `CONTAINS_RESCAN_TRANSFERRED_LABELS` transitively: output uses reader-v3, which inherits reader-v2's rescan-supervised lineage. Independently native-only masks remain `UNVERIFIED`. [S20,S24–S26] |

The last two rows do not deny the discoveries or their papyrological review. They distinguish a discovery image from a clean training-mask source. A native-input prediction does not become native-only supervision by being traced or approved by a human.

### 3.3 Metadata discrepancies that must remain visible

**PHercParis4 date:** the original EduceLab paper reports September 2019 DLS acquisition; the current catalog describes 2023 acquisition and lists `20230205180739` / `20230206171837`. Both sources support the historical 7.91 µm / 54 keV data, but exact date reconciliation is **UNVERIFIED**. Refer to it as the historical DLS volume distributed for the 2023 challenge. Do not resolve the discrepancy by inventing a reconstruction history. [S06,S13]

**Kaggle spacing:** the official competition description says nominal 4 µm, whereas the original paper reports approximately 3.2 µm fragment acquisition. Exact tangent/depth spacing of each historical Kaggle stack is **UNVERIFIED** here. Do not assume exactly 4.000 µm or substitute a nominal raw-detector pitch for the flattened surface grid. [S05–S07]

**Old segment dates:** a 2023-looking segment identifier attached to a current fine-scan rendering is not proof of a native historical rendering. Verify its volume and coordinate transform.

### 3.4 Raw native acquisitions available for label-free work

These are verified catalog rows, not blanket approvals of associated modern meshes or predictions. Exact acquisition calendar dates and original file publication dates are **UNVERIFIED** unless separately stated above. Select the listed native acquisition itself, not a coarse pyramid of another scan.

| Allowed object | Native scan ID | Chosen native volume ID | Pitch; energy; facility | Source |
|---|---|---|---|---|
| PHercParis4 | `20230205180739` | `20230205180739` | 7.91 µm; 54 keV; DLS | [S13] |
| PHerc1667 | `20231117161658` | `20231117161658` | 7.91 µm; 53 keV; DLS | [S17] |
| PHerc0332 | `20231117143551` | `20231117143551` | 7.91 µm; 53 keV; DLS | [S18] |
| PHerc172 | `20241024131838` | `20241024131838` | 7.91 µm; 53 keV; DLS | [S19] |
| PHerc0139 | `20250720065842` | `20250728140407` | 9.362 µm; 113 keV; ESRF | [S27] |
| PHerc0814 | `20250719170512` | `20250804134230` | 9.362 µm; 113 keV; ESRF | [S28] |
| PHerc0009B | `20250509053741` | `20250521125136` | 8.64 µm; 116 keV; ESRF | [S29] |
| PHerc0846B | `20250719185515` | `20250804142305` | 9.362 µm; 113 keV; ESRF | [S04] |
| PHerc0211 | `20250720140115` | `20250821151803` | 9.362 µm; 113 keV; ESRF | [S03] |

**Final PHerc0211 pipeline:** exclude PHerc0211 from training, SSL, calibration fitting, pseudo-labeling, and early stopping. It remains an inference target. In each scientific LOSO fold, exclude that fold's held-out object equally thoroughly. Native CT from the remaining allowed objects supplies acquisition diversity even when their ink labels are inadmissible.

## 4. Turn provenance-approved artifacts into actual training pairs

Create one manifest record per physically defined region. Required fields are `scroll_id`, `parent_specimen_id`, `scan_id`, `volume_id`, source URL/version, acquisition date with evidence/status, actual tangent/depth spacing, CT checksum, native mesh checksum and creation method, world-coordinate transform, normal convention, label source/version/checksum, label date with evidence/status, teacher ancestors, uncertainty-mask checksum, and split assignment. Compute checksums from downloaded bytes; do not copy invented SHA256 values from a template.

The loader rejects unknown or forbidden ancestors. Historical pinned labels may pass the ancestry gate while failing the grid or quality gate. For a replacement mirror, compare bytes or establish documented derivation. Preserve the original artifacts and transformation recipes rather than overwriting them.

**Labels need three states:** ink, independently verified background, and unknown. Do not assume all zero-valued pixels outside a traced stroke are known blank. Inspect the original label convention and any supervision mask. Apply loss only to verified supervision. Keep ambiguous boundaries in an uncertainty band; compute fractional label coverage when resampling.

Deduplicate in physical coordinates. Neighboring segments, alternate renders, opposite-side crops, upsampled files, and multiple annotations may expose the same underlying CT. Split by specimen and physical region before tiling. For regional validation within a training scroll, remove the entire CT support of overlapping receptive fields, including context windows and normal-depth slabs. A filename split alone is insufficient.

All learned geometry is subject to the same audit. Use historical native meshes with verified origin, new manual native tracing, or deterministic native geometry fitting. A clean ink model evaluated on a surface constructed by an inadmissible surface model is not an end-to-end clean pipeline under the adopted policy.

## 5. Physical-scale and acquisition-domain bridge

### 5.1 Exact coordinate resampling: 7.91 → 9.362 µm

For verified source spacing \(s_0=7.91\) µm and destination spacing \(s_1=9.362\) µm:

\[
r=\frac{s_0}{s_1}=0.8449049348429822,\qquad
q=\frac{s_1}{s_0}=1.1835651074589129.
\]

An output index \(j\), with equal cell-boundary origin, samples source coordinate

\[
i(j)=(j+1/2)q-1/2.
\]

Use \(N_1=\lfloor N_0r\rfloor\) for a contained field of view and retain the explicit physical affine. Do not silently change voxel pitch to align rounded array corners. These calculations are exact for the stated spacings, not a claim about unknown Kaggle UV spacing.

**Proposed antialias implementation:** apply a separable 17-tap windowed-sinc filter on each downsampled physical axis before interpolation:

\[
f_c=\frac{s_0}{2s_1}=0.4224524674214911,
\quad h[k]\propto2f_c\,\mathrm{sinc}(2f_ck)
\frac{1+\cos(\pi k/8)}2,\quad k=-8,\ldots,8,
\]

with \(\mathrm{sinc}(u)=\sin(\pi u)/(\pi u)\), unit DC normalization, reflected boundaries, and trilinear sampling at the explicit coordinates. Record the finite filter: it approximates antialiasing and is **not** a measured scanner PSF. Process masks by physical area coverage; keep unknown supervision unknown.

For surface sampling, construct

\[
X(u,v,d)=V\big(S(u,v)+d\,n(u,v)\big),
\]

where surface positions \(S\) and signed depths \(d\) are in µm and \(n\) is a dimensionless unit normal. Tangent and normal spacing may differ. Resample those axes separately. Render the actual target at its native 9.362 µm spacing, without synthetic sharpening.

**Derived scale checks:** at genuinely isotropic 9.362 µm tangent sampling, 64, 128, and 384 pixels span 0.599168, 1.198336, and 3.595008 mm. A 384² patch covers 0.1292408252 cm². One cm² contains approximately 1,140,940 pixels before masking. With distorted flattening, replace the nominal pixel area by the mesh Jacobian:

\[
A_{\rm cm^2}=10^{-8}\sum_{p\in\text{unique supervised support}}
\left\|\partial_uS_p\times\partial_vS_p\right\|\Delta u\Delta v,
\]

when \(S\) is expressed in µm. Count a physical region once, irrespective of how often it is rendered or augmented.

### 5.2 Energy and phase contrast: what cannot be made exact

Refractive index \(n=1-\delta+i\beta\), attenuation \(\mu=4\pi\beta/\lambda\), propagation distance, detector response, and phase retrieval jointly determine contrast. The single-material Paganin filter contains a frequency factor \([1+(\delta\Delta/\mu)|k|^2]^{-1}\); energy alone does not determine it. [S30] Energy-dependent attenuation also depends on material composition and interaction cross sections. [S31]

Therefore, multiplying reconstructed CT by \(54/113\), \(113/54\), or a squared energy ratio does **not** turn DLS data into ESRF data. It cannot reproduce a changed fringe width, noise spectrum, reconstruction filter, or sample microstructure. Absolute calibration, propagation distances, PSFs, and reconstruction settings for the actual training pairs remain **UNVERIFIED** until their metadata are read.

**Proposed source-only harmonization:**

1. Preserve original intensities and metadata. Apply a fixed robust-normalization rule to papyrus-support samples, \(\tilde x=\mathrm{clip}[(x-\mathrm{median}(x))/(1.4826\,\mathrm{MAD}(x)+\epsilon),-6,6]\). Choose \(\epsilon\) on training data. This deterministic per-input operation is distinct from fitting target-dependent model parameters. Retain a globally normalized companion input in the later ablation if local normalization removes broad ink contrast.
2. Estimate effective edge-spread/MTF and noise-power-spectrum proxies on independently selected **source** native regions, including PHerc0139/PHerc0814 at the target acquisition family. Interfaces in papyrus are not calibration phantoms; retain uncertainty intervals.
3. Degrade to a common supported transfer function. Under a Gaussian approximation, \(\sigma_{\rm add}=\sqrt{\max(0,\sigma_{\rm common}^2-\sigma_{\rm source}^2)}\) in physical units. A blurrier source cannot be made genuinely sharper by this procedure.
4. Match residual noise approximately using colored noise with power \(\max(0,\mathrm{NPS}_{\rm common}-|H_{\rm add}|^2\mathrm{NPS}_{\rm source})\). Measure intensity dependence if relevant. Use native source uncertainty envelopes for blur, gain, offset, and noise perturbations.
5. Preserve a native unperturbed training view. Do not force every sample to the worst blur or erase all high-frequency evidence. Select perturbation strength on source-held-out ink recovery, not reconstruction appearance or target response.

This is robust training over physically motivated nuisance ranges, not a claim to synthesize exact BM18 contrast. Fitted target normalizers, target-trained batch statistics, and entropy-minimization TTA are excluded.

## 6. Native-CT self-supervision from random initialization

### Recommended first pretext task

**Masked native residual reconstruction with paired blur/noise consistency** is the first task to test. It exposes local 3D material structure while making a scanner's intensity scale less useful. It is a hypothesis about useful transfer, not an established maximizing task. MAE and VICReg supply methodological precedents only; none of their weights enter the pipeline. [S32–S33]

Use audited native surface slabs. For the pilot, take 17 depth samples at \(d\in\{-8,\ldots,8\}\times9.362\) µm, with a 128² tangent field. The sampled-center depth span is 149.792 µm. Reject ray/surface regions with ambiguous wrap association. Sample sources equally, then sample physical regions within a source; do not sample in proportion to file size or number of overlapping meshes.

**Proposed exact objective:** standardize \(x\), define residual \(r=x-G_{\sigma}*x\), where \(G\) is a separable 3D Gaussian with physical \(\sigma=18.724\) µm (two voxels after all axes are canonical), truncated at three sigma with reflected boundaries. Exclude invalid samples and their filter-support neighborhoods from the reconstruction loss. Mask 60% of spatial 8×8 blocks through the full depth. Full-depth masking avoids copying nearly identical adjacent slices. Form two independent nuisance views \(T_a(x),T_b(x)\) without geometric misregistration or contrast inversion. Let \(E,D,P\) be randomly initialized encoder, reconstruction decoder, and 128-dimensional projector. Supply the mask as an additional input channel, so a masked sample differs from a legitimate zero. Define \(z_t=P(E((1-M)T_t(x),M))\), for \(t=a,b\), at the same visible spatial coordinates; use unnormalized projected features.

\[
\mathcal L_{SSL}=\operatorname{mean}_{M}\operatorname{Huber}_{1}
\big(D(E((1-M)T_a(x),M)),\operatorname{sg}(r)\big)
+0.1I+0.1V+0.01C,
\]

\[
I=\operatorname{mean}(z_a-z_b)^2,\quad
V=\tfrac12\sum_{t\in\{a,b\}}\operatorname{mean}_j
\max(0,1-\sqrt{\operatorname{Var}(z_{t,j})+10^{-4}}),
\]

\[
C=\frac1{128}\sum_{t\in\{a,b\}}\sum_{i\ne j}
\operatorname{Cov}(z_t)_{ij}^{2}.
\]

The target is a native residual, never a finer rescan or teacher. Variance/covariance terms operate on raw projector features, not unit-normalized vectors. Reconstructing native residuals may still learn papyrus/noise rather than ink; that is why the acceptance test is downstream ink recovery at the same label and compute budget. A lower SSL loss is not a success criterion.

Use a small convolutional encoder before considering a large 3D transformer. Discard its SSL decoder/projector; transfer only weights created in this native run into the supervised local branch. The context branch can have a separate native masked-reconstruction run, avoiding shared features that destroy architectural independence.

**Not primary pretexts:** recto-verso classification depends on trustworthy orientation and may learn acquisition conventions; depth-ordering can exploit trivial index cues; generic global instance discrimination may retain scroll identity. They are optional diagnostics, not replacements for the downstream gate. Do not revive the killed frozen DinoVol experiment or attach a GRL loss.

**SSL pass rule, proposed:** paired source-trained models must improve held-out native ink recall by at least 0.03 absolute at the same predefined hard-site false-positive ceiling in both outer folds, without more than 0.02 loss in blinded letter legibility. Otherwise continue with the random supervised baseline. No claim is made that this gate is already met.

## 7. Supervised architecture and learning sequence

### Two independent views of the same surface

The local branch sees full 3D CT on a 17×128×128 slab and predicts the central 64². The context branch treats 17 depth planes as channels of a 384² 2.5D encoder-decoder and predicts the same central 64². All outputs retain the canonical surface grid; do not downsample the final mosaic to a 21-pixel representation. Use GroupNorm and separate random seeds/parameters. Exact compact model definitions and loss kernels are in the companion report.

Train each branch on the same audited supervision, but **do not train one to imitate the other**:

\[
\mathcal L_{sup}=\mathcal B_M(a,y)+\mathcal B_M(b,y),\qquad
s=\sigma(a)\sigma(b).
\]

Here \(\mathcal B_M\) is masked BCE on known pixels. The product is a support-ranking score, not a calibrated posterior. Select its threshold on source-only validation separately from either branch's threshold. Never compare all three at the same numerical 0.60 cutoff. Train branches independently even if computed in one step; no product-loss gradient forces them to agree.

**Proposed sequence:**

1. Establish the no-SSL random-initialization baseline on original IR and historical scroll masks. In the minibatch sampler choose source specimen uniformly, then use equal quotas of verified ink-containing and verified-background centers when available. Unknown pixels receive zero loss weight.
2. Compare native SSL at fixed labels and a logged compute budget. Keep it only after the transfer gate.
3. Add freshly annotated native source regions where independent human review is possible. Native-model proposals may guide subsequent **training-source** annotation only if their own lineage is clean; record that selection and do not use these proposals as independent test truth.
4. Mine source-only adhesion negatives using out-of-fold native predictions; validate them in native CT. Preserve a randomly sampled hard-negative set so mining does not redefine the test distribution.
5. Run the sheet-ownership and context-intervention tests. Retain only mechanisms that pass both public outer folds, with no target-threshold tuning.
6. For final PHerc0211 inference, retrain the locked recipe on admissible non-PHerc0211 sources. Keep seed, sampler order, transforms, calibration, and checkpoint lineage reproducible.

The supplied `argus`/`v8in` result motivates this design; it does not authorize those checkpoint bytes. Their names here describe architectural evidence, not imported weights.

## 8. Data efficiency: an exact measurement plan, not an invented cm² answer

**Required native-only labeled cm² to achieve 70% on PHerc0211: UNVERIFIED and not identifiable from the supplied results.** AUC, four hard negatives, and a forward/reverse ratio do not determine a cross-scroll learning curve. More pixels from one overlap-heavy region do not substitute for independent papyrus conditions.

**Proposed source annotation ladder:** 0.5, 1, 2, 4, 8, 16, and 32 unique cm², stopping at the actually available admissible area. This is an experimental allocation, not a dataset-size statement or predicted requirement. Use nested physical-region subsets selected before training. Separately report known-positive ink area, known-background area, unknown area, distinct characters, text blocks, parent specimens, and acquisition families.

Run at least four available sizes before fitting a curve such as

\[
\ell(A)=\ell_\infty-cA^{-\beta},\quad c,\beta>0.
\]

Fit only on source-held-out assessments for model selection. Report block-bootstrap intervals and observed points; extrapolated required area stays **UNVERIFIED**. The smallest **tested** area passing the held-out gate is the empirical requirement for that evaluation distribution, not a universal requirement for the whole target. A flat curve across the last two doublings is a reason to change information/geometry, not manufacture more overlapping tiles.

Equal source quotas are a sampling policy, not evidence that enough independent sources exist. If only historical PHercParis4 plus the original fragments survive the label audit, disclose that limited diversity. Native ESRF SSL adds unlabeled acquisition coverage but does not create labeled ESRF ground truth.

## 9. Pilot gates and the distinction between research and prize readiness

Use two outer tests: hold out all PHerc0846B in one fold and all PHerc0211 in the other. Inner calibration and architecture choices use other native source specimens. Keep parent fragments together. Ensure all meshes, masks, CT neighborhoods, normalizers, and SSL inputs honor the split. The companion report defines exact site events and experiment-specific thresholds.

**Data-ready gate:** each outer evaluation needs at least 60 independently adjudicated adhesion/junction sites and 30 true-text blocks, sampled across predeclared native geometry strata. These are proposed minimums, **not verified available counts**. Repeated crops of one ridge do not count as independent sites. If clean, sufficiently reliable references cannot be established, the decisive experiment is blocked by ground truth. Do not fill the gap with First Letters predictions from excluded models.

**Research go:** the first mechanism improves both folds, preserves true ink and letter readability, and meets the hard-negative gate. This authorizes the next research tranche, not a GP claim.

**Stronger investment gate, proposed:** on untouched native-only evaluation regions, require at least 0.80 point-estimate letter recovery with a one-sided 95% lower confidence bound at or above 0.70, separately in each evaluated column. These are marginal per-column intervals; a simultaneous all-column confidence claim requires a multiplicity-adjusted procedure. Include difficult geometry and faint text. Require zero false-text sites among at least 60 independent hard negatives per target; report the conditional one-sided upper FPR bound, 4.87%, rather than claiming zero population FPR. A pilot with only a few preselected readable characters cannot satisfy representative coverage.

Letter scoring uses blinded independent readers and adjudication. Count a character only if identified from the image without textual completion. Mark uncertain characters as not recovered. The preserved-character denominator must be established independently of model success; if it cannot be established, report legibility as **UNVERIFIED**, not as a percentage of the easy characters. Use line/region-cluster uncertainty, not independent-pixel confidence intervals.

**Prize-readiness gate:** reproduce the complete surface-to-image pipeline, assess each submitted column, document surface coverage and disconnected material, and independently audit human time. Whole-scroll reconstruction remains a separate feasibility risk even if the ink pilot passes. Freeze each first target test in advance. After a target holdout has influenced development, retire it as a development set and use fresh untouched public target regions for final regional validation. Fresh regions of the same scroll do **not** restore an unseen-scroll generalization claim; report that distinction explicitly.

**Immediate no-go conditions:** uncertain ancestry; unresolvable label registration; performance gains explained by threshold changes; substantial loss of faint characters; apparent text on independently verified blank adhesion; or a target unrolling process requiring more than the allowed human input. Undertraining or insufficient test examples is **inconclusive**, not proof that native CT has no usable signal.

## 10. Colab compute and risk budget

Actual allocated GPU, CU/hour rate, runtime limits, and measured step time are **UNVERIFIED** until the runtime is inspected. Google's official FAQ explicitly makes hardware availability and limits variable; it does not provide a fixed rate table sufficient to price this experiment. [S34]

Let \(r\) be observed CU/hour. For each training/evaluation operation \(i\), measure wall time \(t_i\) including its data feeding and accumulation:

\[
C_{forecast}=\frac{r}{3600}\left(\sum_iN_i t_i+t_{GPU\ setup}\right).
\]

Reconcile against the actual balance delta. Stage data while no GPU is allocated. Benchmark 100 representative warm steps and evaluation batches. Include those billed benchmark steps in the cap, and continue the same training state rather than restarting them uncharged. The hard stop is based on measured units, with periodic checkpointing and enough reserve to finish evaluation. A quoted rate assigned to “T4,” “L4,” or “A100” without observation would be fabricated.

| Proposed tranche | Hard spending ceiling | Release condition |
|---|---:|---|
| H1, two-fold random-init local/context/product pilot | 28 CU | First data-ready, lineage, and throughput gates |
| Native SSL plus matched downstream comparison | 40 CU | H1 establishes usable native signal or a clear representation bottleneck |
| H2, sheet-ownership paired test | 28 CU | Reliable adjacent-interface supervision exists |
| H3, context intervention paired test | 26 CU | Natural isolated-ink and adhesion strata exist |
| Two further seeds of the selected mechanism | 40 CU | Initial mechanism passes; resolves seed risk |
| Source learning-curve tranche | 60 CU | More unique admissible area is available and needed |
| **Maximum of these research allocations** | **222 CU** | Sequential gates; not permission to spend all tranches automatically |

The initial decision allocation is 28 CU; the first two tranches total 68 CU. These are spending ceilings, **not measured completion-cost estimates**. Full-scroll fitting, data transport/storage, annotation, independent reading, and final inference are outside this research allocation and remain **UNVERIFIED** costs.

For the companion 28-CU experiments, require a measured completion forecast of at most 24 CU and reserve 4 CU. With 4,000 optimizer updates, the allowable average update time is determined by \((24/r\times3600-t_{other})/4000\). If the measured configuration cannot complete inside that time, declare the preregistered pilot compute-infeasible on that runtime. Shortening it and calling a failed, undertrained model a falsification would be invalid.

### Full-scroll inference estimate to measure

At 9.362 µm tangent sampling and a 64² trusted output tile, one cm² requires approximately **278.55 nonoverlapping output tiles** before overlap and edge overhead. For a measured complete-model throughput \(v\) tiles/second, measured unique target area \(A\) cm², and measured overlap factor \(k\), estimate

\[
C_{infer}=\frac{r\,278.55\,A\,k}{3600v}.
\]

Target area, actual throughput, and overlap overhead are not yet verified. The formula makes those unknowns explicit instead of inventing a whole-scroll GPU-hour estimate.

## 11. End-to-end surface and human-input plan

Build the target geometry from approved native CT. Use deterministic spiral/surface fitting and native constraints, or a newly trained native-only geometry model after a separate label audit. Existing software code may be reused; inadmissible downloaded weights and derived surfaces may not. Validate sheet ownership at crushed regions and across cracks before trusting ink probabilities.

**Proposed eight-hour target-run allocation:** 1 hour initialization/orientation; 2 hours winding constraints; 2 hours difficult break/adhesion corrections; 1 hour coverage and detached-patch checks; 1 hour final rerun/inspection; 1 hour reserve. These are planning allocations, not verified achievable timings. Record every target annotation, parameter intervention, edit, and review affecting the output. Keep generic source-dataset work separately logged, and obtain organizer interpretation if its accounting is unclear; do not relabel target-specific work as generic.

Flatten with a recorded world-coordinate map and distortion/normal confidence. Render native slabs with validity masks. Infer overlapping tiles; blend only predictions referring to the same physical surface. Never merge neighboring wraps merely because text-like responses align. Produce per-column static images with physical scales, provenance-linked geometry, and an uncertainty layer for internal review. Abstention can prevent false text, but cannot be counted as recovered writing.

Implement the submission in VC3D with numbered low-distortion `tifxyz` column meshes, matching static images and 1 cm scale bars, and a numbered full-scroll banner. Package a downloadable Docker image and system requirements. Preserve permissive code licensing and the required dataset/checkpoint release terms, including public training and inference experiment logs; respect the rule's full-column mesh requirement and exception for broken/detached regions. [S01]

Release the clean manifest and downloaded checksums, code/environment lockfile, seed and sampler records, all pseudo-label stages, model ancestry, source-only calibration, timing log, held-out results, and a reproducible full replay. Keep the output a CT-supported ink rendering; no OCR or language-model text completion enters the image.

## 12. The one organizer clarification to post

**Draft only; no message has been sent. Exactly three sentences:**

> The 2027 rules permit public pretrained models but prohibit higher-resolution data from the submitted scroll. For PHerc0211 volume `20250821151803` at 9.362 µm, may we use models such as `reader-v3` or `m7` if trained on other scrolls’ 2.4 µm rescans, provided no higher-resolution PHerc0211 information enters the pipeline? Please publish a binding clarification covering pretrained weights, transferred training labels, and model-produced intermediate geometry.

## 13. Engineering handoff

The first milestone is a **versioned, physically paired native seed and trustworthy held-out test set**, followed by H1's 28-CU pilot. A confirmed clean checkpoint can then be created by the project itself. Its label/geometry lineage, source-only validation, and all intermediate states should be released together. There is no need to assume that a native-only checkpoint already exists, and no evidence yet justifying a promise that this plan reaches the Grand Prize's legibility requirement.

## Primary-source register

All sources below were checked **2026-11-30**. Dates beside entries are publication/commit dates when directly established, not inferred acquisition dates. Git pins were obtained from the public GitHub API; binary mask pixels were not downloaded or certified in this audit. Public catalog/source pages may discuss additional scrolls; those are not included in this blueprint's corpus.

- **[S01]** Current rules: https://scrollprize.org/prizes#2027-grand-prize
- **[S02]** Official FAQ: https://scrollprize.org/faq
- **[S03]** PHerc0211 catalog: https://scrollprize.org/data_browser/PHerc0211
- **[S04]** PHerc0846B catalog: https://scrollprize.org/data_browser/PHerc0846B
- **[S05]** Official original Kaggle competition overview, indexed public text (direct page body was not readable): https://www.kaggle.com/competitions/vesuvius-challenge-ink-detection/overview
- **[S06]** EduceLab primary paper, v4 **2024-05-20**, Table 3 / Methods A.1.4 / label alignment: https://arxiv.org/html/2304.02084v4
- **[S07]** EduceLab publication history, first submission **2023-04-04**: https://arxiv.org/abs/2304.02084
- **[S08]** Official First Letters announcement, **2023-10-12**: https://scrollprize.org/firstletters
- **[S09]** Pinned original First Letters labels: https://github.com/younader/Vesuvius-First-Letters/blob/d94cbd8c13bd0ada4bce1594ef3d81e86b17c1ff/labels.zip ; commit: https://github.com/younader/Vesuvius-First-Letters/commit/d94cbd8c13bd0ada4bce1594ef3d81e86b17c1ff
- **[S10]** Pinned GP masks: https://github.com/younader/Vesuvius-Grandprize-Winner/tree/5b7333cc99a4750697ee7f4acf327730eb88e713/all_labels
- **[S11]** GP initial commit: https://github.com/younader/Vesuvius-Grandprize-Winner/commit/5b7333cc99a4750697ee7f4acf327730eb88e713
- **[S12]** Official GP announcement, **2024-02-05**: https://scrollprize.org/grandprize
- **[S13]** PHercParis4 native/rescan metadata: https://scrollprize.org/data_browser/PHercParis4
- **[S14]** Organizer-linked archived Luke repository: https://web.archive.org/web/20241225210819/https://github.com/lukeboi/scroll-first-letters
- **[S15]** Archived organizer community-tools catalog: https://github.com/ScrollPrize/awesome-scroll-tools
- **[S16]** Supplemental native annotation directory (listing dates alone are insufficient): https://dl.ash2txt.org/community-uploads/bruniss/manual_annotations/ink/
- **[S17]** PHerc1667 catalog: https://scrollprize.org/data_browser/PHerc1667
- **[S18]** PHerc0332 catalog: https://scrollprize.org/data_browser/PHerc0332
- **[S19]** PHerc172 catalog alias: https://scrollprize.org/data_browser/PHerc0172
- **[S20]** Reader-v2 author lineage documentation: https://github.com/DomRusso2/reader-v2
- **[S21]** Current dataset catalog, heading **2026-07**: https://scrollprize.org/data_datasets
- **[S22]** Ink-label dataset README: https://scrollprize.org/data/datasets/ink-labels-README.md
- **[S23]** PHerc0211 First Letters announcement, **2026-11-15**: https://scrollprize.substack.com/p/first-letters-emerge-from-pherc-211
- **[S24]** PHerc0846B First Letters announcement, **2026-11-24**: https://scrollprize.substack.com/p/both-halves-of-pherc-846-give-up
- **[S25]** PHerc0846B reproduction repository: https://github.com/brkzak/Pherc0846B_submission
- **[S26]** Reader-v3 author documentation: https://github.com/DomRusso2/reader-v3
- **[S27]** PHerc0139 catalog: https://scrollprize.org/data_browser/PHerc0139
- **[S28]** PHerc0814 catalog: https://scrollprize.org/data_browser/PHerc0814
- **[S29]** PHerc0009B catalog: https://scrollprize.org/data_browser/PHerc0009B
- **[S30]** Diamond Light Source phase-retrieval documentation: https://diamondlightsource.github.io/httomolibgpu/reference/methods_list/phase_contrast_methods.html
- **[S31]** NIST attenuation methodology: https://physics.nist.gov/PhysRefData/XrayMassCoef/chap2.html
- **[S32]** He et al., MAE, original submission **2021-11-11**: https://arxiv.org/abs/2111.06377
- **[S33]** Bardes et al., VICReg, original submission **2021-05-11**: https://arxiv.org/abs/2105.04906
- **[S34]** Official Colab FAQ: https://research.google.com/colaboratory/faq.html
- **[S35]** Pinned GP source mapping and label-method description: https://github.com/younader/Vesuvius-Grandprize-Winner/blob/5b7333cc99a4750697ee7f4acf327730eb88e713/download.sh and https://github.com/younader/Vesuvius-Grandprize-Winner

