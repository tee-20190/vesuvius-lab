# Cross-scroll ink: three falsifiable breakthrough hypotheses

**Prepared 2026-11-30. Standard reasoning; public-scroll-only scope.**

## Recommendation

**Run H1 first: independently trained local-3D support multiplied by 384-pixel 2.5D context.** It directly tests whether the strongest supplied positive result survives random initialization and clean native supervision. Run H2 next if trustworthy neighboring-sheet annotations exist. Run H3 third: its context-shortcut diagnosis has direct experimental support, but its ability to cure adhesion false positives is less certain.

| Rank | Hypothesis | Expected value per CU, qualitatively | Proposed hard cap |
|---|---|---|---:|
| **1** | Independent volumetric support × wider spatial context | Strongest supplied evidence; baseline and fusion can be evaluated from the same training run | **28 CU** |
| **2** | Oriented sheet ownership with verified neighboring-interface negatives | Most specific new geometric explanation for wrap-adhesion errors; annotation quality is the limiting risk | **28 CU** |
| **3** | Central-evidence invariance under controlled context occupancy | Tests an observed shortcut; could restore isolated ink, but may remove useful contextual evidence | **26 CU** |

These rankings are engineering judgments, not measured probabilities of success. The caps include training, calibration, billed benchmarking, and GPU evaluation. They require a measured runtime forecast and prepared, admissible data. None of these experiments was run for this report. A missing native ground-truth set cannot be replaced by a clever loss function.

## 1. Established evidence and the scientific claim we can test

The following are **user-established observations**, accepted without reinterpretation as new measurements:

- Handcrafted `air_gap_closure + ct_dipole + roughness` failed the zero-leakage paired double-LOSO test: fitted coefficients zero; matched univariate AUCs 0.385–0.554.
- Frozen DinoVol v2 failed the supplied double-LOSO comparison: Task 2 0.6899 versus shuffled 0.8472, net −0.1574.
- GRL, V-REx, GroupDRO, Fishr, entropy-minimization TTA, clDice/loop closure, standalone scratch 64² 3D U-Nets, and further 64² v8in-only training are killed directions.
- The 64² full-3D and 384² 2.5D models have supplied error correlation **−0.0132**; their product achieves **102.36×** forward/reversed selectivity and **0/4** hard-negative false positives on the supplied unseen native-resolution test.
- Within-tile B=128 shuffling retains **0.84–0.94** excess logit, whereas global shuffling with sparse surrounding ink drops to **0.12** on the supplied **96.8%-blank** crops.
- Blind human/VLM review rejects the four described wrap-adhesion false positives and accepts the four described true-ink patches.

No identity is inferred for an unnamed experiment; the supplied results motivate hypotheses abstractly and are not reassigned to PHerc0846B or PHerc0211. No proposed experiment below repeats the killed standalone approaches. Handcrafted physical quantities may define coordinate systems or sampling strata; they are not resurrected as a standalone ink classifier. Existing `argus`/`v8in` weights are not imported into the strict native-only experiments.

### Why might the readers succeed where the network fails?

The observations establish a disagreement, not its unique cause. A reader could be exploiting stroke-scale shape, continuation of a fiber beyond a local junction, physical surface ownership, or prior knowledge of letters. A VLM also has substantial external visual/language priors. Which cues it saw depends on whether its input included raw depth views, rendered ink maps, or both; that presentation detail is not supplied. If it saw only 2D maps, its success cannot establish direct use of 3D depth ownership.

A 2.5D U-Net is not mathematically incapable of representing these distinctions. Under ordinary training, an easier association—scanner texture, high local ridge contrast, or neighboring ink occupancy—can be rewarded more consistently than the desired physical relation. The three hypotheses alter the evidence required for an ink decision rather than attempting another generic domain-invariance penalty.

Two cautions make the tests stronger:

1. **0/4 is exactly the observed result, not a population FPR estimate of zero.** Under independent representative Bernoulli sampling, the one-sided 95% upper bound is \(1-0.05^{1/4}=0.527129\). This is derived uncertainty, not a contradiction of the four judgments. Conversely, 0/60 gives 0.048703. Correlated crops of one ridge cannot justify those independent-site bounds.
2. **Near-zero pooled error correlation does not prove conditional independence.** Measure errors separately on ink, ordinary background, adhesion, and fiber junctions within each scroll. A large forward/reverse ratio may also reflect a tiny denominator. Always retain the raw numerator, denominator, recall, and false-positive counts.

## 2. Common provenance, split, and measurement contract

### 2.1 Inputs and allowed supervision

Use only the public objects named in the companion blueprint: PHerc0846B, PHerc0211, PHerc0139, PHerc0009B, PHerc0814, PHercParis4, PHerc1667, PHerc172, PHerc0332, and original 2023 Kaggle fragments. No other object enters a fold.

The admissible label seed is the original fragment IR masks and pinned historical PHercParis4 labels. The blueprint supplies exact versions and dates. PHerc0211's official First Letters detector used high-resolution transferred supervision, and PHerc0846B's output used reader-v3; their output maps are therefore excluded as strict-native training/test-label substitutes. The relevant primary sources are [R01–R04]. This does not dispute the discoveries; it prevents circular provenance claims.

For each added label, retain native CT/mesh identity, signed normal convention, a known-positive mask, a known-negative mask, and an uncertainty mask. “No visible writing” is not automatically independently verified blank. If blank status is genuinely unresolved, report artifact-rejection judgments separately from confirmed ink false positives. A VLM does not create clean ground truth merely by agreeing with a human.

**No pretrained weights, including a generic VLM, enter a detector, loss, label-generation teacher, or feature selector.** The first experiments start every tensor randomly. Any later reuse must be of a logged native-only checkpoint, and its construction cost must be reported separately rather than hidden inside an under-30-CU claim.

### 2.2 Fixed outer and inner splits

| Outer fold | Entire object withheld | What is excluded | Training candidates |
|---|---|---|---|
| A | PHerc0846B | Every CT region, label, pseudo-label, fitted acquisition transform, and SSL sample from that object | Other allowlisted native acquisitions and audited labels only |
| B | PHerc0211 | Same exclusions | Other allowlisted native acquisitions and audited labels only |

If the other target has newly admitted native annotations, it may be a source in the opposite scientific fold; this does not authorize PHerc0211 training for the final PHerc0211 submission. The final target run uses no PHerc0211 training or fitted calibration.

Choose inner source-validation and calibration blocks before training, with physical overlap removal. Keep fragments from one parent papyrus together. When enough independent source specimens exist, hold one source specimen out for inner model selection. If they do not exist, explicitly downgrade the inner validation claim; do not pretend nearby patches are independent scrolls.

Split before resampling/tiling. Remove any training crop whose full 384² context or depth support intersects a held-out physical region. Different segment IDs may map to the same CT. Use world-coordinate tube intersection and native surface identity, not filename separation. Freeze all three candidate recipes before the first target evaluation. A target whose results influence subsequent development becomes a development scroll; fresh untouched regions provide regional confirmation but do **not** restore an unseen-scroll generalization claim. Never transfer a model trained on PHerc0211 in fold A into the PHerc0211 prediction pipeline.

### 2.3 Physical grid, inputs, and initialization

Canonical tangent/normal spacing is 9.362 µm after verified native-source resampling. The exact 7.91→9.362 coordinate increment is 1.1835651074589129 source voxels per destination voxel, with antialiasing; the blueprint specifies the transform and distinguishes it from an approximate acquisition-domain bridge. Exact fragment surface-grid metadata must be resolved first.

Use **17 planes**, signed depths −8 through +8 voxels. Their sampled-center span is 149.792 µm. Local input is `[B,1,17,128,128]`; context input is `[B,1,17,384,384]`. Both return central `[B,1,64,64]` logits. The local convolutional receptive field in the compact implementation is 63² tangent pixels; the context encoder supplies the longer spatial support. This is a coupled two-scale model, not a claim that another standalone one-stroke-width detector solves the problem.

Use the same fixed robust intensity rule on every sample, GroupNorm, and physically bounded source-only augmentations. No target-dependent fitted parameters or TTA. No uncontrolled depth reversal augmentation in the baseline.

Seeds are **proposed constants**: source split/manifest ordering 27001; local initialization 27002; context initialization 27003; paired-arm augmentations 27004; bootstrap 27005. These are reproducibility choices, not published winning settings. In H2/H3 copy the exact initial state into both paired arms and precompute the common minibatch sequence.

### 2.4 Dataset-ready minimums and metrics

**Proposed minimum per outer target:** 60 independent adhesion/junction sites and 30 independently evaluated true-text blocks. For H2, include at least 30 valid target/neighbor ownership pairs. For H3, include at least 30 natural isolated-ink sites as a prespecified subset or additional stratum. These are required evaluation allocations, not claims that existing public labels supply them.

Sample sites across native deformation/texture strata before examining treatment scores. Do not assemble negatives solely from one model's largest errors. Preserve mined negatives as a separate challenge set. Use the same actual sites for all paired arms. Obtain native-only references by independent blind annotation/adjudication; mark unresolved examples unknown rather than assigning a convenient label. If the minimums or reliable references are unavailable, record **BLOCKED**, not PASS or KILL.

For masked training BCE define

\[
\mathcal B_M(s,y)=
\frac{\sum M\,\mathrm{BCEWithLogits}(s,y)}{\max(1,\sum M)}.
\]

Sample source specimen uniformly, then choose equal quotas of known ink-containing and known-background centers where available; do not label the unannotated remainder negative. Calibration uses a disjoint natural-prevalence source partition, not the balanced training sampler.

**Threshold:** choose the largest threshold attaining at least 80% known-ink pixel recall on the fixed source calibration set, independently for each score type. Freeze it for both target evaluation and rendering. The raw product and single-branch probabilities must have different thresholds. The 80% number is a proposed operating point, not an organizer metric.

**Primary hard-site event:** at least one 8-connected component of nine or more canonical pixels in `(score >= threshold) AND verified_artifact_polygon AND valid_geometry`. Count a site once. Components mostly outside the polygon do not qualify merely by touching it. Also report raw maximum score, any-positive-pixel rate, pixel FPR, and thresholds of component size 1 and 25 as prespecified sensitivity checks. Nine pixels is a reporting definition, not proof that smaller false text is harmless. Tile-to-site stitching must be identical across arms.

**True-ink sensitivity:** known-ink pixel recall, component/stroke recall, and blinded letter recovery. Readers see randomized, identically rendered outputs without model names or expected transcripts. Retain all independently established preserved character positions in the denominator; uncertain/unrecovered letters are failures. If that denominator cannot be established, report letter recovery as UNVERIFIED. Do not translate pixel recall or AUPRC into a claimed character-legibility percentage.

**Uncertainty:** report exact site counts and paired, region-cluster bootstrap intervals using 10,000 resamples, stratified by outer fold and evaluation stratum. A mechanism promotion requires the prespecified effect in both outer folds and a pooled paired 95% interval excluding no improvement for its primary effect; H3 requires this separately for each of its two co-primary effects. These are per-hypothesis screening intervals, not a family-wise significance claim across all tested hypotheses. A single pilot seed is not definitive proof of repeatability. No method is promoted by averaging away a failed target fold.

**Optimization adequacy gate:** before interpreting a mechanism KILL, both arms must achieve source-validation AUPRC at least 0.10 above that validation set's positive prevalence, and their mean source-validation BCE must change by less than 2% relative across the last two 100-update evaluation checkpoints. This is a conservative proposed diagnostic, not proof of global convergence. Failure means **UNDERFIT/INCONCLUSIVE**; no post hoc extra updates fit inside the same claimed test.

### 2.5 Budget contract shared by all experiments

Use AdamW, learning rate 3×10⁻⁴, weight decay 10⁻², AMP, gradient clipping at norm 1, microbatch 2, accumulation 4, 100 optimizer-update warmup, then cosine decay to 3×10⁻⁶. Accumulation, all model views, and data waiting count in update timing. Choose the AMP precision supported by the observed GPU and log it. No architecture/learning-rate sweep is included.

Actual GPU CU/hour is **UNVERIFIED** until observed. Google's official FAQ makes hardware availability and limits variable. [R05] Measure billed rate \(r\), warmed training/evaluation times, and forecast

\[
C=\frac r{3600}\left(\sum_iN_i t_i+t_{GPU\ setup}\right).
\]

The first 100 timed updates are part of the fixed training count, not free work. Forecast the entire remaining experiment, including inference over all 60-site/30-block sets, calibration, and checkpoint writes. For H1/H2 launch the remaining work only if the full forecast is at most 24 CU, leaving 4 CU reserve; for H3 the limit is 22+4 CU. Stop safely before the hard ceiling using actual balance deltas. If completion does not fit, mark **COMPUTE-INFEASIBLE ON THIS RUNTIME**. Do not silently cut training steps or exclude the baseline's cost.

CPU extraction, download, annotation, and reader time are additional costs and must be recorded. Preparing full scrolls while paying for an idle GPU is avoidable. The specifications are decisive **conditional on data and optimization adequacy**, not a claim that arbitrary Colab hardware can deliver a converged scientific answer in fewer than 30 units.

## 3. H1 — Independent volumetric support and mesoscopic context

### Physical/mathematical hypothesis

True ink should support both an appropriate local 3D appearance and a compatible spatial stroke pattern. A wrap ridge may resemble a stroke at mesoscopic scale while lacking the local material evidence learned from clean native ink. Conversely, isolated local texture may have an ink-like response without forming spatially coherent writing. Independently trained branches can provide complementary vetoes.

Let \(a=L_\theta(X_{128})\) and \(b=C_\phi(X_{384})\) be aligned central logits. Use disjoint parameters and independently initialized encoders:

\[
\mathcal L_1=\mathcal B_M(a,y)+\mathcal B_M(b,y),\qquad
s_1=\sigma(a)\sigma(b).
\]

The product cannot exceed either uncalibrated component probability at the same pixel. It is an evidence-support score, not a claim that probabilities are independent or a Bayesian posterior. To see why raw multiplication is not generally Bayesian fusion, under conditional independence posterior **odds**, not probabilities, obey \(O_{12}=O_1O_2/O_{prior}\). Independence is not assumed here.

There is no shared feature trunk, teacher, or product-loss gradient. Each branch receives its own BCE. This preserves the experiment's test of complementary errors rather than encouraging two architectures to become copies. Source calibration is a threshold operation in the first pilot; optional temperature fitting is deferred to a later locked experiment.

### Fixed experiment

- **Training:** 2,000 joint optimizer updates in each outer fold, meaning one local plus one context forward/backward per microbatch; 4,000 joint updates total. No SSL in this first experiment. All weights start randomly.
- **Arms from the same run:** context alone, local alone, product. Context alone is the primary baseline; local alone is a diagnostic, not a revived standalone research direction.
- **Primary prediction:** product reduces adhesion/junction site FPR at almost unchanged held-out ink/letter sensitivity.
- **Threshold control:** use separate source-selected 80%-recall thresholds; additionally publish full held-out curves. A retrospectively matched-target-recall curve is a diagnostic, never a deployed or tuned target threshold.

### Exact decision rules — proposed

**PASS:** in **each** target fold, site FPR is at least 50% lower than the context baseline, known-ink recall loss is no more than 0.03 absolute, and letter-recovery loss is no more than 0.02 absolute. Require at least ten context-baseline false-positive sites per fold for an informative relative-reduction test and the common paired confidence criterion. If fewer occur, the relative claim is underpowered; achieving 0/60 is an absolute screening success but does not prove the 50% effect.

**KILL for this implementation:** after optimization adequacy, site FPR is not lower in either fold, or either target loses more than 0.05 absolute letter recovery, or the apparent FPR gain disappears on the full precision/recall comparison and is only global attenuation of all scores. Intermediate results are **INCONCLUSIVE**. Failure to recreate complementarity in clean random-init branches falsifies its transfer under this recipe, not the supplied checkpoint experiment.

**Budget:** 28 CU hard cap, 24-CU completion forecast plus 4-CU reserve. H1 needs no separately trained baseline, making it the best first experiment per unit of compute.

## 4. H2 — Ink belongs to an oriented sheet, not merely a strong ridge

### Physical/mathematical hypothesis

The discriminative cue is **which physical interface owns a candidate response**. A contact ridge or fiber crossing can create strong intensity changes over a broad or misplaced depth range; writing is associated with a particular surface. The model should compare the same candidate neighborhood under physically traced target and neighboring-interface anchors instead of learning a fixed depth-bin convention.

For each source pair, trace both interfaces independently in native CT, extract target \(X_0\) and neighbor \(X_j\), and record a normal-coordinate channel. The coordinate records signed physical displacement relative to an established recto convention; normalize it by eight canonical voxels. A validity channel masks sampling outside trustworthy geometry. Neighbor distances come from the traced interfaces; an arbitrary ±4-voxel translation is not automatically another sheet.

The shared local encoder takes three channels: CT, signed coordinate, validity. Let its target/neighbor logits be \(a_0,a_j\); the context branch predicts \(b_0\). Let \(m_j\) identify independently supervised neighboring-interface pixels, and \(m_{pair}\) identify physically corresponding locations where both binary labels are known and different. Set \(d_y=y_0-y_j\in\{-1,+1\}\) on those locations. Both control and treatment receive identical ordinary target/neighbor BCE:

\[
\mathcal L_{base}=\mathcal B_M(a_0,y_0)+\mathcal B_M(b_0,y_0)
+\mathcal B_{m_j}(a_j,y_j).
\]

Add a relative ownership margin and coordinate-consistency term only in the treatment:

\[
\mathcal L_2=\mathcal L_{base}
+0.5\operatorname{mean}_{m_{pair}}\mathrm{softplus}(1-d_y(a_0-a_j))
+0.1\operatorname{mean}_{M}(a_0-a_0^{R})^2.
\]

The deployed score is \(s_2=\sigma(a_0)\sigma(b_0)\); it does not require a neighboring-interface annotation at inference. The paired supervision teaches the local branch the ownership distinction during training. Neighbor-aware inference would be a separate experiment with its own geometric cost.

### Reversal must be physically typed

\(a_0^R\) predicts the **same physical interface** after reversing the order of all slab samples **and the attached signed-coordinate/validity channels**. If changing the normal convention instead, transform side labels consistently. This is a coordinate reparameterization; the correct target is unchanged. Do not reverse CT while pretending all accompanying geometry is unchanged and then declare the result ground-truth blank.

A different diagnostic reverses CT while deliberately keeping the orientation metadata fixed. That is an inconsistent input, useful only as an orientation-sensitivity test with matched positive and blank controls. It is not proof of no ink. Recto/verso may both carry writing, and neighboring wraps may carry unrelated ink. Such samples receive their actual labels or no pair-ranking loss.

Randomize pair ordering and which interface is named zero, with context crop, labels, normals, and masks moving together; recompute \(d_y\) after every swap. Include real positive examples at more than one valid normal offset. This blocks the trivial rule “the first interface / center slice is ink.” The shared model sees the actual physical local evidence, not a scroll ID or a handcrafted roughness score.

### Fixed experiment and decisive controls

- Two outer folds; control \(\lambda_{rank}=\lambda_{eq}=0\) versus treatment 0.5/0.1, copied initial weights and common sample sequence.
- 1,000 updates per arm per fold; **4,000 arm updates total**. Both arms compute the same target, neighbor, and reparameterized views for timing comparability, even when a coefficient is zero.
- Evaluate ordinary adhesion, verified adjacent-wrap pairs, and same-sheet fiber junctions separately. The physical ownership claim is strongest for the adjacent-wrap stratum; do not hide a failure on junctions in a pooled average.
- Measure pair accuracy \(\Pr[a_{ink}>a_{blank}]\), target FPR, target ink recall, and where residual false-positive components lie relative to both physical interfaces.
- Compute a shuffled-ownership null sanity check by comparing fixed scores against 1,000 independently randomized ownership assignments on the held-out pairs, with no retraining or test threshold tuning. Score ties as 0.5. Its mean should be approximately 0.5; it is not, by itself, evidence against a physical or statistical shortcut.

**PASS:** at least 50% lower adjacent-wrap site FPR in each target fold, no more than 0.03 absolute known-ink recall loss, no more than 0.02 letter-recovery loss, and ownership accuracy at least 0.15 above the shuffled null mean. Consistent pair/normal reparameterization must change ownership accuracy by no more than 0.05 absolute. Use the same minimum of ten baseline error sites per relevant fold/stratum and the common confidence criterion. Report a narrower mechanism claim if junction FPs persist.

**KILL:** consistent pair/normal reparameterization reduces ownership accuracy by more than 0.10 absolute; designated-surface FPs decrease but the false-positive-site count over the union of verified-blank interfaces does not; or gains require incorrectly declaring every reversed/neighboring sample blank. After adequate training, no target FPR reduction or more than 0.05 letter-recovery loss in either fold also kills this implementation. A shuffled-null mean outside 0.45–0.55 after 1,000 assignments instead flags an **INVALID MEASUREMENT** to debug. If the negative-interface labels cannot be trusted, the experiment is **BLOCKED**, not a geometry failure.

**Budget:** 28 CU total, completion forecast ≤24 CU plus 4-CU reserve. Extra rendering and annotation are separate recorded prerequisites. All four training arms and their multiple-view costs count.

## 5. H3 — Preserve central CT evidence while removing surrounding-ink occupancy as a shortcut

### Physical/mathematical hypothesis

The supplied B=128 intervention indicates that local evidence and the surrounding distribution of ink interact. The testable explanation is that a network overuses **how much nearby ink-like activity exists**: it suppresses isolated real writing, or promotes an adhesion junction when its surroundings resemble a dense writing field. A useful reader should retain the material evidence of the same central stroke under changes to that nuisance context.

This hypothesis does not assert that all context is irrelevant. It asks whether **remote occupancy**, outside an unchanged central physical neighborhood, can be made less influential without discarding legitimate local stroke geometry. The experiment is allowed to fail if the wider context is genuinely necessary.

Use the same context network as H1. Keep the central 128² × 17 block **bit-for-bit unchanged** and predict only the central 64². This leaves a 32-pixel tangent buffer between scored pixels and the replaced annulus. Draw donor annuli from native **training-source** regions with matched fiber orientation, normal convention, broad intensity statistics, and effective blur. Choose verified blank and ink-bearing donor contexts in equal proportions, independent of the center label.

Construct \(X^{ctx}\) by replacing only the outside annulus, using the hard boundary shown in the code for both donor conditions. Do not alter the kept 128² block. Exclude invalid surface geometry. Score natural untouched evaluation blocks separately: synthetic composites are interventions, not new CT acquisitions or realistic extra ink labels.

For aligned center logits \(b=C(X)\), \(b^{ctx}=C(X^{ctx})\), use

\[
\mathcal L_3=\tfrac12\big[\mathcal B_M(b,y)+\mathcal B_M(b^{ctx},y)\big]
+0.1\operatorname{mean}_M(b-b^{ctx})^2.
\]

The main comparison holds architecture, center samples, labels, optimizer, and forward-pass count constant. The control receives two copies with original context; the treatment receives original and intervened contexts. Both use the same formula. Thus the treatment difference is the explicit context intervention, not an extra training budget or a new capacity.

### Local-evidence counterfactual

As a separate locked evaluation diagnostic, replace the central native block with an independently verified blank native block while preserving the surrounding context. Give no unchanged-ink consistency target to this sample. Its response should fall. Otherwise the model may be using context/letter priors while merely becoming invariant to the synthetic operation.

Do not use donor-choice metadata as an input. Balance seam geometry across positive and negative centers. Report strokes crossing the kept-block boundary separately; their real support may extend beyond the intervention region. Improvement on composites alone is insufficient. GroupNorm pools over spatial positions, so changed annuli can change normalization statistics even when central raw CT is identical. A positive result would therefore support robustness to context interventions; separating occupancy reasoning from normalization robustness requires a later controlled normalization ablation.

### Fixed experiment and exact decisions

- Two outer folds; copied-initialization original-context control and intervention treatment.
- 1,000 updates per arm per fold; **4,000 arm updates total**, two views per update in both arms.
- Primary natural strata: untouched isolated ink and untouched dense adhesion/junctions. Define isolation from independent annotations before scores are seen, not from the model's own blank prediction. An eligible isolated-ink site must contain at least nine connected known-ink pixels; it is detected if an above-threshold component of at least nine pixels exists inside that known-ink mask and valid geometry. Site FNR is the fraction of eligible sites undetected. Report known-ink pixel recall separately.
- Diagnostic occupancy sensitivity: for each model, standardize logits using the mean and standard deviation measured once on its frozen SOURCE calibration partition, with SD floored at 10⁻³. For the same central known-ink block, compute the absolute mean standardized-logit difference between ink-rich and blank donor annuli, then take its median across blocks. This avoids interpreting an arbitrary global logit rescaling as reduced context dependence. This diagnostic standardization does not change the deployed score or threshold.

**PASS as a joint generalization breakthrough:** in both target folds, natural isolated-ink site FNR falls by at least 25% and natural adhesion-site FPR falls by at least 25%; overall known-ink recall does not fall more than 0.03 and letter recovery does not fall more than 0.02 absolute. Occupancy sensitivity must shrink at least 50%, and central-CT replacement must lower the mean true-ink standardized logit by at least 0.5 source-calibration SD units. Require at least ten baseline error sites per relative-effect stratum/fold and the common confidence criterion for each co-primary effect. If isolated ink improves but adhesion does not, record a **partial recall benefit**, not the requested joint breakthrough.

**KILL:** gains exist only on synthetic annuli; true adhesion FPR rises more than 0.05 absolute; central-CT replacement changes mean standardized logits by less than 0.1 source-calibration SD units; or true-letter recovery drops more than 0.05 in either fold after adequate optimization. Intermediate outcomes, inadequate baseline error counts, or invalid composites are **INCONCLUSIVE**.

**Budget:** 26 CU total, completion forecast ≤22 CU plus 4-CU reserve. This is a cheaper architectural test than H2, but ranks third because the desired adhesion improvement is more speculative.

## 6. Compact PyTorch implementation cores

The following is a precise pilot, not a production GP pipeline. The common backbone plus helpers plus H1/H2/H3 respectively contains 53/60/58 nonblank code lines. Python syntax was checked; PyTorch execution and training were not performed. Physical slab extraction, manifest enforcement, blinded annotation, batching, the optimizer loop, and whole-scroll inference remain explicit infrastructure outside that small model/loss core. Claiming all of those fit into 100 lines would be misleading.

### Common backbone and masked loss

```python
import torch
from torch import nn
import torch.nn.functional as F

def center64(x):
    h, w = x.shape[-2:]
    return x[..., h//2-32:h//2+32, w//2-32:w//2+32]

def mm(v, m):
    return (v*m).sum() / m.sum().clamp_min(1)

def bce(s, y, m):
    return mm(F.binary_cross_entropy_with_logits(s, y, reduction='none'), m)

class B2(nn.Sequential):
    def __init__(self, a, b, d=1):
        super().__init__(nn.Conv2d(a,b,3,padding=d,dilation=d),
            nn.GroupNorm(8,b), nn.SiLU(), nn.Conv2d(b,b,3,padding=1),
            nn.GroupNorm(8,b), nn.SiLU())

class Context(nn.Module):
    def __init__(self, depth=17):
        super().__init__()
        c = [16,32,64,96,128]
        self.enc = nn.ModuleList([B2(depth,c[0])] +
            [B2(c[i-1],c[i]) for i in range(1,5)])
        self.mid = nn.Sequential(B2(128,128,2),B2(128,128,4))
        self.dec = nn.ModuleList([B2(c[i+1]+c[i],c[i])
                                  for i in reversed(range(4))])
        self.out = nn.Conv2d(16,1,1)
    def forward(self, x):
        x = x[:,0]  # [B,1,17,384,384] -> [B,17,384,384]
        skips = []
        for i, block in enumerate(self.enc):
            if i: x = F.avg_pool2d(x,2)
            x = block(x)
            skips.append(x)
        x = self.mid(x)
        for block, skip in zip(self.dec,reversed(skips[:-1])):
            x = F.interpolate(x,size=skip.shape[-2:],mode='bilinear',align_corners=False)
            x = block(torch.cat((x,skip),1))
        return center64(self.out(x))

class Local(nn.Module):
    def __init__(self, cin=1):
        super().__init__()
        layers = []
        for d in [1,2,4,8,16]:
            layers += [nn.Conv3d(cin,8,3,padding=(1,d,d),dilation=(1,d,d)),
                       nn.GroupNorm(4,8),nn.SiLU()]
            cin = 8
        self.net = nn.Sequential(*layers,nn.Conv3d(8,1,1))
    def forward(self, x):
        return center64(self.net(x).mean(2))
```

GroupNorm has sample-dependent spatial statistics, so the local branch's **convolutional** receptive field is 63²; its complete functional dependence also includes normalization statistics over the input slab. The experiment does not claim perfect locality or mathematical independence. Record that distinction when interpreting counterfactuals.

### H1 core

```python
def h1(local, context, xl, xc, y, m):
    a, b = local(xl), context(xc)
    loss = bce(a,y,m) + bce(b,y,m)
    score = a.sigmoid() * b.sigmoid()  # no fusion term in loss
    return loss, score, a.sigmoid(), b.sigmoid()
```

### H2 core

```python
def h2(local, context, x0, xj, xc, y0, yj, m0, mj, pair, treatment=True):
    # Local(cin=3); x0/xj channels are CT, physical signed depth, validity.
    a0, aj = local(x0), local(xj)
    ar = local(x0.flip(2))  # reverse ALL attached depth-indexed channels
    b0 = context(xc)
    base = bce(a0,y0,m0) + bce(b0,y0,m0) + bce(aj,yj,mj)
    # pair: both hard labels known, physically corresponding, and different.
    sign = y0-yj  # recompute after swapping interfaces and their labels
    rank = mm(F.softplus(1-sign*(a0-aj)), pair)
    equiv = mm((a0-ar).square(), m0)
    loss = base + float(treatment) * (.5*rank + .1*equiv)
    return loss, a0.sigmoid()*b0.sigmoid(), a0, aj
```

`pair` must be supplied after native physical correspondence and independent annotation; the implementation must not infer it from a low predicted `aj`. To equalize compute exactly, execute backward through the same zero-weighted terms in the control and measure actual timing rather than presuming equality.

### H3 core

```python
def change_context(x, donor):
    # Both [B,1,17,384,384]; source donor selection is audited outside this core.
    z = donor.clone()
    z[...,128:256,128:256] = x[...,128:256,128:256]
    return z

def h3(context, x, donor, y, m, treatment=True):
    xc = change_context(x, donor) if treatment else x.clone()
    b, bc = context(x), context(xc)
    loss = .5*(bce(b,y,m)+bce(bc,y,m)) + .1*mm((b-bc).square(),m)
    return loss, b.sigmoid()
```

This minimal code uses a hard seam outside the unchanged center. The pilot uses the same operation and donor statistics for all center-label classes; a seam detector remains a possible shortcut, which the untouched-natural-data pass gate is designed to expose. A blended seam is a later ablation, not an unlogged change to this preregistration.

## 7. What would make a successful pilot meaningful for the Grand Prize?

The three experiments answer mechanism questions. They do not prove whole-scroll legibility. A useful next checkpoint is source-trained, native-only, improves both public held-out targets, preserves faint true writing, and rejects physical hard negatives without relying on reversed-depth artifacts or an easier probability threshold.

For prize investment, move from sites to representative **columns** and full geometry. Use independent letter-by-letter reading, a defensible preserved-character denominator, and coverage of difficult regions. The blueprint's stronger proposed gate requires a per-evaluated-column point estimate of at least 0.80 and a one-sided 95% lower bound of at least 0.70. Those are marginal column intervals, not an automatic simultaneous all-column confidence guarantee. That statistical margin is an internal engineering gate, not a published prize requirement. If native reference letters or full-surface mapping cannot support that assessment, readiness is UNVERIFIED.

The supplied 102.36× selectivity motivates H1; the supplied block-shuffle experiment motivates H3; the surface-ownership explanation motivates H2. Only the preregistered tests can determine whether those explanations transfer to new clean native models. Four correctly rejected adhesion patches are a valuable starting observation, and the next job is to preserve that specificity while measuring what happens to real letters.

## Primary sources and relation to the companion report

Checked **2026-11-30**. Equations, pilot architectures, thresholds, budgets, and rankings are proposed here; they are not attributed to these sources as established scroll results.

- **[R01]** Official PHerc0211 First Letters report, **2026-11-15**, including label-transfer ancestry: https://scrollprize.substack.com/p/first-letters-emerge-from-pherc-211
- **[R02]** Official PHerc0846B First Letters report, **2026-11-24**, identifying reader-v3: https://scrollprize.substack.com/p/both-halves-of-pherc-846-give-up
- **[R03]** Reader-v2 author description of finer-scan teacher labels on native inputs: https://github.com/DomRusso2/reader-v2
- **[R04]** Reader-v3 author description of its training lineage: https://github.com/DomRusso2/reader-v3
- **[R05]** Official Colab resource/hardware-limit documentation: https://research.google.com/colaboratory/faq.html
- **[R06]** Current prize wording; the companion blueprint audits its relationship to the internal policy: https://scrollprize.org/prizes#2027-grand-prize
- **[R07]** Native target acquisition metadata: https://scrollprize.org/data_browser/PHerc0211 and https://scrollprize.org/data_browser/PHerc0846B
- **[R08]** Historical GP labels, pinned source for the random-init seed: https://github.com/younader/Vesuvius-Grandprize-Winner/tree/5b7333cc99a4750697ee7f4acf327730eb88e713/all_labels

See `NATIVE_ONLY_2027_GP_BOOTSTRAP_BLUEPRINT.md` for the complete corpus classification, verified dates and identifiers, exact physical resampling, source-only SSL proposal, area-learning-curve plan, full-pipeline budget risks, and the three-sentence organizer clarification.

