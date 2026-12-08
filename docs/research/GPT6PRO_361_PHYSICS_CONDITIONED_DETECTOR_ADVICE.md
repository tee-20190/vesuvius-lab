# GPT-6-Pro `#361` — Physics-Conditioned Detector Advice (Q1–Q6 Wrap-Adhesion & Micro-CT Signal Analysis)

> **Provenance:** Extracted read-only from ChatGPT export archive (`conversations-003.json` index `[60]`, conversation `#361` `Physics Conditioned Detector Advice`, id `6b0cfea0-df38-83e9-b5b6-72c03f8f135b`, date `2026-11-30`, model `gpt-6-pro`), `domain_packets/07b_lidar_archaeology_oct21_to_nov_and_vesuvius.md`, and `merged/unlinked_complete.md` (`[287]`).
> **Companion Claude session on the identical brief:** [`CLAUDE_3E109B84_DIPOLE_ADHESION_PHYSICS_SPEC.md`](CLAUDE_3E109B84_DIPOLE_ADHESION_PHYSICS_SPEC.md).

## Unlinked Prompt Brief `[287]` Digest

- **`[287]` `Pasted text.txt`** (2026-11-30, 13,001 B) — *Vesuvius ML & Computational Physics consultation prompt*: Details 3D phase-contrast micro-CT constraints (strict anti-pareidolia rule, 30.55M pixels across ~5 scrolls, 24+10 hard negatives, unseen `PHerc0846B` anchor) and four empirical walls (single-sided wrap-adhesion Z-dipole confounder, hard-negative calibration collapse, small-N-scrolls 3D/SSL-ViT transfer stall, and resolution/Z-jitter PSF shift), requesting solutions to Q1–Q6, an Anti-Hype Cut List, and a Top-3 Breakthrough Ladder.

## Archive Digest (`07b`, `#361`)

### [#361] 2026-11-30 — Physics Conditioned Detector Advice
- **Meta**: Model=`gpt-6-pro` | Turns=`5` (1 user, 4 assistant) | Shared=`False` | Attachments=`None`
- **Project / Domain**: Vesuvius Challenge / Physics-Conditioned Ink vs. Wrap-Adhesion ML Research
- **User Request / Input**: Requested first-principles equations, exact architectural wiring, and `<60 min` falsification tests for 6 questions (Q1–Q6), plus an Anti-Hype Cut List and Ranked Top-3 Breakthrough Ladder, given `~30.55M` ink pixels across `N_scrolls ≈ 5` (`7.91/8.64/9.36 µm`), `24` train + `10` val `2136×2136` verified HNs (`>= 6.26 mm` from leads), unseen `PHerc0846B` anchor, `0/86` blind FPR, and wrap-adhesion confounder measurements (`PHerc0826_ct17`).
- **Key Findings, Outputs, Decisions & Numbers**:
  - Logged empirical failure walls: `Local3DStem2DUNet` (`34.55M`, `0.02%` params in 2-layer `5×5×5` 3D stem) hallucinates on single-sided wrap-adhesion (`-0.226σ -> +0.207σ` dipole, `+0.315σ` air-gap closure, `-0.044σ` to `-0.079σ` roughness vs `PHerc0846B` ink `-0.059σ/+0.032σ` dipole, `+0.148σ` to `+0.251σ` roughness, `+0.008σ` closure); `r4_v3` Brier/nnPU collapsed recall (`0/4` promoted); `44M Full3DGroupNormResUNet` (`0.725` val AUC) & `260M dinovol_v2` LoRA+FiLM (`0.717` val AUC) stalled at 2k steps vs `83.4M` `ink-8um-v8in` ResNet50 (`0.353` train Dice at step 250); half-integer linear Z-interp degraded real signal `-18%` to `-26%` and spiked wrap-adhesion `+15%` to `+57%`.
  - **Q1–Q2**: Recommended a blank-only conditional roughness baseline + zero-init 32-unit residual MLP (`z = z_0 + v*b*tanh f_θ(...)`) over gradient-reversal erasure or synthetic wrap compositing; showed `8^3` patchification (`512` values) isn't inherently lossy and prescribed a 10-min `24×128×128` (768-token) ordered-Z probe on `dinovol_v2` (`≥20%` real-HN reduction gate) before building a `~11k`-weight 3-layer `3^3` local branch + frozen ViT late-fusion residual.
  - **Q3–Q4**: Selected native-grid physical bandpass filters (`8, 16, 32 µm`) + fixed scroll-level noise-referenced normalization with frozen BN stats; ruled out Tent entropy TTA, `3 px` positive erosion (erases `20–60 µm` = `2.1–7.6 px` strokes), and naive nnPU; specified soft-interior positive weighting, `r=3 px` exterior ignore band, window-balanced HN loss with top-1% tail, `L_keep` positive replay, and gradient-norm budgets `(ρ_H=0.25, ρ_U=0.05, ρ_pol=0.10, ρ_EMA=0.05)`.
  - **Q5–Q6**: Proposed CT-masked tolerance `clDice`, fourth angular harmonic `c_4` (exposes `0°/90°` fiber crossings where `c_2=0, c_4=1`) over full `E(2)` backbone, integer Z-offset consistency, source-calibrated family arithmetic pooling with `±0.5`-clipped background median adjustment, and testing disagreement `D, V_Z` as an inspection/head signal rather than a hard veto.
  - **Ranked Top-3 Breakthrough Ladder**: (1) Frozen-detector physics correction (`30–45 min`, gate `≥50%` real-adhesion area drop at `≥95%` recall), (2) Recall-protected HN fine-tuning (`45–60 min`, gate `≥30%` HN component drop, `≤2 pp` recall loss, `≥90%` pos–HN logit separation), (3) Frozen SSL probe (`10 min`, gate `≥20%` HN drop) -> tiny late fusion (`≤50 min`).

## Full `gpt-6-pro` Q1–Q6 Physics & Wrap-Adhesion Advice (`#361`)

**My highest-confidence bet is a small, physics-conditioned correction to an already successful detector, trained with explicit positive-retention constraints.** Your measurements identify information the current detector underuses: contact geometry and the sign of the roughness change. Exploit that information before spending another run on a large decoder.

Three distinctions govern the recommendations:

1. **Contact-conditioned detection is safer than unconditional contact invariance.** Contact changes the measurement process and may obscure real ink.
2. **Preserving high-frequency evidence is different from normalizing scanner differences.** An operation can improve background statistics while destroying the signal.
3. **Improving discrimination is different from lowering all scores.** Every experiment needs a positive-retention constraint and a separation metric.

No supplied observation establishes an architecture guaranteed to beat both incumbents in 2,000–5,000 steps, or a universally optimal fusion rule under unknown target calibration. Below are concrete hypotheses that deserve—or do not deserve—that budget.

## Experimental rules for all six questions

Keep your blind protocol as the promotion criterion. Use short quantitative experiments to eliminate bad ideas before blind evaluation.

- Split by **scroll and independent 3D neighborhood**, never randomly by pixel. Where possible, compare positive and negative examples within the same acquisition domain.
- Track trusted-positive recall, worst-scroll HN predicted ink area, HN connected-component burden, and observed-label AUPRC. AUPRC remains a proxy because missing real ink is labeled negative.
- Your observed blind FPR is correctly **0/86**. Under independent Bernoulli panels, its one-sided 95% upper bound is \(1-0.05^{1/86}\approx3.42\%\). Correlated panels weaken that inference. Cheap experiments should reduce nonzero model-score or predicted-area artifacts; they cannot “halve” an already zero observed blind FPR.
- PHerc0846B remains unseen by gradient training, but repeated promotion decisions and feature design informed by it make it a **development anchor**. Use newly sealed panels for the final generalization claim.

All numerical kill thresholds below are **proposed engineering gates**, not predicted effects or significance bounds. Sub-hour timings assume a fixed small corpus and bounded feature extraction—not processing every full-size window.

---

# Q1. Distinguishing ink crackle from single-sided wrap contact

## A. Best first approach: condition on contact and measure excess roughness

Write the observation process as

\[
X=\mathcal F_d\!\left(G(Y,C,U)\right)+\epsilon ,
\]

where \(Y\) is ink, \(C\) contact, \(U\) material geometry, and \(d\) acquisition conditions. Contact can modify both geometry and ink visibility.

For known conditional distributions, the relevant likelihood-ratio statistic is

\[
\Lambda(X,C,d)
=
\log\frac{p(X\mid Y=1,C,d)}
              {p(X\mid Y=0,C,d)}.
\]

This asks whether the observed microstructure exceeds what contact alone explains. It avoids relying on an accidental training association between contact and “no ink.”

### Exact features and wiring

Compute descriptors in physical units, retaining raw CT:

| Descriptor | Concrete measurement | Intended distinction |
|---|---|---|
| Gap/contact \(C\) | Distance \(g\) from the target face to the next coherent papyrus boundary; optionally \(C=e^{-g/\ell_g}\) | Adjacent-wrap proximity |
| Near-face dipole \(D\) | \(\sum_{k>0}w_k[X(s+k)-X(s-k)]\) | Signed surface perturbation |
| Outer response \(O\) | Outer-band signed moments plus \(\sum_{|z-s|>a}w_z(\partial_zX)^2\) | Strong adjacent-interface response |
| Roughness \(R_\ell\) | \(\{G_\ell*[(h-G_\ell*h)^2]\}^{1/2}\), from estimated surface height \(h\) | Crackle versus smoothing |
| Validity \(v\) | Confidence in surface identification, gap estimate, and available Z coverage | Prevent unreliable geometry estimates becoming evidence |

Use several nearby physical bandwidths, not a single threshold derived from the reported \(\sigma\) differences. Those mean differences do not establish pixelwise separability.

Fit a small **blank-only conditional roughness model**:

\[
\widehat m_0(C,D,O,d)
\approx E[R\mid Y=0,C,D,O,d],
\qquad
r_R=R-\widehat m_0(C,D,O,d).
\]

Then correct the frozen incumbent logit \(z_0\):

\[
z=z_0+v\,b\,\tanh f_\theta(z_0,r_R,R,C,D,O).
\]

Use a two-layer pointwise MLP, e.g. 32 hidden units, with a zero-initialized final projection. Start with \(b=1\) logit as a conservative, tunable correction bound. Include interactions such as \(C R\) and \(O R\).

**Why this addresses your failure:** contact with smoothing and contact with surviving excess roughness can receive different decisions. A hard “contact means negative” gate cannot make that distinction. Explicit features encode known measurement operations; they do not require a large network to discover them from five environments.

**Falsification, 30–45 minutes:** fit the correction on cached logits/descriptors, holding out entire scrolls. Require at least **50% lower real-adhesion predicted ink area at \(\ge95\%\) of baseline positive recall**, with no systematic AUPRC deterioration. Kill it if separation disappears when positive and negative provenance is matched. Without verified ink-plus-contact examples, do not claim recall preservation in that stratum.

## B. Auxiliary prediction is useful; adversarial erasure is risky

A useful auxiliary branch is

\[
\widehat C=a_\psi(E_{\rm outer}(X)),
\qquad
L_C=\operatorname{Huber}(\widehat C,C),
\]

with a narrow outer-Z branch and measured physical targets. Feed \(\operatorname{sg}(\widehat C)\), its uncertainty, and local roughness features into the ink head. Initially keep its gradients out of the successful backbone.

**A contact head alone does not remove the shortcut.** It can make contact easier for the ink head to exploit. Its value must appear as incremental ink-versus-adhesion discrimination.

Global gradient reversal instead tries to erase contact information. Consider

\[
Z=\alpha Y+\beta C+\epsilon.
\]

Projecting out a contact subspace \(B\) leaves ink signal

\[
\|P_\perp\alpha\|^2
=
\|\alpha\|^2-\|\operatorname{Proj}_B\alpha\|^2.
\]

If ink and contact both perturb the same phase-edge directions, genuine ink evidence is removed. Marginal invariance alone does not guarantee transfer under conditional shift; this limitation has formal counterexamples.

**Falsification:** in 10–20 minutes, remove contact-predictive directions from cached features and rerun the ink probe. Reject removal if held-scroll positive discrimination worsens. For the auxiliary head, run a 30-minute on/off ablation: better contact prediction without better real-HN rejection is failure of its proposed ink benefit.

## C. Does synthetic contact plus an auxiliary head mathematically break the shortcut?

**No.** It needs both a valid intervention and a constraint tying predictions across that intervention.

Construct a factorial design containing both ink states and both contact states:

\[
(Y,C)\in\{0,1\}\times\{0,1\},
\]

with contact independently assigned within acquisition strata. Add paired consistency only where ink evidence remains observable:

\[
L_{\rm pair}
=
E\!\left[
v_{ab}\,
\big(z(T_aX)-z(T_bX)\big)^2
\right].
\]

Zero pair loss enforces invariance along the sampled transformation graph. It says nothing about real contact outside that graph. The auxiliary contact loss provides no such guarantee.

The physical difficulty is substantial. Propagation-based imaging obeys, schematically,

\[
I_d=\left|\mathcal P_d e^{i\phi-\mu}\right|^2.
\]

Adding reconstructed CT intensities generally does not equal adding physical objects before propagation and reconstruction. Linear superposition needs an appropriate weak-object approximation and compatible operators.

Specific hazards:

- A second wrap at 2–6 voxels may create proximity without actual contact or compression.
- Compositing may reproduce the dipole while failing to reproduce the measured roughness decrease.
- Donor PSF, seams, padding, or interpolation become synthetic-contact identifiers.
- Synthetic negatives alone strengthen “contact implies blank.”
- Preserving positive labels after physically obscuring the ink trains prediction without observable evidence.

**Falsification, under 60 minutes:** first require synthetic contacts to reproduce the **joint** real-contact changes in gap, outer response, and roughness. Then train only the small correction head on synthetic pairs and test exclusively on real withheld scars. Reject if the joint physics is wrong or real-scar improvement is absent. Synthetic classification accuracy is irrelevant.

---

# Q2. Extracting value from the frozen 260M ViT

## Patch size 8 is a plausible bottleneck, not proof of information loss

An \(8^3\) scalar patch contains 512 values:

\[
t=W\,\mathrm{vec}(X_{8\times8\times8}).
\]

If the embedding width is at least 512 and \(W\) has full column rank, patch embedding can be injective. Patchification itself need not destroy 1–3-voxel structure; the original ViT formulation uses learned patch embeddings rather than obligatory averaging.

More plausible failure locations are:

- SSL objectives make micro-crackle irrelevant to the representation.
- Later token mixing suppresses it.
- Averaging the approximately three Z tokens removes face ordering.
- Producing one scalar per XY token and interpolating cannot recover within-patch localization.
- A random large decoder, LoRA, and gates must learn together from five domains.

Also, train Dice \(0.353\) and validation AUC \(0.717/0.725\) cannot establish comparative generalization. Two thousand steps alone do not diagnose underfitting versus overfitting.

## A. Run the incremental-information probe first

### A credible ten-minute protocol

Use \(24\times128\times128\) native crops where supported:

\[
N_{\rm tokens}=3\times16\times16=768.
\]

A \(384^2\) crop has 6,912 tokens, making full attention much more expensive.

1. Allocate five minutes to bounded extraction from geographically separated positive and verified-HN crops across available scrolls. Cache early, middle, and late layers.
2. Preserve the **ordered Z-token vectors**.
3. Fit ridge logistic regression and a 64-hidden-unit MLP, comparing
   \[
   [z_0,\phi_{\rm physics}]
   \quad\text{against}\quad
   [z_0,\phi_{\rm physics},T_{\rm early},T_{\rm mid},T_{\rm late}].
   \]
4. Separately fit a linear token-to-\(8\times8\) output head. A scalar-token probe cannot test recoverability of within-patch detail.
5. Evaluate by held-out scroll, using trusted positives and verified HNs. Do not label all remaining background negative.

Ten minutes is credible for cached features or bounded extraction, not guaranteed for arbitrary I/O and encoder implementations. If positives and HNs never coexist within acquisition domains, the probe cannot fully distinguish ink recognition from provenance recognition.

**Kill gate:** require at least **20% real-HN reduction at matched positive recall in most evaluable folds**, or a clear complementary localization gain. No incremental information means no expensive fusion run. Failure kills this cheap transfer route, not every possible nonlinear use of the foundation model.

## B. Exact small architecture if the probe passes

### Local stream

Input:

\[
[X,\;X-G_\sigma*X,\;\partial_zX].
\]

Use three stride-one \(3^3\) convolutions with channels \(8,16,16\), no spatial pooling. This convolutional block has roughly 11,000 weights.

Collapse depth with three ordered physical-depth basis functions:

\[
L_j(x)=\sum_z b_j(z\Delta z-\widehat s(x))F(x,z).
\]

The bases separately cover the target-face neighborhood and neighboring depth bands. Avoid max pooling across all Z.

### Context stream

Freeze the ViT. Project early/middle/late tokens to 16 channels per layer, retain Z order, concatenate, and compress to 16 context channels. Interpolate **context features** to the output grid.

### Fusion

For the first experiment, retain the successful detector:

\[
z=z_0+
r_\theta
\left[
L,\;
L\odot\sigma(W_cC),\;
\phi_{\rm physics}
\right].
\]

Zero-initialize the final residual projection. Freeze both large backbones initially. The trainable addition can stay below a few hundred thousand parameters, depending on embedding width.

The coarse stream modulates local evidence; the full-resolution branch supplies localization. There is no 44M random decoder.

**Falsification, 45–60 minutes:** compare local-only against local-plus-context residuals with equal training budgets. Add a within-scroll spatially shuffled-context control. If shuffled context works equally well, the ViT is providing global acquisition information rather than local contact information—a potentially useful but different result. Reject the context stream if it fails the probe’s positive-retention/HN gate.

A hybrid retaining the ResNet or UNet is an extension of that family, **not an independent third family**. A standalone local-plus-ViT detector can follow after the complementary information is established; its superiority within 5,000 steps cannot be guaranteed.

## C. Distillation comes after demonstrated task value

Prefer late fusion first. If it works, distill only the useful coarse descriptors or residual:

\[
L_{\rm KD}
=
\left\|
P_sF_{\rm CNN}
-
\operatorname{sg}(P_tT_{\rm ViT})
\right\|^2,
\]

at the teacher’s spatial resolution, with the teacher projection fixed.

Distilling every teacher channel can force a high-resolution CNN to imitate features that ignore micro-crackle.

**Falsification, 30–45 minutes:** train a shallow student adapter against the useful teacher target. If feature-matching improves but held-scroll ink/HN discrimination does not, stop. Distillation success is measured by the detection task, not reconstruction of teacher embeddings.

---

# Q3. Cross-scroll domain shift with five labeled environments

**My two first bets are native-grid physical-scale features and noise-referenced normalization with a preserved raw route.** They directly address observed failures. Neither can be asserted to improve all 17 unseen scrolls before testing.

## Intervention 1: keep native samples; make the added filters physical

Half-voxel linear interpolation applies

\[
X'[n]=\tfrac12X[n]+\tfrac12X[n+1],
\qquad
|H_{\rm linear}(\omega)|=|\cos(\omega/2)|.
\]

It removes the Nyquist component. Your measured signal loss is consistent with this operator.

Resampling everything to 9.36 µm discards available fine detail; upsampling to 7.91 µm cannot restore missing detail. Cubic interpolation may preserve more bandwidth but can overshoot.

Keep the incumbent’s native input route and add

\[
L_{\sigma,d}=G_{\sigma/h_d}*X_d,
\qquad
B_{\sigma,d}=X_d-L_{\sigma,d},
\]

for a small set of physical scales—for example initial Gaussian widths of 8, 16, and 32 µm, explicitly subject to ablation. Supply voxel spacing and signed physical Z offsets to the small adapter. If unwrapping distorts XY distances, physical filters should use the local surface metric.

**Why it can improve ranking:** the classifier sees comparable physical-scale descriptors without losing native high-frequency evidence.

**Falsification, 30–45 minutes:** compare equal-capacity raw-only and raw-plus-physical-band adapters. Require **≥20% lower worst-scroll HN exceedance, ≤2 percentage-point positive-recall loss, and no systematic observed-AUPRC decline**. Reject a representation that merely lowers both classes.

## Intervention 2: normalize against fixed noise references, not each candidate tile

Instance normalization approximately satisfies

\[
\operatorname{IN}(aX+b)=\operatorname{IN}(X),
\]

so it removes absolute gain information. Its tile-dependent denominator can also amplify low-variance blank texture.

Instead, estimate bandwise background/noise statistics from a prespecified sample of each scroll:

\[
\widetilde B_{\sigma,d}
=
\frac{B_{\sigma,d}-m_{\sigma,d}}
{\max(\widehat\sigma_{{\rm noise},\sigma,d},\sigma_{\min})}.
\]

Use the same denominator across candidate tiles in that scroll. Preserve raw and profile channels alongside normalized bands. Distinguish detector/background noise from structural variation on blank papyrus; they are not interchangeable.

Freeze pretrained BN running moments. Do not replace the pretrained normalization pathway wholesale; start with the normalized residual branch.

**Why it can improve ranking:** it changes which physical variations the network treats as meaningful, while retaining absolute descriptors. A scalar post-hoc logit shift, by contrast, cannot improve a single model’s within-scroll AUPRC.

**Falsification, 30–45 minutes:** compare fixed source normalization, tile IN, and noise-referenced normalization on the same small adapter. Reject if lower blank tails come with \(>2\) percentage-point recall loss or reduced ink-versus-adhesion separation.

### Where the other options stand

| Option | Mechanism | Assessment here |
|---|---|---|
| V-REx | \(\bar R+\lambda\operatorname{Var}_dR_d\) | Can equalize annotation incompleteness or visibility difficulty instead of removing scanner dependence. |
| GroupDRO | \(\min_\theta\max_q\sum_dq_dR_d\) | Protects against reweighting observed groups; does not identify an unseen imaging mechanism outside their support. |
| Fishr | Match domain gradient variances | Those gradients include PU-label bias and prevalence differences; correlated pixels do not create additional environments. |
| Spectral randomization | Perturb the effective transfer function | Worth testing only with physically supported perturbations. Arbitrary Fourier swaps are not propagation-distance simulation. |
| Entropy TTA | Minimize prediction entropy | Has an immediate all-background failure route. |

V-REx and Fishr implement the mechanisms above, but their objectives do not establish the needed assumptions for this campaign. They are **unproven here, not mathematically doomed**.

For entropy adaptation,

\[
\frac{\partial H(\sigma(z))}{\partial z}
=-z\,p(1-p).
\]

Negative logits push a shared bias further negative under gradient descent. With overwhelmingly blank data, the unlabeled objective can improve while faint-positive recall disappears. Entropy minimization is the defining adaptation objective of Tent.

**Permissible TTA:** lock a label-free input-statistics procedure before examining target results; sample independently of model scores; freeze the detector afterward. Report this as transductive normalization. A 99% blank mixture can support robust central statistics, but it does not identify the extreme negative-score tail or target ink prevalence.

**Spectral augmentation kill test:** before training, verify that candidate perturbations preserve known positive microstructure and reproduce measured scanner-response changes. Estimating PSF solely from blank power spectra is confounded by papyrus texture. If actual transfer-function support is unavailable, postpone this intervention.

---

# Q4. PU labels, verified HNs, and polarity without collapse

## First: calibrated PU risk is not identified by these annotations

Let \(S\) denote a human positive annotation and \(Y\) true ink:

\[
P(S=1\mid X)=e(X)P(Y=1\mid X),
\]

where \(e(X)\) is the probability that existing ink gets annotated. Readability-dependent annotation makes \(e(X)\) nonconstant. Many true-ink posteriors and annotation propensities produce the same observed labels.

Standard nnPU uses

\[
R_{\rm nnPU}
=
\pi E_P\ell(z,1)
+
\max\!\left\{
0,\,
E_U\ell(z,0)-\pi E_P\ell(z,0)
\right\},
\]

requiring representative positive-class samples and a suitable class prior. Those assumptions do not follow from thick, selectively traced strokes.

Brier is not inherently defective. A relevant collapse mechanism is

\[
\partial_z(p-y)^2=2(p-y)p(1-p),
\]

which vanishes for an incorrectly suppressed positive as \(p\to0\). Positive BCE instead has derivative \(p-1\to-1\), providing a stronger recovery gradient.

## Exact initial loss recipe

Let \(M\) be the positive mask, \(r=3\) pixels initially, and

\[
U=\Omega\setminus\operatorname{dilate}(M,r).
\]

The exterior band receives no negative supervision.

Do **not** simply erode positives by three pixels. Your 20–60 µm widths span approximately **2.1–7.6 native pixels**; erosion can erase entire strokes.

Use soft interior weights:

\[
w_i=\min(1,d_{\rm inside}(i,M)/r),
\qquad
L_P=
\frac{\sum_{i\in M}w_i\,\operatorname{softplus}(-z_i)}
{\sum_{i\in M}w_i}.
\]

For strict HNs, average by independent window:

\[
L_H=
E_{w\in H}\left[
\operatorname{mean}_{i\in w}\operatorname{softplus}(z_i)
+
0.25\,
\operatorname{mean}_{i\in {\rm top}\,1\%(w)}
\operatorname{softplus}(z_i)
\right].
\]

The modest tail term targets remaining artifacts; HN labels stay exactly zero.

For ordinary unlabeled pixels, initially use only weak teacher-selected negative supervision:

\[
L_U=
E_{i\in U:\,\bar p_i<\tau_{\rm low}}
\operatorname{softplus}(z_i).
\]

Choose \(\tau_{\rm low}\) on development data. Teacher confidence is not proof of blankness, so keep this term weak. Aggressive negative focal mining on \(U\) concentrates punishment on potential missed ink.

Preserve incumbent positive logits on **training replay positives**:

\[
L_{\rm keep}
=
E_P[\max(0,z_0-z-\delta)]^2.
\]

An optional separation term is

\[
L_{\rm rank}
=
E_{P,H}\operatorname{softplus}(m-z_P+z_H).
\]

A global bias shift cancels from \(L_{\rm rank}\), so it rewards separation rather than universal suppression.

### EMA targets

An EMA can stabilize unlabeled predictions:

\[
L_{\rm EMA}
=
E_U a_i\,
{\rm KL}\!\left(
{\rm Bern}(\operatorname{sg}\bar p_i)
\,\|\,{\rm Bern}(p_i)
\right).
\]

Set its mask to zero on verified HNs. Never let pseudo-labels override their strict negative status. I would omit positive pseudo-label promotion in the first experiment: an EMA can preserve adhesion hallucinations as easily as true ink.

### Polarity semantics

Reversing the array does not erase physical ink. A reverse target of zero is valid for a **designated-face detector** only when the opposite-face control is established.

On those examples use

\[
L_{\rm pol}
=
E_P[\max(0,m_{\rm pol}-(z_f-z_r))].
\]

This can reject wrong-face responses. Your observations already establish that it cannot reject all adhesion.

## Exact gradient budgeting

Define the protected anchor

\[
L_A=L_P+\lambda_{\rm keep}L_{\rm keep},
\qquad g_A=\nabla L_A.
\]

For other terms \(j\), set

\[
\lambda_j
=
\operatorname{sg}\left[
\min\left(
\lambda_j^{\max},
\rho_j\frac{\|g_A\|}{\|g_j\|+\epsilon}
\right)
\right].
\]

A conservative starting budget is

\[
(\rho_H,\rho_U,\rho_{\rm pol},\rho_{\rm EMA})
=(0.25,0.05,0.10,0.05).
\]

Any additional rank/auxiliary term must share this budget, not bypass it. Then

\[
g_A^\top
\left(g_A+\sum_j\lambda_jg_j\right)
\ge
\left(1-\sum_j\rho_j\right)\|g_A\|^2.
\]

Thus a sufficiently small ordinary gradient step decreases the anchor loss to first order even under opposing nuisance gradients.

This is **local optimization protection**, not a generalization guarantee. For Adam, check the actual proposed update, including preconditioning/momentum, or perform the calculation in the corresponding update geometry. Current-gradient norms provide the stated bound; EMA norms alone do not.

## Normalization while mixing positives and HNs

For positive fraction \(\alpha\), BN’s mixture variance contains

\[
\sigma_{\rm batch}^2
=
\alpha\sigma_P^2+(1-\alpha)\sigma_H^2
+\alpha(1-\alpha)(\mu_P-\mu_H)^2.
\]

Changing HN frequency therefore changes normalization even without learning a discriminator.

Freeze BN running statistics in every training pass. Separate positive/HN microbatches with gradient accumulation simplify balanced losses. IN/GN avoid cross-sample statistics but can still remove physical amplitudes; preserve raw-feature bypasses.

**Falsification, 45–60 minutes:** start two head/adapter fine-tunes from the same checkpoint, with identical samples and normalization. Compare the incumbent loss with the protected recipe. Require **≥30% lower HN component burden, ≤2 percentage-point recall loss, and no >10% contraction in positive-versus-HN logit separation**. If improvement consists of lowering everything, reject it. Add EMA only in a later equal-budget ablation.

---

# Q5. Improving stroke geometry without inventing strokes

**Script blindness does not imply zero hallucination risk.** A generic connectivity prior can bridge an unsupported gap. Geometry should refine CT-supported regions, not supply missing evidence.

## A. clDice: useful for connectivity, insufficient for width or label uncertainty

Standard clDice uses skeletonization \(S\):

\[
T_P=\frac{\langle S(p),y\rangle}{\|S(p)\|_1+\epsilon},
\qquad
T_S=\frac{\langle S(y),p\rangle}{\|S(y)\|_1+\epsilon},
\]

\[
L_{\rm clDice}=1-\frac{2T_PT_S}{T_P+T_S+\epsilon}.
\]

It already skeletonizes labels; pre-skeletonizing them is not required. Its topology results concern suitable tubular segmentations, not uncertain traced centerlines.

A thick prediction can obtain good clDice while retaining an incorrect width. On incomplete PU masks, its precision term can also penalize newly detected real ink.

Use tolerance-aware centerline overlap only in short, trusted stroke neighborhoods:

\[
T_P^{r}
=
\frac{\langle S(p),D_r(y)\rangle}{\|S(p)\|_1+\epsilon},
\qquad
T_S^{r}
=
\frac{\langle S(y),D_r(p)\rangle}{\|S(y)\|_1+\epsilon}.
\]

Mask unknown annotation regions. Do not connect separate traced components or impose a target number of loops. Boundary-distance supervision should likewise allow the measured uncertainty interval, rather than force agreement with a thick trace.

For stronger control, restrict geometry corrections architecturally:

\[
z_{\rm new}(x)
=
z_{\rm base}(x)+m_{\rm CT}(x)b\tanh r_\theta(x),
\]

where \(m_{\rm CT}\) is a fixed, independently evaluated local-CT support mask. This guarantees no correction where the mask is zero; it does not guarantee the mask or base detector is correct.

**Falsification, 30–45 minutes:** frozen-encoder head ablation on short confirmed fragments. Require **≥20% fewer within-stroke breaks, ≥95% retained positive recall, and no new HN components**. Count unsupported bridges explicitly. If local CT support cannot be established, postpone topology regularization.

## B. A fourth angular harmonic is a cheaper first test than an E(2) backbone

A second-order structure tensor can mistake equal orthogonal fibers for isotropic texture.

From directional micro-scale energy \(E_\theta\), compute

\[
c_k=
\frac{\left|\sum_\theta E_\theta e^{ik\theta}\right|}
{\sum_\theta E_\theta+\epsilon},
\qquad k=2,4.
\]

For equal \(0^\circ/90^\circ\) fibers,

\[
c_2=0,\qquad c_4=1.
\]

For ideal isotropic energy, both approach zero. Thus \(c_4\) exposes an orthogonal fiber crossing that a second-order tensor can miss.

Use 8–16 fixed steerable derivative filters on near-face high-pass CT; concatenate total energy, \(c_2,c_4\), and contact/roughness descriptors into the small physics head. Keep micro-crackle and larger stroke scales separate: real stroke edges are themselves anisotropic.

E(2) equivariance shares filters across rotations/reflections; it does not make fibers cease being predictive. Its mathematical symmetry constraints are useful but do not identify ink.

**Falsification, 10–30 minutes:** compare probes with and without \(c_4\) on matched real ink, isolated fibers, fiber crossings, and adhesion. Reject if held-scroll fiber-crossing false positives do not decrease at matched recall. No new backbone is needed to test this hypothesis.

## C. Z-offset consistency must preserve the same physical face

Use direct integer offsets from a larger acquired slab, with every crop containing the target face. Do not generate shifted samples through padding or half-integer linear interpolation.

\[
L_Z=
\sum_{k=-2}^{2}
E_x\,w_x
\left[p_\theta(X_k,x)-\operatorname{sg}p_\theta(X_0,x)\right]^2.
\]

Use trusted regions and signed physical coordinates. Exclude shifts that switch sheets or remove relevant evidence. Keep supervised terms: a constant map also minimizes consistency.

**Falsification, 30–45 minutes:** require **≥25% lower shift variance on confirmed ink, ≥95% retained recall, and no higher HN tail score**. Reject if variance falls through score flattening. Stable adhesion can pass this test; consistency addresses extraction error, not ink identity.

---

# Q6. Fusion and disagreement under unknown calibration

## A. Start with arithmetic pooling by family

Average checkpoints within each family first. Then use source-held-scroll monotone calibrators

\[
q_m=\sigma(a_mz_m+b_m),\qquad a_m>0,
\]

and

\[
s=\sum_mw_mq_m,
\qquad w_m\ge0,\quad\sum_mw_m=1.
\]

Start with equal family weights. Fit only a few weights if held-scroll evidence supports doing so. Simple post-hoc calibration has established usefulness, but source calibration does not establish target calibration.

With PU annotations and unknown target prevalence, call \(s\) a **detection score**, not a calibrated target probability.

Arithmetic pooling lets a strong family retain evidence when another has a pinhole. Geometric probability means and logit pooling can let one confidently low family suppress that evidence.

The Bayesian independent-evidence formula would be

\[
\operatorname{logit}P(Y=1\mid X_1,\dots,X_M)
=
\sum_m\operatorname{logit}p_m
-(M-1)\operatorname{logit}\pi.
\]

It requires appropriate calibration, a common prior, and conditionally independent evidence. Different architectures sharing CT, labels, and confounders do not provide those assumptions.

## B. Background calibration can adjust a null distribution, not identify ink probability

An optional bounded location correction is

\[
\delta_{m,d}
=
\operatorname{clip}
\left[
\operatorname{med}_{B_d}u_m
-\operatorname{med}_{B_{\rm ref}}u_m,
-0.5,0.5
\right],
\qquad
q_{m,d}=\sigma(u_m-\delta_{m,d}),
\]

where \(u_m=a_mz_m+b_m\). The 0.5-logit bound is a proposed conservative limit.

Select background independently of scores and match contact/fiber strata. Otherwise a median shift may reflect actual material differences.

Rank/CDF transforms can compare negative-tail extremeness but cannot recover ink probability. With 1% contamination, the extreme 0.1% tail is not identifiable as blank. Ranking also assigns “top” locations to an entirely blank scroll.

**Falsification, 10–30 minutes using cached maps:** compare raw arithmetic pooling, source-calibrated pooling, and bounded background adjustment. Reject added complexity unless it reduces worst-scroll HN burden by **≥30% without >2 percentage-point positive-recall loss**. Freeze the winner before blind promotion.

## C. Disagreement measures sensitivity, not adhesion

Define

\[
D(x)=\sum_mw_m[q_m(x)-s(x)]^2,
\]

and

\[
V_Z(x)=\operatorname{Var}_k p(X_k,x)
\approx
\operatorname{Var}(k)
\left(\frac{\partial p}{\partial k}\right)^2.
\]

Neither identifies the physical cause:

- All families can confidently agree on adhesion.
- Only one family may recognize faint genuine ink.
- Saturated adhesion predictions can have low Z variance.

Use these quantities first for inspection priority. If constructing an adhesion-rejection head, test

\[
r_{\rm adhesion}
=
\sigma(\beta_0+\beta_CC+\beta_RR+\beta_OO
+\beta_DD+\beta_VV_Z).
\]

**Falsification, 10–20 minutes:** compare this head against the same model without \(D,V_Z\), controlling for mean score and physical descriptors. If disagreement has no incremental held-scroll value, discard it as a rejection signal. An unconditional agreement intersection would repeat the recall failure of geometric pooling.

---

# Ruthless Anti-Hype Cut List

| Cut for now | Precise reason |
|---|---|
| **Another large scratch 3D decoder, especially with simultaneous LoRA/FiLM training** | You have not isolated representation quality from decoder optimization. Millions of pixels do not supply additional scanner environments. Probe and small-adapter evidence should precede this expense. |
| **Global adversarial removal of contact or scroll information** | Contact and ink can occupy overlapping feature directions; erasure can remove the phase-edge evidence needed for faint positives. Conditional modeling is better supported by your physics. |
| **Blind nnPU-prior tuning, aggressive HN weighting, or entropy TTA** | Readability-dependent annotation breaks simple PU identification; selected HNs do not represent the full negative population; entropy can improve through all-background predictions. |
| **Arbitrary Fourier swaps, universal isotropic resampling, or reconstructed-volume CutMix presented as physical simulation** | These can change or fabricate the very high-frequency evidence under study. Optical transfer, sampling, and mechanical contact are distinct interventions. |
| **Global loop repair, width forcing, or disagreement-based vetoes** | Script-blind geometry can still manufacture unsupported connections. Agreement can preserve shared adhesion errors and erase real ink visible to one family. |

---

# Ranked Top-3 Breakthrough Ladder

The ranking is my estimate of **expected blind-legibility benefit per GPU-hour**, conditional on passing the stated gates.

| Rank | Exact first experiment | Pass / kill threshold | Hypothesis tested |
|---|---|---|---|
| **1. Frozen-detector physics correction** | Cache incumbent logits plus gap, near/outer dipole, roughness, and validity. Fit a 32-unit residual MLP with zero-initialized output; hold out whole scrolls and independent scars. **30–45 min.** | Continue only with **≥50% lower real-adhesion predicted area at ≥95% retained positive recall**, without systematic AUPRC decline. Kill if provenance matching removes the gain. | The existing detector lacks a simple, transferable conditional discriminator between contact-induced structure and excess ink micro-roughness. |
| **2. Recall-protected HN fine-tuning** | Same pretrained checkpoint and normalization in both arms. Compare incumbent loss against soft interior positives, exterior ignore band, strict window-balanced HNs, positive-logit replay, and gradient budgets. Train only the head/adapters initially. **45–60 min.** | Continue only with **≥30% lower HN component burden, ≤2 pp recall loss, and ≥90% retention of positive–HN logit separation**. | The collapse is substantially caused by conflicting supervision and optimization pressure, rather than unavoidable physical ambiguity. |
| **3. Frozen SSL incremental probe → tiny late fusion** | Ten-minute bounded feature probe using ordered multi-layer Z tokens. Only after passing, compare local-only and local-plus-ViT residuals with shuffled-context control. **10 min, then ≤50 min.** | Probe must yield **≥20% real-HN reduction at matched recall in most evaluable folds**; fusion must preserve that advantage. Kill if the added features supply no information beyond incumbent logits and physical descriptors. | Multi-scroll SSL encodes useful contact/acquisition information that can complement native-resolution crackle evidence without a large random decoder. |

**Run experiment 1 first.** It gives the cleanest answer to the campaign’s central question: whether the measured physical distinction is sufficiently local, reliable, and transferable to change decisions on unseen scrolls. A pass would justify investing in richer 3D conditioning. A failure would redirect effort toward measurement uncertainty and cross-scroll replication before another architecture run.

---

## Appendix: Consultation Prompt (`[287]`, `2026-11-30`)

You are acting as a first-principles ML & Computational Physics Research Advisor for a Herculaneum scroll ink-detection campaign (Vesuvius Challenge). You have no repo access; reason purely from the exact empirical observations, physical measurements, and failure modes below.

================================================================
1. PROBLEM PHYSICS & NON-NEGOTIABLE SCIENTIFIC CONSTRAINTS
================================================================
- Input: 3D synchrotron phase-contrast X-ray micro-CT subvolumes sampled along unwrapped 3D papyrus sheets (21–24 Z-slices centered on the sheet normal, ~160–220 µm total Z-span; native voxel sizes vary across scrolls: 7.91 µm, 8.64 µm, 9.36 µm).
- Signal: Ancient carbon ink on carbonized papyrus has ~0 bulk X-ray attenuation contrast. Real ink shows up as subtle phase-contrast micro-topography / surface crackle / slight thickness & drying-ridge modulation strictly on ONE face of the papyrus sheet (recto vs verso).
- Evaluation Truth: Our gold standard is calibrated two-family blind visual evaluation (2 independent model families scoring unmarked panels 0–3, anchored by unseen prize-winning PHerc0846B positives = 4/4 score 3, and matched reversed-Z + blank negative controls). Our current cumulative blind negative FPR is 0 / 86 (0.00%).
- STRICT ANTI-PAREIDOLIA RULE: We MUST NEVER use Greek-letter templates, OCR language priors, diffusion/generative inpainting, or character-level supervision that could hallucinate letters out of noise. Every pixel prediction must come strictly from physical 3D CT evidence.
- COMPUTE & DATA REGIME:
  * Hardware: 1–3x 95 GB Blackwell / A100 GPUs (runs should fit in 1–8 hours).
  * Labeled training data: ~30.55M exact (0,0)-aligned ink pixels across ~15–25 segments, BUT from only N_scrolls ≈ 5 distinct labeled scrolls (severe cross-scroll domain shift: beamline energy, propagation distance / phase-contrast ringing, voxel size, carbonization density, papyrus fiber width).
  * Verified Hard Negatives (HNs): 24 training + 10 val large 3D windows (2136×2136 px) from blind-rejected regions, strictly >= 6.26 mm in 3D from any known/candidate ink lead.
  * Unseen Test Anchor: PHerc0846B (completely unseen during training; known real letters).
  * Label Noise: Training labels are noisy Positive-Unlabeled (PU) — human annotators trace strokes they can read (leaving faint real ink labeled 0) and draw thick strokes with ±2–5 px boundary uncertainty.

================================================================
2. EXACT EMPIRICAL WALLS & FAILURE MODES WE ALREADY OBSERVED
================================================================
A. THE PHYSICAL CONFOUNDER WALL ("Wrap-Adhesion" vs True Ink Crackle):
   - Our current best model is a 34.55M 2.5D UNet (`Local3DStem2DUNet`: only 0.02% of params in a 2-layer 5×5×5 3D stem, rest is a 2D UNet at 384×384). It reads unseen PHerc0846B clearly, BUT repeatedly hallucinates crisp, stroke-like features on physical papyrus wrap-adhesion / delamination scars on unseen scrolls.
   - Raw 3D CT micro-topography measurements revealed the physical difference:
     * True ink (awarded PHerc0846B): subtle Z-dipole (-0.059σ / +0.032σ, Δz=+0.076 vx), ELEVATED surface micro-roughness (+0.148σ to +0.251σ), ZERO air-gap closure (+0.008σ).
     * Wrap-adhesion false positive (PHerc0826_ct17, fooled 2.5D models for 4 waves): strong antisymmetric Z-dipole (-0.226σ -> +0.207σ), STRONG air-gap closure (+0.315σ — adjacent papyrus wrap touching the surface), NEGATIVE / SMOOTH roughness drop (-0.044σ to -0.079σ).
   - Crucial paradox: Because an adjacent papyrus wrap presses against ONLY ONE face of the sheet, wrap-adhesion is ALSO strongly Z-asymmetric (fwd >> rev)! So flipped-Z polarity losses suppress symmetric noise, NOT single-sided wrap-adhesion!

B. THE CALIBRATION / HARD-NEGATIVE COLLAPSE WALL:
   - Adding aggressive hard-negative penalties + Brier/nnPU losses (`r4_v3`) compressed dynamic range and killed unseen PHerc0846B recall (0/4 checkpoints passed promotion).
   - Conversely, a strong pretrained 83.4M Full-3D ResNet50 (`ink-8um-v8in`) trained originally without empty tiles has high unseen-scroll false-positive rates on blank/adhesion regions. We are currently fine-tuning it with our 24 verified HNs + frozen internal BN running stats + trainable InstanceNorm3d + conv/BN affine.

C. THE SMALL-N-SCROLLS FULL-3D & SSL TRANSFER WALL:
   - Training a 44M scratch `Full3DGroupNormResUNet` stalled at val AUC ~0.725 at 2,000 steps.
   - Fusing a clean 260M pure-SSL 3D ViT (MAE/DINO-style 3D patches, patch_size=8, zero ink labels) via LoRA + gated FiLM into a scratch 3D UNet ALSO stalled at val AUC ~0.717 with high HN false positives at 2,000 steps.
   - Meanwhile, fine-tuning the pretrained 83.4M Full-3D ResNet50 jumped to train Dice=0.353 by step 250.
   - Hypothesis: In a 5-scroll regime, scratch 3D decoders severely underfit/overfit, AND patch_size=8 ViT tokens may wash out 1–3 voxel micro-crackle while lacking high-frequency inductive bias.

D. THE RESOLUTION / Z-JITTER / PSF DOMAIN SHIFT WALL:
   - Real CT ablations proved half-integer linear Z-interpolation degrades real signal by -18% to -26% while SPIKING wrap-adhesion artifacts by +15% to +57%. Switching to direct/cubic Z-sampling fixed rendering blur, yet training across mixed voxel sizes (7.91 vs 8.64 vs 9.36 µm) + ±1–3 voxel sheet-segmentation Z-errors still creates huge cross-scroll calibration drift.

E. THE PIXEL-DICE VS. STROKE-LEGIBILITY OBJECTIVE MISMATCH:
   - BCE + Dice on thick noisy PU labels rewards isolated high-contrast blobs and adhesion ridges instead of thin, uniform-pen-width, locally connected stroke topology (without using any character/script prior!).

================================================================
3. SIX SPECIFIC UNSOLVED ML QUESTIONS FOR YOU TO CRACK
================================================================
Please answer each question with rigorous first-principles math/mechanics (no generic ML clichés like "use cosine schedule" or "add more augmentation"). For EVERY proposal, state:
  (i) Exact mechanism / equations / architectural wiring,
  (ii) Why it specifically solves the physical/statistical failure mode above,
  (iii) The smallest falsification test (<30–60 min on 1 GPU) that cleanly kills the idea if wrong.

Q1. PHYSICS-INVARIANT DISENTANGLEMENT OF INK CRACKLE VS. WRAP-ADHESION (CAUSAL / AUXILIARY / FEATURE DESIGN)
   Since wrap-adhesion is Z-asymmetric (bypassing fwd/rev polarity loss) yet physically distinguishable by (air-gap closure, outer-Z dipole overshoot, negative micro-roughness), what is the mathematically strongest way to make a 3D neural detector INVARIANT to wrap-adhesion without blinding it to faint ink?
   - Compare: (a) explicit physics side-channels (local Z-profile moments, air-gap/inter-wrap proximity, local high-pass surface roughness) vs. (b) auxiliary multi-task disentanglement / adversarial nuisance invariance (e.g., predicting wrap-contact / air-gap closure + gradient reversal or orthogonal subspace projection) vs. (c) synthetic physical wrap-adhesion hard-negative augmentation (e.g., compositing a second real papyrus wrap at Δz = 2–6 voxels onto blank/ink surfaces!).
   - Specifically: Does synthetic wrap-contact compositing + auxiliary wrap-contact head mathematically break the single-sided adhesion shortcut? What failure modes could it introduce?

Q2. EXTRACTING REAL VALUE FROM A 260M PURE-SSL 3D ViT (patch_size=8) IN AN N_scrolls ≈ 5 REGIME
   Our 260M pure-SSL 3D ViT (`dinovol_v2`, patch_size=8) was pretrained across massive unlabeled scroll volumes (so it ALREADY sees multi-scroll CT physics across beamlines!), yet LoRA+FiLM into a scratch 3D UNet failed in 2k steps.
   - Why did patch_size=8 + scratch decoder fail, and what is the exact minimal-parameter transfer architecture that CAN beat both 2.5D UNet and 3D ResNet50 in <= 2,000–5,000 steps?
   - Specifically evaluate: (a) frozen multi-layer SSL ViT probe + lightweight high-res 3D local crackle branch (dual-stream: frozen coarse 3D context from ViT + tiny 3-layer full-resolution 3D high-pass/crackle conv branch fused via late residual gating, zero scratch 44M decoder), (b) linear/MLP probe calibration check FIRST to test whether the SSL ViT representations even linearly separate ink from wrap-adhesion! (How should we run that 10-minute probe?), and (c) ViT-to-CNN distillation vs. late feature fusion into our ALREADY-pretrained 3D ResNet50 or 2.5D UNet.

Q3. SOLVING CROSS-SCROLL DOMAIN SHIFT (N_scrolls ≈ 5) WITHOUT KILLING RECALL
   We have 30M+ pixels but only ~5 training scrolls, and must generalize to 17 completely unseen scrolls with different voxel spacings (7.91–9.36 µm), beamline PSFs, and carbonization textures.
   - Between (a) physical-unit resampling (isotropic µm grid vs native voxel grid), (b) normalization choices (InstanceNorm3d vs GroupNorm vs per-tile Z-profile whitening vs high-pass/low-pass frequency decomposition before the network), (c) cross-scroll invariance objectives (V-REx / GroupDRO / Fishr / spectral-domain randomization simulating varying phase-contrast propagation distance & MTF blur), and (d) leak-free Test-Time Adaptation (TTA) on each unseen scroll's ~99% blank background:
   - Which 2 interventions actually move unseen-scroll AUPRC and worst-scroll HN FPR when N_scrolls = 5, and which ones are mathematically doomed or dangerous here?

Q4. NOISY POSITIVE-UNLABELED (PU) + HARD-NEGATIVE LOSS WITHOUT CALIBRATION COLLAPSE
   How do we train simultaneously on (1) noisy incomplete PU ink labels (boundary ±3 px jitter, missing faint strokes), (2) verified 3D blank/adhesion hard negatives (strictly y=0 everywhere), and (3) Z-flipped polarity controls — WITHOUT either collapsing dynamic range (like Brier/nnPU did) OR triggering runaway false positives on unseen scrolls?
   - Give exact loss formulation(s): e.g., asymmetric focal/BCE with ignore-band dilation around positive boundaries (so ±3 px label shift isn't punished as negative!), calibrated PU risk estimator or self-distilled EMA soft-targets on unlabeled positive-scroll background ONLY (while keeping verified HN windows hard y=0!), and exact gradient-norm balancing between pos/HN/pol terms.
   - Also address: How do we prevent BatchNorm / InstanceNorm distribution shift when batches mix positive-scroll tiles and verified blank HN tiles?

Q5. SCRIPT-BLIND TOPOLOGICAL / CALLIGRAPHIC REGULARIZATION (ZERO PAREIDOLIA)
   How can a loss or architecture improve **human/blind legibility of thin pen strokes** (uniform ~20–60 µm stroke width, sharp edges, connected curves, empty interior loops) over blurry blobs — while remaining 100% blind to Greek letter shapes (zero pareidolia risk)?
   - Evaluate strictly geometry/physics-grounded options: (a) clDice (soft-skeletonization centerline Dice) or boundary/distance-transform losses on noisy thick labels (does clDice break on thick/shifted labels unless labels are skeletonized or soft-eroded first?), (b) directional/anisotropic structure-tensor or orientation-equivariant (E(2) / steerable) convolutions in XY (since ink crackle is isotropic locally while papyrus fibers are strongly orthogonal 0°/90°!), (c) multi-scale Z-offset consistency (predicting stable stroke maps across ±1–2 voxel Z-perturbations of the sheet surface).

Q6. ENSEMBLING & DISAGREEMENT PHYSICS (ORTHOGONAL MODEL FAMILIES)
   We already observed that arithmetic mean / median across 2.5D checkpoints heals single-model pinholes, whereas geometric mean killed recall. Suppose we soon have 3 genuinely distinct families: (1) 2.5D Local3DStem UNet, (2) Pretrained Full-3D ResNet50 (`v8in` HN-finetuned), and (3) a frozen-SSL-ViT + High-Pass 3D Crackle branch (or E(2)-steerable model).
   - What is the mathematically optimal probability fusion / calibration rule (rank/logit averaging, log-odds pooling with scroll-level background calibration, or uncertainty-gated fusion) when models have different calibration curves on an unseen scroll?
   - Can **inter-family disagreement** (or Z-shift sensitivity variance) mathematically predict wrap-adhesion false positives?

================================================================
4. REQUIRED OUTPUT FORMAT
================================================================
1. Concise, sharp answers to Q1–Q6 (equations + exact wiring + <60 min falsification test for each).
2. A **Ruthless Anti-Hype Cut List**: 3–5 popular ML techniques that look tempting here but will waste our GPU budget or cause silent pareidolia/overfitting — explain precisely why.
3. A **Ranked Top-3 Breakthrough Ladder** (ordered by expected unseen-scroll blind-legibility lift per GPU-hour), specifying the EXACT first experiment to run, its pass/fail kill threshold, and what hypothesis it falsifies.
