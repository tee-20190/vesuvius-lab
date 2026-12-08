# Claude `3e109b84` — Dipole & Wrap-Adhesion Physics Specification (Q1–Q6, Cut List & Breakthrough Ladder)

> **Provenance:** Extracted read-only from Claude Desktop session transcript `3e109b84-04a2-4c58-b8f0-c2a527554c72.jsonl` (model `claude-fable-5-2`, timestamp `2026-11-30T05:01:58.371Z`). Internal harness scaffolding omitted; verbatim technical response and consultation brief preserved in full.
> **Companion `gpt-6-pro` consultation on the identical brief:** [`GPT6PRO_361_PHYSICS_CONDITIONED_DETECTOR_ADVICE.md`](GPT6PRO_361_PHYSICS_CONDITIONED_DETECTOR_ADVICE.md).

## Bottom line

Walls A and B are the same wall. Take your three Z numbers (negative lobe, positive lobe, gap fill) as a vector: ink = (−0.059, +0.032, +0.008), adhesion = (−0.226, +0.207, +0.315).

- **On the two dipole lobes alone**, the cosine between them is 0.97 and adhesion drives an ink-matched filter 4.4× harder than ink does. A detector reading the dipole cannot tell them apart, so a hard-negative penalty can only lower gain. That is your r4_v3 recall collapse.
- **Adding the gap coordinate** drops the cosine to 0.76. Gap fill and roughness are the only separating evidence, and no loss can substitute for giving the network that evidence.

These figures come from three summary numbers per class with equal noise assumed. Treat them as illustrative until rung 1 of the ladder confirms them.

## Premises to fix first

- **The physics signature is one ink scroll against one adhesion region, and the ink scroll is your test anchor.** Designing features from PHerc0846B and then testing on it is circular. It has also gated promotion for many waves, so it is a validation set now. Use leave-one-scroll-out over the five labeled scrolls plus the 10 val HN windows for every threshold below, and keep 0846B as a final gate.
- **0/86 is not 0.00%.** It bounds the false-positive rate at 3.4% (95%), and only for reversed-Z and blank panels, which the detector doesn't fire on. Your failure mode is crisp strokes on adhesion. Add adhesion controls to every blind panel: model output on verified HN windows where the model does fire, reported separately.
- **A stroke width of 20–60 µm (2.5–7.5 px) looks 5–10× too thin** for a reed-pen hand; I'd expect roughly 150–400 µm. I can't verify that from here. Measure the median width `w` from the labels' distance transform; radii below are in units of `w`.

## Q1. Ink vs. adhesion

**Verdict:** (a) and (c) together; (b) only as a contact head that feeds the ink head. No gradient reversal.

**Mechanism.** Per segment, estimate the mean blank surface profile S̄(z) from unlabeled background. Model each column's residual as a surface shift plus gap fill:

```
q(z) = p(z) − S̄(z) ≈ h·t(z) + c·g(z) + noise     t = −dS̄/dz,  g = gap-region template
t⊥   = t − (⟨t,g⟩/⟨g,g⟩)·g
ĥ⊥   = ⟨q,t⊥⟩ / ⟨t,t⊥⟩      surface shift, blind to any gap amplitude c
ĉ    = least-squares gap coefficient, in material units (air = 0, papyrus = 1)
r    = local RMS of high-passed ĥ⊥      roughness of the surface height
```

- Feed [ĥ⊥, ĉ, r] as three extra input channels to the 2D UNet, with new weights zero-initialised so step 0 is exactly your current best 2.5D model.
- Make sure the Z window reaches 8–12 voxels past the ink-side surface, so the gap is inside the input.
- Train a contact head on ĉ and composite masks, and concatenate its output into the ink head, so the model computes p(y|x) = Σₐ p(y|x,a)·p(a|x).

**Why conditioning and not invariance.** Projection is the best an adversarial or subspace method can converge to. It keeps (1 − ρ²) of the ink's Z-signal energy on every pixel, where ρ is the cosine above: 43% at ρ = 0.76, which is the "blind to faint ink" outcome. Conditioning pays that cost only where contact is detected. Gradient reversal also enforces marginal invariance, which is wrong wherever contact and ink co-occur.

**Does compositing break the shortcut?** Yes, in a precise sense. Random compositing makes contact independent of the label and fills all four cells: (blank or ink) × (free or contact). A feature that depends only on contact then has zero covariance with the label, so BCE cannot reward it. The (ink, contact) cell is what HN-only training lacks; without it, "contact means 0" is satisfied by lowering gain.

The guarantee transfers only if real adhesion lies inside your synthetic family. The physics helps: in the weak-contrast regime the reconstruction is linear in the object. Adding a donor wrap from the same scroll is therefore correct to first order, and it cancels the free-surface fringe as the gap closes.

**Failure modes:**
1. **Seam shortcut.** Doubled noise or a wrong fringe teaches invariance to pasting. Replace voxels inside the donor's material and add only the mean fringe profile across the contact band.
2. **Contact pasted only on blank** teaches "wrap nearby means no ink" and blinds compressed regions. Balance the four cells.
3. **Composite overwrites the ink's own voxels with the label left at 1.** That trains stroke inpainting from context, your banned prior through the back door. Set those pixels to ignore.
4. **Blob-shaped contact** when real false positives are stroke-shaped. Use fibre-aligned patches, stuck islands and pits.

**Judgment call: contact patches cut from other tiles' ink masks, label 0.**
- For: it makes 2D shape worthless as evidence, the strongest anti-pareidolia signal you can construct.
- Against: letter-derived masks enter training, which a strict reading of your rule forbids, and it teaches nothing if the seam is detectable.
- I'd do it with random rotation and scaling, so only stroke statistics survive.

**Kill tests:**
1. Ten minutes, no training: composite onto blank val tiles and run the current model. A valid simulator must reproduce the failure, within 2× of the false-positive rate on real HN windows. If the model ignores your composites, the simulator is wrong.
2. Train a small classifier to separate real from synthetic contact. AUC above 0.75 means fix the compositor first.

## Q2. The SSL ViT

**Why it failed.** The run was uninformative, not negative:
1. **Objective.** Masked prediction keeps what is predictable from context. Crackle at 1–3 voxels has a correlation length shorter than the patch, so the optimal reconstruction contains none of it. If `dinovol_v2` used blur or noise augmentation, it was trained to ignore roughness outright; check the augmentation list.
2. **Geometry.** The signal is a few voxels thick at an arbitrary phase inside an 8-voxel token. Features are not shift-equivariant below 8 voxels, so a decoder must learn each phase separately.
3. **Optimisation.** Both arms stalled near 0.72, so the scratch decoder was the bottleneck. Zero-initialised gates on a random decoder get almost no gradient in 2k steps.

I can't give you an architecture guaranteed to beat both models; whether the tokens hold ink information is empirical. What they plausibly hold is coarse geometry such as wrap proximity, which makes the ViT a contact estimator, not an ink detector.

**The 10-minute probe:**
- **Features:** frozen tokens from four depths, with the surface at a fixed Z offset inside the token, standardised per scroll on unlabeled background.
- **Labels at token resolution:** positive if the 8×8 footprint is at least half inside the eroded label, negative if fully outside the dilated label, otherwise ignored.
- **Probes:** L2 logistic regression, then a 256-unit MLP on a 3×3 token neighbourhood.
- **Split:** always leave-one-scroll-out, scored within the held-out scroll. Scroll identity is trivially decodable, and a pooled split measures that instead.
- **Task 1:** ink vs. same-scroll blank.
- **Task 2:** among tokens where the current model fires, labeled ink vs. HN false positives.
- **Baselines at the same resolution:** per-token mean, std and Z-profile; the three Q1 channels; the current model's penultimate features, pooled.

**Decision.** The ViT earns an ink role only if it beats the trivial baseline by ≥0.05 AUROC on task 1. It earns a veto role only if task 2 reaches ≥0.80 and beats the three physics channels by ≥0.03. Otherwise drop it.

**Architecture if it passes: veto-only late fusion onto a pretrained model.**

```
v(x)     = softplus( W2·gelu(W1·tokens) + b )    ≥ 0, ~1M params, upsampled ×8, starts near 0
logit(x) = e_base(x) − v(x)                      e_base = 2.5D or v8in logit
```

Step 0 equals the base model, so the whole budget goes to learning the veto. A global-attention model can then remove ink but never add it. Skip the dual-stream branch unless task 1 passes; distillation is a later inference-cost optimisation.

**Kill test:** a 45-minute veto fit must cut HN-val false positives ≥30% at ≤2% loss in held-out core recall.

## Q3. Cross-scroll shift

The two that move the needle are label-free and estimated per scroll from blank background, so N = 5 doesn't limit them.

**1. Canonicalise the input.**
- **Sub-voxel surface re-registration.** Cross-correlate each column with S̄ to get a Z offset, median-filter it over at least 4w so strokes aren't absorbed, and resample once along Z with a Lanczos-3 kernel. Integer-only sampling leaves a ±0.5-voxel sawtooth, 6.6× your measured ink shift of 0.076 voxels.
- **Two-point material calibration.** Air mode to 0, papyrus mode to 1, from the scroll-wide histogram. Optionally equalise the radial power spectrum with clipped gain.
- **Train-time jitter around that canon.** To first order each scroll's transfer function is

```
H_s(k) = MTF_s(k)·(1 + α_s|k|²)/(1 + α′_s|k|²)    α = propagation term z·δ/μ, α′ = phase-retrieval setting
```

  so randomise (α, α′, MTF width), XY scale over 0.82–1.22, and Z offset.

**2. Recalibrate statistics per scroll.** Re-estimate frozen BN statistics on each scroll's background with no gradient steps. Simpler still, standardise the output logit against that scroll's distribution on blank background (its "null"). This gives a constant false-alarm rate on blank papyrus. It fixes drift, not adhesion, which is a heavy tail of the null.

One rule covers both: normalise what the instrument changed, never what the papyrus did. Gap fill stays in absolute material units, or a compressed scroll normalises its own contact evidence away.

**Judgment call: resampling.**
- For a common µm grid: stroke width, crackle scale and fringe width are fixed in µm, so learned filters mean the same thing everywhere.
- For native: every resample is a fractional-delay filter that loses most in your signal band. Your −18 to −26% under half-voxel linear interpolation implies the signal sits at 0.19–0.23 cycles/voxel, a 4–5 voxel period. There, linear loses 22%, Keys cubic about 7%, Lanczos-3 under 3%. Blur also isn't proportional to voxel size, so a common grid doesn't equalise it.
- I'd stay native in XY with scale jitter and voxel size as a FiLM scalar, and allow exactly one band-limited Z resample, the registration above.

**Doomed or dangerous:**
- **V-REx, GroupDRO, Fishr, IRM.** Five environments face more nuisance dimensions than that. The penalty can be zeroed by memorising five scrolls, a variance estimated from five has about ±70% relative error, and GroupDRO chases the scroll with the noisiest labels.
- **Entropy-minimisation or pseudo-label adaptation.** It sharpens whatever the model already believes, adhesion included.
- **Per-tile InstanceNorm.** It is automatic gain control: a blank tile gets its noise amplified to unit variance. I'd test this as the cause of v8in's blank false positives before making its InstanceNorm trainable.

**Kill tests (inference only):**
- Sweep a deliberate Z shift of −3 to +3 voxels and plot core-ink logit against shift per scroll. If peaks sit at different shifts, Z bias drives the drift. After re-registration every peak must sit at 0, and the cross-scroll spread of the null median and MAD must fall ≥50%. If peaks already agree, registration isn't your problem.
- Swap tile statistics for scroll-level ones in the InstanceNorm. A ≥30% drop in blank false positives at equal recall confirms the gain-control hypothesis.

## Q4. Loss

Stop asking the loss for calibrated probabilities. Positives are legibility-selected, negatives hardness-selected, and priors differ per scroll. Only the score ordering and its per-scroll null are identifiable, so calibrate afterwards.

**Regions**, from the signed distance d to the label boundary, with δ = 5 px (or w/4 if smaller):

```
C: d ≥ δ          target 1       ℓ = softplus(−z)
B: |d| < δ        ignored
U: d ≤ −δ         soft negative  ℓ = softplus(z) − ε·z      ε ≈ 0.01–0.03, minimum at p = ε
N: verified HN    hard 0         L_N = mean of the top 2–5% of softplus(z) per window
F: Z-flipped      hard 0         ℓ = softplus(z)
```

U counts only inside annotator-reviewed areas. An EMA teacher may abstain on U (weight 0 where it is confident, capped at 2ε of a tile) but never raise a target. Positive pseudo-labels are the model training on its own beliefs.

**Balancing: a constraint, not weights.**

```
minimise  J = L_N + λ_U·L_U + λ_F·L_F    subject to  L_C ≤ τ      τ = 1.05 × current model's L_C
g_J⊥ = g_J − min(0, ⟨g_J,g_C⟩)/‖g_C‖² · g_C,   capped at ‖g_J⊥‖ ≤ ‖μ·g_C‖
θ ← θ − lr·( μ·g_C + g_J⊥ ),    μ ← μ·exp( η·(EMA(L_C) − τ) )
```

The projection removes exactly the component of the negative gradient that undoes the positive fit, which is the gain-collapse direction. Keep λ_F ≤ 0.25. Flip pairs share identical roughness, so that term can only up-weight polarity cues, the ones adhesion fakes.

**Why the earlier attempts collapsed:**
- Brier's logit gradient is 2(p − y)·p(1 − p), which vanishes as p goes to 0, so suppressed positives can't recover.
- nnPU scales the positive term by the class prior (0.01–0.05 here) and assumes labels are missing at random; yours are missing by legibility.
- Per-tile Dice on an empty tile is 1 − ε/(P + ε): no gradient until predicted mass P is tiny, then a huge one. Keep Dice off HN tiles.

**Normalisation with mixed batches:**
- Fix the source composition of every batch.
- Keep all BN in eval mode with frozen statistics and trainable affine.
- Use no per-tile InstanceNorm.
- Never use source-specific norm layers, which hand the network an "HN tile" flag.

**Kill test:**
- Five minutes: measure cos(g_N, g_C) at the last shared layer over 50 batches from the r4_v3 starting point. Below −0.5, the collapse was inseparability and no loss will fix it; go to Q1.
- If it is near 0, the loss shape was at fault. A 45-minute A/B should then hold ≥95% of held-out core recall while cutting the top-1% HN logit.
- If μ climbs without HN improvement, that is the same inseparability verdict.

## Q5. Stroke legibility

Script-blind is not pareidolia-free. Any loss that rewards connected thin curves in the output is a curvilinear prior, and the reader supplies the alphabet. Your adhesion false positives are already stroke-like; making all outputs more stroke-like raises blind scores without adding evidence.

**The larger shape prior is already in the model.** 99.98% of its parameters are a 2D UNet with a 384 px field, about a letter wide. The area needed for evidence is roughly A = ξ·(d*/δ)², with per-voxel effect δ, target separation d*, and noise correlation area ξ. With δ ≈ 0.2, d* = 3, ξ ≈ 4 px², that is about 900 px²: a 30 px square, or a 5×180 px ribbon. A 384 px field has about 160× that area, and the surplus is shape prior.

- **Test:** cut a val tile into blocks of 1.5–2w, permute them, run the model, un-permute, and compare core-ink logits in block interiors. A ratio ≥0.7 means the evidence is local. Below 0.4, context supplies most of the response.
- **Case for the large field:** integrating along a stroke needs length, the model does read 0846B, and controls catch hallucination.
- **Case for a small field:** it cannot synthesise a letter by construction, so letter-scale structure in its output is evidence. As I recall, the 2023 Grand Prize entry used 64 px windows for this reason.
- **Recommendation:** keep the large-field model as the reader, but require each stroke segment to be confirmed by a small-field evidence map.

**Your three options:**
- **(a) clDice** breaks when lateral label error exceeds half the true stroke width: not at 20–50 px strokes, immediately at 3–7 px. A tolerant form dilates the mask terms by δ:

```
Tprec = |skel(P) ∩ dilate(Y,δ)| / |skel(P)|     Tsens = |skel(Y) ∩ dilate(P,δ)| / |skel(Y)|
```

  The objection above still stands. Kill test: in a 45-minute A/B, count elongated false-positive components (longer than 3w) per mm² on HN-val. A rise above 20% disqualifies it even if val Dice improves.
- **(b) Steerable convolutions** solve the wrong bottleneck. Rotation is a valid symmetry and D4 augmentation already buys most of it. Five scrolls is what limits you, and a scratch equivariant net lands on wall C. The fibre anisotropy justifies something cheaper, below.
- **(c) Z-offset consistency** is a legitimate invariance and helps wall D. It is redundant after re-registration, and adhesion is at least as Z-stable as ink, so it won't separate them.

**What I'd do instead: integrate evidence, not shape.**

```
E_θ = e ∗ K(θ, L)                    oriented line kernel, L ≈ 2–3w, 8–12 orientations
Z_θ = (E_θ − median0_θ) / MAD0_θ     null per orientation, from this scroll's blank background
E   = max_θ Z_θ, re-standardised against its own null
```

Fibres inflate the null at 0° and 90° and are discounted automatically. The gain along a stroke comes with a measured false-alarm rate, which a learned decoder prior never gives you.

**Kill test:** no training. Apply it to existing logit maps and compare against isotropic smoothing of equal kernel area. If it doesn't cut HN-val false positives ≥15% at matched recall, drop it.

## Q6. Fusion

**Rule.** The optimal statistic is the joint likelihood ratio. Averaging logits is exact only if the models are fully redundant (ρ = 1). Summing likelihood ratios is exact only if they are independent (ρ = 0), and summing raw logits also counts the prior K times. The truth depends on null correlation, which you can measure on any unseen scroll without labels.

```
z_k = (logit_k − median0_k) / (1.4826·MAD0_k)    null stats per family k, on this scroll's blank background
S   = wᵀ·clip(z, −1, 6),   w = R0⁻¹·d            R0 = null correlation of z here; d = per-family d′ (held-out scrolls)
T   = standardise(S) − κ·relu(z_contact − v0)
```

- The per-scroll standardisation removes each family's offset and scale while preserving its ranking.
- Clipping bounds any one family's influence. Unbounded negative logits are probably why your geometric mean killed recall: one confident "no" at a pinhole vetoes the rest.
- Within a family, keep the arithmetic mean; pinholes are independent noise.
- Expected gain is d′·sqrt(K/(1 + (K−1)ρ)): 1.07× at ρ = 0.8 and 1.37× at ρ = 0.3 for K = 3. Measure ρ between the 2.5D and v8in null scores before building a third family.

**Judgment call: sum vs. 2-of-3.**
- The weighted sum is most powerful when errors are independent, but it lets one fooled family through at reduced strength.
- The median of three is a 2-of-3 vote, immune to one fooled family and to one family's dropouts. It fails when two share a confound, which two models trained on the same labels likely do.
- I'd use the sum plus the explicit contact veto, and switch to the median only if HN-tail correlation between families is below 0.3.

**Does disagreement predict adhesion?** Only by design. Write z_k = a_k·I + b_k·A + noise for ink I and adhesion A. A contrast c with c·a = 0 has mean (c·b)·A, which is non-zero only if adhesion sensitivities b aren't proportional to ink sensitivities a. Families that learned the same shortcut agree confidently on the false positive.

So engineer b: train twin models differing only in Z window, one seeing ±2 voxels of surface and one seeing the gap. Ink loads both; adhesion loads the second.

**Z-shift variance is the wrong statistic.** Adhesion is broader in Z, so it is the more stable of the two. Use the tuning curve instead: the peak location and width of the response against Z shift.

**Kill test:** seven shifted forward passes; AUROC of (peak shift, width) for labeled-ink components against HN false-positive components. Under 0.65, drop it.

## Anti-hype cut list

1. **Gradient reversal or subspace invariance to adhesion.** At best it converges to the projection detector and pays the (1 − ρ²) tax on every pixel. In practice it is an unstable minimax inside an 8-hour budget.
2. **V-REx, GroupDRO, Fishr, IRM on five scrolls.** Under-determined, noisy, and DRO optimises for your worst labels.
3. **Gradient-based test-time adaptation and positive pseudo-labels.** Closed-loop self-confirmation is automated pareidolia.
4. **New scratch architectures** (steerable nets, scratch 3D UNets, LoRA into a scratch decoder). Wall C already measured this: your effective sample size for generalisation is five, not 30M.
5. **Output-shape regularisers and more same-family checkpoints.** clDice, connectivity terms, CRFs and bigger decoders make noise look like pen strokes. Extra checkpoints are capped by sqrt(K/(1 + (K−1)ρ)) with ρ near 1.

## Ladder

1. **Physics veto audit on the current model (no training, about 30 minutes).**
   - Compute [ĥ⊥, ĉ, r], take connected components where the model fires, and average the features per component.
   - Fit a leave-one-scroll-out logistic regression separating labeled-ink components from HN-train false positives. Score on HN-val and held-out ink.
   - **Pass:** AUROC ≥ 0.85 and ≥70% of HN-val false-positive components vetoed at 95% ink retention. Ship it as a four-parameter veto on the existing model.
   - **Kill:** AUROC < 0.70. Your effect sizes predict a separation of roughly 3σ or more for a 500 px component if the signature is general. A miss falsifies "ink and adhesion are separable by gap, dipole and roughness across scrolls" and cancels Q1's (a) and (c).
2. **Canonicalisation at inference (about 1 hour).**
   - Run the Z-shift sweep, then apply re-registration, material calibration and the per-scroll null.
   - **Pass:** every scroll's tuning peak at 0, null spread down ≥50%, HN-val false positives down ≥30% at fixed recall.
   - **Kill:** peaks already aligned and spread unchanged. That falsifies "calibration drift is registration and normalisation, not material".
3. **Counterfactual contact fine-tune (2–4 hours).**
   - Run only if rung 1 passes and the compositor reproduces the failure.
   - Use four-cell composites, physics channels as input, the contact head feeding the ink head, and the Q4 constrained loss.
   - **Pass:** real HN-val false positives down ≥50% at matched held-out recall, with adhesion controls in the blind panel still at 0.
   - **Kill:** synthetic contact suppressed but real HN unchanged. That falsifies "real adhesion lies within the synthetic family".

Four cheap diagnostics can run alongside rung 1: the ViT probe, cos(g_N, g_C), the block-shuffle test, and the InstanceNorm swap.

I answered from your numbers alone, as the brief asked; if you want, I can write the rung-1 audit script against your repo.

---

## Appendix: Consultation Brief (`2026-11-30T04:42:50Z`)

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
