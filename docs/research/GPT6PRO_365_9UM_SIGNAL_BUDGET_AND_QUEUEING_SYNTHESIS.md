# GPT-6-Pro `#365` — 9 µm Signal Budget, 8-Hour Queueing Synthesis & Complete Unlinked Vesuvius Catalog (`[284]`–`[298]`)

> **Provenance:** Extracted read-only from ChatGPT export archive (`conversations-003.json` index `[64]`, conversation `#365` `Reports Completed`, id `6b0e2268-df10-83e9-ad62-95da6090175f`, date `2026-12-01`, model `gpt-6-pro`), `domain_packets/07b_lidar_archaeology_oct21_to_nov_and_vesuvius.md`, and `merged/unlinked_complete.md` (Vesuvius entries `[284]`–`[298]` ONLY).
> **Companion verbatim reports:** [`PHYSICS_OF_9UM_INK_AND_ZERO_LABEL_BREAKTHROUGH.md`](PHYSICS_OF_9UM_INK_AND_ZERO_LABEL_BREAKTHROUGH.md) (`[297]`), [`../strategy/PHerc0211_8HR_QUEUEING_PROOF_AND_PRIZE_PORTFOLIO.md`](../strategy/PHerc0211_8HR_QUEUEING_PROOF_AND_PRIZE_PORTFOLIO.md) (`[298]`).

## Archive Digest (`07b`, `#365`)

### [#365] 2026-12-01 — Reports Completed
- **Meta**: Model=`gpt-6-pro` | Turns=`10` | Shared=`False` | Attachments=`0 (2 generated library markdown file links in Turn 10)`
- **Project / Domain**: Vesuvius Challenge (`PHerc0211` 2027 Grand Prize, `9.362 um / 113 keV` X-ray phase-contrast CT physics, label-free ink detection, `<= 8h` queueing proof & Dec 2026–June 2027 prize portfolio)
- **User Request / Input**: Requested two public-only, first-principles Markdown reports (`PHYSICS_OF_9UM_INK_AND_ZERO_LABEL_BREAKTHROUGH.md` and `PHerc0211_8HR_QUEUEING_PROOF_AND_PRIZE_PORTFOLIO.md`) without inventing unverified constants or citations. Report 1 required a quantitative `9.362 um / 113 keV` signal budget across five physical ink-visibility carriers plus one `<= 30 CU` falsifiable label-free physical-asymmetry algorithm; Report 2 required a formal `<= 480` person-minute queueing/error-budget proof for `PHerc0211` (given user-reported pure-SciPy MIT ARAP and `2x3` seam-stitcher CPU benchmarks) and a Dec 1, 2026–June 25, 2027 Go/Pivot/Kill prize decision tree under rule Branches A and B.
- **Key Findings, Outputs, Decisions & Numbers**:
  - **Deliverables & Audit Status**: Delivered both reports with reproducible calculation scripts, verified public references, explicit parameter sensitivity ranges, and an unsent organizer clarification draft; explicitly noted no CT experiments or model runs were executed in-session and user geometry timings (`34 s` MIT ARAP on `743,972`-node `PHerc1667` reducing `p95` stretch `15.93% -> 8.58%`, `97 s` `2x3` seam stitcher with `0/6` wrong-wrap joins) remain user-reported benchmarks.
  - **`9.362 um / 113 keV` Signal Budget & ID Corrections**: Corrected `20250821151803` (`PHerc0211`) and `20250804142305` (`PHerc0846B`) as reconstructed volume IDs (acquisition scan IDs `20250720140115` and `20250719185515`); derived `lambda = 0.1097205 A`, `delta/beta_ext ~ 1273` (interpolated NIST carbon data), `Delta_mu*t = 7.31e-6` to `8.77e-5`, and `k*Delta_delta*t = 0.00465` to `0.05581 rad` for `Delta_rho = 0.1–0.3 g/cm^3` and `t = 5–20 um`; Fresnel scale `sqrt(lambda*z) = 1.48–3.63 um` (`z = 0.2–1.2 m`); native Nyquist `f_N = 53.4074 cycles/mm` (`18.724 um` period). Under an assumed `1.5p` Gaussian pre-pixel blur + pixel aperture, retained sinusoidal amplitude is `0.0000605` at `10 um`, `0.117` at `20 um`, `0.388` at `30 um`, `0.712` at `50 um`, and `0.987–0.999` across the `0.25–0.8 mm` (`26.70–85.45 px`) mesoscale envelope (exact quantum-noise SNR `d'^2` cannot be determined without local MTF, NPS, and Paganin phase-retrieval settings).
  - **Label-Free "Sheet Innovation Test" & Identifiability Limit**: Coupled a scratch-trained local 3D representation with a `384x384` (`~3.595 mm`) contextual nuisance predictor via paired recto/verso and registered neighboring-wrap GLS projection `P` (`xi_w` variance `3*sigma^2`), soft spectral weighting, and a context-isolated local measured-support factor `0 <= S <= L_local` with abstention. Proved via Total Variation bound (`P_I(reject) + P_A(accept) >= 1 - TV(P_I, P_A)`) that a localized unilateral adhesion deposit matching ink's post-acquisition physical signature cannot be separated from ink without labels.
  - **`29.5 CU` Falsification Experiment**: Budgeted `29.5 CU` (`2.0 + 8.0 + 5.0 + 4.0 + 6.0 + 4.5` across stages) with preregistered gates including `>= 80%` valid-area coverage, `>= 5x` fewer contact-region alerts vs unprojected baseline at matched coverage, `>= 90%` score drop on local-support removal in `95%` of alerted components, `>= 90%` 1-vx localization repeatability, and `>= 80%` retention of repeatable raw anomalies (noting `100,000 cm^2` at 17 uint16 layers equals `~1.141e11` samples / `~3.88 TB` uncompressed, requiring bounded sampling).
  - **`<= 480` Person-Minute Queueing & Qualification Bounds**: Derived exact Poisson/Gamma upper rate cap `lambda_max = F^{-1}_{Gamma(m+1,1)}(alpha)/(A_tot/100)` (`m = floor((480 - T_0)/c)`). For `T_0 = 120 min`, `c = 6 min` (`m = 60` max jobs) on `15,000 cm^2`, allowable intervention rate is `0.32498` (95% run) / `0.31107` (97.5% run, `46.660` mean jobs, `399.96 min` expected) per `100 cm^2`, tightening to `0.16040/100 cm^2` under bounded `b <= 5` cluster arrivals (`0.97493 / 0.93320 / 0.48120` at `5,000 cm^2`; `0.48746 / 0.46660 / 0.24060` at `10,000 cm^2`). With zero qualification events, certifying `<= 0.31107` requires `~1,186 cm^2` (`~11,499 cm^2` under `b <= 5` clustering) of representative audited evidence, whereas `0/6` stitcher trials leave a `39.3%` one-sided 95% upper failure probability.
  - **Primary Engineering Bottleneck & KPI**: For `15,000 cm^2` in `1 cm^2` panels (`N_p = 15,000`, `N_s = 29,750` seams), reviewing every seam at `6 s` takes `2,975` person-minutes (`0.726 s/seam` remaining after `120 min` fixed work), establishing upper-confidence complete intervention workload per `100 cm^2`—driven by unattended sheet-identity continuation across contacts (`>= 99.843%` independent / `>= 99.919%` clustered unattended seam rate) via a global winding/continuation graph—as the decisive Jan–Mar 2027 KPI.
  - **Public-Rule Corrections & Dec 2026–June 2027 Decision Tree**: Confirmed Branch A (models trained on other scrolls permitted) is the current published rule (keeping strict native-only Branch B as contingency) and no scroll in the user's permitted list is currently eligible for remaining `$50k` First Letters prizes (kept inactive). Allocated `180 CU` + `280` dev hours + `480` target-input min across monthly gates: Dec (`villa` PRs, `vesuvius-antiwarp-grow`, `24 CU` algorithm start), Jan (`column_assembler` + ARAP + winding graph, final `5.5 CU`), Feb (connected-region exception handling, `7.5 CU` cap on negative `PHercParis4` title search), Mar (Grand Prize Go/Pivot), Apr (`99%` intermediate coverage gate), May (freeze/rehearsal targeting `420 min` / `0.25315` jobs per `100 cm^2`), and June 23 target submission before the June 25, 2027 11:59 p.m. Pacific deadline.

## Full `gpt-6-pro` Synthesis (`#365`)

Completed both reports:

1. [PHYSICS_OF_9UM_INK_AND_ZERO_LABEL_BREAKTHROUGH.md](https://chatgpt.com/library?file_id=libfile_fde3_f-38ef7ca875a0819183fd4532239f8c70_593705f08fb48191bf4534baf6bb71d8&account_id=personal)
2. [PHerc0211_8HR_QUEUEING_PROOF_AND_PRIZE_PORTFOLIO.md](https://chatgpt.com/library?file_id=libfile_fde3_f-26308bc49b788191821a604b8042dd19_593705f08fb48191bf4534baf6bb71d8&account_id=personal)

Together, they contain the physical derivations, five-mechanism comparison, one specified label-free algorithm, a **29.5 CU falsification protocol**, exact and conservative workload bounds, and the December–June decision tree. Both include reproducible calculation code.

**The principal engineering target is now quantitative:** under the declared scenario of 120 minutes of fixed work and six minutes per completed intervention, a 15,000 cm² target needs an upper-certified intervention density of approximately **0.31 jobs per 100 cm²** under independent arrivals—or **0.16** under the specified conservative clustering model.

**The principal scientific limit is also explicit:** the proposed asymmetries can identify useful physical anomalies, but cannot guarantee that every anomaly is ink. A localized adhesion deposit can satisfy all three asymmetries and be observationally indistinguishable from ink.

One public-rule correction changes the portfolio: **Branch A is the current published position, and your permitted-scroll list contains no current First Letters-eligible target.** I therefore kept First Letters as an abstract, inactive branch and strict native-only training as a contingency.

## 1. What the physics establishes at 9.362 µm / 113 keV

### A thin ink film can be detectable without being spatially resolved

The useful distinction is between recovering a film’s microscopic shape and detecting its effect on sampled measurements.

A subvoxel deposit can change:

- Integrated attenuation or electron density.
- The position or shape of a carbon–air boundary.
- Surface roughness and void structure.
- Local fiber contrast and texture.
- The spatial envelope of those changes.

That explains how writing can become visible even when individual pigment particles, film thickness, or Fresnel fringes are unresolved. Public announcements establish readable characters on both PHerc0211 and PHerc0846B; they do not establish which physical carrier dominates those results.

The acquisition identifiers also needed a small correction: **20250821151803 and 20250804142305 are reconstructed volume IDs**. Their respective acquisition scan IDs are 20250720140115 and 20250719185515. The public metadata confirms 9.362 µm and 113 keV for both volumes.

### Quantitative carbon-equivalent budget

Using verified SI constants,

\[
\lambda=\frac{hc}{E}
=1.0972053\times10^{-11}\ {\rm m}
=0.1097205\ \text{\AA}.
\]

For a **parameterized carbon-equivalent density** \(\rho\), expressed in g/cm³, the free-electron approximation and explicitly interpolated NIST attenuation data give

\[
\delta \simeq 1.6242351\times10^{-8}\rho,
\]

\[
\mu\simeq14.6159154\rho\ {\rm m^{-1}},
\]

\[
\beta_{\rm ext}\simeq1.2761568\times10^{-11}\rho,
\qquad
\frac{\delta}{\beta_{\rm ext}}\simeq1273.
\]

The attenuation coefficient at 113 keV is an interpolation between NIST’s 100 and 150 keV entries, not a directly tabulated 113 keV measurement. These are material-model calculations, not measurements of ancient ink or papyrus.

The large \(\delta/\beta\) ratio does **not** establish strong ink–papyrus contrast. If composition is the same, density approximately scales both quantities together. The useful quantities are \(\Delta\delta\), \(\Delta\mu\), and changed interface geometry.

For the expressly assumed sensitivity range

\[
\Delta\rho=0.1\text{–}0.3\ {\rm g/cm^3},
\qquad
t=5\text{–}20\ \mu{\rm m},
\]

a normal ray gives:

| Derived quantity | Scenario range |
|---|---:|
| Attenuation difference \(\Delta\mu\,t\) | \(7.31\times10^{-6}\) to \(8.77\times10^{-5}\) |
| Phase difference \(k\Delta\delta\,t\) | 0.00465 to 0.05581 rad |

No density, surviving binder fraction, film thickness, or gum-arabic-char composition is asserted as measured. In particular, the composition of dried gum arabic before heating cannot be assigned to the surviving carbonized film.

### Fresnel fringes are unresolved, but phase transfer is not zero

For the requested distance sensitivity range,

\[
\sqrt{\lambda z}=1.48\text{–}3.63\ \mu{\rm m},
\qquad z=0.2\text{–}1.2\ {\rm m}.
\]

That characteristic fringe scale is smaller than the voxel pitch. However, a propagated edge also has lower-frequency content that survives pixel integration.

The near-field intensity term is approximately

\[
\frac{\Delta I}{I}
\simeq-\frac zk\nabla_\perp^2\phi
\]

when exit-plane intensity is locally uniform. With nonuniform exit intensity, the additional \(\nabla\log I\cdot\nabla\phi\) term matters. The report treats the film calculations as local differential sensitivities; it does not assume that the entire many-wrap scroll is a globally weak object.

The organizer documents an approximately 9 µm / 1.2 m / 110 keV operating regime, but that does not independently establish the exact propagation distance for the named volumes. BM18 is also polychromatic, so the 113 keV calculation is a monochromatic equivalent.

### What survives plausible blur

At the native pitch, the axis Nyquist frequency is

\[
f_N=53.4074\ {\rm cycles/mm},
\]

corresponding to an 18.724 µm period.

For an **assumed** Gaussian pre-pixel blur of FWHM \(1.5p\), followed by a width-\(p\) pixel aperture, the derived transfer is:

| Sinusoidal period | Retained amplitude | Interpretation |
|---|---:|---|
| 10 µm | 0.0000605 | Above native Nyquist; periodic morphology is not uniquely recoverable |
| 20 µm | 0.117 | Marginal and strongly blur-sensitive |
| 30 µm | 0.388 | Potentially useful |
| 50 µm | 0.712 | Substantial amplitude can remain |
| 250 µm | 0.987 | Mesoscale envelope is well sampled |
| 800 µm | 0.999 | Mesoscale envelope is well sampled |

These are sensitivity calculations, not measured detector or reconstructed-volume MTF.

The requested 0.25–0.8 mm interval is **26.70–85.45 native pixels**. Its envelope can survive even when the fine texture carrying the original contrast is only partly retained. This supports a model that aggregates local texture changes over larger context.

### Five-carrier verdict

The five mechanisms are not five independent signals whose SNRs can be added. Attenuation and phase are acquisition channels; crackle, shrinkage, and groove filling alter the material fields those channels measure.

| Candidate | Defensible conclusion |
|---|---|
| **Bulk attenuation** | Small density differences yield weak normal-ray contrast. Exactly matched attenuation gives zero material contrast. A nonzero subvoxel film is not categorically undetectable. |
| **Propagation phase contrast** | Carbon–air or void-boundary changes can retain useful low-frequency contrast. An internal interface with matched electron density contributes no phase jump. |
| **Crackle, flaking, roughness** | Larger features in the 30–50 µm range and their envelopes are plausible carriers under the blur scenarios. Arbitrary 10 µm periodic geometry cannot be uniquely recovered. |
| **Differential shrinkage and delamination** | A plausible cause of surviving relief or voids. No supported numerical shrinkage, modulus, toughness, or crack-spacing law is available for these specimens. |
| **Recto fiber occlusion or groove filling** | Can produce a resolvable modulation of local fiber power. Compression, adhesion, blur, and surface-placement errors can produce similar changes. |

The official tutorial’s PHercParis4 crackle evidence supports investigating morphology; it does not establish the same mechanism or scale on PHerc0211.

### The remaining physical measurement gap

Absolute survival above the quantum-noise floor cannot be decided from voxel pitch and nominal energy alone.

The appropriate detectability quantity is

\[
d'^2=\mathbf s^\mathsf T\Sigma^{-1}\mathbf s,
\]

which requires the signal after acquisition/reconstruction and its noise covariance.

The missing inputs include local MTF, noise-power spectrum, exposure, spectrum, phase-retrieval settings, reconstruction filtering, and surface-sampling uncertainty. Paganin retrieval can substantially change the raw edge signal, so raw propagation enhancement cannot be assumed to remain unchanged in the published volume.

## 2. The proposed label-free algorithm

### Sheet Innovation Test

The report specifies one proposed method that combines:

- A **scratch-trained local 3D representation**.
- A **384×384 contextual nuisance predictor**.
- Paired recto/verso measurements.
- Physically registered neighboring wraps.
- A weighted projection that removes shared components.
- Soft spectral weighting.
- A separate local measured-support requirement.
- Explicit abstention.

It contains no OCR, alphabet model, language decoder, generated strokes, ink labels, or ink pseudo-labels. It also avoids the model families you excluded.

The contribution is a proposed construction combining learned nuisance estimation with physically paired observations. I have not claimed verified priority over all prior work or demonstrated experimental success.

### Why it could separate adhesion better

Your 384-pixel field spans approximately **3.595 mm**. A 2.5D model can learn that ridges, suppressed fibers, or bright boundaries correlate with ink in its labeled examples. Adhesion can reproduce those cues.

A local 3D branch can additionally expose:

- Whether the perturbation belongs to one interface or joins two sheets.
- Its signed normal position and depth extent.
- Whether opposing fiber orientations meet inside the apparent ridge.
- Whether it continues through a contact or onto a neighboring wrap.

This is a credible reason for coupling local 3D evidence to larger context. It is not established by \(\rho=-0.0132\) alone. Near-zero correlation is useful only after specifying what was correlated and showing that the individual predictors are informative.

### The central mathematical operation

After learning face-specific nuisance expectations, the idealized equal-noise contrast is

\[
\boxed{
\xi_w=
(Z_{wR}-Z_{wV})
-\frac12(Z_{w-1,R}-Z_{w-1,V})
-\frac12(Z_{w+1,R}-Z_{w+1,V}).
}
\]

This retains a central, face-asymmetric innovation while suppressing bilateral or persistent components.

Its noise variance is important: with independent equal-variance scalar noise, the variance is

\[
\operatorname{Var}(\xi_w)=3\sigma^2.
\]

The asymmetry operation is not a free SNR gain. It helps only if nuisance rejection outweighs the added noise and any lost true signal.

The full formulation uses conditional covariance and generalized least squares:

\[
P=I-B(B^\mathsf T\Sigma^{-1}B)^\dagger B^\mathsf T\Sigma^{-1},
\]

\[
J=A^\mathsf T\Sigma^{-1}PA,
\qquad
\widehat a=J^\dagger A^\mathsf T\Sigma^{-1}P\mathbf r,
\]

\[
Q=\widehat a^\mathsf T J\widehat a.
\]

Here \(B\) represents bilateral and wrap-persistent nuisance directions, while \(A\) represents a central-recto anomaly. Poorly identified anomaly directions trigger abstention.

The report specifies the feature kernels, architecture, masking, optimizer, calibration split, threshold rule, component definition, and intervention tests.

### A crucial safeguard: context cannot manufacture local support

The final score is constrained as

\[
S=
G\,L_{\rm local}\,
g_Q\,g_{\rm spec}\,g_{\rm loc},
\]

with all factors in \([0,1]\).

The local term \(L_{\rm local}\) depends only on central measured features, local geometry, and frozen training-reference statistics. It does not depend on the current neighboring-wrap context. Therefore,

\[
0\le S\le L_{\rm local}.
\]

Holding the local measurement and references fixed, changing context cannot create a positive candidate where local support is zero.

That safeguard required care: an innovation residual calculated using neighboring views would not have been an independent local-support term. The final report makes the separation explicit and also prevents masked information from leaking through global pooling or overlapping source voxels.

### Why the three asymmetries remain soft hypotheses

None is universal:

- Recto and verso differ anatomically before adding ink.
- Neighboring wraps require physical correspondence; identical flattened array coordinates are insufficient.
- Ink can influence a touching neighbor.
- A crack or adhesion patch can be confined to one wrap.
- Individual strokes can be strongly directional.
- Damaged fibers can become broadband and irregular.

Accordingly, the spectral term favors orientation diversity and weak repetition without deleting every axial stroke. Reference-tail scores are not advertised as valid \(p\)-values or calibrated ink probabilities merely because they were cross-fitted.

### The zero-hallucination impossibility result

Construct two specimens:

1. An ink deposit modifies one recto interface.
2. An adhesion deposit has the same post-acquisition density, geometry, and effective phase response.

Let both be unilateral, confined to one wrap, and broadband in the selected spatial band.

If their observed distributions are identical,

\[
P_I(X)=P_A(X),
\]

every detector has the same output distribution in both cases. More generally,

\[
P_I(\text{reject ink})+
P_A(\text{accept ink})
\ge
1-\operatorname{TV}(P_I,P_A).
\]

More unlabeled area can estimate nuisance variation better. It cannot resolve identical observed distributions with different semantic causes. This is why the proposed output is a physically supported candidate with abstention.

### The 29.5 CU experiment

CU was not defined in your inputs, so the report uses your actual accounting meter rather than inventing a GPU-hour conversion.

| Stage | Maximum CU |
|---|---:|
| Provenance, geometry, noise proxies, throughput pilot | 2.0 |
| Scratch representation training | 8.0 |
| Context nuisance fitting and cross-fitting | 5.0 |
| Held-out inference and geometry challenges | 4.0 |
| Ablations and physical interventions | 6.0 |
| Evaluation, rerun, reserve | 4.5 |
| **Total** | **29.5** |

The decisive physical gates include:

- At least **80% valid-area coverage**.
- At least **5× fewer contact-region alerts** than the preregistered unprojected comparator, at matched coverage.
- At least **90% score reduction in 95% of alerted components** when local measured support is removed.
- At least **90% localization repeatability** within one native voxel under the declared sampling perturbations.
- At least **80% retention of preregistered repeatable raw anomalies**, preventing success through near-total rejection.
- Separate face, wrap, and spectral ablations that demonstrate the claimed contributions.

These thresholds are proposed acceptance criteria, not results.

Under an absolute prohibition on ink labels anywhere, passing establishes a useful physical anomaly detector. If labels are prohibited only in training and tuning, the report separately defines a sealed final evaluation using a frozen threshold; it counts ink in abstained regions as missed ink. That distinction prevents a label-free claim from hiding label-based model selection.

A full 100,000 cm² sweep is not promised within 30 CU. At native pitch, that area contains approximately \(1.141\times10^{11}\) surface samples; seventeen uint16 layers alone represent about **3.88 TB** before compression. The experiment therefore begins with measured throughput and a bounded sample.

## 3. The exact eight-hour workload bound

### What can be proved

Let

\[
E=A_{\rm tot}/100,
\qquad
K\sim\operatorname{Poisson}(E\lambda),
\]

where \(\lambda\) includes **all human intervention jobs**, including false alarms.

If fixed work is \(T_0\) and each completed, reverified job costs at most \(c\),

\[
T\le T_0+cK.
\]

Define

\[
m=\left\lfloor\frac{480-T_0}{c}\right\rfloor.
\]

Then the exact maximum rate under constant-cost independent-Poisson assumptions is

\[
\boxed{
\lambda_{\max}
=
\frac{F^{-1}_{\Gamma(m+1,1)}(\alpha)}{A_{\rm tot}/100}
=
\frac{\chi^2_{2(m+1),\alpha}}{2(A_{\rm tot}/100)}.
}
\]

This follows by inverting

\[
P(K\le m)
=e^{-\mu}\sum_{k=0}^{m}\frac{\mu^k}{k!}
\ge1-\alpha.
\]

The report distinguishes this exact special-function expression from elementary conservative bounds.

### Numerical thresholds

For the explicit scenario

\[
T_0=120\ {\rm min},
\qquad
c=1+4+1=6\ {\rm min},
\]

the budget permits at most 60 completed jobs.

| Surviving recto area | 95% future-run rate cap | 97.5% future-run rate cap | Conservative bounded-cluster cap, \(b\le5\), 97.5% |
|---:|---:|---:|---:|
| 5,000 cm² | 0.97493 | 0.93320 | 0.48120 |
| 10,000 cm² | 0.48746 | 0.46660 | 0.24060 |
| 15,000 cm² | 0.32498 | **0.31107** | **0.16040** |

All values are **intervention jobs per 100 cm²**.

The 97.5% independent-arrival cap corresponds to a mean of **46.660 jobs**, giving expected work of approximately

\[
120+6(46.660)=399.96\ {\rm min}.
\]

The remaining approximately 80 minutes is the stochastic margin.

### Why clustered defects materially tighten the requirement

For Poisson cluster centers and cluster size \(J\le b\), let \(L=\log(1/\alpha)\) and \(R=(480-T_0)/c\). A conservative sufficient condition is

\[
\boxed{
\lambda\le
\frac{
\left[
\sqrt{R+bL/6}-\sqrt{bL/2}
\right]^2
}{E}.
}
\]

This requires a justified cluster-size bound. A crushed region producing more than five charged jobs invalidates the \(b=5\) example unless a genuine batch repair changes both the job definition and service-time model.

Likewise, a six-minute average is insufficient. Long repairs disproportionately affect the workload tail. The report includes mixed service classes and an exact compound-Poisson recursion when costs can be represented in discrete time units.

### “95% confidence” requires a separate qualification step

An unknown defect rate cannot simply be inserted into the predictive formula as though it were known.

For \(n\) jobs on preregistered qualification exposure \(E_q\), the one-sided upper rate limit is

\[
\lambda_U
=
\frac{F^{-1}_{\Gamma(n+1,1)}(0.975)}{E_q}.
\]

The proposed procedure assigns:

- 2.5% error allowance to estimating the rate.
- 2.5% to future workload overrun.

Promotion requires

\[
\lambda_U\le\lambda_{\max}(\alpha_{\rm run}=0.025).
\]

With zero qualification events,

\[
\lambda_U=\frac{3.688879}{E_q}.
\]

For the 15,000 cm² independent-arrival scenario, that requires approximately **1,186 cm² of representative, independently audited zero-event evidence**.

Under the conservative bounded-five-job cluster model, zero observed cluster centers require approximately **11,499 cm²** to establish the corresponding rate gate.

Those areas are consequential. They cannot be obtained by processing data with the same potentially failing automation and calling its lack of alerts ground truth.

Qualification also consumes time. If a PHerc0211 subset is audited and reused, its actual inspection, repair, and reverification belong in \(T_0\); the remaining-work model applies to disjoint unaudited area. Repeatedly inspecting the same region does not create new independent evidence.

### What your supplied benchmark proves—and does not prove

Your 34-second ARAP and 97-second stitcher results support integration and further qualification. They do not measure the full target’s human intervention distribution.

Even if “0/6 wrong-wrap joins” were six independent representative trials, zero failures would leave a one-sided 95% upper failure probability of

\[
1-0.05^{1/6}=39.3\%.
\]

An adversarial six-case demonstration is useful for detecting mechanisms and regressions. It cannot certify the required rare-event rate.

## 4. The engineering KPI for January–March

The leading geometry constraint to qualify is **unattended sheet identity and continuation through difficult contacts**.

For the illustrative 15,000 cm², 1 cm²-panel case:

\[
N_p=15{,}000,\qquad N_s=29{,}750.
\]

Reviewing every seam for six seconds costs

\[
29{,}750\times0.1=2{,}975\ {\rm person\!-\!minutes},
\]

before initialization, repairs, exports, or other QA.

With 120 minutes already allocated, the remaining average allowance is only **0.726 seconds per seam** if every seam receives attention.

That proves the blanket-review policy is infeasible under these assumptions. It does not prove that every named tool currently follows that policy.

The actionable KPI is:

> **Upper-confidence complete intervention workload per 100 cm², including false alarms, rework, reverification, and clustered severe repairs, while maintaining quality and coverage.**

If all jobs were seam-related, the independent-arrival example implies at least **99.843% unattended completion**; the bounded-cluster example implies approximately **99.919%**. Non-seam work tightens those requirements.

The proposed system response is a global winding/continuation graph that:

- Enforces consistent winding assignments.
- Uses native geometry and fiber evidence.
- Vetoes bridges across real tears.
- Groups ambiguity into connected regions.
- Lets one human constraint trigger global refitting and automatic reverification.

The official winding documentation supports this direction, while explicitly leaving the minimum necessary evidence for a given scroll unknown.

The full prize success event still includes coverage, acceptable column geometry, and per-column legibility. Low intervention counts achieved by missing errors or abandoning difficult regions do not satisfy it.

## 5. December 2026–June 2027 prize policy

A numerical global optimum cannot be inferred without win probabilities, competitor hazards, resource prices, and actual capacity. The report therefore provides the finite-horizon decision equation and a concrete, conditional allocation.

The replaceable resource scenario is:

- **180 CU total**.
- **280 generic development person-hours**.
- A separately accounted **480 person-minute target-input ceiling**.
- The **29.5 CU** algorithm experiment inside the total.
- A **7.5 CU negative title-search cap** inside the total.
- No active First Letters search while the admissible named target set is empty.

Generic development hours cannot conceal target-specific annotation, selection, repair, or reused constraints.

### Monthly decision gates

| Month | Main work | Go / Pivot / Kill gate |
|---|---|---|
| **December** | Entry A: related villa fixes; Entry B: vesuvius-antiwarp-grow; timing/provenance instrumentation; first 24 CU of the algorithm experiment | Release working tools early. Stop invalid provenance paths. Require usable native geometry before expanding training. |
| **January** | column_assembler + ARAP + global winding integration; finish the remaining 5.5 CU experiment allowance | Measure complete-job times and the actual seam graph. Kill the proposed ink mechanism if its preregistered gates fail. |
| **February** | Connected-region exception handling; close-wrap and tear challenges | Show that intervention workload falls at maintained quality. Stop negative Paris4 search at 7.5 cumulative CU. |
| **March** | Decisive Grand Prize feasibility assessment | Continue only with a justified workload bound and credible coverage/legibility path. Otherwise pivot to reusable tools and other admissible work. |
| **April** | Close coverage gaps; assemble columns; establish per-column evidence | Use a proposed 99% intermediate coverage gate, with the remaining area explicitly enumerated. This is not the final prize standard. |
| **May** | Freeze the method; qualification and full automated rehearsal | Target an upper workload forecast of 420 minutes, leaving 60 minutes practical reserve. In the six-minute independent model, this tightens the largest-area rate to **0.25315/100 cm²**. |
| **June** | Frozen run, logs, meshes, images, reproducibility package | Target submission on **June 23**, with buffer before the official deadline. |

### Branch A and Branch B

**Branch A:** use permitted public production models after provenance checks, while concentrating resources on geometry, contact handling, and whole-target performance. The public PHerc0211 success provides concrete evidence for native low-resolution inference with supervision transferred from other scrolls. It does not establish whole-scroll eight-hour feasibility.

**Branch B:** if a later clarification requires strict native-only scratch methods, audit every upstream dependency, including surface predictions. If the capped zero-label experiment fails and no other admissible reader is evidenced, pivot toward the geometry/tooling portfolio. Do not quietly reintroduce labels and call that success of the zero-label experiment.

The report includes an **unsent organizer clarification draft** covering unlabeled target pretraining, training/prediction overlap, aggregation of human input across attempts, and the distortion standard for intrinsically curved full-column meshes.

### Prize accounting

The two December entries do not represent two guaranteed $20,000 wins. The monthly top-contribution award is competitive, and the organizer has committed to continuing it through June 2027.

The Paris4 stop rule limits negative searching; it does not establish that a title is absent.

The official deadline is **June 25, 2027, 11:59 p.m. Pacific**, which is **June 26 at 2:59 a.m. EDT**. The internal June 23 target avoids using that final interval as planned development time.

## What was validated

I executed the numerical appendices, independently checked the projection contrast and its \(3\sigma^2\) variance, reconciled the 180 CU / 280-hour allocation, checked source references, and audited both documents for the permitted-scroll scope.

**No CT experiment or model training was performed in this turn.** Your geometry benchmarks remain clearly identified as user-reported measurements. The algorithm, operating budgets, and pass/kill thresholds remain proposed designs.

The resulting program has two concrete near-term tests: **whether paired physical observations reject adhesion at useful coverage, and whether complete intervention workload crosses the qualified rate threshold.** Those tests determine whether the remaining compute belongs in a PHerc0211 Grand Prize attempt or in the progress-prize tools that the same work can produce.

---

## Complete Unlinked Vesuvius Catalog (`[284]`–`[298]`, Read-Only Extract from `unlinked_complete.md`)

### Batch `unlinked_06` — Vesuvius Challenge (`[284]`–`[288]`, 2026-11-30)

### 2. Vesuvius Challenge / Herculaneum Scrolls (2026-11-30)

- **`[284]` `PHerc. Paris. 4 Target Map`** (2026-11-30, 64,301 B) — *Widget-state JSON report*: Static ChatGPT widget export containing a `PHerc. Paris. 4` (Scroll 1) *subscriptio*/*titulus* search target map ranking 7 physical zones (col. -1 immediately below final text through outer wraps/loose *sillybos*), analyzing metallic vs. carbon ink and top-margin loss, plus internal reasoning traces referencing a companion red-team review.
- **`[285]` `DEC_PRIZE_JUDGE_REDTEAM.md`** (2026-11-30, 53,216 B) — *December 2026 Progress Prize adversarial judge review*: Reviews proposed Entry A (A1/A2) and Entry B (VC3D controller) against `ScrollPrize/villa` (`17502fd`). Flags three immediate fixes: PR #2486 is already in the baseline, CT registration merged in PR #2505 (16 Nov 2026), and Volume Cartographer's GPL-3.0-or-later license precludes a "100% MIT" claim; also notes the live Google Form is still November 2026 and defines 4-arm ablations, physical surface metrics, and packaging gates.
- **`[286]` `PARIS4_PAPYROLOGY_TARGET_MAP.md`** (2026-11-30, 40,022 B) — *PHerc. Paris. 4 papyrological target map*: Search strategy for the $50,000 Scroll 1 Title Prize (deadline 25 June 2027) constrained to the public allowlist (`PHerc. 172, 139, 1667, 0846B, 0211, 0009B, 0814`). Prioritizes the recto terminal sheet right of col. -1 over beneath-column and flap zones, corrects Del Mastro/Ranocchia title denominators (106 final + 12 initial) and the 181.88 mm Z-span vs. 167.5 mm preserved height mismatch, and specifies dual-energy 78/137 keV and native 1.129 µm tests with zone stopping rules.
- **`[287]` `Pasted text.txt`** (2026-11-30, 13,001 B) — *Vesuvius ML & Computational Physics consultation prompt*: Details 3D phase-contrast micro-CT constraints (strict anti-pareidolia rule, 30.55M pixels across ~5 scrolls, 24+10 hard negatives, unseen `PHerc0846B` anchor) and four empirical walls (single-sided wrap-adhesion Z-dipole confounder, hard-negative calibration collapse, small-N-scrolls 3D/SSL-ViT transfer stall, and resolution/Z-jitter PSF shift), requesting solutions to Q1–Q6, an Anti-Hype Cut List, and a Top-3 Breakthrough Ladder.
- **`[288]` `DEC_LAUNCH_KIT.md`** (2026-11-30, 25,370 B; *tail truncated in source*) — *December 5–14, 2026 launch & submission kit*: Editorial submission drafts for Entries A and B restricted to the 8-scroll public allowlist, using explicit `[INSERT ...]` placeholders for unrun Colab/commit metadata, Discord `#ink-detection`/`#segmentation` posts, Google Form narratives, and Round-1 evidence conventions.

---

### Backfill `bf_unlinked_04` — Vesuvius Challenge (`[288]`–`[294]`, 2026-11-30)

- **[288] `DEC_LAUNCH_KIT.md`** (2026-11-30, 25370 B) — **Project/Domain:** Vesuvius Challenge (`ScrollPrize/villa` & `vesuvius-antiwarp-grow`).
  - December 5–14, 2026 release and Progress Prize submission kit restricted to eight allowlisted public scrolls (`PHerc0846B`, `PHerc0211`, `PHerc0139`, `PHerc0009B`, `PHerc0814`, `PHercParis4`, `PHerc1667`, `PHerc172`), containing Discord announcements and Google Form drafts for Entry A (PRs A1 cubic/1-pass Z resampling & A2 `make_label_zarrs.py` offset fix; 33/33 & 22/22 CPU tests) and Entry B (`vesuvius-antiwarp-grow` MIT orchestration around VC3D `17502fd`/`windcheck`/`flatboi`; 267/267 CPU tests).
  - Enforces unrun Colab placeholders (`[INSERT COLAB VALUE]`), explicit upstream license attribution, and per-PR `CONTRIBUTING.md` human-signoff prompts.

- **[289] `GRAND_PRIZE_8HR_ROADMAP.md`** (2026-11-30, 34174 B) — **Project/Domain:** Vesuvius Challenge (2027 `$1M` Grand Prize / Jan–Mar Progress Prizes).
  - Engineering roadmap targeting `PHerc0211` (`20250821151803`, June 25, 2027 deadline, `$800k` first prize) under strict gates: ≤8.0 h human input (6.0 h planned + 2.0 h reserve), full surviving recto, ≤1 isometric `tifxyz` per column, ≥70% character legibility, MIT code/VC3D compatibility, and zero rescan-derived weights (excluding `winding_model_9um`).
  - Prioritizes two bottlenecks—topology-aware column assembly (with a 3-week benchmark spec on `PHerc1667`) and winding-constraint reduction—paired with explicit failure/pivot rules and ties back to December's Entry A and Entry B deliverables.

- **[290] `Pasted text(1).txt`** (2026-11-30, 10255 B) — **Project/Domain:** Vesuvius Challenge (Technical Strategy, Biostatistics & Decision Analysis).
  - Structured prompt commissioning two deliverables: (1) an ecosystem-wide native-only checkpoint lineage census (`ScrollPrize/villa`, `HerculeX`, `FASP`, `Qualzz` AFV, `ScrollFiesta`, HuggingFace `reader-v3`/`argus-v3-ik-clean`), live competition check, and judge red-team of Entry A's Colab L4 GPU verification (`390.33 s`, `2,619.88 MiB` VRAM, `PHerc0139-w035` Dice `0.8648→0.9871`); and (2) an abstract Wave-13 blind-review statistical design plus a `PHerc. Paris. 4` `$50k` Title Prize Bayesian stopping model given `0%` S3 segmentation inside `R < 2.3 mm` (`65.5%` dense papyrus at `R = [0.8, 1.5) mm`).

- **[291] `GRAND_PRIZE_NATIVE_LINEAGE_AND_COMPETITION_CHECK.md`** (2026-11-30, 47499 B) — **Project/Domain:** Vesuvius Challenge (2027 Grand Prize Lineage & Competition Audit).
  - Deliverable 1 response auditing all 53 public `scrollprize` Hugging Face repos plus community pipelines (`HerculeX`, `FASP`, `Qualzz`, `ScrollFiesta`, `reader-v3`), concluding no fully certified downloadable pretrained native-only stack exists and correcting target eligibility (`PHerc0211` / `20250821151803` is listed; `PHerc1667` / `20231117161658` is not).
  - Provides live competition checks as of 2026-11-30 and a 5-point Entry A maintainer/judge red-team confirming the `reader-v3.pth` SHA-256 prefix (`ea405417...`) and clearing Entry A as an implementation-level PR without downstream retraining claims.

- **[292] `WAVE13_STATS_AND_PARIS4_STOPPING_RULES.md`** (2026-11-30, 41878 B) — **Project/Domain:** Vesuvius Challenge (Blind-Review Statistics & `PHercParis4` Stopping Rules).
  - Deliverable 2 response bounding prior blind-pack calibration (`0/108` → 95% exact binomial upper bound `2.7357%`; `0/4` adhesion HN → `52.7129%`), showing uniform `det = +1` pre-inference handedness repair incurs no new multiplicity penalty, and specifying a paired-half/sequential pack-splitting design so `0°`/`180°` axial twins never co-occur in one reader pack.
  - Formulates a 4-hypothesis Bayesian update and CU-bounded stopping rule (`core → outer → top`, proposed caps `3.0 / 2.0 / 2.0` CU) for the `PHercParis4` title search with a reproducible Python verification script.

- **[293] `CROSS_SCROLL_INK_BREAKTHROUGH_HYPOTHESES.md`** (2026-11-30, 38605 B) — **Project/Domain:** Vesuvius Challenge (Cross-Scroll Ink Detection Research).
  - Designs and ranks three falsifiable native-only experiments: H1 independent local-3D volumetric support × 384-px 2.5D context (rank #1, 28 CU cap, motivated by `-0.0132` error correlation and `102.36×` selectivity), H2 oriented sheet ownership with neighboring-interface negatives (rank #2, 28 CU), and H3 central-evidence invariance under controlled context occupancy (rank #3, 26 CU).
  - Explicitly retires failed lines (DinoVol v2, GRL/V-REx/GroupDRO, clDice, standalone 64² 3D U-Nets) and supplies compact PyTorch cores alongside `≥0.80` point / `≥0.70` 95%-lower-bound legibility gates.

- **[294] `NATIVE_ONLY_2027_GP_BOOTSTRAP_BLUEPRINT.md`** (2026-11-30, 44708 B) — **Project/Domain:** Vesuvius Challenge (2027 Native-Only Bootstrap Architecture).
  - Defines a native-only training blueprint targeting `PHerc0211` (`20250821151803`, `9.362 µm`, 113 keV ESRF) seeded solely from original 2023 Kaggle fragment IR masks and pinned legacy `PHercParis4` labels, transitively barring `2.4 µm`/`1.129 µm` rescans and rescan-derived intermediates.
  - Details exact `7.91 → 9.362 µm` physical resampling, native-CT self-supervision (MAE/VICReg pretext tasks), paired H1–H3 training, area learning curves, CU risk budgeting, and an organizer rule clarification.

---

### Backfill `bf_unlinked_05` — Vesuvius Challenge (`[295]`–`[296]`, 2026-12-01)

- **[295]** `CROSS_SCROLL_INK_BREAKTHROUGH_HYPOTHESES(1).md` | 2026-12-01 | 50105 B | Vesuvius Challenge / Cross-Scroll Ink Detection
  Preregistered experimental design (prepared 2026-11-30; no new training runs) proposing three strict-native, random-init pilots capped at 29 CU each: H1 (multiscale local-3D × mesoscopic-2.5D conjunction with a protected-core context intervention), H2 (target-sheet ownership via normal-origin covariance), and H3 (controlled acquisition-consistency training). Records empirical constraints and killed methods (handcrafted detectors, frozen DinoVol v2, GRL/V-REx/GroupDRO/Fishr, entropy TTA, clDice, scratch 64² 3D U-Nets), statistical bounds from 0/4 reader adhesion panels and 102.36× selectivity, frozen protocol/compute gates, and compact PyTorch reference cores.

- **[296]** `NATIVE_ONLY_2027_GP_BOOTSTRAP_BLUEPRINT(1).md` | 2026-12-01 | 41330 B | Vesuvius Challenge / 2027 Grand Prize Bootstrap (PHerc0211)
  Clean-lineage bootstrap blueprint targeting PHerc0211 volume `20250821151803` (9.362 µm, 113 keV, ESRF Grenoble) under 2027 Grand Prize rules and a strict internal ban on rescan ancestry in weights, masks, pseudo-labels, or teachers. Inventories verified native-only training corpora (admitting original 2023 Kaggle Fragments 1–3 and frozen native-era PHercParis4/PHerc172 artifacts), outlines a geometry-first + masked 3D slab SSL pipeline (28-CU comparison budget) with physical pitch/energy caveats and readiness gates, and drafts an unsent organizer clarification question regarding cross-scroll rescan-trained models (Reader V3, m7).

### Batch `unlinked_07` — Vesuvius Challenge (`[297]`–`[298]`, 2026-12-01)

- **`[297]` `PHYSICS_OF_9UM_INK_AND_ZERO_LABEL_BREAKTHROUGH.md`** — `2026-12-01` | `52,563 B` | **Vesuvius Challenge — Physics & Unlabeled Ink Detection Design**
  - Public-only research design (planning baseline Nov 30, 2026) analyzing 9.362 µm / 113 keV volumes (`PHerc0211` `20250821151803`, `PHerc0846B` `20250804142305`, `PHerc0814` `20250804134230`, plus `PHerc0009B` at 8.640 µm / 116 keV), computing wavelength (0.1097205 Å), Fresnel lengths (1.48–3.63 µm), MTF retention under 1.5-voxel FWHM Gaussian pre-pixel blur, phase retrieval, and quantum noise thresholds.
  - Excludes user-reported failed approaches (standalone handcrafted physics with $a_G=a_D=0$, frozen DinoVol v2 at `-0.1574`, GRL/V-REx/GroupDRO/Fishr, entropy-minimization TTA, clDice, 64×64 CNNs), proves non-identifiability between adhesion and ink deposits from CT observables alone, and defines the **Sheet Innovation Test** (geometry-conditioned nuisance projection without OCR, pseudo-labels, or language models) plus a preregistered falsification experiment capped at 29.5 metered CU with Appendix A numerical scripts.

- **`[298]` `PHerc0211_8HR_QUEUEING_PROOF_AND_PRIZE_PORTFOLIO.md`** — `2026-12-01` | `50,386 B` | **Vesuvius Challenge — Reconstruction Queueing & Prize Strategy**
  - Systems analysis (Dec 1, 2026–June 25, 2027 window; June 23 internal target) testing a 480-person-minute human labor cap for `PHerc0211` (`15,000 cm²` scenario, >=70% per-column legibility, isometric `tifxyz` per column): under 120 min fixed work and <=6 min per intervention, an independent Poisson model allows at most 46.660 jobs (0.31107 per 100 cm²) at a 2.5% overrun tail (tightening to 0.16040 per 100 cm² for clusters of <=5 jobs), equating to >=99.843% unattended seam completion over 29,750 illustrative seams.
  - Reviews user-supplied CPU benchmarks (SciPy MIT ARAP on `PHerc1667` in 34 s; 2×3 stitcher with 0/6 wrong-wrap joins in 97 s), distinguishes `reader-v3` (ink) from `m7` (surface), specifies a 95% qualification procedure and Jan–Mar KPIs, and maps the active prize portfolio (`PHerc0211` Grand Prize + `PHercParis4` Title + monthly tooling progress; noting `PHerc0211`/`PHerc0846B` First Letters are already awarded) across public-resource vs. native-only rule branches.
