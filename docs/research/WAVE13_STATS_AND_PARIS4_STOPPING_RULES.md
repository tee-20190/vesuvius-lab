# Wave-13 statistics and Paris 4 stopping rules

**Prepared November 30, 2026 (America/New_York).** This document separates an abstract blind-review protocol from a public-object title-search decision model. No unclaimed object is identified or inferred.

**Decisions:** retain `3+3` as a strict operational promotion gate; do not report an empirically established zero FPR. Correct physical handedness uniformly before inference. If both axial polarities are tested, prevent repeated-source exposure within reader histories and account for both opportunities. For the public title search, adopt a finite additional CU allocation with explicit priors, coverage and sensitivity assumptions; budget exhaustion does not establish physical title loss.

## Part I — Abstract blind-review architecture

Every candidate, anchor and source below is abstract. The supplied six-wave history and GPU/CT claims were not independently rerun. Numerical examples marked as assumptions are not observed rates, model performance, or identified posterior probabilities.

## 1. What the calibration establishes

The supplied 0/108 negatives and 0/4 active adhesion hard negatives are zero observed rates at the score threshold ≥2. They do not establish a true FPR of zero or independence of reader errors. Four known positive anchors scoring 3 in every prior wave is a useful capacity check on those anchors, not sensitivity on new difficult material.

If n denotes independent, exchangeable negative trial units of the same prespecified event, the one-sided 95% exact binomial upper bound after zero events solves (1-u)^n=0.05, hence u=1−0.05^(1/n):

| Calibration record | Observed rate | One-sided 95% upper bound | One-sided 99% upper bound |
|---|---:|---:|---:|
| 0/108 | 0% | 2.7357% | 4.1744% |
| 0/4 | 0% | 52.7129% | 68.3772% |

[NIST exact-binomial confidence limits](https://www.itl.nist.gov/div898/software/dataplot/refman2/auxillar/exacbino.htm) supports the inversion used here. Do not use a Wald standard error of zero.

The trial unit is currently unspecified: unique negative crop, individual reader rating, paired-reader gate, or repeated exposure. Create a ledger containing unique source ROI, derivative group, wave, preprocessing version, reader family, independent session ID, rating, and control stratum. A crop shown six times is not automatically six independent negative trials; two ratings of one crop are not two independent image trials. Spatially adjacent crops may share artifacts. The active-HN stratum cannot be diluted by pooling many easy shuffled tiles; 0/4 is especially weak evidence about the adhesion failure mode.

For the same population and preprocessing, score 3 is contained in score ≥2, so its probability cannot exceed the latter's. But the supplied ≥2 denominator cannot simply be squared to obtain a two-reader 3+3 FPR. An exact-binomial confidence limit is neither a posterior probability nor an automatic candidate-level p-value. The geometry repair changes the evaluated pipeline: retain old calibration as historical, run a frozen bridge panel and fresh matched controls before treating it as transferable.

## 2. Mirror-handedness repair

Define the physical frame B=[t_u,t_v,n] in consistent physical units and require the intended sheet normal plus (t_u×t_v)·n>0. The normalized orthonormal frame has determinant +1; an unnormalized frame needs positive determinant, not a numerically unit determinant. Do not flip the physical normal arbitrarily merely to make the sign positive. A deterministic correction made from geometry, committed before new candidate scores, followed by retirement of the erroneous branch, introduces no additional choice between two valid analyses. It does not by itself require a factor-of-two penalty.

This does not erase previous exploratory selection. If a lead was chosen using mirrored results, the selection history remains; confirm on an untouched spatial region or use a selection-aware confirmatory plan. If the investigator considers both old and repaired pipelines and accepts whichever looks better, both opportunities belong to the multiplicity family.

Apply the repair to raw extraction/volume coordinates before inference, not merely to the final bitmap. An arbitrary CNN need not commute with reflection. Propagate the same mapping to coordinates, normals, depth convention, masks, labels, and prediction projection. Archive a geometry-only orientation manifest and invariant check before any reading.

All positive anchors, `control_adhesion_hn` decoys, reversed-depth controls, and shuffled negatives receive the same class-independent correction. Apply the canonical physical frame correction first; a deliberate reversed-depth control is then an array-order perturbation, and must not be automatically “repaired” back into the forward candidate branch. For reversed depth, first obtain the corrected physical stack and then apply the preregistered depth reversal; preserve in-plane orientation, validity mask, normalization, and display. For shuffle controls, use distinct non-candidate corrected sources and one frozen tile size/permutation scheme. Never shuffle candidate tiles into a control visible to that candidate's readers.

Reverify that the three adhesion decoys still fire after correction. Keep their before/after status. If replacements are required, select them from a predeclared negative-only pool using a frozen activity rule before candidate reading; do not choose easy decoys after seeing candidate scores. Preserve the same-source-material negative stratum without identifying it to readers. If a control lacks defensible negative ground truth, describe it as a stress control rather than certain absence of text.

## 3. Axial polarity and exact multiplicity

A 180° rotation is proper, with determinant +1. Handedness/chirality alone need not determine axial up/down polarity. Case 1 applies only when independent physical geometry or landmarks uniquely determine orientation before ink/model scores are seen. One registered orientation then adds no orientation multiplicity; other false-positive risk and multiplicity remain.

In Case 2 let A_o be the event that the full calibrated two-reader procedure accepts a null candidate at orientation o, including 3+3. Let q_o=P(A_o). Acceptance of either orientation has exactly:

$$
\mathrm{FWER}_2=P(A_0\cup A_{180})=q_0+q_{180}-P(A_0\cap A_{180}).
$$

Under independent orientation-acceptance events:

$$
\mathrm{FWER}_2=1-(1-q_0)(1-q_{180});\quad q_0=q_{180}=q\Longrightarrow 2q-q^2.
$$

With unrestricted dependence:

$$
\max(q_0,q_{180})\le\mathrm{FWER}_2\le\min(1,q_0+q_{180}).
$$

For equal q and orientation-event Bernoulli correlation rho_O:

$$
P(A_0\cap A_{180})=q^2+\rho_O q(1-q),\quad\mathrm{FWER}_2=2q-q^2-\rho_Oq(1-q).
$$

For q≤1/2, allowable rho_O ranges from −q/(1−q) to 1. Perfect positive correlation gives q; independence gives 2q−q²; disjoint errors give 2q. Do not assume positive correlation from visual similarity, especially after separate inference.

Reader correlation is separate. Let E_ro mean reader r gives 3 to a null candidate at orientation o. For marginal errors p_1o,p_2o and Bernoulli correlation rho_R,o:

$$
P(E_{1o}\cap E_{2o}) = p_{1o}p_{2o}+\rho_{R,o}\sqrt{p_{1o}(1-p_{1o})p_{2o}(1-p_{2o})}.
$$

Call this raw joint-score probability g_o. For equal p, g=p²+rho_R p(1−p); with independent readers g=p². Generally max(0,p_1+p_2−1)≤g≤min(p_1,p_2). The full procedure q_o=P(valid pack AND joint score gate) is at most g_o when invalid packs count as non-promotions; equality requires no additional rejection by the validity gate. Estimating risk only among valid packs instead requires the corresponding conditional distribution. Different model families and isolated histories reduce communication leakage, but do not prove statistical independence.

Illustration only: assume p=1% at score 3 per reader and no additional rejection by pack-validity gates, so q=g. These are assumed score-error scenarios, not estimates from the historical ledger.

| Reader-error correlation | Single-orientation 3+3 FPR | Two-orientation FPR if orientation events independent | Worst-case two-orientation bound |
|---:|---:|---:|---:|
| 0 | 0.0100% | 0.019999% | 0.0200% |
| 0.5 | 0.5050% | 1.007450% | 1.0100% |
| 1 | 1.0000% | 1.9900% | 2.0000% |

Current data identify neither the p's nor either correlation. The exact numeric Wave-13 FWER is UNVERIFIED. Pairwise reader correlations need not specify the full four-event distribution; orientation-event correlation is a separate joint parameter.

For L leads and at most two orientations each, the arbitrary-dependence bound is the sum of all 2L q_lo, capped at 1. Only under mutual independence is FWER=1−product(1−q_lo). Investigated crops, tuned variants, rescue waves, and post-selection repeats that may produce the same claimed discovery belong in the ledger. A wave number does not reset selection history.

## 4. Why same-pack twins expose the blind

For display rotations, I_180(u,v)=I_0(W−1−u,H−1−v); applying the rotation again recovers the first image. Geometry, texture, and relative feature layout expose common source identity despite random IDs. A reader can reconcile the pair, infer repeated candidate status when controls are not similarly duplicated, and let one judgement influence the other.

If each orientation is transformed before its own separate inference run, CNN non-equivariance may prevent pixel-perfect equality. Rotating a single completed prediction afterward still produces an exact display twin. Shared physical texture can still disclose identity. Universal immediate recognition cannot be proved; the rigorous finding is that the design exposes correspondence and invalidates a claim that repeated-source identity is concealed. Random order or filenames do not remove it.

## 5. Clean paired-half protocol

1. Freeze candidate identities, crops, reader families, geometry, contrast scale, rubric, two-orientation eligibility, controls, random seed, and decision rule before reading. The curator alone holds source-to-panel mapping. Readers get no score history, target names, analyst preference, or annotated model maps.
2. Create A and B with one orientation of each lead in each. Counterbalance multiple leads with a balanced random bit b_l: A gets b_l, B gets 1−b_l. For one lead use a frozen coin draw. Do not assign the visually preferred version to A.
3. A concrete 24-panel pack is four anchors, three active HNs, four reversed-depth controls, four shuffled controls from non-candidate sources, and nine distinct lead panels. Replace unused lead slots with prespecified unique-source negatives to keep 22–26 panels. Do not present overlapping crops as independent leads. Preserve all four anchors and three HNs in each half.
4. Every derivative of a source ROI—opposite orientation, depth-reversed sibling, alternate normal, or shuffle sibling—belongs to a source group. A reader history gets at most one member of any group. Controls may be texture/size/model-activity matched without showing a candidate's sibling to its readers. If exact same-ROI reversed controls are mandatory, route them to additional isolated sessions/readers; two packs alone cannot house every sibling without linkage.
5. Use two independent families for A and again for B, without image/history access across halves. With exactly two fixed human readers, testing both orientations with 3+3 each and zero repeated-source exposure is impossible. Four fresh humans, two per half, are needed. One orientation per original reader gives only one score per orientation, not 3+3.
6. For model readers, use fresh stateless contexts for each family and half: shared-memory retrieval disabled, no prior images/IDs, no messages from paired sessions, frozen prompts. This prevents contextual cross-comparison, not correlated model errors. A new chat is insufficient if prior-image retrieval remains enabled.
7. Each half retains full calibration. Use a frozen anchor bank whose behavior under actual corrected rendering/orientation is established independently. If an arm makes anchors unreadable, the old 4/4 record does not calibrate it. Do not repair candidate presentation opportunistically after reading.
8. Readers seal scores and optional literal glyph observations before discussion. Use the predeclared validity rule in each half: all four positive anchors score 3 in both readers; no active HN or negative control scores ≥2 in either reader. This is a proposed strict validity gate; it does not itself establish an FWER. Control failure is not a fresh chance to redesign and repeatedly retry the same lead. Report invalidations separately and keep their history.
9. Pair sealed results only at the curator. If two orientations were preregistered, the lead-level rule is: promote iff at least one registered orientation independently achieves 3+3 with valid calibration; otherwise HARD KILL. Never combine one reader's 3 at one orientation with the other's 3 at the other. If a one-orientation one-shot rule is already binding, select using geometry or an outcome-independent random choice and kill a failed lead; the other orientation is exploratory, not a free rescue.

| Each independently read half | Panel count | Exposure constraint |
|---|---:|---|
| Known-answer positive anchors | 4 | Same documented transform policy and legibility difficulty; no candidate-identifying metadata. |
| Active `control_adhesion_hn` | 3 | Include one source-matched hard negative; select by a frozen model-activity rule. |
| Reversed-depth controls | 4 | Corrected base frame, then deliberate depth reversal; matched source strata without visible candidate siblings. |
| Non-candidate shuffled controls | 4 | Freeze tile size, permutation seed, valid mask and grayscale pipeline. |
| Distinct candidate slots / unused-slot negatives | 9 | One version of each independent lead per half; for a single follow-up use eight unique-source filler negatives. |
| **Total** | **24** | Both reader families independently score every panel in their assigned half. |

The count is a protocol choice within the requested 22–26 range, not a claim that nine independent new leads exist. Rotate/counterbalance controls and anchors under the same predeclared orientation design; control-class-specific crops, contrast or display rotation can reveal identities. Reference-panel recognition is useful for calibration but does not establish candidate blinding or new-material sensitivity.

Historical calibration need not be split mechanically into 54/54 because the new packs are split; it remains one descriptive ledger. Reuse does not increase independent n. Estimate pair performance from paired negative outcomes and retain HN stratification. For formal calibration, a crop-level statistic T=max_o min(score_1o,score_2o) can be calibrated on negative source ROIs processed through the entire identical two-orientation selection-and-reading pipeline, retaining orientation dependence. It requires exchangeable null sources without a candidate-selection advantage; four HNs cannot establish that tail.

## 6. Sequential alternative and error budget

Preregister order and allocate the full candidate budget before reading. Test orientation one with a fresh two-family pair. If it passes, stop. If it fails, orientation two can be tested only under the already-registered two-orientation plan, with a fresh pair/history and preassigned budget. Stop-on-success saves work but accepts the same union of events.

A failure-triggered second chance is not the statistical fixed-sequence method that permits full-alpha testing only after earlier success. [FDA guidance on multiple endpoints](https://www.fda.gov/media/162416/download) (October 2022) describes prospective allocation, Bonferroni and fixed-sequence methods. Only the mathematical distinction is used here; no clinical regulatory requirement is being imposed on this analysis.

Planning example: campaign alpha=1%; allocate alpha_l across all leads so sum alpha_l≤1%. For an ambiguous lead allocate alpha_l/2 per orientation. For one lead require a valid procedure with null acceptance ≤0.005 per orientation, or valid p-values ≤0.005. With nine ambiguous leads sharing a 1% campaign budget equally, the corresponding bound is 0.01/18 ≈ 0.0005556 per orientation. Strict 3+3 alone does not establish either.

Under iid exchangeable joint negative trials with zero events, n≥ceil[log(0.05)/log(0.995)]=598 is needed for a one-sided 95% upper bound of 0.5% for one orientation. To give two separate upper bounds joint confidence ≥95%, use 97.5% one-sided bounds each: 736 zero-event trials per orientation. Alternatively calibrate the entire two-orientation union event directly: 299 independent zero-event null source units yields a one-sided 95% upper bound below 1%. A 95% confidence statement about an error probability is not a guarantee that a candidate test has 1% FWER; confidence-bound failure and multiplicity in estimated calibration also need accounting. These confidence guarantees do not make FWER known; assumptions remain. They illustrate the evidence gap rather than recommending redundant panels.

Keep 3+3 as an operational triage gate with population FPR UNVERIFIED, retain controls and selection history, and require fresh independent physical/textual confirmation before interpreting promotion as a discovery.


## Part II — PHercParis4 title search and stopping decision

### 7. What is observed, what is supplied, and what remains unknown

The public title prize is **$50,000** and allows the published scans, including the finer scans; the native-only Grand Prize policy in the companion report is not imposed on this title search. The public catalog confirms the scan families and reports that the expected title region has not shown detectable ink and that upper rows are missing. [Prize page](https://scrollprize.org/prizes) · [PHercParis4 catalog](https://scrollprize.org/data_browser/PHercParis4)

The following detailed evidence comes from the prompt. It was not independently reconstructed from CT or S3 objects in this audit. Its status is **SUPPLIED_MEASUREMENT; independent verification UNVERIFIED**. This distinction does not discard the evidence; it prevents representing a supplied result as a fresh replication.

| Evidence | Use in the decision model | Limit |
|---|---|---|
| No metallic rubrica signal in 74/110 keV overview and 78/137 keV core slab `Z[42128:48770]` | Evidence against a title detectable by those particular metallic-contrast examinations. | Sensitivity to thin, weak, nonmetallic or differently composed title ink is unknown; these are correlated observations of one object. |
| Carbon-title negative on `5753_-4..-7` in the upper interval `Z[42128:75784]`, reported `dz=6.3–81.6 mm` | Negative on the actual supported mesh area and detection method. | A Z range alone is not a surface-coverage mask; clipped tips and unsegmented radii remain untested. |
| Running lower-half job: `Z[0:42128]`, `5753_-4..-7`, `w010-027` tail, plus 2.258 µm micro-topography on `5753_-4..-6` | Bank its result only if the job completes, passes coverage/quality checks, **and is negative**. | Completion does not imply a negative result. All calculations below are conditional on a valid negative outcome; any credible positive enters confirmation. |
| No S3 segmentation inside `R<2.3 mm`; supplied families begin outside the proposed innermost windings | Establishes a segmentation coverage gap if the inventory and geometric mask are correct. | File names alone do not identify physical winding number; trace topology and the centreline need checking. |
| 65.5% dense papyrus in `R=[0.8,1.5) mm`, at `Z=50,000`, `dz=61.9 mm` | A useful geometry feasibility observation: the gap is not simply an empty central cavity at that slice. | It is not a 65.5% probability of a title, a three-dimensional surface-coverage estimate, or a calibrated likelihood ratio for title presence. |
| Proposed central title band `47.5–72.5 mm`, overlapping 1.129 µm and 137 keV acquisitions | An anatomically motivated location for the first core feasibility patch, conditional on correct registration. | The exact numerical band and its attribution to Del Mastro were **UNVERIFIED** in the authoritative sources inspected. Treat them as supplied targeting assumptions, not a confirmed quotation or statistical prior. |
| `gen-19` adds `w130..135` and `outer_shell`; proposed outer target includes `w128..135` | A distinct unsurveyed outer/verso opportunity. | Confirm which of `w128..129` already had equivalent coverage. Credit only genuinely new area; verify both sides and physical ordering. |
| Top `0–7.3 mm`, reported `Z[72729..75784]`, is missing from the inner meshes | A surviving-data clipping gap potentially recoverable by extending meshes. | This is different from the physically absent upper margin. Exact 2–7 cm loss is supplied, not independently measured here. |

Published papyrological context supports looking near the end of the roll and, in some cases, below a short final text column, but it does not supply a numerical probability for the proposed central band. [Official title-search announcement](https://scrollprize.substack.com/p/30k-first-title-prize)

Before spending GPU CU, produce a **physical coverage ledger**: world coordinates, base scan ID, affine/deformation map, radial centreline by Z, mesh support, side of sheet, winding adjacency, valid mask, and deduplicated area. Do not carry the same numerical Z index between 78 keV, 137 keV and 1.129 µm scans without its registration. Reconcile the supplied upper-search `dz` range with the reported top clipping gap using that ledger.

The 2.258 µm micro-topography pitch is consistent arithmetically with twice 1.129 µm, but it does not change that acquisition's base voxel size. Upstream [villa #2717](https://github.com/ScrollPrize/villa/pull/2717) now guards passing a pyramid-level pitch as the level-0 `--voxel-size`; check the running job's coordinate metadata before interpreting its coverage. This is a validation requirement, not a claim that the job was misconfigured.

### 8. Make the four hypotheses actually exclusive

As originally stated, core/outer/top locations overlap: a core title can also occupy the top axial band. Multiple title inscriptions could survive in different locations. A four-way probability table therefore needs an explicit model, rather than simply summing overlapping location probabilities.

For the calculation below, assume **at most one qualifying, recoverable title inscription**, with a fixed anchor point assigned before inspecting ink. Use this partition:

| State | Exclusive meaning |
|---|---|
| H1 — core | Anchor lies at `R<2.3 mm`, at any surviving height. This gets priority over the top-band definition. `w001..w009` is the supplied working label, not verified topology. |
| H2 — outer | Anchor lies on the specified outer wraps/outer shell, outside H1, at any surviving height. Top portions of those wraps remain H2. |
| H3 — top remainder | Anchor lies in surviving top `0–7.3 mm`, outside H1 and H2. |
| H4 — unrecoverable | No qualifying title survives within recoverable reach: physical loss or destruction, or signal below the explicitly fixed methods' recoverable SNR. |

H4 does **not** distinguish physical loss from method-dependent illegibility. A different future assay could change the latter.

There is also a missing possibility: **HR**, a recoverable title in previously searched body area that the existing assays missed, or another unmodeled location. The requested four-state calculation is **conditional on HR being absent**. If HR has probability r after the current evidence, the unconditional recoverable-title probability is `r + (1−r) × P(H1∨H2∨H3 | no HR)`. Do not quietly assign this omitted probability to physical loss.

If multiple qualifying inscriptions may coexist, use the eight presence/absence combinations across the three disjoint locations (plus any nuisance states) and specify cross-test detection probabilities. The diagonal four-state likelihood calculation below is not valid for that broader model.

### 9. Explicit Bayesian update

Let N denote all banked negatives, including the running job only if it finishes as a valid negative. Let D denote the newly established dense, unsegmented core. For prior π, joint negative likelihood L and geometry likelihood factor B,

$$
P(H_i\mid N,D)=\frac{\pi_i L_i B_i}{\sum_{j=1}^{4}\pi_j L_j B_j}.
$$

**The supplied data do not identify π, L or B numerically.** The numbers below are transparent analyst-assigned sensitivity scenarios, not empirically estimated posteriors or invented historical frequencies.

#### 9.1 Two priors and the banked-negative likelihood

| State | Optimistic prior | Conservative prior | Assumed joint `P(N | H)` |
|---|---:|---:|---:|
| H1 core | 45% | 15% | 0.95 |
| H2 outer | 20% | 10% | 0.95 |
| H3 top remainder | 10% | 5% | 0.95 |
| H4 unrecoverable | 25% | 70% | 1.00 |

The first prior assigns 75% to a recoverable residual title; the second assigns 30%. Both already give the core the largest share among surviving locations. They express a plausible range of strategic beliefs, **not an elicitation from you or a measured distribution**.

For the base case, the carbon-search likelihood for each unobserved gap is 1: no coverage means no evidence against that gap. The common 0.95 is an **assumed joint 5% effective detection probability from the metallic examination**, for example a hypothetical 10% chance of a metal-detectable title composition multiplied by 50% combined sensitivity at its location. Neither factor has been measured here. This is a deliberately weak negative likelihood, used once; do not multiply it for every energy, mesh or rendering of the same material.

H4 has `P(N|H4)=1` under the simplifying assumption that the event means no verified qualifying title, not no arbitrary model firing. If the assay includes false “verified” detections, its specificity must also enter this row.

The negative likelihood ratio relative to H4 is therefore **0.95** for each surviving state. With zero justified assay sensitivity, replace 0.95 by 1; the negatives would then leave these location odds unchanged. Even 20% effective sensitivity, `L=0.80`, only changes total residual survival to **70.5882% optimistic / 25.5319% conservative** under these priors. Missing segmentation prevents strong negative updates.

#### 9.2 The core discovery does not have an identified title likelihood ratio

**Base case: `B=(1,1,1,1)`.** Dense papyrus can be present whether a title survives or was lost. Without estimates of `P(D|H1)` and `P(D|H4)`, the occupancy measurement justifies prioritizing a feasibility test, but not inventing an evidential multiplier. Reassessing segmentation feasibility may change expected detection sensitivity or cost even when the title-presence Bayes factor is 1.

Under that base case:

| State | Optimistic posterior after N,D | Conservative posterior after N,D |
|---|---:|---:|
| H1 core | **44.4156%** | **14.4670%** |
| H2 outer | 19.7403% | 9.6447% |
| H3 top remainder | 9.8701% | 4.8223% |
| H4 unrecoverable | 25.9740% | 71.0660% |
| **Any of H1–H3** | **74.0260%** | **28.9340%** |

For example, the optimistic core value is `.45 × .95 / (.75 × .95 + .25) = .4441558442`.

As an explicitly **unverified sensitivity scenario**, suppose the core discovery were twice as likely under H1 as under each other state: `B=(2,1,1,1)`. This is a likelihood-ratio assumption, not a probability of 2. It gives:

| State | Optimistic, assumed core BF=2 | Conservative, assumed core BF=2 |
|---|---:|---:|
| H1 core | 61.5108% | 25.2772% |
| H2 outer | 13.6691% | 8.4257% |
| H3 top remainder | 6.8345% | 4.2129% |
| H4 unrecoverable | 17.9856% | 62.0843% |

These differences expose the uncertainty; they are not a basis for reporting a single high-confidence probability that the title is in the core. Do not apply BF=2 if the selected prior already incorporated the same discovery, which would count it twice.

### 10. What three further negatives would mean

For an adequate targeted search, define `s_i = P(verified detection | H_i, prior evidence, completed coverage)`. It includes segmentation accessibility, preservation, ink contrast, rendering, model behavior and confirmation—not merely classifier accuracy on convenient anchors.

For a new negative in region k, use:

$$
p'_k=\frac{p_k(1-s_k)}{1-p_ks_k},\qquad
p'_j=\frac{p_j}{1-p_ks_k}\quad(j\ne k).
$$

This diagonal likelihood assumes the test is confined to its exclusive cell, with no false verified detections and one qualifying inscription. Cross-boundary observations require a full likelihood matrix.

**Illustrative adequate-test sensitivities: `s=(0.80,0.75,0.80)`**, with BF=1. They are planning assumptions, not demonstrated capabilities of a CU-limited job.

| Evidence stage | Optimistic H1/H2/H3/H4 (%) | Conservative H1/H2/H3/H4 (%) |
|---|---|---|
| Banked N,D | 44.4156 / 19.7403 / 9.8701 / 25.9740 | 14.4670 / 9.6447 / 4.8223 / 71.0660 |
| Additional adequate core negative | 13.7792 / 30.6205 / 15.3102 / 40.2901 | 3.2721 / 10.9070 / 5.4535 / 80.3674 |
| Then adequate outer negative | 17.8870 / 9.9372 / 19.8745 / 52.3013 | 3.5636 / 2.9697 / 5.9394 / 87.5274 |
| Then adequate top-remainder negative | **21.2687 / 11.8159 / 4.7264 / 62.1891** | **3.7414 / 3.1178 / 1.2471 / 91.8937** |

The relative probability of a previously tested location can increase after other locations fail; that is normal renormalization, not new positive evidence. After all three negatives, residual recoverable-title probability remains **37.8109% optimistic / 8.1063% conservative**. Under the optional BF=2 scenario those totals are **48.7179% / 11.4204%**.

A failed or partial segmentation attempt is **not** an 80%-sensitive negative. Assign it likelihood 1 until sensitivity for the actual covered area is defensible. Repeating identical deterministic inference on identical inputs has no new detection opportunity; do not multiply `(1−s)` for repeated views of the same failed assay.

Thus the available evidence cannot justify a declaration that PHercParis4 is physically exhausted, even after the proposed searches. It can justify exhausting a predefined method and compute allocation.

### 11. CU-bounded action order

#### 11.1 Correct ordering criterion

For region i, let p_i be its current posterior, s_i the incremental probability that the proposed completed test would detect a title there, and c_i its expected **additional CU**. If only one test can succeed, success stops the search, and fixed costs/sensitivities apply, order by:

$$
\text{discovery yield per CU}_i=\frac{p_i s_i}{c_i}.
$$

Proof for two actions: expected costs for `i then j` and `j then i` are `c_i+(1−p_i s_i)c_j` and `c_j+(1−p_j s_j)c_i`; the first is smaller iff `p_i s_i/c_i ≥ p_j s_j/c_j`. Shared setup is counted once. With cross-test learning, different prize value, multi-location titles or complex stopping, use the corresponding expected-utility calculation instead.

**No unconditional optimal order follows from occupancy alone.** Actual segmentation costs, detection sensitivities and current Colab burn are missing. A cheap top extension can rationally precede an expensive core reconstruction.

#### 11.2 Concrete proposed policy: core → outer → top, subject to one measured-cost gate

Adopt a new-work cap of **10 CU maximum**, separate from sunk expenditure and the currently running job: **0.5 CU setup/pilot, 3 CU core, 2 CU outer, 2 CU top, and 2.5 CU reserved only for confirming a positive lead.** These are proposed resource ceilings, not observed costs or a promise to obtain adequate coverage within them. If the available uncommitted balance is below 10 CU, reduce the project cap to that balance and rerank affordable adequate actions; never assume the missing balance or buy compute automatically.

Using the illustrative sensitivities above and costs `(3,2,2)`:

| Proposed action | CU ceiling / planning cost | Assumed sensitivity if adequate | Optimistic detection probability per CU | Conservative detection probability per CU |
|---|---:|---:|---:|---:|
| **1. Core H1** | 3 | 0.80 | 11.8442% | 3.8579% |
| **2. Outer H2** | 2 | 0.75 | 7.4026% | 3.6168% |
| **3. Top remainder H3** | 2 | 0.80 | 3.9481% | 1.9289% |

This gives the requested order under both stated scenarios. Its weakest comparison is conservative core versus outer: the margin is only **6.67%**. Preserve that order only if the pilot estimates satisfy the conservative breakpoints:

`c_core/c_outer < 1.6`, `c_core/c_top < 3`, and `c_outer/c_top < 1.875`, with the same assumed sensitivities. Equality permits a predeclared cheap-first tie break. If sensitivities change, recompute the ratios. A top test costing 0.5 CU instead of 2 CU would move to the front under the conservative scenario; denying that would not be disciplined optimization.

The 0.5 CU pilot is for geometry feasibility, coverage estimates, measured burn and transfer/setup validation. Use CPU inspection wherever practical. If a pilot also produces a readable search result, it is a real assay and must enter the evidence and selection ledger.

**Core:** first establish a native geometric patch through the dense annulus near supplied `Z=50,000`, using the physically registered higher-resolution data allowed for this prize. Confirm sheet continuity and winding connectivity before extending across the proposed title band and other surviving heights. Neither a dense slice nor nominal winding filenames substitute for a reconstructed surface.

**Outer:** examine verified new portions of `w128..135` and `outer_shell`, including the relevant verso if physically supported. Deduplicate previous meshes and inspect whether faces are attached, lost, occluded or inaccessible; do not spend the cap re-rendering already equivalent area.

**Top remainder:** extend/clamp meshes to the surviving top `0–7.3 mm` outside the first two cells. Report missing tissue separately from clipped or invalid render pixels. This pass cannot recover a physically absent 2–7 cm margin.

For each action, require a predeclared coverage target—**proposed policy: at least 95% of its mapped, physically present target area**, with invalid/unreachable area quantified—and a matched positive-reference check in the actual scan/protocol before calling a negative “adequate.” The 95% floor does not by itself prove 80% sensitivity: ink and preservation may differ. If the cap prevents adequate coverage, record `INCOMPLETE_COVERAGE`, retain the unsearched probability, and stop that action.

### 12. Expected value and exact stopping trigger

Let V be the value of a confirmed recoverable title conditional on discovery, including the chance of qualifying, remaining first to claim, and eventual acceptance. Use:

$$
V=50{,}000\,w+V_{\mathrm{scientific}},\qquad
\Delta EV(a)=V\left[(1-r)\sum_i p_i d_{ai}+r d_{aR}\right]-\lambda c_a-k_a.
$$

Here r is the current probability of the omitted HR state, p_i are the four-state probabilities conditional on no HR, and d_aR is the action’s detection probability under HR. The parameter w is the conditional probability of the award given discovery, `d_ai` is **incremental** detection probability for a new action under state i, λ is the opportunity value of a CU allocated to competing work plus its resource cost, and k is any additional human/verification cost. Unknown r and d_aR prevent a robust global economic-exhaustion claim; the separate CU cap remains enforceable. None is estimated by the supplied L4 runtime. The $1M Grand Prize pool is not a guaranteed alternative payout per GPU hour; use the actual marginal alternative project value.

If the comparison is limited to the no-HR model, one region and k=0, continue only when `p_i s_i/c_i > λ/V`. This makes the stopping threshold explicit rather than using a vague “try a few more runs.”

**Worked policy example, all ASSUMPTIONS, conditional on r=0:** w=0.25, scientific value=0, and λ=$100 of expected opportunity value per CU give V=$12,500 and the threshold **0.008 = 0.8% incremental discovery probability per CU**. The $100 is not a Colab price or a forecast of prize earnings. The first three actions in the table clear this illustrative threshold in both scenarios.

After all three adequate negatives, a genuinely new 1-CU assay with at most 1% conditional incremental sensitivity across the remaining recoverable states would have discovery probability at most **0.3781%** under the optimistic BF=1 scenario, or **0.4872%** even under optimistic BF=2. Its expected prize value would be at most about **$47.26 / $60.90**, below the assumed $100 opportunity cost. This supports stopping **only if that 1% upper bound is defensible**. Do not invent the bound for an untried segmentation method; an unsegmented gap may have much higher remaining value.

Adopt the following exact operational rule:

1. **Positive route:** if a registered search produces a lead meeting the abstract `3+3` gate with valid controls and physical support, stop blind negative sweeping and use at most the 2.5 CU confirmation reserve. Promotion is not automatic prize qualification; a legible title still needs the official review.
2. **Economic stop:** before every new job, stop if the best adequately specified remaining action has `sup ΔEV(a) ≤ 0` across the declared scenario set, including any admitted HR probability, using justified detection/cost bounds. If such bounds are unavailable, label the economic conclusion **UNVERIFIED** rather than treating arbitrary point estimates as robust bounds.
3. **Budget/method stop:** terminate this title-search allocation when the three registered actions have been completed or capped without a qualifying lead (**negative-search spend ≤7.5 CU**), or earlier if no remaining adequate positive-value action fits its assigned cap and the available balance. If one action cannot fit, mark it `INCOMPLETE_COVERAGE`, retain its unresolved probability, and rerank the other feasible actions rather than automatically ending the entire program. The 2.5 CU reserve is for positive confirmation; unused reserve immediately returns to the other projects. Absolute additional spend is **≤10 CU**, including any confirmation.
4. **Reallocation:** after that trigger, direct **100% of subsequent GPU CU** to the selected First Letters work and an actually eligible 2027 Grand Prize target. Keep the title-search archive for later non-GPU review. Reopen GPU work only after a new mesh filling a recorded gap, a demonstrably stronger assay, a changed eligibility/value premise, or new physical evidence yields a newly positive expected-value decision under a separately assigned budget.

The stopping statement must be: **“PHercParis4 is exhausted under the registered methods and this CU allocation; physical title survival remains unresolved.”** It must not say “the title is lost,” “all papyrus was searched,” or “the posterior is zero.” Incomplete segmentation changes the coverage status, not the truth of title survival.

Meter actual CU depletion or the session's displayed rate. Use short checkpointed batches with a reserve at least as large as one batch's upper cost so the process can stop before the cap; include downloads and idle GPU time if charged. Do not infer CU from “L4,” 390.33 seconds, or VRAM alone. Google states that resources and availability vary; this analysis assumes no fixed unpublished L4 CU/hour conversion. [Colab FAQ](https://research.google.com/colaboratory/faq.html)

### 13. Reproducible arithmetic

This dependency-free example reproduces the main Bayesian tables and the ordering. It is an audit calculation, not a fitted survival model.

```python
from math import ceil, log

priors = {
    "optimistic": [0.45, 0.20, 0.10, 0.25],
    "conservative": [0.15, 0.10, 0.05, 0.70],
}
negative_likelihood = [0.95, 0.95, 0.95, 1.0]  # ASSUMED joint assay
geometry_bf = [1.0, 1.0, 1.0, 1.0]            # no identified title BF
sensitivity = [0.80, 0.75, 0.80]              # ASSUMED adequate tests
cost_cu = [3.0, 2.0, 2.0]                    # proposed planning costs/caps

def normalize(weights):
    total = sum(weights)
    return [x / total for x in weights]

for name, prior in priors.items():
    weights = [a*b*c for a, b, c in
               zip(prior, negative_likelihood, geometry_bf)]
    p = normalize(weights)
    density = [p[i]*sensitivity[i]/cost_cu[i] for i in range(3)]
    print(name, "current", p, "yield_per_CU", density)
    for i in range(3):
        weights[i] *= 1.0 - sensitivity[i]
        print("after negative", i + 1, normalize(weights))

for n in [108, 4]:
    print("zero-event upper95", n, 1.0 - 0.05**(1.0/n))
print("n for one-sided upper95 <= .005:", ceil(log(.05)/log(.995)))
```

## Closing decision record

The blind pack is a calibrated **operational triage procedure**, with its actual family-wise false-positive rate still **UNVERIFIED**. A deterministic geometry fix can be made without adding an arbitrary extra orientation, but it does not erase earlier selection. Testing two ambiguous orientations needs separate exposure histories and explicit multiplicity accounting.

For PHercParis4, the dense core is a genuine reason to investigate the previously absent segmentation support, conditional on the supplied profiling. It is not a numerical probability of title survival. A bounded core/outer/top program is defensible under explicit assumptions and a cost gate; reaching its stopping rule means reallocating compute while preserving the unresolved coverage and posterior uncertainty.
