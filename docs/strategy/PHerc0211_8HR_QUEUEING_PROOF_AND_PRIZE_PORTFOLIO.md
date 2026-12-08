# PHerc0211_8HR_QUEUEING_PROOF_AND_PRIZE_PORTFOLIO

**Public-only systems analysis • planning baseline: November 30, 2026 • execution window: December 1, 2026–June 25, 2027**

## Executive Summary

The supplied geometry results establish a promising CPU implementation. They do **not** establish that a complete, sufficiently legible PHerc0211 reconstruction can be produced with at most 480 person-minutes of input. That requires measurements of intervention frequency, false alarms, repair severity, spatial clustering, undetected failures, coverage and per-column legibility. This report supplies a conditional workload theorem and a qualification procedure, not a fabricated unconditional feasibility proof.

Under the explicit operating scenario of **120 minutes fixed work plus at most six minutes per complete intervention**, a 15,000 cm² target can tolerate an independent-Poisson mean of **46.660 intervention jobs** at a 2.5% future-overrun tail. This is **0.31107 jobs per 100 cm²**. Pairing that gate with a separately valid 97.5% upper confidence bound on the unknown rate gives the proposed 5% joint statistical error budget. For Poisson cluster centers with at most five jobs per cluster, a conservative bound tightens the density to **0.16040 jobs per 100 cm²**.

For an illustrative 1 cm² panelization with 29,750 seams, the independent-arrival gate corresponds to at least **99.843% unattended seam completion at acceptable quality**, if all intervention work is seam-related. Six seconds of blanket review per seam would consume **2,975 minutes** before fixed work. The engineering priority is therefore automated sheet-identity verification and a very small, well-calibrated exception queue. No public evidence or supplied measurement proves that any named current tool necessarily implements the infeasible blanket-review policy.

The current viable named portfolio is **PHerc0211 Grand Prize + PHercParis4 Title + progress tooling**. The remaining First Letters pool can be modeled abstractly, but none of the user-permitted scroll identifiers is currently eligible for a remaining First Letters award. The current public rules permit public other-scroll pretrained resources; strict native-only scratch learning is a contingency or voluntary research protocol.

## 1. Public rules, evidence and scope

### 1.1 Working requirements supplied by the user

The target is PHerc0211 volume 20250821151803, with 9.362 µm voxels and nominal 113 keV energy. The user reports severe crushing and approximately 150–300 wraps. Wrap count and surviving recto area are not independently measured in this analysis.

The requested operating requirements are 480 person-minutes of human input, essentially complete surviving recto coverage, no more than one low-distortion isometric tifxyz per column except permitted physical-break cases, and at least 70% letter-by-letter legibility per counted column. These are treated as separate success conditions, not traded against one another.

### 1.2 Verified updates that change the plan

The current rules permit public other-scroll data/models and third-party pretrained resources; higher-resolution-derived data from the submitted scroll volume is excluded. Training/prediction overlap is prohibited, leaving the precise treatment of unlabeled target pretraining worth clarifying. PHerc0211 is Grand Prize eligible. The allowed-scroll list intersects the current First Letters eligible set in **zero** targets. [1]

The public PHerc0211 and PHerc0846B First Letters awards have already been announced. Their successful results are development/transfer evidence, not fresh First Letters opportunities. [2,3]

The official deadline is **June 25, 2027, 11:59 p.m. Pacific**, equivalent to **June 26, 2:59 a.m. EDT** in New York. [4] Use June 23 as the internal submission target; do not plan to finish at the deadline.

The user-supplied prize amounts are the working portfolio: $800,000 Grand Prize first place within a $1 million placement pool, five remaining $50,000 First Letters awards, and the $50,000 PHercParis4 Title award. Paris4 may use its public higher-resolution scans. [1] The organizer's monthly $20,000 best-contribution commitment runs through June 2027; it is a competitive award, not income guaranteed to this team. [5]

**Model roles:** reader-v3 is an ink reader. m7 is a surface predictor. Do not treat them as interchangeable ink models. [6,7]

### 1.3 Provenance of the engineering baseline

All measurements below are **user-reported and not independently reproduced here**.

| Baseline | Supplied result | What it supports |
|---|---|---|
| Pure-SciPy MIT ARAP on PHerc1667 | 743,972 nodes; 34 s CPU | Large-mesh CPU flattening is plausible |
| Distortion improvement | p95 stretch 15.93% → 8.58%; p50 4.22% → 2.72% | The implementation improves the supplied benchmark |
| Geometry preservation | Zero foldovers; at most 0.0005 voxel 3D deviation | Useful geometric integrity on that benchmark |
| Intrinsic-curvature analysis | Claimed 5.5% p95 lower bound on isolated 5 mm windows of volume 20240304141531 | A local, metric-dependent reported limit; not a universal full-column threshold |
| 2×3 adversarial stitcher | 97 s CPU; 0/6 wrong-wrap joins; zero tear bridges; 99.59% valid-area retention | A useful finite adversarial demonstration |
| Thin-margin case | Adjacent wraps approximately 18 voxels apart | A specific ambiguity to include in qualification |

These do not measure PHerc0211's complete seam graph, intervention rate or human service times.

Exact isometry into a plane would require a flat intrinsic metric: if \(g=Df^\mathsf TDf\) is the metric induced by planar coordinates, then \(K[g]=0\). Nonzero intrinsic Gaussian curvature therefore obstructs exact smooth planar isometry. It does not, by itself, establish a numerical 5.5% p95 bound for a different window, mesh, distortion metric or allowed-cut policy.

Do not make 5 mm output tiles to evade whole-column formatting. Internal panels can be small; the final column assembly must satisfy the output requirements. A low local stretch percentile also does not prove correct winding identity.

## 2. Define the success event before analyzing the queue

Let
\[
\mathcal S=
\{T_{\rm human}\le480\}
\cap\{\text{required recto coverage}\}
\cap\{\text{acceptable column geometry}\}
\cap\{\text{required per-column legibility}\}.
\]

A time bound addresses only the first event. A model that abstains on all crushed regions may be fast and still fail \(\mathcal S\). An unreadable area with no recoverable signal cannot be converted into a finite “repair job” merely by assigning it six minutes.

The relevant clock is **cumulative person-minutes**. Two operators working four hours each consume 480 person-minutes. Parallelism reduces elapsed waiting, not total labor. Ordinary M/M/1 waiting-time formulas do not establish this budget; cumulative work is the appropriate object. A separate wall-clock completion schedule can be added for machine runtimes and the submission date.

Until the organizer clarifies accounting, log all PHerc0211-specific annotations, region selections, interactive repairs, verification and relevant repeated attempts. Do not move them into an uncounted “preparation” category. Generic engineering on other allowed public data is a separate development ledger; target-specific knowledge reused in the final run retains its provenance and time cost.

## 3. Area, panels, seams and routine-review lower bounds

### 3.1 General parameterization

Let \(A_{\rm tot}\) denote surviving recto area in cm² and \(a_p\) the effective nonoverlapping geometry-panel area:
\[
E=A_{\rm tot}/100,\qquad
N_p=\left\lceil A_{\rm tot}/a_p\right\rceil.
\]

For a rectangular \(n_r\times n_c\) panel lattice,
\[
N_p=n_rn_c,\qquad
N_s=n_r(n_c-1)+n_c(n_r-1)=2N_p-n_r-n_c.
\]
This is an accounting scenario. The actual crushed-scroll seam graph may have extra boundaries, missing neighbors, overlaps and tears. Measure it from the geometry manifest; do not derive it from wrap count alone.

Let fixed and scheduled human work be
\[
T_0=T_{\rm init}+T_{\rm qualification}+T_{\rm audit}+T_{\rm export}
+N_pr_p\tau_p+N_sr_s\tau_s.
\]
Here \(r_p,r_s\) are routine-review fractions and \(\tau_p,\tau_s\) the corresponding person-minutes per item. Count each action once; repairs discovered during qualification must not disappear from the ledger.

The residual work budget is \(B=480-T_0\). If \(T_0>480\), no automated defect rate can rescue the policy.

### 3.2 Panel and seam sensitivity

**Declared scenario:** 1 cm² effective geometry panels.

| \(A_{\rm tot}\) | Example lattice | \(N_p\) | \(N_s\) | Six seconds of review per seam | Available mean seam-review time if \(T_0=120\) min |
|---:|---|---:|---:|---:|---:|
| 5,000 cm² | 50×100 | 5,000 | 9,850 | 985 min | 2.193 s |
| 10,000 cm² | 100×100 | 10,000 | 19,800 | 1,980 min | 1.091 s |
| 15,000 cm² | 100×150 | 15,000 | 29,750 | 2,975 min | 0.726 s |

The last column is \(60(480-120)/N_s\). It leaves no additional repair work.

Thus **blanket six-second seam review is mathematically infeasible for these scenarios**. That is a statement about a review policy, not an unverified claim about VC3D, HerculeX, spiral-fitting or column_assembler.

A native 384×384 image covers
\[
(384\times9.362\times10^{-4})^2
=0.1292408252\ {\rm cm^2}.
\]
Even without overlap, the three area scenarios need at least 38,688, 77,375 and 116,063 model tiles. Ten seconds of human inspection per tile would cost approximately 6,448, 12,896 and 19,344 minutes. **Model tiles cannot be the routine unit of human review.**

## 4. Exact Poisson workload theorem

### 4.1 Define a job and its service cost

Let \(\lambda_d\) be the density of true defects requiring human work per 100 cm². It includes wrong-wrap jumps, ambiguous continuations, repairable tear-boundary problems and repairable unreadable-region problems. Let \(\lambda_{\rm fp}\) be the density of false alarms that also consume human work.

For the equal-cap conservative model,
\[
\lambda=\lambda_d+\lambda_{\rm fp},\qquad
K\sim{\rm Poisson}(E\lambda),
\]
\[
T\le T_0+cK,\qquad
c=\tau_{\rm inspect}+\tau_{\rm repair}+\tau_{\rm reverify}.
\]

The service bound \(c\) must cover a **completed and reverified** job. A mean service time is not a maximum. A six-minute timeout followed by abandonment satisfies the clock while potentially violating coverage; it cannot establish prize feasibility.

False-negative defects remain in the quality ledger even if they generate no alert and no labor.

### 4.2 Exact maximum under the stated model

Set
\[
m=\left\lfloor\frac{480-T_0}{c}\right\rfloor,\qquad
\mu=E\lambda.
\]
For exact constant-cost jobs,
\[
P(T\le480)
=P(K\le m)
=e^{-\mu}\sum_{k=0}^{m}\frac{\mu^k}{k!}.
\]
The Poisson sum equals \(Q(m+1,\mu)\), the regularized upper incomplete gamma function. [8,9]

For an allowed overrun probability \(\alpha\),
\[
\boxed{
\lambda_{\max}(A_{\rm tot},T_0,c,\alpha)=
\frac{P^{-1}(m+1,\alpha)}{E}
=
\frac{\chi^2_{2(m+1),\,\alpha}}{2E}.
}
\]
Here \(P(a,x)=1-Q(a,x)\), and the inverse is in \(x\).

Because the Poisson CDF decreases with \(\mu\), this is necessary and sufficient under exact costs and the stated arrival law. It is sufficient if actual costs are bounded above by \(c\).

This is an **exact special-function closed expression**. There is no need to mislabel an elementary approximation as the exact inverse.

When false alarms have the same cost and a separately known rate,
\[
\lambda_d\le\lambda_{\max}-\lambda_{\rm fp}.
\]
If \(\lambda_{\rm fp}>\lambda_{\max}\), even zero true defects cannot satisfy the bound. Merely clipping a negative allowance to zero would hide that infeasibility.

### 4.3 An elementary sufficient expression

For \(L=\log(1/\alpha)\) and \(0<\theta<3\), the Poisson cumulant obeys
\[
\log Ee^{\theta(K-\mu)}
=\mu(e^\theta-1-\theta)
\le\frac{\mu\theta^2}{2(1-\theta/3)}.
\]
A Chernoff bound therefore gives
\[
P\{K>\mu+\sqrt{2\mu L}+L/3\}\le\alpha.
\]
For \(R=(480-T_0)/c\ge L/3\), solving the quadratic in \(\sqrt\mu\) gives
\[
\boxed{
\lambda\le
\frac{\left[\sqrt{R+L/6}-\sqrt{L/2}\right]^2}{E}.
}
\]
This is elementary and conservative. At \(R=60,\alpha=.025\), it permits a mean of 41.312 jobs, versus 46.660 from the exact Poisson expression.

## 5. Quantitative operating scenarios

### 5.1 Main six-minute scenario

**Assumed allocations:** \(T_0=120\) minutes and
\[
(\tau_{\rm inspect},\tau_{\rm repair},\tau_{\rm reverify})
=(1,4,1)\ {\rm minutes}.
\]
An illustrative base allocation is 20 minutes initialization, 50 minutes qualification/audit, 20 minutes coverage/geometry review and 30 minutes export/log verification. These are budget allowances, not observed rates or proof that all checks fit.

Then \(m=60\).

| Surviving recto area | Exact 95% predictive cap | Exact 97.5% predictive cap | Mean jobs at 97.5% cap |
|---:|---:|---:|---:|
| 5,000 cm² | 0.97493 /100 cm² | 0.93320 /100 cm² | 46.660 |
| 10,000 cm² | 0.48746 /100 cm² | 0.46660 /100 cm² | 46.660 |
| 15,000 cm² | 0.32498 /100 cm² | **0.31107 /100 cm²** | 46.660 |

The mean-count cap for the 95% predictive column is 48.746. The 97.5% column leaves a separate 2.5% allowance for estimating the unknown rate.

At the 97.5% cap, expected workload under exact six-minute costs is approximately
\[
120+6(46.660)=399.961\ {\rm min}.
\]
The approximately 80-minute gap to 480 is a stochastic margin, not spare expected work available to spend twice.

### 5.2 Service-time sensitivity

Hold \(T_0=120\), using a 95% predictive bound.

| Complete-job cap \(c\) | Maximum jobs \(m\) | Mean-count cap | Rate cap, 5,000 cm² | Rate cap, 10,000 cm² | Rate cap, 15,000 cm² |
|---:|---:|---:|---:|---:|---:|
| 2 min | 180 | 159.454 | 3.18907 | 1.59454 | 1.06302 |
| 4 min | 90 | 75.898 | 1.51796 | 0.75898 | 0.50599 |
| 6 min | 60 | 48.746 | 0.97493 | 0.48746 | 0.32498 |
| 10 min | 36 | 27.595 | 0.55189 | 0.27595 | 0.18396 |
| 15 min | 24 | 17.382 | 0.34764 | 0.17382 | 0.11588 |

All densities are intervention jobs per 100 cm². Two-minute inspection, six-minute local repair and fifteen-minute difficult repair are planning scenarios. Actual distributions must be timed.

At six minutes per job and a 2.5% future tail, increasing base time changes the 15,000 cm² rate cap as follows:

| \(T_0\) | Rate cap /100 cm² |
|---:|---:|
| 60 min | 0.36968 |
| 120 min | 0.31107 |
| 180 min | 0.25315 |
| 240 min | 0.19615 |

A long audit or target-specific preparation stage directly consumes the repair allowance.

## 6. Clustered defects and unequal severity

### 6.1 A specified cluster law is necessary

A crushed region can create many adjacent failures. A homogeneous independent-arrival fit to a benign patch does not establish the full-scroll tail.

Let independent cluster centers satisfy
\[
M\sim{\rm Poisson}(E\kappa),\qquad
K=\sum_{i=1}^{M}J_i,\qquad
1\le J_i\le b.
\]
Then
\[
\mu=E\kappa E[J]=E\lambda,\qquad E[J^2]\le bE[J].
\]
Using the compound-Poisson cumulant for \(0<\theta<3/b\),
\[
\log Ee^{\theta(K-\mu)}
\le\frac{b\mu\theta^2}{2(1-b\theta/3)}.
\]
Therefore
\[
P\left\{
T>T_0+c\left[\mu+\sqrt{2b\mu L}+\frac{bL}{3}\right]
\right\}\le\alpha.
\]

Solving for the allowed mean gives the conservative elementary bound
\[
\boxed{
\lambda_{\max}^{\rm bounded\ cluster}
=
\frac{
\left[\sqrt{R+bL/6}-\sqrt{bL/2}\right]^2
}{E},
\qquad R\ge bL/3.
}
\]

For \(T_0=120,\ c=6,\ \alpha=.025,\ b=5\):

| Area | Conservative bounded-cluster rate cap |
|---:|---:|
| 5,000 cm² | 0.48120 /100 cm² |
| 10,000 cm² | 0.24060 /100 cm² |
| 15,000 cm² | **0.16040 /100 cm²** |

The bound on cluster size is an assumption to validate, not a description of PHerc0211. A single crushed zone with more than five independently charged jobs invalidates the \(b=5\) calculation unless a legitimate batch repair changes the job definition and service bound.

### 6.2 Exact fixed-size clusters

If every cluster has exactly \(b\) jobs, \(K=bM\), so
\[
\mu_{\max}
=bP^{-1}\left(
\left\lfloor\frac{480-T_0}{bc}\right\rfloor+1,\alpha
\right).
\]

For the same \(T_0,c,\alpha=.025\):

| Jobs per cluster | Mean-job cap | Rate cap at 15,000 cm² |
|---:|---:|---:|
| 1 | 46.660 | 0.31107 |
| 2 | 42.126 | 0.28084 |
| 5 | 34.610 | 0.23073 |
| 10 | 28.144 | 0.18762 |
| 20 | 21.797 | 0.14532 |

The fixed-size-five result is less conservative than the bounded-size-five concentration result. It is valid for a different, stronger distributional assumption; do not interchange them.

### 6.3 An overdispersed alternative

If an independently justified whole-run model is negative binomial,
\[
K\sim{\rm NB}(r,p),\quad
\mu=r(1-p)/p,\quad
{\rm Var}(K)=\mu+\mu^2/r,
\]
then \(P(K\le m)=I_p(r,m+1)\), giving
\[
\mu_{\max}
=r\left[
\frac1{I^{-1}_{1-\alpha}(r,m+1)}-1
\right].
\]
Dispersion \(r\) is a parameter to estimate at the relevant area scale. It is not a substitute for identifying crush-region clusters. If no cluster law is justified, a distribution-free Markov sufficient condition is
\[
E[T-T_0]\le\alpha(480-T_0),
\]
provided the expected work itself is validly bounded. That is much more conservative.

### 6.4 Mixed service classes

For independent Poisson classes \(K_j\sim{\rm Poisson}(\mu_j)\) and job-cost bounds \(c_j\), define
\[
M_T=\sum_j\mu_jc_j,\quad
V_T=\sum_j\mu_jc_j^2,\quad
c_*=\max_jc_j.
\]
Then a sufficient bound is
\[
\boxed{
T_0+M_T+\sqrt{2V_TL}+c_*L/3\le480.
}
\]
Include false alarms, local geometry fixes, tear reconstruction, winding changes and reverification as distinct classes when their times differ.

If time costs are integer multiples of a chosen unit, an exact compound-Poisson calculation is available. With rate \(\nu_j\) for jobs costing \(j\) units,
\[
p_0=e^{-\sum_j\nu_j},\qquad
p_k=\frac1k\sum_{j=1}^{k}j\nu_jp_{k-j}.
\]
Sum \(p_k\) through the budget. This is preferable to replacing a heavy service tail with a reassuring mean.

For clustered marked services, use the **whole cluster's work** as the mark and bound its size; the independent-job variance expression must not silently be reused.

## 7. A valid 95% qualification procedure

### 7.1 Confidence about a rate differs from future-run probability

Suppose a preregistered representative qualification area \(A_q\), exposure \(E_q=A_q/100\), yields \(n\) intervention jobs under the independent-Poisson model. A one-sided upper rate limit is
\[
\boxed{
\lambda_U=
\frac{P^{-1}(n+1,1-\alpha_{\rm est})}{E_q}.
}
\]

Choose \(\alpha_{\rm est}=\alpha_{\rm run}=.025\), and promote only if
\[
\lambda_U\le\lambda_{\max}(\alpha_{\rm run}).
\]
Under the fixed population and distribution assumptions, the chance of either an erroneous rate certificate or a future overrun following a valid certificate is bounded by .05 via a union bound.

This is a frequentist, jointly error-controlled procedure. It is not a posterior probability that the unknown rate is below a threshold, and it does not automatically give a 95% conditional guarantee after arbitrary repeated attempts to pass. Fix the sample and gate, or use a valid sequential confidence procedure.

Freeze the pipeline before qualification. If qualification audits a PHerc0211 subset reused in the submitted output, include its actual inspection, repair and reverification work in \(T_0\), preserve its certified output, and model only the disjoint remaining exposure \(E_{\rm rem}=(A_{\rm tot}-A_q)/100\). Independent Poisson increments then support the conditional remaining-work calculation. Using the full \(A_{\rm tot}\) instead of that smaller remaining exposure, as in the scenario tables, is conservative once pilot work is charged. Tuning on the audited region or rerunning the same errors does not create independent fresh evidence; it requires a fresh held-out evaluation or an explicitly conditional analysis.

If service-time bounds, clustering estimates or audit sensitivity also require statistical certification, allocate error probability to those claims too. The illustrative two-way split leaves no uncounted risk allowance for them.

### 7.2 How much zero-event evidence is needed?

For \(n=0\),
\[
\lambda_U=-\log(.025)/E_q=3.688879/E_q.
\]

| Target area | Independent-arrival cap /100 cm² | Minimum qualification area with zero jobs |
|---:|---:|---:|
| 5,000 cm² | 0.93320 | 395.29 cm² |
| 10,000 cm² | 0.46660 | 790.58 cm² |
| 15,000 cm² | 0.31107 | **1,185.88 cm²** |

For the 15,000 cm² target, observing 1, 2, 3, 5 or 10 qualification events increases the necessary area to approximately 1,791, 2,323, 2,818, 3,751 or 5,912 cm² respectively.

These are **audited opportunities**, not merely pixels processed by the same system being certified. A detector that misses failures can falsely report zero jobs.

For the bounded-five-job cluster model, infer the independent **cluster-center rate**. With zero observed clusters and a worst-case \(b=5\), certifying the 0.16040 rate requires approximately **11,499 cm²**, not 1,186 cm². This illustrates how expensive a conservative crushed-scroll certificate can become.

The target-specific labor required for qualification is part of \(T_0\) unless explicitly exempted. If a 1,186 cm² independent audit cannot fit the proposed 50-minute allowance, recompute the gate; do not declare qualification free. Validation on other scrolls supports development but does not, without a justified transfer assumption, certify PHerc0211's own rate.

### 7.3 Stratification and hidden defects

Predefine strata covering crushed points, close wraps, tears, inner and outer windings, varying curvature and local scan haze. For stratum \(h\), use target exposure \(E_h\) and an upper rate \(\lambda_{h,U}\); aggregate
\[
\mu_U=\sum_hE_h\lambda_{h,U}.
\]
Adjust the confidence allocation across strata. Do not let abundant easy surface overwhelm the difficult strata in an unweighted average.

Independently check supposedly automatic completions for hidden wrong-sheet joins. For a quality objective of zero residual wrong-wrap errors with probability at least 0.95, a Poisson residual count would require
\[
\mu_{\rm residual}\le-\log(.95)=0.051293.
\]
This is an illustrative internal quality target, not an asserted organizer tolerance. It shows why a labor-rate certificate is weaker than a correctness certificate.

Likewise, a global mean of 70% readable letters does not establish 70% in every counted column. Keep column denominators and preserved-letter judgments explicit. Human interpolation must not be used to manufacture a missing physical signal.

### 7.4 What the 0/6 stitcher result establishes

Even under the additional assumption of six independent representative Bernoulli opportunities, zero failures gives a one-sided 95% upper failure probability
\[
p_U=1-.05^{1/6}=0.39304.
\]
Adversarial hand-selected examples do not automatically satisfy representative-binomial sampling. The benchmark is valuable for exposing mechanisms and regressions, but it does not certify a sub-percent field rate.

## 8. The single engineering bottleneck and acceptance KPI

### 8.1 The defensible bottleneck statement

The leading geometry bottleneck to qualify is **unattended sheet identity and continuation through difficult contacts**, measured by the human work it generates. Wrong-wrap decisions can contaminate a large output area; local flattening speed cannot correct them. The available evidence does not establish that this is empirically tighter than audit labor, severe repair times or ink legibility.

The official spiral workflow combines partial patches, fibers and winding evidence into a global fit. The winding-constraints documentation explicitly leaves the minimum evidence needed for a given scroll unknown. [10,11] These sources support prioritizing constraints and verification; they do not give a PHerc0211 intervention-rate measurement.

No inspected public quantitative result establishes an inevitable 480-minute breach for HerculeX or column_assembler. Exact versions and benchmark traces for those components were not supplied. Treat their capacity as unmeasured.

### 8.2 Jan–Mar KPI

Use
\[
\boxed{
\text{upper-confidence total intervention workload per 100 cm²,
including false alarms, rework and clustered severe repairs}
}
\]
as the leading KPI, with a simultaneous quality/coverage gate.

Under the stated six-minute, 120-minute-base, 15,000 cm² scenario:

| Model | Maximum job density | All-seam intervention fraction at 29,750 seams | Minimum unattended completion |
|---|---:|---:|---:|
| Independent Poisson | 0.31107 /100 cm² | 0.15684% | 99.84316% |
| Bounded clusters, \(b\le5\) | 0.16040 /100 cm² | 0.08087% | 99.91913% |

These percentages concern **human intervention at acceptable quality**, not raw model accuracy. Non-seam work consumes the same budget and tightens the seam allowance.

As a design allocation, reserving 0.10 jobs/100 cm² for non-seam work leaves 0.21107 for seam work in the independent case. At 15,000 cm² that is a mean of 31.660 seam jobs, or at most 0.10642% of the illustrative seam opportunities. The 0.10 reservation is a planning choice, not an observation.

### 8.3 The algorithmic threshold to cross

Implement a single global winding/continuation graph around the current geometry tools:

1. Each patch carries native-volume coordinates, face orientation, fiber evidence, boundary confidence and provenance.
2. Candidate seams carry signed winding increments and native geometric evidence. Actual tear boundaries veto bridging.
3. A global integer winding assignment enforces consistent differences \(k_v-k_u=d_e\) where supported. A robust objective penalizes contradictory edges; compatible cycle constraints prevent local joins from forming an inconsistent global sheet.
4. Rank ambiguous **connected regions**, not individual tile boundaries, for human intervention. One human constraint should trigger global refitting and automatic reverification of affected seams.
5. Calibrate decision margins against audited outcomes. The gap between two candidate costs is not inherently a probability.
6. Export full-column meshes, native reprojection evidence, coverage accounting and the complete interaction log.

A general graph formulation may require integer optimization; do not assume every instance is reducible to a tractable min-cost-flow problem. Benchmark the actual solver and ambiguity distribution.

The approximately 18-voxel case becomes a mandatory close-wrap stratum. A larger Euclidean gap is not a sufficient correctness certificate: topological continuation, tears and orientation can remain ambiguous.

The release criterion is crossing the workload KPI with quality maintained. Improving CPU seconds without reducing the qualified exception workload does not cross it.

## 9. Prize optimization: what can be optimized honestly

### 9.1 State, actions and constraints

Let the monthly state be
\[
x_t=(C_t,H_t,\mathcal R_t,n_t,
\lambda_U,\text{cluster/service bounds},
\text{coverage},\text{legibility},\text{adoption},\text{evidence}),
\]
where \(C_t,H_t\) are remaining compute and generic development hours, \(\mathcal R_t\) is the rule/provenance branch, and \(n_t\) the remaining abstract First Letters slots.

An action \(a\) has compute \(c_a\), development labor \(h_a\), target-specific input \(u_a\), evidence transition and possible award. Require
\[
\sum c_a\le C_{\rm total},\qquad
\sum h_a\le H_{\rm total},\qquad
T_{\rm target}\le480
\]
for a qualifying target workflow, with no double-counting of excluded versus included human work.

The finite-horizon Bellman equation is
\[
V_t(x)=
\max_{a\in\mathcal A(x)}
\left\{
E[R_t(a,x)]+E[V_{t+1}(X')\mid x,a]
\right\}.
\]
There are no supplied success probabilities, competition hazards or resource prices. Therefore a numerically unique globally optimal portfolio cannot be proved from the inputs. The plan below is a constrained, evidence-gated policy; probabilities remain parameters.

### 9.2 Prize value without double-counting

For Grand Prize placement probabilities \(p_1,\ldots,p_4\),
\[
{\rm EV}_G=800000p_1+100000p_2+50000p_3+50000p_4.
\]
These are mutually exclusive placements, not additive rewards for one first-place result.

For a currently eligible abstract First Letters target \(j\),
\[
{\rm EV}_{F,j}=50000\,
P(\text{accepted first discovery before slots close}\mid x,a).
\]
Within the present permitted named-scroll scope, the actionable set is empty, so current executable First Letters EV is zero. This does not make the public pool disappear; it prevents assigning resources to an ineligible target.

For the title,
\[
{\rm EV}_T=50000P(\text{first accepted title}\mid x,a).
\]
For progress prizes, the two December entries compete for the same top monthly award. Do not count two guaranteed $20,000 wins. Use the probability of the team's best accepted monthly contribution, plus any separately justified lower-tier outcome.

A race probability should include competing submissions and verification success. For illustration only, a hazard model could multiply a technical-success probability by
\[
\exp\!\left[-\int_t^{t+\Delta t}\eta_j(u)\,du\right],
\]
where \(\eta_j\) is an unknown competitor hazard. No numerical hazard or success probability is invented here.

### 9.3 Marginal decision rule

Let \(v_C,v_H\) be the team's shadow prices for CU and development time. Continue an action only when its marginal value, including information and reusable tools, exceeds
\[
v_Cc_a+v_Hh_a
\]
and it does not violate a harder feasibility gate.

For example, spending an extra compute tranche on a possible $50,000 award is justified only if
\[
50000\,\Delta p+\Delta V_{\rm reusable}+\Delta V_{\rm information}
>
v_C\Delta C+v_H\Delta H.
\]
This provides an actual decision rule without inventing \(\Delta p\). An experiment that falsifies an expensive route can be valuable even if it produces no prize image.

## 10. Finite resource plan and rule branches

### 10.1 Explicit resource scenario

Because total resources were not supplied, adopt the following **replaceable planning scenario**:

- **180 CU** through June 25.
- **280 generic development person-hours**.
- A separately logged target-input budget of **at most 480 person-minutes** under the applicable accounting rule.
- A **29.5 CU maximum** for the Sheet Innovation falsification, contained within the 180 CU.
- A **7.5 CU total negative title-search cap**, also contained within the 180 CU.
- **Zero active First Letters compute** while the allowed eligible set is empty.

CU uses the team's meter; no hardware equivalence or throughput is assumed. Generic hours cannot conceal target-specific annotation, selection or repair. If actual available budgets differ, rerun the resource allocation rather than describing these amounts as known capacity.

| Month | CU cap | Generic development hours | Principal work |
|---|---:|---:|---|
| December 2026 | 30 | 48 | Early tooling releases, instrumentation, first 24 CU of the physical-asymmetry experiment |
| January 2027 | 28 | 48 | Remaining 5.5 CU of experiment, column assembly, ARAP and global winding integration |
| February | 28 | 44 | Exception batching, close-wrap qualification and target-time accounting |
| March | 24 | 44 | Full-area workload forecast and decisive Grand Prize continuation gate |
| April | 24 | 36 | Coverage and legibility completion, reproducibility |
| May | 24 | 36 | Frozen-method qualification, defect closure and package rehearsal |
| June 1–25 | 22 | 24 | Final run, evidence verification, buffered submission |
| **Total** | **180** | **280** | Hard caps, not performance predictions |

One feasible title allocation is 1.5 CU in December, 3 in January and 3 in February. In December, 24 CU for the new algorithm plus 1.5 CU for title search leaves 4.5 CU for tooling; CPU/I/O charges must fit that same meter if chargeable.

Kill gates release unused CU to the highest-value remaining admissible action. No autonomous future jobs or messages have been scheduled by this document.

### 10.2 Branch A: current published public-resource rule

Use allowed public ink readers and surface predictors after a provenance audit. Keep PHerc0211 higher-resolution-derived data out of every upstream dependency. Avoid target training/prediction overlap. Compare the existing reader route with the new method on fixed held-out regions.

The public PHerc0211 announcement describes native approximately 9 µm inference using a residual 3D U-Net and supervision transferred from higher-resolution data on other scrolls; it reports no PHerc0211 training. [2] This is public evidence against treating all cross-scroll higher-resolution supervision as forbidden.

Resource priority is geometry, contact handling and demonstrable target coverage. The zero-label experiment remains capped: it need not replace a stronger, permitted production model simply to preserve a moonshot narrative.

### 10.3 Branch B: a later strict native-only clarification

Activate only if the organizer explicitly narrows the rule, or if the team chooses this stricter experimental protocol.

Use scratch weights and verified native-resolution inputs. Audit geometry models and masks too; “scratch ink model” is not enough if an upstream surface map embeds forbidden provenance. Keep the target untouched by training until overlap rules are resolved.

If the 29.5 CU zero-label experiment fails its preregistered physical gates, stop funding that mechanism. If strict zero ink labels remain mandatory, do not quietly switch to pseudo-labeling or native supervised labels. Pivot to progress-prize geometry/tooling and the separately eligible title track unless another admissible, evidenced method already exists.

If the organizer requires native-only training but allows native ink labels, that is a distinct constraint from the user's zero-label research experiment. Any labeled production branch must be explicitly named and must not be presented as success of the zero-label algorithm.

### 10.4 Prepared organizer clarification request — not sent

The following questions are concrete enough to resolve the remaining decision branches:

> We are developing a reproducible PHerc0211 pipeline for volume 20250821151803. Could you confirm how the published public-resource allowance applies to models trained using higher-resolution data from other scrolls, while excluding all higher-resolution-derived PHerc0211 information?
>
> Does the training/prediction overlap rule prohibit unlabeled self-supervised training on target inference regions, or is it specifically directed at labels and memorization?
>
> How should we aggregate human annotations/input across operators, target-specific preparation, qualification audits, repeated runs and reused constraints? Which activities belong in the documented eight-hour total?
>
> How will low-distortion isometric full-column meshes be assessed when the measured surface has intrinsic Gaussian curvature? What distortion definition and physical-break exceptions should we document?
>
> Please confirm the eligibility status of our proposed targets at submission time.

No organizer communication was sent. This report makes the current Branch A concrete while isolating the issues that actually require clarification.

## 11. Month-by-month Go / Pivot / Kill decision tree

### December 1–31, 2026: establish provenance and release useful geometry work

**Go.** Prepare Entry A from related villa fixes as one coherent package; prepare Entry B from vesuvius-antiwarp-grow if it is a substantial distinct contribution. Release working integrations early, with real allowed-scroll before/after evidence, reproducible commands and examples. The organizer prioritizes practical adopted improvements, so the submission should be the working repair/unwrapping capability rather than this analysis alone. [1]

Instrument every operator action, region, severity, repair duration and reverification outcome. Reproduce the user-reported ARAP and seam tests from pinned revisions before claiming them externally. Start the 29.5 CU algorithm experiment and spend at most 1.5 CU on a geometry-grounded Paris4 search.

**Pivot.** If native face/wrap pairing cannot cover 80% of the prototype sample, concentrate on the geometry needed to make the experiment meaningful. Do not train on silently mispaired controls.

**Kill.** Stop any prohibited provenance path, any duplicate/ineligible First Letters target and any algorithm stage forecast to exceed its hard cap.

**Month-end gate:** provenance ledger, time logger, two runnable tool demonstrations, native geometry manifest, and the initial experiment's actual cost meter. These are deliverables to produce, not claimed completed work.

### January 1–31, 2027: assemble columns and resolve winding identity globally

**Go.** Integrate column_assembler, ARAP and a globally consistent winding solver with VC3D. Keep internal patching separate from final full-column outputs. Finish the remaining 5.5 CU allocation of the physical-asymmetry test and freeze its verdict.

Build the actual panel/seam counts and the crushed-region strata. Time real inspection, complete repair and reverification. Use a held-out geometry qualification set; never infer human-time capacity from CPU seconds.

**Proposed intermediate target:** for the 15,000 cm² scenario, obtain a conservative workload forecast no worse than twice the final accepted rate gate, while documenting complete-job service behavior. This is an engineering progress threshold, not a qualifying result.

**Pivot.** If errors cluster, replace independent-Poisson planning with cluster/marked-service planning and build connected-region batch repair.

**Kill.** Stop the new ink mechanism if its preregistered gates fail. Stop title search at 4.5 cumulative CU unless an evidence-based continuation tranche remains within the cap. Do not create a new hypothesis only because another search was negative.

### February 1–28, 2027: prove that exception handling changes the workload

**Go.** Produce an end-to-end geometry tool that automatically handles easy cases and bundles difficult contacts into a small intervention queue. Include the 18-voxel case, tear boundaries and global winding contradictions.

**Proposed intermediate target:** reduce the conservative upper workload forecast to at most 1.5 times the final gate, at the same service and quality definitions. Report misses from independent audits, not just the alerts shown to the operator.

**Pivot.** If long repairs dominate, invest in one-constraint global repairs and automatic reverification. If routine QA dominates, replace blanket review with justified automatic certificates plus a qualified audit—not unverified auto-acceptance.

**Kill.** End negative Paris4 searching at **7.5 cumulative CU**. Absence of a detected title is not proof of an absent title; it is a budget stop. Under Branch B, a failed zero-label route without another admissible reader moves Grand Prize effort toward reusable geometry contributions.

### March 1–31, 2027: decisive Grand Prize continuation gate

**Go only if** the measured or upper-confidence workload model satisfies the appropriate final gate for the measured \(A_{\rm tot}\), with justified service/cluster assumptions; automatic completions pass independent correctness audits; and coverage/legibility evidence supports a credible path to the required full output.

For the largest example, the headline caps are 0.31107 independent jobs/100 cm² or 0.16040 under the bounded-five-job cluster calculation. Recompute if \(T_0,c,A_{\rm tot}\) or the distribution changes.

**Pivot.** If geometry satisfies the workload gate but ink does not meet per-column requirements, continue only the permitted reader path with a bounded, discriminating experiment. A geometry success is a strong progress contribution even when the Grand Prize is not yet feasible.

**Kill the June Grand Prize commitment** if the labor tail remains above the gate with no measured intervention reducing it, if qualification itself cannot fit the accounted time, or if irreversible information loss prevents required readability. Keep the tool project and publish qualifying public contributions; do not spend April–June merely repeating failed methods.

### April 1–30, 2027: close coverage and legibility gaps

**Go.** Complete the recto coverage ledger, detached-material handling, column assembly and native-coordinate traceability. Evaluate every counted column's legibility with the required denominator. Maintain a fixed inference configuration and anti-hallucination evidence.

**Proposed gate:** at least 99% of the team-defined required recto area is processed, with the remaining area enumerated and a measured completion plan; no known unresolved wrong-wrap join. This 99% is an intermediate planning gate, not the organizer's final coverage standard.

**Pivot.** Address a small identifiable set of failures with geometry/reader changes whose benefit is measured on held-out regions.

**Kill.** Do not hide unreadable regions by omitting them, manufacturing letters, producing excess micro-meshes or treating unexplained absence of ink as valid blank text.

### May 1–31, 2027: qualify a frozen pipeline

**Go.** Freeze the method, container, seeds, models and manifests. Run the qualification protocol and a complete automated rehearsal. Count target-specific human input under the clarified rule, including prior reusable constraints when required.

**Proposed internal gate:** the model's upper workload forecast is at most 420 minutes, leaving 60 minutes of practical reserve, and all coverage/column-quality conditions are demonstrably achievable. Recompute the statistical gate with the tighter 420-minute operational budget; at \(T_0=120,c=6,A=15000,\alpha_{\rm run}=.025\), the independent-arrival cap becomes **0.25315 jobs/100 cm²**. Do not reuse a 480-minute calculation and call it a 420-minute certificate.

**Pivot.** If the only remaining defects are limited, reproduce a measured fix and recheck affected evidence. Do not broaden testing without a concrete risk.

**Kill.** If known quality failures remain or the qualification design is invalid, stop asserting an eight-hour proof. Submit a truthful progress contribution if eligible.

### June 1–25, 2027: execute, verify and submit early

**Go.** Run the frozen pipeline with complete interaction logs. Export full-column tifxyz files, programmatic images, native-coordinate evidence, scale bars, manifests and reproducibility materials. Verify the package against the actual rules and the acknowledged accounting interpretation.

Target **June 23** for submission. Keep June 24–25 for packaging corrections and organizer-requested technical clarification, within the allowed input budget where relevant.

**Kill unsupported claims.** If time, coverage or legibility fails, report the achieved result and limits. Do not relabel a near miss as a proof. A discretionary near-miss award cannot be treated as a contractual fallback.

### First Letters branch, applied every month

There is currently no admissible named target. Spend zero active search CU on this prize within the stated scope. If eligibility changes or the user later authorizes an eligible public target, activate an abstract target \(j\) only after checking the live slot count, provenance and expected marginal value.

Then use a bounded pilot: geometry quality first, one fixed inference comparison, and a predeclared search budget. Submit when a reproducible qualifying region is established and independently reviewed; do not wait until June solely for calendar symmetry. No out-of-scope scroll is named or analyzed here.

### Compact control flow

~~~mermaid
flowchart TD
    S["December: provenance and metering"] --> R{"Published rule branch"}
    R --> A["A: public pretrained resources"]
    R --> B["B: strict native scratch contingency"]
    A --> G["Geometry and reader qualification"]
    B --> Z["29.5 CU physical-asymmetry test"]
    Z -->|Pass physical gates| G
    Z -->|Fail and no admissible reader| P["Pivot to tools and title"]
    G --> M{"March workload and quality gates"}
    M -->|Pass| F["Freeze and complete coverage"]
    M -->|Fail| P
    F --> J{"June: all requirements met"}
    J -->|Yes| SUB["Submit by internal June 23 target"]
    J -->|No| P
~~~

The First Letters eligibility gate remains separate because its present admissible target set is empty. Paris4 search stops at the 7.5 CU negative-search cap regardless of the Grand Prize branch.

## 12. Final engineering decision

The supplied ARAP result makes flattening a component worth integrating. It does not remove the need for sheet-identity evidence, whole-column assembly, a defensible local distortion criterion or legibility.

The January–March program should be judged on **qualified complete intervention workload per area**, including the difficult tail. Under the illustrative largest-area case, crossing approximately 0.31 jobs/100 cm² with independent arrivals—or approximately 0.16 with the stated conservative cluster model—is the quantitative target. Actual area, service times and clustering determine the real value.

A full feasibility proof becomes available only after those assumptions are measured and the coverage and legibility events are established. Before then, the correct output is this conditional theorem, its reproducible calculations, and a finite plan designed to falsify an infeasible route early.

## Appendix A. Reproducible numerical calculations

This script computes the reported bounds; it does not claim to measure scroll performance.

~~~python
import math
from scipy.special import gammaincinv
from scipy.stats import poisson

BUDGET = 480.0
base = 120.0
cost = 6.0
areas = (5000.0, 10000.0, 15000.0)

def poisson_cap(area, base, cost, alpha, budget=BUDGET):
    if base > budget:
        return None
    m = math.floor((budget-base)/cost)
    mu = gammaincinv(m+1, alpha)
    return m, mu, mu/(area/100)

def bounded_cluster_cap(area, base, cost, alpha, cluster_max,
                        budget=BUDGET):
    R = (budget-base)/cost
    L = math.log(1/alpha)
    b = cluster_max
    if R < b*L/3:
        return None  # this sufficient formula is not applicable
    mu = (math.sqrt(R+b*L/6)-math.sqrt(b*L/2))**2
    return mu, mu/(area/100)

for A in areas:
    for alpha in (0.05, 0.025):
        m, mu, lam = poisson_cap(A, base, cost, alpha)
        assert abs(poisson.cdf(m, mu)-(1-alpha)) < 1e-10
        print(A, alpha, m, mu, lam)

for c in (2, 4, 6, 10, 15):
    print("cost", c, [poisson_cap(A, base, c, .05) for A in areas])

for A in areas:
    print("bounded clusters", A,
          bounded_cluster_cap(A, base, cost, .025, 5))

for b in (1, 2, 5, 10, 20):
    m_cluster = math.floor((BUDGET-base)/(cost*b))
    mu = b*gammaincinv(m_cluster+1, .025)
    print("fixed clusters", b, mu, mu/150)

lam = poisson_cap(15000, base, cost, .025)[2]
for n in (0, 1, 2, 3, 5, 10):
    min_area = 100*gammaincinv(n+1, .975)/lam
    print("qualification", n, min_area)

cluster_lam = bounded_cluster_cap(15000, base, cost, .025, 5)[1]
print("zero-cluster qualification cm2",
      100*5*(-math.log(.025))/cluster_lam)

for rows, cols in ((50,100), (100,100), (100,150)):
    seams = rows*(cols-1)+cols*(rows-1)
    print("seams", seams, "blanket minutes", seams*.1,
          "available seconds", 60*(BUDGET-base)/seams)
print("zero-of-six 95% upper failure bound", 1-.05**(1/6))

print("May 420-minute scenario",
      poisson_cap(15000, base, cost, .025, budget=420))
~~~

## Appendix B. Evidence needed to replace assumptions with a certificate

| Quantity | Required evidence | Why it matters |
|---|---|---|
| \(A_{\rm tot}\) | Deduplicated surviving-recto inventory and exclusions | Sets exposure and required coverage |
| \(N_p,N_s\) | Actual panel/seam graph with physical IDs | Sets routine-review burden and error opportunities |
| \(\lambda_d,\lambda_{\rm fp}\) | Preregistered stratified audited counts | Sets exception workload |
| Hidden errors | Independent audit of accepted automatic output | Prevents false automation from looking efficient |
| Service times | Complete inspect/repair/reverify traces, severe cases included | Justifies service cap or marked distribution |
| Clustering | Spatial component definition and cluster-size/severity evidence | Controls the tail rather than just the mean |
| \(T_0\) | Full human-input ledger and accounting clarification | Prevents excluded preparation or QA from hiding labor |
| Geometry | Native reprojection, winding consistency, tears, metric distortion | Ensures speed does not come from wrong surfaces |
| Legibility | Per-column preserved-letter assessment | Prevents a global average from hiding unreadable columns |
| Reproducibility | Pinned code, models, seeds, manifests and exact rerun procedure | Makes the qualifying result reviewable |

## Sources

The user supplied the baseline measurements, prize amounts and requested operating constraints. Their reproduction is not claimed. All additional facts below come from public sources; all numerical workload results are derived scenarios.

1. [Current Vesuvius Challenge prize rules and eligibility](https://scrollprize.org/prizes).
2. [Official PHerc0211 First Letters announcement](https://scrollprize.substack.com/p/first-letters-emerge-from-pherc-211).
3. [Official PHerc0846B First Letters announcement; only the permitted section used](https://scrollprize.substack.com/p/both-halves-of-pherc-846-give-up).
4. [Vesuvius Challenge FAQ: official dates](https://scrollprize.org/faq).
5. [Official monthly-award commitment through June 2027](https://scrollprize.substack.com/p/335k-awarded-in-july).
6. [reader-v3 public repository](https://github.com/DomRusso2/reader-v3).
7. [Vesuvius Challenge public technical overview](https://scrollprize.org/2026_open_problems).
8. [SciPy official Poisson CDF documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.pdtr.html).
9. [SciPy official regularized incomplete-gamma documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.gammainc.html).
10. [Official spiral-fitting tutorial](https://scrollprize.org/tutorial_spiral).
11. [Official winding-constraints documentation](https://scrollprize.org/open_problems/winding_annotations).
