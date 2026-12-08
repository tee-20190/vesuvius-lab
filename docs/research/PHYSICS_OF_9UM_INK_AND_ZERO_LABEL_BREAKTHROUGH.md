# PHYSICS_OF_9UM_INK_AND_ZERO_LABEL_BREAKTHROUGH

**Public-only research design • planning baseline: November 30, 2026 • proposed experiments, not experimental results**

## Executive Summary

A 9.362 µm voxel does not require the pigment itself to be resolved for writing to become detectable. A thin deposit can alter a voxel average, a carbon–void boundary can produce phase contrast, and an unresolved texture can have a resolvable spatial envelope. The defensible opportunity is to recover **sheet-local changes in surface morphology and fiber texture while rejecting contact geometry**. It is not to assume a special, measured attenuation coefficient for ancient ink.

At a monochromatic-equivalent energy of 113 keV, the wavelength is 0.1097205 Å. At the requested propagation distances of 0.2–1.2 m, the characteristic Fresnel length is 1.48–3.63 µm, below the voxel pitch. Nevertheless, the retained low-frequency phase transfer is nonzero. Under an explicitly assumed Gaussian pre-pixel blur of 1.5 voxels FWHM, 20, 30 and 50 µm sinusoidal periods retain about 0.117, 0.388 and 0.712 of their pre-blur amplitude. The 0.25–0.8 mm envelope retains about 0.987–0.999. None of these numbers establishes actual reconstructed-volume SNR.

The proposed **Sheet Innovation Test** learns native-volume representations and conditional nuisance models without ink labels, then projects out bilateral and cross-wrap components. Its output is a measurement-supported anomaly score with an explicit abstention mask. It uses no alphabet, OCR, text decoder, language model, generated strokes, or ink pseudo-labels. Its distinguishing construction is a learned, geometry-conditioned version of an odd-face / central-wrap contrast, with a direct measured-feature requirement. This is a new proposal here; priority over all prior work and practical effectiveness have not been established.

A nontrivial guarantee of “zero hallucination” is impossible from these observables alone: an adhesion deposit can have the same acquired CT distribution as an ink deposit. The experiment below costs **at most 29.5 metered CU**, including preprocessing and evaluation. It can decisively kill the proposed physical-asymmetry mechanism. A positive result under an absolute prohibition on all ink labels establishes a useful physical anomaly detector, not authenticated writing.

## 1. Evidence ledger and scope

### 1.1 What is publicly verified

| Item | Verified public information | What is not established by it |
|---|---|---|
| PHerc0211 | Acquisition scan 20250720140115; reconstructed volume 20250821151803; 9.362 µm; 113 keV. [1] | Exact distance, detector MTF, flux, reconstruction kernel, composition and surviving area |
| PHerc0846B | Acquisition scan 20250719185515; volume 20250804142305; 9.362 µm; 113 keV. [2] | The dominant physical ink carrier |
| PHerc0814 | A native 9.362 µm / 113 keV volume, 20250804134230, is public. [3] | Permission to mix its higher-resolution information into a deliberately native-only experiment |
| PHerc0009B | The low-resolution fragment volume is 8.640 µm / 116 keV. [4] | Membership in the exact 9.362 µm / 113 keV domain |
| Public writing evidence | Official announcements report 11 readable letters on PHerc0211 and 15 certainly readable characters on PHerc0846B. [5,6] | Whole-scroll readability, universal cross-scroll generalization, or a carrier-specific explanation |
| Acquisition regime | The organizer describes an approximately 9 µm, 1.2 m, 110 keV regime. BM18 uses polychromatic illumination. [7,8] | A verified 1.2 m distance or monochromatic spectrum for either named volume |

The supplied identifiers 20250821151803 and 20250804142305 are **volume identifiers**, not acquisition identifiers. Public source pages may contain other collections; this report discusses only the user's permitted scrolls and abstract physical/statistical models.

### 1.2 User-reported inputs accepted without independent reproduction

The supplied failed experiments—standalone handcrafted physics with \(a_G=a_D=0\), frozen DinoVol v2 with net −0.1574, GRL/V-REx/GroupDRO/Fishr, entropy-minimization TTA, clDice and standalone 64×64 CNNs—are treated as exclusion constraints. None is proposed again.

The coupled local-3D × 2.5D result with \(\rho=-0.0132\) is also user-reported. The correlated quantities, sample size, confidence interval and performance definition were not supplied. It is not a causal explanation or an accuracy measurement by itself.

The 100,000–200,000+ cm² unlabeled-area figures are **corpus-size planning scenarios supplied by the user**, not a verified inventory of unique native-resolution recto area within this report's permitted scroll list. Before training, produce a manifest deduplicated by physical surface, volume, resolution, face and overlap. Two faces, two resolutions, overlapping meshes and repeated exports must not be counted as independent area.

### 1.3 Explicit physical scenarios

All entries below are assumptions for sensitivity calculations, not measurements of ancient papyrus or ink.

| Parameter | Scenario used |
|---|---|
| Nominal energy | 113 keV monochromatic equivalent; real spectrum remains unknown |
| Sample–detector propagation \(z\) | 0.2–1.2 m; upper endpoint resembles the documented low-resolution regime |
| Post-carbonization film path length \(t\) | 5–20 µm for a normal ray |
| Carbon-equivalent density contrast \(\Delta\rho\) | 0, 0.1–0.3 g/cm³ |
| Material density for a full carbon–air illustration | 1 g/cm³ |
| Microstructure lateral period \(L\) | 10–50 µm |
| Mesoscale envelope wavelength | 0.25–0.8 mm |
| Pre-pixel Gaussian blur FWHM \(b\) | \(p,\ 1.5p,\ 2p\), where \(p=9.362\) µm |
| Binder fraction, char composition, elastic moduli, shrinkage, fracture energy | Unknown; retained symbolically |

A dried gum-arabic formulation before heating is not the same material as the surviving char. A 5–20 µm original film thickness must not silently become a measured surviving film thickness.

## 2. First-principles acquisition model

### 2.1 Wavelength, electron density and refractive index

Use
\[
n=1-\delta+i\beta,\qquad k=2\pi/\lambda,\qquad \lambda=hc/E.
\]

NIST supplies the exact SI values \(h=6.62607015\times10^{-34}\) J·s, \(c=299792458\) m/s, \(e=1.602176634\times10^{-19}\) C and \(N_A=6.02214076\times10^{23}\) mol\(^{-1}\). The CODATA classical electron radius is \(r_e=2.8179403205(13)\times10^{-15}\) m. [9,10]

Thus, by substitution,
\[
E=113000(1.602176634\times10^{-19})\ {\rm J}
=1.81045959642\times10^{-14}\ {\rm J},\qquad
\boxed{\lambda=1.09720530\times10^{-11}\ {\rm m}=0.109720530\ {\rm \AA}}.
\]

Far from absorption edges, the free-electron approximation gives
\[
\delta\simeq\frac{r_e\lambda^2 n_e}{2\pi},
\]
\[
n_e=10^6\rho N_A\sum_jw_j\frac{Z_j}{A_j},
\]
where \(\rho\) is expressed in g/cm³, \(A_j\) in g/mol and \(w_j\) are unknown elemental mass fractions.

For the declared pure-carbon equivalent, NIST's \(Z/A=0.49954\) mol/g yields
\[
\boxed{\delta_C\simeq1.6242351\times10^{-8}\rho.}
\]
This uses a material approximation; it does not establish scroll density. [11]

### 2.2 Attenuation and the meaning of \(\delta/\beta\)

NIST tabulates carbon total mass attenuation of 0.1514 cm²/g at 100 keV and 0.1347 cm²/g at 150 keV. [12] A declared log interpolation, rather than a claimed tabulated 113 keV value, gives
\[
\kappa_{113}=0.1514
\left(\frac{113}{100}\right)^{
\log(0.1347/0.1514)/\log(150/100)}
=0.14615915\ {\rm cm^2/g}.
\]
Consequently,
\[
\mu_C=100\rho\kappa_{113}=14.615915\rho\ {\rm m^{-1}},
\]
\[
\beta_{\rm ext}=\frac{\mu\lambda}{4\pi}
=1.2761568\times10^{-11}\rho,\qquad
\frac{\delta_C}{\beta_{\rm ext}}\simeq1273.
\]

Here \(\beta_{\rm ext}\) is the effective coherent-beam extinction parameter associated with total attenuation; do not replace total attenuation with the mass energy-absorption coefficient. For a mixture,
\[
\mu=100\rho\sum_jw_j\kappa_j(E).
\]

**The large ratio does not identify ink.** For equal elemental composition, changing density approximately scales both \(\delta\) and \(\beta\) together. Ink contrast depends on \(\Delta\delta\), \(\Delta\mu\), and changed interface geometry. If both material fields match across an internal interface, that interface contributes no material contrast.

Neither a verified gum-arabic-char \(\delta/\beta\) nor an ancient film density is available here. Inferring those from “carbon-based ink” would manufacture precision.

BM18's spectrum makes these monochromatic-equivalent estimates incomplete: spectrum-weighted \(\langle E^{-2}\rangle\) generally differs from \(\langle E\rangle^{-2}\), and attenuation changes the spectrum along each ray. [8] No polychromatic correction can be evaluated without the spectrum, filtration and detector response.

### 2.3 Exit wave and Fresnel propagation

Let
\[
B(\mathbf x)=\int\mu(\mathbf x,s)\,ds,\qquad
\phi(\mathbf x)=-k\int\delta(\mathbf x,s)\,ds.
\]
The transmitted field is
\[
\psi_0(\mathbf x)=\sqrt{I_{\rm in}}\,
\exp[-B(\mathbf x)/2+i\phi(\mathbf x)].
\]
For a parallel-beam Fresnel approximation,
\[
\psi_z=\mathcal F^{-1}
\left[
e^{-i\pi\lambda z|\mathbf f|^2}\mathcal F\psi_0
\right].
\]

Linearizing a weak object gives, with this phase convention,
\[
\widehat{\Delta I/I_{\rm in}}(\mathbf f)
\simeq-\widehat B(\mathbf f)\cos\chi
+2\widehat\phi(\mathbf f)\sin\chi,
\quad
\chi=\pi\lambda z|\mathbf f|^2.
\]
The transport-of-intensity limit is
\[
\frac{\partial I}{\partial z}
=-\frac1k\nabla_\perp\cdot(I\nabla_\perp\phi)
\]
and, for locally uniform exit-plane intensity or negligible local absorption variation,
\[
\Delta I/I\simeq-\frac zk\nabla_\perp^2\phi.
\]

With nonuniform exit intensity the first-order expression instead contains
\[
\Delta I/I\simeq-\frac zk
[\nabla_\perp^2\phi+\nabla_\perp\log I\cdot\nabla_\perp\phi].
\]
The film numbers below are local differential/sensitivity calculations. They do not establish a global weak-object approximation through the complete many-wrap scroll; nonuniform background transmission and phase require the full forward model.

These are projection-space equations. CT reconstruction and phase retrieval intervene before a surface model reads a TIFF or Zarr voxel. Single-material phase retrieval and modern complete BM18 imaging models explicitly address this distinction. [13,14]

### 2.4 Numerical contrast for the film scenarios

For a normal ray and equal carbon-equivalent compositions,
\[
|\Delta B|=14.615915|\Delta\rho|t,
\qquad
|\Delta\phi|=\frac{2\pi}{\lambda}
(1.6242351\times10^{-8})|\Delta\rho|t.
\]

| Scenario | Normal-ray attenuation difference \(|\Delta B|\) | Phase difference \(|\Delta\phi|\) |
|---|---:|---:|
| \(\Delta\rho=0\), any thickness, identical compositions | 0 | 0 |
| \(\Delta\rho=0.1\), \(t=5\) µm | \(7.31\times10^{-6}\) | 0.00465 rad |
| \(\Delta\rho=0.2\), \(t=10\) µm | \(2.92\times10^{-5}\) | 0.01860 rad |
| \(\Delta\rho=0.3\), \(t=20\) µm | \(8.77\times10^{-5}\) | 0.05581 rad |
| Carbon–air illustration, \(\rho=1,\ t=5\)–20 µm | \(7.31\times10^{-5}\)–\(2.92\times10^{-4}\) | 0.0465–0.1860 rad |

These are computed sensitivities. Tangent rays have different path lengths; neighboring interfaces can reinforce or cancel; the table is not a complete tomographic detection calculation.

## 3. Sampling, blur, retrieval and photon noise

### 3.1 Fresnel number and the native Nyquist limit

\[
N_F=\frac{a^2}{\lambda z},\qquad
f_N=\frac1{2p}=53.4074\ {\rm cycles/mm},\qquad
L_N=2p=18.724\ \mu{\rm m}.
\]

| Characteristic \(a\) | \(N_F\), \(z=0.2\) m | \(N_F\), \(z=1.2\) m |
|---|---:|---:|
| 9.362 µm | 39.94 | 6.66 |
| 10 µm | 45.57 | 7.59 |
| 20 µm | 182.28 | 30.38 |
| 50 µm | 1,139.26 | 189.88 |
| 250 µm | 28,481.45 | 4,746.91 |
| 800 µm | 291,650.07 | 48,608.34 |

The characteristic Fresnel length is
\[
\sqrt{\lambda z}=1.481\text{–}3.629\ \mu{\rm m}.
\]
Individual fringes on that scale cannot be cleanly resolved by this sampling. However, the propagated edge has Fourier content below Nyquist. Pixel integration does not set all phase contrast to zero.

At Nyquist, \(\chi=0.01966\)–0.11798. Thus \(\sin\chi\simeq\chi\) is reasonable over the sampled frequencies in this distance scenario, subject to coherence and weak-object assumptions.

A 10 µm **periodic texture** exceeds Nyquist. A 10 µm **isolated ridge** can still alter a sampled voxel average. Subvoxel detectability and subvoxel shape recovery are different questions.

### 3.2 A transparent MTF sensitivity calculation

Assume an object-space box aperture of width \(p\) and a Gaussian pre-pixel blur with
\[
\sigma_b=b/(2\sqrt{2\log2}),\qquad
H(f)=\operatorname{sinc}(\pi pf)\,
e^{-2\pi^2\sigma_b^2f^2},
\]
where \(\operatorname{sinc}(x)=\sin x/x\). The table is an axis-aligned one-dimensional cut. A square pixel's two-dimensional aperture factor is \(\operatorname{sinc}(\pi pf_x)\operatorname{sinc}(\pi pf_y)\).

| Sinusoidal period | \(H\), \(b=p\) | \(H\), \(b=1.5p\) | \(H\), \(b=2p\) | Sampling judgment |
|---|---:|---:|---:|---|
| 10 µm | 0.00299 | 0.0000605 | 0.000000257 | Above Nyquist; not uniquely recoverable |
| 20 µm | 0.310 | 0.117 | 0.0299 | Very sensitive to blur |
| 30 µm | 0.599 | 0.388 | 0.212 | Potentially useful |
| 50 µm | 0.833 | 0.712 | 0.573 | Substantial amplitude can remain |
| 250 µm | 0.993 | 0.987 | 0.978 | Envelope well sampled |
| 800 µm | 0.9993 | 0.9987 | 0.9978 | Envelope well sampled |

The 10 µm row illustrates optical suppression only; it is not permission to interpret aliased periodic structure.

The proposed envelope interval is **26.70–85.45 pixels**, or **1.25–4 cycles/mm**. A 384-pixel field spans **3.595008 mm**. An envelope may be well sampled while the microscopic carrier that creates it is only weakly retained.

For a projected sinusoidal thickness modulation of amplitude 10 µm, \(\Delta\rho=0.2\) g/cm³, \(z=1.2\) m and \(b=1.5p\), the computed phase-intensity amplitudes after the stated blur are:

| Period | Phase-contrast amplitude |
|---|---:|
| 50 µm | \(4.39\times10^{-4}\) |
| 250 µm | \(2.43\times10^{-5}\) |
| 800 µm | \(2.40\times10^{-6}\) |

This follows from \(2|\Delta\phi|\sin(\pi\lambda z/L^2)|H(1/L)|\). The \(f^2\) transfer explains why the mesoscale pattern may emerge from **aggregated microtexture energy**, rather than strong direct phase contrast at the letter-envelope frequency.

### 3.3 Phase retrieval changes the budget

In its single-material, near-field form, the Paganin inverse filter contains
\[
H_{\rm PR}(f)=
\left[1+4\pi^2z(\delta/\mu)f^2\right]^{-1}.
\]

One must apply it together with the propagation model. It would be wrong to multiply a claimed raw edge enhancement by an arbitrary “CT contrast gain” and ignore the inverse filter. With correct assumptions, propagation and retrieval cooperate; at carbon–air–carbon contacts or composition changes, mismatch can alter contrast and create halos. Reconstruction and interpolation contribute further transfer functions and correlated noise. [13,14]

The MTF table above excludes retrieval and reconstruction. It is not an end-to-end measurement. If an end-to-end MTF is eventually measured, do not multiply by a second pixel aperture and count blur twice.

### 3.4 Quantum noise: the honest threshold

For a single Poisson measurement against a noiseless reference,
\[
{\rm SNR}\simeq C\sqrt{N_{\rm eff}},
\qquad
N_{\rm eff}\ge25/C^2
\]
is the illustrative requirement for SNR 5. Differencing equally noisy measurements doubles the variance.

| Contrast \(C\) | \(N_{\rm eff}\) for SNR 5 |
|---|---:|
| \(10^{-3}\) | \(2.5\times10^7\) |
| \(10^{-4}\) | \(2.5\times10^9\) |
| \(10^{-5}\) | \(2.5\times10^{11}\) |

\(N_{\rm eff}\) is independent detected information, not the number of reconstructed voxels. Summing views or pixels can increase information; correlated noise, propagation, retrieval and surface interpolation change the gain. These counts neither prove nor disprove actual detectability.

The appropriate reconstructed-data criterion is
\[
\boxed{d'^2=\mathbf s^\mathsf T\Sigma^{-1}\mathbf s}
\]
or, under stationarity,
\[
d'^2=\int
\frac{|H_{\rm total}(\mathbf f)\widehat s_0(\mathbf f)|^2}
{{\rm NPS}(\mathbf f)}\,d\mathbf f.
\]

Required missing measurements are the local noise-power spectrum/covariance, effective MTF, projection exposure, spectrum, geometry and retrieval settings. Pitch and nominal energy alone cannot establish survival above the quantum-noise floor.

## 4. The five physical carriers: mechanism versus observable

The five candidates are not independent additive signals. Bulk attenuation and phase are acquisition channels. Crackle, shrinkage and groove filling change the same underlying \(\mu(\mathbf r)\) and \(\delta(\mathbf r)\) fields. Adding five independent SNRs would double-count evidence.

| Candidate | Governing contrast or mechanics | What can survive at 9.362 µm | What is physically absent or unrecoverable | Main adhesion confound |
|---|---|---|---|---|
| **(i) Bulk attenuation** | \(\Delta B=\Delta\mu\,t\); scenarios above give roughly \(7\times10^{-6}\)–\(9\times10^{-5}\) | Integrated partial volume and coherent aggregation if density/composition differs and noise permits | Exactly zero when \(\Delta\mu=0\); thin-film shape need not be recoverable | Extra carbon, compressed fibers and contact thickness also change attenuation |
| **(ii) Propagation phase** | \(-z\nabla^2\phi/k\); determined by \(\Delta\delta\), path length and boundaries | Low-frequency content of carbon–air/void edges; broader boundary relief | Matched internal \(\delta\) gives no phase jump; individual 1.5–3.6 µm fringe structure unresolved here | Two close sheet boundaries, gaps, folds and retrieval halos produce similar edge signatures |
| **(iii) Crackle/flaking/roughness** | Height/void modulation changes both projected density and phase; unknown height controls amplitude | 30–50 µm periods and their coarse envelope are plausible under the blur scenarios | Arbitrary 10 µm periodic geometry is above Nyquist; “rough” without measurable height/density modulation gives no signal | Fracture, crushing and adhesion can have the same relief and texture |
| **(iv) Differential shrinkage/delamination** | Mismatch strain, elastic energy and fracture create final gaps or relief | Final resolved displacement/gaps or an observable texture envelope | Historical cause is not identifiable from CT alone; no supported universal shrinkage coefficient or crack spacing | Contact-induced buckling and local tearing can reproduce the final geometry |
| **(v) Recto fiber occlusion/groove filling** | Modulates directional texture amplitude and local spectrum | A sampled envelope of suppressed/replaced fiber texture, even without resolved pigment | No signal if filling produces no optical, density or geometric difference; strict narrowband fiber assumptions can fail | Compression, oblique sampling, blurred interfaces and adhesion also suppress fiber contrast |

**Conditional ranking for engineering attention:** surface relief/void interfaces and modulation of fiber texture deserve first tests; small bulk carbon–carbon contrast deserves a sensitivity calculation, not an automatic dismissal. Binder shrinkage is a possible origin of morphology, not an independently established imaging channel.

The official tutorial documents crackle on PHercParis4 and emphasizes heterogeneous signals. That supports testing morphology; it does not transfer a particular crackle scale or mechanism to PHerc0211. [15]

### 4.1 A mechanical model without invented elastic constants

Write the unknown mismatch strain as
\[
\epsilon_*=
\int(\alpha_{\rm film}-\alpha_{\rm papyrus})\,dT
+\Delta\epsilon_{\rm chemical}.
\]
An order-of-magnitude elastic release scale is
\[
G\sim\bar E_f\,t\,\epsilon_*^2.
\]
Delamination requires a comparison with an unknown interfacial toughness \(G_c\), including actual constraints and geometry.

For an illustrative thin film on a Winkler foundation,
\[
D=\frac{E_ft^3}{12(1-\nu_f^2)},\qquad
\mathcal E_q\propto Dq^4-Nq^2+K,
\]
\[
q_*=(K/D)^{1/4},\qquad N_{\rm crit}=2\sqrt{DK}
\]
at instability onset. No values of \(E_f,\nu_f,K,N,G_c\) are asserted. Film thickness alone therefore cannot predict a 10–50 µm crack spacing. This constitutive model is a sensitivity framework, not a validated reconstruction of carbonization in AD 79.

### 4.2 How unresolved groove changes can yield a resolved envelope

A simple local model is
\[
I(u,v)=[1-m(u,v)]F(u,v)+b(u,v)+\epsilon,
\]
where \(F\) is fiber texture and \(m\) describes its modulation. Under a local slowly varying-envelope approximation,
\[
P_F^{\rm observed}\simeq(1-m)^2P_F+P_\epsilon.
\]
Multiplication produces spectral sidebands; nonlinear local bandpower exposes the envelope. Neither \(m\) nor the bandpower map is automatically ink. Their value is as reproducible observables that a learned nuisance model can compare across surfaces.

## 5. Why the coupled model can help—and what \(\rho\) does not prove

A 384×384 2.5D model sees approximately 3.60 mm of context. Sparse labels can reward a shortcut: elevated ridges, suppressed fibers, localized high frequency power or bright halos correlate with ink on the labeled examples. Rare adhesion ridges can possess all of these.

A surface-aligned local 3D branch can expose additional distinctions:

- Whether a perturbation sits on one interface or joins two sheets.
- Its signed normal position and depth extent.
- Whether two fiber orientations meet inside one apparent ridge.
- Whether the feature continues into a neighboring wrap or through a contact gap.
- Whether a flattening error has mixed different physical surfaces.

The larger 2.5D branch supplies mesoscale context; the 3D branch supplies local topology. This is a plausible mechanism, not a proof that 2.5D networks cannot represent depth interactions. A sufficiently expressive channel-based network can learn such interactions too.

If \(\rho=-0.0132\) refers to two prediction errors, near-zero correlation can support complementarity only alongside useful individual error rates. Two bad or noisy predictors can also be uncorrelated. Report the definition, spatial units, sample count and uncertainty.

A causal architecture claim requires a frozen held-out adhesion challenge, matched training data and compute, and three interventions: scramble depth order, remove 3D-to-context coupling, and perturb the face normal. Improved ink discrimination specifically disappearing under these interventions would support the depth-topology explanation. No such result is claimed here.

## 6. Identifiability comes before algorithm design

### 6.1 The three asymmetries are hypotheses, not universal laws

| Proposed asymmetry | Useful restricted assumption | Failure case |
|---|---|---|
| Recto unilateral effect | A subset of writing changes the observed recto more than its matched verso after anatomy is accounted for | Opposite faces already have different fibers; a deposit can penetrate, transfer or mechanically affect both faces |
| Cross-wrap non-persistence | After physical registration, some scanner and compression effects are more persistent than a local deposit | An adhesion patch can be confined to one wrap; genuine deposited material can influence a touching neighbor |
| Broadband mesoscale power | A subset of deposits changes texture envelopes over approximately 0.25–0.8 mm | Individual strokes can be axial; fibers can curve, break and become broadband; stroke width and length are distinct scales |

Identical array coordinates on independently flattened wraps are not a physical correspondence. Alignment must come from native 3D geometry, without matching letters.

### 6.2 A short impossibility proof

Consider two worlds, \(I\) and \(A\). In \(I\), a recto-localized perturbation is ink. In \(A\), an adhesion deposit has the same post-PSF density, surface geometry and effective phase response. Give it the same unilateral, nonpersistent, broadband spatial pattern.

If \(P_I(X)=P_A(X)\), any algorithm receiving only \(X\) has identical output distributions in the two worlds. More generally, for a binary decision,
\[
P_I(\text{reject ink})+P_A(\text{accept ink})
\ge1-\operatorname{TV}(P_I,P_A).
\]
Identical distributions make the right side one. No amount of unlabeled data distinguishes these worlds. Always abstaining avoids false positives but does not recover writing.

This is a task-specific counterexample, not an appeal to architecture size. General unsupervised representation-identifiability results provide related context, rather than a replacement for this construction. [16]

**Therefore the attainable claim is:** zero ink-label training, no language prior, no generated letter image, explicit physical evidence and measured failure rates. “Guaranteed genuine ink” is unattainable under the stated information alone.

## 7. One complete algorithm: Sheet Innovation Test

### 7.1 Inputs, coordinates and provenance

For each winding \(w\), construct paired face maps \(F_{w,s}(\mathbf u)\) and normals \(\mathbf n_{w,s}\), \(s\in\{R,V\}\), from native CT geometry. Sample
\[
X_{w,s}(\mathbf u,d)=
V\big(F_{w,s}(\mathbf u)+dp\,\mathbf n_{w,s}(\mathbf u)\big),
\qquad d=-8,\ldots,8.
\]

Use a 384×384 context and 17 normal samples per face. The selected depth range is an algorithm parameter, not a measured sheet thickness. Keep explicit surface coordinates and sampling weights.

For neighboring windings, derive maps \(\Pi_{w\to w\pm1}\) by 3D normal-neighborhood intersection plus winding-order constraints. Use uncertainty intervals when several sheets are plausible. Do not register using predicted writing.

Estimate local fiber direction from a structure tensor. Canonicalize orientation with geometry and the papyrus fiber axes; retain both orientations and uncertainty. The names recto and verso require a consistent sheet/anatomy assignment, not simply calling the horizontal axis “recto.”

Define a geometry validity mask \(G\). A patch abstains when its face pair, sheet identity or neighbor mapping cannot be resolved under the preregistered uncertainty tolerance. Count every abstained area against coverage.

For the strict native experiment, use only verified 9.362 µm / 113 keV inputs. PHerc0009B is excluded from this exact-domain cohort. PHerc0211 stays wholly out of training by default; it is the transfer test. A training cohort can use native PHerc0814 and eligible non-test regions of PHerc0846B if their meshes pass provenance checks.

### 7.2 Architecture and training: learned physical representation

This is not the rejected standalone handcrafted detector or frozen ViT.

**Local 3D stem.** Shared across all six views \((w-1,w,w+1)\times(R,V)\), use three residual 3D convolution blocks, widths 8, 16 and 24, 3×3×3 kernels, with spatial strides \((1,2,2),(2,2,2),(1,1,1)\). Preserve the signed depth coordinate. Project to eight channels by a 1×1×1 convolution, then pool separate inner, interface and outer depth bins to a 24-channel surface map at one-quarter lateral resolution. Assign bins using the stored physical depth coordinates, not their post-stride array indices. Use group normalization and no pretrained weights.

**Measured channel.** Alongside the learned features, retain a fixed 12-dimensional vector \(Y\). Let \(G_\sigma\) be a unit-sum two-dimensional Gaussian of standard deviation \(\sigma\) native pixels, truncated at \(3\sigma\), and let \(B_0=(X_{-1}+X_0+X_1)/3\). The initial kernels are:

- Four depth averages over \([-6,-3],[-2,0],[1,3],[4,6]\), each smoothed laterally with \(G_{1.5}\).
- Two normal differences: the averages over \(d=1,\ldots,3\) minus \(d=-3,\ldots,-1\); and \(B_0\) minus half the sum of the averages over \(d=4,\ldots,6\) and \(d=-6,\ldots,-4\). Smooth both with \(G_{1.5}\).
- Four bandpowers \(G_3*\sum_{\sigma\in\{1,2\}}[(\cos\theta\,\partial_uG_\sigma+\sin\theta\,\partial_vG_\sigma)*B_0]^2\), for \(\theta=0,\pi/4,\pi/2,3\pi/4\). Use analytically differentiated, truncated Gaussian kernels, scaled by \(\sigma\).
- Local mean \(G_3*B_0\) and variance \(G_3*(B_0^2)-(G_3*B_0)^2\).

All supports remain local to the selected face, at most 15 native pixels laterally for the bandpower calculation. Compute these channels before any lateral reduction; average to the learned feature grid for the projection, while preserving full-resolution \(Y\) for the independent support test below. Freeze robust per-channel training-reference location and scale; do not refit them from target context. These are proposed kernels, not measured optimal scales. None resembles a character.

**Context branch.** A three-scale 2D encoder–decoder with widths 32, 64 and 96 consumes the six surface feature maps plus normals, gaps, fiber directions and geometry confidence. Use global pooled context as conditioning. Its output is a nuisance prediction and reliability information, not an ink image. Score the central 128×128 core of each 384×384 context, and tile cores with stride 128. Mask the target face's entire output core plus the guard described below **before** its context-path encoding or global pooling. Keep the unmasked local measurement path separate.

Train the 3D representation from scratch by predicting masked native measurements:
\[
\mathcal L_{\rm rep}
=\sum_{i\in M}
{\rm Huber}_1\!\left(
\frac{D_\theta(E_\theta(X_{\bar M}))_i-X_i}{s_i}
\right)
+0.1\mathcal L_{\rm equiv}.
\]
Here \(s_i\) is a robust scale estimated from training data. Equivariance uses rotations/reflections applied consistently to coordinates, normals, fiber tensors and all views. It does not require rotation-invariant fibers.

Mask physical blocks and add a guard exceeding the estimated noise correlation length. Correlated reconstructed CT violates the independent-noise assumptions of an ideal blind-spot denoising theorem; unless independence is justified, this loss learns a representation, not a certified clean image. [17] Discard the reconstruction decoder from the final rendering path.

Train the context predictor on \(Z=[Y,E_\theta(X)]\) using a robust loss, with the target face's central region hidden:
\[
\mathcal L_{\rm nuisance}
=\sum_{i,s,j}
{\rm Huber}_1\left(
\frac{Z_{i,s,j}-\mu_{\psi,s,j}(C_i)}{\sigma_{s,j}}
\right).
\]
Use an exclusion guard of 0.8 mm outside the output core for the initial design; 0.4 and 1.2 mm are preregistered sensitivity tests. A guard that reaches the context boundary masks the entire target-face context. Scales are robust training-set estimates, not learned quantities allowed to inflate without limit. Model the two faces separately, conditioned on orientation and contact geometry.

Track the native voxels contributing to trilinear samples. Remove from paired/neighbor controls any sample whose source-voxel support overlaps the masked target core, expanded by the estimated noise-correlation guard; propagate a missing-data mask. Do this before all encoders and pooling. If masking destroys reliable face/neighbor evidence, abstain. Opposite-face slabs can overlap physically, so hiding only an array channel or masking only after feature extraction is insufficient.

Cross-fit by whole scroll or disjoint physical blocks. Every overlapping crop, paired face and neighboring-wrap triplet stays in one fold, with spatial buffers. No ink labels, existing ink predictions or language-derived targets enter either loss.

For a reproducible starting optimizer, use AdamW, learning rate \(3\times10^{-4}\), weight decay \(10^{-4}\), effective batch size eight cores by gradient accumulation, and seed 20261201. Keep the same settings for context fitting. Normalize each loss by its valid target count and clip gradient norm at 1.0. Fix the step count from the stage allowance divided by the pilot's conservative measured CU per optimizer step; do not extend training after test inspection. Select the checkpoint with lowest held-out self-supervised loss within the declared training/calibration folds, then freeze it before target inference. These are proposed settings, not benchmarked optima.

Masked context can still predict and subtract a real stroke; the guard-size test is necessary. Robust fitting also needs a sufficiently large nuisance-dominated population within each geometry stratum. Abundant ink, rare anatomy or contamination can violate that assumption.

### 7.3 The mathematical core: remove shared geometry before scoring locality

Order the six views as
\[
(wR,wV,(w-1)R,(w-1)V,(w+1)R,(w+1)V).
\]
Let \(\mathbf r=\mathbf Z-\widehat{\boldsymbol\mu}(C)\), after face-specific nuisance prediction.

For each feature channel, define nuisance columns
\[
b_1=(1,1,0,0,0,0)^\mathsf T,\quad
b_2=(0,0,1,1,0,0)^\mathsf T,
\]
\[
b_3=(0,0,0,0,1,1)^\mathsf T,\quad
b_4=(1,0,1,0,1,0)^\mathsf T.
\]
The first three encode bilateral sheet changes; the fourth encodes a recto-side effect persistent across the three wraps. A persistent verso component is already in their span. Let
\[
B=[b_1,b_2,b_3,b_4]\otimes I_d,\qquad
A=e_{wR}\otimes I_d.
\]

Estimate a robust conditional covariance \(\widehat\Sigma\) in held-out nuisance-reference strata; use shrinkage
\[
\widehat\Sigma=
0.5S_{\rm robust}+0.5\operatorname{diag}(S_{\rm robust})
+\epsilon I,
\]
with \(\epsilon=10^{-4}\) times the median diagonal variance. These are declared initial regularization choices.

Then form the weighted nuisance projection
\[
P=I-B(B^\mathsf T\widehat\Sigma^{-1}B)^\dagger
B^\mathsf T\widehat\Sigma^{-1},
\]
\[
J=A^\mathsf T\widehat\Sigma^{-1}PA,\qquad
\widehat a=J^\dagger A^\mathsf T\widehat\Sigma^{-1}P\mathbf r,
\]
\[
\boxed{Q=\widehat a^\mathsf T J\widehat a.}
\]

This is the generalized least-squares improvement obtained by adding a central-recto anomaly to the shared-nuisance model. It explicitly couples physical views rather than enforcing generic domain invariance.

With equal variances and idealized face matching, the central contrast is proportional to
\[
\boxed{
\xi_w=(Z_{wR}-Z_{wV})
-\tfrac12(Z_{w-1,R}-Z_{w-1,V})
-\tfrac12(Z_{w+1,R}-Z_{w+1,V}).
}
\]
For independent equal-variance scalar noises, its variance is \(3\sigma^2\), not \(\sigma^2\). Correlation changes that value and is represented by \(\widehat\Sigma\).

If \(A\) is absorbed by an enlarged nuisance span or \(J\) is ill-conditioned, the measurement cannot identify the chosen anomaly direction: **abstain**. Do not regularize this failure into a confident ink score.

Under an exactly Gaussian null with known nuisance structure and covariance, \(Q\) has a chi-square law with the estimable anomaly rank. Learned, contaminated, non-Gaussian CT controls do not automatically satisfy that theorem. In practice use reference-tail scores and audit their behavior; do not advertise a calibrated ink probability.

### 7.4 Spectral separation is soft and applied to the recovered envelope

Let \(a_Y(\mathbf u)\) be the innovation from the measured channels. For the initial implementation, use the sum of squared components as the envelope, subtract its local mean, and take its Fourier transform in a 128×128 separable Hann window on the stitched valid native grid. Do not fill missing regions by inpainting; a window with less than 80% valid samples abstains. Over
\[
\mathcal B=\{\mathbf f:1.25\le|\mathbf f|\le4\ {\rm cycles/mm}\},
\]
divide angle into eight bins. With energies \(P_j\),
\[
\pi_j=\frac{P_j+\epsilon}{\sum_k(P_k+\epsilon)},\qquad
H_\theta=-\frac{\sum_j\pi_j\log\pi_j}{\log8}.
\]

Estimate a fiber-repeat lag from unlabeled reference autocorrelation in each geometry stratum: select the strongest nonzero peak between 2 and 32 native pixels along the dominant fiber-normal direction, requiring peak correlation at least 0.2. This is a proposed search interval, not an asserted fiber pitch. Define \(R_{\rm repeat}\in[0,1]\) as the largest positive normalized envelope autocorrelation at that lag and its first two multiples, excluding zero lag. Use
\[
g_{\rm spec}=(0.25+0.75H_\theta)
[0.25+0.75(1-R_{\rm repeat})].
\]

This favors orientation diversity and weak repetition without setting axial strokes or other scales to zero. It is a hypothesis about discrimination, not a law of Greek writing. A missing stable fiber pitch yields a neutral repeat factor, not an invented pitch.

### 7.5 A measured-support constraint and output rule

First construct support independently of all current paired/neighbor context. Let \(m_Y,\Sigma_Y\) be frozen robust reference location and covariance for the central recto measured features in a training-defined acquisition/local-geometry stratum. Stratum assignment uses only the local slab, its face geometry and acquisition metadata. Define
\[
E_{\rm local}=(Y_{wR}-m_Y)^\mathsf T
\Sigma_Y^{-1}(Y_{wR}-m_Y),
\]
\[
L_{\rm local}=1-\exp\{-\max(0,E_{\rm local}-q_{0.5,\rm local})/s_{\rm local}\},
\quad
g_Q=1-\exp\{-Q/s_Q\}.
\]
Use interquartile ranges plus \(10^{-6}\) for \(s_{\rm local},s_Q\). All reference medians, scales and covariance estimates are frozen from cross-fitted unlabeled training/calibration strata. Hold the local geometry, stratum and references fixed in a context-only intervention. In particular, \(Q_Y\) from the paired innovation is **not** the independent local-support term: it depends on current context.

For an exact initial localization factor, let \(e_d=[(G_{1.5}*X_d)-m_d]^2\), where \(m_d\) is the frozen local-stratum depth-profile reference. Set
\[
g_{\rm loc}=0.25+0.75
\frac{\sum_{|d|\le3}e_d}{\sum_{|d|\le8}e_d+10^{-6}}.
\]
Use clipped native-geometry confidence \(q_{\rm geom}\in[0,1]\) in \(G=q_{\rm geom}\mathbf1_{\rm valid}\). Until a calibrated confidence is available, use a binary validity mask rather than inventing probabilities. Unresolved face/contact identity forces \(G=0\).

The final scalar map is
\[
\boxed{S(\mathbf u)=G(\mathbf u)\,L_{\rm local}(\mathbf u)\,
g_Q(\mathbf u)\,g_{\rm spec}(\mathbf u)\,g_{\rm loc}(\mathbf u).}
\]

Upsample context/projection factors to the native grid by bilinear interpolation before multiplying by the full-resolution \(L_{\rm local}\). Thus \(0\le S\le L_{\rm local}\). With the local measurement and references fixed, context can suppress or abstain; it cannot produce a positive candidate when independent local support is zero. This is an architectural fact, not a guarantee that the measured support is ink.

For the initial operating point, reserve 10% of training physical blocks by a fixed hash for unlabeled calibration. Use \(t=\max(10^{-6},q_{.999}(S_{\rm calibration}))\), computed once per training-defined geometry stratum; unseen strata abstain. Threshold at \(S\ge t\), use 8-connected components on the native surface grid, and retain components with at least 16 native pixels. Do not join components across invalid geometry or apply hole filling or character-shaped morphology. Define raw reference anomalies by the same component rule applied to \(L_{\rm local}\) at its frozen calibration 99th percentile. These exact starting settings are preregistered choices; changing them after test inspection constitutes a new experiment.

Return the original surface rendering, the scalar anomaly overlay, physical coordinates, component IDs, depth profiles, raw/learned feature contributions, and the abstention mask. Do not output a reconstructed “clean text” image from the self-supervised decoder.

### 7.6 Calibration and failure modes

An empirical reference tail
\[
p_{\rm ref}(s)=
\frac{1+\#\{S_{\rm control}\ge s\}}{1+n_{\rm control}}
\]
is a rank score. It becomes a valid null \(p\)-value only under justified exchangeability or tail domination. Recto/verso swaps are not randomized experiments. Cross-fitting does not establish that condition. Neither BH nor a dependence-robust correction repairs invalid input \(p\)-values.

Count alerts as connected physical components after a fixed component rule, not millions of correlated pixels. Avoid post-selection significance claims for components created by the same score map.

Principal failure modes are localized unilateral adhesion; inaccurate face assignment; wrong-wrap registration; unmodeled contact geometry; ink imprints on neighbors; suppression of axial strokes; predictable ink subtracted by the context model; and rare ink cues discarded by masked reconstruction. The first is an information limit, not merely a tuning defect.

## 8. A complete falsification experiment capped at 29.5 CU

### 8.1 Meter, dataset and stop rule

CU was not defined in the supplied inputs. Use the team's actual CU meter and record its hardware/rate conversion. Do not equate one CU with a GPU-hour or dollar without an explicit definition. Include CPU and I/O charges if the meter charges them.

Before each stage, estimate its cost from the measured pilot. Execute only if cumulative cost plus the stage's conservative cost forecast is at most 29.5 CU. A smaller sample is allowed only before the test is unsealed; failure to meet the preregistered minimum sample is **inconclusive**, not a pass.

| Stage | Maximum CU | Deliverable |
|---|---:|---|
| Provenance, native geometry, local MTF/noise proxies and throughput pilot | 2.0 | Manifest, confidence masks, measured cost per tile |
| Scratch representation training | 8.0 | One fixed seed and checkpoint |
| Context nuisance fitting and cross-fitting | 5.0 | Residual/covariance model |
| Untouched-target inference and geometry challenges | 4.0 | Fixed outputs on PHerc0211 and held-out PHerc0846B |
| Three mechanism ablations and perturbations | 6.0 | Face/wrap/spectral ablations, support tests |
| Final evaluation, deterministic rerun and reserve | 4.5 | Decision record |
| **Total hard maximum** | **29.5** | No hyperparameter tournament |

The 6 CU ablation allowance first evaluates removal of trained components without retraining. If matched retraining will not fit, do not claim a causal training-loss ablation.

Minimum test inventory is 200 nonoverlapping 128×128 output cores, each with its 384×384 context, on each held-out target and 300 independently selected contact/adhesion regions, with separate geometry strata. Sample contiguous blocks large enough for spectral windows and account for their spatial dependence; distinct output cores are not automatically independent observations. Training uses an area-balanced, geometry-stratified sample as throughput allows. Geometry annotations may mark contact and winding ambiguity; they must not mark ink or select apparent letters.

Any PHerc0211-specific human geometry review, selection or repair in this experiment enters the target-input ledger under the conservative accounting in the companion report. The CU ceiling does not establish a human-time ceiling.

A corpus-wide sweep is not promised. At this pitch, 100,000 cm² contains \(1.141\times10^{11}\) surface samples, or about 773,749 disjoint 384-pixel windows. Seventeen uint16 layers alone occupy approximately 3.88 TB before compression; six separately materialized views would be about 23.3 TB. The 200,000 cm² scenario doubles these figures. Streaming can reuse overlapping native data, but the first experiment must learn its throughput rather than assume it.

### 8.2 Preregistered gates under an absolute zero-ink-label rule

The numbers below are **proposed decision thresholds**, not measured performance.

| Gate | GO threshold | KILL / inconclusive condition |
|---|---|---|
| Provenance and geometry | Only allowed native volumes; all pairings traceable; at least 80% of sampled area has valid geometry | Leakage or wrong domain: kill run. Insufficient valid area: kill the proposed full-area route; retain a limited detector only if explicitly re-scoped |
| Physical support removal | On at least 95% of initially alerted components, replacing the local measured carrier with matched background reduces score by at least 90% | Context maintains an apparent signal after support removal: kill |
| Context-only intervention | Holding local measurements, geometry and references fixed, changed neighbor/context inputs cannot create output where \(L_{\rm local}=0\); exact by construction and checked numerically | Any violation: implementation failure, kill |
| Repeatability | At least 90% of accepted components retain a native-3D location within one voxel under declared allowable sampling perturbations | Unstable surface placement dominates: kill |
| Contact challenge | At least 5× fewer contact-region alerts than the same learned detector without paired-view projection, at matched valid-area coverage of at least 80% within each contact stratum | Less than 2× reduction: kill mechanism; 2–5×: inconclusive, no breakthrough claim |
| Contribution of asymmetries | Removing face or wrap conditioning separately worsens the contact-alert rate by at least 25%; removing spectral weighting worsens it by at least 10%, at matched coverage and local-evidence retention | Failure means the corresponding claimed mechanism is unsupported; kill the combined mechanistic claim |
| Evidence retention | At least 80% of preregistered, repeatable raw anomaly components remain detectable at the operating point | Reject-all or over-suppression strategy: kill |
| Compute | All required stages and minimum samples finish below 30 CU | Stop at 29.5 CU; incomplete test is inconclusive |

Use paired, spatial-block bootstrap intervals for rate ratios; require the relevant lower confidence bound to exceed the stated improvement threshold. Blocks must exceed the measured dependence scale; with too few independent blocks, report inconclusive. A deterministic component rule and threshold-selection rule must be fixed before test inspection.

“Contact alert” is deliberately not called “false ink”: real writing can overlap contact regions, and there are no semantic labels in this protocol. Likewise, retaining raw anomalies is not ink recall. These gates can falsify the architecture's physical claims without pretending to validate text.

**Operational interpretation:** passing every row authorizes one larger validation stage. It does not authorize a claim of recovered Greek or zero hallucination.

### 8.3 If zero labels means training/tuning only

A separate, sealed evaluation may use existing public held-out ink masks or blinded expert judgments **after** fixing all weights, thresholds and variants. This uses no ink labels for learning or model selection, but does use labels for evaluation; it is outside the absolute-zero-label interpretation.

A proposed decisive practical gate at the **frozen calibration-only threshold** is: at least 0.80 held-out ink recall and 0.90 precision on each target, at least 80% evaluated-area coverage, and at least 5× lower adhesion false-alert density than the strongest preregistered local-3D × 2.5D comparator at its independently frozen threshold while satisfying the same recall floor, with spatial-block uncertainty intervals. Count annotated ink in abstained regions as missed ink; compute precision on emitted detections. Matched-recall curves may be reported afterward as diagnostics, but choosing their thresholds using final test labels is not a deployable zero-label operating point. If reliable native-only test truth is unavailable, do not invent these metrics or obtain it from forbidden higher-resolution target derivatives.

This final test distinguishes a physically orderly anomaly detector from a useful ink detector. Public success images can motivate a sealed evaluation; looking at them repeatedly while tuning would be supervision through model selection.

## 9. Decisions this analysis supports

1. **Prioritize geometry-conditioned nuisance rejection.** The physics makes surface morphology and texture modulation plausible; the adhesion counterexample makes generic anomaly detection insufficient.
2. **Measure the acquisition transfer before declaring a carrier dead.** Obtain per-volume distance, spectral definition, phase-retrieval parameters, local MTF/NPS and native surface uncertainty when publicly available.
3. **Run one metered falsification, then stop if it fails.** Do not rescue a failed mechanism by reintroducing the excluded model families or tuning on held-out letters.
4. **Separate the research experiment from the prize production model.** Current public prize rules permit public other-scroll pretrained resources subject to provenance restrictions. Native-only scratch learning here is a controlled scientific branch, not an asserted requirement of the current Grand Prize rules. [18]
5. **Do not promise that more area fixes non-identifiability.** More unlabeled area estimates nuisance variation better. It does not distinguish two physical causes with identical measured distributions.

## Appendix A. Reproducible numerical calculations

The following script reproduces the principal physical tables from the declared inputs. It does not load or analyze scroll data.

~~~python
import math
import numpy as np

h, c, qe, NA = 6.62607015e-34, 299792458.0, 1.602176634e-19, 6.02214076e23
re = 2.8179403205e-15
p = 9.362e-6
lam = h*c/(113000*qe)
delta_per_rho = re*lam**2*(1e6*NA*0.49954)/(2*math.pi)
kappa = 0.1514*(113/100)**(math.log(0.1347/0.1514)/math.log(1.5))
mu_per_rho = 100*kappa
beta_per_rho = mu_per_rho*lam/(4*math.pi)
print(lam, delta_per_rho, mu_per_rho, beta_per_rho,
      delta_per_rho/beta_per_rho)

for a_um in (9.362, 10, 20, 50, 250, 800):
    print(a_um, [(a_um*1e-6)**2/(lam*z) for z in (0.2, 1.2)])

for L_um in (10, 20, 30, 50, 250, 800):
    f = 1/(L_um*1e-6)
    H = []
    for b in (p, 1.5*p, 2*p):
        sig = b/(2*math.sqrt(2*math.log(2)))
        H.append(np.sinc(p*f)*math.exp(-2*math.pi**2*sig**2*f**2))
    print(L_um, H)

phi = (2*math.pi/lam)*delta_per_rho*0.2*10e-6
sig = 1.5*p/(2*math.sqrt(2*math.log(2)))
for L_um in (50, 250, 800):
    f = 1/(L_um*1e-6)
    H = np.sinc(p*f)*math.exp(-2*math.pi**2*sig**2*f**2)
    C = 2*abs(phi)*math.sin(math.pi*lam*1.2*f*f)*H
    print("phase amplitude", L_um, C)

print("384px field, mm", 384*p*1000)
print("Nyquist cycles/mm", 1/(2*p)/1000)
print("envelope pixels", np.array([0.25, 0.8])*1e-3/p)
~~~

## Sources and provenance

All URLs below were checked through public retrieval during preparation. Calculations, counterexamples and algorithm choices are this report's derivations or explicitly labeled proposals. User-reported experiments were not independently reproduced. No private scroll or private model was consulted.

1. [PHerc0211 data browser](https://scrollprize.org/data_browser/PHerc0211).
2. [PHerc0846B data browser](https://scrollprize.org/data_browser/PHerc0846B).
3. [PHerc0814 data browser](https://scrollprize.org/data_browser/PHerc0814).
4. [PHerc0009B data browser](https://scrollprize.org/data_browser/PHerc0009B).
5. [Official PHerc0211 First Letters announcement, November 15, 2026](https://scrollprize.substack.com/p/first-letters-emerge-from-pherc-211).
6. [Official PHerc0846B announcement, November 24, 2026; only the permitted 0846B section used](https://scrollprize.substack.com/p/both-halves-of-pherc-846-give-up).
7. [Vesuvius Challenge: Open Problems](https://scrollprize.org/2026_open_problems).
8. [ESRF BM18 overview](https://www.esrf.fr/home/UsersAndScience/Experiments/BM18/over.html).
9. [NIST: Meet the Constants](https://www.nist.gov/si-redefinition/meet-constants).
10. [NIST 2022 CODATA constants chart](https://physics.nist.gov/cuu/pdf/wall_2022.pdf).
11. [NIST elemental material constants, Table 1](https://physics.nist.gov/PhysRefData/XrayMassCoef/tab1.html).
12. [NIST carbon mass attenuation coefficients](https://physics.nist.gov/PhysRefData/XrayMassCoef/ElemTab/z06.html).
13. [Paganin et al., 2002: Simultaneous phase and amplitude extraction from a single defocused image of a homogeneous object](https://onlinelibrary.wiley.com/doi/10.1046/j.1365-2818.2002.01010.x).
14. [Diez and Zabler, 2025: Polychromatic phase-contrast micro-CT optimization at BM18](https://journals.iucr.org/s/issues/2025/03/00/vl5036/index.html). Used for the imaging model, not for scroll measurements.
15. [Vesuvius Challenge ink tutorial](https://scrollprize.org/tutorial5). Only the PHercParis4 morphology evidence and general method are used.
16. [Locatello et al., 2019: Challenging Common Assumptions in the Unsupervised Learning of Disentangled Representations](https://proceedings.mlr.press/v97/locatello19a.html).
17. [Batson and Royer, 2019: Noise2Self](https://proceedings.mlr.press/v97/batson19a.html).
18. [Current public prize rules](https://scrollprize.org/prizes).
