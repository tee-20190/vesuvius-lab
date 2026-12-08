# PHYSICS_3D_CHANNELS_SPEC

**Deterministic sheet frame, unsegmented 3D ink channels, and geometry-failure diagnostics for one raw 256³ CT cube (8–9.4 µm, carbon ink on rolled papyrus)**

> **Status: advisory derivation only.** This document creates no project rules, gates, freezes, training configurations, hyperparameter policies, or stop conditions. Every number is either derived from a measured physical quantity ($t, d, \sigma_h, \sigma_\varepsilon$) or belongs to a labelled worked example. The "indicators" in §4.3 are interpretation aids, not decision thresholds.
>
> **Legend.** **[V]**: checked numerically on analytic 1-D phantoms while drafting (inline computation, no files kept). **[A]**: a papyrological or acquisition assumption to confirm on data where the answer is already known.

---

## 0. Premise corrections (read first)

1. **Sub-voxel recto ink is not an odd-parity signal.** On a uniform sheet, a film with areal excess $a$ on the recto face is, to first order, *exactly* the same as shifting the sheet by $a/2$ and thickening it by $a$ (Theorem 1, §3.2; [V] residual $5\times10^{-17}$). As a result: (i) every odd operator that is robust to errors in the midplane estimate cannot see the film ([V]: its response scales as $a^2$). (ii) A per-ray forward model with free centre and thickness cannot estimate $a$ at all (VIF $=\infty$). What the data do record is **where the faces are**. The letters live in the *tangential* structure of the recto-face height map $\zeta_r(u,v)$ and the areal-mass map $m_0(u,v)$. Parity therefore enters as **recto-face vs verso-face relief** (§3.2 b1), not as a pointwise odd moment. Pointwise odd invariants still detect **sub-surface** asymmetry (§3.2 b2).
2. **One eigendecomposition cannot give the fibre frame.** Papyrus is a 0°/90° cross-laminate. Any window that spans the whole sheet averages the two fibre directions into a nearly isotropic tangential tensor. Take $\mathbf n$ from a sheet-scale tensor and take $(\mathbf e_1,\mathbf e_2)$ from a layer-resolved tangential tensor at depths $\pm t/4$ (§2.4).
3. **Odd quantities need an *oriented* normal.** Eigenvectors have no sign. The orientation has to come from physics: fibre cross-lamination plus roll geometry (§2.3).
4. **Multi-wrap differencing does not cancel rings.** A ring is a thin shell at a single radius, so wraps $w\pm1$ do not contain it. $\xi$ spreads each ring into three copies with weights $(1,-w_+,-w_-)$. What $\xi$ *does* cancel: the intrinsic recto/verso asymmetry of papyrus, smooth backgrounds (cupping, scatter, drift), shared PSF anisotropy, and shared bending of the stack. The price is noise variance ×1.5 at $\beta=1$; use the least-squares weight $\hat\beta$ (§3.3).
5. **"Fused" cannot be observed below $g_{\min}$.** Report the resolved gap together with its detectability bound. Count hidden sheets with the areal-mass coordinate, which is Lagrangian: it does not change when the stack is compressed along $\mathbf n$ (§2.6).
6. **Sampling and padding can manufacture parity.** Linear interpolation blurs each sample by variance $f(1-f)$, where $f$ is the fractional offset. Two mirror samples therefore get different blur, giving a spurious odd part of up to $\tfrac1{16}\max\lvert P''\rvert\approx0.010$ (normalised units, $\sigma_h=1.2$; [V] 0.0102). That is comparable to ink-level signals. Prefiltered cubic B-splines bring it down to $6.7\times10^{-4}$ [V]. Reflect padding forces even symmetry at the cube faces.

---

## 1. Imaging model, units, conventions

Voxel units throughout ($\Delta = 8$–$9.4\,\mu$m).

$$I(\mathbf x)=(h*\mu)(\mathbf x)+B(\mathbf x)+R(\rho(\mathbf x))+\varepsilon(\mathbf x) \tag{1.1}$$

- **$h$: even effective PSF.**
  - *No phase retrieval (TIE, single material).* The projection of $\nabla^2\delta$ equals $\nabla_\perp^2$ of the projection, so FBP returns $\mu - z_{\rm eff}\nabla^2\delta$. With $\delta\propto\mu$ this is the fixed kernel $h=G_\Sigma-c_{pc}\nabla^2G_\Sigma$ (bright fringe on the dense side).
  - *Paganin-retrieved data:* $h=G_\Sigma*\mathcal P$.
  - *Across a locally planar sheet:* $h_n(s)=g_{\sigma_n}(s)-c_{pc}\,g''_{\sigma_n}(s)$, with $\int h_n=1$ and $\int s^2h_n=\sigma_n^2-2c_{pc}=:\sigma_h^2$.
- **$B$: smooth background.** Cupping/beam hardening, scatter, flat-field drift, local-tomography offset. Assumed affine on the scale of one pitch $d$.
- **$R(\rho)$: rings.** $\rho$ is the distance to the rotation axis. Using it needs the cube offset and the axis position (optional input).
- **$\varepsilon$: noise.** Standard deviation $\sigma_\varepsilon$, correlation length $\approx\sigma_h$.

**Normalisation.** $\hat I=(I-I_{\rm air})/(I_{\rm pap}-I_{\rm air})$, using the two histogram modes, so air → 0 and papyrus → 1. All amplitudes below are in these units.

**Stack model** along the normal coordinate $\zeta$ of sheet $j$ ($\zeta>0$ toward its recto face):

$$\mu(\zeta)=\rho_j\,\mathbf 1(\lvert\zeta\rvert<t_j/2)+p_j(\zeta)+a_j\,\delta_D(\zeta-t_j/2)+\text{(neighbours)} \tag{1.2}$$

- $\rho_j$: compaction.
- $p_j$: intrinsic intra-sheet profile (recto/verso layer difference, burnishing). It does not depend on ink and is statistically shared between wraps.
- $a_j$: ink areal excess, in **voxel-equivalent papyrus thickness**. For example, $a=0.1$ means 0.8–0.94 µm of material at papyrus density.

**Conventions [A].**
- The recto is the layer whose fibres run perpendicular to the roll axis. It carries the text and faces the roll centre.
- The roll axis is roughly the scanner $\hat{\mathbf z}$ axis.
- Geometry is parallel-beam synchrotron with slice-wise reconstruction.

**Worked example (used for every number below).** $\Delta=8\,\mu$m, $t=12$, $d=24$ ($g=12$), $\sigma_h=1.2$, $\sigma_\varepsilon=0.1$. Operator scales follow from physical relations; substitute your measured $t$ and $d$:

| scale | relation | example | role |
|---|---|---|---|
| $\sigma_f$ | ≈ $\sigma_h$ ≈ crack half-width | 1.0 | gradient, fine Hessian, crackle |
| $\sigma_e$ | ≈ $1.25\sigma_h$; needs $t,g \ge 4\sigma_{\rm tot}$, $\sigma_{\rm tot}^2=\sigma_h^2+\sigma_e^2$ | 1.5 | face locator |
| $\rho_f$ | ≤ $t/6$ | 2 | layer-resolved fibre tensor |
| $\rho_n$ | ≥ max$(t,g)/2$; $d/2$ meets both bounds | 12 | sheet normal |
| $\sigma_o$ | $t/2$ (scale-normalised slab response peaks there [V]) | 6 | sub-surface odd invariant |
| log-Gabor | centred at cube spectral peak $1/\bar d$, ≈1 octave | — | phase, pitch |

---

## 2. Problem 1: deterministic local sheet frame

### 2.1 Gaussian jet and steering

$$L^{\sigma}_{\boldsymbol\alpha}=\partial^{\boldsymbol\alpha}(G_\sigma*\hat I),\qquad (\mathbf u\cdot\nabla)^kL^{\sigma}=\sum_{\lvert\boldsymbol\alpha\rvert=k}\frac{k!}{\boldsymbol\alpha!}\,\mathbf u^{\boldsymbol\alpha}\,L^{\sigma}_{\boldsymbol\alpha} \tag{2.1}$$

The jet is separable. All partials up to order $m$ cost $P(m)=\binom{m+1}{1}+\binom{m+2}{2}+\binom{m+3}{3}$ 1-D passes (staged $z\to y\to x$), so $P(2)=19$, $P(3)=34$, $P(4)=55$. Notation: $L_k:=(\mathbf n_r\cdot\nabla)^kL$. Steering needs no interpolation, so it is parity-safe.

### 2.2 Sheet normal: structure tensor with normalised convolution

$$\mathbf J_\rho=\frac{G_\rho*\big(c\,\nabla L^{\sigma_f}\nabla L^{\sigma_f\top}\big)}{G_\rho*c},\qquad \lambda_1\ge\lambda_2\ge\lambda_3,\qquad \mathbf n=\mathbf v_1 \tag{2.2}$$

- **Certainty $c$.** $c=0$ outside the cube and in inclusion/streak zones (D10), $c=1$ elsewhere. This replaces padding.
- **Scale.** Choose $\rho_n\gtrsim\max(t,g)/2$ so that every point, including the sheet midplane and the gap centre, has a face within about $1\rho$. Otherwise, inside thick sheets, $\mathbf v_1$ locks onto the across-fibre direction. Upper bounds: $\rho_n$ well below the local radius of curvature and below the distance to any non-parallel family. The curvature of an intact scroll only costs $\lambda_2/\lambda_1\approx(\rho_n/R)^2$, which is negligible.
- **Accuracy.** Planarity is $c_p=(\lambda_1-\lambda_2)/\lambda_1$. First-order perturbation theory gives the orientation error ([V] by Monte Carlo: within 3% for $N_{\rm eff}\ge2000$; up to 12% at $N_{\rm eff}=200$ with SNR 0.5):

$$\delta\theta_{\rm rms}\approx\frac{\sqrt{2\lambda_1\lambda_3/N_{\rm eff}}}{\lambda_1-\lambda_3},\qquad N_{\rm eff}\approx\Big(1+\frac{\rho_n^2}{\sigma_f^2}\Big)^{3/2}\bar c \tag{2.3}$$

  In the example, $N_{\rm eff}\approx1.7\times10^3$; at gradient SNR 1 this gives $\delta\theta\approx2.7°$.
- **Eigen-solver.** Closed form, Appendix A.
- **Interpolation.** Interpolate $\mathbf J$ (or $\mathbf n\mathbf n^\top$) and re-extract the eigenvector; never interpolate $\mathbf n$ itself, because of its sign ambiguity.

**Why the structure tensor rather than the Hessian for $\mathbf n$.** The structure tensor is PSD and smooth, and it is defined in both sheets and gaps. At sheet faces, $L_{nn}=0$, so the dominant Hessian eigenvalue along $\mathbf n$ vanishes and the Hessian eigenvector can switch to in-plane fibre curvature. The Hessian's strongest case is real: it needs no integration window, so it is sharper near crossings and folds, and its sign separates sheet from gap. The monogenic phase (§2.5) supplies that sign information. The fine Hessian $\mathbf H^{\sigma_f}$ is used for crackle (§3.1) and blobness (D10).

### 2.3 Orientation $\mathbf n\to\mathbf n_r$ ("recto pointer")

Each cue is a vector that does not change under $\mathbf n\to-\mathbf n$.

- **Fibre cue.** Let $P_T=\mathbb I-\mathbf n\mathbf n^\top$ and $\mathbf a=P_T\hat{\mathbf z}/\lVert P_T\hat{\mathbf z}\rVert$ (the axial direction within the sheet). Let $\mathbf f^\pm, c^\pm$ be the fibre direction and coherence of the half-layers at $\zeta=\pm t/4$ (§2.4). Then

$$\mathbf V_f=c^+c^-\big[(\mathbf a\cdot\mathbf f^-)^2-(\mathbf a\cdot\mathbf f^+)^2\big]\,\mathbf n \tag{2.4}$$

  Flipping $\mathbf n$ swaps the two sides and the sign of the bracket, so $\mathbf V_f$ is unchanged. Because recto fibres run perpendicular to the axis, $\mathbf V_f$ points toward the recto layer. If the sheet is rotated in-plane by $\psi$ relative to the axis, the bracket equals $\cos2\psi$, so the cue is valid for $\lvert\psi\rvert<45°$.
- **Curvature cue.** $\mathbf V_c=-\mathbf T(\nabla\cdot\mathbf T)=-(\nabla\cdot\mathbf n)\,\mathbf n$ with $\mathbf T=\mathbf n\mathbf n^\top$. This follows from $\nabla\cdot\mathbf T=(\mathbf n\cdot\nabla)\mathbf n+(\nabla\cdot\mathbf n)\mathbf n$ and $\mathbf n\perp(\mathbf n\cdot\nabla)\mathbf n$. It points to the centre of curvature without any sign alignment: inward for an intact wrap, unreliable in crush zones. Use it as a unit vector with confidence $c_c=c_p\min(1,\lvert\nabla\cdot\mathbf n\rvert\rho_V)$.
- **Geometric cue** (only if the roll centre is known in cube coordinates): $\mathbf V_g=-\hat{\boldsymbol\rho}$.

**Fusion.**

$$\bar{\mathbf V}=w_f\frac{G_{\rho_V}*(c_{fp}\mathbf V_f)}{G_{\rho_V}*c_{fp}}+G_{\rho_V}*\big(w_c c_c\hat{\mathbf V}_c+w_g\mathbf V_g\big),\qquad \mathbf n_r=\operatorname{sgn}(\mathbf n\cdot\bar{\mathbf V})\,\mathbf n,\qquad c_o=\frac{\lvert\mathbf n\cdot\bar{\mathbf V}\rvert}{G_{\rho_V}*\lVert\cdot\rVert} \tag{2.5}$$

Here $c_{fp}$ is the indicator of foot points, $\rho_V\approx d$ to $2d$, and the denominator of $c_o$ is the smoothed norm of the summed votes. Across a fold the two limbs vote in opposite directions, so $c_o\to0$ there without any extra logic. There is no circularity in the computation order: the unoriented phase $\lvert\phi\rvert$ and the foot points $\Pi$ (§2.5) do not depend on the sign of $\mathbf n$ (the product $\zeta\mathbf n$ is sign-invariant), so the fibre votes can be computed before orientation.

### 2.4 Fibre frame (layer-resolved)

Use a small-scale tensor $\mathbf J_{\rho_f}$ built from the same outer products as §2.2. With $\rho_f\le t/6$, leakage across the recto/verso layer boundary is at most 7%. At foot point $\mathbf x_c$ and depth $\pm t/4$, with canonical tangent basis $\mathbf u=\mathbf a$, $\mathbf v=\mathbf n\times\mathbf a$ and a Gaussian in-plane stencil $\{(a_k,b_k),\omega_k\}$ of radius 3–4 fibre widths:

$$\mathbf M^\pm=\sum_k\omega_k\,[\mathbf u\ \mathbf v]^\top\mathbf J_{\rho_f}\!\big(\mathbf x_c\pm\tfrac t4\mathbf n+a_k\mathbf u+b_k\mathbf v\big)[\mathbf u\ \mathbf v]$$

$$\theta^\pm=\tfrac12\operatorname{atan2}(2M_{uv},M_{uu}-M_{vv})+\tfrac\pi2,\qquad c^\pm=\frac{\sqrt{(M_{uu}-M_{vv})^2+4M_{uv}^2}}{M_{uu}+M_{vv}} \tag{2.6}$$

- $\theta$ is the fibre angle measured from the axial direction; the major eigenvector of $\mathbf M$ runs *across* the fibres.
- After orientation: $\mathbf e_1=\cos\theta^r\mathbf u+\sin\theta^r\mathbf v$ is the recto fibre direction, with sign fixed by $\mathbf e_1\cdot\mathbf v>0$; then $\mathbf e_2=\mathbf n_r\times\mathbf e_1$.
- Cross-lamination defect: $\Delta_\perp=\lvert\cos(\theta^+-\theta^-)\rvert$, ≈0 for an intact two-layer sheet.
- Dense $\mathbf e_1$: splat $(\cos2\theta^r,\sin2\theta^r)$ by normalised convolution, then halve the angle.

### 2.5 Sheet coordinate: phase, pitch, depth, wrap index

Monogenic signal, with $\mathcal F$ the FFT under the convention $f(\mathbf x)=\int F(\mathbf k)e^{+2\pi i\mathbf k\cdot\mathbf x}d\mathbf k$:

- $\mathcal F[e]=\mathcal B\,\mathcal F[\hat I]$ and $\mathcal F[\mathbf r]=-i(\mathbf k/\lVert\mathbf k\rVert)\,\mathcal B\,\mathcal F[\hat I]$, which maps $\cos\mapsto\hat{\mathbf k}\sin$ [V].
- $\mathcal B$ is a radial log-Gabor filter centred at the spectral peak $1/\bar d$ of the cube, bandwidth ≈1 octave ($\sigma_\omega\approx0.75$).

$$q=\mathbf n_r\cdot\mathbf r,\qquad A=\sqrt{e^2+\lVert\mathbf r\rVert^2},\qquad \phi_r=\operatorname{atan2}(q,e),\qquad \nabla\phi_r=\frac{e\nabla q-q\nabla e}{e^2+q^2} \tag{2.7}$$

$$d=\frac{2\pi}{\mathbf n_r\cdot\nabla\phi_r},\qquad \zeta=\frac{\phi_r\,d}{2\pi},\qquad \Pi(\mathbf x)=\mathbf x-\zeta\,\mathbf n_r,\qquad w=\frac{\mathcal U_{\mathbf n_r}[\phi_r]}{2\pi} \tag{2.8}$$

- $\phi_r=0$ at midplanes, $\pm\pi$ at gap centres, and increases along $\mathbf n_r$.
- The pitch $d$ needs no phase unwrapping.
- $w$ is a *relative* wrap index, obtained by unwrapping along $\mathbf n_r$. It is local and needs no segmentation.
- Depth-linearity error of $\zeta$ [V]: at 1 octave, ≤0.13 vox over duty cycles $t/d\in[0.25,0.75]$ and 0.001 vox at duty 0.5; at 1.5 octaves, up to 0.64 vox. Faces are refined afterwards (§3.2).

**FFT-free alternative.**
- Depth: $\zeta\approx-L_1/L_2$ at $\sigma_o$, valid for $\lvert\zeta\rvert\lesssim t/2$.
- Pitch (Rice estimator): $d\approx2\pi\sqrt{\langle L_1^2\rangle/\langle L_2^2\rangle}$ at $\sigma=d/4$. Exact for a sinusoid; bias ≤0.3% on slab trains with duty 0.25–0.75 [V].

### 2.6 Thickness, gap, adhesion, mass coordinate

**Thickness.** Take the profile $p(\zeta)=\hat I(\Pi+\zeta\mathbf n_r)$ on $\lvert\zeta\rvert\le d/2$, sampled with cubic B-splines:

$$m_0=\int p\,d\zeta,\qquad m_2=\frac{\int\zeta^2p\,d\zeta}{m_0},\qquad \hat t=\sqrt{12\,(m_2-\sigma_h^2)},\qquad \rho_{\rm rel}=\frac{m_0}{\hat t} \tag{2.9}$$

The areal mass $m_0$ is invariant to blur and to the phase-contrast term ($\int h=1$, $\int g''=0$), and is exact for a periodic stack [V]. The error in $\hat t$ is below 0.7% for $g\ge2.5\sigma_h$ [V].

**Gap.**
- Width: $\hat g=d-\hat t$.
- Gap contrast: $\gamma=1-\hat I\vert_{\phi_r=\pm\pi}=\operatorname{erf}\!\big(g/(2\sqrt2\sigma_h)\big)$ [V], which gives a small-gap estimate $\hat g_\gamma=2\sqrt2\,\sigma_h\operatorname{erf}^{-1}(\gamma)$.
- Detectability, with $\sigma_\gamma=\sigma_\varepsilon/\sqrt{N_T}$ over $N_T$ independent tangential samples:

$$g_{\min}=2\sqrt2\,\sigma_h\operatorname{erf}^{-1}(k\sigma_\gamma)\approx\sqrt{2\pi}\,\sigma_h\,k\,\sigma_\gamma \tag{2.10}$$

  Example with $k=3$: 0.92 vox for a single ray, 0.18 vox with $N_T=25$. Below $g_{\min}$, "fused" and "sub-resolution gap" are the same observation.
- Adhesion indicator: $\chi=1-\gamma$, plus the flag $\hat g<g_{\min}$.

**Mass coordinate.** Define $m(s)=M_1^{-1}\int_{s_0}^{s}\hat I\,ds'$ along $\mathbf n_r$, starting from a gap centre. $M_1$ is the median $m_0$ over isolated sheets ($\gamma>0.8$, high $c_p$).
- Uniaxial compression along $\mathbf n$ conserves mass per area, so $m$ is Lagrangian: interfaces sit at integer $m$ even when no gap is visible.
- Fused count: $N_f=M_{\rm period}/M_1$.
- It breaks under in-plane stretch (by the area Jacobian) and under non-uniform carbonisation loss.

**PSF calibration.** Fit $\sigma_h$, and $c_{pc}$ if the data are unretrieved, by least squares on the even profile $E(\zeta)$ of isolated sheets.

---

## 3. Problem 2: unsegmented ink and multi-wrap innovation channels

**Sampling notes (mathematical reasons, not policy).**
- Any parity- or difference-type comparison should use grid-steered jets, mirror-symmetric sampling about grid voxels, or prefiltered cubic B-splines; trilinear interpolation adds the bias in §0.6.
- Reflect padding should be avoided.
- Per-sheet quantities live at foot points (voxels with $\lvert\zeta\rvert<\tfrac12$, so $N_{fp}\approx N/d$) and are pulled back to every voxel through $\Pi$.

### 3.1 (a) Surface crackle and roughness, orthogonal to $\mathbf n$

Use the frame $(\mathbf n_r,\mathbf e_1,\mathbf e_2)$ at $\Pi(\mathbf x)$ and the jet at $\sigma_c$ (≈ crack half-width; $\sigma_f$ in the example). With the tangential Hessian $h_{ij}=\mathbf e_i^\top\mathbf H\,\mathbf e_j$, $i,j\in\{1,2\}$:

$$E_{\rm fib}=h_{22}^2,\qquad E_{\rm off}=h_{11}^2+2h_{12}^2=\big\lVert\mathbf H_T-h_{22}\,\mathbf e_2\mathbf e_2^\top\big\rVert_F^2,\qquad \kappa_c=\frac{E_{\rm off}}{E_{\rm off}+E_{\rm fib}} \tag{3.1}$$

- **Behaviour.** For a line at angle $\theta$ to the fibres with transverse curvature $\kappa$: $E_{\rm off}=\kappa^2(1-\cos^4\theta)$ and $E_{\rm fib}=\kappa^2\cos^4\theta$. So fibres alone give $\kappa_c=0$, and an isotropic crack network gives $\kappa_c=5/8$. For dark cracks only, use the PSD part $\mathbf H_T^+$.
- **Evaluation depths.** Recto skin at $\zeta=\zeta_r-\ell$, verso skin at $\zeta=\zeta_v+\ell$, with $\ell\approx\sigma_c+\sigma_h$. $\langle\cdot\rangle$ denotes the in-plane stencil average at scale $\rho_c$.

**Odd texture contrast.**

$$\Delta_C=\langle E_{\rm off}\rangle_{\text{recto skin}}-\langle E_{\rm off}\rangle_{\text{verso skin}} \tag{3.2}$$

- Carbonisation cracks hit both faces and cancel.
- Ink crackle is recto-only and survives.
- Burnishing is recto-only but ink-independent; it is a shared baseline that (c) removes.
- $E_{\rm off}$ is measured in each layer's own fibre frame, so the 90° fibre difference between layers does not bias $\Delta_C$.

**Face micro-geometry** at $\zeta=\zeta_r$. The implicit-function theorem on the iso-surface gives the height slope $\nabla_Th=-\nabla_TL/L_1$ and the second fundamental form $\mathbf{II}=-\mathbf H_T/\lvert L_1\rvert$:

$$S_\perp=\frac{(\mathbf e_1\cdot\nabla L)^2}{L_1^2+\epsilon^2},\qquad S_\parallel=\frac{(\mathbf e_2\cdot\nabla L)^2}{L_1^2+\epsilon^2},\qquad E^{\rm II}_{\rm off}=\frac{E_{\rm off}}{L_1^2} \tag{3.3}$$

Burnishing lowers $S_\parallel$ (fibre relief). Crackle raises $S_\perp$ and $E^{\rm II}_{\rm off}$. Optionally, the in-plane band-pass energy of the relief map $\zeta_r$ (§3.2) measures the crackle of the ink film itself.

### 3.2 (b) Recto/verso parity along $\pm\mathbf n$

**Parity ledger.** The odd part $O(\zeta)=\tfrac12[P(\zeta)-P(-\zeta)]$ about an estimated midplane collects:

| term | odd part | consequence |
|---|---|---|
| symmetric sheet and gaps, any even $h$ (incl. phase contrast), constant offset | 0 | — |
| midplane error $\delta$ | $-\delta E'(\zeta)$ | dominant; dwarfs ink unless removed |
| recto face film $a$ | ≡ shift $a/2$ + thickening $a$ | invisible to shift-robust odd operators (Thm 1) |
| sub-surface excess at depth $\ell$ | $O(a\ell)$ | visible to $\tilde Q$ (b2) |
| linear background $b\zeta$ | $b\zeta$ | remove ($\hat b$) or difference (c) |
| intrinsic layer asymmetry $p^{\rm odd}$ | $p^{\rm odd}$ | shared between wraps, so (c) removes it |
| asymmetric adhesion (fused on one side) | edge-term difference | condition on $(g_+,g_-)$ |
| linear interpolation | $\tfrac14\Delta[f(1-f)]\,P''$ | avoid (§0.6) |

**Theorem 1 (face-film degeneracy).** Let $x_{\rm body}(\zeta;c,t)=H(\zeta-c+\tfrac t2)-H(\zeta-c-\tfrac t2)$ with $H'=h$ (any PSF). Then

$$\partial_cx=h(\zeta-\tfrac t2)-h(\zeta+\tfrac t2),\qquad \partial_tx=\tfrac12\big[h(\zeta+\tfrac t2)+h(\zeta-\tfrac t2)\big]\ \Rightarrow\ h(\zeta-\tfrac t2)=\big(\partial_t+\tfrac12\partial_c\big)x_{\rm body}.\ \blacksquare$$

A film can therefore be identified only through face positions measured against a reference the film does not move: tangential structure, the opposite face, or the neighbours.

#### (b1) Two-face relief decomposition (primary)

**Face location.** At each foot point, locate both faces to sub-voxel precision along $\mathbf n_r$ as the bracketed zero crossings of the steered $L_2^{\sigma_e}$ nearest $\zeta=\pm\hat t/2$. Going in the direction of increasing $\zeta$, $L_2$ changes sign − → + at the recto face and + → − at the verso face. Properties:
- Exactly invariant to affine backgrounds, because $L_2$ annihilates them.
- Unbiased for any even PSF, including phase contrast.
- Interaction bias from the opposite edge [V]: <0.003 vox when gaps and sheets are $\ge4\sigma_{\rm tot}$; 0.06 vox at $3\sigma_{\rm tot}$; 0.38 vox at $2\sigma_{\rm tot}$ (gaps then appear wider).
- Precision: the per-ray CRLB is $\sigma_\zeta=\sigma_\varepsilon\sqrt{2\sqrt\pi\,\sigma_h}$ (0.21 vox in the example). The closed-form locator reaches 1.4–1.8× CRLB. A 2–3-step Gauss–Newton two-edge least-squares fit reaches ≈1.07× and has no interaction bias [V].

**Maps on the sheet manifold.**

$$\tau=\zeta_r-\zeta_v\ \ (\text{even: thickness}),\qquad \mu_c=\tfrac12(\zeta_r+\zeta_v)\ \ (\text{bending}),\qquad m_0\ \ (\text{areal mass, (2.9)}) \tag{3.4}$$

- Ink: $\delta\zeta_r=a$, $\delta\zeta_v=0$, so $\delta\tau=\delta m_0=a$.
- Bending: $\delta\zeta_r=\delta\zeta_v$, so $\delta\tau=0$.

**Parity statistic.** Let $\mathcal B_T$ be a zero-DC tangential band-pass at stroke scales, applied on the manifold through the stencil $\sum_k\omega_kF\big(\Pi(\mathbf x_c+\mathbf r_k)\big)$ with each sample kept only if it has the same wrap index $w$. Over a tangential window $W$:

$$\hat a_{\rm rel}=\mathcal B_T\tau,\qquad \mathcal P_{rv}=\frac{\langle\mathcal B_T\zeta_r,\ \mathcal B_T\tau\rangle_W}{\langle\mathcal B_T\tau,\ \mathcal B_T\tau\rangle_W}\ \approx\ \begin{cases}1&\text{recto-located}\\0&\text{verso-located}\\ \tfrac12&\text{symmetric}\end{cases} \tag{3.5}$$

- $\mathcal B_Tm_0$ is a second estimate of the same $a$ that needs no face localisation.
- **Noise floor:** $\approx1.5\,\sigma_\zeta/\sqrt{N_T}$, i.e. 0.044 vox ≈ 0.35 µm for $N_T=50$.
- **Practical floor:** natural relief clutter. A reference for it is built in: verso faces carry no ink, so compare recto and verso relief spectra in fibre-aligned coordinates (swap the tangential axes between faces). The remaining manufacturing difference (burnishing) can be estimated on ink-free wraps or removed by (c).

#### (b2) Sub-surface odd invariant (closed-form grid operator)

From the jet at $\sigma_o=t/2$, steered along $\mathbf n_r$:

$$Q=L_2L_3-L_1L_4,\qquad \tilde Q=\frac{\sigma_o\,Q}{L_2^2+\epsilon} \tag{3.6}$$

- **Shift invariance.** For $P(\zeta)=S(\zeta-\delta)+a\,o(\zeta)$ with $S$ even, $Q=a\,(S_2o_3-S_4o_1)+O(\delta^3,a\delta,a^2)$. $\delta$ cancels at first order, and because $Q$ is odd under mirroring, the $\delta^2$ term vanishes too ([V]: $\tilde Q\propto\delta^3$, and $\tilde Q\to-\tilde Q$ under $\mathbf n_r\to-\mathbf n_r$).
- **What it sees.** By Theorem 1, a face film enters only at second order ([V]: response $\propto a^2$). Sub-surface excess at depth $\ell$ enters at first order: [V] $\tilde Q\approx0.024,\ 0.037,\ 0.041$ per unit $a$ at $\ell=1,2,3$ vox. That covers burnishing compaction, ink penetration into fibres, and recto/verso layer density differences.
- **Ramp sensitivity.** $L_1\to L_1+b$ gives $\Delta\tilde Q=-\sigma_o b\,L_4/L_2^2$, which is large ([V] −25 per unit $b$). Subtract $\hat b=\mathbf n_r\cdot\nabla(G_{\sigma_B}*\hat I)$ with $\sigma_B\approx2d$, or rely on (c).
- **Cheap foot-point form.** Pre-smooth isotropically with $\sigma_a$, then apply 1-D Gaussian derivatives with $\sigma_b$ along the ray, with $\sigma_a^2+\sigma_b^2=\sigma_o^2$. The scale along $\mathbf n$ is exactly $\sigma_o$ and the tangential scale is $\sigma_a$; the invariance properties above still hold.

**Regime note (a judgement call the data must settle).**
- If ink is a surface film thinner than ~2σ_h (under ~20 µm), only the (b1) maps and the (a) texture can see it.
- If it penetrates at least one voxel, or forms a resolvable layer, $\tilde Q$ sees it pointwise. That is denser and needs no tangential processing.
- Per cube, (b1) costs ≈26.5 GFLOP (S11–S12, S14) and $\tilde Q$ costs ≈8.9 GFLOP (S15) (§4.1). Both are affordable, so there is no need to choose in advance.

**Fused interfaces (identifiability).** If $g_+<g_{\min}$, a sub-resolution air seam of width $g$ contributes $-g\,h(\zeta-\tfrac t2)+O(g^2)$, which is collinear with the film. Only the net interface excess $\tilde a=a-g$ is observable (band mass in units of $M_1$); estimating $a$ and $g$ separately has VIF $=\infty$. Only tangential structure separates them: strokes have sharp edges, seams are smooth.

**Optional CRLB-efficient variant.** Per foot point, a variable-projection fit of (1.1)–(1.2). Nonlinear parameters: $(\zeta_r,\zeta_v,g_\pm)$. Linear amplitudes: body, gap fills, neighbours, ramp. There is no ink regressor (Theorem 1). It returns face positions with $\mathrm{Cov}=\sigma_\varepsilon^2(\mathbf X^\top\mathbf X)^{-1}$ and a VIF per parameter.

### 3.3 (c) Multi-wrap innovation $\xi$

**Correspondence (no winding numbers needed).** From $\mathbf x$, find the iso-phase points on the adjacent wraps: $s_\pm>0$ with $\phi_r(\mathbf x\pm s_\pm\mathbf n_r)\equiv\phi_r(\mathbf x)$. Start at $s=d(\mathbf x)$ and refine with

$$s\leftarrow s-\frac{\mathcal W\big[\phi_r(\mathbf x\pm s\mathbf n_r)-\phi_r(\mathbf x)\big]}{\pm\,\mathbf n_r\cdot\nabla\phi_r}$$

where $\mathcal W$ wraps to $(-\pi,\pi]$; 1–2 steps suffice. Where $N_f>1$ or $A$ is small, use the iso-mass correspondence $m(\mathbf x\pm s\mathbf n_r)=m(\mathbf x)\pm1$ instead. Here "$w\pm1$" means *spatially adjacent* sheets; a fold can make them the same physical wrap, which does not matter for cancelling artefacts.

$$\xi_F(\mathbf x)=F(\mathbf x)-\beta\big[w_+F(\mathbf x^+)+w_-F(\mathbf x^-)\big],\qquad w_\pm=\frac{s_\mp}{s_++s_-} \tag{3.7}$$

Apply it densely to $F=\hat I$ (cubic samples), and per sheet to $F\in\{\zeta_r,\tau,m_0,\Delta_C,\tilde Q,S_\perp\}$ at the neighbours' foot points.

- **Exactness.** If the shared component $B$ is affine in $s$ on $[-s_-,s_+]$, then $\beta=1$ cancels it exactly (these are the Lagrange weights). For smooth $B$ the remainder is $-\tfrac12s_+s_-\,\partial_s^2B(s^*)$.
- **Optimal weight.** Model $F=S+B+N$, with $B$ common to the triplet and $N$ independent across wraps. Then $\mathrm{Var}\,\xi=\sigma_N^2[1+\beta^2(w_+^2+w_-^2)]+(1-\beta)^2\mathrm{Var}B$, minimised by $\beta^*=\mathrm{Var}B/(\mathrm{Var}B+(w_+^2+w_-^2)\sigma_N^2)$. That is exactly the least-squares slope $\hat\beta=\mathrm{Cov}_W(F,\bar F)/\mathrm{Var}_W(\bar F)$ over a tangential window wider than a stroke.
  - The strongest case for $\beta=1$: exact cancellation of affine shared components, with no bias, when artefacts dominate.
  - The strongest case for $\hat\beta$: it never increases variance, and it adapts toward $\beta=1$ by itself where artefacts dominate.
  - Recommendation: $\hat\beta$. At $\beta=1$ with equal spacing, the noise variance is $1.5\sigma_N^2$ (+1.76 dB).
- **Ghosts.** $\xi$ contains $-\beta w_\pm S(\mathbf x^\pm)$: the neighbours' ink, with negative sign and at most half weight. Keep $\xi$ signed (do not square or take absolute values). Ink offset onto the facing verso (mirror text) shows up with the same negative sign in the inner neighbour.

**What the innovation cancels.**

| component | shared by $w\pm1$? | effect on $\xi$ |
|---|---|---|
| intrinsic recto/verso papyrus asymmetry, burnishing baseline | yes | cancelled |
| cupping/beam hardening, scatter, drift, local-tomography offset | yes (smooth) | cancelled to $O(s_+s_-\partial^2B)$ |
| shared bending/compression of the stack (tangential scales ≫ $d$) | yes | cancelled; main gain for relief maps |
| PSF anisotropy, centre-of-rotation error, motion (same $\mathbf n$) | yes | cancelled |
| phase-contrast fringes | only if gap states match | partial; condition on $(g_+,g_-)$ |
| **ring artefacts** | **no** (thin, one radius) | spread into 3 copies $(1,-w_+,-w_-)$ |
| streaks from inclusions | no | not cancelled; use D10 certainty |
| noise, fibre texture, natural relief | no | variance × $[1+\beta^2(w_+^2+w_-^2)]$ |

**Rings need their own operator.** Estimate $\hat r(\rho)$ as the mean high-pass residual over *air* voxels ($\lvert\phi_r\rvert\approx\pi$, $\hat I\approx0$) at fixed $\rho$; ink cannot exist in air. Rings and sheets are separable only if $S_{\rm ring}=1-\langle(\mathbf n\cdot\hat{\boldsymbol\rho})^2\rangle>0$, i.e. the sheets are not concentric with the rotation axis.

### 3.4 Output channels (all deterministic)

| group | channels | defined in |
|---|---|---|
| frame | $\mathbf n_r$, $c_p$, $c_o$, $\mathbf e_1$ ($\theta^r$), $c^\pm$, $\Delta_\perp$ | (2.2)–(2.6) |
| coordinates | $\zeta/\hat t$; $\delta_r=\zeta-\zeta_r(\Pi)$ (signed distance to the recto face); $w$; $m$ | (2.8), §2.6, §3.2 |
| stack | $d$, $\hat t$, $\rho_{\rm rel}$, $\hat g$, $\chi$, $N_f$ | §2.5–2.6 |
| (a) crackle | $\Delta_C$, $\kappa_c$, $S_\perp$, $S_\parallel$, $E^{\rm II}_{\rm off}$ | (3.1)–(3.3) |
| (b) parity | $\zeta_r$, $\zeta_v$, $\tau$, $m_0$, $\mathcal B_T\tau$, $\mathcal P_{rv}$, $\tilde Q$, $\tilde a$ (fused) | (3.4)–(3.6) |
| (c) innovation | $\xi_{\hat I}$, $\xi_{\zeta_r}$, $\xi_\tau$, $\xi_{m_0}$, $\xi_{\Delta_C}$, $\xi_{\tilde Q}$, $\hat\beta$ | (3.7) |
| uncertainty | $\delta\theta$, $\sigma_\zeta$, VIF, directional validity masks | (2.3), §3.2, §4.2 |

---

## 4. Problem 3: complexity and failure diagnostics

### 4.1 Operation counts per 256³ cube (worked example)

**Counting conventions.**
- $N=256^3=16{,}777{,}216$. FIR Gaussian taps $K(\sigma)=2\lceil3\sigma\rceil+1$; truncating at ±4σ multiplies the FIR rows by ≈4/3.
- One separable pass costs $2KN$ FLOP (one FMA = 2 FLOP). Unfused traffic is $8N$ B = 128 MiB per pass (fp32 read + write).
- Pointwise kernels are counted with transcendental functions = 20 FLOP and a cubic B-spline sample = 160 FLOP.
- Foot points: $N_{fp}=N/d=699{,}050$.
- **Convolution rows are exact; pointwise rows are counts under these conventions.**

| stage | passes × taps | FLOP/voxel | GFLOP | GB moved (unfused) |
|---|---|---|---|---|
| S1 fine jet, orders 0–3, $\sigma_f=1$ | 34 × 7 | 476 | 7.99 | 4.56 |
| S2 edge jet, orders 1–2, $\sigma_e=1.5$ | 18 × 11 | 396 | 6.64 | 2.42 |
| S3–S4 outer products + integrate $\rho_n=12$ (FIR) | 18 × 73 | 2 634 | 44.19 | 3.02 |
| S5 integrate $\rho_f=2$ | 18 × 13 | 468 | 7.85 | 2.42 |
| S6 closed-form eigen ($\lambda_{1..3}$, $\mathbf v_1$, $\mathbf v_2$) | — | 220 | 3.69 | 1.01 |
| S7 monogenic (1 forward + 4 inverse rFFT, phase, pitch) | — | 377 | 6.33 | 2.97 |
| S8–S10 foot points, fibre tensors (2 depths × 25-point stencil), recto pointer | 9 (IIR) | 471 | 7.89 | 1.62 |
| S11–S12 face locator (2 × 13 ray samples), mass/gap moments (49 samples) | 6 | 541 | 9.09 | 1.47 |
| S13 crackle/roughness: frame, energies, smoothing, skin/face stencils | 30 | 1 087 | 18.24 | 5.23 |
| S14 relief maps: splat + tangential band-pass (9×9 stencil) | 15 × 11 | 1 039 | 17.43 | 2.01 |
| S15 $\tilde Q$ at foot points (pre-smoothing + 51 ray samples) | 6 | 531 | 8.91 | 0.81 |
| S16 innovation: dense $\xi_{\hat I}$ (cubic) + per-sheet $\xi_F$ + $\hat\beta$ | 9 | 1 077 | 18.06 | 2.05 |
| S0, S17 normalisation, diagnostics (residues, mixing, blobness, masks, VIF) | — | 306 | 5.14 | 1.11 |
| **total, FIR reference** | | **9 623** | **161.4** | **30.7** |
| total with recursive (Young–van Vliet, 14 FLOP/axis) Gaussian for $\rho_n$ | | 7 247 | 121.6 | ≈30 |

**Scaling.** FIR rows scale with $\sigma$ ($K\approx6\sigma+1$); foot-point rows with $1/d$; FFT rows with $N\log N$. Using the dense steerable $\tilde Q$ (orders 1–4 at $\sigma_o$, 54 × 37 passes) instead of foot-point rays adds 67.0 GFLOP and 7.2 GB.

### 4.2 Memory, time, valid support

**Memory.**

| item | size |
|---|---|
| one fp32 volume | 67,108,864 B (64 MiB) |
| naive "keep every intermediate" peak | ≈65 volumes ≈ 4.1 GiB |
| streamed (jet x-stage fused into its contractions, tensors freed after eigen) | ≈28 volumes ≈ 1.75 GiB |
| fp16 storage of smoothed intermediates (fp32 accumulation) | ≈0.9 GiB |
| foot-point tables | ≈0.7 M × 40 floats ≈ 112 MB |

**Time per cube** (estimate). Time ≈ max(FLOP / (0.35 × peak), bytes / (0.7 × bandwidth)), using the unfused traffic. Kernel fusion typically cuts traffic 3–5×.

| hardware | compute-bound | traffic-bound (unfused) | estimate |
|---|---|---|---|
| T4 (8.1 TFLOP/s, 320 GB/s) | 57 ms | 137 ms | ≈0.14 s (≈0.06 s fused) |
| L4 (30.3, 300) | 15 ms | 146 ms | ≈0.15 s (≈0.04 s fused) |
| A100-40GB (19.5, 1555) | 24 ms | 28 ms | ≈0.03 s |
| H100 SXM (67, 3350) | 7 ms | 13 ms | ≈0.01 s |
| CPU, 16 cores AVX2 (~1 TFLOP/s, 60 GB/s) | 0.46 s | 0.73 s | ≈0.5–1.5 s optimised; ≈20–60 s with single-threaded `scipy.ndimage` |

**Valid support** without any external halo. A ray operator with half-length $S$ is valid at $\mathbf x$ only if $\mathbf x\pm S\mathbf n_r$ stays inside the cube; the valid fraction is $\prod_a(1-2S\lvert n_a\rvert/256)$:

| operator | half-length | $\mathbf n=\hat{\mathbf x}$ | $\mathbf n=(1,1,1)/\sqrt3$ | isotropic mean |
|---|---|---|---|---|
| structure tensor, plain convolution | 39 (isotropic) | 0.336 | 0.336 | 0.336 |
| structure tensor, normalised convolution | — | ≈1 (larger $\delta\theta$ near faces) | ≈1 | ≈1 |
| face locator / mass moments | 16.5 | 0.871 | 0.793 | 0.817 |
| $\tilde Q$ rays | 25.5 | 0.801 | 0.694 | 0.726 |
| innovation $\xi$ | 43.5 | 0.660 | 0.519 | 0.561 |

So without context, roughly 45% of voxels have incomplete support for $\xi$. If neighbouring data are available, a halo of ≈48 voxels (a 352³ input, ×2.6 compute) makes the entire cube valid.

### 4.3 Failure diagnostics (continuous indicators, not gates)

| id | geometry break | closed-form indicator | interpretation |
|---|---|---|---|
| D1 | weak or noisy sheet | $c_p$; $\delta\theta$ (2.3) | ray operators misregister tangentially by $s\,\delta\theta$ |
| D2 | crossing families: radial cracks, folds, contacts | $\hat\alpha=2\arctan\sqrt{\lambda_2/\lambda_1}$ | exact for two equal-weight plane families [V]; general weights: $\lambda_{1,2}=\tfrac12(w_a+w_b)\pm\tfrac12\sqrt{(w_a-w_b)^2+4w_aw_b\cos^2\alpha}$ |
| D3 | sheet termination, merge (pinch), split (delamination), tear | phase residues $\Gamma=\sum_{\square}\mathcal W(\Delta\phi_r)\in\{0,\pm2\pi\}$ per grid plaquette where $A>A_{\min}$ | topological and threshold-free: a regular stack has $\Gamma\equiv0$ |
| D4 | zero-gap crushed pinch | $\Delta N=M_{\rm period}/M_1-1$ | ≈ number of hidden fused sheets; also catches uniformly fused stacks, which have no dislocation |
| D5 | unresolved adhesion | $\chi=1-\gamma$; $\hat g<g_{\min}$ (2.10) | "fused" is undecidable; film and seam are confounded ($\tilde a=a-g$) |
| D6 | biased face positions | $\min(\hat g,\hat t)<4\sigma_{\rm tot}$ | zero-crossing interaction bias (§3.2 b1); switch to the two-edge least-squares fit or the mass coordinate |
| D7 | fold, sharp bend, orientation conflict | $c_o\to0$ while $c_p$ is high; $\lvert\nabla\cdot\mathbf n\rvert\gtrsim1/(2\rho_n)$ | recto pointer cancels across limbs; odd channels change sign across the fold |
| D8 | fibre cue unusable | $1-(\mathbf n\cdot\hat{\mathbf z})^2\to0$; $c^\pm$ low; $\lvert\cos2\psi\rvert$ small | sheet perpendicular to the axis, or rotated more than 45°: orient from $\mathbf V_c$, $\mathbf V_g$ only |
| D9 | delamination, single layer | one coherent fibre layer; $m_0\approx M_1/2$ | two half-sheets inflate the phase count; cross-check with D4 |
| D10 | mineral inclusion | $z_I=(\hat I-1)/s_{\rm pap}\gg1$ ∧ fine-Hessian blob ($\mu_{1,2,3}<0$, $\lvert\mu_3\rvert/\lvert\mu_1\rvert$ near 1) ∧ low planarity | certainty $c=0$ in the dilated blob. Streaks (parallel beam, slice-wise FBP) stay within the inclusion's $z$-range with amplitude $\propto1/r_{xy}$, so set $c=\min(1,r_{xy}/r_0)$ there |
| D10′ | metal-bearing ink | thin, dense, layer-conformal, at $\delta_r\approx0$ | not an inclusion; masking it with D10 would delete signal (lead has been reported in some Herculaneum inks) |
| D11 | rings | $S_{\rm ring}$; $\hat r(\rho)$ over air voxels | rings and sheets are degenerate if sheets are concentric with the rotation axis |
| D12 | cube boundary | directional validity (§4.2) | carry masks; reflect padding fabricates parity |
| D13 | normalisation | air fraction ($\hat I<0.5$) is tiny | a fully fused cube has no air mode; use scan-level calibration |

**Error budget for the relief and parity channels** (example values):

| source | magnitude | handled by |
|---|---|---|
| noise, per ray / 50 rays | 0.31 / 0.044 vox | tangential averaging |
| interpolation, linear / cubic B-spline | ≤0.010 / 6.7·10⁻⁴ (normalised) | cubic or grid jets [V] |
| affine background, effect on face positions | 0 | $L_2$ annihilates affine |
| quadratic background $\tfrac12\kappa_B\zeta^2$ | face shift $-\kappa_B/L_2'$ | (c) |
| orientation error $\delta\theta$ | $\le s\,\delta\theta^2/2$ (0.008 vox at $s=6$, $\delta\theta=0.05$) | — |
| opposite-edge interaction | <0.003 vox if $g,t\ge4\sigma_{\rm tot}$ | D6 [V] |
| midplane error $\delta$ in $\tilde Q$ | $O(\delta^3)$ | — [V] |

---

## Appendix A: closed-form 3×3 symmetric eigen-decomposition (Smith 1961)

$$m=\tfrac13\operatorname{tr}\mathbf J,\quad \mathbf K=\mathbf J-m\,\mathbb I,\quad p=\sqrt{\operatorname{tr}(\mathbf K^2)/6},\quad q=\tfrac12\det\mathbf K,\quad \varphi=\tfrac13\arccos\!\big(\operatorname{clamp}(q/p^3,-1,1)\big)$$

$$\lambda_1=m+2p\cos\varphi,\qquad \lambda_3=m+2p\cos\!\big(\varphi+\tfrac{2\pi}{3}\big),\qquad \lambda_2=3m-\lambda_1-\lambda_3$$

- If $p=0$ (isotropic), all eigenvalues equal $m$.
- $\mathbf v_1$: of the three cross products of rows of $\mathbf J-\lambda_1\mathbb I$, take the longest and normalise. This is ill-conditioned only when $\lambda_1\approx\lambda_2$, which $c_p$ already flags.
- Cost: ≈100 arithmetic FLOP plus 4 transcendentals (sqrt, arccos, cos, sin) per voxel for $(\lambda,\mathbf v_1)$; ≈50 more for $\mathbf v_2$.

## Appendix B: ML-free phantom checks (suggested)

Build analytic stacks with:
- slabs of thickness $t$ at pitch $d$;
- an even PSF including the $-c_{pc}g''$ term;
- affine plus quadratic background;
- one ring placed on a face;
- random tilt and sub-voxel offsets;
- Dirac films at recto faces, and sub-surface excess at depth $\ell$.

Expected results:
- $m_0$ is exact.
- Face positions are unbiased when $g,t\ge4\sigma_{\rm tot}$.
- $\tilde Q\propto\delta^3$ and $\tilde Q$ is blind to face films.
- $\xi\equiv0$ for affine $B$.
- The ring is spread into three copies.
- $\mathcal P_{rv}=1$ for recto films.
- VIF $=\infty$ for film vs seam when $g<g_{\min}$.

Every [V] statement above came from 1-D versions of these phantoms. 3-D versions would additionally test steering, orientation, the fibre vote, and the directional validity masks.
