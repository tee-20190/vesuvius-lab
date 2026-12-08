# GPT-6-Pro `#360` — PHerc. Paris. 4 Target Map & Dec 2026 Progress Prize Red-Team Synthesis

> **Provenance:** Extracted read-only from ChatGPT export archive (`conversations-003.json` index `[59]`, conversation `#360` `Completed Reports Review`, id `6b0cf1f2-5028-83ea-a0f3-f260fd6837b7`, date `2026-11-30`, model `gpt-6-pro`), `domain_packets/07b_lidar_archaeology_oct21_to_nov_and_vesuvius.md`, and `merged/unlinked_complete.md` (`[284]`).
> **Companion verbatim reports:** [`PARIS4_PAPYROLOGY_TARGET_MAP.md`](PARIS4_PAPYROLOGY_TARGET_MAP.md) (`[286]`), [`../strategy/DEC_PRIZE_JUDGE_REDTEAM.md`](../strategy/DEC_PRIZE_JUDGE_REDTEAM.md) (`[285]`).

## Unlinked Artifact `[284]` — `PHerc. Paris. 4 Target Map` Summary

- **`[284]` `PHerc. Paris. 4 Target Map`** (2026-11-30, 64,301 B) — *Widget-state JSON report*: Static ChatGPT widget export containing a `PHerc. Paris. 4` (Scroll 1) *subscriptio*/*titulus* search target map ranking 7 physical zones (col. -1 immediately below final text through outer wraps/loose *sillybos*), analyzing metallic vs. carbon ink and top-margin loss, plus internal reasoning traces referencing a companion red-team review.

## Archive Digest (`07b`, `#360`)

### [#360] 2026-11-30 — Completed Reports Review
- **Meta**: Model=`gpt-6-pro` | Turns=`8` (1 user, 7 assistant) | Shared=`False` | Attachments=`None` (sandbox Markdown outputs: `PARIS4_PAPYROLOGY_TARGET_MAP.md`, `DEC_PRIZE_JUDGE_REDTEAM.md`)
- **Project / Domain**: Vesuvius Challenge / Scroll 1 Title Prize Target Map & December 2026 Prize Red-Team
- **User Request / Input**: Re-ran the exact Task 1 (`PARIS4_PAPYROLOGY_TARGET_MAP.md`) and Task 2 (`DEC_PRIZE_JUDGE_REDTEAM.md`) brief from `#359` in standard `gpt-6-pro` mode with strict public-only scope (`PHerc. Paris. 4`, `PHerc. 172`, `PHerc. 139`, `PHerc. 1667`, `PHerc. 0846B`, `PHerc. 0211`, `PHerc. 0009B`, `PHerc. 0814`).
- **Key Findings, Outputs, Decisions & Numbers**:
  - Generated both reports in `/workspace/scratch/f74e9c0f26b7/`.
  - **Entry B / Upstream Baseline Corrections**: Pinned VC3D commit `17502fdecc41d2575fd709312516b7c0d146a710` is 12 commits *after* PR `#2486`, and `#2486` restores omitted straightness constraints/parallel-solve fixes rather than a "16× diagonal recalibration" (rejected by maintainer in `#issuecomment-7141302471`). PR `#2505` (merged Nov 16) already implements dense-correlation registration, requiring PR A2 to narrow its framing to residual mask-placement repair.
  - **Licensing Correction**: `ScrollPrize/villa` root is MIT, but `volume-cartographer/NOTICE` at `17502fd` specifies `GPL-3.0-or-later`; Entry B's "100% MIT" claim must be narrowed to original orchestration/postprocessing code only.
  - **Scroll 1 Target Map & Physics**: Clarified Del Mastro (2014) covers 106 final + 12 initial titles (8 beneath the final column) without a specimen-level survival distribution. Flagged an axial discrepancy (`0.0024*(75784 - Z)` spans `181.8816 mm` vs `167.5 mm` preserved height). Under `190–240 mm` original height with pure top loss (`22.5–72.5 mm`), an originally centered title shifts to `dz_center = 47.5–72.5 mm` below surviving top. `137 keV` (`64.8336–80.7744 mm`) and `1.129 µm` (`46.6272–114.4896 mm`) scans miss the top `0–30 mm` band. Ranked zones: (1) adjacent recto right of `col. -1` (`dx_R=0..60.4 mm`), (2) recto beneath `col. -1`, (3) past-fold `39 mm` flap, (4) initial recto title, (5) outer verso, (6) inner terminal verso. Noted Pb K-edge at `88.0045 keV` and advised against equating lead ink with *rubrica*.
  - **December Red-Team & 4-Arm Ablation**: Identified 5 downgrade risks (novelty overlap, self-validating metrics, cropping/presentation artifacts—noting `1/1.42` per side retains `49.59%` area—weak utility / Anti-Audit rule on standalone audit tools, release/provenance overclaims). Specified a `72-run` 4-arm ablation (`B0–B3`, 2 scrolls × 3 ROIs × 4 arms × 3 seeds), 8 required figures, verification of CLI flags (`--rewind-gen`, `--rng-seed`, `resume_opt`, `flatboi --inpaint` cell accounting), human-written LLM PR commentary per `CONTRIBUTING.md`, and checking the December submission form (still titled "November 2026" on Nov 29).

## Full `gpt-6-pro` Synthesis (`#360`)

Completed both reports:

| Report | Contents |
|---|---|
| [PARIS4_PAPYROLOGY_TARGET_MAP.md](sandbox:/workspace/scratch/f74e9c0f26b7/PARIS4_PAPYROLOGY_TARGET_MAP.md) | Prioritized coordinate map, modality coverage, papyrological hypotheses, conditional survival analysis, and stopping rules. |
| [DEC_PRIZE_JUDGE_REDTEAM.md](sandbox:/workspace/scratch/f74e9c0f26b7/DEC_PRIZE_JUDGE_REDTEAM.md) | Five downgrade risks, corrected upstream comparisons, four-arm ablation, quantitative tables and overlay specifications, PR checklists, licensing, and submission requirements. |

**The title search has worthwhile untested directions. The December blueprint needs corrections to its novelty claims, baseline, and license description before launch.** I used public sources and remote public repository pages only; no local repository was accessed and no experimental results were generated. Your run inventory, reported NCC/Dice gains, and proposed area targets are explicitly distinguished from independently verified findings.

## 1. The most consequential findings

### The specified VC3D baseline already contains PR #2486

The full commit is `17502fdecc41d2575fd709312516b7c0d146a710`. Public ancestry places it twelve commits after the #2486 merge.

Moreover, **#2486 does not establish a 16× diagonal recalibration**. Its changes restore omitted straightness constraints and address parallel-solve conflicts. The maintainer expressly rejected the earlier suggestion that a uniform weight adjustment reproduces the old objective. Entry B should use the corrected implementation in every principal comparison arm. Any separate recalibration needs its own attribution and real-growth evidence. See the [public ancestry comparison](https://github.com/ScrollPrize/villa/compare/ff995b38a54906d491dd6d16bbd58a8319954b18...17502fd) and [maintainer correction](https://github.com/ScrollPrize/villa/pull/2486#issuecomment-7141302471).

### A2 overlaps a registration pipeline already merged upstream

[PR #2505](https://github.com/ScrollPrize/villa/pull/2505), merged November 16, implements dense-correlation registration with affine and smooth deformation components.

That does **not** prove your proposed local mask repair is redundant. It means the defensible contribution is narrower: demonstrate a residual error in a current consumer, after applying current transforms, then repair it safely. “A new model-free registration utility” is a much weaker framing than “a reproducible correction to residual cross-resolution mask placement.”

### “100% MIT” does not describe the complete runtime

The pinned Volume Cartographer component has a [GPL-3.0-or-later notice](https://github.com/ScrollPrize/villa/blob/17502fdecc41d2575fd709312516b7c0d146a710/volume-cartographer/NOTICE), despite the repository’s root MIT license. Public scan assets also retain separate licensing terms.

The appropriate claim, if supported by authorship, is:

> Original orchestration and postprocessing code is MIT licensed; external software, weights, data, and derived assets retain their documented terms.

This distinction matters especially for a Docker image, bundled binaries, copied implementation, or a notebook that redistributes dependencies.

---

## 2. Scroll 1: where I would search first

### The corpus supports “beside the final column” more strongly than “beneath it”

The “118 subscriptiones” premise needs adjustment. The accessible account of Del Mastro’s catalogue distinguishes **106 final titles and 12 initial titles**, with **eight final titles beneath the last column**. That supplies a useful horizontal placement prior, but no calibrated vertical survival distribution.

My recommended ordering is:

1. **Adjacent recto to the right of col. −1**, including the surviving top and the band corresponding to the original middle.
2. **Recto beneath col. −1**, extending through the full preserved blank.
3. **The continuous terminal sheet through the hairpin and across the 39 mm flap.**
4. **An initial recto title**, if the original beginning can be identified.
5. **Outer verso**, conditional on preserving the relevant beginning.
6. **Inner terminal verso**, a weaker bibliological prior but potentially inexpensive to inspect once the terminal mesh exists.

The relative order of high, middle, and low positions within the adjacent recto tier is an operational choice. It is not an empirical probability ranking extracted from Del Mastro.

### The coordinate discrepancy must remain visible

Using your supplied full-scroll reference,

\[
dz_{\mathrm{axial}}=0.0024(75784-Z)\ \mathrm{mm}.
\]

This makes the distance from `Z=75784` to `Z=0` **181.8816 mm**, rather than the cited **167.5 mm** preserved height.

These may describe different geometric quantities, but the available evidence does not establish the reconciliation. The report therefore distinguishes:

- Distance along the actual papyrus from its local surviving top.
- Global axial distance in the CT volume.
- The provisional mapping used to define a search envelope.

**The nominal Z intervals must expand to the actual traced sheet edges.** In particular, the approximate top at `Z≈75784` must not become a new hard crop.

### Condensed target map

Here, `dx_R` is distance along the unwrapped sheet from the **right edge of col. −1**. The Z ranges are conditional axial planning envelopes, not a certified intrinsic surface transform.

| Zone | Horizontal position | Distance below surviving top | Nominal Z envelope | First physical approach |
|---|---:|---:|---:|---|
| Upper adjacent recto | `dx_R=0…60.4 mm` | `0…30 mm` | `63284…75784` | Full-scroll native 2.4 µm CT, direct normal stacks, and validated low-contrast inference. |
| Middle adjacent recto | `dx_R=0…60.4 mm` | `30…90 mm` | `38284…63284` | Native 1.129 µm morphology where covered; 78/137 keV comparison on its smaller overlap. |
| Lower adjacent recto | `dx_R=0…60.4 mm` | `90…167.5 mm`, then actual bottom | `5992…38284`, plus bottom guard | Full-scroll CT; recover all preserved material omitted by clipped fits. |
| Paragraphos and blank below col. −1 | `dx_R=−62…0 mm` | `26…90 mm` | `38284…64951` | Full-scroll recto rendering, followed by native morphology and spectral comparison on their intersections. |
| Lower blank below col. −1 | `dx_R=−62…0 mm` | `90…167.5 mm`, then actual bottom | `5992…38284`, plus bottom guard | Complete physical-sheet coverage before interpreting a null. |
| Past-fold flap | `dx_R=60.4…99.4 mm` | Full preserved height | Local edge map required | Trace the same sheet through both fold limbs to the cut end; inspect both faces. |

The report also supplies left-edge coordinates, fold overlap guards, outer-wrap and inner-verso instructions, and a separate stopping condition for every zone.

### The high-resolution and spectral scans do not cover the upper band

If the supplied slab intervals are already expressed in the full-scroll reference frame, their axial coverage is:

| Channel | Distance below nominal preserved top |
|---|---:|
| 137 keV slab | **64.8336–80.7744 mm** |
| Native 1.129 µm core | **46.6272–114.4896 mm** |

Consequently, neither can directly test the upper `0–30 mm` search band under that mapping. X/Y coverage must also be checked: an axial overlap does not establish that an outer wrap lies inside a core scan.

This materially affects the imaging order. The highest-priority upper-edge search still needs the full-scroll data. The native-resolution and spectral opportunities are concentrated farther down.

---

## 3. What can actually be said about title survival

### No defensible corpus percentage is available

I could not establish a specimen-level distribution containing original heights, title bounds, missing edges, and title-line identity. Without that information, assigning a percentage of Del Mastro’s titles that would survive a 16.75 cm remnant would be invented precision.

The report gives the conditional geometry instead.

If the original height was \(H=190\text{–}240\) mm and **all** the difference from 167.5 mm represents upper loss:

\[
L=H-167.5=22.5\text{–}72.5\ \mathrm{mm}.
\]

For a title block originally occupying \([a,b]\) below the original top:

- Some survives if \(b>L\).
- All survives if \(a\ge L\).

The important search consequence is that a title centered at the **original** midpoint would now have its center at:

\[
dz_{\mathrm{center}}
=\frac{H}{2}-(H-167.5)
=47.5\text{–}72.5\ \mathrm{mm}.
\]

**That is not the preserved remnant’s midpoint of 83.75 mm.** It provides a particularly useful target for the native 1.129 µm experiment.

A high-positioned title could disappear entirely under this model. A centered or bottom-shifted title would ordinarily remain, unless local damage, lower loss, or ink loss intervened. Those are conditional conclusions, not estimated frequencies.

### PHerc. 172 and PHerc. 139 constrain the search template

Their recovered titles support looking for compact author/work/book arrangements without forcing a three-line format. They do not establish a vertical-placement distribution for Paris 4. Nor do they justify assuming a different title hand or ink composition.

### The fold is not automatically a textual boundary

A title could have been written before folding or later deformation. A 39 mm flap is not inherently too narrow for a compact title.

The protective-end-sheet hypothesis remains plausible, but it needs structural evidence: continuity, joins, fiber direction, thickness, and the actual cut end. The practical instruction is to follow the papyrus through the hairpin. An existing segment ending at the fold has not tested the flap.

For verso work, physically sample the opposite interface. Rotating or mirroring a recto image does not constitute a verso examination.

---

## 4. Imaging hypotheses: promising, but keep the claims separate

### Lead-bearing ink is not synonymous with rubrica

Brun et al. support the existence of lead-bearing ancient writing. They do not establish a lead-bearing, red, or second-hand title on Paris 4. Those are separate hypotheses.

Both proposed energy pairs straddle lead’s approximately **88.0045 keV** K edge. However, their wide separation makes them material-sensitive comparisons rather than straightforward element-specific subtraction. Registration, phase contrast, resolution, reconstruction, and background normalization matter.

I recommend registered, resolution-matched spectral residuals, with the source channels retained. A positive residual should initially be described as a material anomaly. A plausible letter-shaped residual that disappears under a small registration correction is not persuasive ink evidence.

### Native morphology is an experiment worth doing, not an already validated solution

The 2026 topography work concerns optical profilometry of exposed material. It does not prove that 1.129 µm CT can recover a non-flaking title in this core. Its public release also records a lateral-sampling discrepancy, which prevents treating its results as a universal “one-micron threshold.”

The report calls for separate morphology-only, intensity-only, and combined arms, using local normals and matched physical footprints. Native voxel pitch should not be confused with effective spatial resolution or height-measurement sensitivity.

### The stopping conclusion must remain narrower than “physically lost”

The appropriate conclusion after a complete, calibrated negative campaign is:

> No surviving title was detected in the verified coverage at the demonstrated sensitivities. Upper loss remains a plausible leading explanation.

To elevate that to likely physical upper loss requires independent evidence locating the title at the torn edge—for example, securely identified title traces truncated by the tear. Exhausting detectors alone does not distinguish missing support from missing ink, weak ink, or an untested location.

---

## 5. December: the five strongest downgrade risks

The red-team report develops these objections into acceptance tests:

| Risk | Why it matters |
|---|---|
| **Unestablished incremental novelty** | Current VC3D, registration, QA, snapping, and export capabilities must be credited and used as baselines. |
| **Metrics that validate their own optimization** | Fitted NCC improvement is not independent alignment proof; gross mesh area is not accepted reading surface. |
| **Presentation or interface-selection artifacts** | Cropping, ringing, autofocus, and peak snapping can make images look better while losing or misplacing papyrus. |
| **Weak demonstrated utility** | A wrapper, zero QA flags, and recovery of known words do not establish a new reading capability. |
| **Release and provenance overclaims** | Blanket MIT language, unverified flags, mutable inputs, selective seeds, and unsupported attestations weaken trust. |

The current rules discourage standalone auditing tools, so A2’s strongest case is an integrated repair with a demonstrated downstream benefit.

For B, **the strongest claim is more independently verified, usable single-sheet surface per compute budget or operator minute**. That is a stronger basis than the number of integrated components.

---

## 6. The four-arm experiment I recommend for Entry B

All arms should use the same corrected upstream revision, physical inputs, models, evaluation regions, and anchor constraints.

| Arm | Treatment | Attribution |
|---|---|---|
| **B0** | Current corrected upstream workflow | What is already available. |
| **B1** | Scheduled local resumes | Effect of staging. |
| **B2** | B1 plus automatic QA, rollback, and acceptance | Incremental controller benefit. |
| **B3** | B2 plus bounded, oriented-normal snapping | Incremental surface-placement and reading benefit. |

Two details are crucial:

- If B0 cannot express the same persistent anchor constraints, B1 measures **staging plus anchoring**, not scheduling alone.
- Compare corresponding individual-seed runs in the main table. Report three-seed consensus separately against an equal-budget baseline strategy, with selection rules declared before evaluation.

The proposed minimum in the report is **72 runs**: two scrolls × three preselected ROIs × four arms × three seeds. This is a suggested evidence budget, not an official requirement. External comparisons with pinned HerculeX, ScrollFiesta, and `spiral-fitting` answer a separate question: whether the method improves on available alternatives.

### What the headline table must measure

The table must distinguish:

- Unique valid surface area.
- Independently accepted area.
- Newly accepted area beyond the initial surface.
- Largest verified connected component.
- Inpainted, duplicated, rejected, and unreviewed area.
- Sheet-identity failures and inspection coverage.
- Blinded readability.
- Operator time, end-to-end runtime, memory, retries, and failures.

The supplied **19.69→40–80 cm²** corresponds to **2.03–4.06×** only if both sides measure the same accepted physical quantity. The **150–300 cm²** PHerc. 0211 target needs its own matched baseline.

For readability, use percentages only where an independent reference character count exists. On newly exposed text, report conservative confident/uncertain glyph counts, readable lines, and accepted area per preselected physical window. An unknown total character count must not become a fabricated denominator.

### Required visual proof

The report specifies eight figure types, including:

- Full physical footprints with crops and exclusions.
- Continuous cross-sections through difficult folds.
- Growth checkpoints and the actual rollback event.
- Signed normal-displacement and abstention maps.
- Seed disagreement.
- Raw fibers beside frozen-model predictions.
- Flattening distortion and inpainted-cell masks.
- Held-out registration landmarks and mask overlays.

These should include failure and abstention examples, not only the best output.

A surface-gradient peak is not automatically the recto or the location of ink; this distinction is explicitly raised in the public upstream discussion.

---

## 7. Changes to make before December 5

**For A1:** replace “blur-free” with a measured claim; isolate cubic resampling from autofocus; verify both orientation modes against physical landmarks; and account for the crop’s retained area. If “1.42×” means retaining \(1/1.42\) of each dimension, it retains only **49.59%** of the original rectangular area. The unseen implementation may mean something else, so publish the actual transform.

**For A2:** reproduce the error with current registration; identify the failing coordinate layer; shift ink and validity consistently without wraparound; evaluate on fixed support; and demonstrate an unaffected real-data control. The reported NCC and Dice changes need exact artifacts and an independent validation set.

**For B:** remove the #2486 novelty attribution, resolve the license wording, freeze the ablation, and verify literal option support at the pinned revision. The report specifically calls out `--rewind-gen`, `--rng-seed`, `resume_opt`, cache parsing, and exporter commands. A proposed command is not evidence that the upstream CLI implements it.

**For maintainer acceptance:** the contributor must personally reproduce the examples, review the changes, and write the required human relevance commentary. The upstream guidance explicitly requires that human-written commentary for LLM-assisted PRs.

**For submission timing:** as checked on November 29, the live form is still titled **November 2026**. The reports preserve your December release dates while treating the December submission deadline/form as something to verify when published.

My assessment is that **Entry A can make a credible maintenance-and-repair submission, while Entry B needs a measured advance in trustworthy surface recovery or operator efficiency to support a top-tier case**. The reports make that distinction concrete without discounting the practical value of well-executed integration.
