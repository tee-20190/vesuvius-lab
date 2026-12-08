# 0-CU MIT `scrollprize/stos` vs Arm T Baseline Benchmark (2026-12-07)

**Status:** Complete (`0.00 GPU CU`, CPU-only, `312.732 s` total wall time)  
**Primary Artifact:** `D:\vesuvius_data\outputs\stos_baseline_20261207\STOS_0CU_BENCHMARK_SUMMARY.json`  
**Harness:** [scripts/eval_stos_baseline.py](../../scripts/eval_stos_baseline.py) (`--run-cached-eval --roi-side 96 --up4-step-vx 31`)  
**Firewall:** `HoldoutFirewall` (`manifest_sha256: 5ba6f0d537d8350fec6427261aab3e48bfa7266d66e529fef3427a512f370f50`); `PHerc0841`, `C:\dev\review_*`, `D:\blind_reviews\*`, and GP-13 top-third slices untouched.

---

## 1. Provenance & Run Configuration

| Component | Details |
|---|---|
| **`stos` checkpoint** | `D:\vesuvius_data\external\stos_20261205\stos-25.57m-linear-fs4.pt` (`102,396,684` B, MIT license) |
| **`stos` SHA-256** | `6f6e11ce85b8f0fa744e4d1630354747669bd83b2e9136248b095184558f94ba` (TOCTOU-free single in-memory read, `weights_only=True`, verified vs `STOS_WEIGHTS_MANIFEST.json`) |
| **`stos` architecture** | `weights_key="teacher"`, `update=100000`, `param_count=25,572,369`, `net="residual"`, `widths=(16,32,64,128,160,160)`, `stem="strided"`, `norm="spacing"`, `standardization="none"`, `field_width=48`, `field_stride=4`, `ink_head="linear"`, `view_side=128` |
| **Arm T checkpoints** | Paul-cleared `reader-v3` (`ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a`) + `reader-v4` (`d3bf96b910916d0a9653aaaf11d6033cbc17b3db32c0130a56084917fab8fecb`), hash-verified via `ink3d_arm_t.assert_arm_t_checkpoint_provenance` |
| **Compute / Device** | Local CPU (`i5-11400F`, `0.00 GPU CU`), unpacked `D:\` PyTorch via `vesuvius-lab torch-env`, `use_bf16=False` |
| **ROI & Tiling** | `96 x 96 x 96` vx (`0.8988 mm`, strictly `<= 256 vx` & `<= 2.5 mm`) at `9.362 um/vx`; `up4_step_vx=31` (`out_span=31`, `4^3 = 64` windows covering `[0, 31, 62, 65]` cleanly across the full `96^3` cube) |

---

## 2. Targets, Thresholds & Explicit Caveats

| Target | Group | `stos_in_domain_scroll` | Origin `(Z, Y, X)` | `recto_sign` | Label Source & Counts | Caveats |
|---|---|---|---|---|---|---|
| **`PHerc0846B_apanta`** | `known_answer` | **`False`** (unseen by `stos`) | `(6928, 3168, 3846)` inside cached `256^3` `(6774..7030, 3120..3376, 3686..3942)`, `uv_bbox_rc=(1000, 1300, 2700, 3020)` | `+1` (`radial_inward_frac=0.7844`) | Published `reader-v3_raw.tif`: `n_pos=2,917` (`ref >= 0.50`), `n_neg=3,994` (`ref <= 0.26`), `n_excluded_ambiguous=2,805` in `(0.26, 0.50)`, `n_total=9,716`, `prevalence=0.42208` | **1) TIFF baseline floor:** `reader-v3_raw.tif` has a `~0.24` papyrus floor inside `uv_bbox_rc` (`min=0.2118`, `p5=0.2392`, `p10=0.2431`, **`0` pixels `<= 0.15`**), so clean blank papyrus uses `<= 0.26` (excluding `(0.26, 0.50)`). Full-surface `ref >= 0.50` vs `< 0.50` scores are also reported below.<br>**2) Arm T overlap:** Arm T ensembles `reader-v3` + `reader-v4`, so 0846B agreement is an upper-bound reference proxy for Arm T, NOT independent human ground truth. |
| **`PHerc0139-w040`** | `eval_clean` | **`True`** (`PHerc0139` was 1 of `stos`'s 6 `2.4 um` training scrolls) | `(3213, 2691, 2314)` centered at `(3261, 2739, 2362)` | `+1` (`curv=0.9317`, `radial=0.9988`) | Human labels (`ink_2d.npy` + `sup_2d.npy`): `n_pos=9,318`, `n_neg=2,311`, `n_sup=11,629`, `prevalence=0.80127` | Measures **in-domain cross-resolution transfer** (`2.4 um` training -> `9.362 um` eval) against independent human labels, NOT unseen-scroll generalization. |

---

## 3. Head-to-Head 4-Arm Results (`0.00 GPU CU`)

### 3A. `PHerc0846B_apanta` (`known_answer`, unseen scroll for `stos`, `stos_in_domain_scroll=False`)

| Arm | Wall (s) | `wAP` | `AP Lift` | `ROC-AUC` | `clAUC` | `clAP` | `R@1/2/4/8% FPR` | Best Slab (`+-1..4 vx`) | `recto` mean | `verso (-28 um)` bleed ratio | `wrap (+48 um)` bleed ratio | `air` spill ratio | Full-surface `wAP` (`>=0.50` vs `<0.50`) |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| **`stos_native`** | `0.69` | `0.58793` | `+0.16459` | `0.74113` | **`0.91950`** | `0.04592` | `0.004 / 0.031 / 0.110 / 0.186` | `+-1 vx` (`0.59714`) | `0.00874` | `0.86039` | `1.01516` | `0.38170` | `0.46891` (`+0.16667`) |
| **`stos_up4`** | `33.13` | `0.45208` | `+0.02874` | `0.58060` | `0.64225` | `0.00987` | `0.000 / 0.001 / 0.012 / 0.055` | `+-1 vx` (`0.45688`) | `0.01258` | `0.96177` | `1.11537` | `0.01532` | `0.27489` (`-0.02734`) |
| **`stos_up4_cdf`** | `37.54` | `0.66584` | `+0.24249` | `0.75276` | `0.40059` | `0.00691` | `0.026 / 0.080 / 0.156 / 0.361` | `+-1 vx` (`0.66585`) | `0.09339` | **`0.46268`** | **`0.56143`** | **`0.00858`** | `0.43074` (`+0.12851`) |
| **`arm_t`** *(proxy upper bound)* | `19.76` | **`0.87677`** | **`+0.45343`** | **`0.87185`** | `0.74924` | **`0.40815`** | **`0.534 / 0.554 / 0.569 / 0.604`** | `+-3 vx` (`0.88073`) | `0.27552` | `0.98534` | `0.92454` | `0.17514` | **`0.78360`** (`+0.48137`) |

*Slab sweep (`wAP` across `pm1vx / pm2vx / pm3vx / pm4vx`):*
- `stos_native`: `0.59714 / 0.58470 / 0.57539 / 0.56893`
- `stos_up4`: `0.45688 / 0.44855 / 0.43880 / 0.43258`
- `stos_up4_cdf`: `0.66585 / 0.66318 / 0.65435 / 0.63882`
- `arm_t`: `0.87070 / 0.87797 / 0.88073 / 0.87629`

### 3B. `PHerc0139-w040` (`eval_clean`, human labels, `stos_in_domain_scroll=True`)

| Arm | Wall (s) | `wAP` | `AP Lift` | `ROC-AUC` | `clAUC` | `clAP` | `R@1/2/4/8% FPR` | Best Slab (`+-1..4 vx`) | `recto` mean | `verso (-28 um)` bleed ratio | `wrap (+48 um)` bleed ratio | `air` spill ratio |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| **`stos_native`** | `0.52` | `0.86544` | `+0.07055` | `0.55274` | `0.45694` | `0.27792` | `0.297 / 0.308 / 0.318 / 0.345` | `+-4 vx` (`0.87069`) | `0.02165` | **`0.43096`** | `1.07339` | `0.69519` |
| **`stos_up4`** | `32.48` | **`0.91855`** | **`+0.12366`** | **`0.72934`** | **`0.82427`** | **`0.39609`** | `0.256 / 0.275 / 0.302 / 0.345` | `+-4 vx` (`0.92321`) | `0.38695` | `0.43883` | **`0.81530`** | **`0.06982`** |
| **`stos_up4_cdf`** | `36.52` | `0.67630` | `-0.11859` | `0.31286` | `0.39211` | `0.04639` | `0.000 / 0.000 / 0.000 / 0.000` | `+-1 vx` (`0.68161`) | `0.10457` | `0.90214` | `0.99059` | `0.59329` |
| **`arm_t`** | `17.23` | `0.82231` | `+0.02742` | `0.55035` | `0.50970` | `0.05446` | `0.083 / 0.101 / 0.126 / 0.142` | `+-4 vx` (`0.85409`) | `0.26245` | `0.89702` | `1.04527` | `0.47931` |

*Slab sweep (`wAP` across `pm1vx / pm2vx / pm3vx / pm4vx`):*
- `stos_native`: `0.86356 / 0.86673 / 0.86949 / 0.87069`
- `stos_up4`: `0.91654 / 0.91950 / 0.92231 / 0.92321` (`clAUC` reaches `0.85094` at `+-4 vx`)
- `stos_up4_cdf`: `0.68161 / 0.67627 / 0.67603 / 0.67838`
- `arm_t`: `0.80784 / 0.82850 / 0.84476 / 0.85409`

### 3C. Head-to-Head Deltas (`stos - arm_t`)

| Comparison | Bucket | `Δ wAP` | `Δ Lift` | `Δ clAUC` | `Δ clAP` | `Δ verso bleed` (lower better) | `Δ wrap bleed` (lower better) |
|---|---|---:|---:|---:|---:|---:|---:|
| `stos_native - arm_t` | `known_answer` (`0846B`) | `-0.28884` | `-0.28884` | `+0.17026` | `-0.36223` | `-0.12495` | `+0.09062` |
| `stos_up4 - arm_t` | `known_answer` (`0846B`) | `-0.42469` | `-0.42469` | `-0.10699` | `-0.39828` | `-0.02357` | `+0.19083` |
| `stos_up4_cdf - arm_t` | `known_answer` (`0846B`) | `-0.21093` | `-0.21094` | `-0.34865` | `-0.40124` | `-0.52266` | `-0.36311` |
| `stos_native - arm_t` | `eval_clean` (`0139-w040`) | `+0.04313` | `+0.04313` | `-0.05276` | `+0.22346` | `-0.46606` | `+0.02812` |
| **`stos_up4 - arm_t`** | **`eval_clean` (`0139-w040`)** | **`+0.09624`** | **`+0.09624`** | **`+0.31457`** | **`+0.34163`** | **`-0.45819`** | **`-0.22997`** |
| `stos_up4_cdf - arm_t` | `eval_clean` (`0139-w040`) | `-0.14601` | `-0.14601` | `-0.11759` | `-0.00807` | `+0.00512` | `-0.05468` |

---

## 4. Key Findings & Tactical Takeaway for the Dec 18 Lift Gate

1. **Within-crop 4x upsampling (`stos_up4`) unlocks massive 3D ink & bleed-suppression gains when intensity is in-domain:** On `PHerc0139-w040` (`eval_clean`, human labels), `stos_up4` beats Arm T by **`+0.09624` wAP** (`4.5x` higher lift: `+0.12366` vs `+0.02742`), **`+0.31457` centerline ROC-AUC** (`0.82427` vs `0.50970`), **`+0.34163` centerline AP**, and slashes **verso bleed by `-0.458`** (`0.439` vs `0.897`), **wrap bleed by `-0.230`** (`0.815` vs `1.045`), and **air spill by `6.9x`** (`0.070` vs `0.479`). Compared to `stos_native`, `up4` lifts `recto_mean` from `0.022 -> 0.387` and `clAUC` from `0.457 -> 0.824` — confirming `@Paul`'s Dec 4–5 within-crop SR unlock.
2. **Zero-shot `stos` fails unseen-scroll intensity transfer (`PHerc0846B_apanta`) because `standardization="none"`:** On unseen `PHerc0846B`, `stos_up4` goes nearly silent (`recto_mean=0.01258`, `wAP=0.45208`, `lift=+0.02874`). `stos_native` (seeing the full `96^3` crop) retains useful ranking (`rocAUC=0.74113`, `clAUC=0.91950`, `lift=+0.16459`), while Arm T reaches `wAP=0.87677` (`+0.45343`, with the `reader-v3` overlap caveat) — yet Arm T exhibits near-unity cross-section bleed on **both** targets (`verso=0.897–0.985`, `wrap=0.925–1.045`).
3. **Drop naive per-`32^3` sub-crop CDF matching (`--cdf-match`) for general inference:** While `stos_up4_cdf` partially revives unseen `0846B` (`wAP=0.66584`, `verso=0.463`), it **collapses `PHerc0139-w040` (`wAP=0.67630`, `lift=-0.11859`, `rocAUC=0.31286`)** because matching histograms inside tiny `~300 um` (`32^3`) crops distorts contrast whenever local air/papyrus proportions shift.
4. **Immediate Dec 18 Lift-Gate Implication:**
   - **Adopt `stos`'s 3D residual U-Net + 5-class sparse scribble loss (`ink:no_ink:verso:verso_fibre:air = 50:30:10:5:5`, `papyrus_threshold=0.25`)** — its bleed suppression (`~0.44` verso, `~0.07` air spill) solves Arm T's exact failure mode (`0.90–0.99` verso bleed).
   - **Fix `stos`'s unseen-scroll intensity collapse via Gated Test 1 (`<= 12 CU`):** Fine-tune / train with **view-level CT standardization or contrast/gamma augmentation** + `Frag1` optical-IR supervision and multi-scroll `9.362 um` negative scribble bags (explicitly testing unseen-scroll transfer on `PHerc0846B` and clean non-training scrolls).
   - **Combine wider context (`Gated Test 2`):** Pair training-only `384 px` Arm T / wider teacher distillation (`sample_3d_cubic_catmull_rom`) into a strictly `<= 256 px` (`<= 2.5 mm`) student so the 3D network keeps `stos`'s sharp cross-section localization (`±1..±2 vx`) without losing macro-context or cross-scroll intensity calibration.
