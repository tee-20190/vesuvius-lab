# [[PLACEHOLDER: title of the method]]: write-up

[[PLACEHOLDER: team name, team leader (the person who submits the form), contact, link to this repository, date]]

Submission to the Vesuvius Challenge [3D Ink Detection Prize](https://scrollprize.org/prizes#3d-ink-detection-prize) (deadline 10 January 2027, 11:59 pm Pacific). This write-up is short on purpose: the code, the run receipts and the data manifests in this repository hold the details. Every section below answers a part of the prize rules; section 5 maps each rule to its evidence.

## 1. Summary

[[PLACEHOLDER: at most 150 words. What the model reads (one CT crop of at most 2.5 mm), what it predicts, how whole volumes are covered, how it was trained, and the strongest honest result]]

## 2. Results

### 2.1 Known-answer checks

[[PLACEHOLDER: the passages with known text that we checked against, how each was scored (blind visual reading by readers who were not told what to expect, plus pixel metrics), and the numbers, including the runs that did not work. Each panel shows the written face and controls offset away from it (the back face, and the neighbouring wrap), because the judges favour ink confined to one sheet]]

### 2.2 Evaluation regions

[[PLACEHOLDER: what, if anything, we publish from the reserved evaluation regions, and on what basis. Decide this before release; it is an open question to the organizers]]

### 2.3 Figures

[[PLACEHOLDER: three to five figures: prediction next to the CT slab, thin-slab renders at the written face and at the back face, and a known-answer passage. Each caption gives scroll, scan, coordinates and the checkpoint SHA-256. A figure that shows scan pixels is scan data: clear its scan's redistribution terms and record them in the binary allowlist (contains_scan_pixels, redistribution) before it ships, or show the model output alone and link to the open-data scan]]

## 3. Method

### 3.1 Input

The model sees one 3D crop of the CT at a time and nothing else: no segmentation, no mesh, no surface, no information from outside the crop.

| Scan voxel size | Crop edge | Physical edge | Rule limit |
|---|---|---|---|
| 9.362 µm | 256 voxels | 2.397 mm | 2.5 mm |
| 8.64 µm | 256 voxels | 2.212 mm | 2.5 mm |

The code refuses any crop over 256 voxels or 2.5 mm on a side before the model runs.

[[PLACEHOLDER: crop-local intensity normalization, and whether the voxel size read from the volume's metadata changes the prediction or only feeds the crop-size check]]

### 3.2 Model

[[PLACEHOLDER: architecture in a few sentences and one diagram: what the network predicts on the way (sheet position, which face carries writing, when to abstain) and how ink is painted onto the written face; parameter count; pointer to the model code]]

### 3.3 Output

[[PLACEHOLDER: what one crop's output is (ink probability on a thin band at the written face, zero elsewhere, abstention), and how the inference script stores it: data type, value range, layout and alignment with level 0 of the input volume]]

### 3.4 Covering a whole volume or a z-range

[[PLACEHOLDER: tile plan, the crop-to-output ownership rule or the overlap blending weights, stride, and how empty air tiles are skipped. The rules allow simple blending of overlapping predictions from adjacent crops and nothing else across crops; say which mode the submitted runs use]]

## 4. Training

### 4.1 Data

Every training region, with its scan and voxel coordinates, is in [`TRAINING_REGIONS.md`](../TRAINING_REGIONS.md); `PUBLIC_TRAINING_DATA_MANIFEST.json` holds the same list for programs.

[[PLACEHOLDER: summary table generated from the manifest: scroll, scan, voxel size, beam energy, number of regions, voxels, label source. Then the totals]]

No training region touches a reserved evaluation region: the highest-z third of each 2027 Grand Prize volume, and any other scan of the same physical region. The code enforces this with the reserved z-ranges in `configs/gp_top_third_holdout.json` plus a safety margin of [[PLACEHOLDER: margin]] voxels, and refuses any crop that crosses them.

### 4.2 Labels and pretrained models

[[PLACEHOLDER: where every label, mask or pseudo-label came from, and every pretrained model or teacher used, each with its provenance and why the rules allow it. A model trained on a reserved region is allowed only if it is one of the organizers' DINOVOL checkpoints]]

### 4.3 Recipe

[[PLACEHOLDER: losses, augmentation (rotations used and excluded), schedule, weight averaging, seeds, hardware, wall time, and the SHA-256 of the submitted weights]]

### 4.4 Reproducing the submitted weights

[[PLACEHOLDER: the exact commands that rebuild the training data from the public sources and retrain; how close a rerun comes to the submitted weights, and why it may not be bit-identical]]

## 5. How the submission meets the rules

| Rule | How this submission meets it | Evidence |
|---|---|---|
| Input is a single crop of at most 2.5 mm on each side | Crop size is checked against the scan's voxel size before every forward pass, and the inference script checks its whole tile plan before it writes anything | Crop guard in `src/vesuvius_lab/ink3d_firewall.py`; tests in `tests/test_torch_ink3d_stage0.py`, and `tests/test_torch_zroi_stream.py`, which runs the inference script end to end |
| No segmentation, mesh or information from outside the crop; post-processing stays inside the crop | The model reads only the crop; [[PLACEHOLDER: post-processing, if any]] | [[PLACEHOLDER: locality test: changing voxels outside a crop leaves its prediction unchanged]] |
| Only simple blending of overlapping crops | [[PLACEHOLDER: tiling mode]] | `scripts/predict_z_roi.py` |
| One method, unchanged on every scroll | One frozen inference configuration; its hash is written into every run receipt, and a run whose settings do not hash to the one in `WEIGHTS.json` is refused | `frozen_config_sha256` and `submission_check` in `ZROI_RUN_RECEIPT.json`; `tests/test_torch_zroi_stream.py` runs the submitted whole-volume and z-ROI commands |
| Runs on data the judges have not released | The script needs the CT volume and the weights. What the volume itself does not state, its voxel size (`--pitch-um`), is passed on the command line; the scroll's name is optional and changes nothing but the receipt | [[PLACEHOLDER: confirm on a volume the code has never seen, in the dry run]] |
| No reserved-region data in training, in any form | Reserved z-ranges plus a margin are enforced in code; every training region is listed with coordinates | `configs/gp_top_third_holdout.json`, `TRAINING_REGIONS.md`, [[PLACEHOLDER: independent overlap audit, with the evidence that no training region in another scan of a Grand Prize scroll images that scroll's reserved third]] |
| No model trained on reserved regions, except DINOVOL | Every pretrained model is listed with its provenance | Section 4.2 |
| Reserved regions during development | [[PLACEHOLDER: state exactly what was run on reserved regions during development, if anything, and that no result of it was used for training]] | |
| Final model trained only on other data, reproducibly from what is submitted | Training data build and training commands are in this repository | Section 4.4, [[PLACEHOLDER: training receipt]] |
| Code, weights and training data public under an open license by the deadline | Code MIT; weights and data licenses in the README | [[PLACEHOLDER: links, and how every training scan meets this condition. A scan whose terms restrict redistribution must be settled with the organizers before release, or left out of training]] |
| Every training volume and region listed, with coordinates | | `TRAINING_REGIONS.md` |

## 6. Hardware and run time

The prize page names no judging hardware. [[PLACEHOLDER: the GPUs tested, with measured milliseconds per crop and peak GPU memory on each, and the estimated time for one whole evaluation region]]

## 7. Limitations and negative results

[[PLACEHOLDER: what does not work yet, where the model fails (scan types, damaged regions, tightly packed sheets), and the approaches we tried and dropped]]

## 8. Data and licenses

No raw CT is stored in or redistributed by this repository. We publish crop coordinates, sheet-normal signs, the derived masks and labels used for training, SHA-256 manifests, and a deterministic script that downloads the source scans from the official servers and rebuilds the training set. The 2023 Diamond Light Source scans are under the EduceLab-Scrolls data license, which forbids redistributing the data without written approval from Vesuvius Challenge, so their CT is only ever downloaded from the official source. [[PLACEHOLDER: licenses of the weights and of the derived data]]

## 9. Acknowledgements and references

[[PLACEHOLDER: organizers, data providers, upstream code and models, and papers]]
