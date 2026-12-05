# 3D ink detection in raw scroll CT

[[PLACEHOLDER: two or three sentences, written at the weight freeze: what the model does, what it reads (one CT crop of at most 2.5 mm), and the headline result on held-out data]]

This repository is a submission to the Vesuvius Challenge [3D Ink Detection Prize](https://scrollprize.org/prizes#3d-ink-detection-prize). It holds everything the prize rules ask for:

| The rules ask for | Where it is |
|---|---|
| Code: model, training and inference | `src/vesuvius_lab/`, `scripts/` |
| Model weights | `WEIGHTS.json` (download link, SHA-256 and license) |
| A script that runs inference on a whole volume or a z-range, with instructions | `scripts/predict_z_roi.py`, and [Run inference](#run-inference) below |
| Every training volume and region, with coordinates | `TRAINING_REGIONS.md` and `PUBLIC_TRAINING_DATA_MANIFEST.json` |
| The training data, publicly available | [Training data](#training-data) below |
| A short write-up of the method | [`docs/WRITEUP.md`](docs/WRITEUP.md) |
| An open license | MIT for the code ([`LICENSE`](LICENSE)); see [Licenses](#licenses) for weights and data |

## What the method does and does not use

- **Input:** one 3D crop of the CT volume at a time, at most 256 × 256 × 256 voxels and at most 2.5 mm on each side. Nothing else: no segmentation, no mesh, no surface and no information from outside the crop.
- **Between crops:** only the blending of overlapping crop predictions that the rules allow. [[PLACEHOLDER: name the tiling mode used for the submitted runs (strict single-crop ownership, or cosine-weighted overlap blending) and its stride]]
- **Same everywhere:** the same weights and the same settings run on every scroll. There is no per-scroll tuning.
- **Training data:** no voxel, label or model from the reserved evaluation regions (the highest-z third of each 2027 Grand Prize volume, and any other scan of the same physical region). The only models trained on reserved data that the rules let anyone use are the organizers' DINOVOL checkpoints. [[PLACEHOLDER: say whether a DINOVOL checkpoint was used, and how]]

## Install

The pinned environments target Linux x86-64 with Python 3.12.

```bash
python3.12 -m venv .venv
. .venv/bin/activate
# GPU machines (PyTorch built for CUDA 12.6):
pip install --require-hashes --no-deps -r requirements/cuda.txt
# or, without a GPU:
# pip install --require-hashes --no-deps -r requirements/cpu.txt
pip install --no-deps --no-build-isolation -e .
python -m pytest -q   # optional self-test; under a minute on a CPU
```

The two lock files hold every package with its SHA-256 hash. `requirements/lock.sh` regenerates them from the exact pins in `pyproject.toml`. Install the repository in editable mode as shown: the code reads `configs/gp_top_third_holdout.json` from the repository at run time.

## Run inference

Download the weights listed in `WEIGHTS.json`, then run, for example (the volume, the weights path and the z-range are examples; use your own):

```bash
VOLUME=s3://vesuvius-challenge-open-data/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr
WEIGHTS_FILE=weights/model.pt   # the file downloaded from the URL in WEIGHTS.json
WEIGHTS_SHA256=$(python -c "import json; print(json.load(open('WEIGHTS.json'))['weights'][0]['sha256'])")
python scripts/predict_z_roi.py \
  --volume "$VOLUME" \
  --checkpoint "$WEIGHTS_FILE" \
  --checkpoint-sha256 "$WEIGHTS_SHA256" \
  --z-start 5600 --z-end 6100 \
  --out-dir runs/PHerc0139_z5600-6100
```

`--volume` takes a local path, an `https://` URL or an `s3://` URI of an OME-Zarr volume, of any scroll, released or not. Leave out `--z-start` and `--z-end` to run the whole volume; `--out-dir` must be new or empty. The script reads the voxel size from the volume; for a volume that does not state it, pass `--pitch-um`. `--scroll-id` is optional and only names the scroll in the run receipt. Neither flag changes a model setting.

Every run is checked against `WEIGHTS.json`: the checkpoint's SHA-256 must be one listed there, and the run's inference settings must hash to the listed `frozen_inference_config_sha256`. The run receipt (`ZROI_RUN_RECEIPT.json`) then records `submission_check` as `verified`. A run with other settings (another `--stride`, `--cosine-overlap-blend`, `--bf16` or `--air-max-u8`) is refused before anything is written, unless you pass `--allow-unsubmitted-config`; its receipt then says it is not the submitted configuration. `python scripts/predict_z_roi.py --help` lists every option.

[[PLACEHOLDER: confirm the final command and flags in the clean-machine dry run; state the output format (data type, value range, layout, alignment with the input volume's level 0), the run receipt it writes, the GPU memory it needs and the measured time per crop on the GPUs tested]]

## Reproduce training

[[PLACEHOLDER: the exact commands that rebuild the training data from public sources and retrain the submitted weights: data build script, training script, configuration file, seeds, hardware and wall time, and the SHA-256 of the weights the run produced]]

## Training data

No raw CT is stored or redistributed here. Every training region is listed with its scan, voxel coordinates and source in `TRAINING_REGIONS.md` (for people) and `PUBLIC_TRAINING_DATA_MANIFEST.json` (for programs). What this repository publishes is derived from those scans: crop coordinates, sheet-normal signs, the masks and labels used for training, and SHA-256 manifests. A deterministic fetch-and-build script downloads the source CT from the official Vesuvius Challenge data servers, cuts the listed regions and checks every hash, so anyone can rebuild the exact training set.

[[PLACEHOLDER: name the fetch-and-build script and where the derived labels are hosted, with their license]]

## Licenses

| What | License |
|---|---|
| Code in this repository | MIT ([`LICENSE`](LICENSE)) |
| Model weights | [[PLACEHOLDER: weights license]] |
| Derived labels, masks and manifests | [[PLACEHOLDER: data license]] |
| Source CT volumes (not included) | Their own terms: CC BY-NC 4.0 for the Vesuvius Challenge open-data volumes; the EduceLab-Scrolls data license for the 2023 Diamond Light Source scans, which forbids redistributing the data without written approval from Vesuvius Challenge, so their CT is never redistributed here |

## Acknowledgements

[[PLACEHOLDER: the Vesuvius Challenge organizers and data providers, any pretrained models or third-party code used, and the team]]
