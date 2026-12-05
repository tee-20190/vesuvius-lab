# Submission repository: runbook (lab only)

Scope: PRIVATE_INTERNAL. This file, `RELEASE_FILES.json` and `EMBARGO_WAIVERS.json` never ship; each carries the private marker, so the embargo check fails if one is ever copied into the public tree.

## What this folder is

`vesuvius-3d-ink-submission/` holds the files that exist only in the public submission repository (README, license, pinned environments, write-up, smoke tests, its own CI). The public repository itself is never edited by hand and never shares history with this one: `scripts/build_submission_package.py` assembles it fresh from the explicit list in `RELEASE_FILES.json`, taking release-only files from this folder and code from the lab. Nothing that is not listed can ship.

```bash
# Scaffold build (what CI runs on every relevant pull request): open slots and placeholders are listed, not errors.
python scripts/build_submission_package.py --out /tmp/vesuvius-3d-ink-submission
# Release-day build: open slots, placeholders, internal references and missing files are all errors.
python scripts/build_submission_package.py --out /tmp/vesuvius-3d-ink-submission --final
# The check on its own, on any tree (a git repository: tracked files only):
python scripts/check_public_release_embargo.py <tree> [--final] [--waivers ...] [--lab-root .]
```

The build writes `<out>.build_receipt.json` beside the tree: the lab commit, the SHA-256 and source of every shipped file, the open slots and the full check report.

## What the check enforces

Hard rules, errors in every mode and never waivable: the private marker (in text, in binary content or in a path), raw CT data (TIFF, BigTIFF, NumPy, HDF5, NRRD, NIfTI, DICOM, MRC, JPEG 2000, Zarr or N5 stores, and archives holding any of them, found by content as well as by name), credentials, symbolic links, and history shared with this repository. Also errors: references to the upstream `volume.properties.transforms` field, unlisted binary files, embedded base64 or notebook outputs, oversized text files, lines copied verbatim from any lab file that carries the private marker, dependencies without exact pins or hashes, and a license that is not MIT. Internal references (workstation paths, research-ledger ids, internal document names, links to this repository) and missing required files are warnings in scaffold mode and errors with `--final`.

`EMBARGO_WAIVERS.json` holds reviewed exceptions, each tied to a file's SHA-256. There is one: the reserved-region manifest's evidence note that the organizers' `properties.transforms` fields were null. The firewall checks that file's hash at run time, so it ships unchanged.

## Open slots: who fills them, and how

| Release path | Filled by | Contract |
|---|---|---|
| `scripts/predict_z_roi.py`, `src/vesuvius_lab/ink3d_zroi_stream.py`, `tests/test_ink3d_zroi_stream.py` | z-ROI and release workstream | Picked up automatically when they land on `main` at these paths. The build then checks their imports: every `vesuvius_lab` module they import must be listed, and every third-party package must be pinned in `pyproject.toml` (the CLI's reader needs `httpx`, `numcodecs`, `zarr` and `vc-delta3d`, all pinned already). |
| `PUBLIC_TRAINING_DATA_MANIFEST.json`, `TRAINING_REGIONS.md` | the EduceLab-safe exporter (same workstream) | Commit the exporter's two outputs into this folder. Per training region: scroll, scan id, voxel size, beam energy, level-0 voxel box (half-open z, y, x), sheet-normal sign, label source and kind, source URL, the source volume's license, and the SHA-256 of everything we publish. Raw CT bytes never appear; the check fails on embedded arrays or base64. |
| `scripts/fetch_and_build_training_data.py` | same workstream | Rename the entry's `source` in `RELEASE_FILES.json` to the real path when the script lands. |
| `WEIGHTS.json` placeholders | the freeze (30 to 31 December) | Download URL, SHA-256, license, training-receipt hash and frozen inference-config hash of the submitted weights. The weights themselves are a release download, never a git file. |
| `docs/WRITEUP.md` placeholders (from `docs/submission_writeup_skeleton.md`) | freeze and audit | Written against the 11 prize requirements; section 5 maps each rule to evidence. |
| `README.md` placeholders | freeze and dry run | Final inference command and output format, training reproduction commands, licenses, acknowledgements. |

## Known release risks, found while building the scaffold

1. **Internal references in shipped modules** (14 lines today): mentions of AGENTS.md and INVARIANTS.md, research-ledger ids and `D:\vesuvius_data` paths in `ink3d_firewall.py`, `ink3d_model.py`, `ink3d_paired_face.py`, `ink3d_pilot.py` and `storage.py`. Clean them at the source in the lab, so the lab and the release stay byte-identical. They become errors with `--final`.
2. **The trainer's import chain is long.** `ink3d_stage1_trainer.py` pulls in `ink3d_arm_s_data`, `surface_growth`, `ct_quality`, `prizes`, `catalog` and `storage`, so 16 modules ship for one model. Trimming those imports would shrink the release and its audit.
3. **The in-flight inference CLI applies a lab rule to everyone.** As read on 5 December (uncommitted), it refuses PHerc0841 unless `--locked-final-eval-0841` is passed, and for any volume missing from the reserved-region manifest it needs `--pitch-um`, plus `--scroll-id` when the path does not name the scroll. The judges must be able to run the public script on any scroll, including unreleased data, with the volume and the weights and as few flags as possible. Sealing PHerc0841 is our evaluation rule, not the prize's.
4. **The code reads `configs/gp_top_third_holdout.json` relative to its own source file**, so the release must be installed in editable mode. The README says so.
5. **The PyTorch pin is provisional**: 2.14.1, CPU and CUDA 12.6 builds (CUDA 12.6 runs on a wide range of NVIDIA drivers). Change it to the version in the final training receipt, re-run `sh requirements/lock.sh` in this folder, and confirm the CUDA build in the 2 to 4 January dry run on a 24 GB L4.
6. **Figures**: the lab `.gitignore` ignores every `*.png` and every `data/` folder, so write-up figures cannot sit in this folder as PNG. Add them in the public repository at release, or add a `!` exception for this folder.
7. **Third-party notices** in `LICENSE`: confirm them against the final file list.

## Release day (8 to 9 January); each outward step needs tee's go

1. Final build passes: `python scripts/build_submission_package.py --out <dir> --final` reports no errors (no placeholders, no open slots, no internal references).
2. Two-family blind release audit of the built tree and its receipt.
3. tee creates the GitHub repository `vesuvius-3d-ink-submission` as private. In the built tree: `git init`, one commit, push. Run `python scripts/check_public_release_embargo.py <clone> --final --lab-root .` on a fresh clone; it also proves the history shares nothing with this repository.
4. Upload the weights as a release asset; check the download against `WEIGHTS.json`.
5. The repository's own CI passes on its default branch.
6. tee makes the repository public; check an anonymous clone and install.
7. tee submits the Google Form: full name, team name (the team leader submits), the GitHub link, terms accepted.

A separate private repository is not needed before then. The first point where it helps is the minimal compliant package around 20 December, to run its CI in place; creating it is tee's call.
