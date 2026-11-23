# `vesuvius-lab`

Cloud-first, verification-driven research workbench for the **Vesuvius Challenge** (automated 3D virtual unwrapping and cross-scroll ink detection on 79 AD Herculaneum papyrus scrolls).

## Architecture Principles

- **Code vs. Data Separation:** Clean git repo in `C:\dev\projects\active\vesuvius`; all OME-Zarr chunk caches, catalogs, slices, and checkpoints routed to `D:\vesuvius_data` (enforced by `configs/storage.toml` and `vesuvius_lab.storage`).
- **Zero-Download Streaming:** Streams multiscale OME-Zarr chunks directly from AWS Open Data (`s3://vesuvius-challenge-open-data`, `us-east-1`, anonymous access, `CC BY-NC 4.0`).
- **Cloud GPU Training:** Heavy 3D PyTorch / `vesuvius` training runs on Google Colab Pro+ Blackwell (`scripts/colab_bootstrap.py`), keeping local Windows dependencies lightweight (`< 200 MB`).
- **Governance:** See [`DIRECTION.md`](DIRECTION.md), [`AGENTS.md`](AGENTS.md), and [`INVARIANTS.md`](INVARIANTS.md).

## Quickstart

```powershell
# 1. Verify environment, D:\vesuvius_data routing, and C: free-space guard
uv run vesuvius-lab doctor

# 2. Fetch and index all live scrolls from AWS Open Data
uv run vesuvius-lab catalog --save

# 3. Inspect a specific scroll's volumes, resolutions, and precomputed surface predictions
uv run vesuvius-lab inspect PHerc0125

# 4. Stream a real downsampled cross-section slice (enforce prize volume eligibility with --prize-track)
uv run vesuvius-lab preview PHerc1203 --prize-track first_letters --level 3

# 5. Check that a scroll volume is the one a prize actually accepts
uv run vesuvius-lab prize-check PHerc1203 20250820131727 --track grand_prize

# 6. Verify the sealed cross-scroll benchmark against its SHA-256 FREEZE.json and clean git state
uv run vesuvius-lab freeze-verify configs/benchmarks/cross_scroll_v2 --check-catalog

# 7. Run unit tests (no PyTorch needed)
uv run pytest
```

## Baseline runner (Colab only)

1. `scripts/colab_villa_parity_check.py` loads all pinned checkpoints on Colab GPU and verifies FP32 + deployment FP16 activation parity (depth-fusion and logits) against pinned `ScrollPrize/villa@c8f3ba45`, plus exact deterministic replay on fixed synthetic inputs, before touching held-out data.
2. `scripts/colab_blackwell_baseline.py` runs the public `ink_9um` / `reader-v3` / `argus-v3` / `argus-v3-ik-clean` checkpoints over `configs/benchmarks/cross_scroll_v2` on Colab GPU, streaming surface volumes from S3 after verifying frozen S3 content inventories, clean git state, and `--parity-receipt`. It refuses to run on Windows; `--dry-run` verifies the freeze and prints the plan locally without PyTorch.

## Sprint 3B Stage 1 runner (Colab only)

`scripts/colab_stage1_herculex.py` validates the HerculeX-to-inference path on known writing (`PHerc0139` w040). Inputs, the one HerculeX work unit, sampling settings, every acceptance tolerance and the reader rules are sealed in `configs/stage1/herculex_pherc0139_w040_v4` before any candidate output exists.

```powershell
# Verify the Stage 1 seal and clean git state
uv run vesuvius-lab stage1-verify configs/stage1/herculex_pherc0139_w040_v4

# Print the plan locally (no PyTorch, no S3, no HerculeX)
uv run python scripts/colab_stage1_herculex.py --stage-dir configs/stage1/herculex_pherc0139_w040_v4 --dry-run

# Re-measure the reference-only quantities the declaration was fixed on (CPU; published mesh, raw CT
# and published stack only; no fitted mesh, no ink model; caches about 1.5 GB of CT under D:\vesuvius_data)
uv run --with "zarr>=3" python scripts/stage1_reference_probe.py --stage-dir configs/stage1/herculex_pherc0139_w040_v4 --labels

# From the project checkout, set these paths to the issued bundle, run folder and custody bundle.
$stage = "configs/stage1/herculex_pherc0139_w040_v4"
$run = "D:/vesuvius_data/outputs/<run_id>"
$bundle = "${run}_blinded_review.zip"
$custody = "D:/vesuvius_data/custody/<run_id>_CUSTODY"
$receipt = "$run/run_receipt.json"
$signer = "$custody/<run_id>_decision_signer.key"
# 1. Declare the readers in run custody before committing any verdict.
uv run vesuvius-lab verdict-roster $bundle neon reader-2 --pixel-receipt $receipt --signer $signer
# 2. Check drafts as often as needed. Read-only: nothing is written or committed.
uv run vesuvius-lab verdict-validate $bundle reader-a-draft.json
# 3. Lock each declared reader's FINAL file. A committed verdict can never be replaced.
uv run vesuvius-lab verdict-commit $bundle reader-a.json --pixel-receipt $receipt
uv run vesuvius-lab verdict-commit $bundle reader-b.json --pixel-receipt $receipt
# 4. Decide from exactly the declared roster.
uv run vesuvius-lab stage1-advance $bundle reader-a.json reader-b.json --key "$custody/<run_id>_blinded_key.json" `
    --pixel-receipt $receipt --commitment "$custody/<run_id>_blinded_commitment.json" `
    --signer $signer --stage-dir $stage
```

Give each independent reader the public ZIP and their declared reader ID. Keep the signed declaration
beside the signer and the reader ledger beside the issuing run receipt. `verdict-commit` binds the final
verdict bytes to that declaration. `stage1-advance` verifies the signer, the signed pixel receipt and
metrics, and one committed verdict per declared reader before sealing the roster and opening the panel key.
It writes the signed `advance_decision.json` beside the run receipt.
Exit code 0 means advance, 3 records a failed decision, and 2 means verification failed.

The run ends with a STAGE 1 CUSTODY block. It lists the reader ZIP, the commitment, the sealed key,
the private decision signer and the archive parts. It also writes `<custody-dir>/<run_id>_CUSTODY.zip`
(commitment, key and signer, with digests) outside the outputs folder. Download both before the
Colab runtime ends, and keep the custody bundle apart from the reader ZIP and the run archive. The
v1 (`5cfa6b0`), v2 (`c36ee46`) and v3 (`ffb3256`) directories preserve the historical audit baselines.
An incomplete export returns a nonzero status and reports the original paths and every completed archive part.

HerculeX runs from its own pinned checkout and locked interpreter in a fresh single-volume root (`src/vesuvius_lab/herculex_guard.py`, `herculex_driver.py`); meshes are rendered only after being written, hashed and reloaded (`tifxyz.py`). Everything that does not need the fit (seal, GPU match, HerculeX kernel preflight, reference pre-check, checkpoints, reference render gate) runs before it. The Colab setup and the resume rules are in the runner's docstring.

`tests/test_stage1_runner.py` executes the runner's `main()` end to end on stand-ins (synthetic CT, a stand-in HerculeX session and network), so its glue is exercised on the workstation; the real HerculeX fit and the real checkpoints run only on Colab.
