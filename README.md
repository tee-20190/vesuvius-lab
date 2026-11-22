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
uv run --extra dev pytest
```

## Baseline runner (Colab only)

1. `scripts/colab_villa_parity_check.py` loads all pinned checkpoints on Colab GPU and verifies FP32 + deployment FP16 activation parity (depth-fusion and logits) against pinned `ScrollPrize/villa@c8f3ba45`, plus exact deterministic replay on fixed synthetic inputs, before touching held-out data.
2. `scripts/colab_blackwell_baseline.py` runs the public `ink_9um` / `reader-v3` / `argus-v3` / `argus-v3-ik-clean` checkpoints over `configs/benchmarks/cross_scroll_v2` on Colab GPU, streaming surface volumes from S3 after verifying frozen S3 content inventories, clean git state, and `--parity-receipt`. It refuses to run on Windows; `--dry-run` verifies the freeze and prints the plan locally without PyTorch.

## Sprint 3B Stage 1 runner (Colab only)

`scripts/colab_stage1_herculex.py` validates the HerculeX-to-inference path on known writing (`PHerc0139` w040). Inputs, the one HerculeX work unit, sampling settings and every acceptance tolerance are sealed in `configs/stage1/herculex_pherc0139_w040_v2` before any candidate output exists.

```powershell
# Verify the Stage 1 seal and clean git state
uv run vesuvius-lab stage1-verify configs/stage1/herculex_pherc0139_w040_v2

# Print the plan locally (no PyTorch, no S3, no HerculeX)
uv run python scripts/colab_stage1_herculex.py --stage-dir configs/stage1/herculex_pherc0139_w040_v2 --dry-run

# Re-measure the reference-only quantities the declaration was fixed on (CPU; published mesh, raw CT
# and published stack only; no fitted mesh, no ink model; caches about 1.5 GB of CT under D:\vesuvius_data)
uv run --with "zarr>=3" python scripts/stage1_reference_probe.py --stage-dir configs/stage1/herculex_pherc0139_w040_v2 --labels

# From the project checkout, set these paths to the issued bundle and run folder.
$stage = "configs/stage1/herculex_pherc0139_w040_v2"
$run = "D:/vesuvius_data/outputs/<run_id>"
$bundle = "${run}_blinded_review.zip"
uv run vesuvius-lab verdict-validate $bundle reader-a.json
uv run vesuvius-lab verdict-validate $bundle reader-b.json
uv run vesuvius-lab stage1-advance $bundle reader-a.json reader-b.json --key "$run/blinded_key.json" `
    --commitment "${run}_blinded_commitment.json" --stage-dir $stage
```

Give each independent reader the public ZIP. Collect their verdicts on the issuing side and run
`verdict-validate` once per reader. It commits each file's exact bytes. Supply the complete roster to
`stage1-advance` (`verdict-score` is equivalent). It verifies the signed pixel receipt and its metrics,
locks the roster before opening the key, and writes the Ed25519-signed `advance_decision.json` beside
`run_receipt.json`. Exit code 0 means advance, 3 records a failed decision, and 2 means verification failed.
Preserve the private `<run_id>_decision_signer.key` separately from both the reader ZIP and the run
archive when moving the run off Colab. The bundle pins its public key. The v1 directory preserves the
historical audit baseline at `5cfa6b0`.

HerculeX runs from its own pinned checkout and locked interpreter in a fresh single-volume root (`src/vesuvius_lab/herculex_guard.py`, `herculex_driver.py`); meshes are rendered only after being written, hashed and reloaded (`tifxyz.py`). Everything that does not need the fit (seal, GPU match, HerculeX kernel preflight, reference pre-check, checkpoints, reference render gate) runs before it. The Colab setup and the resume rules are in the runner's docstring.

`tests/test_stage1_runner.py` executes the runner's `main()` end to end on stand-ins (synthetic CT, a stand-in HerculeX session and network), so its glue is exercised on the workstation; the real HerculeX fit and the real checkpoints run only on Colab.
