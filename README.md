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

# 4. Stream a real downsampled cross-section slice (no full-volume download!)
uv run vesuvius-lab preview PHerc0125 --level 3

# 5. Run unit tests
uv run pytest
```
