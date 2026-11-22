"""Colab Pro+ Blackwell (95 GB VRAM) bootstrap template for Vesuvius Challenge ML runs.

Run inside a Google Colab GPU runtime (never install heavy CUDA wheels onto local C:).
Streams OME-Zarr chunks directly from AWS Open Data (s3://vesuvius-challenge-open-data)
and installs official ScrollPrize/villa + vesuvius tooling in ephemeral cloud storage.
"""

from __future__ import annotations

import platform
import subprocess
import sys


def main() -> None:
    print(f"Python: {sys.version}")
    print(f"Platform: {platform.platform()}")
    subprocess.run(["nvidia-smi"], check=False)
    print(
        "\nRecommended Colab Blackwell setup commands:\n"
        "  !pip install -q uv\n"
        "  !uv pip install --system vesuvius zarr s3fs timm einops\n"
        "  # Review license at https://scrollprize.org/data and https://dl.ash2txt.org/LICENSE.txt\n"
        "  # Then accept terms before using ash2txt-hosted volumes:\n"
        "  # !vesuvius.accept_terms --yes\n"
    )


if __name__ == "__main__":
    main()
