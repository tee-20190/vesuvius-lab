#!/usr/bin/env python3
"""Split Stage-1 Colab result archives into 64 MiB SHA-256 verified parts for harvest.

Designed to run on a Colab VM (standalone, stdlib-only) or locally, producing `part_NNN.bin`
files and `manifest.json` compatible with `colab_bank_transfer.reassemble_parts_verified`.
Default part size is 64 MiB (MAIN-039: `colab-cli 0.8.0` fails at 100 MiB and succeeds at 64 MiB).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

DEFAULT_PART_MIB: int = 64
DEFAULT_PART_BYTES: int = DEFAULT_PART_MIB * 1024 * 1024
FAT32_MAX_SINGLE_FILE_BYTES: int = 4_000_000_000


def split_results_archive(
    tar_path: Path,
    out_dir: Path,
    *,
    chunk_bytes: int = DEFAULT_PART_BYTES,
    done_sentinel: Path | None = None,
) -> dict[str, Any]:
    """Stream-split `tar_path` into `part_NNN.bin` chunks and write `manifest.json`."""
    src = Path(tar_path)
    if not src.is_file():
        raise FileNotFoundError(f"Results archive not found: {src}")
    cbytes = int(chunk_bytes)
    if cbytes <= 0:
        raise ValueError(f"chunk_bytes must be positive, got {chunk_bytes}")
    if cbytes >= FAT32_MAX_SINGLE_FILE_BYTES:
        raise ValueError(
            f"chunk_bytes={cbytes} exceeds FAT32 safe single-file guard ({FAT32_MAX_SINGLE_FILE_BYTES} bytes)"
        )

    dst = Path(out_dir)
    dst.mkdir(parents=True, exist_ok=True)
    for stale in dst.glob("part_*.bin"):
        stale.unlink()

    full_h = hashlib.sha256()
    parts: list[dict[str, Any]] = []
    stream_blk = 4 << 20
    with src.open("rb") as fh:
        idx = 0
        while True:
            first_blk = fh.read(min(stream_blk, cbytes))
            if not first_blk:
                break
            name = f"part_{idx:03d}.bin"
            part_path = dst / name
            part_h = hashlib.sha256()
            written = 0
            with part_path.open("wb") as pfh:
                blk = first_blk
                while blk:
                    pfh.write(blk)
                    part_h.update(blk)
                    full_h.update(blk)
                    written += len(blk)
                    rem = cbytes - written
                    if rem <= 0:
                        break
                    blk = fh.read(min(stream_blk, rem))
            parts.append({"name": name, "bytes": written, "sha256": part_h.hexdigest()})
            idx += 1

    manifest: dict[str, Any] = {
        "schema": "vesuvius_stage1_results_parts_64m_v1",
        "tar_name": src.name,
        "tar_bytes": int(src.stat().st_size),
        "tar_sha256": full_h.hexdigest(),
        "chunk_bytes": cbytes,
        "n_parts": len(parts),
        "parts": parts,
    }
    if done_sentinel is not None and Path(done_sentinel).is_file():
        manifest["sentinel"] = json.loads(Path(done_sentinel).read_text(encoding="utf-8"))

    manifest_path = dst / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Split a Stage-1 results tarball into 64 MiB SHA-256 verified parts"
    )
    ap.add_argument("--tar", type=Path, required=True, help="Path to results .tar.gz archive")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for parts + manifest.json")
    ap.add_argument(
        "--chunk-mb",
        type=int,
        default=DEFAULT_PART_MIB,
        help=f"Part size in MiB (default {DEFAULT_PART_MIB}; MAIN-039 colab-cli limit)",
    )
    ap.add_argument(
        "--done-sentinel",
        type=Path,
        default=None,
        help="Optional ALL_STAGE1_PAIRED_FACE_DONE JSON file to embed in manifest.json",
    )
    args = ap.parse_args(argv)
    manifest = split_results_archive(
        args.tar,
        args.out_dir,
        chunk_bytes=int(args.chunk_mb) * 1024 * 1024,
        done_sentinel=args.done_sentinel,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
