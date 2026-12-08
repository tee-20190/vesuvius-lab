#!/usr/bin/env python3
"""FAT32-safe (<4 GiB) chunked tarball split, SHA-256 verification, and reassembly utilities.

Promoted from one-off Stage-1 bank transfer helpers so Colab <-> Windows FAT32 `D:` transfers
always verify per-part and full-archive SHA-256 digests and guard the 4 GiB FAT32 single-file limit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

# Leave headroom below the hard FAT32 limit (4,294,967,295 bytes)
FAT32_MAX_SINGLE_FILE_BYTES: int = 4_000_000_000
DEFAULT_PART_BYTES: int = 64 * 1024 * 1024  # 64 MiB (MAIN-039: 100 MiB fails on colab-cli 0.8.0)


def sha256_file(path: Path, *, chunk_bytes: int = 4 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for blk in iter(lambda: fh.read(chunk_bytes), b""):
            h.update(blk)
    return h.hexdigest()


def split_file_to_parts(
    src_path: Path,
    parts_dir: Path,
    *,
    chunk_bytes: int = DEFAULT_PART_BYTES,
    enforce_fat32_limit: bool = True,
) -> dict[str, Any]:
    """Stream-split `src_path` into deterministic `part_NNN.bin` chunks (<4 GiB FAT32 safe) + `parts_manifest.json`."""
    src = Path(src_path)
    if not src.is_file():
        raise FileNotFoundError(f"Source archive not found: {src}")
    cbytes = int(chunk_bytes)
    if cbytes <= 0:
        raise ValueError(f"chunk_bytes must be positive, got {chunk_bytes}")
    if enforce_fat32_limit and cbytes >= FAT32_MAX_SINGLE_FILE_BYTES:
        raise ValueError(
            f"chunk_bytes={cbytes} exceeds FAT32 safe single-file guard ({FAT32_MAX_SINGLE_FILE_BYTES} bytes)"
        )
    dst = Path(parts_dir)
    dst.mkdir(parents=True, exist_ok=True)

    full_h = hashlib.sha256()
    parts: list[dict[str, Any]] = []
    stream_blk = 4 << 20
    with src.open("rb") as fh:
        idx = 0
        while True:
            name = f"part_{idx:03d}.bin"
            part_path = dst / name
            part_h = hashlib.sha256()
            part_written = 0
            first_blk = fh.read(min(stream_blk, cbytes))
            if not first_blk:
                break
            with part_path.open("wb") as pfh:
                blk = first_blk
                while blk:
                    pfh.write(blk)
                    part_h.update(blk)
                    full_h.update(blk)
                    part_written += len(blk)
                    rem = cbytes - part_written
                    if rem <= 0:
                        break
                    blk = fh.read(min(stream_blk, rem))
            parts.append(
                {
                    "name": name,
                    "bytes": part_written,
                    "sha256": part_h.hexdigest(),
                }
            )
            idx += 1

    manifest: dict[str, Any] = {
        "schema": "vesuvius_fat32_bank_parts_v1",
        "source": str(src),
        "tar_bytes": int(src.stat().st_size),
        "tar_sha256": full_h.hexdigest(),
        "chunk_bytes": int(chunk_bytes),
        "n_parts": len(parts),
        "parts": parts,
    }
    (dst / "parts_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def reassemble_parts_verified(
    parts_dir: Path,
    dst_path: Path,
    *,
    manifest_path: Path | None = None,
    enforce_fat32_limit: bool = True,
    cleanup_parts: bool = False,
) -> dict[str, Any]:
    """Verify every part SHA-256, reassemble to `dst_path`, and verify full archive SHA-256."""
    pdir = Path(parts_dir)
    mpath = Path(manifest_path) if manifest_path is not None else (pdir / "parts_manifest.json")
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    exp_bytes = int(manifest["tar_bytes"])
    exp_sha = str(manifest["tar_sha256"]).lower()
    if enforce_fat32_limit and exp_bytes >= FAT32_MAX_SINGLE_FILE_BYTES:
        raise ValueError(
            f"Archive size {exp_bytes} bytes exceeds FAT32 safe single-file guard "
            f"({FAT32_MAX_SINGLE_FILE_BYTES} bytes)"
        )

    out_path = Path(dst_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".part")
    full_h = hashlib.sha256()
    written = 0
    try:
        with tmp_path.open("wb") as out_fh:
            for part in manifest["parts"]:
                lp = pdir / str(part["name"])
                if not lp.is_file():
                    raise FileNotFoundError(f"Missing archive part: {lp}")
                part_h = hashlib.sha256()
                part_bytes = 0
                with lp.open("rb") as src_fh:
                    for blk in iter(lambda: src_fh.read(4 << 20), b""):
                        if enforce_fat32_limit and (written + part_bytes + len(blk)) >= FAT32_MAX_SINGLE_FILE_BYTES:
                            raise ValueError(
                                f"Actual reassembled size exceeds FAT32 safe single-file guard "
                                f"({FAT32_MAX_SINGLE_FILE_BYTES} bytes)"
                            )
                        out_fh.write(blk)
                        part_h.update(blk)
                        full_h.update(blk)
                        part_bytes += len(blk)
                if part_bytes != int(part["bytes"]):
                    raise ValueError(
                        f"Size mismatch on {lp.name}: got {part_bytes} != expected {part['bytes']}"
                    )
                got_part_sha = part_h.hexdigest().lower()
                if got_part_sha != str(part["sha256"]).lower():
                    raise ValueError(
                        f"SHA-256 mismatch on {lp.name}: got {got_part_sha} != expected {part['sha256']}"
                    )
                written += part_bytes
        got_full_sha = full_h.hexdigest().lower()
        if written != exp_bytes or got_full_sha != exp_sha:
            raise ValueError(
                f"Reassembled archive verification failed: bytes={written}/{exp_bytes}, "
                f"sha={got_full_sha[:16]}/{exp_sha[:16]}"
            )
        tmp_path.replace(out_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    if cleanup_parts:
        shutil.rmtree(pdir, ignore_errors=True)
    return {
        "dst_path": str(out_path),
        "tar_bytes": written,
        "tar_sha256": got_full_sha,
        "n_parts": len(manifest["parts"]),
        "verified": True,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="FAT32-safe SHA-256 split/reassemble helper")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp_s = sub.add_parser("split", help="Split a tarball into SHA-256 verified parts")
    sp_s.add_argument("src", type=Path)
    sp_s.add_argument("parts_dir", type=Path)
    sp_s.add_argument("--chunk-mb", type=int, default=64)

    sp_r = sub.add_parser("reassemble", help="Verify parts and reassemble tarball")
    sp_r.add_argument("parts_dir", type=Path)
    sp_r.add_argument("dst", type=Path)
    sp_r.add_argument("--manifest", type=Path, default=None)
    sp_r.add_argument("--cleanup-parts", action="store_true")

    args = ap.parse_args(argv)
    if args.cmd == "split":
        res = split_file_to_parts(args.src, args.parts_dir, chunk_bytes=int(args.chunk_mb) * 1024 * 1024)
    else:
        res = reassemble_parts_verified(
            args.parts_dir, args.dst, manifest_path=args.manifest, cleanup_parts=bool(args.cleanup_parts)
        )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
