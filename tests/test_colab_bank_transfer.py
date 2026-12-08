"""Torch-free tests for the 64 MiB Colab bank transfer & promoted Stage-1 helper scripts."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
COLAB_DIR = REPO_ROOT / "scripts" / "colab_pipeline"


def _load_mod(name: str):
    path = COLAB_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"test_{name}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_colab_bank_transfer_64mib_default_roundtrip_and_fat32_guard(tmp_path: Path) -> None:
    bt = _load_mod("colab_bank_transfer")
    assert bt.DEFAULT_PART_BYTES == 64 * 1024 * 1024

    # Verify CLI --chunk-mb defaults to 64
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("split")
    sp.add_argument("src", type=Path)
    sp.add_argument("parts_dir", type=Path)
    sp.add_argument("--chunk-mb", type=int, default=bt.DEFAULT_PART_BYTES // (1024 * 1024))
    assert sp.parse_args(["a", "b"]).chunk_mb == 64

    src = tmp_path / "bank.tar.gz"
    payload = b"stage1_bank_chunk_test_" * 4096
    src.write_bytes(payload)

    # FAT32 >= 4 GiB chunk guard
    with pytest.raises(ValueError, match="FAT32"):
        bt.split_file_to_parts(
            src, tmp_path / "fat32_bad", chunk_bytes=bt.FAT32_MAX_SINGLE_FILE_BYTES
        )

    parts_dir = tmp_path / "parts_64m"
    manifest = bt.split_file_to_parts(src, parts_dir, chunk_bytes=20_000)
    assert manifest["n_parts"] == 5
    assert manifest["tar_bytes"] == len(payload)

    # Corrupted part MUST fail SHA-256 verification before replacing destination
    p0 = parts_dir / "part_000.bin"
    orig_p0 = p0.read_bytes()
    p0.write_bytes(bytes([orig_p0[0] ^ 0xFF]) + orig_p0[1:])
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        bt.reassemble_parts_verified(parts_dir, tmp_path / "corrupt.tar.gz")
    assert not (tmp_path / "corrupt.tar.gz").exists()

    # Restoring part_000 passes verified reassembly
    p0.write_bytes(orig_p0)
    rebuilt = tmp_path / "rebuilt.tar.gz"
    res = bt.reassemble_parts_verified(parts_dir, rebuilt, cleanup_parts=True)
    assert res["verified"] is True
    assert res["tar_sha256"] == manifest["tar_sha256"]
    assert rebuilt.read_bytes() == payload
    assert not parts_dir.exists()

    # FAT32 guard on reassembly manifest declaring >= 4 GiB
    oversized_dir = tmp_path / "oversized"
    oversized_dir.mkdir()
    (oversized_dir / "parts_manifest.json").write_text(
        json.dumps(
            {
                "tar_bytes": bt.FAT32_MAX_SINGLE_FILE_BYTES,
                "tar_sha256": "0" * 64,
                "parts": [],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="FAT32"):
        bt.reassemble_parts_verified(oversized_dir, tmp_path / "too_big.tar.gz")


def test_vm_split_results_64m_roundtrip_and_sentinel_embedding(tmp_path: Path) -> None:
    bt = _load_mod("colab_bank_transfer")
    splitter = _load_mod("vm_split_results_64m")
    assert splitter.DEFAULT_PART_BYTES == 64 * 1024 * 1024

    tar_p = tmp_path / "stage1_results.tar.gz"
    raw = b"stage1_results_payload_" * 3000
    tar_p.write_bytes(raw)
    sentinel_p = tmp_path / "ALL_STAGE1_PAIRED_FACE_DONE"
    sentinel_p.write_text(
        json.dumps({"status": "ALL_STAGE1_PAIRED_FACE_DONE", "checkpoint_reload_passed": True}),
        encoding="utf-8",
    )

    out_dir = tmp_path / "dl_parts"
    manifest = splitter.split_results_archive(
        tar_p, out_dir, chunk_bytes=16_384, done_sentinel=sentinel_p
    )
    assert manifest["tar_name"] == "stage1_results.tar.gz"
    assert manifest["sentinel"]["status"] == "ALL_STAGE1_PAIRED_FACE_DONE"
    assert (out_dir / "manifest.json").is_file()

    # Reassemble using colab_bank_transfer against manifest.json
    dst = tmp_path / "harvested.tar.gz"
    res = bt.reassemble_parts_verified(out_dir, dst, manifest_path=out_dir / "manifest.json")
    assert res["verified"] is True
    assert dst.read_bytes() == raw


def test_promoted_colab_helpers_import_cleanly_without_torch() -> None:
    launcher = _load_mod("stage1_progress_launcher")
    worker = _load_mod("vm_stage1_stage_worker")
    assert "torch" not in sys.modules

    assert launcher.should_log_update(1) is True
    assert launcher.should_log_update(30) is True
    assert launcher.should_log_update(31) is False
    assert launcher.should_log_update(40) is True
    ev = launcher.format_progress_event(
        update=4, elapsed_s=64.0, micro_losses=[2.5, 2.4, 2.3, 2.2], peak_gpu_gb=14.23
    )
    assert ev["update"] == 4 and ev["all_finite"] is True and ev["sec_per_update"] == 16.0

    assert "numcodecs" in worker.DEFAULT_PIP_PACKAGES
    sh_script = COLAB_DIR / "colab_stage1_upload_harvest_64m.sh"
    sh_text = sh_script.read_text(encoding="utf-8")
    assert "MSYS_NO_PATHCONV=1" in sh_text
    assert "/home/tee-/.local/bin/colab" in sh_text
    assert "CHUNK_MB=64" in sh_text
    assert "scratchpad" not in sh_text.lower()
