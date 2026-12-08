#!/usr/bin/env python3
"""Colab VM staging worker for Stage-1 PairedFaceStudent3D training runs.

Verifies the uploaded bank archive and sidecar manifest SHA-256 digests, unpacks the repository
tarball, probes/installs missing Python dependencies (such as `numcodecs`, absent on stock Colab
GPU VMs per MAIN-039), runs `job_stage1_paired_face.check_bank_manifest` BEFORE unpacking the
bank archive, verifies extracted manifest equality, and writes structured JSON milestone status.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REQUIRED_REPO_FILES: tuple[str, ...] = (
    "configs/gp_top_third_holdout.json",
    "scripts/colab_pipeline/job_stage1_paired_face.py",
    "src/vesuvius_lab/ink3d_firewall.py",
    "src/vesuvius_lab/ink3d_paired_face.py",
    "src/vesuvius_lab/ink3d_stage1_trainer.py",
)
DEFAULT_PIP_PACKAGES: tuple[str, ...] = (
    "numcodecs",
    "zarr",
    "tifffile",
    "pillow",
    "scipy",
    "filelock",
)
BANK_MANIFEST_NAME = "arm_s_bank_manifest.json"


def sha256_file(path: Path, *, chunk_bytes: int = 4 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for blk in iter(lambda: fh.read(chunk_bytes), b""):
            h.update(blk)
    return h.hexdigest()


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_status(status_path: Path, state: str, events: list[dict[str, Any]]) -> None:
    status_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = status_path.with_suffix(status_path.suffix + ".tmp")
    payload = {"state": state, "events": events}
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(status_path)


def _extract_tar_safely(tar_path: Path, dst_dir: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r:*") as tf:
        tf.extractall(dst_dir, filter="data")


def _probe_imports(repo_dir: Path, *, check_torch: bool = True) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    py_paths = [str(repo_dir / "src"), str(repo_dir / "scripts" / "colab_pipeline")]
    if env.get("PYTHONPATH"):
        py_paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(py_paths)
    if check_torch:
        code = (
            "import torch, numpy, scipy, job_stage1_paired_face, stage1_progress_launcher; "
            "print('TORCH', torch.__version__, 'CUDA', torch.cuda.is_available(), "
            "torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
        )
    else:
        code = (
            "import numpy, scipy, job_stage1_paired_face, stage1_progress_launcher; "
            "print('IMPORTS_OK_NO_TORCH')"
        )
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def _run_firewall_check(repo_dir: Path, sidecar_manifest: Path) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    py_paths = [str(repo_dir / "src"), str(repo_dir / "scripts" / "colab_pipeline")]
    if env.get("PYTHONPATH"):
        py_paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(py_paths)
    code = (
        "import json, sys; from pathlib import Path; "
        "import job_stage1_paired_face as job; "
        "from vesuvius_lab import ink3d_firewall as fw; "
        "man = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8')); "
        "parents = sorted(job.check_bank_manifest(fw.HoldoutFirewall(), man)); "
        "print('EVAL_PARENTS', parents)"
    )
    return subprocess.run(
        [sys.executable, "-c", code, str(sidecar_manifest)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def stage_stage1_workspace(
    *,
    bank_tar: Path,
    expected_tar_sha256: str,
    sidecar_manifest: Path,
    expected_manifest_sha256: str,
    repo_tar: Path,
    repo_dir: Path,
    bank_dir: Path,
    status_json: Path,
    pip_packages: tuple[str, ...] = DEFAULT_PIP_PACKAGES,
    skip_pip: bool = False,
    skip_torch_probe: bool = False,
) -> dict[str, Any]:
    """Verify archives, unpack repo, ensure deps, firewall-check manifest, then unpack bank."""
    t_all = time.monotonic()
    events: list[dict[str, Any]] = []

    def _record(state_name: str, extra: dict[str, Any], *, overall: str = "STAGING") -> None:
        ev = {"utc": _utc_now(), "state": state_name, **extra}
        events.append(ev)
        _write_status(status_json, overall, events)
        print(f"[stage] {json.dumps(ev)}", flush=True)

    try:
        # 1. Verify bank tar SHA-256
        t0 = time.monotonic()
        got_tar_sha = sha256_file(bank_tar)
        exp_tar = str(expected_tar_sha256).strip().lower()
        if got_tar_sha.lower() != exp_tar:
            raise ValueError(f"Bank tar SHA-256 mismatch: got {got_tar_sha} != expected {exp_tar}")
        _record(
            "tar_reverified",
            {
                "sha256": got_tar_sha,
                "bytes": int(bank_tar.stat().st_size),
                "seconds": round(time.monotonic() - t0, 1),
            },
        )

        # 2. Verify sidecar manifest SHA-256
        got_man_sha = sha256_file(sidecar_manifest)
        exp_man = str(expected_manifest_sha256).strip().lower()
        if got_man_sha.lower() != exp_man:
            raise ValueError(
                f"Sidecar manifest SHA-256 mismatch: got {got_man_sha} != expected {exp_man}"
            )
        _record("sidecar_manifest_verified", {"sha256": got_man_sha})

        # 3. Unpack repo tarball and verify core files
        if repo_dir.exists():
            shutil.rmtree(repo_dir)
        _extract_tar_safely(repo_tar, repo_dir)
        missing = [rel for rel in REQUIRED_REPO_FILES if not (repo_dir / rel).is_file()]
        if missing:
            raise FileNotFoundError(f"Unpacked repo missing required files: {missing}")
        _record("repo_unpacked", {"checked": list(REQUIRED_REPO_FILES)})

        # 4. Probe imports; auto-install missing deps (e.g. numcodecs) unless --skip-pip
        probe = _probe_imports(repo_dir, check_torch=not skip_torch_probe)
        if probe.returncode != 0:
            if skip_pip or not pip_packages:
                raise RuntimeError(f"Import probe failed: {probe.stderr.strip()}")
            _record("import_failed_installing", {"stderr": probe.stderr[-2000:]})
            pip_res = subprocess.run(
                [sys.executable, "-m", "pip", "install", "-q", *pip_packages],
                capture_output=True,
                text=True,
                check=False,
            )
            _record(
                "pip_installed",
                {"rc": int(pip_res.returncode), "tail": (pip_res.stderr or pip_res.stdout)[-1500:]},
            )
            if pip_res.returncode != 0:
                raise RuntimeError(f"pip install failed (rc={pip_res.returncode})")
            probe = _probe_imports(repo_dir, check_torch=not skip_torch_probe)
            if probe.returncode != 0:
                raise RuntimeError(f"Import probe still failing after pip install: {probe.stderr}")
        _record("imports_ok", {"probe": probe.stdout.strip()})

        # 5. Run HoldoutFirewall check on sidecar manifest BEFORE unpacking any shard
        fw_res = _run_firewall_check(repo_dir, sidecar_manifest)
        if fw_res.returncode != 0:
            raise RuntimeError(f"Firewall check refused bank: {fw_res.stderr.strip()}")
        _record("firewall_check_passed", {"out": fw_res.stdout.strip()})

        # 6. Unpack bank tar and confirm extracted manifest matches verified sidecar byte-for-byte
        t_u = time.monotonic()
        if bank_dir.exists():
            shutil.rmtree(bank_dir)
        _extract_tar_safely(bank_tar, bank_dir)
        unpacked_man = bank_dir / BANK_MANIFEST_NAME
        if not unpacked_man.is_file() or sha256_file(unpacked_man).lower() != exp_man:
            shutil.rmtree(bank_dir, ignore_errors=True)
            raise ValueError(
                f"Unpacked {BANK_MANIFEST_NAME} does not match verified sidecar SHA {exp_man}"
            )
        n_files = sum(1 for p in bank_dir.rglob("*") if p.is_file())
        _record(
            "bank_unpacked",
            {"files": n_files, "seconds": round(time.monotonic() - t_u, 1)},
        )

        # 7. Final STAGED milestone
        _record(
            "STAGED",
            {"total_seconds": round(time.monotonic() - t_all, 1)},
            overall="STAGED",
        )
        return {"state": "STAGED", "events": events}
    except Exception as exc:
        _record(
            "FAILED",
            {"error": f"{type(exc).__name__}: {exc}"},
            overall="FAILED",
        )
        raise


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage and firewall-verify a Stage-1 Colab VM run")
    ap.add_argument("--bank-tar", type=Path, required=True)
    ap.add_argument("--expected-tar-sha256", required=True)
    ap.add_argument("--sidecar-manifest", type=Path, required=True)
    ap.add_argument("--expected-manifest-sha256", required=True)
    ap.add_argument("--repo-tar", type=Path, required=True)
    ap.add_argument("--repo-dir", type=Path, default=Path("/content/repo"))
    ap.add_argument("--bank-dir", type=Path, default=Path("/content/bank_det1"))
    ap.add_argument("--status-json", type=Path, default=Path("/content/stage1_stage_status.json"))
    ap.add_argument(
        "--pip-packages",
        default=",".join(DEFAULT_PIP_PACKAGES),
        help="Comma-separated packages to pip install if import probe fails",
    )
    ap.add_argument("--skip-pip", action="store_true")
    ap.add_argument("--skip-torch-probe", action="store_true")
    args = ap.parse_args(argv)

    pkgs = tuple(p.strip() for p in args.pip_packages.split(",") if p.strip())
    stage_stage1_workspace(
        bank_tar=args.bank_tar,
        expected_tar_sha256=args.expected_tar_sha256,
        sidecar_manifest=args.sidecar_manifest,
        expected_manifest_sha256=args.expected_manifest_sha256,
        repo_tar=args.repo_tar,
        repo_dir=args.repo_dir,
        bank_dir=args.bank_dir,
        status_json=args.status_json,
        pip_packages=pkgs,
        skip_pip=bool(args.skip_pip),
        skip_torch_probe=bool(args.skip_torch_probe),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
