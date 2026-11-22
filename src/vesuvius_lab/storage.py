"""Storage routing, disk-space guards, and deterministic SHA-256 receipts."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import tomllib
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "storage.toml"
REPO_ROOT = Path(__file__).resolve().parents[2].resolve()
APPROVED_WINDOWS_DATA_ROOT = Path("D:/vesuvius_data")
SUBDIRS = ("cache", "catalog", "checkpoints", "outputs", "slices")


@dataclass(frozen=True)
class StorageConfig:
    data_root: Path
    min_c_drive_free_gb: float
    min_data_drive_free_gb: float
    aws_open_data_bucket: str
    aws_open_data_http_base: str
    aws_region: str
    metadata_url: str


def validate_workstation_data_root(data_root: Path, *, os_name: str | None = None) -> Path:
    """Enforce that workstation data lives strictly inside ``D:\\vesuvius_data`` (never repo/other drives)."""
    resolved = Path(data_root).resolve()
    is_windows = (os_name if os_name is not None else os.name) == "nt"
    if resolved == REPO_ROOT or resolved.is_relative_to(REPO_ROOT):
        raise ValueError(
            f"data_root {resolved} lies inside the git repository {REPO_ROOT}; "
            "all data and outputs must live outside the repo (INVARIANTS.md rule 1)."
        )
    if is_windows:
        approved = APPROVED_WINDOWS_DATA_ROOT.resolve()
        if resolved != approved and not resolved.is_relative_to(approved):
            raise ValueError(
                f"data_root {resolved} is outside approved workstation data root {approved}; "
                "on Windows all data must live under D:\\vesuvius_data (AGENTS.md / INVARIANTS.md)."
            )
    return resolved


def load_storage_config(config_path: Path | None = None) -> StorageConfig:
    path = config_path or DEFAULT_CONFIG_PATH
    with path.open("rb") as fh:
        raw = tomllib.load(fh)
    storage = raw["storage"]
    remote = raw["remote"]
    env_override = os.environ.get("VESUVIUS_DATA_DIR")
    data_root = validate_workstation_data_root(
        Path(env_override) if env_override else Path(storage["data_root"])
    )
    min_c = float(storage["min_c_drive_free_gb"])
    min_d = float(storage["min_data_drive_free_gb"])
    if not (math.isfinite(min_c) and min_c >= 0.0 and math.isfinite(min_d) and min_d >= 0.0):
        raise ValueError(f"storage free-space minimums must be finite and >= 0, got {(min_c, min_d)}")
    return StorageConfig(
        data_root=data_root,
        min_c_drive_free_gb=min_c,
        min_data_drive_free_gb=min_d,
        aws_open_data_bucket=str(remote["aws_open_data_bucket"]),
        aws_open_data_http_base=str(remote["aws_open_data_http_base"]).rstrip("/"),
        aws_region=str(remote["aws_region"]),
        metadata_url=str(remote["metadata_url"]),
    )


def free_space_gb(path: Path) -> float:
    probe = path
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    return usage.free / (1024**3)


def check_disk_guards(config: StorageConfig) -> dict[str, Any]:
    if not (
        math.isfinite(config.min_c_drive_free_gb)
        and config.min_c_drive_free_gb >= 0.0
        and math.isfinite(config.min_data_drive_free_gb)
        and config.min_data_drive_free_gb >= 0.0
    ):
        raise ValueError(
            "disk guard thresholds must be finite and >= 0, got "
            f"({config.min_c_drive_free_gb}, {config.min_data_drive_free_gb})"
        )
    c_path = Path("C:/") if os.name == "nt" else Path("/")
    c_free = free_space_gb(c_path)
    data_free = free_space_gb(config.data_root)
    c_ok = c_free >= config.min_c_drive_free_gb
    data_ok = data_free >= config.min_data_drive_free_gb
    return {
        "c_drive_free_gb": round(c_free, 2),
        "c_drive_min_gb": config.min_c_drive_free_gb,
        "c_drive_ok": c_ok,
        "data_root": str(config.data_root),
        "data_drive_free_gb": round(data_free, 2),
        "data_drive_min_gb": config.min_data_drive_free_gb,
        "data_drive_ok": data_ok,
        "ok": c_ok and data_ok,
    }


def ensure_data_dirs(config: StorageConfig, enforce_guards: bool = True) -> dict[str, Path]:
    if enforce_guards:
        status = check_disk_guards(config)
        if not status["ok"]:
            raise RuntimeError(
                f"Disk safety guard tripped: C: free={status['c_drive_free_gb']} GB "
                f"(min {status['c_drive_min_gb']} GB), data drive free="
                f"{status['data_drive_free_gb']} GB (min {status['data_drive_min_gb']} GB)."
            )
    config.data_root.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {"root": config.data_root}
    for sub in SUBDIRS:
        p = config.data_root / sub
        p.mkdir(parents=True, exist_ok=True)
        paths[sub] = p
    return paths


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_receipt(receipt_path: Path, payload: dict[str, Any]) -> Path:
    enriched = {
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        **payload,
    }
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(
        json.dumps(enriched, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8"
    )
    return receipt_path
