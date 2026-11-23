"""Resumable per-stage checkpointing, multi-z-band unit selection, and NVRTC compat for Step 3 hunts.

Pure-Python / stdlib module (zero PyTorch dependency) used by ``scripts/colab_hunt_scroll.py`` so
all resume logic, multi-z-band parsing, HerculeX cell-plane unit selection, and NVRTC symlink
fallback are thoroughly unit-tested on CPU.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Sequence
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from . import tifxyz

_ROWS_NAME_RE = re.compile(r"^rows-(\d+)-(\d+)$")
_UNIT_EXPORT_STATE_VERSION = 1
_STAGE_STATE_VERSION = 1


def atomic_write_json(path: Path, payload: dict[str, Any]) -> Path:
    """Atomically write canonical UTF-8 JSON to ``path`` so mid-write crashes never corrupt state."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as fh:
        tmp = Path(fh.name)
        fh.write(raw)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return path


def compute_stage_fingerprint(config: dict[str, Any]) -> str:
    """Deterministic SHA-256 fingerprint of a stage's parameter configuration."""
    raw = json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


# ------------------------------------------------------------------------------------------
# Multi-Z-band parsing & HerculeX cell-plane unit selection (#6 & #7 fixes)
# ------------------------------------------------------------------------------------------


def parse_z_centers(z_center: int | None, z_centers: str | None) -> list[int | None]:
    """Parse ``--z-center`` or comma-separated ``--z-centers`` into a deduplicated ordered list.

    If neither is given, returns ``[None]`` (select middle HerculeX unit). Rejects supplying both
    flags simultaneously, negative Z values, or non-integer tokens.
    """
    if z_center is not None and z_centers is not None:
        raise ValueError("Pass either --z-center or --z-centers, not both")
    if z_center is not None:
        val = int(z_center)
        if val < 0:
            raise ValueError(f"--z-center must be non-negative, got {val}")
        return [val]
    if z_centers is None:
        return [None]
    tokens = [t.strip() for t in str(z_centers).split(",") if t.strip()]
    if not tokens:
        raise ValueError("--z-centers must list at least one non-negative integer")
    out: list[int | None] = []
    seen: set[int] = set()
    for tok in tokens:
        try:
            val = int(tok)
        except ValueError as exc:
            raise ValueError(f"Invalid integer {tok!r} in --z-centers={z_centers!r}") from exc
        if val < 0:
            raise ValueError(f"--z-centers values must be non-negative, got {val}")
        if val not in seen:
            seen.add(val)
            out.append(val)
    return out


def herculex_unit_native_z_bounds(
    unit_info: dict[str, Any],
    *,
    cell_size: int = 8,
    chunk_voxels: int = 128,
) -> tuple[float, float]:
    """Exact native level-0 Z bounds ``(z0, z1)`` of a HerculeX unit.

    In ``adambetka2/HerculeX``, ``planes`` are **cell planes** at ``level``, where 1 cell equals
    ``cell_size`` (8) voxels at ``level``, i.e. ``cell_size * (2 ** level)`` native level-0 voxels
    (16 native Z voxels at level 1; e.g., ``rows-0011-0023`` has ``planes=[184, 360]`` ->
    native Z ``[2944, 5760]``). Falls back to ``rows`` (each brick row = ``chunk_voxels * 2**level``
    native voxels) or parsing ``rows-XXXX-YYYY`` from ``name`` if ``planes`` is absent.
    """
    level = int(unit_info.get("level", 1))
    scale = 2**level
    planes = unit_info.get("planes") or unit_info.get("cell_planes")
    if planes is not None and len(planes) == 2:
        vox_per_cell = float(cell_size * scale)
        return float(planes[0]) * vox_per_cell, float(planes[1]) * vox_per_cell
    rows = unit_info.get("rows")
    if rows is not None and len(rows) == 2:
        vox_per_row = float(chunk_voxels * scale)
        return float(rows[0]) * vox_per_row, float(rows[1]) * vox_per_row
    name = str(unit_info.get("name", ""))
    match = _ROWS_NAME_RE.match(name)
    if match:
        r0, r1 = int(match.group(1)), int(match.group(2))
        vox_per_row = float(chunk_voxels * scale)
        return float(r0) * vox_per_row, float(r1) * vox_per_row
    raise ValueError(f"Cannot infer native Z bounds for HerculeX unit: {unit_info!r}")


def select_herculex_unit(
    units: Sequence[dict[str, Any]],
    z_target: int | None,
    *,
    cell_size: int = 8,
) -> dict[str, Any]:
    """Select the HerculeX unit whose native Z center is closest to ``z_target`` (or middle unit).

    Evaluates BOTH already-detected units and pending jobs uniformly so passing a new ``--z-center``
    in a shared ``--herculex-data`` directory never silently reuses an unrelated ``existing[0]`` unit.
    """
    if not units:
        raise ValueError("No HerculeX units available to select from")
    enriched: list[tuple[float, str, dict[str, Any]]] = []
    for u in units:
        z0, z1 = herculex_unit_native_z_bounds(u, cell_size=cell_size)
        mid = 0.5 * (z0 + z1)
        enriched.append((mid, str(u["name"]), dict(u, native_z_bounds=[z0, z1], native_z_center=mid)))
    enriched.sort(key=lambda item: (item[0], item[1]))
    if z_target is None:
        return enriched[len(enriched) // 2][2]
    target_f = float(z_target)
    best = min(enriched, key=lambda item: (abs(item[0] - target_f), item[1]))
    return best[2]


# ------------------------------------------------------------------------------------------
# Per-Stage Atomic Checkpoint Store (Unit Export / Stage A / Stage B Resume)
# ------------------------------------------------------------------------------------------


class StageCheckpointStore:
    """Manages atomic per-stage checkpoints for one HerculeX unit inside a hunt run directory."""

    def __init__(
        self,
        unit_dir: Path,
        *,
        stage_a_fingerprint: str,
        stage_b_fingerprint: str,
    ) -> None:
        self.unit_dir = Path(unit_dir)
        self.stage_a_fingerprint = str(stage_a_fingerprint)
        self.stage_b_fingerprint = str(stage_b_fingerprint)
        self.unit_export_marker = self.unit_dir / "fit" / "unit_export_done.json"
        self.inventory_path = self.unit_dir / "meshes" / "inventory.json"
        self.stage_a_dir = self.unit_dir / "state" / "stage_a"
        self.stage_b_dir = self.unit_dir / "state" / "stage_b"
        self.stage_b_strips_dir = self.stage_b_dir / "strips"

    def save_unit_export(
        self,
        *,
        sample_id: str,
        volume_id: str,
        unit_name: str,
        z_target: int | None,
        exported: list[dict[str, Any]],
    ) -> Path:
        atomic_write_json(self.inventory_path, {"unit": unit_name, "pieces": exported})
        return atomic_write_json(
            self.unit_export_marker,
            {
                "version": _UNIT_EXPORT_STATE_VERSION,
                "sample_id": sample_id,
                "volume_id": volume_id,
                "unit": unit_name,
                "z_target": z_target,
                "exported_count": len(exported),
                "pieces": exported,
            },
        )

    def load_unit_export_if_valid(
        self,
        *,
        sample_id: str,
        volume_id: str,
        expected_unit: str | None = None,
    ) -> tuple[str, list[dict[str, Any]]] | None:
        """Return ``(unit_name, exported)`` if unit export finished and every mesh verifies SHA-256."""
        if not self.unit_export_marker.is_file():
            return None
        try:
            data = json.loads(self.unit_export_marker.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if (
            data.get("version") != _UNIT_EXPORT_STATE_VERSION
            or data.get("sample_id") != sample_id
            or data.get("volume_id") != volume_id
        ):
            return None
        unit_name = str(data.get("unit") or "")
        if not unit_name or (expected_unit is not None and unit_name != expected_unit):
            return None
        pieces = data.get("pieces")
        if not isinstance(pieces, list):
            return None
        for entry in pieces:
            folder = Path(entry.get("folder", ""))
            expected_sha = entry.get("content_sha256")
            if not folder.is_dir() or not expected_sha:
                return None
            try:
                loaded = tifxyz.load_verified(folder, tifxyz.folder_sha256(folder))
            except (OSError, tifxyz.TifxyzError, ValueError):
                return None
            if loaded.content_sha256 != expected_sha:
                return None
        return unit_name, pieces

    def _stage_a_path(self, piece_name: str) -> Path:
        return self.stage_a_dir / f"{piece_name}.json"

    def save_stage_a(self, piece_name: str, mesh_sha256: str, record: dict[str, Any]) -> Path:
        return atomic_write_json(
            self._stage_a_path(piece_name),
            {
                "version": _STAGE_STATE_VERSION,
                "fingerprint": self.stage_a_fingerprint,
                "piece": piece_name,
                "mesh_sha256": mesh_sha256,
                "record": record,
            },
        )

    def load_stage_a(self, piece_name: str, mesh_sha256: str) -> dict[str, Any] | None:
        path = self._stage_a_path(piece_name)
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if (
            data.get("version") != _STAGE_STATE_VERSION
            or data.get("fingerprint") != self.stage_a_fingerprint
            or data.get("piece") != piece_name
            or data.get("mesh_sha256") != mesh_sha256
        ):
            return None
        rec = data.get("record")
        return rec if isinstance(rec, dict) else None

    def _stage_b_path(self, piece_name: str) -> Path:
        return self.stage_b_dir / f"{piece_name}.json"

    def strip_cache_path(self, candidate_id: str) -> Path:
        self.stage_b_strips_dir.mkdir(parents=True, exist_ok=True)
        return self.stage_b_strips_dir / f"{candidate_id}.png"

    def save_stage_b(
        self, piece_name: str, mesh_sha256: str, candidates: list[dict[str, Any]]
    ) -> Path:
        return atomic_write_json(
            self._stage_b_path(piece_name),
            {
                "version": _STAGE_STATE_VERSION,
                "fingerprint": self.stage_b_fingerprint,
                "piece": piece_name,
                "mesh_sha256": mesh_sha256,
                "candidates": candidates,
            },
        )

    def load_stage_b(self, piece_name: str, mesh_sha256: str) -> list[dict[str, Any]] | None:
        path = self._stage_b_path(piece_name)
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if (
            data.get("version") != _STAGE_STATE_VERSION
            or data.get("fingerprint") != self.stage_b_fingerprint
            or data.get("piece") != piece_name
            or data.get("mesh_sha256") != mesh_sha256
        ):
            return None
        cands = data.get("candidates")
        if not isinstance(cands, list):
            return None
        # Verify every cached candidate strip PNG still exists on disk.
        for c in cands:
            cached = c.get("cached_strip_path")
            if cached and not Path(cached).is_file():
                return None
        return cands


# ------------------------------------------------------------------------------------------
# Colab L4 Driver 580 / CUDA 13.0 vs HerculeX locked NVRTC 13.2 PTX compatibility (#12/#15)
# ------------------------------------------------------------------------------------------


def find_system_nvrtc(
    search_dirs: Sequence[Path] = (
        Path("/usr/local/cuda-13.0/targets/x86_64-linux/lib"),
        Path("/usr/local/cuda/targets/x86_64-linux/lib"),
        Path("/usr/local/cuda/lib64"),
        Path("/usr/local/cuda-13.0/lib64"),
        Path("/usr/local/cuda-12.8/lib64"),
        Path("/usr/local/cuda-12/lib64"),
        Path("/usr/lib/x86_64-linux-gnu"),
    ),
) -> tuple[Path, Path] | None:
    """Locate a matched system ``(libnvrtc.so.*, libnvrtc-builtins.so.*)`` pair."""
    for directory in search_dirs:
        d = Path(directory)
        if not d.is_dir():
            continue
        nvrtcs = sorted(
            p for p in d.glob("libnvrtc.so.*") if p.is_file() and not p.name.endswith(".bak")
        )
        builtins = sorted(
            p
            for p in d.glob("libnvrtc-builtins.so.*")
            if p.is_file() and not p.name.endswith(".bak")
        )
        if nvrtcs and builtins:
            return nvrtcs[-1].resolve(), builtins[-1].resolve()
    return None


def _nvrtc_sonames(target_name: str) -> list[str]:
    """Return canonical symlink names (full filename + soname) for an NVRTC shared library."""
    names = [target_name]
    m_builtins = re.match(r"^(libnvrtc-builtins\.so\.\d+\.\d+)", target_name)
    if m_builtins and m_builtins.group(1) not in names:
        names.append(m_builtins.group(1))
    m_nvrtc = re.match(r"^(libnvrtc\.so\.\d+)", target_name)
    if m_nvrtc and m_nvrtc.group(1) not in names:
        names.append(m_nvrtc.group(1))
    return names


def align_herculex_nvrtc_to_system(
    herculex_root: Path,
    *,
    system_search_dirs: Sequence[Path] | None = None,
) -> dict[str, Any]:
    """Symlink HerculeX's venv wheel ``libnvrtc``/``builtins`` to the host CUDA driver's libraries.

    On Colab L4 runtimes (Driver 580 / CUDA 13.0), HerculeX's locked ``nvidia-cuda-nvrtc 13.2`` /
    ``nvidia-cu13`` wheels emit PTX newer than Driver 580 accepts
    (``CUDA_ERROR_UNSUPPORTED_PTX_VERSION`` / ``the CUDA driver refused the compiled kernel``).
    Only modifies files inside ``<herculex_root>/runtime/python/**/nvidia/{cu13,cuda_nvrtc}/lib/``,
    backing up original wheel files as ``*.wheel.bak`` before symlinking to matching system CUDA
    libs and creating required soname symlinks (e.g. ``libnvrtc-builtins.so.13.0``).
    """
    hx_root = Path(herculex_root)
    venv_root = hx_root / "runtime" / "python"
    if not venv_root.is_dir():
        return {"applied": False, "reason": f"HerculeX venv not found at {venv_root}"}
    lib_dir_set: dict[Path, None] = {}
    for rel_pattern in ("nvidia/cu13/lib", "nvidia/cuda_nvrtc/lib"):
        for candidate in sorted(venv_root.rglob(rel_pattern)):
            if candidate.is_dir():
                lib_dir_set[candidate.resolve()] = None
    lib_dirs = list(lib_dir_set)
    if not lib_dirs:
        return {
            "applied": False,
            "reason": "No nvidia/cu13/lib or nvidia/cuda_nvrtc/lib directory inside HerculeX venv",
        }
    sys_pair = (
        find_system_nvrtc(system_search_dirs)
        if system_search_dirs is not None
        else find_system_nvrtc()
    )
    if sys_pair is None:
        return {"applied": False, "reason": "No matching system libnvrtc + libnvrtc-builtins found"}
    sys_nvrtc, sys_builtins = sys_pair
    linked: list[dict[str, str]] = []
    for lib_dir in lib_dirs:
        for pattern, target in (
            ("libnvrtc.so.*", sys_nvrtc),
            ("libnvrtc-builtins.so.*", sys_builtins),
        ):
            existing = [
                p
                for p in sorted(lib_dir.glob(pattern))
                if not p.name.endswith(".wheel.bak")
            ]
            # Replace every existing wheel library/symlink and ensure the system soname(s) exist
            desired_paths: dict[Path, None] = {p: None for p in existing}
            for sname in _nvrtc_sonames(target.name):
                desired_paths[lib_dir / sname] = None
            for item in desired_paths:
                if item.is_symlink() and item.resolve() == target:
                    continue
                backup = item.with_name(item.name + ".wheel.bak")
                if item.exists() or item.is_symlink():
                    if not backup.exists() and not item.is_symlink():
                        item.rename(backup)
                    else:
                        item.unlink()
                item.symlink_to(target)
                linked.append({"link": str(item), "target": str(target)})
    return {
        "applied": bool(linked),
        "system_nvrtc": str(sys_nvrtc),
        "system_builtins": str(sys_builtins),
        "lib_dirs": [str(d) for d in lib_dirs],
        "links": linked,
    }
