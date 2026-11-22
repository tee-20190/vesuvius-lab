"""Running pinned HerculeX in isolation, from the outside (standard library only).

HerculeX is not an installable package: it is run from its checkout by its own locked
interpreter (``uv sync --locked`` into ``runtime/python``, Python 3.11). This module starts that
interpreter on :mod:`herculex_driver` with the checkout as working directory and an environment
built for the purpose, then checks what the driver reports. Nothing here imports HerculeX and no
``sys.path`` is modified.

What it guarantees before a fit is trusted:

* the checkout is exactly the pinned commit with a clean tree and the pinned ``uv.lock``;
* the child sees no ``HERCULEX_*`` variable except the ones the sealed config lists, so
  ``storage/data_roots.py`` cannot be redirected by ``HERCULEX_LIBRARY``, ``HERCULEX_OUTPUTS``,
  ``HERCULEX_CHUNKS``, ``HERCULEX_BRICKS`` or the two legacy names it also honours;
* the data root is fresh, or is this run's own root being resumed;
* every report says the same commit, the same roots and the same ``sample:volume``.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import threading
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from . import herculex_driver

ROOT_MARKER = "stage1_root.json"
DROPPED_PREFIXES = ("HERCULEX_", "PYTHON")
REDIRECTING_VARIABLES = (
    "HERCULEX_LIBRARY",
    "HERCULEX_OUTPUTS",
    "HERCULEX_CHUNKS",
    "HERCULEX_BRICKS",
    "HERCULEX_DISC_PCIE",
    "HERCULEX_DISC_PCLE3",
)


class GuardError(RuntimeError):
    """A HerculeX isolation or provenance check failed."""


def lf_sha256(path: Path) -> str:
    """SHA-256 of a text file with CRLF folded to LF, so Windows and Linux checkouts agree."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _git(root: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-c", "safe.directory=*", "-C", str(root), *args],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if done.returncode != 0:
        raise GuardError(f"git {' '.join(args)} failed in {root}: {done.stderr.strip()}")
    return done.stdout.strip()


def verify_checkout(herculex_root: Path, pinned: dict[str, Any], *, require_clean: bool = True) -> dict[str, Any]:
    """The checkout must be the pinned commit, unmodified, with the pinned lock file."""
    root = Path(herculex_root)
    if not (root / "storage" / "data_roots.py").is_file():
        raise GuardError(f"{root} is not a HerculeX checkout")
    head = _git(root, "rev-parse", "HEAD")
    if head != pinned["commit"]:
        raise GuardError(f"HerculeX HEAD is {head}, the pinned commit is {pinned['commit']}")
    status = _git(root, "status", "--porcelain")
    if status and require_clean:
        raise GuardError(f"the HerculeX checkout has local changes:\n{status}")
    lock = lf_sha256(root / "uv.lock")
    if lock != pinned["uv_lock_sha256"]:
        raise GuardError(f"HerculeX uv.lock is {lock}, the pinned lock is {pinned['uv_lock_sha256']}")
    return {"root": str(root.resolve()), "head": head, "clean": not status, "uv_lock_sha256": lock}


def interpreter_of(herculex_root: Path) -> Path:
    """HerculeX's own locked interpreter, where ``./run.sh setup`` puts it."""
    python = Path(herculex_root) / "runtime" / "python" / "bin" / "python"
    if not python.is_file():
        raise GuardError(
            f"{python} is missing. In the checkout run: "
            "UV_PROJECT_ENVIRONMENT=runtime/python uv sync --locked --extra cuda"
        )
    return python


def isolated_environment(
    base: Mapping[str, str], data_root: Path, declared: Mapping[str, str], herculex_root: Path
) -> tuple[dict[str, str], dict[str, str]]:
    """The child's environment and the variables that were dropped to build it.

    Everything inherited is kept except every ``HERCULEX_*`` and ``PYTHON*`` variable. Then
    ``HERCULEX_DATA`` and the config's declared variables are set, and nothing else of
    HerculeX's. ``declared`` may not set a variable that moves a data folder.
    """
    moved = sorted(set(declared) & {"HERCULEX_DATA", *REDIRECTING_VARIABLES})
    if moved:
        raise GuardError(f"the config may not set {moved}: only HERCULEX_DATA places the data, and the runner sets it")
    foreign = sorted(name for name in declared if not name.startswith("HERCULEX_"))
    if foreign:
        raise GuardError(f"only HERCULEX_* variables may be declared for the child, got {foreign}")
    dropped = {name: value for name, value in base.items() if name.startswith(DROPPED_PREFIXES)}
    env = {name: value for name, value in base.items() if name not in dropped}
    env.update({name: str(value) for name, value in declared.items()})
    env["HERCULEX_DATA"] = str(Path(data_root))
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["TMPDIR"] = str(Path(herculex_root) / "runtime" / "scratch")
    return env, dict(sorted(dropped.items()))


def prepare_data_root(data_root: Path, binding: dict[str, Any]) -> dict[str, Any]:
    """Create a fresh root, or accept this run's own root for a resume. Never a used one."""
    root = Path(data_root)
    marker = root / ROOT_MARKER
    if root.exists() and any(root.iterdir()):
        if not marker.is_file():
            raise GuardError(
                f"{root} is not empty and carries no {ROOT_MARKER}: HerculeX must fit in a fresh "
                "single-volume root, not one another scan or run has written to"
            )
        recorded = json.loads(marker.read_text(encoding="utf-8"))
        if recorded.get("binding") != binding:
            raise GuardError(
                f"{root} belongs to a different run: {recorded.get('binding')} != {binding}"
            )
        return {**recorded, "resumed": True}
    root.mkdir(parents=True, exist_ok=True)
    recorded = {"binding": binding, "created_utc": datetime.now(UTC).isoformat()}
    marker.write_text(json.dumps(recorded, indent=1, sort_keys=True), encoding="utf-8")
    return {**recorded, "resumed": False}


def _tee(stream, log) -> None:
    """Copy the child's output to the log and the console. It must never stop reading: a pipe
    nobody drains blocks the child, and the wait on it would then never return."""
    for line in stream:
        try:
            log.write(line)
            log.flush()
            print(f"[herculex] {line}", end="", flush=True)
        except Exception:  # noqa: BLE001, S110 - e.g. a console that cannot show a character
            pass


def run_driver(
    command: str,
    request: dict[str, Any],
    *,
    herculex_root: Path,
    python: Path,
    env: Mapping[str, str],
    work_dir: Path,
    timeout: float | None = None,
) -> dict[str, Any]:
    """Run one driver command inside HerculeX's interpreter and return its report.

    The driver's source is passed on stdin and the checkout is the working directory, which
    is how ``./run.sh MODULE`` makes HerculeX's modules importable.
    """
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    Path(env["TMPDIR"]).mkdir(parents=True, exist_ok=True)
    request_path = work_dir / f"{command}.request.json"
    report_path = work_dir / f"{command}.json"
    report_path.unlink(missing_ok=True)
    request_path.write_text(
        json.dumps({**request, "command": command, "report_path": str(report_path)}, indent=1, sort_keys=True),
        encoding="utf-8",
    )
    with (
        Path(herculex_driver.__file__).open("rb") as source,
        open(work_dir / f"{command}.log", "w", encoding="utf-8") as log,
    ):
        child = subprocess.Popen(
            [str(python), "-", str(request_path)],
            stdin=source,
            cwd=str(herculex_root),
            env=dict(env),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        reader = threading.Thread(target=_tee, args=(child.stdout, log), daemon=True)
        reader.start()
        try:
            code = child.wait(timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            child.kill()
            raise GuardError(f"HerculeX {command} did not finish within {timeout} s") from exc
        finally:
            reader.join(timeout=30)
    if not report_path.is_file():
        raise GuardError(f"HerculeX {command} exited with {code} and wrote no report (see {work_dir / (command + '.log')})")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if code != 0 or report.get("ok") is not True:
        raise GuardError(f"HerculeX {command} failed: {report.get('error')}\n{report.get('traceback', '')}")
    report["driver_sha256"] = lf_sha256(Path(herculex_driver.__file__))
    return report


# ------------------------------------------------------------------------------------------
# Checks on what the driver reported
# ------------------------------------------------------------------------------------------


def _inside(path: str, root: Path) -> bool:
    resolved = Path(path).resolve()
    return resolved == root or root in resolved.parents


def check_report(
    report: dict[str, Any],
    *,
    pinned: dict[str, Any],
    herculex_root: Path,
    python: Path,
) -> None:
    """Every report must come from the pinned checkout's own interpreter."""
    if report.get("herculex_head") != pinned["commit"]:
        raise GuardError(f"driver ran in HerculeX {report.get('herculex_head')}, not {pinned['commit']}")
    if Path(report.get("cwd", "")).resolve() != Path(herculex_root).resolve():
        raise GuardError(f"driver ran in {report.get('cwd')}, not the pinned checkout {herculex_root}")
    if Path(report.get("executable", "")).resolve() != Path(python).resolve():
        raise GuardError(f"driver ran under {report.get('executable')}, not {python}")


def check_preflight(report: dict[str, Any], *, data_root: Path, declared: Mapping[str, str]) -> None:
    """Roots inside the isolated root, only declared HerculeX variables, NVRTC compiled."""
    root = Path(data_root).resolve()
    outside = {name: path for name, path in report["roots"].items() if not _inside(path, root)}
    if outside:
        raise GuardError(f"HerculeX data folders resolve outside {root}: {outside}")
    expected = {**{name: str(value) for name, value in declared.items()}, "HERCULEX_DATA": str(Path(data_root))}
    if report["herculex_environment"] != expected:
        raise GuardError(
            f"the child saw HERCULEX_* variables {report['herculex_environment']}, expected exactly {expected}"
        )
    nvrtc = report["nvrtc"]
    if not (nvrtc.get("kernel_compiled") is True and nvrtc.get("libnvrtc") and nvrtc.get("libnvrtc_builtins")):
        raise GuardError(f"CUDA NVRTC preflight did not complete: {nvrtc}")
    if report.get("c_kernels_built") != ["fetch_urls", "piece_kernels", "level_kernels"]:
        raise GuardError(f"HerculeX's C kernels were not all built before the fetch: {report.get('c_kernels_built')}")


def check_units(
    report: dict[str, Any],
    *,
    sample: str,
    volume: str,
    unit: str,
    stage: str,
    request: dict[str, Any] | None = None,
) -> None:
    """A stage touched one scan and one unit, bound to the pinned volume.

    ``stage`` is the HerculeX folder the unit lives in: ``"nodes"`` or ``"pieces"``.
    """
    for name, scans in report["scans_present"].items():
        if any(scan != [sample, volume] for scan in scans):
            raise GuardError(f"{name} holds scans other than {sample}:{volume}: {scans}")
    record = report.get("record") or report.get("record_summary") or {}
    if record.get("sample") != sample or record.get("volume") != volume:
        raise GuardError(
            f"unit record is bound to {record.get('sample')}:{record.get('volume')}, not {sample}:{volume}"
        )
    if "units_present" in report and report["units_present"] != [unit]:
        raise GuardError(f"units present {report['units_present']}, expected only {unit}")
    if Path(report.get("unit_folder", "")).parts[-4:] != (sample, volume, stage, unit):
        raise GuardError(f"unit folder {report.get('unit_folder')} is not .../{sample}/{volume}/{stage}/{unit}")
    if stage == "nodes":
        if request is None:
            raise GuardError("a frozen CT request is required to verify the node receipt")
        path = Path(request["data_root"]) / f"stage1_ct_bricks_{unit}.json"
        out = Path(report["unit_folder"])
        if not _inside(str(out), Path(request["data_root"]).resolve()):
            raise GuardError("node payload is outside the bound CT root")
        try:
            metadata = herculex_driver.level_metadata(request)
            receipt, digest = herculex_driver.verify_node_receipt(path, request, metadata, out)
        except herculex_driver.DriverError as exc:
            raise GuardError(str(exc)) from exc
        if (
            report.get("node_receipt") != receipt
            or report.get("node_receipt_sha256") != digest
            or report.get("ct_bricks") != receipt["ct_bricks"]
        ):
            raise GuardError(
                "reported CT identity disagrees with the verified durable node receipt"
            )


def check_floors(preflight: dict[str, Any], *, min_free_gib: float) -> None:
    """HerculeX's free-space floor, on the data disc and on the disc of its scratch folder."""
    for name, key in (("data", "free_gib"), ("scratch", "scratch_free_gib")):
        if preflight[key] < min_free_gib:
            raise GuardError(
                f"{preflight[key]} GiB free on the HerculeX {name} disc, under the {min_free_gib} GiB floor"
            )


def directory_inventory(root: Path) -> dict[str, Any]:
    """Count and total size of everything under a folder (for the receipt, not for identity)."""
    files = [path for path in Path(root).rglob("*") if path.is_file()]
    return {"files": len(files), "bytes": sum(path.stat().st_size for path in files)}


def remove_tree(path: Path) -> None:
    shutil.rmtree(path, ignore_errors=True)


def child_environment_report(env: Mapping[str, str], dropped: Mapping[str, str]) -> dict[str, Any]:
    """What the receipt records about the child's environment: HerculeX's variables in full,
    the names (not values) of everything else that was dropped."""
    return {
        "herculex_variables": {k: v for k, v in sorted(env.items()) if k.startswith("HERCULEX_")},
        "dropped_herculex_variables": {k: v for k, v in dropped.items() if k.startswith("HERCULEX_")},
        "dropped_python_variables": sorted(k for k in dropped if k.startswith("PYTHON")),
        "tmpdir": env.get("TMPDIR"),
        "cuda_visible_devices": env.get("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES")),
    }
