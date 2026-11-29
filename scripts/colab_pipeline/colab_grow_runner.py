"""Colab High-RAM CPU runner: upstream VC3D cc0c530 AppImage grows seeded patches in parallel.

Reads ``/content/growth/protocol.json`` (supporting optional per-seed ``generations`` overrides),
verifies the pinned AppImage SHA-256, exports ``VC_GRID_CACHE_BYTES=8589934592`` (8 GiB cache knee)
and ``OPENBLAS_NUM_THREADS=1``, configures normal-grid streaming from S3, runs all seeds in parallel
(one thread per grower), hashes every output, and packs ``/content/growth/growth_out.tar.gz`` +
``DONE.json`` with its SHA-256.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import time
import traceback
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(os.environ.get("VESUVIUS_GROWTH_ROOT", "/content/growth"))
OUT = ROOT / "out"
DEFAULT_APPIMAGE_URL = (
    "https://github.com/ScrollPrize/villa/releases/download/vc3d-archive-latest-461875983/"
    "VC3D-cc0c530-2026-11-28-linux-x86_64.AppImage"
)
DEFAULT_APPIMAGE_SHA256 = "48e79e0d6d5b340ea029c59c0a81c242f9d7462518b4515eef8c132d8a6e7e12"
DEFAULT_VC_GRID_CACHE_BYTES = "8589934592"
DEFAULT_OPENBLAS_NUM_THREADS = "1"
HOST_LIBS = [
    "libglvnd0", "libglx0", "libegl1", "libopengl0", "libgl1", "libgl1-mesa-dri",
    "libglx-mesa0", "libx11-6", "libx11-xcb1", "libxcb1", "libice6", "libsm6",
    "libfontconfig1", "libfreetype6", "libharfbuzz0b",
]
TIME_LIMIT_S = 3 * 3600

status: dict = {"stage": "start", "t0": time.time(), "events": []}


def appimage_filename_from_url(app_url: str) -> str:
    """Derive a safe local AppImage filename from a pinned download URL."""
    name = Path(urllib.parse.urlparse(app_url).path).name
    return name if name.endswith(".AppImage") else "VC3D-cc0c530-2026-11-28-linux-x86_64.AppImage"


def build_grow_env(
    config_dir: Path | str,
    *,
    base_env: dict[str, str] | None = None,
    protocol_env: dict[str, object] | None = None,
) -> dict[str, str]:
    """Construct VC3D runtime environment with 8 GiB normal-grid cache and single-thread OpenBLAS."""
    env = dict(os.environ if base_env is None else base_env)
    env["VC3D_CONFIG_DIR"] = str(config_dir)
    env["VC_GRID_CACHE_BYTES"] = DEFAULT_VC_GRID_CACHE_BYTES
    env["OPENBLAS_NUM_THREADS"] = DEFAULT_OPENBLAS_NUM_THREADS
    if protocol_env:
        for key, val in protocol_env.items():
            env[str(key)] = str(val)
    return env


def note(stage: str, **info) -> None:
    status["stage"] = stage
    status["events"].append({"t": round(time.time() - status["t0"], 1), "stage": stage, **info})
    (ROOT / "status.json").write_text(json.dumps(status, indent=1) + "\n", encoding="utf-8")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def run(cmd: list[str], **kw) -> dict:
    done = subprocess.run(cmd, check=False, capture_output=True, text=True, **kw)
    return {"cmd": cmd, "exit": done.returncode, "out": (done.stdout + done.stderr)[-4000:]}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "logs").mkdir(exist_ok=True)
    protocol_path = ROOT / "protocol.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    grower = protocol["grower"]
    app_spec = protocol.get("appimage") or {}
    app_url = app_spec.get("url", DEFAULT_APPIMAGE_URL)
    app_sha = app_spec.get("sha256", DEFAULT_APPIMAGE_SHA256)

    receipt: dict = {
        "study": protocol.get("study"),
        "standing": protocol.get("standing", "Exploratory VC3D surface growth."),
        "protocol_sha256_lf": hashlib.sha256(
            protocol_path.read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
        "host": {
            "platform": platform.platform(),
            "cpus": os.cpu_count(),
            "mem_gb": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1),
            "python": sys.version.split()[0],
        },
    }

    note("fetch-appimage")
    app = ROOT / appimage_filename_from_url(app_url)
    if not app.exists() or sha256(app) != app_sha:
        urllib.request.urlretrieve(app_url, app)
    digest = sha256(app)
    receipt["appimage"] = {"url": app_url, "sha256": digest, "bytes": app.stat().st_size, "file": app.name}
    if digest != app_sha:
        raise SystemExit(f"AppImage digest {digest} differs from pinned {app_sha}")
    app.chmod(0o755)

    note("extract-appimage")
    squash = ROOT / "squashfs-root"
    squash_stamp = squash / ".appimage_sha256"
    if squash.exists() and (not squash_stamp.is_file() or squash_stamp.read_text(encoding="utf-8").strip() != digest):
        shutil.rmtree(squash)
    if not squash.exists():
        receipt["extract"] = run([str(app), "--appimage-extract"], cwd=ROOT)
        if squash.exists():
            squash_stamp.write_text(digest + "\n", encoding="utf-8")
    apprun = squash / "AppRun"

    note("host-libs")
    receipt["apt_update"] = run(["apt-get", "update", "-qq"])
    receipt["apt_install"] = run(
        ["apt-get", "install", "-y", "-qq", "--no-install-recommends", *HOST_LIBS],
        env=dict(os.environ, DEBIAN_FRONTEND="noninteractive"),
    )
    receipt["tool_help"] = run([str(apprun), "vc_grow_seg_from_seed", "--help"])
    if receipt["tool_help"]["exit"] != 0:
        raise SystemExit("vc_grow_seg_from_seed --help failed: " + receipt["tool_help"]["out"][-1500:])

    note("configure")
    config, cache_root = ROOT / "config", ROOT / "rc"
    config.mkdir(exist_ok=True)
    cache_json = {"version": 1, "root": str(cache_root)}
    (config / "cache.json").write_text(json.dumps(cache_json, indent=2) + "\n", encoding="utf-8")

    grids_by_scroll: dict[str, Path] = {}
    for scroll, spec in protocol["scrolls"].items():
        grids_url = spec["normal_grids"]
        grids_dir = cache_root / "s3" / grids_url.removeprefix("s3://")
        grids_dir.mkdir(parents=True, exist_ok=True)
        (grids_dir / "normal-grids-remote.json").write_text(
            json.dumps({"url": grids_url}) + "\n", encoding="utf-8"
        )
        grids_by_scroll[scroll] = grids_dir

    per_seed_gens = (protocol["seeds"].get("generations") or {})
    per_seed_params = (protocol["seeds"].get("params") or {})
    params_by_group: dict[str, Path] = {}
    params_by_key: dict[tuple[str, int], Path] = {}
    receipt["params"] = {}
    for group in protocol["seeds"]["xyz"]:
        scroll = protocol["seeds"]["scroll"][group]
        gens = int(per_seed_gens.get(group, grower["params"]["generations"]))
        extra_seed_params = per_seed_params.get(group)
        if extra_seed_params:
            params = dict(grower["params"], normal_grid_path=str(grids_by_scroll[scroll]))
            params["generations"] = gens
            if "voxelsize" in protocol["scrolls"][scroll]:
                params["voxelsize"] = float(protocol["scrolls"][scroll]["voxelsize"])
            params.update(extra_seed_params)
            p_path = OUT / f"params_{group}.json"
            p_path.write_text(json.dumps(params, indent=2) + "\n", encoding="utf-8")
            params_by_group[group] = p_path
            receipt["params"][group] = {"params": params, "sha256": sha256(p_path)}
        else:
            key = (scroll, gens)
            if key not in params_by_key:
                params = dict(grower["params"], normal_grid_path=str(grids_by_scroll[scroll]))
                params["generations"] = gens
                if "voxelsize" in protocol["scrolls"][scroll]:
                    params["voxelsize"] = float(protocol["scrolls"][scroll]["voxelsize"])
                p_path = OUT / f"params_{scroll}_g{gens}.json"
                p_path.write_text(json.dumps(params, indent=2) + "\n", encoding="utf-8")
                params_by_key[key] = p_path
                receipt["params"][f"{scroll}_g{gens}"] = {"params": params, "sha256": sha256(p_path)}
            params_by_group[group] = params_by_key[key]

    env = build_grow_env(config, protocol_env=grower.get("env"))
    receipt["cache_json"] = cache_json
    receipt["runtime_env"] = {
        "VC3D_CONFIG_DIR": env["VC3D_CONFIG_DIR"],
        "VC_GRID_CACHE_BYTES": env["VC_GRID_CACHE_BYTES"],
        "OPENBLAS_NUM_THREADS": env["OPENBLAS_NUM_THREADS"],
    }

    max_parallel = int(grower.get("max_parallel") or max(1, min(8, os.cpu_count() or 8)))
    receipt["max_parallel"] = max_parallel
    note("grow", total_seeds=len(protocol["seeds"]["xyz"]), max_parallel=max_parallel)

    pending = list(protocol["seeds"]["xyz"].items())
    procs: dict[str, dict] = {}
    runs: dict[str, dict] = {}

    def _launch_next() -> None:
        while pending and len(procs) < max_parallel:
            group, (x, y, z) = pending.pop(0)
            target = OUT / "patches" / group
            target.mkdir(parents=True, exist_ok=True)
            scroll = protocol["seeds"]["scroll"][group]
            cmd = [
                str(apprun), "vc_grow_seg_from_seed",
                "-v", protocol["scrolls"][scroll]["volume"],
                "-t", str(target),
                "-p", str(params_by_group[group]),
                "-s", repr(x), repr(y), repr(z),
                "--rng-seed", str(grower["rng_seed"]),
                "--segment-name", f"{scroll.lower()}-grown-{group}",
            ]
            log = (OUT / "logs" / f"{group}.log").open("w", encoding="utf-8")
            procs[group] = {
                "proc": subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT),
                "start": time.time(),
                "cmd": cmd,
                "log": log,
            }

    _launch_next()
    while procs:
        for group in list(procs):
            item = procs[group]
            code = item["proc"].poll()
            if code is None and time.time() - item["start"] > TIME_LIMIT_S:
                item["proc"].kill()
                code = item["proc"].wait()
                runs[group] = {"killed_after_s": TIME_LIMIT_S}
            if code is not None:
                item["log"].close()
                runs.setdefault(group, {}).update(
                    {
                        "exit_code": code,
                        "wall_s": round(time.time() - item["start"], 1),
                        "command": item["cmd"],
                    }
                )
                del procs[group]
                note("grow", finished=group, exit_code=code, wall_s=runs[group]["wall_s"], remaining=len(pending) + len(procs))
                _launch_next()
        if procs:
            time.sleep(5)

    note("hash")
    for group, info in runs.items():
        target = OUT / "patches" / group
        meta_path = target / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        info["files"] = {
            str(p.relative_to(OUT)): sha256(p) for p in sorted(target.rglob("*")) if p.is_file()
        }
        info["log_sha256"] = sha256(OUT / "logs" / f"{group}.log")
        info.update(
            {k: meta.get(k) for k in ("area_cm2", "max_gen", "elapsed_time_s", "uuid", "vc_gsfs_mode")}
        )
    receipt["runs"] = runs
    (OUT / "grow_receipt.json").write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8")

    note("pack")
    tarball = ROOT / "growth_out.tar.gz"
    with tarfile.open(tarball, "w:gz") as tar:
        tar.add(OUT, arcname="colab_out")
    done = {
        "tarball": str(tarball),
        "sha256": sha256(tarball),
        "bytes": tarball.stat().st_size,
        "runs": {
            g: {k: r.get(k) for k in ("exit_code", "wall_s", "area_cm2", "max_gen")}
            for g, r in runs.items()
        },
    }
    (ROOT / "DONE.json").write_text(json.dumps(done, indent=1) + "\n", encoding="utf-8")
    note("done", **done)


if __name__ == "__main__":
    try:
        main()
    except BaseException as error:
        status["error"] = repr(error)
        status["traceback"] = traceback.format_exc()[-6000:]
        note("failed")
        raise
