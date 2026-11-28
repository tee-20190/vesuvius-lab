"""Repo-tracked Colab CLI driver replacing fragile temp-folder bash scripts.

Drives ``colab`` inside WSL Ubuntu-22.04 with zero hardcoded temp paths and enforces strict
SHA-256 verification of downloaded tarballs before extracting or stopping any Colab runtime.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_DISTRO = "Ubuntu-22.04"
DEFAULT_COLAB_BIN = "/home/tee-/.local/bin/colab"


def win_to_wsl(path: Path) -> str:
    resolved = path.resolve()
    drive = resolved.drive.rstrip(":").lower()
    rest = resolved.as_posix().split(":", 1)[1]
    return f"/mnt/{drive}{rest}"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


DEFAULT_POLL_TIMEOUT_S = 90.0
DEFAULT_TRANSFER_TIMEOUT_S = 300.0


def run_colab(
    args_list: list[str],
    *,
    distro: str = DEFAULT_DISTRO,
    colab_bin: str = DEFAULT_COLAB_BIN,
    timeout: float | None = DEFAULT_POLL_TIMEOUT_S,
) -> str:
    cmd = ["wsl.exe", "-d", distro, "--", colab_bin, *args_list]
    try:
        done = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        print(f"ERROR: colab command timed out after {timeout}s: {' '.join(args_list)}", file=sys.stderr)
        if exc.stdout:
            print(exc.stdout, end="")
        if exc.stderr:
            print(exc.stderr, end="", file=sys.stderr)
        raise SystemExit(124) from exc
    if done.stdout:
        print(done.stdout, end="")
    if done.stderr:
        print(done.stderr, end="", file=sys.stderr)
    if done.returncode != 0:
        raise SystemExit(done.returncode)
    return done.stdout + "\n" + done.stderr


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--distro", default=DEFAULT_DISTRO)
    parser.add_argument("--colab-bin", default=DEFAULT_COLAB_BIN)
    parser.add_argument("--timeout", type=float, default=None, help="Per-command timeout in seconds (overrides defaults).")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("sessions", help="List active Colab sessions.")

    p_gl = sub.add_parser("grow-launch", help="Upload protocol + VC3D runner and launch growth detached.")
    p_gl.add_argument("protocol", type=Path)
    p_gl.add_argument("--session", required=True, help="Active Colab session ID (start a High-RAM CPU runtime first).")

    p_gp = sub.add_parser("grow-poll", help="Poll running VC3D growth job.")
    p_gp.add_argument("--session", required=True)

    p_gf = sub.add_parser("grow-fetch", help="Download growth_out.tar.gz + DONE.json and verify SHA-256.")
    p_gf.add_argument("--session", required=True)
    p_gf.add_argument("--out-dir", type=Path, required=True)
    p_gf.add_argument("--stop", action="store_true", help="Stop session ONLY after SHA-256 verifies.")

    p_pl = sub.add_parser("pipe-launch", help="Upload jobp.tar.gz and launch GPU pipeline detached.")
    p_pl.add_argument("tarball", type=Path)
    p_pl.add_argument("--session", required=True)

    p_pp = sub.add_parser("pipe-poll", help="Poll running GPU pipeline job.")
    p_pp.add_argument("--session", required=True)

    p_pf = sub.add_parser("pipe-fetch", help="Pack, download, verify SHA-256, and extract GPU pipeline outputs.")
    p_pf.add_argument("--session", required=True)
    p_pf.add_argument("--out-dir", type=Path, required=True)
    p_pf.add_argument("--reset", action="store_true", help="Reset /content/jobp on VM after SHA-256 verifies.")
    p_pf.add_argument("--stop", action="store_true", help="Stop session ONLY after SHA-256 verifies.")

    args = parser.parse_args(argv)
    poll_timeout = args.timeout if args.timeout is not None else DEFAULT_POLL_TIMEOUT_S
    xfer_timeout = args.timeout if args.timeout is not None else DEFAULT_TRANSFER_TIMEOUT_S
    kw = {"distro": args.distro, "colab_bin": args.colab_bin, "timeout": poll_timeout}
    xkw = {"distro": args.distro, "colab_bin": args.colab_bin, "timeout": xfer_timeout}

    if args.cmd == "sessions":
        run_colab(["sessions"], **kw)
        return 0

    if args.cmd == "grow-launch":
        run_colab(["upload", "-s", args.session, win_to_wsl(HERE / "colab_grow_runner.py"), "/content/colab_grow_runner.py"], **xkw)
        run_colab(["upload", "-s", args.session, win_to_wsl(args.protocol), "/content/protocol.json"], **xkw)
        run_colab(["exec", "-s", args.session, "-f", win_to_wsl(HERE / "colab_grow_launch.py")], **xkw)
        return 0

    if args.cmd == "grow-poll":
        run_colab(["exec", "-s", args.session, "-f", win_to_wsl(HERE / "colab_grow_status.py")], **kw)
        return 0

    if args.cmd == "grow-fetch":
        out = args.out_dir.resolve()
        out.mkdir(parents=True, exist_ok=True)
        done_local = out / "DONE.json"
        tar_local = out / "growth_out.tar.gz"
        run_colab(["download", "-s", args.session, "/content/growth/DONE.json", win_to_wsl(done_local)], **xkw)
        run_colab(["download", "-s", args.session, "/content/growth/growth_out.tar.gz", win_to_wsl(tar_local)], **xkw)
        done = json.loads(done_local.read_text(encoding="utf-8"))
        actual = sha256_file(tar_local)
        expected = done["sha256"]
        if actual != expected:
            raise SystemExit(f"SHA-256 MISMATCH (refusing stop/extract): actual={actual} expected={expected}")
        print(f"VERIFIED growth_out.tar.gz SHA-256 {actual}")
        with tarfile.open(tar_local, "r:gz") as tf:
            tf.extractall(out, filter="data")
        if args.stop:
            run_colab(["stop", "-s", args.session], **kw)
        return 0

    if args.cmd == "pipe-launch":
        expected = sha256_file(args.tarball)
        print(f"Uploading {args.tarball} (sha256 {expected})")
        run_colab(["upload", "-s", args.session, win_to_wsl(args.tarball), "/content/jobp.tar.gz"], **xkw)
        out_txt = run_colab(["exec", "-s", args.session, "-f", win_to_wsl(HERE / "vm_launch.py")], **xkw)
        if expected not in out_txt:
            print("WARNING: remote sha256 echo did not match local tarball digest!", file=sys.stderr)
        return 0

    if args.cmd == "pipe-poll":
        run_colab(["exec", "-s", args.session, "-f", win_to_wsl(HERE / "vm_poll.py")], **kw)
        return 0

    if args.cmd == "pipe-fetch":
        out = args.out_dir.resolve()
        out.mkdir(parents=True, exist_ok=True)
        pack_txt = run_colab(["exec", "-s", args.session, "-f", win_to_wsl(HERE / "vm_pack.py")], **xkw)
        m = re.search(r"sha256\s+([0-9a-f]{64})", pack_txt)
        if not m:
            raise SystemExit("Could not parse remote sha256 from vm_pack.py output; refusing download/stop.")
        expected = m.group(1)
        tar_local = out / "jobp_out.tar.gz"
        run_colab(["download", "-s", args.session, "/content/jobp_out.tar.gz", win_to_wsl(tar_local)], **xkw)
        actual = sha256_file(tar_local)
        if actual != expected:
            raise SystemExit(f"SHA-256 MISMATCH (refusing reset/stop): actual={actual} expected={expected}")
        print(f"VERIFIED jobp_out.tar.gz SHA-256 {actual}")
        with tarfile.open(tar_local, "r:gz") as tf:
            tf.extractall(out, filter="data")
        if args.reset:
            run_colab(["exec", "-s", args.session, "-f", win_to_wsl(HERE / "vm_reset.py")], **kw)
        if args.stop:
            run_colab(["stop", "-s", args.session], **kw)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
