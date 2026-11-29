"""Repo-tracked Colab CLI driver replacing fragile temp-folder bash scripts.

Drives ``colab`` inside WSL Ubuntu-22.04 with zero hardcoded temp paths and enforces strict
SHA-256 verification of downloaded tarballs before extracting or stopping any Colab runtime.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent
DEFAULT_DISTRO = "Ubuntu-22.04"
DEFAULT_COLAB_BIN = "/home/tee-/.local/bin/colab"
DEFAULT_POLL_TIMEOUT_S = 90.0
DEFAULT_TRANSFER_TIMEOUT_S = 300.0
DEFAULT_CHUNK_BYTES = 50 * 1024 * 1024
DEFAULT_UPLOAD_RETRIES = 2
DEFAULT_RETRY_BACKOFF_S = 4.0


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


def run_colab(
    args_list: list[str],
    *,
    distro: str = DEFAULT_DISTRO,
    colab_bin: str = DEFAULT_COLAB_BIN,
    timeout: float | None = DEFAULT_POLL_TIMEOUT_S,
    retries: int = 1,
    retry_backoff_s: float = DEFAULT_RETRY_BACKOFF_S,
) -> str:
    if retries < 1:
        raise ValueError(f"retries must be >= 1, got {retries}")
    cmd = ["wsl.exe", "-d", distro, "--", colab_bin, *args_list]
    last_rc = 1
    for attempt in range(1, retries + 1):
        try:
            done = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            print(
                f"ERROR: colab command timed out after {timeout}s (attempt {attempt}/{retries}): {' '.join(args_list)}",
                file=sys.stderr,
            )
            if exc.stdout:
                print(exc.stdout, end="")
            if exc.stderr:
                print(exc.stderr, end="", file=sys.stderr)
            last_rc = 124
            if attempt < retries:
                time.sleep(retry_backoff_s)
                continue
            raise SystemExit(124) from exc
        if done.stdout:
            print(done.stdout, end="")
        if done.stderr:
            print(done.stderr, end="", file=sys.stderr)
        if done.returncode == 0:
            return done.stdout + "\n" + done.stderr
        last_rc = done.returncode
        if attempt < retries:
            print(
                f"WARN: colab command failed rc={done.returncode} (attempt {attempt}/{retries}); retrying...",
                file=sys.stderr,
            )
            time.sleep(retry_backoff_s)
    raise SystemExit(last_rc)


def build_reassemble_script(
    part_remote_paths: list[str],
    remote_dst: str,
    expected_sha256: str,
) -> str:
    """Return remote Python source that streams uploaded chunks into remote_dst and verifies SHA-256."""
    norm_dst = PurePosixPath(remote_dst).as_posix()
    return (
        "import hashlib, pathlib, sys\n"
        f"parts = {part_remote_paths!r}\n"
        f"dst = pathlib.Path({norm_dst!r})\n"
        f"expected = {expected_sha256!r}\n"
        "dst.parent.mkdir(parents=True, exist_ok=True)\n"
        "h = hashlib.sha256()\n"
        "with dst.open('wb') as out:\n"
        "    for raw in parts:\n"
        "        p = pathlib.Path(raw)\n"
        "        with p.open('rb') as src:\n"
        "            for blk in iter(lambda: src.read(1 << 20), b''):\n"
        "                out.write(blk)\n"
        "                h.update(blk)\n"
        "        p.unlink(missing_ok=True)\n"
        "digest = h.hexdigest()\n"
        "if digest != expected:\n"
        "    dst.unlink(missing_ok=True)\n"
        "    print(f'REASSEMBLE_SHA_MISMATCH {dst.as_posix()} actual={digest} expected={expected}', file=sys.stderr)\n"
        "    raise SystemExit(2)\n"
        "print(f'REASSEMBLED_SHA {dst.as_posix()} {digest} True')\n"
    )


def build_remote_sha256_script(remote_path: str, expected_sha256: str) -> str:
    """Return remote Python source that verifies remote_path's SHA-256 matches expected_sha256."""
    norm_dst = PurePosixPath(remote_path).as_posix()
    return (
        "import hashlib, pathlib, sys\n"
        f"dst = pathlib.Path({norm_dst!r})\n"
        f"expected = {expected_sha256!r}\n"
        "h = hashlib.sha256()\n"
        "with dst.open('rb') as fh:\n"
        "    for blk in iter(lambda: fh.read(1 << 20), b''):\n"
        "        h.update(blk)\n"
        "digest = h.hexdigest()\n"
        "if digest != expected:\n"
        "    print(f'REMOTE_SHA_MISMATCH {dst.as_posix()} actual={digest} expected={expected}', file=sys.stderr)\n"
        "    raise SystemExit(2)\n"
        "print(f'VERIFIED_REMOTE_SHA {dst.as_posix()} {digest} True')\n"
    )


def upload_file_verified(
    local_file: Path,
    remote_path: str,
    *,
    session: str,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    staging_dir: Path | None = None,
    retries: int = DEFAULT_UPLOAD_RETRIES,
    retry_backoff_s: float = DEFAULT_RETRY_BACKOFF_S,
    verify_remote: bool = True,
    distro: str = DEFAULT_DISTRO,
    colab_bin: str = DEFAULT_COLAB_BIN,
    timeout: float | None = DEFAULT_TRANSFER_TIMEOUT_S,
) -> str:
    """Upload local_file to remote_path, automatically chunking files > chunk_bytes with remote SHA-256 verification."""
    src = local_file.resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Upload source does not exist: {src}")
    if chunk_bytes <= 0:
        raise ValueError(f"chunk_bytes must be > 0, got {chunk_bytes}")
    norm_remote = PurePosixPath(remote_path).as_posix()

    expected_sha = sha256_file(src)
    file_size = src.stat().st_size
    xkw = {
        "distro": distro,
        "colab_bin": colab_bin,
        "timeout": timeout,
        "retries": retries,
        "retry_backoff_s": retry_backoff_s,
    }
    base_stage = staging_dir.resolve() if staging_dir is not None else src.parent
    work_dir = base_stage / f"._colab_upload_{src.stem}_{expected_sha[:12]}"

    if file_size <= chunk_bytes:
        print(f"Uploading {src.name} ({file_size} B, sha256 {expected_sha}) -> {norm_remote}", flush=True)
        run_colab(["upload", "-s", session, win_to_wsl(src), norm_remote], **xkw)
        if verify_remote:
            work_dir.mkdir(parents=True, exist_ok=True)
            try:
                verify_py = work_dir / "vm_verify_sha.py"
                verify_py.write_text(build_remote_sha256_script(norm_remote, expected_sha), encoding="utf-8")
                out_txt = run_colab(["exec", "-s", session, "-f", win_to_wsl(verify_py)], **xkw)
                marker = f"VERIFIED_REMOTE_SHA {norm_remote} {expected_sha} True"
                if marker not in out_txt:
                    raise SystemExit(
                        f"Remote SHA-256 verification marker missing for {norm_remote} (expected {expected_sha})."
                    )
            finally:
                shutil.rmtree(work_dir, ignore_errors=True)
        return expected_sha

    n_chunks = (file_size + chunk_bytes - 1) // chunk_bytes
    print(
        f"Chunked upload {src.name} ({file_size} B -> {n_chunks} chunks <= {chunk_bytes} B, sha256 {expected_sha})",
        flush=True,
    )
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    remote_parts: list[str] = []
    try:
        with src.open("rb") as fh:
            idx = 0
            while True:
                buf = fh.read(chunk_bytes)
                if not buf:
                    break
                part_name = f"{src.stem}.{expected_sha[:8]}.part{idx:03d}"
                part_local = work_dir / part_name
                part_remote = f"/content/{part_name}"
                part_local.write_bytes(buf)
                print(
                    f"  [{idx + 1}/{n_chunks}] uploading {part_name} ({len(buf)} B) -> {part_remote}",
                    flush=True,
                )
                try:
                    run_colab(["upload", "-s", session, win_to_wsl(part_local), part_remote], **xkw)
                finally:
                    part_local.unlink(missing_ok=True)
                remote_parts.append(part_remote)
                idx += 1

        vm_re = work_dir / "vm_reassemble.py"
        vm_re.write_text(
            build_reassemble_script(remote_parts, norm_remote, expected_sha),
            encoding="utf-8",
        )
        out_txt = run_colab(["exec", "-s", session, "-f", win_to_wsl(vm_re)], **xkw)
        marker = f"REASSEMBLED_SHA {norm_remote} {expected_sha} True"
        if marker not in out_txt:
            raise SystemExit(
                f"Remote chunk reassembly SHA-256 marker missing for {norm_remote} (expected {expected_sha})."
            )
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
    return expected_sha


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--distro", default=DEFAULT_DISTRO)
    parser.add_argument("--colab-bin", default=DEFAULT_COLAB_BIN)
    parser.add_argument("--timeout", type=float, default=None, help="Per-command timeout in seconds (overrides defaults).")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("sessions", help="List active Colab sessions.")

    p_up = sub.add_parser(
        "upload",
        help="Upload a local file with automatic 50 MiB chunking and remote SHA-256 reassembly/verification.",
    )
    p_up.add_argument("local_file", type=Path)
    p_up.add_argument("remote_path", help="Destination path inside the Colab VM (e.g. /content/ckpts.tar).")
    p_up.add_argument("--session", required=True)
    p_up.add_argument(
        "--chunk-mb",
        type=float,
        default=DEFAULT_CHUNK_BYTES / (1024 * 1024),
        help="Chunk size threshold in MiB (default: 50).",
    )
    p_up.add_argument("--retries", type=int, default=DEFAULT_UPLOAD_RETRIES, help="Per-chunk retry attempts (default: 2).")
    p_up.add_argument("--staging-dir", type=Path, default=None, help="Optional temp chunk staging directory (defaults to source parent).")
    p_up.add_argument("--no-verify-remote", action="store_true", help="Skip remote SHA-256 script for small single-shot uploads.")

    p_gl = sub.add_parser("grow-launch", help="Upload protocol + VC3D runner and launch growth detached.")
    p_gl.add_argument("protocol", type=Path)
    p_gl.add_argument("--session", required=True, help="Active Colab session ID (start a High-RAM CPU runtime first).")

    p_gp = sub.add_parser("grow-poll", help="Poll running VC3D growth job.")
    p_gp.add_argument("--session", required=True)

    p_gf = sub.add_parser("grow-fetch", help="Download growth_out.tar.gz + DONE.json and verify SHA-256.")
    p_gf.add_argument("--session", required=True)
    p_gf.add_argument("--out-dir", type=Path, required=True)
    p_gf.add_argument("--stop", action="store_true", help="Stop session ONLY after SHA-256 verifies.")

    p_pl = sub.add_parser("pipe-launch", help="Upload jobp.tar.gz (chunked if >chunk-mb) and launch GPU pipeline detached.")
    p_pl.add_argument("tarball", type=Path)
    p_pl.add_argument("--session", required=True)
    p_pl.add_argument(
        "--chunk-mb",
        type=float,
        default=DEFAULT_CHUNK_BYTES / (1024 * 1024),
        help="Chunk size threshold in MiB for large job bundles (default: 50).",
    )
    p_pl.add_argument("--retries", type=int, default=DEFAULT_UPLOAD_RETRIES, help="Upload retry attempts (default: 2).")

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

    if args.cmd == "upload":
        chunk_bytes = round(args.chunk_mb * 1024 * 1024)
        digest = upload_file_verified(
            args.local_file,
            args.remote_path,
            session=args.session,
            chunk_bytes=chunk_bytes,
            staging_dir=args.staging_dir,
            retries=args.retries,
            verify_remote=not args.no_verify_remote,
            **xkw,
        )
        print(f"VERIFIED_UPLOAD {args.remote_path} sha256 {digest}")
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
        chunk_bytes = round(args.chunk_mb * 1024 * 1024)
        expected = upload_file_verified(
            args.tarball,
            "/content/jobp.tar.gz",
            session=args.session,
            chunk_bytes=chunk_bytes,
            retries=args.retries,
            verify_remote=False,
            **xkw,
        )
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
