"""Unit tests for scripts/colab_pipeline/colab_driver.py chunked upload and SHA-256 reassembly."""

from __future__ import annotations

import hashlib
import importlib.util
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
DRIVER_PATH = REPO_ROOT / "scripts" / "colab_pipeline" / "colab_driver.py"


@pytest.fixture(scope="module")
def driver() -> ModuleType:
    spec = importlib.util.spec_from_file_location("colab_driver_mod", DRIVER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _wsl_to_host_path(wsl_path: str) -> Path:
    assert wsl_path.startswith("/mnt/")
    rest = wsl_path[len("/mnt/") :]
    drive, tail = rest.split("/", 1)
    return Path(f"{drive.upper()}:/{tail}")


def test_chunked_upload_splits_reassembles_and_verifies_sha256(
    driver: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = bytes(range(256)) * 110  # 28,160 bytes -> 3 chunks at 10,000 B
    src = tmp_path / "bundle.tar"
    src.write_bytes(payload)
    expected_sha = hashlib.sha256(payload).hexdigest()

    remote_root = tmp_path / "fake_vm_content"
    remote_root.mkdir()
    uploaded_parts: list[tuple[str, int]] = []

    def fake_run_colab(args_list: list[str], **kwargs) -> str:
        cmd = args_list[0]
        if cmd == "upload":
            local_part = _wsl_to_host_path(args_list[3])
            remote_part = args_list[4]
            assert remote_part.startswith("/content/")
            data = local_part.read_bytes()
            assert len(data) <= 10_000
            dst = remote_root / remote_part.removeprefix("/content/")
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(data)
            uploaded_parts.append((remote_part, len(data)))
            return "uploaded"
        if cmd == "exec":
            script_path = _wsl_to_host_path(args_list[4])
            # Rewrite /content -> fake_vm_content and execute the exact generated reassembly script!
            code = script_path.read_text(encoding="utf-8").replace(
                "/content/", f"{remote_root.as_posix()}/"
            )
            proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
            # Re-map printed path back to /content/ for caller verification
            return proc.stdout.replace(f"{remote_root.as_posix()}/", "/content/")
        raise AssertionError(f"Unexpected colab command: {args_list}")

    monkeypatch.setattr(driver, "run_colab", fake_run_colab)
    got_sha = driver.upload_file_verified(
        src,
        "/content/ckpts/bundle.tar",
        session="s-test",
        chunk_bytes=10_000,
    )

    assert got_sha == expected_sha
    assert [sz for _, sz in uploaded_parts] == [10_000, 10_000, 8_160]
    reassembled = remote_root / "ckpts" / "bundle.tar"
    assert reassembled.is_file()
    assert reassembled.read_bytes() == payload
    # Remote chunk files must be unlinked during reassembly
    assert list(remote_root.glob("*.part*")) == []
    # Local chunk staging directory must be cleaned up
    assert list(tmp_path.glob("._colab_upload_*")) == []


def test_reassemble_script_rejects_corrupted_chunk_and_deletes_output(
    driver: ModuleType, tmp_path: Path
) -> None:
    part0 = tmp_path / "p0"
    part1 = tmp_path / "p1"
    part0.write_bytes(b"hello ")
    part1.write_bytes(b"world!")
    dst = tmp_path / "out" / "assembled.bin"
    wrong_sha = "0" * 64

    code = driver.build_reassemble_script([part0.as_posix(), part1.as_posix()], dst.as_posix(), wrong_sha)
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)

    assert proc.returncode == 2
    assert "REASSEMBLE_SHA_MISMATCH" in proc.stderr
    assert not dst.exists()
    assert not part0.exists() and not part1.exists()


def test_small_upload_single_shot_and_remote_sha_verification(
    driver: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"small payload"
    src = tmp_path / "small.tar.gz"
    src.write_bytes(payload)
    expected_sha = hashlib.sha256(payload).hexdigest()
    remote_root = tmp_path / "vm"
    remote_root.mkdir()
    calls: list[str] = []

    def fake_run_colab(args_list: list[str], **kwargs) -> str:
        calls.append(args_list[0])
        if args_list[0] == "upload":
            local_p = _wsl_to_host_path(args_list[3])
            dst = remote_root / args_list[4].removeprefix("/content/")
            dst.write_bytes(local_p.read_bytes())
            return "ok"
        if args_list[0] == "exec":
            script_path = _wsl_to_host_path(args_list[4])
            code = script_path.read_text(encoding="utf-8").replace(
                "/content/", f"{remote_root.as_posix()}/"
            )
            proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
            return proc.stdout.replace(f"{remote_root.as_posix()}/", "/content/")
        raise AssertionError(args_list)

    monkeypatch.setattr(driver, "run_colab", fake_run_colab)
    got_sha = driver.upload_file_verified(
        src,
        "/content/small.tar.gz",
        session="s-test",
        chunk_bytes=1024,
        verify_remote=True,
    )
    assert got_sha == expected_sha
    assert calls == ["upload", "exec"]
    assert list(tmp_path.glob("._colab_upload_*")) == []


def test_run_colab_retries_transient_timeout_then_succeeds(
    driver: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    attempts = {"n": 0}

    def fake_run(cmd, **kwargs):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=kwargs["timeout"])
        return subprocess.CompletedProcess(cmd, 0, stdout="recovered\n", stderr="")

    monkeypatch.setattr(driver.subprocess, "run", fake_run)
    monkeypatch.setattr(driver.time, "sleep", lambda _s: None)
    out = driver.run_colab(["upload", "-s", "s1", "a", "b"], timeout=1.0, retries=2, retry_backoff_s=0.0)
    assert attempts["n"] == 2
    assert "recovered" in out


def test_cli_upload_subcommand_and_pipe_launch_chunk_routing(
    driver: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    src = tmp_path / "jobp.tar.gz"
    src.write_bytes(b"x" * 2048)
    expected_sha = hashlib.sha256(src.read_bytes()).hexdigest()
    recorded: list[tuple[Path, str, int, bool]] = []

    def fake_upload_file_verified(local_file, remote_path, *, chunk_bytes, verify_remote, **kwargs) -> str:
        recorded.append((Path(local_file), remote_path, chunk_bytes, verify_remote))
        return expected_sha

    monkeypatch.setattr(driver, "upload_file_verified", fake_upload_file_verified)
    monkeypatch.setattr(driver, "run_colab", lambda args_list, **kw: f"jobp.tar.gz sha256 {expected_sha}\nstarted\n")

    rc1 = driver.main(["upload", str(src), "/content/big.tar", "--session", "s1", "--chunk-mb", "1"])
    assert rc1 == 0
    assert f"VERIFIED_UPLOAD /content/big.tar sha256 {expected_sha}" in capsys.readouterr().out
    assert recorded[-1] == (src, "/content/big.tar", 1024 * 1024, True)

    rc2 = driver.main(["pipe-launch", str(src), "--session", "s1", "--chunk-mb", "1"])
    assert rc2 == 0
    assert recorded[-1] == (src, "/content/jobp.tar.gz", 1024 * 1024, False)


def test_chunked_upload_fails_if_remote_marker_missing(
    driver: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = tmp_path / "big.bin"
    src.write_bytes(b"a" * 3000)

    def fake_run_colab(args_list: list[str], **kwargs) -> str:
        if args_list[0] == "upload":
            return "ok"
        return "unexpected output without sha marker"

    monkeypatch.setattr(driver, "run_colab", fake_run_colab)
    with pytest.raises(SystemExit, match="SHA-256 marker missing"):
        driver.upload_file_verified(src, "/content/big.bin", session="s1", chunk_bytes=1024)
    assert list(tmp_path.glob("._colab_upload_*")) == []
