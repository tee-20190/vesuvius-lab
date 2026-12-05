"""The lab entry point for z-ROI inference (`scripts/lab_predict_z_roi.py`): the lab's holdout policy around the
public CLI, and the public CLI's refusal, in the lab's checkout, of any run without that policy.

Scope: PRIVATE_INTERNAL. Lab-only, like the entry point: this file never ships in the public submission. No torch:
every case stops at `--plan-only` or before the checkpoint loads."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest
from test_ink3d_zroi_stream import _metadata_only_array, _ome_group, _rand_volume, stage_release_cli

from vesuvius_lab import ink3d_firewall as fw

REPO = Path(__file__).resolve().parents[1]
SEALED = "PHerc0841"
STATED_PITCH_NAME = "20250101000000-9.362um-1.2m-test.zarr"


def _load_lab():
    spec = importlib.util.spec_from_file_location("lab_predict_z_roi_cli", REPO / "scripts" / "lab_predict_z_roi.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["lab_predict_z_roi_cli"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_lab_entry_point_keeps_the_internal_holdout_sealed(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    lab = _load_lab()
    arr = _rand_volume((40, 40, 40), seed=5)
    named = tmp_path / "PHercTEST" / STATED_PITCH_NAME
    _ome_group(named, arr)
    assert lab.main(["--volume", str(named), "--plan-only"]) == 0
    policy = json.loads(capsys.readouterr().out)["volume_policy"]
    assert policy["entry_point"] == "scripts/lab_predict_z_roi.py" and policy["sealed_check"] == "passed"
    assert policy["scroll_id"] == "PHercTEST" and policy["physical_parent"] == "PHercTEST"

    # the sealed scroll named by --scroll-id, by a scroll-shaped path segment (the first or a later one) or inside a
    # path segment, in any case
    sealed_path = tmp_path / SEALED / STATED_PITCH_NAME
    nested = tmp_path / "PHercTEST" / SEALED / STATED_PITCH_NAME
    inside = tmp_path / "cubes" / f"{SEALED.lower()}_crop" / STATED_PITCH_NAME
    for p in (sealed_path, nested, inside):
        _ome_group(p, arr)
    for argv in (
        ["--volume", str(named), "--plan-only", "--scroll-id", SEALED],
        ["--volume", str(sealed_path), "--plan-only"],
        ["--volume", str(nested), "--plan-only"],
        ["--volume", str(inside), "--plan-only"],
        ["--volume", str(inside), "--plan-only", "--scroll-id", "PHercTEST"],
    ):
        with pytest.raises(fw.HoldoutViolationError, match="SEALED"):
            lab.main(argv)
    # refused before the checkpoint loads and before anything is written
    out = tmp_path / "never"
    with pytest.raises(fw.HoldoutViolationError, match="SEALED"):
        lab.main(["--volume", str(nested), "--checkpoint", str(tmp_path / "none.pth"), "--out-dir", str(out)])
    assert not out.exists() and not list(tmp_path.glob(".never.*"))
    # the one locked final evaluation passes the seal
    assert lab.main(["--volume", str(sealed_path), "--plan-only", "--locked-final-eval-0841"]) == 0
    policy = json.loads(capsys.readouterr().out)["volume_policy"]
    assert policy["scroll_id"] == SEALED and policy["sealed_check"] == "PHerc0841 locked final evaluation"

    # in this checkout the public CLI refuses to run without the lab's policy, imported as well as from the command
    # line, and a volume check that does not return the policy's record is not the policy
    cli = lab.load_public_cli()
    for not_the_policy in (None, lambda **_: None, lambda **_: {}, lambda **_: {"entry_point": "scripts/other.py"}):
        with pytest.raises(SystemExit, match="lab_predict_z_roi.py"):
            cli.main(["--volume", str(sealed_path), "--plan-only"], volume_check=not_the_policy)
    # the public CLI as the release lays it out (no lab entry point beside it) applies no lab policy
    release = stage_release_cli(tmp_path / "release")
    assert release.main(["--volume", str(sealed_path), "--plan-only"]) == 0
    assert json.loads(capsys.readouterr().out)["volume_policy"] is None


def test_lab_entry_point_needs_the_scroll_and_runs_a_gp_copy_only_as_that_volume(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    lab = _load_lab()
    arr = _rand_volume((40, 40, 40), seed=6)
    anon = tmp_path / "cubes" / "anon.zarr"
    _ome_group(anon, arr)
    with pytest.raises(SystemExit, match="cannot tell which scroll"):
        lab.main(["--volume", str(anon), "--plan-only", "--pitch-um", "9.362"])
    assert lab.main(["--volume", str(anon), "--plan-only", "--pitch-um", "9.362", "--scroll-id", "PHercTEST"]) == 0
    assert json.loads(capsys.readouterr().out)["volume_policy"]["scroll_id"] == "PHercTEST"
    named = tmp_path / "PHercTEST" / STATED_PITCH_NAME
    _ome_group(named, arr)
    with pytest.raises(SystemExit, match="disagrees with PHercTEST in the path"):
        lab.main(["--volume", str(named), "--plan-only", "--scroll-id", "PHerc0139"])

    firewall = fw.HoldoutFirewall()
    entry = firewall.raw_manifest["volumes"][0]
    copy = tmp_path / "mirror" / "volume.zarr"
    _metadata_only_array(copy, entry["shape_zyx_L0"])
    zmin = int(entry["z_holdout_min"])
    roi = ["--z-start", str(zmin - 100), "--z-end", str(zmin + 100), "--y-end", "300", "--x-end", "300"]
    pitch = ["--pitch-um", str(entry["pitch_um"])]
    # the copy runs as that volume: at its manifest pitch (no --pitch-um needed), with its reserved third reported,
    # and the same identity at the top of the plan as in the lab's record
    for given in ([], pitch):
        assert lab.main(["--volume", str(copy), "--plan-only", *given, *roi]) == 0
        out = json.loads(capsys.readouterr().out)
        policy = out["volume_policy"]
        assert policy["scroll_id"] == entry["scroll_id"] and policy["gp_volume"]["matched_by"] == "shape"
        assert out["gp_volume"] == policy["gp_volume"] and out["scroll_id"] == entry["scroll_id"]
        assert out["scroll_id_source"].startswith("Grand Prize holdout manifest (volume shape")
        assert out["pitch_um"] == pytest.approx(float(entry["pitch_um"]))
        assert out["pitch_source"] == "Grand Prize holdout manifest"
        assert out["reserved_third"]["roi_slices_in_reserved_top_third"] == 100
    other = next(v["scroll_id"] for v in firewall.raw_manifest["volumes"][1:])
    with pytest.raises(SystemExit, match="runs only as that volume"):
        lab.main(["--volume", str(copy), "--plan-only", *pitch, "--scroll-id", other, *roi])
    with pytest.raises(SystemExit, match="disagrees with the manifest pitch"):
        lab.main(["--volume", str(copy), "--plan-only", "--pitch-um", "7.91", *roi])
    # a copy that states a pitch must state the manifest's: 0.05% off is refused in the lab, the exact pitch runs
    manifest_pitch = float(entry["pitch_um"])
    for name, ok in ((f"copy-{manifest_pitch * 1.0005:.6f}um.zarr", False), (f"copy-{manifest_pitch}um.zarr", True)):
        stated = tmp_path / "mirror_named" / name
        _metadata_only_array(stated, entry["shape_zyx_L0"])
        if ok:
            assert lab.main(["--volume", str(stated), "--plan-only", *roi]) == 0
            assert json.loads(capsys.readouterr().out)["pitch_um"] == pytest.approx(manifest_pitch)
        else:
            with pytest.raises(SystemExit, match="disagrees with the manifest pitch"):
                lab.main(["--volume", str(stated), "--plan-only", *roi])


def test_only_the_lab_entry_point_takes_the_locked_final_flag() -> None:
    cli = _load_lab().load_public_cli()
    with pytest.raises(SystemExit) as err:
        cli.main(["--volume", "volume.zarr", "--plan-only", "--locked-final-eval-0841"])
    assert err.value.code == 2  # argparse: unrecognized argument


def test_public_cli_sends_command_line_runs_in_the_lab_checkout_to_the_lab_entry_point(tmp_path: Path) -> None:
    script = REPO / "scripts" / "predict_z_roi.py"
    run = subprocess.run(
        [sys.executable, str(script), "--volume", str(tmp_path / "volume.zarr"), "--plan-only"],
        capture_output=True, text=True, timeout=300, check=False,
    )
    assert run.returncode != 0 and "lab_predict_z_roi.py" in run.stderr
    shown = subprocess.run(
        [sys.executable, str(script), "--help"], capture_output=True, text=True, timeout=300, check=False
    )
    assert shown.returncode == 0 and "--weights-json" in shown.stdout and "--locked-final-eval" not in shown.stdout
