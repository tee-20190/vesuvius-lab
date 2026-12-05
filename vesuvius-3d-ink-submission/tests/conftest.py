"""Strict mode for this repository's tests: VESUVIUS_RELEASE_STRICT=1, which its CI sets.

While the release is being assembled, a test may skip when a release file, a placeholder value or an
optional dependency is not there yet. In strict mode that is not allowed: any skipped or
expected-to-fail test fails the run, and every end-to-end test named in REQUIRED_TESTS must be
collected and must pass, so that deleting or deselecting one cannot leave the suite green.
"""

from __future__ import annotations

import os

import pytest

STRICT = os.environ.get("VESUVIUS_RELEASE_STRICT") == "1"

# Test ids, without parameters, that must run and pass in strict mode.
REQUIRED_TESTS = (
    "tests/test_release_smoke.py::test_every_required_file_is_present",
    "tests/test_release_smoke.py::test_no_placeholder_is_left_in_strict_mode",
    "tests/test_release_smoke.py::test_weights_pointer_is_complete",
    "tests/test_release_smoke.py::test_training_data_manifest_is_well_formed",
    "tests/test_release_smoke.py::test_inference_dependencies_are_installed",
    "tests/test_release_smoke.py::test_inference_script_prints_its_help",
    "tests/test_torch_zroi_stream.py::test_streamed_roi_equals_in_memory_predictor",
    "tests/test_torch_zroi_stream.py::test_predict_z_roi_cli_writes_aligned_uint8_zarr_and_receipt",
    # The submitted whole-volume and z-ROI commands, checked against WEIGHTS.json, and the locality of
    # every prediction to its crop.
    "tests/test_torch_zroi_stream.py::test_cli_runs_the_submitted_config_on_a_whole_volume_and_a_z_roi_and_nothing_else",
    "tests/test_torch_zroi_stream.py::test_cli_output_depends_only_on_the_ct_inside_its_crop_and_the_crop_size_is_checked",
)

_passed: set[str] = set()
_failed: set[str] = set()
_not_run: list[str] = []


def _base(nodeid: str) -> str:
    return nodeid.split("[", 1)[0]


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    if report.skipped:  # skipped, or an expected failure
        _not_run.append(report.nodeid)
    elif report.failed:
        _failed.add(_base(report.nodeid))
    elif report.when == "call":
        _passed.add(_base(report.nodeid))


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    if not STRICT:
        return
    passed = _passed - _failed
    problems = [f"skipped or expected to fail: {nodeid}" for nodeid in _not_run]
    problems += [
        f"required but did not pass: {name}" for name in REQUIRED_TESTS if name not in passed
    ]
    if problems:
        reporter = session.config.pluginmanager.get_plugin("terminalreporter")
        if reporter is not None:
            reporter.write_sep("=", "strict mode (VESUVIUS_RELEASE_STRICT=1) failed", red=True)
            for line in problems:
                reporter.write_line(line)
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
