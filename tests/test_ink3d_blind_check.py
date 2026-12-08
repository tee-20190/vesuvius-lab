"""Tests for the blind visual check packager (no torch: stub predictor arms, synthetic meshes and CT)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
import types
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import vesuvius_lab
from vesuvius_lab import ink3d_blind_check as bc
from vesuvius_lab import ink3d_firewall as fw
from vesuvius_lab import tifxyz

REPO_ROOT = Path(__file__).resolve().parents[1]
PITCH = 4.0  # 4 um voxels: every slab tap lands on a whole voxel along z
SYN_URL = f"{bc.S3_HTTPS}/PHercSYNTH/volumes/00000000000000-4.000um-synthetic.zarr/0"


def _plane_mesh(z0: float, *, x0: float = 8.0, y0: float = 8.0, n: int = 20, stride: float = 4.0, meta=None) -> tifxyz.Tifxyz:
    """A flat sheet at ``z = z0``: rows run along +y, columns along +x, so row x col points along -z."""
    ii, jj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    xyz = np.stack([x0 + jj * stride, y0 + ii * stride, np.full((n, n), z0)]).astype(np.float32)
    return tifxyz.Tifxyz(
        xyz=xyz,
        valid=np.ones((n, n), dtype=bool),
        stride=stride,
        meta={"format": "tifxyz", "scale": [1 / stride] * 2, **(meta or {})},
    )


def _two_sheet_mesh() -> tifxyz.Tifxyz:
    """Sheet A (z 40): rows 0-19 x cols 0-9 plus rows 0-5 x cols 10-19. Sheet B (z 52): rows 10-19 x cols 12-19.

    The grid between them is invalid, so B lies inside A's bounding box without touching A.
    """
    n, stride = 20, 4.0
    ii, jj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    a = (jj <= 9) | (ii <= 5)
    b = (ii >= 10) & (jj >= 12)
    xyz = np.stack([8.0 + jj * stride, 8.0 + ii * stride, np.where(b, 52.0, 40.0)]).astype(np.float32)
    return tifxyz.Tifxyz(xyz=xyz, valid=a | b, stride=stride, meta={"format": "tifxyz", "scale": [1 / stride] * 2})


def _layered_ct(z0: int, shape=(96, 96, 96), *, textured: bool = False) -> np.ndarray:
    """Bright layers at the recto face (z0), the verso bleed depth (z0 - 7) and the next wrap (z0 + 12)."""
    ct = np.zeros(shape, dtype=np.uint8)
    if textured:
        yy, xx = np.meshgrid(np.arange(shape[1]), np.arange(shape[2]), indexing="ij")
        ct[z0] = (100 + (yy * 7 + xx * 3) % 120).astype(np.uint8)
    else:
        ct[z0] = 230
    ct[z0 - 7] = 128
    ct[z0 + 12] = 77
    return ct


class FakeCt:
    """A CT source; ``url=None`` or ``chunks=None`` leaves that attribute undeclared."""

    def __init__(self, volume: np.ndarray | None = None, shape=None, *, chunks=(1, 1, 1), url: str | None = SYN_URL) -> None:
        self.volume = volume
        self.shape = tuple(volume.shape if volume is not None else shape)
        if chunks is not None:
            self.chunks = tuple(chunks)
        if url is not None:
            self.url = url
        self.reads: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def read(self, lo, hi):
        self.reads.append((tuple(int(v) for v in lo), tuple(int(v) for v in hi)))
        if self.volume is None:
            raise AssertionError("this CT must not be read")
        (z0, y0, x0), (z1, y1, x1) = lo, hi
        return self.volume[z0:z1, y0:y1, x0:x1].copy()


class StubArm:
    """Probability = CT / 255 times a gain: slab values are known exactly."""

    kind = "stub"

    def __init__(self, name: str, gain: float = 1.0, context_margin_vx: int = 0) -> None:
        self.name = name
        self.gain = gain
        self.context_margin_vx = context_margin_vx
        self.calls = 0

    def describe(self):
        return {"kind": self.kind, "gain": self.gain}

    def predict(self, ct, pitch_um):
        self.calls += 1
        return np.clip(ct.astype(np.float32) / 255.0 * self.gain, 0.0, 1.0)


class StubArmT(StubArm):
    """Stands in for the incumbent Arm T, the scorer's default baseline."""

    kind = "arm_t"

    def describe(self):
        return {"kind": self.kind, "incumbent": True, "gain": self.gain}


class NanArm(StubArm):
    def predict(self, ct, pitch_um):
        out = super().predict(ct, pitch_um)
        out[0, 0, 0] = np.nan
        return out


def _syn_target(name: str = "syn_plane", group: str = bc.TRANSFER_LOWER23, pin: str = "") -> bc.BlindTarget:
    return bc.BlindTarget(
        name=name,
        group=group,
        scroll="PHercSYNTH",
        volume_id="00000000000000",
        pitch_um=PITCH,
        ct_url=SYN_URL,
        mesh="syn",
        center_zyx=(48, 48, 48),
        expected_mesh_sha256=pin,
    )


def _ka_target(mesh: tifxyz.Tifxyz, name: str = "syn_known") -> bc.BlindTarget:
    """A synthetic known-answer target, pinned to ``mesh``."""
    return _syn_target(name, bc.KNOWN_ANSWER, pin=tifxyz.content_sha256(mesh))


def _witness(sign_radial: int, radial_frac: float, sign_curv: int = 0, curv_frac: float = 0.5, n_curved: int = 0) -> dict:
    return {
        "sign_radial": sign_radial,
        "radial_inward_frac": radial_frac,
        "sign_curv": sign_curv,
        "curv_inward_frac": curv_frac,
        "n_curved_nodes": n_curved,
        "sign_geom": sign_radial if abs(radial_frac - 0.5) >= 0.05 else (sign_curv or 1),
    }


PLAN_KW = {
    "mesh_path": "syn",
    "ct_shape_zyx": (128, 96, 96),
    "roi_size": 64,
    "panel_px": 32,
    "block_px": 8,
    "edge_margin_vx": 2,
    "allow_subletter_panel_px": True,
}


def _render_kw(tmp_path: Path, ct: FakeCt, meshes, **extra):
    """Keyword arguments for a small synthetic render; ``meshes`` is one mesh or a dict by target name."""

    def loader(target, _root):
        mesh = meshes[target.name] if isinstance(meshes, dict) else meshes
        return mesh, tmp_path / f"mesh_{target.name}"

    kw = {
        "data_root": tmp_path,
        "readers_root": tmp_path / "readers",
        "key_root": tmp_path / "keys",
        "roi_size": 64,
        "panel_px": 32,
        "block_px": 8,
        "display_scale": 2,
        "edge_margin_vx": 2,
        "seed": 123,
        "ct_opener": lambda *_: ct,
        "mesh_loader": loader,
        "allow_subletter_panel_px": True,
        "log": lambda _m: None,
    }
    kw.update(extra)
    return kw


# ------------------------------------------------------------------------------------------
# Names, targets and firewall
# ------------------------------------------------------------------------------------------


def test_module_imports_without_torch():
    code = "import sys, vesuvius_lab.ink3d_blind_check; assert 'torch' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True, cwd=REPO_ROOT)


def test_plain_names_only():
    bad_names = ("", "../x", "a/b", "a\\b", "a b", "..", "x..y", "-lead", "a" * 65, "abc\n", "reader_a.", "NUL", "con.v2", "COM1", "lpt9")
    for bad in bad_names:
        with pytest.raises(ValueError):
            bc.check_plain_name(bad, "name")
    for ok in ("ema", "raw_final", "phase1b-soup.v2", "A1", "nullable", "console", "COM10"):
        assert bc.check_plain_name(ok, "name") == ok
    with pytest.raises(ValueError):
        bc.check_plain_name("ab", "name", min_chars=3)
    with pytest.raises(ValueError, match="target name"):
        replace(_syn_target(), name="bad/name")
    with pytest.raises(ValueError, match="target name"):
        replace(_syn_target(), name="tt")
    with pytest.raises(ValueError, match="arm name"):
        bc.render_blind_pack([StubArm("bad name")], [_syn_target()], data_root=Path("."), pack_id="p", log=lambda _m: None)
    with pytest.raises(ValueError, match="arm name"):
        bc.render_blind_pack([StubArm("ab")], [_syn_target()], data_root=Path("."), pack_id="p", log=lambda _m: None)
    with pytest.raises(ValueError, match="reader slot"):
        bc.render_blind_pack(
            [StubArm("cand")], [_syn_target()], data_root=Path("."), pack_id="p", reader_slots=("a/b",), log=lambda _m: None
        )
    with pytest.raises(ValueError, match="unique"):
        bc.render_blind_pack(
            [StubArm("cand")], [_syn_target()], data_root=Path("."), pack_id="p", reader_slots=("Rd1", "rd1"), log=lambda _m: None
        )
    for name in ("arm_t", "ARM_T"):
        with pytest.raises(ValueError, match="only the incumbent Arm T"):
            bc.render_blind_pack([StubArm(name)], [_syn_target()], data_root=Path("."), pack_id="p", log=lambda _m: None)
    assert bc.check_panel_uid("a" * 120) and bc.reader_text_leaks("x reader_T y", ["T"], min_len=1) == ["T"]
    with pytest.raises(ValueError, match="limit 120"):
        bc.check_panel_uid("a" * 121)


def test_an_over_long_panel_uid_is_refused_before_any_work(tmp_path):
    ct = FakeCt(_layered_ct(48, textured=True))
    arm = StubArm("a" * 60)
    target = _syn_target("t" * 60)
    with pytest.raises(ValueError, match="limit 120"):
        bc.render_blind_pack([arm], [target], pack_id="long1", **_render_kw(tmp_path, ct, _plane_mesh(48.0)))
    assert ct.reads == [] and arm.calls == 0
    with pytest.raises(ValueError, match="path limit|limit 240"):
        bc.render_blind_pack(
            [StubArm("cand")], [_syn_target()], pack_id="x" * 64,
            **_render_kw(tmp_path, ct, _plane_mesh(48.0), key_root=tmp_path / ("k" * 150)),
        )
    assert ct.reads == []


def test_default_targets_are_legal_and_pherc0306b_is_opt_in():
    firewall = fw.HoldoutFirewall()
    for t in bc.TARGETS:
        parent = firewall.resolve_record_parent(t.scroll, volume_id=t.volume_id)
        assert parent not in fw.SEALED_SCROLLS
        ident = bc.check_target_identity(t, firewall, allow_blind_opt_in=True)
        assert ident["physical_parent"] == parent and ident["ct_url_volume_id"] == t.volume_id
        if parent in firewall.gp_volumes:
            spec = firewall.gp_volumes[parent]
            assert t.volume_id == spec.listed_volume_id
            assert t.pitch_um == pytest.approx(spec.pitch_um)
            assert t.ct_url == bc._canonical_l0_url(firewall, parent)
            for roi in (256, 512, bc.DEFAULT_ROI_SIZE):
                origin = bc.roi_origin_for(t.center_zyx, roi, spec.shape_zyx_l0)
                rec = bc.check_target_firewall(
                    t, origin, roi, firewall, ct_shape_zyx=spec.shape_zyx_l0, ct_chunks_zyx=(128, 128, 128)
                )
                assert rec["moat_margin_slices"] > 1000 and rec["fetched_z_half_open"][1] >= origin[0] + roi
    assert all(t.expected_mesh_sha256 for t in bc.TARGETS if t.group == bc.KNOWN_ANSWER)
    default = [t.name for t in bc.select_targets()]
    assert sorted(default) == sorted(
        [
            "PHerc0846B_apanta",
            "PHerc0211_crop1711",
            "PHerc0268_lower23",
            "PHerc0800_lower23",
            "PHerc1218_lower23",
            "PHerc0125_lower23",
            "PHerc0813_lower23",
        ]
    )
    with pytest.raises(ValueError, match="blind control"):
        bc.select_targets(names=["PHerc0306B_line1"])
    with pytest.raises(ValueError, match="blind control"):
        bc.select_targets(groups=[bc.BLIND_OPT_IN])
    assert [t.name for t in bc.select_targets(names=["PHerc0306B_line1"], include_pherc0306b=True)] == ["PHerc0306B_line1"]
    assert "PHerc0306B_line1" in [t.name for t in bc.select_targets(include_pherc0306b=True)]
    assert not any(t.scroll == "PHerc0841" for t in bc.TARGETS)
    with pytest.raises(fw.HoldoutViolationError, match="opt-in"):
        bc.check_target_identity(bc.TARGETS_BY_NAME["PHerc0306B_line1"], firewall)


def test_the_blind_control_is_gated_by_its_physical_identity(tmp_path):
    firewall = fw.HoldoutFirewall()
    builtin = bc.TARGETS_BY_NAME["PHerc0306B_line1"]
    # The built-in record cannot change group, and a renamed copy is still the same scroll.
    with pytest.raises(bc.TargetIntegrityError, match="stays in its group"):
        bc.check_target_identity(replace(builtin, group=bc.EVAL_CLEAN), firewall, allow_blind_opt_in=True)
    relabelled = replace(builtin, name="neutral_line", group=bc.EVAL_CLEAN)
    with pytest.raises(fw.HoldoutViolationError, match="opt-in"):
        bc.check_target_identity(relabelled, firewall)
    with pytest.raises(fw.HoldoutViolationError, match="stays in the 'blind_opt_in' group"):
        bc.check_target_identity(relabelled, firewall, allow_blind_opt_in=True)
    ct = FakeCt(shape=(100, 100, 100), url=builtin.ct_url)
    arm = StubArm("cand")
    with pytest.raises(fw.HoldoutViolationError, match="opt-in"):
        bc.render_blind_pack(
            [arm], [relabelled], pack_id="relabel", skip_unavailable=True, **_render_kw(tmp_path, ct, _plane_mesh(48.0))
        )
    assert ct.reads == [] and arm.calls == 0


def test_firewall_refuses_reserve_sealed_and_non_canonical_rois():
    firewall = fw.HoldoutFirewall()
    t = bc.TARGETS_BY_NAME["PHerc0268_lower23"]
    spec = firewall.gp_volumes["PHerc0268"]
    limit = spec.z_holdout_min - fw.SAFETY_MOAT_VOXELS
    rec = bc.check_target_firewall(t, (limit - 256, 0, 0), 256, firewall, ct_shape_zyx=spec.shape_zyx_l0)
    assert rec["roi_z_half_open"] == [limit - 256, limit] and rec["moat_margin_slices"] == 0
    with pytest.raises(fw.HoldoutViolationError, match="TOP-THIRD"):
        bc.check_target_firewall(t, (limit - 255, 0, 0), 256, firewall)
    with pytest.raises(fw.HoldoutViolationError, match="NON-CANONICAL"):
        bc.check_target_firewall(replace(t, volume_id="20990101000000"), (1000, 0, 0), 256, firewall)
    with pytest.raises(fw.HoldoutViolationError, match="L0 array"):
        bc.check_target_firewall(replace(t, ct_url=t.ct_url.replace("/0", "/1")), (1000, 0, 0), 256, firewall)
    with pytest.raises(fw.HoldoutViolationError, match="canonical L0 array"):
        bc.check_target_firewall(replace(t, ct_url=t.ct_url.replace("-masked.zarr", "-raw.zarr")), (1000, 0, 0), 256, firewall)
    with pytest.raises(fw.HoldoutViolationError, match="canonical L0 shape"):
        bc.check_target_firewall(t, (1000, 0, 0), 256, firewall, ct_shape_zyx=(100, 100, 100))
    with pytest.raises(fw.HoldoutViolationError, match="pitch"):
        bc.check_target_firewall(replace(t, pitch_um=9.362), (1000, 0, 0), 256, firewall)
    sealed = replace(_syn_target(), scroll="PHerc0841")
    with pytest.raises(fw.HoldoutViolationError, match="SEALED"):
        bc.check_target_firewall(sealed, (0, 0, 0), 64, firewall)


def test_the_ct_url_must_name_the_declared_volume():
    firewall = fw.HoldoutFirewall()
    t = _syn_target()
    assert bc.check_target_identity(t, firewall)["ct_url_scroll"] == "PHercSYNTH"
    with pytest.raises(fw.HoldoutViolationError, match="the CT URL names"):
        bc.check_target_identity(replace(t, ct_url=SYN_URL.replace("/PHercSYNTH/", "/PHercOTHER/")), firewall)
    with pytest.raises(fw.HoldoutViolationError, match="the CT URL names"):
        bc.check_target_identity(replace(t, ct_url=SYN_URL.replace("/00000000000000-", "/11111111111111-")), firewall)
    with pytest.raises(fw.HoldoutViolationError, match="SEALED"):
        bc.check_target_identity(replace(t, ct_url=SYN_URL.replace("/PHercSYNTH/", "/PHerc0841/")), firewall)
    for url in ("https://example.invalid/syn.zarr/0", SYN_URL + "/extra", SYN_URL.replace("https://", "http://"), SYN_URL + "\n"):
        with pytest.raises(fw.HoldoutViolationError, match="open-data L0 array"):
            bc.check_target_identity(replace(t, ct_url=url), firewall)
    # A GP target whose URL is another scroll's canonical array is refused too.
    gp = bc.TARGETS_BY_NAME["PHerc0268_lower23"]
    with pytest.raises(fw.HoldoutViolationError):
        bc.check_target_identity(replace(gp, ct_url=bc.TARGETS_BY_NAME["PHerc0800_lower23"].ct_url), firewall)


@pytest.mark.parametrize("case", ["wrong_url", "no_url", "no_chunks"])
def test_the_ct_source_must_read_the_target_url_and_declare_its_chunks(tmp_path, case):
    other = SYN_URL.replace("-synthetic.zarr", "-other.zarr")  # same scroll and volume id, another array, same shape
    ct = {
        "wrong_url": FakeCt(_layered_ct(48, textured=True), url=other),
        "no_url": FakeCt(_layered_ct(48, textured=True), url=None),
        "no_chunks": FakeCt(_layered_ct(48, textured=True), chunks=None),
    }[case]
    arm = StubArm("cand")
    match = "fetch chunks" if case == "no_chunks" else "the CT source reads"
    with pytest.raises(fw.HoldoutViolationError, match=match):
        bc.render_blind_pack([arm], [_syn_target()], pack_id="src1", skip_unavailable=True, **_render_kw(tmp_path, ct, _plane_mesh(48.0)))
    assert ct.reads == [] and arm.calls == 0
    assert bc.check_ct_source(_syn_target(), FakeCt(shape=(8, 8, 8), url=SYN_URL + "/"))["fetch_chunks_zyx"] == [1, 1, 1]


def test_the_ct_cache_is_keyed_by_the_full_url(tmp_path):
    a = _syn_target()
    b = replace(a, ct_url=SYN_URL.replace("-synthetic.zarr", "-other.zarr"))
    assert bc.ct_cache_dir(a, tmp_path) != bc.ct_cache_dir(b, tmp_path)
    assert bc.ct_cache_dir(a, tmp_path) == bc.ct_cache_dir(replace(a, ct_url=SYN_URL + "/"), tmp_path)
    assert bc.ct_cache_dir(a, tmp_path).parent == tmp_path / "cache" / "ink3d_blind_check" / "zarr"
    assert bc.ct_cache_dir(a, tmp_path).name.startswith("PHercSYNTH_00000000000000_L0_")


def test_firewall_checks_the_chunk_rounded_fetch_range():
    assert bc.fetched_z_range(130, 386, 128) == (128, 512)
    assert bc.fetched_z_range(130, 386, 128, depth=400) == (128, 400)
    assert bc.fetched_z_range(130, 386, None) == (130, 386)
    assert bc.fetched_z_range(256, 512, 128) == (256, 512)
    firewall = fw.HoldoutFirewall()
    t = bc.TARGETS_BY_NAME["PHerc0125_lower23"]
    spec = firewall.gp_volumes["PHerc0125"]
    limit = spec.z_holdout_min - fw.SAFETY_MOAT_VOXELS
    assert limit % 128  # the moat line falls inside a 128 chunk
    chunks = (128, 128, 128)
    # The ROI itself ends on the line, but the reader would fetch (and cache) the rest of its last chunk.
    bc.check_target_firewall(t, (limit - 256, 0, 0), 256, firewall)
    with pytest.raises(fw.HoldoutViolationError, match="TOP-THIRD"):
        bc.check_target_firewall(t, (limit - 256, 0, 0), 256, firewall, ct_chunks_zyx=chunks)
    aligned = (limit // 128) * 128
    rec = bc.check_target_firewall(t, (aligned - 256, 0, 0), 256, firewall, ct_chunks_zyx=chunks)
    assert rec["fetched_z_half_open"] == [aligned - 256, aligned] and rec["fetch_chunk_z"] == 128


@pytest.mark.parametrize("case", ["roi_crosses", "chunk_crosses"])
def test_render_refuses_a_reserve_roi_before_reading_ct_or_predicting(tmp_path, case):
    firewall = fw.HoldoutFirewall()
    spec = firewall.gp_volumes["PHerc0125"]
    limit = spec.z_holdout_min - fw.SAFETY_MOAT_VOXELS
    # roi_crosses: a 256 ROI centred here ends 28 slices past the line. chunk_crosses: it ends on the
    # line, but its last 128 chunk does not.
    zc = limit - 100 if case == "roi_crosses" else limit - 128
    mesh = _plane_mesh(float(zc), x0=5940.0, y0=5940.0, n=32)
    target = replace(bc.TARGETS_BY_NAME["PHerc0125_lower23"], center_zyx=(zc, 6000, 6000))
    chunks = (1, 1, 1) if case == "roi_crosses" else (128, 128, 128)
    ct = FakeCt(shape=spec.shape_zyx_l0, chunks=chunks, url=target.ct_url)
    arm = StubArm("cand")
    with pytest.raises(fw.HoldoutViolationError, match="TOP-THIRD"):
        bc.render_blind_pack(
            [arm],
            [target],
            data_root=tmp_path,
            readers_root=tmp_path / "readers",
            key_root=tmp_path / "keys",
            pack_id="refused",
            firewall=firewall,
            ct_opener=lambda *_: ct,
            mesh_loader=lambda *_: (mesh, tmp_path / "mesh"),
            skip_unavailable=True,
            log=lambda _m: None,
        )
    assert ct.reads == [] and arm.calls == 0
    assert not (tmp_path / "readers").exists() and not (tmp_path / "keys").exists()


def test_opt_in_targets_need_the_explicit_flag(tmp_path):
    ct = FakeCt(_layered_ct(48, textured=True))
    target = _syn_target("syn_blind", bc.BLIND_OPT_IN)
    kw = _render_kw(tmp_path, ct, _plane_mesh(48.0), recto_sign_overrides={"syn_blind": -1}, skip_unavailable=True)
    with pytest.raises(fw.HoldoutViolationError, match="opt-in"):
        bc.render_blind_pack([StubArm("cand")], [target], pack_id="optin1", **kw)
    assert ct.reads == []
    result = bc.render_blind_pack([StubArm("cand")], [target], pack_id="optin2", allow_blind_opt_in=True, **kw)
    assert result["panel_count"] == 4


def test_known_answer_targets_are_pinned_and_frozen():
    firewall = fw.HoldoutFirewall()
    ka = bc.TARGETS_BY_NAME["PHerc0846B_apanta"]
    with pytest.raises(ValueError, match="frozen"):
        bc.apply_target_overrides([ka], centers_zyx={ka.name: (1, 2, 3)})
    moved = bc.apply_target_overrides([ka], meshes={ka.name: "elsewhere"})
    assert moved[0].mesh == "elsewhere" and moved[0].expected_mesh_sha256 == ka.expected_mesh_sha256
    bc.check_known_answer_record(moved[0])  # a mesh folder override keeps the record (its content stays pinned)
    ka211 = bc.TARGETS_BY_NAME["PHerc0211_crop1711"]
    for changed in (
        replace(ka211, center_zyx=(8000, 3578, 3211)),
        replace(ka211, expected_mesh_sha256=""),
        replace(ka211, base_shift_um=8.0),
    ):
        with pytest.raises(bc.TargetIntegrityError):
            bc.check_target_identity(changed, firewall)
    with pytest.raises(bc.TargetIntegrityError, match="reuses a built-in"):
        bc.check_target_identity(replace(ka211, name="crop1711_again"), firewall)
    with pytest.raises(bc.TargetIntegrityError, match="must pin"):
        bc.check_target_identity(_syn_target("syn_known", bc.KNOWN_ANSWER), firewall)
    with pytest.raises(bc.TargetIntegrityError, match="stays in its group"):
        bc.check_target_identity(replace(ka211, group=bc.TRANSFER_LOWER23), firewall)
    mesh = _plane_mesh(48.0)
    pinned = _syn_target("syn_known", bc.KNOWN_ANSWER, pin="0" * 64)
    with pytest.raises(bc.TargetIntegrityError, match="pinned"):
        bc.plan_target(pinned, mesh, firewall=firewall, **PLAN_KW)
    ok = _ka_target(mesh)
    assert bc.plan_target(ok, mesh, firewall=firewall, **PLAN_KW).mesh_content_sha256 == ok.expected_mesh_sha256
    # Skipping unavailable targets never skips an integrity failure.
    with pytest.raises(bc.TargetIntegrityError):
        bc.plan_targets(
            [pinned],
            data_root=Path("."),
            firewall=firewall,
            roi_size=64,
            panel_px=32,
            block_px=8,
            edge_margin_vx=2,
            ct_opener=lambda *_: FakeCt(shape=(128, 96, 96)),
            mesh_loader=lambda *_: (mesh, Path("syn")),
            skip_unavailable=True,
            allow_subletter_panel_px=True,
            log=lambda _m: None,
        )


def test_a_known_answer_target_is_never_skipped(tmp_path):
    firewall = fw.HoldoutFirewall()
    mesh = _plane_mesh(48.0)
    known, transfer = _ka_target(mesh), _syn_target("syn_transfer")

    def missing(target, _root):
        raise FileNotFoundError(f"no mesh for {target.name}")

    kw = {
        "data_root": tmp_path, "firewall": firewall, "roi_size": 64, "panel_px": 32, "block_px": 8, "edge_margin_vx": 2,
        "ct_opener": lambda *_: FakeCt(shape=(128, 96, 96)), "mesh_loader": missing, "skip_unavailable": True,
        "allow_subletter_panel_px": True, "log": lambda _m: None,
    }
    planned, skipped = bc.plan_targets([transfer], **kw)
    assert planned == [] and [s["target"] for s in skipped] == ["syn_transfer"]
    with pytest.raises(bc.PlanError, match="syn_known"):
        bc.plan_targets([transfer, known], **kw)


def test_a_mesh_grown_on_another_volume_is_refused():
    firewall = fw.HoldoutFirewall()
    t = _syn_target()
    grown = {"target_volume": "00000000000000-surface-m7-L0.zarr", "vc_gsfs_params": {"normal_grid_path": "/x/vesuvius-challenge-open-data/PHercSYNTH/rep/n.normal-grids"}}
    assert bc.check_mesh_provenance(t, _plane_mesh(48.0, meta=grown), firewall) == {
        "status": "matches_target", "mesh_target_volume": grown["target_volume"], "mesh_scroll": "PHercSYNTH",
    }
    assert bc.check_mesh_provenance(t, _plane_mesh(48.0), firewall)["status"] == "not_recorded"
    with pytest.raises(bc.TargetIntegrityError, match="grown on volume 11111111111111"):
        bc.check_mesh_provenance(t, _plane_mesh(48.0, meta={"target_volume": "11111111111111-surface.zarr"}), firewall)
    other_scroll = {"vc_gsfs_params": {"normal_grid_path": "/x/vesuvius-challenge-open-data/PHercOTHER/rep/n.normal-grids"}}
    with pytest.raises(bc.TargetIntegrityError, match="grown on PHercOTHER"):
        bc.plan_target(t, _plane_mesh(48.0, meta=other_scroll), firewall=firewall, **PLAN_KW)


def test_a_centre_far_from_the_surface_is_refused():
    firewall = fw.HoldoutFirewall()
    mesh = _plane_mesh(48.0)
    far = (48 + 140, 48, 48)
    kw = {**PLAN_KW, "ct_shape_zyx": (256, 96, 96)}
    with pytest.raises(bc.TargetIntegrityError, match="limit 128"):
        bc.plan_target(replace(_ka_target(mesh), center_zyx=far), mesh, firewall=firewall, **kw)
    transfer = replace(_syn_target(), center_zyx=far)
    with pytest.raises(bc.PlanError, match="limit 128") as exc:
        bc.plan_target(transfer, mesh, firewall=firewall, **kw)
    assert not isinstance(exc.value, bc.TargetIntegrityError)
    plan = bc.plan_target(transfer, mesh, firewall=firewall, max_snap_vx=200, **kw)
    assert plan.snap_distance_vx == pytest.approx(140.0)


# ------------------------------------------------------------------------------------------
# Geometry and recto sign
# ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("recto_sign", [1, -1])
def test_slabs_sample_the_right_depths_and_follow_the_recto_sign(recto_sign):
    z0 = 48
    mesh = _plane_mesh(float(z0))
    patch = tifxyz.pixel_surface(mesh, (20, 52), (20, 52), normal_convention="row_cross_col", pixel_convention="center")
    np.testing.assert_allclose(patch.normals[:, patch.valid], np.array([[0.0], [0.0], [-1.0]]) * np.ones((1, int(patch.valid.sum()))))
    vol = _layered_ct(z0).astype(np.float32) / 255.0
    got = {}
    for slab in bc.SLABS:
        values, covered = bc.sample_slab(
            vol, patch.points, patch.normals, patch.valid, slab, recto_sign=recto_sign, pitch_um=PITCH, roi_origin_zyx=(0, 0, 0)
        )
        assert covered.all()
        got[slab.name] = values
    np.testing.assert_allclose(got["recto_0um"], 230 / 255, atol=1e-6)
    if recto_sign == -1:  # n_recto = +z: the verso layer sits 7 voxels below, the next wrap 12 above
        np.testing.assert_allclose(got["verso_bleed_m28um"], 128 / 255, atol=1e-6)
        np.testing.assert_allclose(got["wrap_bleed_p48um"], 77 / 255, atol=1e-6)
    else:  # flipped: both bleed slabs look at the empty side
        np.testing.assert_allclose(got["verso_bleed_m28um"], 0.0, atol=1e-6)
        np.testing.assert_allclose(got["wrap_bleed_p48um"], 0.0, atol=1e-6)


def test_slab_shifts_match_the_stage1_evaluator():
    recto, verso, wrap = bc.SLABS
    assert bc.slab_shifts_um(recto, 1) == [-16.0, -8.0, 0.0, 8.0, 16.0]
    assert bc.slab_shifts_um(verso, 1) == [-32.0, -28.0, -24.0]
    assert bc.slab_shifts_um(wrap, -1) == [-64.0, -56.0, -48.0, -40.0, -32.0]
    assert bc.slab_shifts_um(verso, -1, base_shift_um=4.0) == [28.0, 32.0, 36.0]
    with pytest.raises(ValueError):
        bc.slab_shifts_um(recto, 0)


def test_coverage_excludes_taps_outside_the_roi_margin():
    mesh = _plane_mesh(48.0)
    patch = tifxyz.pixel_surface(mesh, (0, 70), (0, 70), normal_convention="row_cross_col", pixel_convention="center")
    cover = bc.slab_coverage(
        patch.points, patch.normals, patch.valid, bc.SLABS[2], recto_sign=-1, pitch_um=PITCH,
        roi_origin_zyx=(16, 16, 16), roi_shape_zyx=(64, 64, 64), edge_margin_vx=2,
    )
    xs = patch.points[0][cover]
    assert xs.min() >= 18 and xs.max() <= 16 + 63 - 2
    far = bc.slab_coverage(
        patch.points, patch.normals, patch.valid, bc.SLABS[2], recto_sign=-1, pitch_um=PITCH,
        roi_origin_zyx=(0, 0, 0), roi_shape_zyx=(58, 96, 96),
    )
    assert not far.any()  # the +48 um taps reach z = 64 > 57


def test_choose_window_picks_the_nearest_fully_covered_square():
    cover = np.ones((40, 40), dtype=bool)
    cover[18:22, :] = False  # a band no window may cross
    assert bc.choose_window(cover, 16, (30.0, 20.0)) == (22, 12)
    assert bc.choose_window(cover, 16, (5.0, 5.0)) == (0, 0)
    r, c = bc.choose_window(cover, 16, (19.0, 20.0))
    assert cover[r : r + 16, c : c + 16].all()
    assert bc.choose_window(cover, 20, (10.0, 10.0)) is None
    assert bc.choose_window(cover, 41, (10.0, 10.0)) is None


def test_plan_snaps_a_centre_off_the_sheet_and_keeps_one_window_for_all_slabs():
    firewall = fw.HoldoutFirewall()
    mesh = _plane_mesh(48.0)
    target = replace(_syn_target(), center_zyx=(80, 48, 48))  # 32 voxels off the sheet
    plan = bc.plan_target(target, mesh, firewall=firewall, recto_sign_override=-1, **PLAN_KW)
    assert plan.center_zyx[0] == pytest.approx(48.0) and plan.snap_distance_vx == pytest.approx(32.0)
    assert any("centre moved" in w for w in plan.warnings)
    assert plan.panel_px == 32 and plan.points.shape == (3, 32, 32)
    # The override agrees with every decisive witness of a flat sheet, so the sign is consistent.
    assert plan.recto_sign == -1 and plan.recto_sign_source == "override" and plan.recto_sign_status == "consistent"
    assert plan.firewall["gp_volume"] is False and plan.firewall["sealed_check"] == "passed"
    near = bc.plan_target(replace(_syn_target(), center_zyx=(60, 48, 48)), mesh, firewall=firewall, **PLAN_KW)
    assert near.center_zyx[0] == pytest.approx(60.0)  # within the 24-voxel tolerance: kept as given
    assert near.recto_sign_source == "geometric_witness_whole_mesh" and near.recto_sign_status == "consistent"


def test_the_window_holds_every_tap_under_either_sign_at_the_margin():
    firewall = fw.HoldoutFirewall()
    mesh = _plane_mesh(48.0, n=40, x0=0.0, y0=0.0, stride=3.0)
    kw = {**PLAN_KW, "edge_margin_vx": 6, "ct_shape_zyx": (128, 128, 128)}
    plan = bc.plan_target(_syn_target(), mesh, firewall=firewall, **kw)
    for slab in bc.SLABS:
        for sign in (1, -1):
            for shift in bc.slab_shifts_um(slab, sign):
                coords = bc._tap_coords(plan.points, plan.normals, shift, PITCH, plan.roi_origin_zyx)
                assert bc._inside(coords, (64, 64, 64), 6).all()


def test_the_window_stays_on_the_sheet_nearest_the_centre():
    firewall = fw.HoldoutFirewall()
    mesh = _two_sheet_mesh()
    target = replace(_syn_target(), center_zyx=(40, 46, 26))
    plan = bc.plan_target(target, mesh, firewall=firewall, recto_sign_override=-1, **PLAN_KW)
    pz = plan.patch_points[2]
    assert np.isclose(pz, 52.0).any()  # sheet B lies inside the rendered patch
    assert np.allclose(pz[plan.cover], 40.0)  # but no covered pixel is on it
    assert np.allclose(plan.points[2], 40.0) and plan.panel_px == 32


def test_recto_sign_status_flags_any_decisive_disagreement():
    agree = _witness(1, 0.8, 1, 0.7, 40)
    assert bc.classify_recto_sign(1, agree, agree) == ("consistent", [])
    status, notes = bc.classify_recto_sign(1, agree, _witness(-1, 0.3))
    assert status == "contested" and notes[0].startswith("local radial")
    status, notes = bc.classify_recto_sign(1, _witness(1, 0.8, -1, 0.2, 50), agree)
    assert status == "contested" and notes[0].startswith("whole-mesh curvature")
    assert bc.classify_recto_sign(1, agree, _witness(-1, 0.48))[0] == "consistent"  # not decisive
    assert bc.classify_recto_sign(1, agree, None) == ("contested", ["local witness unavailable"])


def test_plan_refuses_a_local_radial_witness_against_the_whole_mesh_sign(monkeypatch):
    firewall = fw.HoldoutFirewall()
    mesh = _plane_mesh(48.0)
    calls: list[tuple[int, int]] = []

    def conflicting(m, *, volume_shape_zyx=None):
        calls.append(m.grid_shape)
        return _witness(1, 0.9) if len(calls) == 1 else _witness(-1, 0.2)

    monkeypatch.setattr(bc.oa, "compute_mesh_geometric_inward_witness", conflicting)
    with pytest.raises(bc.PlanError, match="--recto-sign syn_plane="):
        bc.plan_target(_syn_target(), mesh, firewall=firewall, **PLAN_KW)
    calls.clear()
    # An override settles the sign but not the dispute: the target stays contested.
    plan = bc.plan_target(_syn_target(), mesh, firewall=firewall, recto_sign_override=-1, **PLAN_KW)
    assert plan.recto_sign == -1 and plan.recto_sign_source == "override" and plan.recto_sign_status == "contested"
    assert plan.recto_sign_notes == ["whole-mesh radial witness says +1 (inward fraction 0.9)"]

    def curvature_disagrees(m, *, volume_shape_zyx=None):
        return _witness(-1, 0.1, 1, 0.9, 30)

    monkeypatch.setattr(bc.oa, "compute_mesh_geometric_inward_witness", curvature_disagrees)
    plan = bc.plan_target(_syn_target(), mesh, firewall=firewall, **PLAN_KW)
    assert plan.recto_sign == -1 and plan.recto_sign_status == "contested" and len(plan.recto_sign_notes) == 2
    assert any("contested" in w for w in plan.warnings)


# ------------------------------------------------------------------------------------------
# Panels, pack and key
# ------------------------------------------------------------------------------------------


def test_panel_scale_defaults_and_subletter_guard(tmp_path):
    assert bc.MIN_LEGIBLE_PANEL_PX == 512
    assert bc.DEFAULT_PANEL_PX == 512
    assert bc.DEFAULT_ROI_SIZE == 640
    assert bc.DEFAULT_DISPLAY_SCALE == 1
    assert bc.CONTROL_KIND == "control_seamless_null"
    assert "control_tile_shuffled" in bc.BANNED_CONTROL_KINDS

    firewall = fw.HoldoutFirewall()
    mesh = _plane_mesh(48.0)
    t = _syn_target()
    ct = FakeCt(_layered_ct(48, textured=True))
    sub_plan_kw = {k: v for k, v in PLAN_KW.items() if k != "allow_subletter_panel_px"}
    with pytest.raises(ValueError, match="MIN_LEGIBLE_PANEL_PX=512"):
        bc.plan_target(t, mesh, firewall=firewall, **{**sub_plan_kw, "panel_px": 128, "block_px": 32})
    with pytest.raises(ValueError, match="MIN_LEGIBLE_PANEL_PX=512"):
        bc.plan_targets(
            [t],
            data_root=tmp_path,
            firewall=firewall,
            roi_size=256,
            panel_px=128,
            block_px=32,
            ct_opener=lambda *_: ct,
            mesh_loader=lambda *_: (mesh, tmp_path / "mesh"),
            log=lambda _m: None,
        )
    with pytest.raises(ValueError, match="MIN_LEGIBLE_PANEL_PX=512"):
        bc.render_blind_pack(
            [StubArm("cand")],
            [t],
            pack_id="subletter",
            **{**_render_kw(tmp_path, ct, mesh), "panel_px": 128, "allow_subletter_panel_px": False},
        )
    assert ct.reads == []

    cli = _cli()
    import argparse

    p_plan = argparse.ArgumentParser()
    cli._add_target_options(p_plan)
    ns_plan = p_plan.parse_args([])
    assert ns_plan.roi_size == 640
    assert ns_plan.panel_px == 512
    assert ns_plan.allow_subletter_panel_px is False

    # Verify render parser defaults end-to-end (including --display-scale == 1).
    sub_parser = argparse.ArgumentParser()
    cli._add_target_options(sub_parser)
    sub_parser.add_argument("--display-scale", type=int, default=bc.DEFAULT_DISPLAY_SCALE)
    ns_render = sub_parser.parse_args([])
    assert (ns_render.roi_size, ns_render.panel_px, ns_render.display_scale) == (640, 512, 1)


def test_tile_shuffled_controls_are_banned_and_seamless_null_flagging():
    img = (np.arange(64 * 64).reshape(64, 64) % 251).astype(np.uint8)
    with pytest.raises(ValueError, match="banned"):
        bc.derange_tiles(img, 16, np.random.default_rng(5))

    plan = types.SimpleNamespace(target=_syn_target())
    recto = np.zeros((32, 32), dtype=np.float32)
    recto[10:14, 2:30] = 0.9
    zeros = np.zeros_like(recto)

    banned_maps = {s.name: recto if s.name == bc.RECTO_SLAB else zeros for s in bc.SLABS}
    banned_maps["control_tile_shuffled"] = zeros
    with pytest.raises(ValueError, match="banned"):
        bc.build_target_panels("cand", plan, banned_maps, display_scale=1)
    with pytest.raises(ValueError, match="banned"):
        bc.build_target_panels(
            "cand",
            plan,
            {**{s.name: zeros for s in bc.SLABS}, bc.CONTROL_KIND: zeros},
            display_scale=1,
            control_method="control_tile_shuffled",
        )

    for ctrl, identical in ((recto.copy(), True), (zeros, False)):
        maps = {
            **{s.name: recto if s.name == bc.RECTO_SLAB else zeros for s in bc.SLABS},
            bc.CONTROL_KIND: ctrl,
        }
        panels = bc.build_target_panels("cand", plan, maps, display_scale=1)
        control = next(p for p in panels if p.kind == bc.CONTROL_KIND)
        assert control.control_method == bc.DEFAULT_CONTROL_METHOD
        assert control.control_identical_to_source is identical
        assert control.float_map is not None and np.array_equal(control.float_map, ctrl)


def test_per_slot_reader_cap_enforced(tmp_path):
    panels = [
        bc.Panel(
            uid=f"arm__tgt__{s.name}",
            arm="arm",
            target="tgt",
            group=bc.TRANSFER_LOWER23,
            kind=s.name,
            native_u8=np.zeros((128, 128), np.uint8),
            display_u8=np.zeros((128, 128), np.uint8),
        )
        for s in bc.SLABS
    ]
    single_slot_png_bytes = sum(len(bc._png_bytes(p.display_u8)) for p in panels)
    # Cap larger than one slot (with README/PROMPT/template overhead) but smaller than 2x slots: succeeds!
    per_slot_cap = single_slot_png_bytes + 16_000
    assert per_slot_cap < single_slot_png_bytes * 2
    res = bc.write_blind_pack(
        panels,
        pack_id="perslot_ok",
        readers_root=tmp_path / "readers",
        key_dir=tmp_path / "keys" / "perslot_ok",
        reader_slots=("reader_a", "reader_b"),
        rng=np.random.default_rng(0),
        panel_mm={"tgt": 4.8},
        key_extra={},
        max_reader_bytes=per_slot_cap,
    )
    assert res["reader_bytes"] > per_slot_cap
    assert all(b <= per_slot_cap for b in res["reader_slot_bytes"].values())
    # Cap smaller than a single slot is refused before writing.
    with pytest.raises(ValueError, match="per-slot cap"):
        bc.write_blind_pack(
            panels,
            pack_id="perslot_too_big",
            readers_root=tmp_path / "readers",
            key_dir=tmp_path / "keys" / "perslot_too_big",
            reader_slots=("reader_a", "reader_b"),
            rng=np.random.default_rng(0),
            panel_mm={"tgt": 4.8},
            key_extra={},
            max_reader_bytes=single_slot_png_bytes - 1,
        )


def test_linear_u8_and_display_helpers():
    p = np.array([[-0.2, 0.0, 0.5], [1.0, 1.7, np.nan]], dtype=np.float32)
    assert bc.to_linear_u8(p).tolist() == [[0, 0, 128], [255, 255, 0]]
    img = np.arange(6, dtype=np.uint8).reshape(2, 3)
    assert bc.upscale_nearest(img, 2).shape == (4, 6)
    assert bc.apply_display_flip(img, "vertical").tolist() == [[3, 4, 5], [0, 1, 2]]
    assert bc.apply_display_flip(img, "both").tolist() == [[5, 4, 3], [2, 1, 0]]


@pytest.fixture
def pack(tmp_path):
    ct = FakeCt(_layered_ct(48, textured=True))
    mesh = _plane_mesh(48.0)
    targets = [_ka_target(mesh, "syn_a"), _syn_target("syn_b", bc.TRANSFER_LOWER23)]
    arms = [StubArm("cand"), StubArmT("arm_t", gain=0.5)]
    kw = _render_kw(tmp_path, ct, mesh, recto_sign_overrides={"syn_a": -1, "syn_b": -1})
    result = bc.render_blind_pack(arms, targets, pack_id="pack1", **kw)
    return tmp_path, result, ct


def test_pack_layout_key_integrity_and_blindness(pack):
    tmp_path, result, ct = pack
    key = json.loads(Path(result["key_path"]).read_text(encoding="utf-8"))
    readers_root = Path(result["readers_root"])
    assert key["schema"] == bc.KEY_SCHEMA and key["panel_count"] == 2 * 2 * 4 == result["panel_count"]
    assert key["counts_by_kind"] == {k: 4 for k in bc.PANEL_KINDS}
    assert len(ct.reads) == 2 and all(hi[0] - lo[0] == 64 for lo, hi in ct.reads)
    assert not Path(result["key_dir"]).resolve().is_relative_to(Path(tmp_path / "readers").resolve())
    assert not list(tmp_path.rglob("*" + bc.STAGING_SUFFIX))  # staged folders were renamed into place
    reader_files = [f for f in readers_root.rglob("*") if f.is_file()]
    assert {f.name for f in reader_files if f.suffix != ".png"} == {"README.txt", "PROMPT.txt", "verdict_template.json"}
    secret_words = {"cand", "arm_t", "syn_a", "syn_b", "PHercSYNTH", *bc.PANEL_KINDS, *bc.TARGET_GROUPS}
    for f in reader_files:
        if f.suffix != ".png":
            text = f.read_text(encoding="utf-8")
            assert not any(w.lower() in text.lower() for w in secret_words), f
    assert len({f.stat().st_size for f in reader_files if f.suffix == ".png"}) == 1  # stored PNGs: size says nothing
    assert key["panel_display_px"] == [64, 64]
    orders = {}
    for slot in ("reader_a", "reader_b"):
        mapping = key["readers"][slot]["panels"]
        assert len(mapping) == 16
        orders[slot] = [mapping[pid]["uid"] for pid in sorted(mapping)]
        for pid, info in mapping.items():
            png = readers_root / slot / "panels" / f"{pid}.png"
            assert bc._sha256_bytes(png.read_bytes()) == info["png_sha256"] == key["panels"][info["uid"]]["png_sha256"]
            with Image.open(png) as im:
                assert im.mode == "L" and im.size == (64, 64) and not getattr(im, "text", {})
        template = json.loads((readers_root / slot / "verdict_template.json").read_text(encoding="utf-8"))
        assert sorted(template["panels"]) == sorted(mapping) and template["schema"] == bc.VERDICT_SCHEMA
        assert template["assignment_id"] == key["readers"][slot]["assignment_id"] and len(template["assignment_id"]) == 16
    assert key["readers"]["reader_a"]["assignment_id"] != key["readers"]["reader_b"]["assignment_id"]
    assert orders["reader_a"] != orders["reader_b"] and sorted(orders["reader_a"]) == sorted(orders["reader_b"])
    # The seamless null control is continuous (Z-reversed volume projection) with zero tile-shuffle metadata.
    by_uid = {info["uid"]: pid for pid, info in key["readers"]["reader_a"]["panels"].items()}
    recto = np.asarray(Image.open(readers_root / "reader_a" / "panels" / f"{by_uid['cand__syn_a__recto_0um']}.png"))
    ctrl = np.asarray(Image.open(readers_root / "reader_a" / "panels" / f"{by_uid['cand__syn_a__control_seamless_null']}.png"))
    assert ctrl.shape == recto.shape and not np.array_equal(recto, ctrl)
    entry = key["panels"]["cand__syn_a__control_seamless_null"]
    assert entry["control_method"] == bc.DEFAULT_CONTROL_METHOD
    assert "shuffle_block_px" not in entry and "shuffle_source_tile_per_place" not in entry
    assert entry["control_identical_to_source"] is False
    ctrl_fmap = np.load(Path(result["key_dir"]) / entry["float_map"])
    np.testing.assert_allclose(ctrl_fmap, 0.0, atol=1e-6)
    # Float maps and contact sheets stay with the key; the stub arms' slab values come through exactly.
    verso = np.load(Path(result["key_dir"]) / key["panels"]["cand__syn_a__verso_bleed_m28um"]["float_map"])
    np.testing.assert_allclose(verso, 128 / 255, atol=1e-6)
    wrap_t = np.load(Path(result["key_dir"]) / key["panels"]["arm_t__syn_b__wrap_bleed_p48um"]["float_map"])
    np.testing.assert_allclose(wrap_t, 0.5 * 77 / 255, atol=1e-6)
    assert (Path(result["key_dir"]) / "contact_sheets" / "syn_a.png").is_file()
    receipt = json.loads(Path(result["receipt_path"]).read_text(encoding="utf-8"))
    assert receipt["schema"] == bc.RECEIPT_SCHEMA and receipt["seed"] == 123 and len(receipt["timings"]) == 4
    rec_a = receipt["targets"]["syn_a"]
    assert rec_a["recto_sign_source"] == "override" and rec_a["recto_sign_status"] == "consistent"
    assert rec_a["recto_sign_notes"] == [] and rec_a["witness_whole_mesh"]["sign_geom"] == -1 and rec_a["witness_local"]
    assert rec_a["mesh_provenance"]["status"] == "not_recorded" and rec_a["edge_margin_vx"] == 2
    assert key["targets"]["syn_a"]["firewall"]["sealed_check"] == "passed"
    assert key["targets"]["syn_a"]["firewall"]["ct_source_url"] == SYN_URL
    assert key["targets"]["syn_a"]["recto_sign_status"] == "consistent"
    assert key["arms"]["arm_t"]["incumbent"] is True
    assert key["settings"]["edge_margin_vx"] == 2 and key["settings"]["edge_margin_vx_requested"] == 2


def test_pack_is_never_overwritten(pack):
    tmp_path, _, _ = pack
    kw = {"data_root": tmp_path, "readers_root": tmp_path / "readers", "key_root": tmp_path / "keys", "log": lambda _m: None}
    with pytest.raises(FileExistsError):
        bc.render_blind_pack([StubArm("cand")], [_syn_target()], pack_id="pack1", **kw)
    (tmp_path / "keys" / ("pack2" + bc.STAGING_SUFFIX)).mkdir(parents=True)
    with pytest.raises(FileExistsError, match="failed earlier attempt"):
        bc.render_blind_pack([StubArm("cand")], [_syn_target()], pack_id="pack2", **kw)


def test_the_edge_margin_covers_the_shell_a_checkpoint_never_writes(tmp_path):
    ct = FakeCt(_layered_ct(48, textured=True))
    mesh = _plane_mesh(48.0, n=40, x0=0.0, y0=0.0, stride=3.0)
    arms = [StubArm("cand", context_margin_vx=6), StubArm("other")]
    result = bc.render_blind_pack(arms, [_syn_target()], pack_id="margin", **_render_kw(tmp_path, ct, mesh))
    key = json.loads(Path(result["key_path"]).read_text(encoding="utf-8"))
    assert key["settings"]["edge_margin_vx_requested"] == 2 and key["settings"]["edge_margin_vx"] == 6
    assert key["settings"]["arm_context_margins_vx"] == {"cand": 6, "other": 0}
    assert key["targets"]["syn_plane"]["edge_margin_vx"] == 6


def test_every_target_gets_one_panel_size(tmp_path):
    ct = FakeCt(_layered_ct(48, textured=True))
    meshes = {"syn_big": _plane_mesh(48.0), "syn_small": _plane_mesh(48.0, x0=34.0, y0=34.0, n=8)}
    targets = [_syn_target("syn_big"), _syn_target("syn_small")]
    result = bc.render_blind_pack([StubArm("cand")], targets, pack_id="sizes", **_render_kw(tmp_path, ct, meshes))
    key = json.loads(Path(result["key_path"]).read_text(encoding="utf-8"))
    assert {rec["panel_px"] for rec in key["targets"].values()} == {24}
    assert any("panel set to 24 px (from 32)" in w for w in key["targets"]["syn_big"]["warnings"])
    assert any("panel shrunk from 32 to 24" in w for w in key["targets"]["syn_small"]["warnings"])
    pngs = list(Path(result["readers_root"]).rglob("*.png"))
    assert len(pngs) == 2 * 8 and len({f.stat().st_size for f in pngs}) == 1 and key["panel_display_px"] == [48, 48]


def test_non_finite_predictions_are_refused(tmp_path):
    ct = FakeCt(_layered_ct(48, textured=True))
    kw = _render_kw(tmp_path, ct, _plane_mesh(48.0), recto_sign_overrides={"syn_plane": -1})
    with pytest.raises(RuntimeError, match="non-finite"):
        bc.render_blind_pack([NanArm("cand")], [_syn_target()], pack_id="nan", **kw)
    assert not (tmp_path / "readers").exists() and not (tmp_path / "keys").exists()


def test_a_failed_write_never_leaves_readers_without_a_key(tmp_path, monkeypatch):
    ct = FakeCt(_layered_ct(48, textured=True))
    kw = _render_kw(tmp_path, ct, _plane_mesh(48.0))

    def broken_sheet(*_a, **_k):
        raise OSError("disk full")

    monkeypatch.setattr(bc, "_contact_sheet", broken_sheet)
    with pytest.raises(OSError, match="disk full"):
        bc.render_blind_pack([StubArm("cand")], [_syn_target()], pack_id="broken", **kw)
    assert not (tmp_path / "readers").exists() or not any((tmp_path / "readers").iterdir())
    assert not (tmp_path / "keys" / "broken").exists() and (tmp_path / "keys" / ("broken" + bc.STAGING_SUFFIX)).is_dir()
    monkeypatch.undo()
    with pytest.raises(FileExistsError, match="failed earlier attempt"):
        bc.render_blind_pack([StubArm("cand")], [_syn_target()], pack_id="broken", **_render_kw(tmp_path, ct, _plane_mesh(48.0)))
    # A key that cannot be serialised refuses the pack before anything is written.
    panel = bc.Panel(
        uid="arm__tgt__recto_0um", arm="arm", target="tgt", group=bc.TRANSFER_LOWER23, kind="recto_0um",
        native_u8=np.zeros((8, 8), np.uint8), display_u8=np.zeros((8, 8), np.uint8),
    )
    with pytest.raises(TypeError, match="not JSON serialisable"):
        bc.write_blind_pack(
            [panel], pack_id="unserialisable", readers_root=tmp_path / "r3", key_dir=tmp_path / "k3",
            rng=np.random.default_rng(0), panel_mm={"tgt": 1.0}, key_extra={"bad": object()},
        )
    assert not list(tmp_path.glob("r3*")) and not list(tmp_path.glob("k3*"))


def test_names_that_would_unblind_a_reader_are_refused(tmp_path):
    assert bc.reader_text_leaks("Pack EMA_check", ["ema", "soup", "xx"]) == ["ema"]
    assert bc.reader_text_leaks("cinema", ["ema"]) == []
    base = {"data_root": tmp_path, "readers_root": tmp_path / "r", "key_root": tmp_path / "k", "log": lambda _m: None}
    with pytest.raises(ValueError, match="would show readers"):
        bc.render_blind_pack([StubArm("cand")], [_syn_target()], pack_id="cand_vs_baseline", **base)
    with pytest.raises(ValueError, match="would show readers"):
        bc.render_blind_pack([StubArm("cand")], [_syn_target()], pack_id="neutral", reader_slots=("PHercSYNTH",), **base)
    with pytest.raises(ValueError, match="would show readers"):  # the mesh folder name is a secret too
        bc.render_blind_pack([StubArm("cand")], [replace(_syn_target(), mesh="meshes/w44")], pack_id="neutral_w44", **base)
    assert not (tmp_path / "r").exists()
    panel = bc.Panel(
        uid="a__t__recto_0um", arm="a", target="t", group=bc.KNOWN_ANSWER, kind="recto_0um",
        native_u8=np.zeros((8, 8), np.uint8), display_u8=np.zeros((8, 8), np.uint8),
    )
    with pytest.raises(ValueError, match="would name"):
        bc.write_blind_pack(
            [panel], pack_id="PHercSECRET_pack", readers_root=tmp_path / "r2", key_dir=tmp_path / "k2",
            rng=np.random.default_rng(0), panel_mm={"t": 1.0}, key_extra={}, secret_tokens=["PHercSECRET"],
        )
    assert not list(tmp_path.glob("r2*")) and not list(tmp_path.glob("k2*"))


def test_key_folder_inside_the_readers_tree_is_refused(tmp_path):
    panel = bc.Panel(
        uid="a__t__recto_0um", arm="a", target="t", group=bc.KNOWN_ANSWER, kind="recto_0um",
        native_u8=np.zeros((8, 8), np.uint8), display_u8=np.zeros((8, 8), np.uint8),
    )
    with pytest.raises(ValueError, match="outside the readers tree"):
        bc.write_blind_pack(
            [panel], pack_id="p", readers_root=tmp_path, key_dir=tmp_path / "p_key",
            rng=np.random.default_rng(0), panel_mm={"t": 1.0}, key_extra={},
        )


# ------------------------------------------------------------------------------------------
# Arm T cache (torch-free: a stub stands in for ink3d_arm_t)
# ------------------------------------------------------------------------------------------


@pytest.fixture
def stub_arm_t(monkeypatch):
    built: list[float] = []

    class Predictor:
        def __init__(self, paths, *, device, pitch_um, four_way, ensemble_mode, s_stride, slab_batch_size, use_bf16):
            self.pitch_um = pitch_um
            built.append(pitch_um)

    def predict_volume_roi_arm_t(predictor, ct, *, crop_size, stride):
        # Fine-grained values (0.49999 and the like) that a float16 store would round.
        return (ct.astype(np.float64) / 255.0 * 0.49999 + 1e-5).astype(np.float32), {"total_tiles": 1}

    def provenance(path):
        name = Path(path).stem
        return name, hashlib.sha256(name.encode("utf-8")).hexdigest()

    stub = types.SimpleNamespace(
        assert_arm_t_checkpoint_provenance=provenance,
        ArmTPredictor=Predictor,
        predict_volume_roi_arm_t=predict_volume_roi_arm_t,
    )
    monkeypatch.setitem(sys.modules, "vesuvius_lab.ink3d_arm_t", stub)
    monkeypatch.setattr(vesuvius_lab, "ink3d_arm_t", stub, raising=False)
    return built


def test_arm_t_cache_hits_match_misses_and_one_predictor_is_held(tmp_path, stub_arm_t):
    paths = [tmp_path / "reader-v3.pth", tmp_path / "reader-v4.pth"]
    arm = bc.ArmTArm(paths, cache_dir=tmp_path / "cache")
    assert arm.name == "arm_t" and arm.incumbent
    rng = np.random.default_rng(3)
    ct1, ct2 = (rng.integers(0, 255, size=(32, 32, 32)).astype(np.uint8) for _ in range(2))
    cold = arm.predict(ct1, 9.362)
    warm = arm.predict(ct1, 9.362)
    expected = (ct1.astype(np.float64) / 255.0 * 0.49999 + 1e-5).astype(np.float32)
    assert cold.dtype == np.float32 and np.array_equal(cold, expected) and np.array_equal(warm, cold)
    arm.predict(ct2, 8.64)
    arm.predict(ct2, 8.64)
    arm.predict(ct1, 9.362)
    assert [e["hit"] for e in arm.cache_events] == [False, True, False, True, True]
    assert stub_arm_t == [9.362, 8.64] and arm.predictor_builds == 2  # one predictor at a time, rebuilt on a pitch change
    assert all(Path(e["cache"]).name.startswith(bc.ARM_T_CACHE_VERSION + "_") for e in arm.cache_events)
    desc = arm.describe()
    assert desc["inference"]["slab_batch_size"] == 16 and desc["inference"]["output_dtype"] == "float32"
    # A 32^3 ROI clamps the 256 crop: the arm ran, but not as the incumbent configuration.
    assert desc["incumbent_configuration"] is True and desc["incumbent"] is False and desc["clamped_crop_sizes"] == [32]
    assert desc["last_effective"] == {"crop_size": 32, "stride": 128, "crops": 1}
    other = bc.ArmTArm(paths, name="arm_t_batch8", slab_batch_size=8, cache_dir=tmp_path / "cache")
    assert other._cache_path(ct1, 9.362) != arm._cache_path(ct1, 9.362)


def test_arm_t_tile_count_matches_its_tiling():
    assert bc._tile_count(256, 256, 128) == 1
    assert bc._tile_count(100, 256, 128) == 1  # padded to the crop
    assert bc._tile_count(512, 256, 128) == 3
    assert bc._tile_count(520, 256, 128) == 4  # a last crop flush with the end


# ------------------------------------------------------------------------------------------
# Scoring
# ------------------------------------------------------------------------------------------


def _write_verdict(
    path: Path,
    key: dict,
    slot: str,
    rate,
    *,
    pack_id: str | None = None,
    assignment_id: str | None = None,
    family: str = "test",
    reader_id: str | None = None,
) -> Path:
    panels = {}
    for pid, info in key["readers"][slot]["panels"].items():
        score, sharp = rate(info)
        panels[pid] = {"score": score, "sharpness": sharp, "letters": "", "notes": ""}
    payload = {
        "schema": bc.VERDICT_SCHEMA,
        "pack_id": pack_id or key["pack_id"],
        "reader_slot": slot,
        "assignment_id": assignment_id or key["readers"][slot]["assignment_id"],
        "reader_id": reader_id if reader_id is not None else f"test-{slot}",
        "model_family": family,
        "panels": panels,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _rate_a(info):
    if info["kind"] == bc.RECTO_SLAB:
        return (3, 3) if info["arm"] == "cand" else (1, 1)
    if info["uid"] == "arm_t__syn_b__verso_bleed_m28um":
        return (None, None)
    return (0, 0)


def _rate_b(info):
    if info["kind"] == bc.RECTO_SLAB:
        return (2, 2) if info["arm"] == "cand" else (2, 1)
    if info["uid"] == "cand__syn_a__control_seamless_null":
        return (3, 1)
    return (0, 0)


def test_scorer_reports_arm_contrasts_controls_and_stop_rule_inputs(pack):
    tmp_path, result, _ = pack
    key = json.loads(Path(result["key_path"]).read_text(encoding="utf-8"))
    va = _write_verdict(tmp_path / "va.json", key, "reader_a", _rate_a, family="Claude")
    vb = _write_verdict(tmp_path / "vb.json", key, "reader_b", _rate_b, family="codex")
    report = bc.score_blind_pack(result["key_path"], [va, vb])
    assert report["schema"] == bc.SCORE_SCHEMA and report["arms"] == ["arm_t", "cand"] and report["baseline_arm"] == "arm_t"
    assert report["missing_slots"] == [] and report["readers_supplied"] == ["reader_a", "reader_b"]
    assert report["model_families"] == {"reader_a": "claude", "reader_b": "codex"}
    assert report["distinct_model_families"] == ["claude", "codex"] and report["skipped_targets"] == []
    assert "seamless" in report["controls_note"].lower()
    ra, rb = report["readers"]
    assert ra["assignment_id_checked"] is True
    assert len(ra["missing_panels"]) == 1 and rb["missing_panels"] == []
    assert ra["summary"]["by_arm_kind"]["cand"]["recto_0um"] == {
        "n": 2, "targets_in_pack": ["syn_a", "syn_b"],
        "n_scored": 2, "score_mean": 3.0, "score_targets": ["syn_a", "syn_b"],
        "n_sharpness_rated": 2, "sharpness_mean": 3.0, "sharpness_targets": ["syn_a", "syn_b"],
    }
    verso_t = ra["summary"]["by_arm_kind"]["arm_t"]["verso_bleed_m28um"]
    assert verso_t["targets_in_pack"] == ["syn_a", "syn_b"] and verso_t["score_targets"] == ["syn_a"]  # syn_b was not rated
    contrast = ra["summary"]["recto_vs_bleed"]
    assert contrast["cand"]["all"]["score"] == {
        "sign_status": "consistent", "n_targets": 2, "targets": ["syn_a", "syn_b"],
        "mean_recto_minus_bleed": 3.0, "recto_higher": 2, "ties": 0, "bleed_higher": 0,
    }
    assert contrast["arm_t"]["all"]["score"]["mean_recto_minus_bleed"] == 1.0  # syn_b's unrated verso panel just drops out
    assert rb["summary"]["controls"]["cand"] == {
        "n": 2, "n_excluded_identical_to_source": 0, "n_scored": 2, "n_sharpness_rated": 2,
        "score_ge2": 1, "score_3": 1, "sharpness_ge2": 0, "sharpness_3": 0,
    }
    pair = ra["summary"]["paired_recto"]["arm_t_vs_cand"]["all"]["sharpness"]
    assert pair == {"n_matched": 2, "matched_targets": ["syn_a", "syn_b"], "mean_diff": -2.0, "a_better": 0, "ties": 0, "b_better": 2}
    stop = report["stop_rule_inputs"]
    assert stop["baseline_arm"] == "arm_t" and stop["baseline_source"] == "incumbent_arm_t" and "not made here" in stop["decision"]
    assert stop["readers_expected"] == ["reader_a", "reader_b"] and stop["missing_slots"] == []
    assert stop["distinct_model_families"] == ["claude", "codex"]
    cand = stop["arms"]["cand"]
    assert cand["all"]["targets_in_pack"] == ["syn_a", "syn_b"]
    assert cand["all"]["recto_sharpness_minus_baseline"]["reader_a"]["mean_diff"] == 2.0
    assert cand["all"]["recto_sharpness_minus_baseline"]["reader_b"]["mean_diff"] == 1.0
    assert cand["all"]["readers_rating_every_target"] == {"sharpness": ["reader_a", "reader_b"], "score": ["reader_a", "reader_b"]}
    assert cand[bc.KNOWN_ANSWER]["targets_in_pack"] == ["syn_a"]
    assert "every_reader_sharper" not in cand["all"]


def test_scorer_names_missing_readers_and_skipped_targets_and_leaves_contested_targets_out_of_bleed_tables(pack):
    tmp_path, result, _ = pack
    key = json.loads(Path(result["key_path"]).read_text(encoding="utf-8"))
    va = _write_verdict(tmp_path / "va.json", key, "reader_a", _rate_a)
    one = bc.score_blind_pack(result["key_path"], [va])
    assert one["missing_slots"] == ["reader_b"] and one["stop_rule_inputs"]["missing_slots"] == ["reader_b"]
    assert bc.score_blind_pack(result["key_path"], [va], baseline_arm="cand")["stop_rule_inputs"]["baseline_source"] == "given"
    key["targets"]["syn_b"]["recto_sign_status"] = "contested"
    key["skipped_targets"] = [{"target": "syn_c", "group": bc.TRANSFER_LOWER23, "reason": "no mesh"}]
    contested_key = tmp_path / "contested_key.json"
    contested_key.write_text(json.dumps(key), encoding="utf-8")
    report = bc.score_blind_pack(contested_key, [va])
    assert report["skipped_targets"][0]["target"] == "syn_c" and report["stop_rule_inputs"]["skipped_targets"][0]["target"] == "syn_c"
    summary = report["readers"][0]["summary"]
    assert summary["bleed_tables_leave_out_targets"] == ["syn_b"]
    assert summary["by_arm_kind"]["cand"]["verso_bleed_m28um"]["targets_in_pack"] == ["syn_a"]
    assert summary["by_arm_kind"]["cand"]["recto_0um"]["targets_in_pack"] == ["syn_a", "syn_b"]
    # A wrong sign samples other depths, so the contested target leaves the pooled contrast too.
    assert summary["recto_vs_bleed"]["cand"]["all"]["score"]["targets"] == ["syn_a"]
    assert summary["recto_vs_bleed_contested_sign_conditional"]["cand"]["score"]["targets"] == ["syn_b"]
    del key["arms"]["arm_t"]["incumbent"]
    no_incumbent = tmp_path / "no_incumbent_key.json"
    no_incumbent.write_text(json.dumps(key), encoding="utf-8")
    assert bc.score_blind_pack(no_incumbent, [va])["stop_rule_inputs"] is None


def test_scorer_refuses_bad_verdicts_and_unbound_keys(pack):
    tmp_path, result, _ = pack
    key = json.loads(Path(result["key_path"]).read_text(encoding="utf-8"))
    bad = _write_verdict(tmp_path / "bad.json", key, "reader_a", lambda info: (4, 0))
    with pytest.raises(ValueError, match="integer 0-3"):
        bc.score_blind_pack(result["key_path"], [bad])
    other = _write_verdict(tmp_path / "other.json", key, "reader_a", lambda info: (0, 0), pack_id="another")
    with pytest.raises(ValueError, match="pack_id"):
        bc.score_blind_pack(result["key_path"], [other])
    swapped = _write_verdict(
        tmp_path / "swapped.json", key, "reader_a", lambda info: (0, 0), assignment_id=key["readers"]["reader_b"]["assignment_id"]
    )
    with pytest.raises(ValueError, match="assignment_id"):
        bc.score_blind_pack(result["key_path"], [swapped])
    placeholder = _write_verdict(
        tmp_path / "placeholder.json", key, "reader_a", lambda info: (0, 0), family="REPLACE_WITH_claude_OR_codex_OR_gemini"
    )
    with pytest.raises(ValueError, match="model_family is not filled in"):
        bc.score_blind_pack(result["key_path"], [placeholder])
    anonymous = _write_verdict(tmp_path / "anonymous.json", key, "reader_a", lambda info: (0, 0), reader_id="")
    with pytest.raises(ValueError, match="reader_id is not filled in"):
        bc.score_blind_pack(result["key_path"], [anonymous])
    ok = _write_verdict(tmp_path / "ok.json", key, "reader_a", lambda info: (0, 0))
    with pytest.raises(ValueError, match="given twice"):
        bc.score_blind_pack(result["key_path"], [ok, ok])
    with pytest.raises(ValueError, match="baseline arm"):
        bc.score_blind_pack(result["key_path"], [ok], baseline_arm="nope")
    wrong_schema = tmp_path / "wrong_schema.json"
    wrong_schema.write_text(json.dumps({**json.loads(ok.read_text(encoding="utf-8")), "schema": "x"}), encoding="utf-8")
    with pytest.raises(ValueError, match="verdict"):
        bc.score_blind_pack(result["key_path"], [wrong_schema])
    with pytest.raises(ValueError, match="at least one verdict"):
        bc.score_blind_pack(result["key_path"], [])
    old = tmp_path / "v1_key.json"
    old.write_text(json.dumps({**key, "schema": "vesuvius_ink3d_blind_check_key/v1"}), encoding="utf-8")
    with pytest.raises(ValueError, match="render a new pack"):
        bc.score_blind_pack(old, [ok])
    unbound = json.loads(json.dumps(key))
    unbound["readers"]["reader_a"]["assignment_id"] = None
    unbound_path = tmp_path / "unbound_key.json"
    unbound_path.write_text(json.dumps(unbound), encoding="utf-8")
    with pytest.raises(ValueError, match="no assignment id"):
        bc.score_blind_pack(unbound_path, [ok])
    banned = json.loads(json.dumps(key))
    first_uid = next(iter(banned["panels"]))
    banned["panels"][first_uid]["kind"] = "control_tile_shuffled"
    banned_path = tmp_path / "banned_ctrl_key.json"
    banned_path.write_text(json.dumps(banned), encoding="utf-8")
    with pytest.raises(ValueError, match="banned control kind"):
        bc.score_blind_pack(banned_path, [ok])


# ------------------------------------------------------------------------------------------
# Checkpoint guard and CLI
# ------------------------------------------------------------------------------------------


def test_banned_checkpoints_are_refused_before_loading(tmp_path):
    bad = tmp_path / "argus_v2_step800_paired_face.pth"
    bad.write_bytes(b"not a checkpoint")
    with pytest.raises(fw.HoldoutViolationError, match="BANNED"):
        bc.PairedFaceArm(bad)
    with pytest.raises(fw.HoldoutViolationError, match="BANNED .* SHA"):
        bc.assert_checkpoint_not_banned(tmp_path / "ok.pth", next(iter(fw.BANNED_150K_CHECKPOINT_SHAS)))


def _cli():
    spec = importlib.util.spec_from_file_location("render_ink3d_blind_check", REPO_ROOT / "scripts" / "render_ink3d_blind_check.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_cli_lists_targets_and_scores_a_pack(pack, capsys):
    tmp_path, result, _ = pack
    cli = _cli()
    assert cli.main(["targets"]) == 0
    assert "PHerc0846B_apanta" in capsys.readouterr().out
    key = json.loads(Path(result["key_path"]).read_text(encoding="utf-8"))
    verdict = _write_verdict(tmp_path / "v.json", key, "reader_a", lambda info: (1, 1))
    out = tmp_path / "score.json"
    assert cli.main(["score", "--key", result["key_path"], "--verdict", str(verdict), "--out", str(out)]) == 0
    scored = json.loads(out.read_text(encoding="utf-8"))
    assert scored["schema"] == bc.SCORE_SCHEMA and scored["missing_slots"] == ["reader_b"]
    with pytest.raises(SystemExit):
        cli.main(["score", "--key", result["key_path"], "--verdict", str(verdict), "--out", str(out)])


def test_cli_render_checks_the_pack_before_loading_any_checkpoint(tmp_path, monkeypatch):
    cli = _cli()
    monkeypatch.setattr(cli, "_data_root", lambda _arg: tmp_path)
    loaded = []
    monkeypatch.setattr(cli, "_build_arms", lambda *_a: loaded.append(1) or [])
    (tmp_path / "readers" / "taken").mkdir(parents=True)
    argv = ["render", "--checkpoint", "x.pth", "--readers-root", str(tmp_path / "readers"), "--pack-id", "taken"]
    with pytest.raises(FileExistsError):
        cli.main(argv)
    with pytest.raises(ValueError, match="reader slot"):
        cli.main([*argv[:-1], "fresh", "--reader-slots", "NUL,reader_b"])
    assert loaded == []
