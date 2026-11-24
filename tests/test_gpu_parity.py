"""CPU-only unit tests for scripts/colab_gpu_parity_check.py (zero PyTorch)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
PARITY_SCRIPT = SCRIPTS_DIR / "colab_gpu_parity_check.py"


@pytest.fixture(scope="module")
def parity_runner() -> ModuleType:
    added = False
    if "colab_blackwell_baseline" not in sys.modules:
        bspec = importlib.util.spec_from_file_location(
            "colab_blackwell_baseline", SCRIPTS_DIR / "colab_blackwell_baseline.py"
        )
        bmod = importlib.util.module_from_spec(bspec)
        bspec.loader.exec_module(bmod)
        sys.modules["colab_blackwell_baseline"] = bmod
        added = True
    try:
        spec = importlib.util.spec_from_file_location("colab_gpu_parity_check", PARITY_SCRIPT)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        if added:
            sys.modules.pop("colab_blackwell_baseline", None)


def test_gpu_parity_dry_run_validates_pins_without_torch(
    parity_runner: ModuleType, capsys: pytest.CaptureFixture[str]
):
    code = parity_runner.main(["--scroll", "PHerc0846A", "--dry-run"])
    assert code == 0
    assert "torch" not in sys.modules
    assert parity_runner.parse_args([]).min_free_gb >= 15.0
    plan = json.loads(capsys.readouterr().out)
    assert plan["zero_labels_used"] is True
    assert plan["target"]["sample_id"] == "PHerc0846A"
    assert plan["models"] == ["hecate_9_6um", "ink_8um_v8in", "studio_softloss_20261023"]
    assert plan["upstream_pins"]["hecate_9_6um"]["revision"].startswith("9cb86e50")
    assert plan["upstream_pins"]["ink_8um_v8in"]["revision"].startswith("d89166b4")
    assert plan["upstream_pins"]["studio_softloss_20261023"]["revision"].startswith("eb704f3d")

    with pytest.raises(ValueError, match=">= 128"):
        parity_runner.main(["--crop-px", "64", "--dry-run"])


def test_ct_and_prob_parity_comparators_catch_truncation_and_divergence(parity_runner: ModuleType):
    pts, nrm, valid = parity_runner.make_curved_ct_patch((200, 400, 400), crop_px=128, z_center=100)
    assert pts.shape == (3, 128, 128) and nrm.shape == (3, 128, 128) and valid.all()
    assert np.allclose(np.linalg.norm(nrm, axis=0), 1.0, atol=1e-5)

    # Identical CT stacks pass; systematic -1 truncation fails loudly!
    rng = np.random.default_rng(7)
    cpu_stk = rng.integers(10, 240, size=(24, 64, 64), dtype=np.uint8)
    sup = np.ones_like(cpu_stk, dtype=bool)
    ok = parity_runner.compare_ct_cpu_cuda(cpu_stk, sup, cpu_stk.copy(), sup.copy())
    assert ok["ct_parity_passed"] is True and ok["max_abs_diff"] == 0

    # Truncation bias (-1 on 50% of voxels -> mean_signed_diff ~ -0.50) fails loudly
    trunc = cpu_stk.copy()
    trunc[:, ::2, :] -= 1
    bad_trunc = parity_runner.compare_ct_cpu_cuda(cpu_stk, sup, trunc, sup.copy())
    assert bad_trunc["ct_parity_passed"] is False

    # Support mismatch fails loudly
    bad_sup = sup.copy()
    bad_sup[0, 0, 0] = False
    assert parity_runner.compare_ct_cpu_cuda(cpu_stk, sup, cpu_stk.copy(), bad_sup)["ct_parity_passed"] is False

    # Probability map comparator
    ref = rng.uniform(0.0, 1.0, size=(64, 64)).astype(np.float32)
    mask = np.ones((64, 64), dtype=bool)
    assert parity_runner.compare_prob_maps(ref, ref + 1e-4, mask)["parity_passed"] is True
    assert parity_runner.compare_prob_maps(ref, 1.0 - ref, mask)["parity_passed"] is False


def test_upstream_predict_adapter_contracts_match_pinned_hf_apis(
    parity_runner: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Regression (#103): verify exact upstream HF call contracts for Hecate, v8in, and Studio."""
    import contextlib

    from vesuvius_lab import diverse_models

    # Tiny CPU mock of torch (without importing real PyTorch!)
    class _FakeTensor:
        def __init__(self, arr: np.ndarray):
            self._arr = np.asarray(arr, dtype=np.float32)

        def to(self, *args, **kwargs):
            return self

        def float(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self._arr

        def __getitem__(self, item):
            return _FakeTensor(self._arr[item])

    fake_torch = ModuleType("torch")
    fake_torch.float32 = np.float32
    fake_torch.from_numpy = lambda a: _FakeTensor(a)
    fake_torch.sigmoid = lambda t: _FakeTensor(1.0 / (1.0 + np.exp(-t._arr)))
    fake_torch.inference_mode = contextlib.nullcontext
    fake_cuda = ModuleType("torch.cuda")
    fake_cuda.empty_cache = lambda: None
    fake_torch.cuda = fake_cuda

    class _FakeModel:
        def __call__(self, x: _FakeTensor) -> _FakeTensor:
            # Return [B, 1, H, W] logits deterministically from first channel mean
            arr = x._arr
            if arr.ndim == 5:  # [B, 1, D, H, W]
                out = arr[:, 0].mean(axis=1, keepdims=True)
            else:  # [B, D, H, W]
                out = arr.mean(axis=1, keepdims=True)
            return _FakeTensor(out)

        def to(self, *args, **kwargs):
            return self

        def load_state_dict(self, *args, **kwargs):
            return None

        def eval(self):
            return self

    # Write mock pinned HF upstream files asserting the EXACT live API contracts
    up_root = tmp_path / "up_files"
    (up_root / "ink8um").mkdir(parents=True)
    hecate_py = up_root / "hecate.py"
    hecate_py.write_text(
        "import numpy as np\n"
        "def load_model(ckpt, device='cpu'): return _M()\n"
        "class _M:\n"
        "    def __call__(self, x): return x[:, :, 0]\n"
        "def predict(model, volume, output, reverse=False, stride=None, batch_size=1, precision='fp32'):\n"
        "    assert isinstance(output, np.ndarray) and output.dtype == np.uint8\n"
        "    assert volume.ndim == 3 and volume.shape[0] == 16 and output.shape == volume.shape[1:]\n"
        "    output[:] = 128\n",
        encoding="utf-8",
    )
    (up_root / "config.json").write_text("{}", encoding="utf-8")
    (up_root / "ink8um" / "__init__.py").write_text("", encoding="utf-8")
    (up_root / "ink8um" / "modeling.py").write_text(
        "class InkDetector:\n"
        "    def __init__(self, **kw): pass\n"
        "    def to(self, *a, **kw): return self\n"
        "    def load_state_dict(self, *a, **kw): return None\n"
        "    def eval(self): return self\n"
        "    def __call__(self, x): return x[:, :1]\n",
        encoding="utf-8",
    )
    (up_root / "ink8um" / "inference.py").write_text(
        "import numpy as np\n"
        "def predict_stack(model, stack, *, reverse=False, stride=32, batch_size=16, num_workers=0):\n"
        "    assert stack.ndim == 3 and stack.shape[2] == 24 and stack.dtype == np.uint8\n"
        "    assert int(stack.max()) <= 200, f'Expected [0, 200]-clipped stack, got max={stack.max()}'\n"
        "    return np.full(stack.shape[:2], 0.42, dtype=np.float32)\n",
        encoding="utf-8",
    )
    studio_model_py = up_root / "model.py"
    studio_model_py.write_text("X = 1\n", encoding="utf-8")
    studio_infer_py = up_root / "inference.py"
    studio_infer_py.write_text(
        "import numpy as np\n"
        "from pathlib import Path\n"
        "import model as _m\n"
        "def load_model(ckpt, device): return _M()\n"
        "class _M:\n"
        "    def __call__(self, x): return x[:, :, 0]\n"
        "def predict(model, volume, output, device='cuda', batch_size=1, amp='fp32', stride=48, blend='hann'):\n"
        "    assert str(output).endswith('.npy') and volume.shape[0] == 16\n"
        "    mm = np.lib.format.open_memmap(Path(output), mode='w+', dtype=np.float32, shape=volume.shape[1:])\n"
        "    mm[:] = 0.63\n"
        "    mm.flush()\n"
        "    return mm\n",
        encoding="utf-8",
    )

    fake_hf = ModuleType("huggingface_hub")
    fake_hf.hf_hub_download = lambda **kw: str(up_root / kw["filename"])
    fake_hf.snapshot_download = lambda **kw: str(up_root)
    fake_st = ModuleType("safetensors.torch")
    fake_st.load_file = lambda *a, **kw: {}

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)
    monkeypatch.setitem(sys.modules, "safetensors.torch", fake_st)
    monkeypatch.setattr(diverse_models, "load_hecate", lambda *a, **kw: _FakeModel())
    monkeypatch.setattr(diverse_models, "load_v8in", lambda *a, **kw: _FakeModel())
    monkeypatch.setattr(diverse_models, "load_studio_softloss", lambda *a, **kw: _FakeModel())
    monkeypatch.setattr(
        diverse_models,
        "predict_hecate",
        lambda m, s, **kw: (np.full(s.shape[1:], 128.0 / 255.0, dtype=np.float32), np.ones(s.shape[1:], dtype=bool)),
    )
    monkeypatch.setattr(
        diverse_models,
        "predict_v8in",
        lambda m, s, **kw: (np.full(s.shape[1:], 0.42, dtype=np.float32), np.ones(s.shape[1:], dtype=bool)),
    )
    monkeypatch.setattr(
        diverse_models,
        "predict_studio_softloss",
        lambda m, s, **kw: (np.full(s.shape[1:], 0.63, dtype=np.float32), np.ones(s.shape[1:], dtype=bool)),
    )

    # Also align mock tile outputs with _FakeModel
    hecate_py.write_text(
        hecate_py.read_text(encoding="utf-8").replace(
            "def __call__(self, x): return x[:, :, 0]",
            "def __call__(self, x): return type(x)(x._arr[:, 0].mean(axis=1, keepdims=True))",
        ),
        encoding="utf-8",
    )
    (up_root / "ink8um" / "modeling.py").write_text(
        (up_root / "ink8um" / "modeling.py").read_text(encoding="utf-8").replace(
            "def __call__(self, x): return x[:, :1]",
            "def __call__(self, x): return type(x)(x._arr.mean(axis=1, keepdims=True))",
        ),
        encoding="utf-8",
    )
    studio_infer_py.write_text(
        studio_infer_py.read_text(encoding="utf-8").replace(
            "def __call__(self, x): return x[:, :, 0]",
            "def __call__(self, x): return type(x)(x._arr[:, 0].mean(axis=1, keepdims=True))",
        ),
        encoding="utf-8",
    )

    stack_24 = np.full((24, 128, 128), 110, dtype=np.uint8)
    stack_24[:, :16, :16] = 245  # verify v8in upstream parity clips [0, 200] matching read_stack!
    valid_2d = np.ones((128, 128), dtype=bool)
    spec = {"hf_repo": "mock/repo", "revision": "deadbeef"}
    hc = parity_runner._verify_hecate_parity(spec, tmp_path / "h.pth", stack_24, valid_2d, tmp_path, "cpu")
    v8 = parity_runner._verify_v8in_parity(spec, tmp_path / "v.st", stack_24, valid_2d, tmp_path, "cpu")
    st = parity_runner._verify_studio_parity(spec, tmp_path / "s.st", stack_24, valid_2d, tmp_path, "cpu")
    assert hc["parity_passed"] is True
    assert v8["parity_passed"] is True
    assert st["parity_passed"] is True
    assert st["sliding_window_fp32"]["max_abs_diff"] == pytest.approx(0.0, abs=1e-6)
