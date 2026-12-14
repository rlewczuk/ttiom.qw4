# SPDX-License-Identifier: Apache-2.0
"""ttiom.convert.quant against independent oracles: direct IEEE/OCP bit definitions for the FP4/E8M0 decoders, and for
m2 the committed fixture test/data/quant/ of QUANT-METHODS' qm.py (written by quant_fixtures.py; this test never reads
qm.py)."""

import inspect
from pathlib import Path

import numpy as np
import pytest
import torch

from ttiom.convert import quant

from . import quant_fixtures

DATA = Path(__file__).resolve().parents[3] / "test" / "data" / "quant"

CODES = np.arange(256, dtype=np.uint8)
_E2M1_TABLE = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


def _ref_e8m0(x: torch.Tensor) -> torch.Tensor:
    u = x.to(torch.uint8).to(torch.int32)
    out = torch.ldexp(torch.ones_like(u, dtype=torch.float32), u - 127)
    out[u == 0xFF] = float("nan")
    return out


def _ref_fp4(x: torch.Tensor) -> torch.Tensor:
    u = x.to(torch.uint8).to(torch.int64)
    return torch.stack([_E2M1_TABLE[u & 0xF], _E2M1_TABLE[u >> 4]], dim=-1).reshape(*u.shape[:-1], -1)


def assert_bits_equal(got: np.ndarray, want: torch.Tensor):
    """Equal shape and dtype float32, equal NaN masks, equal bit patterns elsewhere."""
    want = want.numpy()
    assert got.dtype == np.float32 and want.dtype == np.float32
    assert got.shape == want.shape
    nan = np.isnan(want)
    np.testing.assert_array_equal(np.isnan(got), nan)
    np.testing.assert_array_equal(got[~nan].view(np.uint32), want[~nan].view(np.uint32))


def test_e8m0_all_codes():
    assert_bits_equal(quant.e8m0_to_f32(CODES), _ref_e8m0(torch.from_numpy(CODES)))
    assert np.isnan(quant.e8m0_to_f32(np.array([0xFF], np.uint8))).all()


def test_fp4_all_bytes():
    assert_bits_equal(quant.fp4_to_f32(CODES), _ref_fp4(torch.from_numpy(CODES)))
    assert quant.fp4_to_f32(CODES).shape == (512,)


def test_int8_is_viewed_as_uint8():
    signed = CODES.view(np.int8).reshape(16, 16)
    assert_bits_equal(quant.fp4_to_f32(signed), _ref_fp4(torch.from_numpy(signed)))
    assert_bits_equal(quant.e8m0_to_f32(signed), _ref_e8m0(torch.from_numpy(CODES.reshape(16, 16))))


@pytest.mark.parametrize("fn", [quant.e8m0_to_f32, quant.fp4_to_f32])
@pytest.mark.parametrize("dtype", [np.float32, np.uint16, np.int32])
def test_decoders_reject_other_dtypes(fn, dtype):
    with pytest.raises(TypeError):
        fn(np.zeros(4, dtype))


def _scales(rng, shape) -> np.ndarray:
    return rng.integers(100, 155, shape, dtype=np.uint8)


@pytest.mark.parametrize("shape", [(2000, 256), (2, 64, 48)])
def test_dequant_fp4(shape):
    rng = np.random.default_rng(shape[-1])
    w = rng.integers(0, 256, shape, dtype=np.uint8)
    scale = _scales(rng, (*shape[:-1], shape[-1] * 2 // 32))
    want = _ref_fp4(torch.from_numpy(w)) * _ref_e8m0(torch.from_numpy(scale)).repeat_interleave(32, dim=-1)
    assert_bits_equal(quant.dequant_fp4(w, scale), want)
    assert_bits_equal(quant.dequant_fp4(w.view(np.int8), scale), want)


def test_dequant_rejects_mismatching_scale_shapes():
    with pytest.raises(ValueError):
        quant.dequant_fp4(np.zeros((4, 32), np.uint8), np.zeros((4, 1), np.uint8))
    with pytest.raises(ValueError):
        quant.dequant_fp4(np.zeros((4, 32), np.uint8), np.zeros((3, 2), np.uint8))


def test_dequant_rejects_float_inputs():
    with pytest.raises(TypeError):
        quant.dequant_fp4(np.zeros((4, 16), np.float32), np.zeros((4, 1), np.uint8))
    with pytest.raises(TypeError):
        quant.dequant_fp4(np.zeros((4, 16), np.uint8), np.ones((4, 1), np.float32))


# M2


@pytest.fixture(scope="module")
def m2_cases():
    return quant_fixtures.load(DATA)


@pytest.mark.parametrize("case", list(quant_fixtures.CASES))
def test_m2_matches_fixture(case, m2_cases, one_thread):
    W, H, codes, scales = m2_cases[case]
    N, K = W.shape
    got_codes, got_scales = quant.m2(W, H)
    assert got_codes.dtype == torch.uint8 and got_scales.dtype == torch.uint8
    assert got_codes.shape == (N, K // 2) and got_scales.shape == (N, K // 32)
    assert torch.equal(got_scales, scales)
    assert torch.equal(got_codes, codes)


def test_method_name():
    assert quant.METHOD == "m2 damp=1.0"
    assert inspect.signature(quant.m2).parameters["damp"].default == 1.0


def test_generator_missing_qm_exits_2(tmp_path, capsys):
    missing = tmp_path / "none.py"
    assert quant_fixtures.main([str(tmp_path / "out"), str(missing)]) == 2
    assert str(missing) in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def _m2_inputs(N=4, K=64):
    g = torch.Generator().manual_seed(0)
    X = torch.randn(4 * K, K, generator=g)
    return torch.randn(N, K, generator=g).bfloat16(), X.T @ X / (4 * K)


def _nan_at(t: torch.Tensor, value: float) -> torch.Tensor:
    t = t.clone()
    t.view(-1)[1] = value
    return t


W0, H0 = _m2_inputs()


@pytest.mark.parametrize(
    "W, H",
    [
        pytest.param(W0[0], H0, id="w_1d"),
        pytest.param(W0[None], H0, id="w_3d"),
        pytest.param(W0[:, :48], H0[:48, :48], id="k_48"),
        pytest.param(W0, torch.zeros(64, 96), id="h_not_kk"),
        pytest.param(_nan_at(W0, float("nan")), H0, id="w_nan"),
        pytest.param(W0, _nan_at(H0, float("inf")), id="h_inf"),
        pytest.param(W0.int(), H0, id="w_int"),
        pytest.param(W0, H0.int(), id="h_int"),
    ],
)
def test_m2_rejects(W, H):
    with pytest.raises(ValueError):
        quant.m2(W, H)
