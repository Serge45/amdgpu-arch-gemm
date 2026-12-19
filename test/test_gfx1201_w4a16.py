"""Test AWQ GEMM repacking and fused W4A16 decode on gfx1201."""

import pytest

torch = pytest.importorskip("torch")

from pytorch_ext.w4a16 import AWQLinear


@pytest.fixture(scope="module", autouse=True)
def gfx1201():
    if not torch.cuda.is_available():
        pytest.skip("requires ROCm with gfx1201")
    if getattr(torch.cuda.get_device_properties(0), "gcnArchName", "").split(":")[0] != "gfx1201":
        pytest.skip("requires gfx1201")
    torch.manual_seed(1201)


def _pack_awq(matrix):
    order = (0, 2, 4, 6, 1, 3, 5, 7)
    nibbles = matrix.reshape(matrix.shape[0], -1, 8)[:, :, order]
    shifts = torch.arange(8, dtype=torch.int32, device=matrix.device) * 4
    return (nibbles << shifts).sum(-1).to(torch.int32)


@pytest.mark.parametrize("dtype_name", ["bfloat16", "float16"])
@pytest.mark.parametrize("m", [1, 5, 8, 11])
def test_awq_linear(dtype_name, m):
    dtype = getattr(torch, dtype_name)
    k, n, group = 1024, 88, 128
    w = torch.randint(0, 16, (k, n), device="cuda", dtype=torch.int32)
    z = torch.randint(1, 15, (k // group, n), device="cuda", dtype=torch.int32)
    s = torch.rand((k // group, n), device="cuda", dtype=torch.float16) * 0.005
    x = torch.randn(1, m, k, device="cuda", dtype=dtype)
    bias = torch.rand(n, device="cuda", dtype=dtype) * 0.1
    module = AWQLinear(_pack_awq(w), _pack_awq(z), s, bias)
    with torch.inference_mode():
        actual = module(x)
        dense = (w - z.repeat_interleave(group, 0)).float() * s.float().repeat_interleave(group, 0)
        expected = torch.nn.functional.linear(x.float(), dense.T, bias.float())
        assert (actual.float() - expected).abs().max() < 2e-2
