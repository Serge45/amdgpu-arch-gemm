import tempfile
import os
import pytest
from generator.dsl import GemmKernel, GemmKernelBundle, KernelSelector, Tensor, LayoutType
from generator.target_spec import GFX942
from generator.atoms import MFMA_F32_16x16x16_F16
from generator.generator import DataType
from generator.scheduler import SchedulingPolicy


def _make_sample_kernels():
    def _cfg(wt0, wt1, wgm, wgm_xcc):
        return {
            "mfma": [16, 16, 16, 1],
            "wave_group": [4, 1],
            "wave_tiling": [wt0, wt1],
            "depth_k": 64,
            "trans_a": True,
            "trans_b": False,
            "wgm": wgm,
            "wgm_xcc": wgm_xcc,
        }

    return {
        "k_256x224_xcc1": _cfg(4, 14, 1, 1),
        "k_256x224_xcc8": _cfg(4, 14, 2, 8),
        "k_256x128_xcc1": _cfg(4, 8, 1, 1),
        "k_256x128_xcc8": _cfg(4, 8, 2, 8),
        "k_128x128_xcc1": _cfg(2, 8, 1, 1),
        "k_128x128_xcc8": _cfg(2, 8, 2, 8),
    }


def test_selector_dispatch_hit():
    kernels = _make_sample_kernels()
    sel = KernelSelector(kernels, dispatch={"8192x8192x8192": "k_256x224_xcc1"}, num_cus=304)
    name, src = sel.select(8192, 8192, 8192)
    assert name == "k_256x224_xcc1"
    assert src == "dispatch"


def test_selector_skips_dispatch_with_wrong_transposes():
    kernels = {
        "tn": {"trans_a": True, "trans_b": False, "depth_k": 32},
        "nt": {"trans_a": False, "trans_b": True, "depth_k": 32},
        "nn": {"trans_a": False, "trans_b": False, "depth_k": 64},
    }
    for dispatch_name in ("tn", "nt"):
        selector = KernelSelector(kernels, dispatch={"256x256x96": dispatch_name})
        assert selector.select(256, 256, 96, trans_a=False, trans_b=False) == ("nn", "heuristic")


@pytest.mark.parametrize("dispatch", [{}, {"256x256x64": "tn"}])
def test_selector_raises_when_transposes_are_unavailable(dispatch):
    kernels = {"tn": {"trans_a": True, "trans_b": False, "depth_k": 32}}
    selector = KernelSelector(kernels, dispatch=dispatch)
    with pytest.raises(ValueError, match="No kernel matches trans_a=False, trans_b=False"):
        selector.select(256, 256, 64, trans_a=False, trans_b=False)


def test_selector_preserves_exact_dispatch_for_k_tail():
    kernels = {
        "nn_tail": {"trans_a": False, "trans_b": False, "depth_k": 64},
        "nn_aligned": {"trans_a": False, "trans_b": False, "depth_k": 32},
    }
    selector = KernelSelector(kernels, dispatch={"256x256x96": "nn_tail"})
    args = (256, 256, 96, False, False)
    assert selector.select(*args) == ("nn_tail", "dispatch")
    assert KernelSelector(kernels).select(*args) == ("nn_aligned", "heuristic")


def test_selector_heuristic_tiles():
    kernels = _make_sample_kernels()
    sel = KernelSelector(kernels, num_cus=304)

    # 2048^3: 128x128 gives 256 WGs vs 256x224 (80 WGs)
    k_small, src_small = sel.select(2048, 2048, 2048)
    assert k_small.startswith("k_128x128"), f"Expected 128x128 for 2048^3, got {k_small}"
    assert src_small == "heuristic"

    # 8192x2432x8192: 256x128 gives 32 * 19 = 608 WGs = 2.00 full waves on 304 CUs
    k_narrow, src_narrow = sel.select(8192, 2432, 8192)
    assert k_narrow.startswith("k_256x128"), f"Expected 256x128 for 8192x2432x8192, got {k_narrow}"
    assert src_narrow == "heuristic"

    # 8192^3: 256x224 gives highest arithmetic intensity & good CU utilization
    k_large, src_large = sel.select(8192, 8192, 8192)
    assert k_large.startswith("k_256x224"), f"Expected 256x224 for 8192^3, got {k_large}"
    assert src_large == "heuristic"


def test_selector_record_and_bundle_toml_roundtrip():
    bundle = GemmKernelBundle("test_sel_bundle", target=GFX942)
    for wt in [(4, 14), (2, 8)]:
        k = GemmKernel(name=f"k_{wt[0]}x{wt[1]}", target=GFX942)
        k.set_inputs(
            A=Tensor(shape=(256, 256), dtype=DataType.FP16, layout=LayoutType.COL_MAJOR),
            B=Tensor(shape=(256, 256), dtype=DataType.FP16, layout=LayoutType.COL_MAJOR),
            C=Tensor(shape=(256, 256), dtype=DataType.FP32, layout=LayoutType.COL_MAJOR),
        ).set_transposes(trans_a=True, trans_b=False).set_tiling(
            block_tile=(64 * wt[0], 16 * wt[1], 64),
            wave_group=(4, 1),
            wave_tiling=wt,
        ).bind_atoms(mma=MFMA_F32_16x16x16_F16()).set_schedule(
            vmem_stages=1,
            single_buffer_lds=False,
            barrier_reduction=True,
            vector_ds_read=True,
            ds_read_b128=True,
            direct_to_vgpr_a=True,
            lds_pad_b=16,
            lds_block_size_per_pad_b=256,
            vwb=2,
            dtva_pgr2=True,
            scheduling_policy=SchedulingPolicy.COLUMN_PIPELINE,
        )
        bundle.add(k)

    bundle.set_dispatch(4096, 4096, 4096, "k_2x8")
    with tempfile.TemporaryDirectory() as tmpdir:
        ret = bundle.compile(output_folder=tmpdir)
        assert ret == 0
        toml_path = os.path.join(tmpdir, "test_sel_bundle.toml")
        sel = KernelSelector.from_toml(toml_path, num_cus=304)
        name, src = sel.select(4096, 4096, 4096)
        assert name == "k_2x8" and src == "dispatch"

        sel.record(8192, 8192, 8192, "k_4x14")
        sel.save_dispatch(toml_path)
        sel2 = KernelSelector.from_toml(toml_path, num_cus=304)
        name2, src2 = sel2.select(8192, 8192, 8192)
        assert name2 == "k_4x14" and src2 == "dispatch"
