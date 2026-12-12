#!/usr/bin/env python3
import os
import sys
from generator.dsl import GemmKernel, Tensor, LayoutType, GemmKernelBundle
from generator.target_spec import GFX942
from generator.atoms import MFMA_F32_16x16x16_F16
from generator.generator import DataType
from generator.scheduler import SchedulingPolicy

def main():
    out_dir = "out_dtva_256x224"
    os.makedirs(out_dir, exist_ok=True)
    bundle = GemmKernelBundle("mi300_dtva_256x224_gfx942", target=GFX942)

    block_tile = (256, 224, 64)
    wave_group = (4, 1)
    wave_tiling = (4, 14)

    # Clean p8_b128 champion configs
    configs = [
        ("p8_b128", 8, False, False, 1, 1),
        ("p8_b128", 8, False, False, 8, 1),
        ("p8_b128", 8, False, False, 16, 1),
        ("p8_b128", 8, False, False, 32, 1),
    ]
    for tag, pad_b, split_w64, split_r64, wgm, wgm_xcc in configs:
        name = f"hgemm_tn_256x224x64_wt4x14_{tag}_wgm{wgm}_xcc{wgm_xcc}"
        k = GemmKernel(name=name, target=GFX942)
        k.set_inputs(
            A=Tensor(shape=(block_tile[0], block_tile[1]), dtype=DataType.FP16, layout=LayoutType.COL_MAJOR),
            B=Tensor(shape=(block_tile[1], block_tile[1]), dtype=DataType.FP16, layout=LayoutType.COL_MAJOR),
            C=Tensor(shape=(block_tile[0], block_tile[1]), dtype=DataType.FP32, layout=LayoutType.COL_MAJOR),
        ).set_transposes(
            trans_a=True, trans_b=False
        ).set_tiling(
            block_tile=block_tile,
            wave_group=wave_group,
            wave_tiling=wave_tiling,
        ).set_workgroup_mapping(
            wgm=wgm,
            wgm_xcc=wgm_xcc,
        ).bind_atoms(
            mma=MFMA_F32_16x16x16_F16()
        ).set_schedule(
            vmem_stages=1,
            single_buffer_lds=False,
            barrier_reduction=True,
            vector_ds_read=True,
            ds_read_b128=True,
            direct_to_vgpr_a=True,
            stagger_u=0,
            lds_pad_b=pad_b,
            lds_block_size_per_pad_b=0,
            split_lds_write_b32=False,
            split_lds_write_b64=split_w64,
            split_lds_read_b64=split_r64,
            dtva_pgr2=True,
            scheduling_policy=SchedulingPolicy.COLUMN_PIPELINE,
        )
        bundle.add(k)
        print(f"[+] Added kernel {name}")

    print("[*] Compiling bundle to", out_dir)
    ret = bundle.compile(output_folder=out_dir)
    if ret != 0:
        raise RuntimeError("Bundle compilation failed!")
    print("[*] Successfully built out_dtva_256x224!")

if __name__ == "__main__":
    main()
