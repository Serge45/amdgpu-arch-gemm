#!/usr/bin/env python3
import os
import sys
from generator.dsl import GemmKernel, Tensor, LayoutType, GemmKernelBundle
from generator.target_spec import GFX942
from generator.atoms import MFMA_F32_16x16x16_F16
from generator.generator import DataType
from generator.scheduler import SchedulingPolicy

def main():
    out_dir = "out_dtva_512x128"
    os.makedirs(out_dir, exist_ok=True)
    bundle = GemmKernelBundle("mi300_dtva_512x128_gfx942", target=GFX942)

    block_tile = (512, 128, 64)
    wave_group = (4, 1)
    wave_tiling = (8, 8)

    for wgm in [1, 4, 8, 16, 32]:
        for xcc in [1, 8]:
            name = f"hgemm_tn_512x128x64_wt8x8_p8_wgm{wgm}_xcc{xcc}"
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
                wgm_xcc=xcc,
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
                lds_pad_b=8,
                split_lds_write_b32=False,
                split_lds_write_b64=True,
                dtva_pgr2=True,
                scheduling_policy=SchedulingPolicy.COLUMN_PIPELINE,
            )
            bundle.add(k)
            print(f"[+] Added kernel {name}")

    print("[*] Compiling bundle to", out_dir)
    ret = bundle.compile(output_folder=out_dir)
    if ret != 0:
        raise RuntimeError("Bundle compilation failed!")
    print("[*] Successfully built out_dtva_512x128!")

if __name__ == "__main__":
    main()
