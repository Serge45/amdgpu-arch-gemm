#!/usr/bin/env python3
import os
from generator.dsl import GemmKernel, Tensor, LayoutType, GemmKernelBundle
from generator.target_spec import GFX942
from generator.atoms import MFMA_F32_16x16x16_F16
from generator.generator import DataType
from generator.scheduler import SchedulingPolicy

def main():
    out_dir = "out_dtva_v15"
    os.makedirs(out_dir, exist_ok=True)
    bundle = GemmKernelBundle("mi300_dtva_v15_gfx942", target=GFX942)

    configs = [
        ("hgemm_tn_256x224x64_wt4x14_dtva_dbl_p16", (256, 224, 64), (4, 1), (4, 14), True),
        ("hgemm_tn_256x224x64_wt4x14_dtva_dbl_b64", (256, 224, 64), (4, 1), (4, 14), False),
        ("hgemm_tn_512x112x64_wt8x7_dtva_dbl_p16", (512, 112, 64), (4, 1), (8, 7), True),
        ("hgemm_tn_512x112x64_wt8x7_dtva_dbl_b64", (512, 112, 64), (4, 1), (8, 7), False),
    ]

    for name, block_tile, wave_group, wave_tiling, b128 in configs:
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
            wgm=16,
            wgm_xcc=8,
        ).bind_atoms(
            mma=MFMA_F32_16x16x16_F16()
        ).set_schedule(
            vmem_stages=1,
            single_buffer_lds=False,
            barrier_reduction=True,
            vector_ds_read=b128,
            ds_read_b128=b128,
            direct_to_vgpr_a=True,
            scheduling_policy=SchedulingPolicy.COLUMN_PIPELINE,
        )
        bundle.add(k)
        print(f"[+] Added kernel {name} ({'b128' if b128 else 'b64'})")

    print("[*] Compiling bundle to", out_dir)
    ret = bundle.compile(output_folder=out_dir)
    if ret != 0:
        raise RuntimeError("Bundle compilation failed!")
    print("[*] Successfully built out_dtva_v15!")

if __name__ == "__main__":
    main()
