from __future__ import annotations
from typing import Optional, List, Tuple, Dict
from contextlib import contextmanager
from io import StringIO
from enum import IntEnum
import subprocess
from dataclasses import dataclass
import math
import argparse
import yaml
import tomli_w


from generator.isa import (
    DEFAULT_CLANG_PATH,
    MAX_LDS_NUM_BYTES,
    Gpr,
    GprRange,
    Vgpr,
    Sgpr,
    AccVgpr,
    VgprRange,
    SgprRange,
    AccVgprRange,
    GprPool,
    VgprPool,
    FunctionArgument,
    FunctionArgumentList,
    iter_kern_args,
    FunctionMeta,
    MultiKernelMeta,
    count_calls,
    count_gprs,
    GpuContext,
    gpu_function,
)
from generator.config import (
    DataType,
    datatype_size,
    GemmOptimizations,
    GemmSolutionConfig,
    get_magic_u32,
)
from generator.epilogue import emit_epilogue, emit_epilogue_stage
from generator.prologue import (
    SgprAlloc,
    VgprAlloc,
    AgprAlloc,
    KernelState,
    sgpr_alloc,
    vgpr_alloc,
    agpr_alloc,
    emit_prologue,
)
from generator.memory_ops import MemoryOps
from generator.mainloop import emit_mainloop, roundrobin
from generator.target_spec import get_target_spec


@gpu_function
def gemm(
    context: GpuContext,
    name: str,
    arch: str,
    config: GemmSolutionConfig,
    opt: GemmOptimizations,
    arguments: FunctionArgumentList,
    generate_parts: bool = False,
) -> str | Tuple[str, str, FunctionMeta]:
    meta = FunctionMeta(name, arguments)
    meta.group_segment_fixed_size = config.lds_usage_bytes
    meta.workgroup_size = (
        config.wave_group[0] * config.wave_group[1] * meta.wavefront_size
    )

    @contextmanager
    def alloc_tmp_sgpr(num_regs: int):
        sgpr = (
            SgprRange(context.sgpr_counter, num_regs)
            if num_regs > 1
            else Sgpr(context.sgpr_counter)
        )
        context.sgpr_counter += num_regs
        context.max_sgpr = max(context.max_sgpr, context.sgpr_counter)
        try:
            yield sgpr
        finally:
            context.sgpr_counter -= num_regs

    @contextmanager
    def alloc_tmp_vgpr(num_regs: int):
        vgpr = (
            VgprRange(context.vgpr_counter, num_regs)
            if num_regs > 1
            else Vgpr(context.vgpr_counter)
        )
        context.vgpr_counter += num_regs
        context.max_vgpr = max(context.max_vgpr, context.vgpr_counter)
        try:
            yield vgpr
        finally:
            context.vgpr_counter -= num_regs

    def header():
        return f"""
.amdgcn_target "amdgcn-amd-amdhsa--{arch}"
.text
"""

    def implementation(gemm_config: GemmSolutionConfig):
        lbl = lambda s: f".L_{name}_{s}"
        sgprs = sgpr_alloc(meta)
        agprs = agpr_alloc(config)
        vgprs = vgpr_alloc(config, opt)
        state = KernelState(
            context=context,
            name=name,
            arch=arch,
            config=config,
            opt=opt,
            meta=meta,
            sgprs=sgprs,
            vgprs=vgprs,
            agprs=agprs,
            alloc_tmp_sgpr=alloc_tmp_sgpr,
            alloc_tmp_vgpr=alloc_tmp_vgpr,
            lbl=lbl,
        )
        emit_prologue(state, gemm_config)
        mem = MemoryOps(state, gemm_config)
        mem.emit_init()
        emit_mainloop(state, mem)
        emit_epilogue_stage(state)
        return context.materialize()

    def body():
        return f"""
.globl {name}
.p2align 8
.type {name},@function
{name}:
{implementation(config)}
.L{name}_end:
    .size {name}, .L{name}_end - {name}
"""

    body_str = body()
    meta.sgpr_count = context.sgpr_counter
    meta.vgpr_count = context.vgpr_counter
    meta.agpr_count = context.agpr_counter

    if generate_parts:
        return body_str, meta.ro_data(), meta

    context.content.write(header())
    context.content.write(body_str)
    context.content.write(meta.ro_data())
    context.content.write(str(meta))
    return context.content.getvalue()


def generate_kernel_assembly(
    context: GpuContext, meta: FunctionMeta, *, generate_parts: bool = False
) -> str | Tuple[str, str, FunctionMeta]:
    """Wrap an emitted kernel body with its target-specific HSA descriptor and metadata."""
    if meta.target is None:
        raise ValueError("Kernel assembly requires an explicit TargetSpec")

    name = meta.name
    body = f"""
.globl {name}
.p2align 8
.type {name},@function
{name}:
{context.materialize()}
.size {name}, . - {name}
"""
    meta.sgpr_count = context.max_sgpr
    meta.vgpr_count = context.max_vgpr
    meta.agpr_count = context.max_agpr
    parts = (body, meta.ro_data(), meta)
    if generate_parts:
        return parts
    return generate_bundle_assembly(meta.target.name, [parts])


def generate_bundle_assembly(
    arch: str,
    kernel_parts: List[Tuple[str, str, FunctionMeta]],
) -> str:
    parts = [
        f'.amdgcn_target "amdgcn-amd-amdhsa--{arch}"\n.text\n'
    ]
    for body_str, _, _ in kernel_parts:
        parts.append(body_str)
    for _, rodata_str, _ in kernel_parts:
        parts.append(rodata_str)
    multi_meta = MultiKernelMeta([meta for _, _, meta in kernel_parts])
    parts.append(str(multi_meta))
    return "\n".join(parts)


def _assembler_wavefront_flag(arch: str) -> str:
    target = get_target_spec(arch)
    if target is not None and target.isa_dialect == "gfx12":
        return "-mno-wavefrontsize64"
    return "-mwavefrontsize64"


def compile_bundle(
    bundle_name: str,
    bundle_asm: str,
    arch: str,
    output_folder: str,
    configs: Dict[str, GemmSolutionConfig],
    dispatch: Optional[Dict[str, str]] = None,
) -> int:
    import os
    os.makedirs(output_folder, exist_ok=True)
    asm_file = f"{output_folder}/{bundle_name}.s"
    obj_file = f"{output_folder}/{bundle_name}.o"
    co_file = f"{output_folder}/{bundle_name}.co"
    toml_file = f"{output_folder}/{bundle_name}.toml"

    with open(asm_file, "w") as f:
        f.write(bundle_asm)
        f.flush()
        ret = subprocess.run(
            [
                DEFAULT_CLANG_PATH,
                "-x",
                "assembler",
                "-target",
                "amdgcn-amd-amdhsa",
                "-mcode-object-version=4",
                f"-mcpu={arch}",
                _assembler_wavefront_flag(arch),
                "-c",
                "-g",
                f.name,
                "-o",
                obj_file,
            ]
        )
        if ret.returncode != 0:
            return ret.returncode

        ret = subprocess.run(
            [
                DEFAULT_CLANG_PATH,
                "-target",
                "amdgcn-amd-amdhsa",
                obj_file,
                "-o",
                co_file,
            ]
        )
        if ret.returncode != 0:
            return ret.returncode

    toml_dict = {
        "kernels": {name: cfg.to_dict() for name, cfg in configs.items()}
    }
    if dispatch:
        toml_dict["dispatch"] = dict(dispatch)
    with open(toml_file, "wb") as f:
        tomli_w.dump(toml_dict, f)

    return 0


def compile(kern_name: str, kern_str: str, arch: str, output_folder: str, gemm_config: GemmSolutionConfig):
    import os
    os.makedirs(output_folder, exist_ok=True)
    with open(f"{output_folder}/{kern_name}.s", "w") as f:
        f.write(kern_str)
        f.flush()
        ret = subprocess.run(
            [
                DEFAULT_CLANG_PATH,
                "-x",
                "assembler",
                "-target",
                "amdgcn-amd-amdhsa",
                "-mcode-object-version=4",
                f"-mcpu={arch}",
                _assembler_wavefront_flag(arch),
                "-c",
                "-g",
                f.name,
                "-o",
                f"{output_folder}/{kern_name}.o",
            ]
        )
        if ret.returncode != 0:
            return ret.returncode
        ret = subprocess.run(
            [
                DEFAULT_CLANG_PATH,
                "-target",
                "amdgcn-amd-amdhsa",
                f"{output_folder}/{kern_name}.o",
                "-o",
                f"{output_folder}/{kern_name}.co",
            ]
        )

    config_dict = gemm_config.to_dict()
    config_dict["name"] = kern_name
    config_dict["kernels"] = {kern_name: gemm_config.to_dict()}
    with open(f"{output_folder}/{kern_name}.toml", "wb") as f:
        tomli_w.dump(config_dict, f)

    return ret.returncode

if __name__ == "__main__":
    gemm_config = GemmSolutionConfig(
        DataType.FP32,
        DataType.FP32,
        DataType.FP32,
        DataType.FP32,
        # (16, 16, 1, 4),
        (32, 32, 1, 2),
        (2, 2),
        (4, 2),
        16,
        False,
        False,
    )

    ap = argparse.ArgumentParser()
    ap.add_argument(dest="output_folder", action="store", type=str, help="Output folder")
    ap.add_argument(
        "--arch", dest="arch", action="store", choices=["gfx90a", "gfx90a:xnack-", "gfx942"]
    )
    args = ap.parse_args()

    arch = args.arch
    output_folder = args.output_folder

    opt = GemmOptimizations(1)
    opt.plr = 1
    asm_str = gemm(
        None,
        "generated_gemm",
        arch,
        gemm_config,
        opt,
        [
            FunctionArgument("global_buffer", "a", None, 8),
            FunctionArgument("global_buffer", "b", None, 8),
            FunctionArgument("global_buffer", "c", None, 8),
            FunctionArgument("global_buffer", "d", None, 8),
            FunctionArgument("by_value", "m", None, 4),
            FunctionArgument("by_value", "n", None, 4),
            FunctionArgument("by_value", "k", None, 4),
            FunctionArgument("by_value", "lda", None, 4),
            FunctionArgument("by_value", "ldb", None, 4),
            FunctionArgument("by_value", "ldc", None, 4),
            FunctionArgument("by_value", "ldd", None, 4),
            FunctionArgument("by_value", "alpha", None, 4),
            FunctionArgument("by_value", "beta", None, 4),
            FunctionArgument("by_value", "numWorkgroupX", None, 4),
            FunctionArgument("by_value", "numWorkgroupY", None, 4),
            FunctionArgument("by_value", "splitK", None, 4),
            FunctionArgument("global_buffer", "skWorkspace", None, 8),
            FunctionArgument("global_buffer", "skFlags", None, 8),
            FunctionArgument("by_value", "skTiles", None, 4),
            FunctionArgument("by_value", "skWgs", None, 4),
        ],
    )

    compile("generated_gemm", asm_str, arch, output_folder, gemm_config)
