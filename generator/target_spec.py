from __future__ import annotations
from enum import Enum, auto
from dataclasses import dataclass
from typing import Dict, Optional


class ArchitectureFamily(Enum):
    CDNA = auto()
    RDNA = auto()


class RegFileModel(Enum):
    DISJOINT_AGPR_VGPR = auto()  # CDNA1/2: Separate 256 VGPR + 256 AGPR
    UNIFIED = auto()             # CDNA3/4: Unified 512 physical vector register pool
    VGPR_ONLY = auto()           # RDNA3/4: No AGPR, VGPR only


@dataclass(frozen=True)
class TargetSpec:
    name: str
    family: ArchitectureFamily
    wavefront_size: int
    max_vgpr: int
    max_sgpr: int
    max_agpr: int
    reg_file_model: RegFileModel
    lds_num_banks: int
    lds_bank_bytes: int = 4
    max_lds_bytes: int = 65536
    fp8_format: str = "fnuz"  # "fnuz" (CDNA3) or "ocp" (CDNA4 / RDNA4)
    isa_dialect: str = "gfx9"  # "gfx9" (CDNA) or "gfx12" (RDNA4)
    has_asm_fa2: bool = False
    has_asm_fd: bool = False
    has_skinny_fp8_mfma: bool = False
    has_hip_fd: bool = False
    has_hip_fa2: bool = False
    has_skinny_fp8_wmma: bool = False

    @property
    def fp8_max(self) -> float:
        return 240.0 if self.fp8_format == "fnuz" else 448.0

    @property
    def torch_fp8_dtype_name(self) -> str:
        return "float8_e4m3fnuz" if self.fp8_format == "fnuz" else "float8_e4m3fn"


# CDNA 2 (MI200 series, e.g. MI210 / MI250X)
GFX90A = TargetSpec(
    name="gfx90a",
    family=ArchitectureFamily.CDNA,
    wavefront_size=64,
    max_vgpr=256,
    max_sgpr=104,
    max_agpr=256,
    reg_file_model=RegFileModel.DISJOINT_AGPR_VGPR,
    lds_num_banks=64,
    lds_bank_bytes=4,
    max_lds_bytes=65536,
    fp8_format="fnuz",
    isa_dialect="gfx9",
)

# CDNA 3 (MI300 series, e.g. MI300A / MI300X)
GFX942 = TargetSpec(
    name="gfx942",
    family=ArchitectureFamily.CDNA,
    wavefront_size=64,
    max_vgpr=512,
    max_sgpr=104,
    max_agpr=256,
    reg_file_model=RegFileModel.UNIFIED,
    lds_num_banks=64,
    lds_bank_bytes=4,
    max_lds_bytes=65536,
    fp8_format="fnuz",
    isa_dialect="gfx9",
    has_asm_fa2=True,
    has_asm_fd=True,
    has_skinny_fp8_mfma=True,
)

# CDNA 4 (MI350 series)
GFX950 = TargetSpec(
    name="gfx950",
    family=ArchitectureFamily.CDNA,
    wavefront_size=64,
    max_vgpr=512,
    max_sgpr=104,
    max_agpr=256,
    reg_file_model=RegFileModel.UNIFIED,
    lds_num_banks=64,
    lds_bank_bytes=4,
    max_lds_bytes=65536,
    fp8_format="ocp",
    isa_dialect="gfx9",
)

# RDNA 3 (e.g. RX 7900 XTX)
GFX1100 = TargetSpec(
    name="gfx1100",
    family=ArchitectureFamily.RDNA,
    wavefront_size=32,
    max_vgpr=256,
    max_sgpr=104,
    max_agpr=0,
    reg_file_model=RegFileModel.VGPR_ONLY,
    lds_num_banks=32,
    lds_bank_bytes=4,
    max_lds_bytes=65536,
    fp8_format="ocp",
    isa_dialect="gfx11",
)

# RDNA 4 (e.g. RX 9070 / 9070 XT)
GFX1200 = TargetSpec(
    name="gfx1200",
    family=ArchitectureFamily.RDNA,
    wavefront_size=32,
    max_vgpr=256,
    max_sgpr=104,
    max_agpr=0,
    reg_file_model=RegFileModel.VGPR_ONLY,
    lds_num_banks=32,
    lds_bank_bytes=4,
    max_lds_bytes=65536,
    fp8_format="ocp",
    isa_dialect="gfx12",
    has_hip_fd=True,
    has_hip_fa2=True,
    has_skinny_fp8_wmma=True,
)

GFX1201 = TargetSpec(
    name="gfx1201",
    family=ArchitectureFamily.RDNA,
    wavefront_size=32,
    max_vgpr=256,
    max_sgpr=104,
    max_agpr=0,
    reg_file_model=RegFileModel.VGPR_ONLY,
    lds_num_banks=32,
    lds_bank_bytes=4,
    max_lds_bytes=65536,
    fp8_format="ocp",
    isa_dialect="gfx12",
    has_asm_fa2=True,
    has_hip_fd=True,
    has_hip_fa2=True,
    has_skinny_fp8_wmma=True,
)

TARGET_SPECS: Dict[str, TargetSpec] = {
    "gfx90a": GFX90A,
    "gfx942": GFX942,
    "gfx950": GFX950,
    "gfx1100": GFX1100,
    "gfx1200": GFX1200,
    "gfx1201": GFX1201,
}


def get_target_spec(arch: str) -> Optional[TargetSpec]:
    """Resolve a ROCm gcnArchName (e.g. 'gfx942:sramecc+:xnack-') to its TargetSpec."""
    if not arch:
        return None
    base = arch.split(":", 1)[0].strip().lower()
    return TARGET_SPECS.get(base)
