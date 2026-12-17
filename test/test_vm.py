import struct
import numpy as np
from vm.gcn_virtual_machine import GcnVirtualMachine
from generator.generator import AccVgpr, AccVgprRange, Vgpr, VgprRange, Sgpr, SgprRange, GpuContext

vm = GcnVirtualMachine(104, 256, 64)


def test_s_mov_b32():
    vm.s_mov_b32(Sgpr(3), 5)
    assert vm.s[3] == 5
    vm.s_mov_b32(Sgpr(2), Sgpr(3))
    assert vm.s[2] == 5


def test_s_mov_b64():
    vm.s_mov_b32(Sgpr(2), 5)
    vm.s_mov_b32(Sgpr(3), 6)
    vm.s_mov_b64(SgprRange(0, 2), SgprRange(2, 2))
    assert vm.s[0] == 5
    assert vm.s[1] == 6


def test_s_lshl_b32():
    vm.s_mov_b32(Sgpr(1), 1)
    vm.s_lshl_b32(Sgpr(0), Sgpr(1), 3)
    assert vm.s[0] == (1 << 3)


def test_s_lshr_b32():
    vm.s_mov_b32(Sgpr(1), 16)
    vm.s_lshr_b32(Sgpr(0), Sgpr(1), 3)
    assert vm.s[0] == (16 >> 3)


def test_s_mul_i32():
    vm.s_mov_b32(Sgpr(1), 16)
    vm.s_mul_i32(Sgpr(0), Sgpr(1), 3)
    assert vm.s[0] == 16 * 3


def test_s_add_i32():
    vm.s_mov_b32(Sgpr(1), 16)
    vm.s_add_i32(Sgpr(0), Sgpr(1), 3)
    assert vm.s[0] == 16 + 3


def test_s_sub_i32():
    vm.s_mov_b32(Sgpr(1), 16)
    vm.s_sub_i32(Sgpr(0), Sgpr(1), 3)
    assert vm.s[0] == 16 - 3


def test_s_and_b32():
    vm.s_mov_b32(Sgpr(1), 16)
    vm.s_and_b32(Sgpr(0), Sgpr(1), 3)
    assert vm.s[0] == 16 & 3


def test_simple_program():
    context = GpuContext()
    context.s_mov_b32(Sgpr(0), 9)
    context.s_mul_i32(Sgpr(0), Sgpr(0), 4)
    context.s_mov_b32(Sgpr(1), 3)
    context.s_add_i32(Sgpr(0), Sgpr(0), Sgpr(1))
    vm.run(context)
    assert vm.s[0] == 39

def test_s_div_u32():
    context = GpuContext()
    context.s_mov_b32(Sgpr(0), 9)
    context.s_mov_b32(Sgpr(1), 5)
    context.s_div_u32(Sgpr(2), Sgpr(3), Sgpr(0), Sgpr(1))
    vm.run(context)
    assert vm.s[2] == 1
    assert vm.s[3] == 4

def test_s_div_u32_equal():
    context = GpuContext()
    context.s_mov_b32(Sgpr(0), 5)
    context.s_mov_b32(Sgpr(1), 5)
    context.s_div_u32(Sgpr(2), Sgpr(3), Sgpr(0), Sgpr(1))
    vm.run(context)
    assert vm.s[2] == 1
    assert vm.s[3] == 0

def test_s_div_u32_exact_multiple():
    context = GpuContext()
    context.s_mov_b32(Sgpr(0), 16)
    context.s_mov_b32(Sgpr(1), 8)
    context.s_div_u32(Sgpr(2), Sgpr(3), Sgpr(0), Sgpr(1))
    vm.run(context)
    assert vm.s[2] == 2
    assert vm.s[3] == 0

def test_s_div_u32_zero_quotient():
    context = GpuContext()
    context.s_mov_b32(Sgpr(0), 4)
    context.s_mov_b32(Sgpr(1), 5)
    context.s_div_u32(Sgpr(2), Sgpr(3), Sgpr(0), Sgpr(1))
    vm.run(context)
    assert vm.s[2] == 0
    assert vm.s[3] == 4

def test_v_mov_b32_const():
    context = GpuContext()
    context.v_mov_b32(Vgpr(2), 4)
    vm.run(context)
    assert all(i == 4 for i in vm.v[2])

def test_v_mov_b32_float():
    context = GpuContext()
    context.v_mov_b32(Vgpr(2), 4.)
    vm.run(context)
    assert all(struct.unpack("f", int.to_bytes(i, 4, "little"))[0] == 4. for i in vm.v[2])

def test_v_mov_b32_sgpr():
    context = GpuContext()
    context.s_mov_b32(Sgpr(0), 9)
    context.v_mov_b32(Vgpr(2), Sgpr(0))
    vm.run(context)
    assert all(i == 9 for i in vm.v[2])

def test_v_mov_b32_vgpr():
    context = GpuContext()
    context.v_mov_b32(Vgpr(0), 5)
    context.v_mov_b32(Vgpr(2), Vgpr(0))
    vm.run(context)
    assert all(i == 5 for i in vm.v[2])

def test_v_add_u32():
    context = GpuContext()
    context.v_mov_b32(Vgpr(1), 2)
    context.v_add_u32(Vgpr(2), Vgpr(1), 4)
    vm.run(context)
    assert all(i == 6 for i in vm.v[2])

def test_v_lshl_b32():
    context = GpuContext()
    context.v_mov_b32(Vgpr(1), 2)
    context.v_lshlrev_b32(Vgpr(2), 3, Vgpr(1))
    vm.run(context)
    assert all(i == (2 << 3) for i in vm.v[2])

def test_v_lshr_b32():
    context = GpuContext()
    context.v_mov_b32(Vgpr(1), 16)
    context.v_lshrrev_b32(Vgpr(2), 3, Vgpr(1))
    vm.run(context)
    assert all(i == (16 >> 3) for i in vm.v[2])


def test_v_mul_lo_u32():
    context = GpuContext()
    context.v_mov_b32(Vgpr(1), 3)
    context.v_mul_lo_u32(Vgpr(0), Vgpr(1), 2)
    vm.run(context)
    assert all(i == 6 for i in vm.v[0])


def test_v_mul_f32():
    context = GpuContext()
    a = int.from_bytes(struct.pack("f", 3.14), "little")
    b = int.from_bytes(struct.pack("f", 55.66), "little")
    context.v_mov_b32(Vgpr(1), a)
    context.v_mul_f32(Vgpr(0), Vgpr(1), b)
    vm.run(context)
    assert all(abs(struct.unpack("f", int.to_bytes(i, 4, "little"))[0] - (3.14 * 55.66)) < 1e-5 for i in vm.v[0])

def test_v_fma_f32():
    context = GpuContext()
    a = int.from_bytes(struct.pack("f", 1.0), "little")
    b = int.from_bytes(struct.pack("f", 2.0), "little")
    c = int.from_bytes(struct.pack("f", 3.0), "little")
    context.v_mov_b32(Vgpr(1), a)
    context.v_mov_b32(Vgpr(2), b)
    context.v_mov_b32(Vgpr(0), c)
    context.v_fma_f32(Vgpr(0), Vgpr(1), Vgpr(2), Vgpr(0))
    vm.run(context)
    assert all(abs(struct.unpack("f", int.to_bytes(i, 4, "little"))[0]-(1.0*2.0+3.0)) < 1e-5 for i in vm.v[0])

def test_v_accvgpr_write_b32():
    context = GpuContext()
    context.v_mov_b32(Vgpr(1), 9)
    context.v_accvgpr_write_b32(AccVgpr(0), Vgpr(1))
    vm.run(context)
    assert all(i == 9 for i in vm.a[0])

def test_v_accvgpr_read_b32():
    context = GpuContext()
    context.v_accvgpr_write_b32(AccVgpr(1), 9)
    context.v_accvgpr_read_b32(Vgpr(0), AccVgpr(1))
    vm.run(context)
    assert all(i == 9 for i in vm.v[0])

def test_buffer_load_dword():
    for i in range(0, len(vm.vmem), 4):
        vm.vmem.mem[i:i+4] = int.to_bytes(i//4, 4, "little")

    context = GpuContext()
    context.s_mov_b32(Sgpr(0), 0)
    context.s_mov_b32(Sgpr(1), 0)
    context.s_mov_b32(Sgpr(2), len(vm.vmem))
    context.s_mov_b32(Sgpr(3), 0)
    context.s_mov_b32(Sgpr(4), 0)

    for i in range(len(vm.v[0])):
        vm.v[0][i] = i * 4

    context.buffer_load_dword(Vgpr(1), Vgpr(0), SgprRange(0, 4), Sgpr(4), 0)
    vm.run(context)

    for idx, val in enumerate(vm.v[1]):
        assert val == idx


def test_buffer_load_dwordx2():
    for i in range(0, len(vm.vmem), 8):
        vm.vmem.mem[i:i+8] = int.to_bytes(i//8, 8, "little")

    context = GpuContext()
    context.s_mov_b32(Sgpr(0), 0)
    context.s_mov_b32(Sgpr(1), 0)
    context.s_mov_b32(Sgpr(2), len(vm.vmem))
    context.s_mov_b32(Sgpr(3), 0)
    context.s_mov_b32(Sgpr(4), 0)

    for i in range(len(vm.v[0])):
        vm.v[0][i] = i * 8

    context.buffer_load_dwordx2(VgprRange(2, 2), Vgpr(0), SgprRange(0, 4), Sgpr(4), 0)
    vm.run(context)

    for idx, vals in enumerate(zip(vm.v[2], vm.v[3])):
        assert (vals[0] | (vals[1] << 32)) == idx

def test_buffer_load_dwordx4():
    for i in range(0, len(vm.vmem), 16):
        vm.vmem.mem[i:i+16] = int.to_bytes(i//16, 16, "little")

    context = GpuContext()
    context.s_mov_b32(Sgpr(0), 0)
    context.s_mov_b32(Sgpr(1), 0)
    context.s_mov_b32(Sgpr(2), len(vm.vmem))
    context.s_mov_b32(Sgpr(3), 0)
    context.s_mov_b32(Sgpr(4), 0)

    for i in range(len(vm.v[0])):
        vm.v[0][i] = i * 16

    context.buffer_load_dwordx4(VgprRange(2, 4), Vgpr(0), SgprRange(0, 4), Sgpr(4), 0)
    vm.run(context)

    for idx, vals in enumerate(zip(vm.v[2], vm.v[3], vm.v[4], vm.v[5])):
        assert (vals[0] | (vals[1] << 32) | (vals[2] << 64) | (vals[3] << 96)) == idx

def test_buffer_store_dword():
    context = GpuContext()
    context.s_mov_b32(Sgpr(0), 0)
    context.s_mov_b32(Sgpr(1), 0)
    context.s_mov_b32(Sgpr(2), len(vm.vmem))
    context.s_mov_b32(Sgpr(3), 0)
    context.s_mov_b32(Sgpr(4), 0)

    for i in range(len(vm.v[0])):
        vm.v[0][i] = i * 4
        vm.v[1][i] = i

    context.buffer_store_dword(Vgpr(1), Vgpr(0), SgprRange(0, 4), Sgpr(4), 0)
    vm.run(context)

    for i in range(0, vm.wavefront_size*4, 4):
        assert int.from_bytes(vm.vmem.mem[i:i+4], "little") == i // 4

def test_buffer_store_dwordx2():
    context = GpuContext()
    context.s_mov_b32(Sgpr(0), 0)
    context.s_mov_b32(Sgpr(1), 0)
    context.s_mov_b32(Sgpr(2), len(vm.vmem))
    context.s_mov_b32(Sgpr(3), 0)
    context.s_mov_b32(Sgpr(4), 0)

    for i in range(len(vm.v[0])):
        vm.v[0][i] = i * 8
        vm.v[2][i] = i
        vm.v[3][i] = i >> 32

    context.buffer_store_dwordx2(VgprRange(2, 2), Vgpr(0), SgprRange(0, 4), Sgpr(4), 0)
    vm.run(context)

    for i in range(0, vm.wavefront_size*8, 8):
        assert int.from_bytes(vm.vmem.mem[i:i+8], "little") == i // 8

def test_buffer_store_dwordx4():
    context = GpuContext()
    context.s_mov_b32(Sgpr(0), 0)
    context.s_mov_b32(Sgpr(1), 0)
    context.s_mov_b32(Sgpr(2), len(vm.vmem))
    context.s_mov_b32(Sgpr(3), 0)
    context.s_mov_b32(Sgpr(4), 0)

    for i in range(len(vm.v[0])):
        vm.v[0][i] = i * 16
        vm.v[2][i] = i
        vm.v[3][i] = i >> 32
        vm.v[4][i] = i >> 64
        vm.v[5][i] = i >> 96

    context.buffer_store_dwordx4(VgprRange(2, 4), Vgpr(0), SgprRange(0, 4), Sgpr(4), 0)
    vm.run(context)

    for i in range(0, vm.wavefront_size*16, 16):
        assert int.from_bytes(vm.vmem.mem[i:i+16], "little") == i // 16

def _test_ds_write_template(num_bytes_per_load: int):
    context = GpuContext()

    for i in range(len(vm.v[0])):
        vm.v[0][i] = i * num_bytes_per_load

    for i in range(len(vm.v[1])):
        vm.v[1][i] = i

        if num_bytes_per_load >= 8:
            vm.v[2][i] = (i >> 32)

        if num_bytes_per_load >= 16:
            vm.v[3][i] = (i >> 64)
            vm.v[4][i] = (i >> 96)

    if num_bytes_per_load == 4:
        context.ds_write_b32(Vgpr(0), Vgpr(1), 0)
    elif num_bytes_per_load == 8:
        context.ds_write_b64(Vgpr(0), VgprRange(1, 2), 0)
    else:
        context.ds_write_b128(Vgpr(0), VgprRange(1, 4), 0)
    context.s_waitcnt(vmcnt=None, lgkmcnt=0)
    vm.run(context)

    for i in range(vm.wavefront_size):
        assert int.from_bytes(vm.lds.mem[num_bytes_per_load*i:num_bytes_per_load*i+num_bytes_per_load], "little") == i

def test_ds_write_b32():
    _test_ds_write_template(4)

def test_ds_write_b64():
    _test_ds_write_template(8)

def test_ds_write_b128():
    _test_ds_write_template(16)

def _test_ds_read_template(num_bytes_per_load: int):
    for i in range(vm.wavefront_size):
        vm.lds.mem[i*num_bytes_per_load:(i+1)*num_bytes_per_load] = int.to_bytes(i, num_bytes_per_load, "little")
        vm.v[0][i] = i*num_bytes_per_load

    context = GpuContext()
    if num_bytes_per_load == 4:
        context.ds_read_b32(Vgpr(1), Vgpr(0), 0)
    elif num_bytes_per_load == 8:
        context.ds_read_b64(VgprRange(1, 2), Vgpr(0), 0)
    else:
        context.ds_read_b128(VgprRange(1, 4), Vgpr(0), 0)
    vm.run(context)

    for i in range(vm.wavefront_size):
        if num_bytes_per_load == 4:
            assert vm.v[1][i] == i
        elif num_bytes_per_load == 8:
            assert vm.v[1][i] == i
            assert vm.v[2][i] == (i >> 32)
        else:
            assert vm.v[1][i] == i
            assert vm.v[2][i] == (i >> 32)
            assert vm.v[3][i] == (i >> 64)
            assert vm.v[4][i] == (i >> 96)

def test_ds_read_b32():
    _test_ds_read_template(4)

def test_ds_read_b64():
    _test_ds_read_template(8)

def test_ds_read_b128():
    _test_ds_read_template(16)

def test_ds_read2_b64():
    context = GpuContext()
    vm = GcnVirtualMachine(104, 256, 64)
    val0 = 0x1122334455667788
    val1 = 0x8877665544332211
    vm.lds.mem[:8] = int.to_bytes(val0, 8, "little")
    vm.lds.mem[32:40] = int.to_bytes(val1, 8, "little")

    context.v_mov_b32(Vgpr(0), 0)
    context.ds_read2_b64(VgprRange(1, 4), Vgpr(0), 0, 4)
    context.s_waitcnt(lgkmcnt=0)
    vm.run(context)

    d0_expected = val0 & 0xFFFFFFFF
    d1_expected = (val0 >> 32) & 0xFFFFFFFF
    d2_expected = val1 & 0xFFFFFFFF
    d3_expected = (val1 >> 32) & 0xFFFFFFFF
    for i in range(64):
        assert vm.v[1][i] == d0_expected
        assert vm.v[2][i] == d1_expected
        assert vm.v[3][i] == d2_expected
        assert vm.v[4][i] == d3_expected

def _test_s_load_template(num_bytes_per_load: int):
    context = GpuContext()
    vm.smem.mem[:num_bytes_per_load] = int.to_bytes(9, num_bytes_per_load, "little")
    context.s_mov_b32(Sgpr(0), 0)
    context.s_mov_b32(Sgpr(1), 0)

    if num_bytes_per_load == 4:
        context.s_load_dword(Sgpr(2), SgprRange(0, 2), 0)
        context.s_waitcnt(lgkmcnt=0)
        vm.run(context)
        assert vm.s[2] == 9
    elif num_bytes_per_load == 8:
        context.s_load_dwordx2(SgprRange(2, 2), SgprRange(0, 2), 0)
        context.s_waitcnt(lgkmcnt=0)
        vm.run(context)
        assert (vm.s[2] | (vm.s[3] << 32)) == 9
    elif num_bytes_per_load == 16:
        context.s_load_dwordx4(SgprRange(2, 4), SgprRange(0, 2), 0)
        context.s_waitcnt(lgkmcnt=0)
        vm.run(context)
        assert (vm.s[2] | (vm.s[3] << 32) | (vm.s[4] << 64) | (vm.s[5] << 96)) == 9

def test_s_load_dword():
    _test_s_load_template(4)

def test_s_load_dwordx2():
    _test_s_load_template(8)

def test_s_load_dwordx4():
    _test_s_load_template(16)

def test_v_mfma_f32_16x16x4f32():
    for i in range(vm.wavefront_size):
        v = int.from_bytes(struct.pack("f", float(i)), "little")
        vm.v[0][i] = v
        vm.v[1][i] = v
        vm.a[0][i] = v
        vm.a[1][i] = v
        vm.a[2][i] = v
        vm.a[3][i] = v

    c = vm.accvgpr_to_ndarray(AccVgprRange(0, 4), 16, 16, 4)
    context = GpuContext()
    context.v_mfma_f32_16x16x4f32(AccVgprRange(0, 4), Vgpr(0), Vgpr(1), AccVgprRange(0, 4))
    vm.run(context)
    d = vm.accvgpr_to_ndarray(AccVgprRange(0, 4), 16, 16, 4)
    a = vm.vgpr_to_ndarray(Vgpr(0), 16, 4)
    b = vm.vgpr_to_ndarray(Vgpr(1), 16, 4)
    ref = b.T @ a + c
    assert np.allclose(d, ref)

def test_v_mfma_f32_32x32x2f32():
    for i in range(vm.wavefront_size):
        v = int.from_bytes(struct.pack("f", float(i%7)), "little")
        vm.v[0][i] = v
        vm.v[1][i] = v
        for j in range(16):
            vm.a[j][i] = 0

    c = vm.accvgpr_to_ndarray(AccVgprRange(0, 16), 32, 32, 2)
    context = GpuContext()
    context.v_mfma_f32_32x32x2f32(AccVgprRange(0, 16), Vgpr(0), Vgpr(1), AccVgprRange(0, 16))
    vm.run(context)
    d = vm.accvgpr_to_ndarray(AccVgprRange(0, 16), 32, 32, 2)
    a = vm.vgpr_to_ndarray(Vgpr(0), 32, 2)
    b = vm.vgpr_to_ndarray(Vgpr(1), 32, 2)
    ref = b.T @ a + c
    assert np.allclose(d, ref)

def test_v_mfma_f32_32x32x8f16():
    mat_a_ref = np.zeros((32, 8), dtype=np.float32)
    mat_b_ref = np.zeros((8, 32), dtype=np.float32)

    for i in range(vm.wavefront_size):
        row = i % 32
        col = i % 32
        k_base = (i // 32) * 4

        f_a = [float((i + k) % 9 - 4) for k in range(4)]
        u16_a0 = int.from_bytes(struct.pack("e", f_a[0]), "little")
        u16_a1 = int.from_bytes(struct.pack("e", f_a[1]), "little")
        u16_a2 = int.from_bytes(struct.pack("e", f_a[2]), "little")
        u16_a3 = int.from_bytes(struct.pack("e", f_a[3]), "little")
        vm.v[0][i] = u16_a0 | (u16_a1 << 16)
        vm.v[1][i] = u16_a2 | (u16_a3 << 16)
        for k in range(4):
            mat_a_ref[row, k_base + k] = f_a[k]

        f_b = [float((i * 2 + k) % 7 - 3) for k in range(4)]
        u16_b0 = int.from_bytes(struct.pack("e", f_b[0]), "little")
        u16_b1 = int.from_bytes(struct.pack("e", f_b[1]), "little")
        u16_b2 = int.from_bytes(struct.pack("e", f_b[2]), "little")
        u16_b3 = int.from_bytes(struct.pack("e", f_b[3]), "little")
        vm.v[2][i] = u16_b0 | (u16_b1 << 16)
        vm.v[3][i] = u16_b2 | (u16_b3 << 16)
        for k in range(4):
            mat_b_ref[k_base + k, col] = f_b[k]

        for j in range(16):
            vm.a[j][i] = 0

    c = vm.accvgpr_to_ndarray(AccVgprRange(0, 16), 32, 32, 2)
    context = GpuContext()
    context.v_mfma_f32_32x32x8f16(
        AccVgprRange(0, 16), VgprRange(0, 2), VgprRange(2, 2), AccVgprRange(0, 16)
    )
    vm.run(context)
    d = vm.accvgpr_to_ndarray(AccVgprRange(0, 16), 32, 32, 2)
    ref = (mat_a_ref @ mat_b_ref).T + c
    assert np.allclose(d, ref)

def test_v_mfma_f32_16x16x16f16():
    mat_a_ref = np.zeros((16, 16), dtype=np.float32)
    mat_b_ref = np.zeros((16, 16), dtype=np.float32)

    for i in range(vm.wavefront_size):
        row = i % 16
        col = i % 16
        k_base = (i // 16) * 4

        f_a = [float((i + k) % 9 - 4) for k in range(4)]
        u16_a0 = int.from_bytes(struct.pack("e", f_a[0]), "little")
        u16_a1 = int.from_bytes(struct.pack("e", f_a[1]), "little")
        u16_a2 = int.from_bytes(struct.pack("e", f_a[2]), "little")
        u16_a3 = int.from_bytes(struct.pack("e", f_a[3]), "little")
        vm.v[0][i] = u16_a0 | (u16_a1 << 16)
        vm.v[1][i] = u16_a2 | (u16_a3 << 16)
        for k in range(4):
            mat_a_ref[row, k_base + k] = f_a[k]

        f_b = [float((i * 2 + k) % 7 - 3) for k in range(4)]
        u16_b0 = int.from_bytes(struct.pack("e", f_b[0]), "little")
        u16_b1 = int.from_bytes(struct.pack("e", f_b[1]), "little")
        u16_b2 = int.from_bytes(struct.pack("e", f_b[2]), "little")
        u16_b3 = int.from_bytes(struct.pack("e", f_b[3]), "little")
        vm.v[2][i] = u16_b0 | (u16_b1 << 16)
        vm.v[3][i] = u16_b2 | (u16_b3 << 16)
        for k in range(4):
            mat_b_ref[k_base + k, col] = f_b[k]

        for j in range(4):
            vm.a[j][i] = 0

    c = vm.accvgpr_to_ndarray(AccVgprRange(0, 4), 16, 16, 4)
    context = GpuContext()
    context.v_mfma_f32_16x16x16f16(
        AccVgprRange(0, 4), VgprRange(0, 2), VgprRange(2, 2), AccVgprRange(0, 4)
    )
    vm.run(context)
    d = vm.accvgpr_to_ndarray(AccVgprRange(0, 4), 16, 16, 4)
    ref = (mat_a_ref @ mat_b_ref).T + c
    assert np.allclose(d, ref)

def test_run_sgemm_16x16x4():
    from generator.generator import gemm, GemmOptimizations, GemmSolutionConfig, DataType, FunctionArgument
    gemm_config = GemmSolutionConfig(
        DataType.FP32,
        DataType.FP32,
        DataType.FP32,
        DataType.FP32,
        (16, 16, 1, 4),
        (1, 1),
        (1, 1),
        16,
        False,
        False,
    )
    opt = GemmOptimizations(1)
    opt.plr = 1
    context = GpuContext()
    kern_args = [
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
    ]
    m, n, k = 16, 16, 64

    #setup thread ID
    for i in range(vm.wavefront_size):
        vm.v[0][i] = i

    #setup kern arg addr
    vm.s[0] = 0
    vm.s[1] = 0
    vm.s[2] = 0
    vm.s[3] = 0
    a_offset, a_size = 0, m * k * 4
    b_offset, b_size = a_size, n * k * 4
    c_offset, c_size = a_size + b_size, n * m * 4
    d_offset, d_size = a_size + b_size + c_size, n * m * 4

    vm.smem.mem[:8] = int.to_bytes(a_offset, 8, "little")
    vm.smem.mem[8:16] = int.to_bytes(b_offset, 8, "little")
    vm.smem.mem[16:24] = int.to_bytes(c_offset, 8, "little")
    vm.smem.mem[24:32] = int.to_bytes(d_offset, 8, "little")
    vm.smem.mem[32:36] = int.to_bytes(m, 4, "little")
    vm.smem.mem[36:40] = int.to_bytes(n, 4, "little")
    vm.smem.mem[40:44] = int.to_bytes(k, 4, "little")
    vm.smem.mem[44:48] = int.to_bytes(m, 4, "little")
    vm.smem.mem[48:52] = int.to_bytes(k, 4, "little")
    vm.smem.mem[52:56] = int.to_bytes(m, 4, "little")
    vm.smem.mem[56:60] = int.to_bytes(m, 4, "little")
    vm.smem.mem[60:64] = struct.pack("f", 1.0)
    vm.smem.mem[64:68] = struct.pack("f", 1.0)
    vm.smem.mem[68:72] = int.to_bytes(1, 4, "little")
    vm.smem.mem[72:76] = int.to_bytes(1, 4, "little")
    a, b, c = np.arange(0, m*k, 1, dtype=np.float32), np.arange(0, n*k, 1, dtype=np.float32), np.ones(m*n, dtype=np.float32)
    vm.vmem.mem[a_offset:a_offset+a_size] = bytearray(a)
    vm.vmem.mem[b_offset:b_offset+b_size] = bytearray(b)
    vm.vmem.mem[c_offset:c_offset+c_size] = bytearray(c)

    kern_src = gemm(
        context,
        "gemm",
        "gfx90a:xnack-",
        gemm_config,
        opt,
        kern_args
    )

    print(kern_src)

    vm.run(context)
    raw_d = vm.vmem.mem[d_offset:d_offset+d_size]
    d_from_accvgpr = vm.accvgpr_to_ndarray(AccVgprRange(0, 4), 16, 16, 4)
    d = np.frombuffer(raw_d, dtype=np.float32).reshape(n, m)
    a_mat = a.reshape(64, 16)
    b_mat = b.reshape(16, 64)
    c_mat = c.reshape(16, 16)
    ref_d = (b_mat @ a_mat) + c_mat
    assert np.allclose(d_from_accvgpr, d, 1e-5)
    assert np.allclose(d, ref_d, 1e-5)

def test_run_sgemm_32x32x2():
    from generator.generator import gemm, GemmOptimizations, GemmSolutionConfig, DataType, FunctionArgument
    gemm_config = GemmSolutionConfig(
        DataType.FP32,
        DataType.FP32,
        DataType.FP32,
        DataType.FP32,
        (32, 32, 1, 2),
        (1, 1),
        (1, 1),
        16,
        False,
        False,
    )
    opt = GemmOptimizations(1)
    opt.plr = 1
    context = GpuContext()
    kern_args = [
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
    ]
    m, n, k = 32, 32, 64

    #setup thread ID
    for i in range(vm.wavefront_size):
        vm.v[0][i] = i

    #setup kern arg addr
    vm.s[0] = 0
    vm.s[1] = 0
    vm.s[2] = 0
    vm.s[3] = 0
    a_offset, a_size = 0, m * k * 4
    b_offset, b_size = a_size, n * k * 4
    c_offset, c_size = a_size + b_size, n * m * 4
    d_offset, d_size = a_size + b_size + c_size, n * m * 4

    vm.smem.mem[:8] = int.to_bytes(a_offset, 8, "little")
    vm.smem.mem[8:16] = int.to_bytes(b_offset, 8, "little")
    vm.smem.mem[16:24] = int.to_bytes(c_offset, 8, "little")
    vm.smem.mem[24:32] = int.to_bytes(d_offset, 8, "little")
    vm.smem.mem[32:36] = int.to_bytes(m, 4, "little")
    vm.smem.mem[36:40] = int.to_bytes(n, 4, "little")
    vm.smem.mem[40:44] = int.to_bytes(k, 4, "little")
    vm.smem.mem[44:48] = int.to_bytes(m, 4, "little")
    vm.smem.mem[48:52] = int.to_bytes(k, 4, "little")
    vm.smem.mem[52:56] = int.to_bytes(m, 4, "little")
    vm.smem.mem[56:60] = int.to_bytes(m, 4, "little")
    vm.smem.mem[60:64] = struct.pack("f", 1.0)
    vm.smem.mem[64:68] = struct.pack("f", 1.0)
    vm.smem.mem[68:72] = int.to_bytes(1, 4, "little")
    vm.smem.mem[72:76] = int.to_bytes(1, 4, "little")
    a, b, c = np.arange(0, m*k, 1, dtype=np.float32), np.arange(0, n*k, 1, dtype=np.float32), np.ones(m*n, dtype=np.float32)
    vm.vmem.mem[a_offset:a_offset+a_size] = bytearray(a)
    vm.vmem.mem[b_offset:b_offset+b_size] = bytearray(b)
    vm.vmem.mem[c_offset:c_offset+c_size] = bytearray(c)

    gemm(
        context,
        "gemm",
        "gfx90a:xnack-",
        gemm_config,
        opt,
        kern_args
    )

    vm.run(context)
    raw_d = vm.vmem.mem[d_offset:d_offset+d_size]
    d_from_accvgpr = vm.accvgpr_to_ndarray(AccVgprRange(0, 16), 32, 32, 2)
    d = np.frombuffer(raw_d, dtype=np.float32).reshape(n, m)
    a_mat = a.reshape(k, m)
    b_mat = b.reshape(n, k)
    c_mat = c.reshape(m, n)
    ref_d = (b_mat @ a_mat) + c_mat
    assert np.allclose(d_from_accvgpr, d, 1e-5)
    assert np.allclose(d, ref_d, 1e-5)


def test_wgm_reorganization():
    from generator.generator import gemm, GemmOptimizations, GemmSolutionConfig, DataType, FunctionArgument
    gemm_config = GemmSolutionConfig(
        DataType.FP32,
        DataType.FP32,
        DataType.FP32,
        DataType.FP32,
        (16, 16, 1, 4),
        (1, 1),
        (1, 1),
        16,
        False,
        False,
    )
    opt = GemmOptimizations(1)
    opt.wgm = 4
    context = GpuContext()
    
    # We generate the assembly for wgm = 4
    gemm(
        context,
        "gemm",
        "gfx90a:xnack-",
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
        ]
    )

    # Let's run the VM and check coordinate mapping logic
    # Grid shape: num_workgroups_x = 8, num_workgroups_y = 8
    # Input coordinates: wg_id_x = 3, wg_id_y = 2
    vm = GcnVirtualMachine(104, 256, 64)
    
    # Initialize thread IDs
    for i in range(vm.wavefront_size):
        vm.v[0][i] = i
        
    m, n, k = 16, 16, 64
    a_offset, a_size = 0, m * k * 4
    b_offset, b_size = a_size, n * k * 4
    c_offset, c_size = a_size + b_size, n * m * 4
    d_offset, d_size = a_size + b_size + c_size, n * m * 4

    vm.smem.mem[:8] = int.to_bytes(a_offset, 8, "little")
    vm.smem.mem[8:16] = int.to_bytes(b_offset, 8, "little")
    vm.smem.mem[16:24] = int.to_bytes(c_offset, 8, "little")
    vm.smem.mem[24:32] = int.to_bytes(d_offset, 8, "little")
    vm.smem.mem[32:36] = int.to_bytes(m, 4, "little")
    vm.smem.mem[36:40] = int.to_bytes(n, 4, "little")
    vm.smem.mem[40:44] = int.to_bytes(k, 4, "little")
    vm.smem.mem[44:48] = int.to_bytes(m, 4, "little")
    vm.smem.mem[48:52] = int.to_bytes(k, 4, "little")
    vm.smem.mem[52:56] = int.to_bytes(m, 4, "little")
    vm.smem.mem[56:60] = int.to_bytes(m, 4, "little")
    vm.smem.mem[60:64] = struct.pack("f", 1.0)
    vm.smem.mem[64:68] = struct.pack("f", 1.0)
    vm.smem.mem[68:72] = int.to_bytes(8, 4, "little") # numWorkgroupX = 8
    vm.smem.mem[72:76] = int.to_bytes(8, 4, "little") # numWorkgroupY = 8
    
    # Set input workgroup IDs
    vm.s[2] = 3  # wg_id_x
    vm.s[3] = 2  # wg_id_y
    
    # Set the pointer to kernel arguments (s[0:1] = 0)
    vm.s[0] = 0
    vm.s[1] = 0
    
    # We test multiple input coordinates
    for wg_y in range(8):
        for wg_x in range(8):
            # Re-initialize only the input registers and clear memory where needed
            # (or reset VM state)
            vm_test = GcnVirtualMachine(104, 256, 64)
            # Copy memory from vm to vm_test
            vm_test.smem.mem = vm.smem.mem[:]
            
            # Setup thread IDs
            for i in range(vm_test.wavefront_size):
                vm_test.v[0][i] = i
            
            vm_test.s[0] = 0
            vm_test.s[1] = 0
            vm_test.s[2] = wg_x
            vm_test.s[3] = wg_y
            
            # We run instructions
            vm_test.run(context)
            
            # Mathematical formula:
            z = wg_x + wg_y * 8
            expected_x = (z % 4) + (z // 4 // 8) * 4
            expected_y = (z // 4) % 8
            
            assert vm_test.s[2] == expected_x, f"wg_x={wg_x}, wg_y={wg_y} mapped to x={vm_test.s[2]} instead of {expected_x}"
            assert vm_test.s[3] == expected_y, f"wg_x={wg_x}, wg_y={wg_y} mapped to y={vm_test.s[3]} instead of {expected_y}"


def test_run_sgemm_16x16x4_map_k_idx():
    from generator.generator import gemm, GemmOptimizations, GemmSolutionConfig, DataType, FunctionArgument
    gemm_config = GemmSolutionConfig(
        DataType.FP32,
        DataType.FP32,
        DataType.FP32,
        DataType.FP32,
        (16, 16, 1, 4),
        (1, 1),
        (1, 1),
        16,
        False,
        False,
    )
    opt = GemmOptimizations(1)
    opt.plr = 1
    opt.map_k_idx = 4
    context = GpuContext()
    kern_args = [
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
    ]
    m, n, k = 64, 48, 64

    vm = GcnVirtualMachine(104, 256, 64)

    # Set input workgroup IDs
    vm.s[2] = 3  # wg_id_x = 3. Initial mapped_k_idx = (3 % 4) * 16 = 48.
    vm.s[3] = 2  # wg_id_y = 2
    
    # Grid sizes
    vm.s[53] = 4 # numWorkgroupX = 4 (64 / 16)
    vm.s[54] = 3 # numWorkgroupY = 3 (48 / 16)

    #setup thread ID
    for i in range(vm.wavefront_size):
        vm.v[0][i] = i

    #setup kern arg addr
    vm.s[0] = 0
    vm.s[1] = 0
    a_offset, a_size = 0, m * k * 4
    b_offset, b_size = a_size, n * k * 4
    c_offset, c_size = a_size + b_size, n * m * 4
    d_offset, d_size = a_size + b_size + c_size, n * m * 4

    vm.smem.mem[:8] = int.to_bytes(a_offset, 8, "little")
    vm.smem.mem[8:16] = int.to_bytes(b_offset, 8, "little")
    vm.smem.mem[16:24] = int.to_bytes(c_offset, 8, "little")
    vm.smem.mem[24:32] = int.to_bytes(d_offset, 8, "little")
    vm.smem.mem[32:36] = int.to_bytes(m, 4, "little")
    vm.smem.mem[36:40] = int.to_bytes(n, 4, "little")
    vm.smem.mem[40:44] = int.to_bytes(k, 4, "little")
    vm.smem.mem[44:48] = int.to_bytes(m, 4, "little")
    vm.smem.mem[48:52] = int.to_bytes(k, 4, "little")
    vm.smem.mem[52:56] = int.to_bytes(m, 4, "little")
    vm.smem.mem[56:60] = int.to_bytes(m, 4, "little")
    vm.smem.mem[60:64] = struct.pack("f", 1.0)
    vm.smem.mem[64:68] = struct.pack("f", 1.0)
    vm.smem.mem[68:72] = int.to_bytes(4, 4, "little") # numWorkgroupX
    vm.smem.mem[72:76] = int.to_bytes(3, 4, "little") # numWorkgroupY
    
    # Initialize inputs with known values
    a = np.arange(0, m*k, 1, dtype=np.float32)
    b = np.arange(0, n*k, 1, dtype=np.float32)
    c = np.ones(m*n, dtype=np.float32)
    vm.vmem.mem[a_offset:a_offset+a_size] = bytearray(a)
    vm.vmem.mem[b_offset:b_offset+b_size] = bytearray(b)
    vm.vmem.mem[c_offset:c_offset+c_size] = bytearray(c)

    gemm(
        context,
        "gemm",
        "gfx90a:xnack-",
        gemm_config,
        opt,
        kern_args
    )
    vm.run(context)
    raw_d = vm.vmem.mem[d_offset:d_offset+d_size]
    d_from_accvgpr = vm.accvgpr_to_ndarray(AccVgprRange(0, 4), 16, 16, 4)
    d = np.frombuffer(raw_d, dtype=np.float32).reshape(n, m)
    
    a_mat = a.reshape(64, 64)   # (k, m) -> (64, 64)
    b_mat = b.reshape(48, 64)   # (n, k) -> (48, 64)
    c_mat = c.reshape(48, 64)   # (n, m) -> (48, 64)
    ref_d = (b_mat @ a_mat) + c_mat
    
    # Slices for wg_id_x = 3, wg_id_y = 2
    # Row in NumPy is N: wg_id_y * 16 = 32 to 48
    # Col in NumPy is M: wg_id_x * 16 = 48 to 64
    d_slice = d[32:48, 48:64]
    ref_slice = ref_d[32:48, 48:64]
    
    assert np.allclose(d_from_accvgpr, d_slice, 1e-5)
    assert np.allclose(d_slice, ref_slice, 1e-5)


def test_run_sgemm_16x16x4_triple_buffered():
    from generator.generator import gemm, GemmOptimizations, GemmSolutionConfig, DataType, FunctionArgument
    gemm_config = GemmSolutionConfig(
        DataType.FP32,
        DataType.FP32,
        DataType.FP32,
        DataType.FP32,
        (16, 16, 1, 4),
        (1, 1),
        (1, 1),
        16,
        False,
        False,
        vmem_stage=2, # triple buffering
    )
    opt = GemmOptimizations(1)
    opt.plr = 1
    context = GpuContext()
    kern_args = [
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
    ]
    # Matrix sizes
    m, n, k = 64, 48, 64

    vm = GcnVirtualMachine(104, 256, 64)

    # Set input workgroup IDs
    vm.s[2] = 3  # wg_id_x = 3
    vm.s[3] = 2  # wg_id_y = 2
    
    # Grid sizes
    vm.s[53] = 4 # numWorkgroupX = 4 (64 / 16)
    vm.s[54] = 3 # numWorkgroupY = 3 (48 / 16)

    # setup thread ID
    for i in range(vm.wavefront_size):
        vm.v[0][i] = i

    # setup kern arg addr
    vm.s[0] = 0
    vm.s[1] = 0
    a_offset, a_size = 0, m * k * 4
    b_offset, b_size = a_size, n * k * 4
    c_offset, c_size = a_size + b_size, n * m * 4
    d_offset, d_size = a_size + b_size + c_size, n * m * 4

    vm.smem.mem[:8] = int.to_bytes(a_offset, 8, "little")
    vm.smem.mem[8:16] = int.to_bytes(b_offset, 8, "little")
    vm.smem.mem[16:24] = int.to_bytes(c_offset, 8, "little")
    vm.smem.mem[24:32] = int.to_bytes(d_offset, 8, "little")
    vm.smem.mem[32:36] = int.to_bytes(m, 4, "little")
    vm.smem.mem[36:40] = int.to_bytes(n, 4, "little")
    vm.smem.mem[40:44] = int.to_bytes(k, 4, "little")
    vm.smem.mem[44:48] = int.to_bytes(m, 4, "little")
    vm.smem.mem[48:52] = int.to_bytes(k, 4, "little")
    vm.smem.mem[52:56] = int.to_bytes(m, 4, "little")
    vm.smem.mem[56:60] = int.to_bytes(m, 4, "little")
    vm.smem.mem[60:64] = struct.pack("f", 1.0)
    vm.smem.mem[64:68] = struct.pack("f", 1.0)
    vm.smem.mem[68:72] = int.to_bytes(4, 4, "little") # numWorkgroupX
    vm.smem.mem[72:76] = int.to_bytes(3, 4, "little") # numWorkgroupY
    
    # Initialize inputs with known values
    a = np.arange(0, m*k, 1, dtype=np.float32)
    b = np.arange(0, n*k, 1, dtype=np.float32)
    c = np.ones(m*n, dtype=np.float32)
    vm.vmem.mem[a_offset:a_offset+a_size] = bytearray(a)
    vm.vmem.mem[b_offset:b_offset+b_size] = bytearray(b)
    vm.vmem.mem[c_offset:c_offset+c_size] = bytearray(c)

    gemm(
        context,
        "gemm",
        "gfx90a:xnack-",
        gemm_config,
        opt,
        kern_args
    )
    vm.run(context)
    raw_d = vm.vmem.mem[d_offset:d_offset+d_size]
    d_from_accvgpr = vm.accvgpr_to_ndarray(AccVgprRange(0, 4), 16, 16, 4)
    d = np.frombuffer(raw_d, dtype=np.float32).reshape(n, m)
    
    a_mat = a.reshape(64, 64)   # (k, m) -> (64, 64)
    b_mat = b.reshape(48, 64)   # (n, k) -> (48, 64)
    c_mat = c.reshape(48, 64)   # (n, m) -> (48, 64)
    ref_d = (b_mat @ a_mat) + c_mat
    
    # Slices for wg_id_x = 3, wg_id_y = 2
    # Row in NumPy is N: wg_id_y * 16 = 32 to 48
    # Col in NumPy is M: wg_id_x * 16 = 48 to 64
    d_slice = d[32:48, 48:64]
    ref_slice = ref_d[32:48, 48:64]
    
    assert np.allclose(d_from_accvgpr, d_slice, 1e-5)
    assert np.allclose(d_slice, ref_slice, 1e-5)


def test_v_perm_b32():
    context = GpuContext()
    vm = GcnVirtualMachine(104, 256, 64)

    # v0 = 0x03020100 (src1, bytes 0..3)
    # v1 = 0x07060504 (src0, bytes 4..7)
    context.v_mov_b32(Vgpr(0), 0x03020100)
    context.v_mov_b32(Vgpr(1), 0x07060504)
    # s0 = 0x05040100 -> selects bytes [0, 1] of src1, and [0, 1] of src0 (bytes 4, 5)
    context.s_mov_b32(Sgpr(0), 0x05040100)
    # s1 = 0x07060302 -> selects bytes [2, 3] of src1, and [2, 3] of src0 (bytes 6, 7)
    context.s_mov_b32(Sgpr(1), 0x07060302)

    context.v_perm_b32(Vgpr(2), Vgpr(1), Vgpr(0), Sgpr(0))
    context.v_perm_b32(Vgpr(3), Vgpr(1), Vgpr(0), Sgpr(1))

    vm.run(context)

    for i in range(64):
        assert vm.v[2][i] == 0x05040100
        assert vm.v[3][i] == 0x07060302


def test_s_mul_hi_u32():
    context = GpuContext()
    vm = GcnVirtualMachine(104, 256, 64)

    context.s_mov_b32(Sgpr(0), 12345678)
    context.s_mov_b32(Sgpr(1), 87654321)
    context.s_mul_hi_u32(Sgpr(2), Sgpr(0), Sgpr(1))

    vm.run(context)
    expected = (12345678 * 87654321) >> 32
    assert vm.s[2] == expected


def test_wgmxcc_remapping_simulation():
    from generator.generator import get_magic_u32

    m = get_magic_u32(304)
    assert m == 14128182
    for n in [0, 1, 303, 304, 305, 912, 1184]:
        assert (n * m) >> 32 == n // 304


def test_s_memrealtime():
    from generator.generator import SgprRange
    context = GpuContext()
    vm = GcnVirtualMachine(104, 256, 64)

    context.s_memrealtime(SgprRange(0, 2))
    vm.run(context)
    # vm cycle should be recorded
    assert vm.s[0] >= 0


def test_s_setprio():
    context = GpuContext()
    vm = GcnVirtualMachine(104, 256, 64)

    context.s_setprio(1)
    context.s_setprio(0)
    asm = "\n".join(inst[0]() for inst in context.instructions)
    assert "s_setprio 1" in asm
    assert "s_setprio 0" in asm
    vm.run(context)


def test_v_cmp_cndmask_and_subdword_buffer_ops():
    from generator.isa import Sgpr, SgprRange, Vgpr
    context = GpuContext()
    vm = GcnVirtualMachine(104, 256, 64)

    # Set up SRD at s[4:7]: base=0, num_bytes=8 (4 shorts / 8 bytes)
    vm.s[4] = 0
    vm.s[5] = 0
    vm.s[6] = 8
    vm.s[7] = 0x20000
    vm.s[10] = 4  # bound = 4 elements

    for lane in range(8):
        vm.v[0][lane] = lane          # coord
        vm.v[1][lane] = lane * 2      # byte offset for ushort
        vm.vmem.mem[lane * 2 : lane * 2 + 2] = int.to_bytes(0x1000 + lane, 2, "little")

    # Mask lanes with coord >= 4 to OOB 0x7FFFFFFF
    context.v_cmp_gt_u32(Sgpr(10), Vgpr(0))
    context.v_cndmask_b32(Vgpr(1), 0x7FFFFFFF, Vgpr(1))
    context.buffer_load_ushort(Vgpr(2), Vgpr(1), SgprRange(4, 4), 0, 0)
    context.buffer_load_ubyte(Vgpr(3), Vgpr(1), SgprRange(4, 4), 0, 0)
    # Write 0xABCD into valid lanes only (oob lanes must not corrupt memory)
    context.v_mov_b32(Vgpr(4), 0xABCD)
    context.buffer_store_short(Vgpr(4), Vgpr(1), SgprRange(4, 4), 0, 0)
    vm.run(context)

    for lane in range(4):
        assert vm.v[2][lane] == 0x1000 + lane
        assert vm.v[3][lane] == (0x1000 + lane) & 0xFF
        assert int.from_bytes(vm.vmem.mem[lane * 2 : lane * 2 + 2], "little") == 0xABCD
    for lane in range(4, 8):
        assert vm.v[2][lane] == 0
        assert vm.v[3][lane] == 0
        assert int.from_bytes(vm.vmem.mem[lane * 2 : lane * 2 + 2], "little") == 0x1000 + lane


def test_fa2_isa_ops():
    from generator.isa import Vgpr
    context = GpuContext()
    vm = GcnVirtualMachine(104, 256, 64)

    for lane in range(64):
        vm.v[0][lane] = lane
        vm.v[1][lane] = GcnVirtualMachine.float_to_gpr_val(float(lane + 10))
        vm.v[2][lane] = GcnVirtualMachine.float_to_gpr_val(2.5)
        vm.lds.mem[lane * 2 : lane * 2 + 2] = int.to_bytes(0x2000 + lane, 2, "little")
        vm.v[3][lane] = lane * 2

    context.v_sub_f32(Vgpr(4), Vgpr(1), Vgpr(2))
    context.v_xor_b32(Vgpr(5), Vgpr(0), 16)
    context.v_lshlrev_b32(Vgpr(5), 2, Vgpr(5))
    context.ds_bpermute_b32(Vgpr(6), Vgpr(5), Vgpr(1))
    context.ds_read_u16(Vgpr(7), Vgpr(3), 0)
    context.s_waitcnt(lgkmcnt=0)
    vm.run(context)

    for lane in range(64):
        sub_val = GcnVirtualMachine.gpr_val_to_float(vm.v[4][lane])
        assert abs(sub_val - (float(lane + 10) - 2.5)) < 1e-5
        perm_val = GcnVirtualMachine.gpr_val_to_float(vm.v[6][lane])
        assert abs(perm_val - float((lane ^ 16) + 10)) < 1e-5
        assert vm.v[7][lane] == 0x2000 + lane


def test_v_cvt_pk_fp8_f32():
    from generator.isa import Vgpr
    context = GpuContext()
    vm = GcnVirtualMachine(104, 256, 64)

    vals = [0.0, 1.5, -2.25, 128.0]
    for lane in range(64):
        vm.v[0][lane] = GcnVirtualMachine.float_to_gpr_val(vals[0])
        vm.v[1][lane] = GcnVirtualMachine.float_to_gpr_val(vals[1])
        vm.v[2][lane] = GcnVirtualMachine.float_to_gpr_val(vals[2])
        vm.v[3][lane] = GcnVirtualMachine.float_to_gpr_val(vals[3])

    context.v_cvt_pk_fp8_f32(Vgpr(4), Vgpr(0), Vgpr(1), word_sel=0)
    context.v_cvt_pk_fp8_f32(Vgpr(4), Vgpr(2), Vgpr(3), word_sel=1)
    vm.run(context)

    for lane in range(64):
        packed = vm.v[4][lane]
        for idx, expected in enumerate(vals):
            u8 = (packed >> (idx * 8)) & 0xFF
            got = GcnVirtualMachine._unpack_fp8_e4m3_fnuz(u8)
            assert abs(got - expected) < 1e-3


def test_v_cvt_pk_f32_fp8():
    from generator.isa import Vgpr, VgprRange
    context = GpuContext()
    vm = GcnVirtualMachine(104, 256, 64)

    vals = [0.0, 1.5, -2.25, 128.0]
    for lane in range(64):
        vm.v[0][lane] = GcnVirtualMachine.float_to_gpr_val(vals[0])
        vm.v[1][lane] = GcnVirtualMachine.float_to_gpr_val(vals[1])
        vm.v[2][lane] = GcnVirtualMachine.float_to_gpr_val(vals[2])
        vm.v[3][lane] = GcnVirtualMachine.float_to_gpr_val(vals[3])

    context.v_cvt_pk_fp8_f32(Vgpr(4), Vgpr(0), Vgpr(1), word_sel=0)
    context.v_cvt_pk_fp8_f32(Vgpr(4), Vgpr(2), Vgpr(3), word_sel=1)
    context.v_cvt_pk_f32_fp8(VgprRange(6, 2), Vgpr(4), word_sel=0)
    context.v_cvt_pk_f32_fp8(VgprRange(8, 2), Vgpr(4), word_sel=1)
    vm.run(context)

    for lane in range(64):
        for idx, expected in enumerate(vals):
            got = GcnVirtualMachine.gpr_val_to_float(vm.v[6 + idx][lane])
            assert abs(got - expected) < 1e-3


def test_v_cmp_gt_f32_and_s_cbranch_vccz():
    from generator.isa import Vgpr
    context = GpuContext()
    vm = GcnVirtualMachine(104, 256, 64)

    # Case 1: all lanes f0 <= f1 -> vcc == 0 -> branch taken (v2 stays 111)
    for lane in range(64):
        vm.v[0][lane] = GcnVirtualMachine.float_to_gpr_val(1.0)
        vm.v[1][lane] = GcnVirtualMachine.float_to_gpr_val(2.0)
        vm.v[2][lane] = 111
        vm.v[3][lane] = 222

    context.v_cmp_gt_f32(Vgpr(0), Vgpr(1))
    context.s_cbranch_vccz("skip_a")
    context.v_mov_b32(Vgpr(2), 999)
    context.label("skip_a")

    # Case 2: one lane in v4 has f0 > f1 -> vcc != 0 -> branch not taken (v3 becomes 333)
    for lane in range(64):
        vm.v[4][lane] = GcnVirtualMachine.float_to_gpr_val(1.0)
    vm.v[4][17] = GcnVirtualMachine.float_to_gpr_val(3.5)
    context.v_cmp_gt_f32(Vgpr(4), Vgpr(1))
    context.s_cbranch_vccz("skip_b")
    context.v_mov_b32(Vgpr(3), 333)
    context.label("skip_b")

    vm.run(context)
    assert all(vm.v[2][lane] == 111 for lane in range(64))
    assert all(vm.v[3][lane] == 333 for lane in range(64))


