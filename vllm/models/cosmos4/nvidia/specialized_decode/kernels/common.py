# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared SM100 descriptors, cluster transfers, multicast stores and FP8 conversion."""

import cutlass
from cutlass import Float8E4M3FN, Float32, Int32, Int64, cute
from cutlass._mlir import ir
from cutlass.experimental import primitives as p

# K2 signals and K3 waits only for these batches. At M=64, scheduling
# K3 early costs more in K2 than it saves at the launch boundary.
EXPERT_PDL_MAX_ROWS = 32


@cute.jit
def wait_phase(bar: cutlass.Array, phase: Int32) -> None:
    while not cute.arch.mbarrier_test_wait(bar.data_ptr(), phase):
        pass


@cute.jit
def wait(bar: cutlass.Array) -> None:
    wait_phase(bar, Int32(0))


@cute.jit
def send(
    value: Float32, dest: cutlass.Array, index: Int32, bar: cutlass.Array, peer: Int32
) -> None:
    cute.arch.store_async_dsmem(
        cute.make_ptr(Float32, dest.data_ptr(index).ir_value()),
        value.bitcast(Int32),
        cute.make_ptr(Int64, bar.data_ptr().ir_value()),
        peer_cta_rank=peer,
    )


@cute.jit
def descriptor(array: cutlass.Array, offset: Int32) -> p.Tcgen05SmemDesc:
    return p.Tcgen05SmemDesc.build(
        start_address=array.subview(offset),
        leading_byte_offset=16,
        stride_byte_offset=1024,
        layout=p.Tcgen05SmemSwizzle.SWIZZLE_128B,
    )


@cute.jit
def quant(x: Float32, s: Float32) -> Float8E4M3FN:
    return Float8E4M3FN(
        cute.arch.fmax(Float32(-448), cute.arch.fmin(Float32(448), x / s))
    )


@cutlass.dsl_user_op
def multicast(
    ptr: Int64,
    value: Int32,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> None:
    from cutlass._mlir.dialects import llvm

    llvm.inline_asm(
        None,
        [Int64(ptr).ir_value(loc=loc, ip=ip), Int32(value).ir_value(loc=loc, ip=ip)],
        "multimem.st.relaxed.sys.global.b32 [$0], $1;",
        "l,r,~{memory}",
        has_side_effects=True,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
