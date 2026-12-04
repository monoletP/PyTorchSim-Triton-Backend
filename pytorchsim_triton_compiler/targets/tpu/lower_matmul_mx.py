"""lower_matmul_mx: every pytorchsim.dot_scaled onto the matrix unit (tpu/mxu.hpp) via
vmatprep_mx / vmatpush_mx / vmatmul_mx and vpop."""
import sys

from ... import toolchain
from ...contract.target import MXU_REGISTERS_KEY
from collections import deque

toolchain.activate_bindings(sys.path)

import mlir.ir as ir  # noqa: E402

from ...dialect.pytorchsim import DotScaledOp  # noqa: E402
from .pytorchsim_tpu import MxuPrepMxOp, MxuPushMxOp, MxuMatmulMxOp, MxuPopOp  # noqa: E402
from ...passes.utils.bank_layout import bank_view  # noqa: E402
from ...passes.utils.ir_utils import (
    build_trip_loop, const_index, transfer_read, transfer_write, zero_of, walk)  # noqa: E402
from ...passes.utils.vcix import bitcast, i64 as a64  # noqa: E402
from ...passes import pass_name  # noqa: E402

from ...driver.machine import ISA_MAX_LMUL
from .lower_matmul import _on

NAME = pass_name(__name__)

FORBIDS = (DotScaledOp.OPERATION_NAME,)

MARKERS = FORBIDS

MX_BLOCK_K, MX_WORDS = 32, 4
MX_BYTES = MX_WORDS * 4
FORMAT_F32 = 0


# Arrays of the unit: with two, a dot's K pairs go to them by twos and one pop takes both sums, or its N pairs by
# twos where that leaves each array less of the dot (_spread), as the v6e gives each array half the panels.
UNITS_KEY = "tpu_mxu_units"


def run(module, *, subtarget, lmul=None, **_):
    lanes = subtarget.vector_lanes
    vlen = subtarget.vlen_bits
    regs = int(subtarget.vcix[MXU_REGISTERS_KEY])
    queue_entries = int(subtarget.vcix["tpu_mxu_queue_entries"])
    dots = [o for o in walk(module.operation) if o.name == DotScaledOp.OPERATION_NAME]
    pop_lmul = min(4, ISA_MAX_LMUL if lmul is None else lmul)
    arrays = int(subtarget.vcix.get(UNITS_KEY, 1))
    for op in dots:
        _build_dot_scaled(op, lanes, vlen, regs, queue_entries, arrays, pop_lmul)
    return module


def _build_dot_scaled(op, lanes, vlen, regs, queue_entries, arrays, pop_lmul): 
    from mlir.dialects import arith, vector
    a, a_scale, b, b_scale, c = op.operands
    K = ir.IntegerAttr(op.attributes["logical_k"]).value
    c_shape = list(ir.MemRefType(c.type).shape)  # [N, M] (N on axis 0 = lanes)
    N, M = c_shape[0], c_shape[1]
    k_bytes, k_blocks = K // 2, K // MX_BLOCK_K
    m_tiles = (M + lanes - 1) // lanes
    n_tiles = (N + lanes - 1) // lanes
    pop_words = min(lanes, (vlen // 32) * pop_lmul)  # 8 f32/i32 per register on tpuv6e (vlen=256)

    i8 = ir.IntegerType.get_signless(8)
    i32 = ir.IntegerType.get_signless(32)
    i64 = ir.IntegerType.get_signless(64)
    f32 = ir.F32Type.get()
    vec_mx_i8 = ir.VectorType.get([MX_BYTES], i8)
    vec_mx_i32 = ir.VectorType.get([MX_WORDS], i32)
    vec_pop_i32 = ir.VectorType.get([pop_words], i32)
    vec_pop_f32 = ir.VectorType.get([pop_words], f32)
    vec_1xi8 = ir.VectorType.get([1], i8)
    vec_1xi32 = ir.VectorType.get([1], i32)

    
    def _load_block(data_bank, scale_bank, tile, kb):
        def _load_mx_words(bank, byte_offset):
            """Load 16 packed E2M1 bytes (K=32 block) from one lane's i8 bank as vector<4xi32>."""
            raw = transfer_read(vec_mx_i8, bank, [const_index(0), const_index(byte_offset)], pad_i8, True)
            return vector.BitCastOp(vec_mx_i32, raw).result

        def _load_mx_scale(scale_bank, offset):
            """Load 1 E8M0 scale byte from one lane's i8 bank into word 0 low byte of vector<4xi32>."""
            raw = transfer_read(vec_1xi8, scale_bank, [const_index(0), const_index(offset)], pad_i8, True)
            word = arith.ExtUIOp(vec_1xi32, raw).result
            return vector.InsertStridedSliceOp(word, zero_mx, [0], [1]).result
        
        return (
            _load_mx_words(data_bank, tile * k_bytes + kb * MX_BYTES),
            _load_mx_scale(scale_bank, tile * k_blocks + kb),
        )
        
    def _build_pop(p_n_panel, p_mt, dual):
        """Drain FP32 pops from the matrix unit into C's bank view."""
        def _emit_step(m_base, live):
            for half in range(regs):
                raw = MxuPopOp(vec_pop_i32, vl_pop, bool(half), FORMAT_F32).result
                raw1 = _on(MxuPopOp(vec_pop_i32, vl_pop, bool(half), FORMAT_F32), 1).result if dual else None
                nt = p_n_panel + half
                if nt >= n_tiles or live == 0:
                    continue
                got = bitcast(raw, vec_pop_f32)
                if dual:
                    got = arith.AddFOp(got, bitcast(raw1, vec_pop_f32)).result
                if live < pop_words:
                    got = vector.ExtractStridedSliceOp(
                        ir.VectorType.get([live], f32), got, [0], [live], [1]).result
                off = (const_index(nt * M + m_base) if isinstance(m_base, int)
                       else arith.AddIOp(const_index(nt * M), m_base).result)
                at = [const_index(0), off]
                old = transfer_read(got.type, c_bank, at, pad_f32, True)
                transfer_write(arith.AddFOp(old, got).result, c_bank, at, True)

        if p_mt * lanes + lanes <= M:
            iv, inner = build_trip_loop(ir.InsertionPoint.current, lanes // pop_words)
            with inner:
                row = arith.MulIOp(iv, const_index(pop_words)).result
                _emit_step(arith.AddIOp(const_index(p_mt * lanes), row).result, pop_words)
        else:
            for row in range(0, lanes, pop_words):
                m_base = p_mt * lanes + row
                _emit_step(m_base, max(0, min(pop_words, M - m_base)))

    with ir.InsertionPoint(op), op.location:
        a_bank = bank_view(a, lanes)
        as_bank = bank_view(a_scale, lanes)
        b_bank = bank_view(b, lanes)
        bs_bank = bank_view(b_scale, lanes)
        c_bank = bank_view(c, lanes)

        pad_i8 = zero_of(i8)
        pad_f32 = zero_of(f32)
        zero_mx = vector.BroadcastOp(vec_mx_i32, zero_of(i32)).result
        vl_mx = arith.ConstantOp(i64, a64(MX_WORDS)).result
        vl_pop = arith.ConstantOp(i64, a64(pop_words)).result
        
        lag = max(1, queue_entries // lanes)
        k_step = 2 if arrays >= 2 else 1
        used_dual = k_step == 2 and k_blocks >= 2
        
        pending = deque()

        for n_panel in range(0, n_tiles, regs):
            has_upper = (n_panel + 1) < n_tiles
            for mt in range(m_tiles):
                if len(pending) >= lag:
                    _build_pop(*pending.popleft())
                for kb in range(0, k_blocks, k_step):
                    step = 2 if (k_step == 2 and (kb + 1) < k_blocks) else 1
                    
                    for arr in range(step):
                        if regs > 1:
                            up_w, up_s = _load_block(b_bank, bs_bank, n_panel + 1, kb + arr) if has_upper else (zero_mx, zero_mx)
                            _on(MxuPrepMxOp(up_w, up_s, vl_mx), arr)
                        lo_w, lo_s = _load_block(b_bank, bs_bank, n_panel, kb + arr)
                        _on(MxuPushMxOp(lo_w, lo_s, vl_mx), arr)

                        a_w, a_s = _load_block(a_bank, as_bank, mt, kb + arr)
                        mm_op = _on(MxuMatmulMxOp(a_w, a_s, vl_mx, True), arr)
                        if (kb + arr + k_step) < k_blocks:
                            mm_op.operation.attributes["hold"] = ir.UnitAttr.get()

                pending.append((n_panel, mt, used_dual))
                    
        while pending:
            _build_pop(*pending.popleft())

    op.erase()
