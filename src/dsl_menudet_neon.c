/*********************************************************************
  Blosc - Blocked Shuffling and Compression Library

  Copyright (c) 2025-2026  Blosc Development Team <blosc@blosc.org>
  https://blosc.org
  License: BSD 3-Clause (see LICENSE.txt)

  See LICENSE.txt for details about copyright and rights to use.
**********************************************************************/

#include "dsl_menudet_simd.h"

#if defined(__aarch64__) && !defined(__EMSCRIPTEN__) && !defined(_WIN32)

#include <sys/mman.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <libkern/OSCacheControl.h>
#include <pthread.h>
#endif

#define NEON_MAX_INSNS 4096
#define NEON_MAX_ARRAY_INPUTS 10
#define NEON_MAX_VREGS 24

/* Caller-saved NEON registers only (v0-v7, v16-v31). Never touch v8-v15. */
static const uint8_t NEON_VREG_POOL[NEON_MAX_VREGS] = {
    0, 1, 2, 3, 4, 5, 6, 7,
    16, 17, 18, 19, 20, 21, 22, 23,
    24, 25, 26, 27, 28, 29, 30, 31
};

/* Caller-saved GP registers for array input pointers. Never touch x18. */
static const uint8_t NEON_IN_GPREGS[NEON_MAX_ARRAY_INPUTS] = {
    7, 9, 10, 11, 12, 13, 14, 15, 16, 17
};

typedef struct {
    uint32_t insns[NEON_MAX_INSNS];
    int count;
    bool overflow;
} a64_buf;

static inline void emit(a64_buf *b, uint32_t insn) {
    if (b->count >= NEON_MAX_INSNS) {
        b->overflow = true;
        return;
    }
    b->insns[b->count++] = insn;
}

static inline void patch_bcond(a64_buf *b, int idx, int target) {
    if (idx < 0 || idx >= b->count || b->overflow) return;
    int32_t diff = target - idx;
    b->insns[idx] = (b->insns[idx] & 0xFF00001FU) | (((uint32_t)diff & 0x7FFFFU) << 5);
}

static inline void patch_b(a64_buf *b, int idx, int target) {
    if (idx < 0 || idx >= b->count || b->overflow) return;
    int32_t diff = target - idx;
    b->insns[idx] = (b->insns[idx] & 0xFC000000U) | ((uint32_t)diff & 0x3FFFFFFU);
}

/* AArch64 encoding helpers */
static inline uint32_t enc_cmp_x_imm(int rn, int imm12) {
    return 0xF100001FU | ((uint32_t)imm12 << 10) | ((uint32_t)rn << 5);
}
static inline uint32_t enc_cmp_x_reg(int rn, int rm) {
    return 0xEB00001FU | ((uint32_t)rm << 16) | ((uint32_t)rn << 5);
}
static inline uint32_t enc_bcond(int cond, int off) {
    return 0x54000000U | (((uint32_t)off & 0x7FFFFU) << 5) | (uint32_t)cond;
}
static inline uint32_t enc_b(int off) {
    return 0x14000000U | ((uint32_t)off & 0x3FFFFFFU);
}
static inline uint32_t enc_cbz_w(int rt, int off) {
    return 0x34000000U | (((uint32_t)off & 0x7FFFFU) << 5) | (uint32_t)rt;
}
static inline uint32_t enc_cbnz_x(int rt, int off) {
    return 0xB5000000U | (((uint32_t)off & 0x7FFFFU) << 5) | (uint32_t)rt;
}
static inline uint32_t enc_cbnz_w(int rt, int off) {
    return 0x35000000U | (((uint32_t)off & 0x7FFFFU) << 5) | (uint32_t)rt;
}
static inline uint32_t enc_mov_x(int rd, int rm) {
    return 0xAA0003E0U | ((uint32_t)rm << 16) | (uint32_t)rd;
}
static inline uint32_t enc_movz_w(int rd, uint16_t imm16, int hw) {
    return 0x52800000U | ((uint32_t)hw << 21) | ((uint32_t)imm16 << 5) | (uint32_t)rd;
}
static inline uint32_t enc_movk_w(int rd, uint16_t imm16, int hw) {
    return 0x72800000U | ((uint32_t)hw << 21) | ((uint32_t)imm16 << 5) | (uint32_t)rd;
}
static inline uint32_t enc_movz_x(int rd, uint16_t imm16, int hw) {
    return 0xD2800000U | ((uint32_t)hw << 21) | ((uint32_t)imm16 << 5) | (uint32_t)rd;
}
static inline uint32_t enc_movk_x(int rd, uint16_t imm16, int hw) {
    return 0xF2800000U | ((uint32_t)hw << 21) | ((uint32_t)imm16 << 5) | (uint32_t)rd;
}
static inline uint32_t enc_add_x_imm(int rd, int rn, int imm12) {
    return 0x91000000U | ((uint32_t)imm12 << 10) | ((uint32_t)rn << 5) | (uint32_t)rd;
}
static inline uint32_t enc_subs_x_imm(int rd, int rn, int imm12) {
    return 0xF1000000U | ((uint32_t)imm12 << 10) | ((uint32_t)rn << 5) | (uint32_t)rd;
}
static inline uint32_t enc_ldr_x(int rt, int rn, int idx) {
    return 0xF9400000U | ((uint32_t)idx << 10) | ((uint32_t)rn << 5) | (uint32_t)rt;
}
static inline uint32_t enc_ldrb_reg(int wt, int rn, int rm) {
    return 0x38606800U | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)wt;
}
static inline uint32_t enc_strb_imm(int wt, int rn, int idx) {
    return 0x39000000U | ((uint32_t)idx << 10) | ((uint32_t)rn << 5) | (uint32_t)wt;
}
static inline uint32_t enc_strb_reg(int wt, int rn, int rm) {
    return 0x38206800U | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)wt;
}
static inline uint32_t enc_ldr_q(int vt, int rn, int idx16) {
    return 0x3DC00000U | ((uint32_t)idx16 << 10) | ((uint32_t)rn << 5) | (uint32_t)vt;
}
static inline uint32_t enc_str_q(int vt, int rn, int idx16) {
    return 0x3D800000U | ((uint32_t)idx16 << 10) | ((uint32_t)rn << 5) | (uint32_t)vt;
}
static inline uint32_t enc_ldr_v_elem(int vt, int rn, int sz) {
    switch (sz) {
        case 0: return 0x3D400000U | ((uint32_t)rn << 5) | (uint32_t)vt; /* B */
        case 1: return 0x7D400000U | ((uint32_t)rn << 5) | (uint32_t)vt; /* H */
        case 2: return 0xBD400000U | ((uint32_t)rn << 5) | (uint32_t)vt; /* S */
        default: return 0xFD400000U | ((uint32_t)rn << 5) | (uint32_t)vt; /* D */
    }
}
static inline uint32_t enc_str_v_elem(int vt, int rn, int idx, int sz) {
    switch (sz) {
        case 0: return 0x3D000000U | ((uint32_t)idx << 10) | ((uint32_t)rn << 5) | (uint32_t)vt; /* B */
        case 1: return 0x7D000000U | ((uint32_t)idx << 10) | ((uint32_t)rn << 5) | (uint32_t)vt; /* H */
        case 2: return 0xBD000000U | ((uint32_t)idx << 10) | ((uint32_t)rn << 5) | (uint32_t)vt; /* S */
        default: return 0xFD000000U | ((uint32_t)idx << 10) | ((uint32_t)rn << 5) | (uint32_t)vt; /* D */
    }
}
static inline uint32_t enc_ldr_v_idx(int vt, int rn, int rm, int sz) {
    switch (sz) {
        case 0: return 0x3C606800U | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)vt;
        case 1: return 0x7C607800U | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)vt;
        case 2: return 0xBC607800U | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)vt;
        default: return 0xFC607800U | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)vt;
    }
}
static inline uint32_t enc_str_v_idx(int vt, int rn, int rm, int sz) {
    switch (sz) {
        case 0: return 0x3C206800U | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)vt;
        case 1: return 0x7C207800U | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)vt;
        case 2: return 0xBC207800U | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)vt;
        default: return 0xFC207800U | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)vt;
    }
}
static inline uint32_t enc_fmov_s_w(int vd, int wn) {
    return 0x1E270000U | ((uint32_t)wn << 5) | (uint32_t)vd;
}
static inline uint32_t enc_fmov_d_x(int vd, int xn) {
    return 0x9E670000U | ((uint32_t)xn << 5) | (uint32_t)vd;
}
static inline uint32_t enc_dup_vec_lane0(int vd, int vn, int sz) {
    uint32_t imm5 = 1U << sz;
    return 0x4E000400U | (imm5 << 16) | ((uint32_t)vn << 5) | (uint32_t)vd;
}
static inline uint32_t enc_dup_vec_gp(int vd, int rn, int sz) {
    uint32_t imm5 = 1U << sz;
    return 0x4E000C00U | (imm5 << 16) | ((uint32_t)rn << 5) | (uint32_t)vd;
}

static inline uint32_t enc_fp_scalar_unary(int op, int vd, int vn, int is_f64) {
    uint32_t base;
    switch (op) {
        case 0: base = 0x1E214000U; break; /* fneg */
        case 1: base = 0x1E20C000U; break; /* fabs */
        case 2: base = 0x1E21C000U; break; /* fsqrt */
        default: return 0;
    }
    return base | ((uint32_t)is_f64 << 22) | ((uint32_t)vn << 5) | (uint32_t)vd;
}
static inline uint32_t enc_fp_scalar_bin(int op, int vd, int vn, int vm, int is_f64) {
    uint32_t base;
    switch (op) {
        case 0: base = 0x1E202800U; break;
        case 1: base = 0x1E203800U; break;
        case 2: base = 0x1E200800U; break;
        case 3: base = 0x1E201800U; break;
        default: return 0;
    }
    return base | ((uint32_t)is_f64 << 22) | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | (uint32_t)vd;
}
static inline uint32_t enc_fcsel_scalar(int vd, int vn, int vm, int cond, int is_f64) {
    return 0x1E200C00U | ((uint32_t)is_f64 << 22) | ((uint32_t)vm << 16) |
           ((uint32_t)cond << 12) | ((uint32_t)vn << 5) | (uint32_t)vd;
}
static inline uint32_t enc_fp_vec_unary(int op, int vd, int vn, int is_f64) {
    uint32_t base;
    switch (op) {
        case 0: base = 0x6EA0F800U; break; /* fneg */
        case 1: base = 0x4EA0F800U; break; /* fabs */
        case 2: base = 0x6EA1F800U; break; /* fsqrt */
        default: return 0;
    }
    return base | ((uint32_t)is_f64 << 22) | ((uint32_t)vn << 5) | (uint32_t)vd;
}
static inline uint32_t enc_fp_vec_bin(int op, int vd, int vn, int vm, int is_f64) {
    uint32_t base;
    switch (op) {
        case 0: base = 0x4E20D400U; break;
        case 1: base = 0x4EA0D400U; break;
        case 2: base = 0x6E20DC00U; break;
        case 3: base = 0x6E20FC00U; break;
        default: return 0;
    }
    return base | ((uint32_t)is_f64 << 22) | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | (uint32_t)vd;
}
static inline uint32_t enc_and_vec(int vd, int vn, int vm) {
    return 0x4E201C00U | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | (uint32_t)vd;
}
static inline uint32_t enc_orr_vec(int vd, int vn, int vm) {
    return 0x4EA01C00U | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | (uint32_t)vd;
}
static inline uint32_t enc_eor_vec(int vd, int vn, int vm) {
    return 0x6E201C00U | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | (uint32_t)vd;
}
static inline uint32_t enc_bsl_vec(int vd, int vn, int vm) {
    /* vd = mask; returns (mask & vn) | (~mask & vm) in vd */
    return 0x6E601C00U | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | (uint32_t)vd;
}
static inline uint32_t enc_mov_vec(int vd, int vn) {
    return enc_orr_vec(vd, vn, vn);
}
static inline uint32_t enc_int_vec_unary(int op, int vd, int vn, int sz) {
    if (op == 3) return 0x6E205800U | ((uint32_t)vn << 5) | (uint32_t)vd; /* not */
    return 0x6E20B800U | ((uint32_t)sz << 22) | ((uint32_t)vn << 5) | (uint32_t)vd; /* neg */
}
static inline uint32_t enc_int_vec_bin(int op, int vd, int vn, int vm, int sz) {
    uint32_t base;
    switch (op) {
        case 0: base = 0x4E208400U; break; /* add */
        case 1: base = 0x6E208400U; break; /* sub */
        case 2: base = 0x4E209C00U; break; /* mul (sz=0,1,2) */
        case 4: return enc_and_vec(vd, vn, vm);
        case 5: return enc_orr_vec(vd, vn, vm);
        case 6: return enc_eor_vec(vd, vn, vm);
        default: return 0;
    }
    return base | ((uint32_t)sz << 22) | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | (uint32_t)vd;
}
static inline uint32_t enc_int_vec_shift(int op, int vd, int vn, int sz, int shift, bool is_unsigned) {
    if (shift == 0) return enc_mov_vec(vd, vn);
    if (op == 7) {
        uint32_t immhb = (8U << sz) + (uint32_t)shift;
        return 0x4F005400U | (immhb << 16) | ((uint32_t)vn << 5) | (uint32_t)vd; /* shl */
    }
    uint32_t immhb = (16U << sz) - (uint32_t)shift;
    uint32_t base = is_unsigned ? 0x6F000400U : 0x4F000400U; /* ushr / sshr */
    return base | (immhb << 16) | ((uint32_t)vn << 5) | (uint32_t)vd;
}
static inline uint32_t enc_int_vec_cmp(int cmp_kind, int vd, int vn, int vm, int sz, bool is_unsigned) {
    uint32_t gt = is_unsigned ? 0x6E203400U : 0x4E203400U; /* cmhi / cmgt */
    uint32_t ge = is_unsigned ? 0x6E203C00U : 0x4E203C00U; /* cmhs / cmge */
    switch ((me_cmp_kind)cmp_kind) {
        case ME_CMP_EQ: return 0x6E208C00U | ((uint32_t)sz << 22) | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | (uint32_t)vd;
        case ME_CMP_GT: return gt | ((uint32_t)sz << 22) | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | (uint32_t)vd;
        case ME_CMP_GE: return ge | ((uint32_t)sz << 22) | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | (uint32_t)vd;
        case ME_CMP_LT: return gt | ((uint32_t)sz << 22) | ((uint32_t)vn << 16) | ((uint32_t)vm << 5) | (uint32_t)vd;
        case ME_CMP_LE: return ge | ((uint32_t)sz << 22) | ((uint32_t)vn << 16) | ((uint32_t)vm << 5) | (uint32_t)vd;
        default: return 0;
    }
}
static inline uint32_t enc_fcmp_scalar(int vn, int vm, int is_f64) {
    return 0x1E202000U | ((uint32_t)is_f64 << 22) | ((uint32_t)vm << 16) | ((uint32_t)vn << 5);
}
static inline uint32_t enc_cset_w(int wd, int cond) {
    return 0x1A9F07E0U | (((uint32_t)(cond ^ 1)) << 12) | (uint32_t)wd;
}
static inline uint32_t enc_fcmeq_vec(int vd, int vn, int vm, int is_f64) {
    return 0x4E20E400U | ((uint32_t)is_f64 << 22) | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | (uint32_t)vd;
}
static inline uint32_t enc_not_vec(int vd, int vn) {
    return 0x6E205800U | ((uint32_t)vn << 5) | (uint32_t)vd;
}
static inline uint32_t enc_ushr_to_bit0_sz(int vd, int vn, int sz) {
    int bits = 8 << sz;
    uint32_t immhb = (uint32_t)(2 * bits - (bits - 1));
    return 0x6F000400U | (immhb << 16) | ((uint32_t)vn << 5) | (uint32_t)vd;
}
static inline uint32_t enc_xtn(int vd, int vn, int sz_dst) {
    return 0x0E212800U | ((uint32_t)sz_dst << 22) | ((uint32_t)vn << 5) | (uint32_t)vd;
}
static inline uint32_t enc_sxtl(int vd, int vn, int src_sz) {
    return 0x0F00A400U | ((8U << src_sz) << 16) | ((uint32_t)vn << 5) | (uint32_t)vd;
}
static inline uint32_t enc_uxtl(int vd, int vn, int src_sz) {
    return 0x2F00A400U | ((8U << src_sz) << 16) | ((uint32_t)vn << 5) | (uint32_t)vd;
}
static inline uint32_t enc_scvtf_vec(int vd, int vn, int is_f64) {
    return 0x4E21D800U | ((uint32_t)is_f64 << 22) | ((uint32_t)vn << 5) | (uint32_t)vd;
}
static inline uint32_t enc_ucvtf_vec(int vd, int vn, int is_f64) {
    return 0x6E21D800U | ((uint32_t)is_f64 << 22) | ((uint32_t)vn << 5) | (uint32_t)vd;
}
static inline uint32_t enc_fcvtl_2s_2d(int vd, int vn) {
    return 0x0E617800U | ((uint32_t)vn << 5) | (uint32_t)vd;
}
static inline uint32_t enc_fcvt_s_d(int vd, int vn) {
    return 0x1E22C000U | ((uint32_t)vn << 5) | (uint32_t)vd;
}
static void emit_vec_cmp_op(a64_buf *b, const pj_arith_node *n, int vd, int vl, int vr,
                            bool is_float, int sz, bool is_unsigned) {
    if (is_float) {
        emit(b, enc_fcmeq_vec(vd, vl, vr, sz == 3 ? 1 : 0));
        if ((me_cmp_kind)n->op == ME_CMP_NE) emit(b, enc_not_vec(vd, vd));
    } else {
        if ((me_cmp_kind)n->op == ME_CMP_NE) {
            emit(b, enc_int_vec_cmp(ME_CMP_EQ, vd, vl, vr, sz, is_unsigned));
            emit(b, enc_not_vec(vd, vd));
        } else {
            emit(b, enc_int_vec_cmp(n->op, vd, vl, vr, sz, is_unsigned));
        }
    }
}
static bool emit_uniform_int_to_fp(a64_buf *b, int vdst, int gp_ptr, me_dtype src, int is_f64);

static bool emit_array_convert_vec(a64_buf *b, int vd, int gpreg, int unroll_idx,
                                   me_dtype src, me_dtype dst, bool scalar_lane) {
    int dst_sz = (dst == ME_FLOAT64 || dst == ME_INT64 || dst == ME_UINT64) ? 3 : 2;
    bool dst_float = (dst == ME_FLOAT32 || dst == ME_FLOAT64);
    int lanes = scalar_lane ? 1 : (16 / (1 << dst_sz));
    int src_bytes = 0, src_sz = 0;
    bool src_signed = false;
    switch (src) {
        case ME_INT8:    src_bytes = 1; src_sz = 0; src_signed = true; break;
        case ME_UINT8:   src_bytes = 1; src_sz = 0; break;
        case ME_INT16:   src_bytes = 2; src_sz = 1; src_signed = true; break;
        case ME_UINT16:  src_bytes = 2; src_sz = 1; break;
        case ME_INT32:   src_bytes = 4; src_sz = 2; src_signed = true; break;
        case ME_UINT32:  src_bytes = 4; src_sz = 2; break;
        case ME_FLOAT32: src_bytes = 4; src_sz = 2; break;
        default: return false;
    }
    int load_bytes = lanes * src_bytes;
    if (scalar_lane) {
        if (src == ME_FLOAT32 && dst == ME_FLOAT64) {
            emit(b, enc_ldr_v_elem(vd, gpreg, 2));
            emit(b, enc_fcvt_s_d(vd, vd));
            return true;
        }
        if (dst_float) {
            return emit_uniform_int_to_fp(b, vd, gpreg, src, dst_sz == 3 ? 1 : 0);
        }
        emit(b, enc_ldr_v_elem(vd, gpreg, src_sz));
    } else {
        if (load_bytes == 16) emit(b, enc_ldr_q(vd, gpreg, unroll_idx));
        else if (load_bytes == 8) emit(b, 0xFD400000U | ((uint32_t)unroll_idx << 10) | ((uint32_t)gpreg << 5) | (uint32_t)vd);
        else if (load_bytes == 4) emit(b, 0xBD400000U | ((uint32_t)unroll_idx << 10) | ((uint32_t)gpreg << 5) | (uint32_t)vd);
        else if (load_bytes == 2) emit(b, 0x7D400000U | ((uint32_t)unroll_idx << 10) | ((uint32_t)gpreg << 5) | (uint32_t)vd);
        else return false;
    }
    if (src == ME_FLOAT32 && dst == ME_FLOAT64) {
        emit(b, enc_fcvtl_2s_2d(vd, vd));
        return true;
    }
    for (int s = src_sz; s < dst_sz; s++) {
        emit(b, src_signed ? enc_sxtl(vd, vd, s) : enc_uxtl(vd, vd, s));
    }
    if (dst_float) {
        emit(b, src_signed ? enc_scvtf_vec(vd, vd, dst_sz == 3 ? 1 : 0) :
                             enc_ucvtf_vec(vd, vd, dst_sz == 3 ? 1 : 0));
    }
    return true;
}

static void emit_load_gp_imm64(a64_buf *b, int rd, uint64_t val, bool wide) {
    if (!wide) {
        uint32_t u = (uint32_t)val;
        emit(b, enc_movz_w(rd, (uint16_t)(u & 0xFFFFU), 0));
        if (u >> 16) emit(b, enc_movk_w(rd, (uint16_t)((u >> 16) & 0xFFFFU), 1));
    } else {
        uint16_t p0 = (uint16_t)(val & 0xFFFFU);
        uint16_t p1 = (uint16_t)((val >> 16) & 0xFFFFU);
        uint16_t p2 = (uint16_t)((val >> 32) & 0xFFFFU);
        uint16_t p3 = (uint16_t)((val >> 48) & 0xFFFFU);
        emit(b, enc_movz_x(rd, p0, 0));
        if (p1) emit(b, enc_movk_x(rd, p1, 1));
        if (p2) emit(b, enc_movk_x(rd, p2, 2));
        if (p3) emit(b, enc_movk_x(rd, p3, 3));
    }
}

static bool emit_uniform_int_to_fp(a64_buf *b, int vdst, int gp_ptr, me_dtype src, int is_f64) {
    bool is_signed = false;
    bool is_64 = false;
    switch (src) {
        case ME_BOOL:
        case ME_UINT8:  emit(b, 0x39400000U | ((uint32_t)gp_ptr << 5) | 5U); break; /* ldrb */
        case ME_INT8:   emit(b, 0x39C00000U | ((uint32_t)gp_ptr << 5) | 5U); is_signed = true; break; /* ldrsb w5 */
        case ME_UINT16: emit(b, 0x79400000U | ((uint32_t)gp_ptr << 5) | 5U); break; /* ldrh */
        case ME_INT16:  emit(b, 0x79C00000U | ((uint32_t)gp_ptr << 5) | 5U); is_signed = true; break; /* ldrsh w5 */
        case ME_UINT32: emit(b, 0xB9400000U | ((uint32_t)gp_ptr << 5) | 5U); break; /* ldr w5 */
        case ME_INT32:  emit(b, 0xB9800000U | ((uint32_t)gp_ptr << 5) | 5U); is_signed = true; is_64 = true; break; /* ldrsw x5 */
        case ME_UINT64: emit(b, 0xF9400000U | ((uint32_t)gp_ptr << 5) | 5U); is_64 = true; break; /* ldr x5 */
        case ME_INT64:  emit(b, 0xF9400000U | ((uint32_t)gp_ptr << 5) | 5U); is_signed = true; is_64 = true; break; /* ldr x5 */
        default: return false;
    }
    uint32_t op = (is_64 ? 0x9E000000U : 0x1E000000U) |
                  ((uint32_t)is_f64 << 22) |
                  (is_signed ? 0x00220000U : 0x00230000U) |
                  (5U << 5) | (uint32_t)vdst;
    emit(b, op);
    return true;
}

static int vreg_alloc(uint32_t *free_mask) {
    for (int i = 0; i < NEON_MAX_VREGS; i++) {
        if (*free_mask & (1U << i)) {
            *free_mask &= ~(1U << i);
            return i;
        }
    }
    return -1;
}

static void vreg_free(uint32_t *free_mask, int slot) {
    if (slot >= 0 && slot < NEON_MAX_VREGS) {
        *free_mask |= (1U << slot);
    }
}

static bool is_unsigned_int_dtype(me_dtype d) {
    return d == ME_UINT8 || d == ME_UINT16 || d == ME_UINT32 || d == ME_UINT64;
}

static void neon_node_uses(const pj_arith_dag *dag, const pj_arith_node *n, int *rem_uses) {
    (void)dag;
    if (n->kind == PJ_ARITH_NODE_UNARY && n->left >= 0) {
        rem_uses[n->left]++;
    } else if (n->kind == PJ_ARITH_NODE_BINARY) {
        if (n->left >= 0) rem_uses[n->left]++;
        if (n->op < 7 && n->right >= 0) rem_uses[n->right]++;
    } else if (n->kind == PJ_ARITH_NODE_COMPARE) {
        if (n->left >= 0) rem_uses[n->left]++;
        if (n->right >= 0) rem_uses[n->right]++;
    } else if (n->kind == PJ_ARITH_NODE_SELECT) {
        if (n->cond >= 0) rem_uses[n->cond]++;
        if (n->left >= 0) rem_uses[n->left]++;
        if (n->right >= 0) rem_uses[n->right]++;
    }
}

static int neon_peak_live_inplace(const pj_arith_dag *dag) {
    int rem_uses[ME_PJ_ARITH_MAX_NODES] = {0};
    rem_uses[dag->root] = 1;
    for (int i = 0; i < dag->count; i++) {
        const pj_arith_node *n = &dag->nodes[i];
        if (!n->uniform) neon_node_uses(dag, n, rem_uses);
    }
    int cur_live = 0, peak_live = 0;
    for (int i = 0; i < dag->count; i++) {
        const pj_arith_node *n = &dag->nodes[i];
        if (n->uniform) continue;
        bool reused = false;
        if (n->kind == PJ_ARITH_NODE_UNARY && !dag->nodes[n->left].uniform && rem_uses[n->left] == 1) {
            reused = true;
        } else if (n->kind == PJ_ARITH_NODE_BINARY && n->op < 7 &&
                   !dag->nodes[n->left].uniform && rem_uses[n->left] == 1 && n->left != n->right) {
            reused = true;
        } else if (n->kind == PJ_ARITH_NODE_BINARY && n->op < 7 &&
                   !dag->nodes[n->right].uniform && rem_uses[n->right] == 1 && n->left != n->right) {
            reused = true;
        } else if (n->kind == PJ_ARITH_NODE_BINARY && n->op >= 7 &&
                   !dag->nodes[n->left].uniform && rem_uses[n->left] == 1) {
            reused = true;
        } else if (n->kind == PJ_ARITH_NODE_SELECT &&
                   !dag->nodes[n->cond].uniform && rem_uses[n->cond] == 1 &&
                   n->cond != n->left && n->cond != n->right) {
            reused = true;
        }
        if (!reused) {
            cur_live++;
            if (cur_live > peak_live) peak_live = cur_live;
        }
        if (n->kind == PJ_ARITH_NODE_UNARY && !dag->nodes[n->left].uniform) {
            if (--rem_uses[n->left] == 0 && !reused) cur_live--;
        } else if (n->kind == PJ_ARITH_NODE_BINARY) {
            if (!dag->nodes[n->left].uniform && --rem_uses[n->left] == 0 && !reused) cur_live--;
            if (n->op < 7 && !dag->nodes[n->right].uniform && --rem_uses[n->right] == 0 && !reused) cur_live--;
        } else if (n->kind == PJ_ARITH_NODE_COMPARE) {
            if (!dag->nodes[n->left].uniform && --rem_uses[n->left] == 0) cur_live--;
            if (!dag->nodes[n->right].uniform && --rem_uses[n->right] == 0) cur_live--;
        } else if (n->kind == PJ_ARITH_NODE_SELECT) {
            if (!dag->nodes[n->cond].uniform && --rem_uses[n->cond] == 0 && !reused) cur_live--;
            if (!dag->nodes[n->left].uniform && --rem_uses[n->left] == 0) cur_live--;
            if (!dag->nodes[n->right].uniform && --rem_uses[n->right] == 0) cur_live--;
        }
    }
    return peak_live;
}

static bool emit_uniform_init(a64_buf *b, const pj_arith_dag *dag, bool is_float, int sz,
                              const int *needed_uni_vec, const uint8_t *uni_vreg,
                              bool do_dup) {
    int is_f64 = (sz == 3) ? 1 : 0;
    bool is_unsigned = is_unsigned_int_dtype(dag->dtype);
    uint32_t free_mask = (1U << NEON_MAX_VREGS) - 1U;
    for (int i = 0; i < dag->count; i++) {
        if (needed_uni_vec[i]) {
            for (int p = 0; p < NEON_MAX_VREGS; p++) {
                if (NEON_VREG_POOL[p] == uni_vreg[i]) {
                    free_mask &= ~(1U << p);
                    break;
                }
            }
        }
    }
    int temp_slot[ME_PJ_ARITH_MAX_NODES];
    int rem_uni_uses[ME_PJ_ARITH_MAX_NODES];
    for (int i = 0; i < dag->count; i++) {
        temp_slot[i] = -1;
        rem_uni_uses[i] = 0;
    }
    for (int i = 0; i < dag->count; i++) {
        const pj_arith_node *n = &dag->nodes[i];
        if (!n->uniform) continue;
        neon_node_uses(dag, n, rem_uni_uses);
    }

    int vreg_of[ME_PJ_ARITH_MAX_NODES];
    memset(vreg_of, 0, sizeof(vreg_of));

    for (int i = 0; i < dag->count; i++) {
        const pj_arith_node *n = &dag->nodes[i];
        if (!n->uniform) continue;
        if (!needed_uni_vec[i] && rem_uni_uses[i] == 0) continue;

        int dst_vreg;
        if (needed_uni_vec[i]) {
            dst_vreg = uni_vreg[i];
        } else {
            int slot = vreg_alloc(&free_mask);
            if (slot < 0) return false;
            temp_slot[i] = slot;
            dst_vreg = NEON_VREG_POOL[slot];
        }
        vreg_of[i] = dst_vreg;

        if (n->kind == PJ_ARITH_NODE_LITERAL) {
            if (is_float) {
                emit_load_gp_imm64(b, 5, n->lit_bits, is_f64 != 0);
                emit(b, is_f64 ? enc_fmov_d_x(dst_vreg, 5) : enc_fmov_s_w(dst_vreg, 5));
            } else {
                emit_load_gp_imm64(b, 5, n->lit_bits, sz == 3);
                emit(b, enc_dup_vec_gp(dst_vreg, 5, sz));
            }
        } else if (n->kind == PJ_ARITH_NODE_UNIFORM_VAR) {
            emit(b, enc_ldr_x(5, 0, n->var_index));
            emit(b, enc_ldr_v_elem(dst_vreg, 5, sz));
        } else if (n->kind == PJ_ARITH_NODE_UNIFORM_CONVERSION) {
            if (!is_float) return false;
            emit(b, enc_ldr_x(5, 0, n->var_index));
            if (!emit_uniform_int_to_fp(b, dst_vreg, 5, n->src_dtype, is_f64)) return false;
        } else if (n->kind == PJ_ARITH_NODE_UNARY) {
            if (is_float) emit(b, enc_fp_scalar_unary(n->op, dst_vreg, vreg_of[n->left], is_f64));
            else emit(b, enc_int_vec_unary(n->op, dst_vreg, vreg_of[n->left], sz));
        } else if (n->kind == PJ_ARITH_NODE_BINARY) {
            if (is_float) emit(b, enc_fp_scalar_bin(n->op, dst_vreg, vreg_of[n->left], vreg_of[n->right], is_f64));
            else if (n->op >= 7) emit(b, enc_int_vec_shift(n->op, dst_vreg, vreg_of[n->left], sz, (int)n->lit_bits, is_unsigned));
            else emit(b, enc_int_vec_bin(n->op, dst_vreg, vreg_of[n->left], vreg_of[n->right], sz));
        } else if (n->kind == PJ_ARITH_NODE_COMPARE) {
            emit_vec_cmp_op(b, n, dst_vreg, vreg_of[n->left], vreg_of[n->right], is_float, sz, is_unsigned);
        } else if (n->kind == PJ_ARITH_NODE_SELECT) {
            emit(b, enc_mov_vec(dst_vreg, vreg_of[n->cond]));
            emit(b, enc_bsl_vec(dst_vreg, vreg_of[n->left], vreg_of[n->right]));
        } else {
            return false;
        }

        if (n->kind == PJ_ARITH_NODE_UNARY && n->left >= 0) {
            if (--rem_uni_uses[n->left] == 0 && temp_slot[n->left] >= 0) {
                vreg_free(&free_mask, temp_slot[n->left]);
                temp_slot[n->left] = -1;
            }
        } else if (n->kind == PJ_ARITH_NODE_BINARY || n->kind == PJ_ARITH_NODE_COMPARE) {
            if (n->left >= 0 && --rem_uni_uses[n->left] == 0 && temp_slot[n->left] >= 0) {
                vreg_free(&free_mask, temp_slot[n->left]);
                temp_slot[n->left] = -1;
            }
            if ((n->kind == PJ_ARITH_NODE_COMPARE || n->op < 7) &&
                n->right >= 0 && --rem_uni_uses[n->right] == 0 && temp_slot[n->right] >= 0) {
                vreg_free(&free_mask, temp_slot[n->right]);
                temp_slot[n->right] = -1;
            }
        } else if (n->kind == PJ_ARITH_NODE_SELECT) {
            int kids[3] = {n->cond, n->left, n->right};
            for (int k = 0; k < 3; k++) {
                if (kids[k] >= 0 && --rem_uni_uses[kids[k]] == 0 && temp_slot[kids[k]] >= 0) {
                    vreg_free(&free_mask, temp_slot[kids[k]]);
                    temp_slot[kids[k]] = -1;
                }
            }
        }
    }

    if (do_dup) {
        for (int i = 0; i < dag->count; i++) {
            if (needed_uni_vec[i]) {
                emit(b, enc_dup_vec_lane0(uni_vreg[i], uni_vreg[i], sz));
            }
        }
    }
    return true;
}

static int cmp_kind_to_a64_cond(int kind) {
    switch ((me_cmp_kind)kind) {
        case ME_CMP_EQ: return 0;  /* eq */
        case ME_CMP_NE: return 1;  /* ne */
        case ME_CMP_LT: return 4;  /* mi (false on NaN) */
        case ME_CMP_LE: return 9;  /* ls (false on NaN) */
        case ME_CMP_GT: return 12; /* gt (false on NaN) */
        case ME_CMP_GE: return 10; /* ge (false on NaN) */
        default: return -1;
    }
}

static bool emit_scalar_body(a64_buf *b, const pj_arith_dag *dag, bool is_float, int sz,
                             const int *needed_uni_vec, const uint8_t *uni_vreg,
                             const int *in_reg_of_var, int idx_reg, bool indexed_mode) {
    int is_f64 = (sz == 3) ? 1 : 0;
    bool is_unsigned = is_unsigned_int_dtype(dag->dtype);
    uint32_t free_mask = (1U << NEON_MAX_VREGS) - 1U;
    for (int i = 0; i < dag->count; i++) {
        if (needed_uni_vec[i]) {
            for (int p = 0; p < NEON_MAX_VREGS; p++) {
                if (NEON_VREG_POOL[p] == uni_vreg[i]) {
                    free_mask &= ~(1U << p);
                    break;
                }
            }
        }
    }

    int rem_uses[ME_PJ_ARITH_MAX_NODES];
    int slot_of[ME_PJ_ARITH_MAX_NODES];
    for (int i = 0; i < dag->count; i++) {
        rem_uses[i] = 0;
        slot_of[i] = -1;
    }
    rem_uses[dag->root] = 1;
    for (int i = 0; i < dag->count; i++) {
        const pj_arith_node *n = &dag->nodes[i];
        if (n->uniform) continue;
        neon_node_uses(dag, n, rem_uses);
    }

    int vreg_of[ME_PJ_ARITH_MAX_NODES];
    for (int i = 0; i < dag->count; i++) {
        const pj_arith_node *n = &dag->nodes[i];
        if (n->uniform) {
            vreg_of[i] = needed_uni_vec[i] ? uni_vreg[i] : 0;
            continue;
        }
        if (n->kind == PJ_ARITH_NODE_COMPARE && i == dag->root) {
            if (is_float) {
                int cond = cmp_kind_to_a64_cond(n->op);
                if (cond < 0) return false;
                emit(b, enc_fcmp_scalar(vreg_of[n->left], vreg_of[n->right], is_f64));
                emit(b, enc_cset_w(5, cond));
                if (indexed_mode) emit(b, enc_strb_reg(5, 1, idx_reg));
                else emit(b, enc_strb_imm(5, 6, 0));
                return true;
            }
            int slot = vreg_alloc(&free_mask);
            if (slot < 0) return false;
            int vd = NEON_VREG_POOL[slot];
            emit_vec_cmp_op(b, n, vd, vreg_of[n->left], vreg_of[n->right], false, sz, is_unsigned);
            emit(b, enc_ushr_to_bit0_sz(vd, vd, sz));
            if (indexed_mode) emit(b, enc_str_v_idx(vd, 1, idx_reg, 0));
            else emit(b, enc_str_v_elem(vd, 6, 0, 0));
            vreg_free(&free_mask, slot);
            return true;
        }

        int slot = vreg_alloc(&free_mask);
        if (slot < 0) return false;
        slot_of[i] = slot;
        int vd = NEON_VREG_POOL[slot];
        vreg_of[i] = vd;

        if (n->kind == PJ_ARITH_NODE_VAR) {
            int gpreg = in_reg_of_var[n->var_index];
            if (indexed_mode) emit(b, enc_ldr_v_idx(vd, gpreg, idx_reg, sz));
            else emit(b, enc_ldr_v_elem(vd, gpreg, sz));
        } else if (n->kind == PJ_ARITH_NODE_ARRAY_CONVERT) {
            int gpreg = in_reg_of_var[n->var_index];
            if (indexed_mode) {
                int ssz = (n->src_dtype == ME_INT8 || n->src_dtype == ME_UINT8) ? 0 :
                          (n->src_dtype == ME_INT16 || n->src_dtype == ME_UINT16) ? 1 : 2;
                /* x5 = gpreg + (idx_reg << ssz) */
                emit(b, 0x8B000000U | ((uint32_t)idx_reg << 16) | ((uint32_t)ssz << 10) | ((uint32_t)gpreg << 5) | 5U);
                if (!emit_array_convert_vec(b, vd, 5, 0, n->src_dtype, dag->dtype, true)) return false;
            } else {
                if (!emit_array_convert_vec(b, vd, gpreg, 0, n->src_dtype, dag->dtype, true)) return false;
            }
        } else if (n->kind == PJ_ARITH_NODE_UNARY) {
            if (is_float) emit(b, enc_fp_scalar_unary(n->op, vd, vreg_of[n->left], is_f64));
            else emit(b, enc_int_vec_unary(n->op, vd, vreg_of[n->left], sz));
        } else if (n->kind == PJ_ARITH_NODE_BINARY) {
            if (is_float) emit(b, enc_fp_scalar_bin(n->op, vd, vreg_of[n->left], vreg_of[n->right], is_f64));
            else if (n->op >= 7) emit(b, enc_int_vec_shift(n->op, vd, vreg_of[n->left], sz, (int)n->lit_bits, is_unsigned));
            else emit(b, enc_int_vec_bin(n->op, vd, vreg_of[n->left], vreg_of[n->right], sz));
        } else if (n->kind == PJ_ARITH_NODE_COMPARE) {
            if (!is_float) {
                emit_vec_cmp_op(b, n, vd, vreg_of[n->left], vreg_of[n->right], false, sz, is_unsigned);
            } else {
                /* Only used when consumed by SELECT; handled directly inside SELECT if ordered. */
                me_cmp_kind ck = (me_cmp_kind)n->op;
                if (ck == ME_CMP_EQ || ck == ME_CMP_NE) {
                    emit_vec_cmp_op(b, n, vd, vreg_of[n->left], vreg_of[n->right], true, sz, false);
                } else {
                    /* Defer to fcmp+fcsel in SELECT; emit placeholder free */
                    vreg_free(&free_mask, slot);
                    slot_of[i] = -1;
                }
            }
        } else if (n->kind == PJ_ARITH_NODE_SELECT) {
            const pj_arith_node *cn = &dag->nodes[n->cond];
            if (is_float && ((me_cmp_kind)cn->op != ME_CMP_EQ && (me_cmp_kind)cn->op != ME_CMP_NE)) {
                int cond = cmp_kind_to_a64_cond(cn->op);
                if (cond < 0) return false;
                emit(b, enc_fcmp_scalar(vreg_of[cn->left], vreg_of[cn->right], is_f64));
                emit(b, enc_fcsel_scalar(vd, vreg_of[n->left], vreg_of[n->right], cond, is_f64));
            } else {
                emit(b, enc_mov_vec(vd, vreg_of[n->cond]));
                emit(b, enc_bsl_vec(vd, vreg_of[n->left], vreg_of[n->right]));
            }
        } else {
            return false;
        }

        if (n->kind == PJ_ARITH_NODE_UNARY && n->left >= 0 && !dag->nodes[n->left].uniform) {
            if (--rem_uses[n->left] == 0) vreg_free(&free_mask, slot_of[n->left]);
        } else if (n->kind == PJ_ARITH_NODE_BINARY || n->kind == PJ_ARITH_NODE_COMPARE) {
            if (n->left >= 0 && !dag->nodes[n->left].uniform) {
                if (--rem_uses[n->left] == 0) vreg_free(&free_mask, slot_of[n->left]);
            }
            if ((n->kind == PJ_ARITH_NODE_COMPARE || n->op < 7) &&
                n->right >= 0 && !dag->nodes[n->right].uniform) {
                if (--rem_uses[n->right] == 0) vreg_free(&free_mask, slot_of[n->right]);
            }
        } else if (n->kind == PJ_ARITH_NODE_SELECT) {
            int kids[3] = {n->cond, n->left, n->right};
            for (int k = 0; k < 3; k++) {
                if (kids[k] >= 0 && !dag->nodes[kids[k]].uniform) {
                    if (--rem_uses[kids[k]] == 0 && slot_of[kids[k]] >= 0) {
                        vreg_free(&free_mask, slot_of[kids[k]]);
                    }
                }
            }
        }
    }

    int root_vd = vreg_of[dag->root];
    if (indexed_mode) emit(b, enc_str_v_idx(root_vd, 1, idx_reg, sz));
    else emit(b, enc_str_v_elem(root_vd, 6, 0, sz));
    return true;
}

static bool emit_vec_body(a64_buf *b, const pj_arith_dag *dag, bool is_float, int sz, int unroll,
                          const int *needed_uni_vec, const uint8_t *uni_vreg,
                          const int *in_reg_of_var) {
    int is_f64 = (sz == 3) ? 1 : 0;
    bool is_unsigned = is_unsigned_int_dtype(dag->dtype);
    uint32_t free_mask = (1U << NEON_MAX_VREGS) - 1U;
    for (int i = 0; i < dag->count; i++) {
        if (needed_uni_vec[i]) {
            for (int p = 0; p < NEON_MAX_VREGS; p++) {
                if (NEON_VREG_POOL[p] == uni_vreg[i]) {
                    free_mask &= ~(1U << p);
                    break;
                }
            }
        }
    }

    int rem_uses[ME_PJ_ARITH_MAX_NODES];
    int slots[ME_PJ_ARITH_MAX_NODES][4];
    int vregs[ME_PJ_ARITH_MAX_NODES][4];
    for (int i = 0; i < dag->count; i++) {
        rem_uses[i] = 0;
        for (int u = 0; u < 4; u++) {
            slots[i][u] = -1;
            vregs[i][u] = needed_uni_vec[i] ? uni_vreg[i] : 0;
        }
    }
    rem_uses[dag->root] = 1;
    for (int i = 0; i < dag->count; i++) {
        const pj_arith_node *n = &dag->nodes[i];
        if (n->uniform) continue;
        neon_node_uses(dag, n, rem_uses);
    }

    for (int i = 0; i < dag->count; i++) {
        const pj_arith_node *n = &dag->nodes[i];
        if (n->uniform) continue;

        int reuse_src = -1;
        if (n->kind == PJ_ARITH_NODE_UNARY && !dag->nodes[n->left].uniform && rem_uses[n->left] == 1) {
            reuse_src = n->left;
        } else if (n->kind == PJ_ARITH_NODE_BINARY && n->op < 7 &&
                   !dag->nodes[n->left].uniform && rem_uses[n->left] == 1 && n->left != n->right) {
            reuse_src = n->left;
        } else if (n->kind == PJ_ARITH_NODE_BINARY && n->op < 7 &&
                   !dag->nodes[n->right].uniform && rem_uses[n->right] == 1 && n->left != n->right) {
            reuse_src = n->right;
        } else if (n->kind == PJ_ARITH_NODE_BINARY && n->op >= 7 &&
                   !dag->nodes[n->left].uniform && rem_uses[n->left] == 1) {
            reuse_src = n->left;
        } else if (n->kind == PJ_ARITH_NODE_SELECT &&
                   !dag->nodes[n->cond].uniform && rem_uses[n->cond] == 1 &&
                   n->cond != n->left && n->cond != n->right) {
            reuse_src = n->cond;
        }

        if (reuse_src >= 0) {
            for (int u = 0; u < unroll; u++) {
                slots[i][u] = slots[reuse_src][u];
                vregs[i][u] = vregs[reuse_src][u];
                slots[reuse_src][u] = -1;
            }
        } else {
            for (int u = 0; u < unroll; u++) {
                int s = vreg_alloc(&free_mask);
                if (s < 0) return false;
                slots[i][u] = s;
                vregs[i][u] = NEON_VREG_POOL[s];
            }
        }

        if (n->kind == PJ_ARITH_NODE_VAR) {
            int gpreg = in_reg_of_var[n->var_index];
            for (int u = 0; u < unroll; u++) {
                emit(b, enc_ldr_q(vregs[i][u], gpreg, u));
            }
        } else if (n->kind == PJ_ARITH_NODE_ARRAY_CONVERT) {
            int gpreg = in_reg_of_var[n->var_index];
            for (int u = 0; u < unroll; u++) {
                if (!emit_array_convert_vec(b, vregs[i][u], gpreg, u, n->src_dtype, dag->dtype, false)) {
                    return false;
                }
            }
        } else if (n->kind == PJ_ARITH_NODE_UNARY) {
            for (int u = 0; u < unroll; u++) {
                if (is_float) emit(b, enc_fp_vec_unary(n->op, vregs[i][u], vregs[n->left][u], is_f64));
                else emit(b, enc_int_vec_unary(n->op, vregs[i][u], vregs[n->left][u], sz));
            }
        } else if (n->kind == PJ_ARITH_NODE_BINARY) {
            for (int u = 0; u < unroll; u++) {
                if (is_float) emit(b, enc_fp_vec_bin(n->op, vregs[i][u], vregs[n->left][u], vregs[n->right][u], is_f64));
                else if (n->op >= 7) emit(b, enc_int_vec_shift(n->op, vregs[i][u], vregs[n->left][u], sz, (int)n->lit_bits, is_unsigned));
                else emit(b, enc_int_vec_bin(n->op, vregs[i][u], vregs[n->left][u], vregs[n->right][u], sz));
            }
        } else if (n->kind == PJ_ARITH_NODE_COMPARE) {
            for (int u = 0; u < unroll; u++) {
                int vd = vregs[i][u];
                emit_vec_cmp_op(b, n, vd, vregs[n->left][u], vregs[n->right][u], is_float, sz, is_unsigned);
                if (i == dag->root) {
                    emit(b, enc_ushr_to_bit0_sz(vd, vd, sz));
                    if (sz == 3) {
                        emit(b, enc_xtn(vd, vd, 2));
                        emit(b, enc_xtn(vd, vd, 1));
                        emit(b, enc_xtn(vd, vd, 0));
                        emit(b, enc_str_v_elem(vd, 6, u, 1));
                    } else if (sz == 2) {
                        emit(b, enc_xtn(vd, vd, 1));
                        emit(b, enc_xtn(vd, vd, 0));
                        emit(b, enc_str_v_elem(vd, 6, u, 2));
                    } else if (sz == 1) {
                        emit(b, enc_xtn(vd, vd, 0));
                        emit(b, enc_str_v_elem(vd, 6, u, 3));
                    } else {
                        emit(b, enc_str_q(vd, 6, u));
                    }
                }
            }
            if (i == dag->root) return true;
        } else if (n->kind == PJ_ARITH_NODE_SELECT) {
            for (int u = 0; u < unroll; u++) {
                if (vregs[i][u] != vregs[n->cond][u]) {
                    emit(b, enc_mov_vec(vregs[i][u], vregs[n->cond][u]));
                }
                emit(b, enc_bsl_vec(vregs[i][u], vregs[n->left][u], vregs[n->right][u]));
            }
        } else {
            return false;
        }

        if (n->kind == PJ_ARITH_NODE_UNARY && n->left >= 0 && !dag->nodes[n->left].uniform) {
            if (--rem_uses[n->left] == 0 && slots[n->left][0] >= 0) {
                for (int u = 0; u < unroll; u++) vreg_free(&free_mask, slots[n->left][u]);
            }
        } else if (n->kind == PJ_ARITH_NODE_BINARY || n->kind == PJ_ARITH_NODE_COMPARE) {
            if (n->left >= 0 && !dag->nodes[n->left].uniform) {
                if (--rem_uses[n->left] == 0 && slots[n->left][0] >= 0) {
                    for (int u = 0; u < unroll; u++) vreg_free(&free_mask, slots[n->left][u]);
                }
            }
            if ((n->kind == PJ_ARITH_NODE_COMPARE || n->op < 7) &&
                n->right >= 0 && !dag->nodes[n->right].uniform) {
                if (--rem_uses[n->right] == 0 && slots[n->right][0] >= 0) {
                    for (int u = 0; u < unroll; u++) vreg_free(&free_mask, slots[n->right][u]);
                }
            }
        } else if (n->kind == PJ_ARITH_NODE_SELECT) {
            int kids[3] = {n->cond, n->left, n->right};
            for (int k = 0; k < 3; k++) {
                if (kids[k] >= 0 && !dag->nodes[kids[k]].uniform) {
                    if (--rem_uses[kids[k]] == 0 && slots[kids[k]][0] >= 0) {
                        for (int u = 0; u < unroll; u++) vreg_free(&free_mask, slots[kids[k]][u]);
                    }
                }
            }
        }
    }

    for (int u = 0; u < unroll; u++) {
        emit(b, enc_str_q(vregs[dag->root][u], 6, u));
    }
    return true;
}

static void *alloc_exec_mem(const uint32_t *code, size_t code_bytes, size_t *out_size) {
    long page = sysconf(_SC_PAGESIZE);
    size_t page_size = page > 0 ? (size_t)page : 4096;
    size_t alloc_size = ((code_bytes + page_size - 1) / page_size) * page_size;
    void *mem = MAP_FAILED;
#if defined(__APPLE__) && defined(MAP_JIT)
    mem = mmap(NULL, alloc_size, PROT_READ | PROT_WRITE | PROT_EXEC,
               MAP_PRIVATE | MAP_ANONYMOUS | MAP_JIT, -1, 0);
    if (mem != MAP_FAILED) {
        pthread_jit_write_protect_np(0);
        memcpy(mem, code, code_bytes);
        pthread_jit_write_protect_np(1);
        sys_icache_invalidate(mem, code_bytes);
        *out_size = alloc_size;
        return mem;
    }
#endif
    mem = mmap(NULL, alloc_size, PROT_READ | PROT_WRITE,
               MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) return NULL;
    memcpy(mem, code, code_bytes);
    if (mprotect(mem, alloc_size, PROT_READ | PROT_EXEC) != 0) {
        munmap(mem, alloc_size);
        return NULL;
    }
#if defined(__APPLE__)
    sys_icache_invalidate(mem, code_bytes);
#else
    __builtin___clear_cache((char *)mem, (char *)mem + code_bytes);
#endif
    *out_size = alloc_size;
    return mem;
}

static bool dtype_neon_info(me_dtype d, bool *is_float, int *sz) {
    switch (d) {
        case ME_FLOAT32: *is_float = true;  *sz = 2; return true;
        case ME_FLOAT64: *is_float = true;  *sz = 3; return true;
        case ME_INT8:
        case ME_UINT8:   *is_float = false; *sz = 0; return true;
        case ME_INT16:
        case ME_UINT16:  *is_float = false; *sz = 1; return true;
        case ME_INT32:
        case ME_UINT32:  *is_float = false; *sz = 2; return true;
        case ME_INT64:
        case ME_UINT64:  *is_float = false; *sz = 3; return true;
        default: return false;
    }
}

bool dsl_menudet_try_emit_simd(me_dsl_compiled_program *p, const pj_arith_dag *dag) {
    if (!p || !dag || !dsl_menudet_simd_env_enabled("ME_DSL_JIT_NEON_FUSED")) return false;
    if (p->compiler != ME_DSL_COMPILER_LIBTCC || p->fp_mode != ME_DSL_FP_STRICT) return false;
    if (p->output_is_scalar || p->uses_ndim || p->uses_flat_idx ||
        p->uses_i_mask || p->uses_n_mask) return false;
    bool is_float = false;
    int sz = 0;
    if (!dtype_neon_info(dag->dtype, &is_float, &sz)) return false;
    if (dag->count <= 0 || dag->root < 0 || dag->root >= dag->count) return false;
    bool is_compare = (dag->nodes[dag->root].kind == PJ_ARITH_NODE_COMPARE);
    bool is_unsigned = is_unsigned_int_dtype(dag->dtype);
    /* Uniform-only fill expressions already hit optimized host fill kernels. */
    if (!is_compare && dag->nodes[dag->root].uniform) return false;

    int elem_bytes = 1 << sz;
    int lanes = 16 / elem_bytes;
    int out_elem_bytes = is_compare ? 1 : elem_bytes;
    /* Ordered FP comparisons (LT/LE/GT/GE) use scalar fcmp (quiet on qNaN,
     * raises on sNaN); NEON fcmgt/fcmge would spuriously signal on qNaN. */
    bool scalar_only = false;
    if (is_compare && dag->nodes[dag->root].uniform) return false;

    int array_vars[NEON_MAX_ARRAY_INPUTS];
    int array_elem_bytes[NEON_MAX_ARRAY_INPUTS];
    int in_reg_of_var[ME_MAX_VARS];
    for (int i = 0; i < ME_MAX_VARS; i++) in_reg_of_var[i] = -1;
    int n_array = 0;
    int needed_uni_vec[ME_PJ_ARITH_MAX_NODES];
    memset(needed_uni_vec, 0, sizeof(needed_uni_vec));

    for (int i = 0; i < dag->count; i++) {
        const pj_arith_node *n = &dag->nodes[i];
        switch (n->kind) {
            case PJ_ARITH_NODE_VAR:
                if (n->var_index < 0 || n->var_index >= p->n_inputs) return false;
                if (in_reg_of_var[n->var_index] < 0) {
                    if (n_array >= NEON_MAX_ARRAY_INPUTS) return false;
                    in_reg_of_var[n->var_index] = NEON_IN_GPREGS[n_array];
                    array_elem_bytes[n_array] = elem_bytes;
                    array_vars[n_array++] = n->var_index;
                }
                break;
            case PJ_ARITH_NODE_UNIFORM_VAR:
                if (n->var_index < 0 || n->var_index >= p->n_inputs) return false;
                break;
            case PJ_ARITH_NODE_UNIFORM_CONVERSION:
                if (!is_float || n->var_index < 0 || n->var_index >= p->n_inputs) return false;
                if (n->src_dtype != ME_BOOL && n->src_dtype != ME_INT8 && n->src_dtype != ME_UINT8 &&
                    n->src_dtype != ME_INT16 && n->src_dtype != ME_UINT16 &&
                    n->src_dtype != ME_INT32 && n->src_dtype != ME_UINT32 &&
                    n->src_dtype != ME_INT64 && n->src_dtype != ME_UINT64) return false;
                break;
            case PJ_ARITH_NODE_ARRAY_CONVERT: {
                if (n->var_index < 0 || n->var_index >= p->n_inputs) return false;
                if (sz < 2) return false; /* target must be 32-bit or 64-bit */
                int src_eb = 0;
                switch (n->src_dtype) {
                    case ME_INT8:
                    case ME_UINT8:   src_eb = 1; break;
                    case ME_INT16:
                    case ME_UINT16:  src_eb = 2; break;
                    case ME_INT32:
                    case ME_UINT32:  src_eb = 4; break;
                    case ME_FLOAT32: if (dag->dtype != ME_FLOAT64) return false; src_eb = 4; break;
                    default: return false;
                }
                if (!is_float && ((is_unsigned && !is_unsigned_int_dtype(n->src_dtype)) || src_eb >= elem_bytes)) {
                    return false;
                }
                if (in_reg_of_var[n->var_index] < 0) {
                    if (n_array >= NEON_MAX_ARRAY_INPUTS) return false;
                    in_reg_of_var[n->var_index] = NEON_IN_GPREGS[n_array];
                    array_elem_bytes[n_array] = src_eb;
                    array_vars[n_array++] = n->var_index;
                } else {
                    for (int a = 0; a < n_array; a++) {
                        if (array_vars[a] == n->var_index && array_elem_bytes[a] != src_eb) return false;
                    }
                }
                break;
            }
            case PJ_ARITH_NODE_LITERAL:
                break;
            case PJ_ARITH_NODE_UNARY:
                if (n->left < 0 || n->left >= i) return false;
                if (is_float) {
                    if (n->op < 0 || n->op > 2) return false; /* neg, fabs, sqrt */
                } else {
                    if (n->op != 0 && n->op != 3) return false; /* neg, bitnot */
                }
                if (!n->uniform && dag->nodes[n->left].uniform) needed_uni_vec[n->left] = 1;
                break;
            case PJ_ARITH_NODE_BINARY:
                if (n->left < 0 || n->left >= i) return false;
                if (is_float) {
                    if (n->op < 0 || n->op > 3) return false;
                    if (n->right < 0 || n->right >= i) return false;
                } else if (n->op >= 7 && n->op <= 8) {
                    if (n->lit_bits >= (uint64_t)(8 << sz)) return false;
                } else {
                    if (n->op < 0 || n->op > 6 || n->op == 3) return false;
                    if (sz == 3 && n->op == 2) return false; /* no mul.2d on NEON */
                    if (n->right < 0 || n->right >= i) return false;
                }
                if (!n->uniform) {
                    if (dag->nodes[n->left].uniform) needed_uni_vec[n->left] = 1;
                    if (n->op < 7 && dag->nodes[n->right].uniform) needed_uni_vec[n->right] = 1;
                }
                break;
            case PJ_ARITH_NODE_COMPARE: {
                if (n->left < 0 || n->left >= i || n->right < 0 || n->right >= i) return false;
                me_cmp_kind ck = (me_cmp_kind)n->op;
                if (ck != ME_CMP_EQ && ck != ME_CMP_NE && ck != ME_CMP_LT &&
                    ck != ME_CMP_LE && ck != ME_CMP_GT && ck != ME_CMP_GE) return false;
                if (is_float && (ck == ME_CMP_LT || ck == ME_CMP_LE || ck == ME_CMP_GT || ck == ME_CMP_GE)) {
                    scalar_only = true;
                }
                if (!n->uniform) {
                    if (dag->nodes[n->left].uniform) needed_uni_vec[n->left] = 1;
                    if (dag->nodes[n->right].uniform) needed_uni_vec[n->right] = 1;
                }
                break;
            }
            case PJ_ARITH_NODE_SELECT:
                if (n->cond < 0 || n->cond >= i || n->left < 0 || n->left >= i ||
                    n->right < 0 || n->right >= i) return false;
                if (dag->nodes[n->cond].kind != PJ_ARITH_NODE_COMPARE) return false;
                if (!n->uniform) {
                    if (dag->nodes[n->cond].uniform) needed_uni_vec[n->cond] = 1;
                    if (dag->nodes[n->left].uniform) needed_uni_vec[n->left] = 1;
                    if (dag->nodes[n->right].uniform) needed_uni_vec[n->right] = 1;
                }
                break;
            default:
                return false;
        }
    }
    /* Uniform ordered float compare inside SELECT isn't vectorized either; decline. */
    for (int i = 0; i < dag->count; i++) {
        const pj_arith_node *n = &dag->nodes[i];
        if (n->uniform && n->kind == PJ_ARITH_NODE_COMPARE && is_float) {
            me_cmp_kind ck = (me_cmp_kind)n->op;
            if (ck != ME_CMP_EQ && ck != ME_CMP_NE) return false;
        }
    }

    uint8_t uni_vreg[ME_PJ_ARITH_MAX_NODES];
    memset(uni_vreg, 0, sizeof(uni_vreg));
    int n_uni_vec = 0;
    for (int i = 0; i < dag->count; i++) {
        if (needed_uni_vec[i]) {
            if (n_uni_vec >= NEON_MAX_VREGS) return false;
            uni_vreg[i] = NEON_VREG_POOL[n_uni_vec++];
        }
    }

    int peak_live = neon_peak_live_inplace(dag);

    int avail = NEON_MAX_VREGS - n_uni_vec;
    int unroll = 0;
    if (scalar_only) {
        if (peak_live > avail) return false;
    } else {
        if (peak_live * 4 <= avail) unroll = 4;
        else if (peak_live * 2 <= avail) unroll = 2;
        else if (peak_live <= avail) unroll = 1;
        else return false;
    }

    a64_buf b = {0};
    emit(&b, enc_cmp_x_imm(2, 0));
    int br_neg = b.count;
    emit(&b, enc_bcond(11, 0));
    int br_zero = b.count;
    emit(&b, enc_bcond(0, 0));

    emit(&b, enc_ldr_x(3, 0, p->n_inputs));
    int br_masked = b.count;
    emit(&b, enc_cbnz_x(3, 0));

    for (int a = 0; a < n_array; a++) {
        emit(&b, enc_ldr_x(NEON_IN_GPREGS[a], 0, array_vars[a]));
    }
    emit(&b, enc_mov_x(6, 1));
    emit(&b, enc_mov_x(4, 2));

    if (!emit_uniform_init(&b, dag, is_float, sz, needed_uni_vec, uni_vreg, !scalar_only)) {
        return false;
    }

    if (!scalar_only) {
        int main_step = unroll * lanes;
        int main_out_bytes = is_compare ? main_step : (unroll * 16);
        emit(&b, enc_cmp_x_imm(4, main_step));
        int br_skip_main = b.count;
        emit(&b, enc_bcond(11, 0));
        int lbl_main = b.count;
        if (!emit_vec_body(&b, dag, is_float, sz, unroll, needed_uni_vec, uni_vreg, in_reg_of_var)) {
            return false;
        }
        for (int a = 0; a < n_array; a++) {
            emit(&b, enc_add_x_imm(NEON_IN_GPREGS[a], NEON_IN_GPREGS[a], main_step * array_elem_bytes[a]));
        }
        emit(&b, enc_add_x_imm(6, 6, main_out_bytes));
        emit(&b, enc_subs_x_imm(4, 4, main_step));
        emit(&b, enc_cmp_x_imm(4, main_step));
        emit(&b, enc_bcond(10, lbl_main - b.count));
        patch_bcond(&b, br_skip_main, b.count);

        if (unroll > 1) {
            int vec1_out_bytes = is_compare ? lanes : 16;
            emit(&b, enc_cmp_x_imm(4, lanes));
            int br_skip_vec1 = b.count;
            emit(&b, enc_bcond(11, 0));
            int lbl_vec1 = b.count;
            if (!emit_vec_body(&b, dag, is_float, sz, 1, needed_uni_vec, uni_vreg, in_reg_of_var)) {
                return false;
            }
            for (int a = 0; a < n_array; a++) {
                emit(&b, enc_add_x_imm(NEON_IN_GPREGS[a], NEON_IN_GPREGS[a], lanes * array_elem_bytes[a]));
            }
            emit(&b, enc_add_x_imm(6, 6, vec1_out_bytes));
            emit(&b, enc_subs_x_imm(4, 4, lanes));
            emit(&b, enc_cmp_x_imm(4, lanes));
            emit(&b, enc_bcond(10, lbl_vec1 - b.count));
            patch_bcond(&b, br_skip_vec1, b.count);
        }
    }

    emit(&b, enc_cmp_x_imm(4, 0));
    int br_skip_scalar = b.count;
    emit(&b, enc_bcond(13, 0));
    int lbl_scalar = b.count;
    if (!emit_scalar_body(&b, dag, is_float, sz, needed_uni_vec, uni_vreg, in_reg_of_var, 4, false)) {
        return false;
    }
    for (int a = 0; a < n_array; a++) {
        emit(&b, enc_add_x_imm(NEON_IN_GPREGS[a], NEON_IN_GPREGS[a], array_elem_bytes[a]));
    }
    emit(&b, enc_add_x_imm(6, 6, out_elem_bytes));
    emit(&b, enc_subs_x_imm(4, 4, 1));
    emit(&b, enc_bcond(1, lbl_scalar - b.count));

    int lbl_done = b.count;
    patch_bcond(&b, br_zero, lbl_done);
    patch_bcond(&b, br_skip_scalar, lbl_done);
    emit(&b, enc_movz_w(0, 0, 0));
    emit(&b, 0xD65F03C0U);

    patch_bcond(&b, br_neg, b.count);
    emit(&b, 0x12800000U);
    emit(&b, 0xD65F03C0U);

    patch_bcond(&b, br_masked, b.count);
    for (int a = 0; a < n_array; a++) {
        emit(&b, enc_ldr_x(NEON_IN_GPREGS[a], 0, array_vars[a]));
    }
    emit(&b, enc_movz_x(4, 0, 0));
    emit(&b, enc_movz_w(8, 0, 0));

    int lbl_mask_loop = b.count;
    emit(&b, enc_ldrb_reg(5, 3, 4));
    int br_mask_skip = b.count;
    emit(&b, enc_cbz_w(5, 0));

    int br_uni_ready = b.count;
    emit(&b, enc_cbnz_w(8, 0));
    if (!emit_uniform_init(&b, dag, is_float, sz, needed_uni_vec, uni_vreg, false)) {
        return false;
    }
    emit(&b, enc_movz_w(8, 1, 0));
    patch_bcond(&b, br_uni_ready, b.count);

    if (!emit_scalar_body(&b, dag, is_float, sz, needed_uni_vec, uni_vreg, in_reg_of_var, 4, true)) {
        return false;
    }

    patch_bcond(&b, br_mask_skip, b.count);
    emit(&b, enc_add_x_imm(4, 4, 1));
    emit(&b, enc_cmp_x_reg(4, 2));
    emit(&b, enc_bcond(11, lbl_mask_loop - b.count));
    emit(&b, enc_b(lbl_done - b.count));

    if (b.overflow) return false;

    size_t code_bytes = (size_t)b.count * sizeof(uint32_t);
    size_t alloc_size = 0;
    void *mem = alloc_exec_mem(b.insns, code_bytes, &alloc_size);
    if (!mem) return false;

    p->jit_simd_mem = mem;
    p->jit_simd_mem_size = alloc_size;
    p->jit_simd_fn = (me_dsl_jit_kernel_fn)mem;
    p->jit_kernel_fn = p->jit_simd_fn;
    p->menudet_jit_arith_nnodes = (uint16_t)dag->count;
    p->menudet_jit_arith_ntemps = (uint8_t)peak_live;
    dsl_tracef("menudet jit neon fused: dtype=%s cmp=%d nodes=%d uni_vec=%d peak_live=%d unroll=%d scalar=%d bytes=%zu",
               dag->var_type ? dag->var_type : "?", is_compare ? 1 : 0,
               dag->count, n_uni_vec, peak_live, unroll, scalar_only ? 1 : 0, code_bytes);
    return true;
}

static inline uint32_t enc_bic_vec(int vd, int vn, int vm) {
    return 0x4E601C00U | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | (uint32_t)vd;
}
static inline uint32_t enc_fcmgt_vec(int vd, int vn, int vm, int is_f64) {
    return 0x6EA0E400U | ((uint32_t)is_f64 << 22) | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | (uint32_t)vd;
}
static inline uint32_t enc_fcmge_vec(int vd, int vn, int vm, int is_f64) {
    return 0x6E20E400U | ((uint32_t)is_f64 << 22) | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | (uint32_t)vd;
}
static inline uint32_t enc_fmov_x_d(int xd, int vn) {
    return 0x9E660000U | ((uint32_t)vn << 5) | (uint32_t)xd;
}
static inline uint32_t enc_umov_x_d1(int xd, int vn) {
    return 0x4E183C00U | ((uint32_t)vn << 5) | (uint32_t)xd;
}
static inline uint32_t enc_orr_x(int xd, int xn, int xm) {
    return 0xAA000000U | ((uint32_t)xm << 16) | ((uint32_t)xn << 5) | (uint32_t)xd;
}
static inline uint32_t enc_cbz_x(int rt, int off) {
    return 0xB4000000U | (((uint32_t)off & 0x7FFFFU) << 5) | (uint32_t)rt;
}
static inline uint32_t enc_scvtf_from_x(int vd, int xn, int is_f64) {
    return 0x9E220000U | ((uint32_t)is_f64 << 22) | ((uint32_t)xn << 5) | (uint32_t)vd;
}
static inline uint32_t enc_add_x_reg(int rd, int rn, int rm) {
    return 0x8B000000U | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd;
}
static inline uint32_t enc_movi_allones(int vd) {
    return 0x6F07E7E0U | (uint32_t)vd; /* movi v.2d, #0xffffffffffffffff */
}

static void neon_loop_emit_mov_i64(a64_buf *b, int xd, int64_t val) {
    uint64_t u = (uint64_t)val;
    emit(b, 0xD2800000U | (((uint32_t)(u & 0xFFFFU)) << 5) | (uint32_t)xd);
    for (int hw = 1; hw < 4; hw++) {
        uint16_t part = (uint16_t)((u >> (hw * 16)) & 0xFFFFU);
        if (part != 0) emit(b, 0xF2800000U | ((uint32_t)hw << 21) | ((uint32_t)part << 5) | (uint32_t)xd);
    }
}

static void neon_loop_emit_lit(a64_buf *b, int vd, uint64_t bits, int is_f64, bool vec) {
    if (is_f64) {
        neon_loop_emit_mov_i64(b, 8, (int64_t)bits);
        emit(b, enc_fmov_d_x(vd, 8));
    } else {
        uint32_t u = (uint32_t)bits;
        emit(b, enc_movz_w(8, (uint16_t)(u & 0xFFFFU), 0));
        if (u >> 16) emit(b, enc_movk_w(8, (uint16_t)(u >> 16), 1));
        emit(b, enc_fmov_s_w(vd, 8));
    }
    if (vec) emit(b, enc_dup_vec_lane0(vd, vd, is_f64 ? 3 : 2));
}

static void neon_loop_test_zero_mask(a64_buf *b, int vmask, int tmp_x1, int tmp_x2) {
    emit(b, enc_fmov_x_d(tmp_x1, vmask));
    emit(b, enc_umov_x_d1(tmp_x2, vmask));
    emit(b, enc_orr_x(tmp_x1, tmp_x1, tmp_x2));
}

typedef struct {
    const pj_loop_plan *plan;
    int is_f64;
    int sz;
    int loc_reg[ME_PJ_LOOP_MAX_LOCALS];
    int in_reg[ME_PJ_LOOP_MAX_INPUTS];
    int in_masked_reg[ME_PJ_LOOP_MAX_INPUTS];
    int active_reg;
    int out_reg;
    int n_lit_hoist;
    uint64_t lit_vals[4];
    int lit_regs[4];
    int iter_gp;
    uint32_t tmp_pool_mask;
} neon_loop_state;

static int nloop_alloc_tmp(neon_loop_state *st) {
    for (int i = 0; i < NEON_MAX_VREGS; i++) {
        if (st->tmp_pool_mask & (1U << i)) {
            st->tmp_pool_mask &= ~(1U << i);
            return NEON_VREG_POOL[i];
        }
    }
    return -1;
}
static void nloop_free_tmp(neon_loop_state *st, int r) {
    for (int i = 0; i < NEON_MAX_VREGS; i++) {
        if (NEON_VREG_POOL[i] == r) { st->tmp_pool_mask |= (1U << i); return; }
    }
}

static int nloop_eval_expr(a64_buf *b, neon_loop_state *st, int idx, bool vec, bool use_masked_in,
                           bool *out_is_tmp) {
    const pj_loop_node *n = &st->plan->nodes[idx];
    *out_is_tmp = false;
    if (n->kind == PJ_LOOP_NODE_LOCAL) return st->loc_reg[n->idx];
    if (n->kind == PJ_LOOP_NODE_VAR) {
        return (vec && use_masked_in && st->in_masked_reg[n->idx] >= 0) ?
               st->in_masked_reg[n->idx] : st->in_reg[n->idx];
    }
    if (n->kind == PJ_LOOP_NODE_LITERAL) {
        for (int k = 0; k < st->n_lit_hoist; k++) {
            if (st->lit_vals[k] == n->lit_bits) return st->lit_regs[k];
        }
        int r = nloop_alloc_tmp(st);
        if (r < 0) return -1;
        neon_loop_emit_lit(b, r, n->lit_bits, st->is_f64, vec);
        *out_is_tmp = true;
        return r;
    }
    if (n->kind == PJ_LOOP_NODE_ITER) {
        int r = nloop_alloc_tmp(st);
        if (r < 0) return -1;
        emit(b, enc_scvtf_from_x(r, st->iter_gp, st->is_f64));
        if (vec) emit(b, enc_dup_vec_lane0(r, r, st->sz));
        *out_is_tmp = true;
        return r;
    }
    if (n->kind == PJ_LOOP_NODE_UNARY) {
        bool lt = false;
        int lr = nloop_eval_expr(b, st, n->left, vec, use_masked_in, &lt);
        if (lr < 0) return -1;
        int dst = lt ? lr : nloop_alloc_tmp(st);
        if (dst < 0) return -1;
        emit(b, vec ? enc_fp_vec_unary(n->op, dst, lr, st->is_f64) :
                      enc_fp_scalar_unary(n->op, dst, lr, st->is_f64));
        *out_is_tmp = true;
        return dst;
    }
    if (n->kind == PJ_LOOP_NODE_BINARY) {
        bool lt = false, rt = false;
        int lr = nloop_eval_expr(b, st, n->left, vec, use_masked_in, &lt);
        int rr = nloop_eval_expr(b, st, n->right, vec, use_masked_in, &rt);
        if (lr < 0 || rr < 0) return -1;
        int dst = lt ? lr : rt ? rr : nloop_alloc_tmp(st);
        if (dst < 0) return -1;
        emit(b, vec ? enc_fp_vec_bin(n->op, dst, lr, rr, st->is_f64) :
                      enc_fp_scalar_bin(n->op, dst, lr, rr, st->is_f64));
        if (lt && dst != lr) nloop_free_tmp(st, lr);
        if (rt && dst != rr) nloop_free_tmp(st, rr);
        *out_is_tmp = true;
        return dst;
    }
    if (n->kind == PJ_LOOP_NODE_COMPARE) {
        me_cmp_kind ck = (me_cmp_kind)n->op;
        bool lt = false, rt = false;
        int lr = nloop_eval_expr(b, st, n->left, vec, use_masked_in, &lt);
        int rr = nloop_eval_expr(b, st, n->right, vec, use_masked_in, &rt);
        if (lr < 0 || rr < 0) return -1;
        if (!vec) {
            emit(b, enc_fcmp_scalar(lr, rr, st->is_f64));
            if (lt) nloop_free_tmp(st, lr);
            if (rt) nloop_free_tmp(st, rr);
            return ck;
        }
        int dst = nloop_alloc_tmp(st);
        if (dst < 0) return -1;
        if (ck == ME_CMP_EQ || ck == ME_CMP_NE) {
            emit(b, enc_fcmeq_vec(dst, lr, rr, st->is_f64));
            if (ck == ME_CMP_NE) emit(b, enc_not_vec(dst, dst));
        } else {
            /* Quiet-on-qNaN, signaling-on-sNaN ordered vector float compare:
             * ord = (a == a) [& (b == b)]; safe = x & ord; raw = fcmgt/ge(safe); res = raw & ord. */
            int ord = nloop_alloc_tmp(st);
            int sa = nloop_alloc_tmp(st);
            if (ord < 0 || sa < 0) return -1;
            bool r_finite = (st->plan->nodes[n->right].kind == PJ_LOOP_NODE_LITERAL);
            bool l_finite = (st->plan->nodes[n->left].kind == PJ_LOOP_NODE_LITERAL);
            if (!l_finite) emit(b, enc_fcmeq_vec(ord, lr, lr, st->is_f64));
            if (!r_finite) {
                int ob = l_finite ? ord : nloop_alloc_tmp(st);
                if (ob < 0) return -1;
                emit(b, enc_fcmeq_vec(ob, rr, rr, st->is_f64));
                if (!l_finite) { emit(b, enc_and_vec(ord, ord, ob)); nloop_free_tmp(st, ob); }
            }
            if (l_finite && r_finite) {
                if (ck == ME_CMP_GT) emit(b, enc_fcmgt_vec(dst, lr, rr, st->is_f64));
                else if (ck == ME_CMP_GE) emit(b, enc_fcmge_vec(dst, lr, rr, st->is_f64));
                else if (ck == ME_CMP_LT) emit(b, enc_fcmgt_vec(dst, rr, lr, st->is_f64));
                else emit(b, enc_fcmge_vec(dst, rr, lr, st->is_f64));
            } else {
                int sb = r_finite ? rr : nloop_alloc_tmp(st);
                if (sb < 0) return -1;
                emit(b, enc_and_vec(sa, lr, ord));
                if (!r_finite) emit(b, enc_and_vec(sb, rr, ord));
                if (ck == ME_CMP_GT) emit(b, enc_fcmgt_vec(dst, sa, sb, st->is_f64));
                else if (ck == ME_CMP_GE) emit(b, enc_fcmge_vec(dst, sa, sb, st->is_f64));
                else if (ck == ME_CMP_LT) emit(b, enc_fcmgt_vec(dst, sb, sa, st->is_f64));
                else emit(b, enc_fcmge_vec(dst, sb, sa, st->is_f64));
                emit(b, enc_and_vec(dst, dst, ord));
                if (!r_finite) nloop_free_tmp(st, sb);
            }
            nloop_free_tmp(st, sa);
            nloop_free_tmp(st, ord);
        }
        if (lt) nloop_free_tmp(st, lr);
        if (rt) nloop_free_tmp(st, rr);
        *out_is_tmp = true;
        return dst;
    }
    return -1;
}

static bool nloop_emit_scalar_lane(a64_buf *b, neon_loop_state *st, int idx_reg, bool indexed) {
    const pj_loop_plan *plan = st->plan;
    for (int a = 0; a < plan->n_inputs; a++) {
        if (plan->input_uniform[a]) {
            emit(b, enc_ldr_x(8, 0, plan->input_vars[a]));
            emit(b, enc_ldr_v_elem(st->in_reg[a], 8, st->sz));
        } else if (indexed) {
            emit(b, enc_ldr_v_idx(st->in_reg[a], NEON_IN_GPREGS[a], idx_reg, st->sz));
        } else {
            emit(b, enc_ldr_v_elem(st->in_reg[a], NEON_IN_GPREGS[a], st->sz));
        }
    }
    for (int i = 0; i < plan->n_init; i++) {
        bool t = false;
        int r = nloop_eval_expr(b, st, plan->init[i].expr_node, false, false, &t);
        if (r < 0) return false;
        int dst = st->loc_reg[plan->init[i].local_idx];
        if (r != dst) emit(b, enc_mov_vec(dst, r));
        if (t) nloop_free_tmp(st, r);
    }
    neon_loop_emit_mov_i64(b, 14, plan->start);
    neon_loop_emit_mov_i64(b, 15, plan->stop);
    neon_loop_emit_mov_i64(b, 16, plan->step);
    int lbl_l = b->count;
    int br_brk = -1;
    if (plan->has_break) {
        bool t = false;
        int ck = nloop_eval_expr(b, st, plan->break_cond, false, false, &t);
        if (ck < 0) return false;
        int a64_cc = (ck == ME_CMP_EQ) ? 0 : (ck == ME_CMP_NE) ? 1 : (ck == ME_CMP_LT) ? 4 :
                     (ck == ME_CMP_LE) ? 9 : (ck == ME_CMP_GT) ? 12 : 10;
        /* Branch over break block if condition is false (inverted condition). */
        int br_nobrk = b->count;
        emit(b, enc_bcond(a64_cc ^ 1, 0));
        for (int j = 0; j < plan->n_break_assign; j++) {
            bool bt = false;
            int br = nloop_eval_expr(b, st, plan->break_assign[j].expr_node, false, false, &bt);
            if (br < 0) return false;
            int dst = st->loc_reg[plan->break_assign[j].local_idx];
            if (br != dst) emit(b, enc_mov_vec(dst, br));
            if (bt) nloop_free_tmp(st, br);
        }
        br_brk = b->count;
        emit(b, enc_b(0));
        patch_bcond(b, br_nobrk, b->count);
    }
    for (int i = 0; i < plan->n_body; i++) {
        bool t = false;
        int r = nloop_eval_expr(b, st, plan->body[i].expr_node, false, false, &t);
        if (r < 0) return false;
        int dst = st->loc_reg[plan->body[i].local_idx];
        if (r != dst) emit(b, enc_mov_vec(dst, r));
        if (t) nloop_free_tmp(st, r);
    }
    emit(b, enc_add_x_reg(14, 14, 16));
    emit(b, enc_cmp_x_reg(14, 15));
    emit(b, enc_bcond(plan->step > 0 ? 11 : 12, lbl_l - b->count));
    if (br_brk >= 0) patch_b(b, br_brk, b->count);

    bool rt = false;
    int rr = nloop_eval_expr(b, st, plan->ret_node, false, false, &rt);
    if (rr < 0) return false;
    if (indexed) emit(b, enc_str_v_idx(rr, 6, idx_reg, st->sz));
    else emit(b, enc_str_v_elem(rr, 6, 0, st->sz));
    if (rt) nloop_free_tmp(st, rr);
    return true;
}

static bool nloop_emit_vec_chunk(a64_buf *b, neon_loop_state *st, bool need_out_snap) {
    const pj_loop_plan *plan = st->plan;
    for (int a = 0; a < plan->n_inputs; a++) {
        if (plan->input_uniform[a]) {
            emit(b, enc_ldr_x(8, 0, plan->input_vars[a]));
            emit(b, enc_ldr_v_elem(st->in_reg[a], 8, st->sz));
            emit(b, enc_dup_vec_lane0(st->in_reg[a], st->in_reg[a], st->sz));
        } else {
            emit(b, enc_ldr_q(st->in_reg[a], NEON_IN_GPREGS[a], 0));
        }
        if (st->in_masked_reg[a] >= 0 && st->in_masked_reg[a] != st->in_reg[a]) {
            emit(b, enc_mov_vec(st->in_masked_reg[a], st->in_reg[a]));
        }
    }
    if (plan->has_break) emit(b, enc_movi_allones(st->active_reg));
    for (int i = 0; i < plan->n_init; i++) {
        bool t = false;
        int r = nloop_eval_expr(b, st, plan->init[i].expr_node, true, false, &t);
        if (r < 0) return false;
        int dst = st->loc_reg[plan->init[i].local_idx];
        if (r != dst) emit(b, enc_mov_vec(dst, r));
        if (t) nloop_free_tmp(st, r);
    }
    neon_loop_emit_mov_i64(b, 14, plan->start);
    neon_loop_emit_mov_i64(b, 15, plan->stop);
    neon_loop_emit_mov_i64(b, 16, plan->step);
    int lbl_l = b->count;
    int br_all_done = -1;
    if (plan->has_break) {
        bool ct = false;
        int cond = nloop_eval_expr(b, st, plan->break_cond, true, true, &ct);
        if (cond < 0) return false;
        emit(b, enc_and_vec(cond, cond, st->active_reg));
        neon_loop_test_zero_mask(b, cond, 12, 13);
        int br_no_esc = b->count;
        emit(b, enc_cbz_x(12, 0));

        /* Cold escape path: update break-assigned locals via bsl(cond, new, old). */
        for (int j = 0; j < plan->n_break_assign; j++) {
            bool bt = false;
            int br = nloop_eval_expr(b, st, plan->break_assign[j].expr_node, true, true, &bt);
            int m = nloop_alloc_tmp(st);
            if (br < 0 || m < 0) return false;
            int dst = st->loc_reg[plan->break_assign[j].local_idx];
            emit(b, enc_mov_vec(m, cond));
            emit(b, enc_bsl_vec(m, br, dst));
            emit(b, enc_mov_vec(dst, m));
            nloop_free_tmp(st, m);
            if (bt) nloop_free_tmp(st, br);
        }
        if (need_out_snap) {
            bool rt = false;
            int rr = nloop_eval_expr(b, st, plan->ret_node, true, true, &rt);
            int m = nloop_alloc_tmp(st);
            if (rr < 0 || m < 0) return false;
            emit(b, enc_mov_vec(m, cond));
            emit(b, enc_bsl_vec(m, rr, st->out_reg));
            emit(b, enc_mov_vec(st->out_reg, m));
            nloop_free_tmp(st, m);
            if (rt) nloop_free_tmp(st, rr);
        }
        emit(b, enc_bic_vec(st->active_reg, st->active_reg, cond));
        if (ct) nloop_free_tmp(st, cond);

        neon_loop_test_zero_mask(b, st->active_reg, 12, 13);
        br_all_done = b->count;
        emit(b, enc_cbz_x(12, 0));

        for (int j = 0; j < plan->n_locals; j++) {
            if (plan->local_written_in_body & (1U << j)) {
                emit(b, enc_and_vec(st->loc_reg[j], st->loc_reg[j], st->active_reg));
            }
        }
        for (int a = 0; a < plan->n_inputs; a++) {
            if (st->in_masked_reg[a] >= 0) {
                emit(b, enc_and_vec(st->in_masked_reg[a], st->in_masked_reg[a], st->active_reg));
            }
        }
        patch_bcond(b, br_no_esc, b->count);
    }
    for (int i = 0; i < plan->n_body; i++) {
        bool t = false;
        int r = nloop_eval_expr(b, st, plan->body[i].expr_node, true, true, &t);
        if (r < 0) return false;
        int dst = st->loc_reg[plan->body[i].local_idx];
        if (r != dst) emit(b, enc_mov_vec(dst, r));
        if (t) nloop_free_tmp(st, r);
    }
    emit(b, enc_add_x_reg(14, 14, 16));
    emit(b, enc_cmp_x_reg(14, 15));
    emit(b, enc_bcond(plan->step > 0 ? 11 : 12, lbl_l - b->count));
    if (br_all_done >= 0) patch_bcond(b, br_all_done, b->count);

    if (need_out_snap) {
        bool rt = false;
        int rr = nloop_eval_expr(b, st, plan->ret_node, true, true, &rt);
        int m = nloop_alloc_tmp(st);
        if (rr < 0 || m < 0) return false;
        emit(b, enc_mov_vec(m, st->active_reg));
        emit(b, enc_bsl_vec(m, rr, st->out_reg));
        emit(b, enc_str_q(m, 6, 0));
        nloop_free_tmp(st, m);
        if (rt) nloop_free_tmp(st, rr);
    } else {
        bool rt = false;
        int rr = nloop_eval_expr(b, st, plan->ret_node, true, true, &rt);
        if (rr < 0) return false;
        emit(b, enc_str_q(rr, 6, 0));
        if (rt) nloop_free_tmp(st, rr);
    }
    return true;
}

bool dsl_menudet_try_emit_loop_simd(me_dsl_compiled_program *p, const pj_loop_plan *plan) {
    if (!p || !plan || !dsl_menudet_simd_env_enabled("ME_DSL_JIT_NEON_FUSED") ||
        !dsl_menudet_simd_env_enabled("ME_DSL_JIT_LOOP_FUSED")) return false;
    if (plan->dtype != ME_FLOAT32 && plan->dtype != ME_FLOAT64) return false;

    neon_loop_state st = {0};
    st.plan = plan;
    st.is_f64 = (plan->dtype == ME_FLOAT64) ? 1 : 0;
    st.sz = st.is_f64 ? 3 : 2;
    st.iter_gp = 14;
    st.active_reg = -1;
    st.out_reg = -1;
    st.tmp_pool_mask = (1U << NEON_MAX_VREGS) - 1U;
    for (int i = 0; i < ME_PJ_LOOP_MAX_INPUTS; i++) { st.in_reg[i] = -1; st.in_masked_reg[i] = -1; }
    for (int i = 0; i < ME_PJ_LOOP_MAX_LOCALS; i++) st.loc_reg[i] = -1;

    int next_v = 0;
    for (int a = 0; a < plan->n_inputs; a++) {
        if (next_v >= NEON_MAX_VREGS) return false;
        st.in_reg[a] = NEON_VREG_POOL[next_v++];
        if (plan->vectorizable && (plan->input_used_in_body & (1U << a))) {
            /* Reuse input register directly (reloaded every vector/scalar iteration). */
            st.in_masked_reg[a] = st.in_reg[a];
        }
    }
    for (int j = 0; j < plan->n_locals; j++) {
        if (next_v >= NEON_MAX_VREGS) return false;
        st.loc_reg[j] = NEON_VREG_POOL[next_v++];
    }
    bool ret_is_safe_local = (plan->nodes[plan->ret_node].kind == PJ_LOOP_NODE_LOCAL) &&
                             !(plan->local_written_in_body & (1U << plan->nodes[plan->ret_node].idx));
    bool need_out_snap = plan->vectorizable && plan->has_break && (plan->local_written_in_body != 0) &&
                         !ret_is_safe_local;
    if (plan->vectorizable && plan->has_break) {
        if (next_v >= NEON_MAX_VREGS) return false;
        st.active_reg = NEON_VREG_POOL[next_v++];
    }
    if (need_out_snap) {
        if (next_v >= NEON_MAX_VREGS) return false;
        st.out_reg = NEON_VREG_POOL[next_v++];
    }
    /* Reserve at least 6 temp regs for expressions + ordered NaN-safe compare. */
    int max_lit = (NEON_MAX_VREGS - next_v >= 9) ? 3 : (NEON_MAX_VREGS - next_v >= 7) ? 1 : 0;
    for (int i = 0; i < plan->n_nodes && st.n_lit_hoist < max_lit; i++) {
        if (plan->nodes[i].kind != PJ_LOOP_NODE_LITERAL) continue;
        uint64_t bits = plan->nodes[i].lit_bits;
        bool seen = false;
        for (int k = 0; k < st.n_lit_hoist; k++) if (st.lit_vals[k] == bits) seen = true;
        if (!seen) {
            st.lit_vals[st.n_lit_hoist] = bits;
            st.lit_regs[st.n_lit_hoist] = NEON_VREG_POOL[next_v++];
            st.n_lit_hoist++;
        }
    }
    if (NEON_MAX_VREGS - next_v < 5) return false;
    st.tmp_pool_mask = ((1U << NEON_MAX_VREGS) - 1U) & ~((1U << next_v) - 1U);

    int lanes = st.is_f64 ? 2 : 4;
    int elem_bytes = st.is_f64 ? 8 : 4;

    a64_buf b = {0};
    emit(&b, enc_cmp_x_imm(2, 0));
    int br_neg = b.count; emit(&b, enc_bcond(11, 0));
    int br_zero = b.count; emit(&b, enc_bcond(0, 0));
    emit(&b, enc_ldr_x(3, 0, p->n_inputs));
    int br_masked = b.count; emit(&b, enc_cbnz_x(3, 0));

    for (int a = 0; a < plan->n_inputs; a++) {
        if (!plan->input_uniform[a]) emit(&b, enc_ldr_x(NEON_IN_GPREGS[a], 0, plan->input_vars[a]));
    }
    emit(&b, enc_mov_x(6, 1));
    emit(&b, enc_mov_x(4, 2));
    for (int k = 0; k < st.n_lit_hoist; k++) {
        neon_loop_emit_lit(&b, st.lit_regs[k], st.lit_vals[k], st.is_f64, plan->vectorizable);
    }

    if (plan->vectorizable) {
        emit(&b, enc_cmp_x_imm(4, lanes));
        int br_skip_v = b.count; emit(&b, enc_bcond(11, 0));
        int lbl_v = b.count;
        if (!nloop_emit_vec_chunk(&b, &st, need_out_snap)) return false;
        for (int a = 0; a < plan->n_inputs; a++) {
            if (!plan->input_uniform[a]) emit(&b, enc_add_x_imm(NEON_IN_GPREGS[a], NEON_IN_GPREGS[a], lanes * elem_bytes));
        }
        emit(&b, enc_add_x_imm(6, 6, 16));
        emit(&b, enc_subs_x_imm(4, 4, lanes));
        emit(&b, enc_cmp_x_imm(4, lanes));
        emit(&b, enc_bcond(10, lbl_v - b.count));
        patch_bcond(&b, br_skip_v, b.count);
    }

    emit(&b, enc_cmp_x_imm(4, 0));
    int br_skip_sc = b.count; emit(&b, enc_bcond(13, 0));
    int lbl_sc = b.count;
    if (!nloop_emit_scalar_lane(&b, &st, 0, false)) return false;
    for (int a = 0; a < plan->n_inputs; a++) {
        if (!plan->input_uniform[a]) emit(&b, enc_add_x_imm(NEON_IN_GPREGS[a], NEON_IN_GPREGS[a], elem_bytes));
    }
    emit(&b, enc_add_x_imm(6, 6, elem_bytes));
    emit(&b, enc_subs_x_imm(4, 4, 1));
    emit(&b, enc_bcond(1, lbl_sc - b.count));

    int lbl_done = b.count;
    patch_bcond(&b, br_zero, lbl_done);
    patch_bcond(&b, br_skip_sc, lbl_done);
    emit(&b, enc_movz_w(0, 0, 0));
    emit(&b, 0xD65F03C0U);

    patch_bcond(&b, br_neg, b.count);
    emit(&b, 0x12800000U); /* mov w0, #-1 */
    emit(&b, 0xD65F03C0U);

    patch_bcond(&b, br_masked, b.count);
    for (int a = 0; a < plan->n_inputs; a++) {
        if (!plan->input_uniform[a]) emit(&b, enc_ldr_x(NEON_IN_GPREGS[a], 0, plan->input_vars[a]));
    }
    emit(&b, enc_mov_x(6, 1));
    emit(&b, enc_movz_w(4, 0, 0));
    for (int k = 0; k < st.n_lit_hoist; k++) {
        neon_loop_emit_lit(&b, st.lit_regs[k], st.lit_vals[k], st.is_f64, false);
    }
    int lbl_ml = b.count;
    emit(&b, enc_ldrb_reg(5, 3, 4));
    int br_mskip = b.count; emit(&b, enc_cbz_w(5, 0));
    if (!nloop_emit_scalar_lane(&b, &st, 4, true)) return false;
    patch_bcond(&b, br_mskip, b.count);
    emit(&b, enc_add_x_imm(4, 4, 1));
    emit(&b, enc_cmp_x_reg(4, 2));
    emit(&b, enc_bcond(11, lbl_ml - b.count));
    emit(&b, enc_movz_w(0, 0, 0));
    emit(&b, 0xD65F03C0U);

    if (b.overflow) return false;
    size_t code_bytes = (size_t)b.count * sizeof(uint32_t), alloc_size = 0;
    void *mem = alloc_exec_mem(b.insns, code_bytes, &alloc_size);
    if (!mem) return false;

    p->jit_simd_mem = mem;
    p->jit_simd_mem_size = alloc_size;
    p->jit_simd_fn = (me_dsl_jit_kernel_fn)mem;
    p->jit_kernel_fn = p->jit_simd_fn;
    dsl_tracef("menudet jit neon loop fused: dtype=%s vec=%d locals=%d nodes=%d bytes=%zu",
               st.is_f64 ? "double" : "float", plan->vectorizable ? 1 : 0,
               plan->n_locals, plan->n_nodes, code_bytes);
    return true;
}

bool dsl_menudet_emit_subdag_simd(const me_dsl_compiled_program *p,
                                  const pj_arith_dag *dag,
                                  int n_stage_inputs,
                                  me_dsl_jit_kernel_fn *out_fn,
                                  void **out_mem,
                                  size_t *out_mem_size) {
    if (!p || !dag || !out_fn || !out_mem || !out_mem_size) return false;
    me_dsl_compiled_program tmp = *p;
    tmp.n_inputs = n_stage_inputs;
    tmp.jit_simd_mem = NULL;
    tmp.jit_simd_mem_size = 0;
    tmp.jit_simd_fn = NULL;
    tmp.jit_kernel_fn = NULL;
    tmp.jit_fused_plan = NULL;
    tmp.output_is_scalar = false;
    if (!dsl_menudet_try_emit_simd(&tmp, dag)) return false;
    *out_fn = tmp.jit_simd_fn;
    *out_mem = tmp.jit_simd_mem;
    *out_mem_size = tmp.jit_simd_mem_size;
    return true;
}

void dsl_menudet_free_exec_mem(void *mem, size_t size) {
    if (mem && size > 0) munmap(mem, size);
}

void dsl_menudet_simd_free(me_dsl_compiled_program *p) {
    if (!p) return;
    dsl_menudet_fused_plan_free(p);
    if (p->jit_simd_mem && p->jit_simd_mem_size > 0) {
        munmap(p->jit_simd_mem, p->jit_simd_mem_size);
    }
    p->jit_simd_mem = NULL;
    p->jit_simd_mem_size = 0;
    p->jit_simd_fn = NULL;
}

#elif !((defined(__x86_64__) || defined(_M_X64)) && !defined(__EMSCRIPTEN__))

bool dsl_menudet_try_emit_simd(me_dsl_compiled_program *p, const pj_arith_dag *dag) {
    (void)p;
    (void)dag;
    return false;
}

bool dsl_menudet_try_emit_loop_simd(me_dsl_compiled_program *p, const pj_loop_plan *plan) {
    (void)p;
    (void)plan;
    return false;
}

bool dsl_menudet_emit_subdag_simd(const me_dsl_compiled_program *p,
                                  const pj_arith_dag *dag,
                                  int n_stage_inputs,
                                  me_dsl_jit_kernel_fn *out_fn,
                                  void **out_mem,
                                  size_t *out_mem_size) {
    (void)p; (void)dag; (void)n_stage_inputs;
    (void)out_fn; (void)out_mem; (void)out_mem_size;
    return false;
}

void dsl_menudet_free_exec_mem(void *mem, size_t size) {
    (void)mem; (void)size;
}

void dsl_menudet_simd_free(me_dsl_compiled_program *p) {
    dsl_menudet_fused_plan_free(p);
}

#endif
