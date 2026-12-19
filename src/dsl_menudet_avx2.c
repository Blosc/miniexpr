/*********************************************************************
  Blosc - Blocked Shuffling and Compression Library

  Copyright (c) 2025-2026  Blosc Development Team <blosc@blosc.org>
  https://blosc.org
  License: BSD 3-Clause (see LICENSE.txt)

  See LICENSE.txt for details about copyright and rights to use.
**********************************************************************/

#include "dsl_menudet_simd.h"

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__EMSCRIPTEN__)

#if defined(_WIN32) || defined(_WIN64)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <intrin.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#if defined(__GNUC__) || defined(__clang__)
#include <cpuid.h>
#endif
#endif

#define AVX2_MAX_BYTES 16384
#define AVX2_MAX_ARRAY_INPUTS 8
#define AVX2_MAX_YMM 16

/* GP regs: rax(0), rcx(1), rdx(2), rbx(3), rsp(4), rbp(5), rsi(6), rdi(7), r8..r15(8..15) */
/* Fixed: rdi=inputs, rsi=output, rdx=count/rem, rbp=mask, rax=scratch, r11=idx/scratch, rcx=uni_ready */
static const uint8_t AVX2_IN_GPREGS[AVX2_MAX_ARRAY_INPUTS] = {
    8, 9, 10, 3, 12, 13, 14, 15 /* r8, r9, r10, rbx, r12, r13, r14, r15 */
};

static bool cpu_has_avx2(void) {
    static int cached = -1;
    if (cached >= 0) return cached != 0;
#if defined(_MSC_VER)
    int info[4] = {0};
    __cpuid(info, 0);
    if (info[0] < 7) { cached = 0; return false; }
    __cpuid(info, 1);
    if (((info[2] >> 27) & 3) != 3) { cached = 0; return false; } /* OSXSAVE + AVX */
    unsigned long long xcr0 = _xgetbv(0);
    if ((xcr0 & 0x6ULL) != 0x6ULL) { cached = 0; return false; }
    __cpuidex(info, 7, 0);
    cached = ((info[1] >> 5) & 1) ? 1 : 0; /* AVX2 */
    return cached != 0;
#elif defined(__GNUC__) || defined(__clang__)
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) { cached = 0; return false; }
    if (((ecx >> 27) & 3U) != 3U) { cached = 0; return false; } /* OSXSAVE + AVX */
    unsigned int lo = 0, hi = 0;
    __asm__ __volatile__("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    if ((lo & 0x6U) != 0x6U) { cached = 0; return false; }
    if (!__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) { cached = 0; return false; }
    cached = ((ebx >> 5) & 1U) ? 1 : 0; /* AVX2 */
    return cached != 0;
#else
    cached = 0;
    return false;
#endif
}

typedef struct {
    uint8_t buf[AVX2_MAX_BYTES];
    int len;
    bool overflow;
} x64_buf;

static inline void e8(x64_buf *b, uint8_t v) {
    if (b->len >= AVX2_MAX_BYTES) { b->overflow = true; return; }
    b->buf[b->len++] = v;
}
static inline void e32(x64_buf *b, uint32_t v) {
    e8(b, (uint8_t)(v & 0xFFU));
    e8(b, (uint8_t)((v >> 8) & 0xFFU));
    e8(b, (uint8_t)((v >> 16) & 0xFFU));
    e8(b, (uint8_t)((v >> 24) & 0xFFU));
}
static inline void e64(x64_buf *b, uint64_t v) {
    e32(b, (uint32_t)(v & 0xFFFFFFFFU));
    e32(b, (uint32_t)(v >> 32));
}
static inline void patch_rel32(x64_buf *b, int patch_pos, int target_pos) {
    if (patch_pos < 0 || patch_pos + 4 > b->len || b->overflow) return;
    int32_t rel = (int32_t)(target_pos - (patch_pos + 4));
    memcpy(b->buf + patch_pos, &rel, 4);
}

static inline void emit_rex(x64_buf *b, int W, int R, int X, int B) {
    uint8_t rex = (uint8_t)(0x40U | (W ? 8U : 0U) | ((R >> 3) << 2) |
                            ((X >> 3) << 1) | (B >> 3));
    if (rex != 0x40U) e8(b, rex);
}

static inline void emit_vex3(x64_buf *b, int mm, int W, int L, int pp,
                             int vvvv, int reg, int idx, int rm) {
    uint8_t b1 = (uint8_t)((((reg >> 3) ^ 1) << 7) |
                           (((idx >> 3) ^ 1) << 6) |
                           (((rm >> 3) ^ 1) << 5) |
                           (mm & 0x1F));
    uint8_t b2 = (uint8_t)(((W & 1) << 7) |
                           (((vvvv & 0xF) ^ 0xF) << 3) |
                           ((L & 1) << 2) |
                           (pp & 3));
    e8(b, 0xC4);
    e8(b, b1);
    e8(b, b2);
}

static inline void emit_modrm_rr(x64_buf *b, int reg, int rm) {
    e8(b, (uint8_t)(0xC0U | ((reg & 7) << 3) | (rm & 7)));
}

static void emit_modrm_disp(x64_buf *b, int reg, int base, int32_t disp) {
    int r = (reg & 7) << 3;
    int b3 = base & 7;
    if (disp == 0 && b3 != 5) {
        e8(b, (uint8_t)(r | b3));
        if (b3 == 4) e8(b, 0x24);
    } else if (disp >= -128 && disp <= 127) {
        e8(b, (uint8_t)(0x40U | r | b3));
        if (b3 == 4) e8(b, 0x24);
        e8(b, (uint8_t)(int8_t)disp);
    } else {
        e8(b, (uint8_t)(0x80U | r | b3));
        if (b3 == 4) e8(b, 0x24);
        e32(b, (uint32_t)disp);
    }
}

static void emit_modrm_sib(x64_buf *b, int reg, int base, int idx, int scale_bits) {
    int r = (reg & 7) << 3;
    int b3 = base & 7;
    uint8_t sib = (uint8_t)((scale_bits << 6) | ((idx & 7) << 3) | b3);
    if (b3 == 5) {
        e8(b, (uint8_t)(0x44U | r));
        e8(b, sib);
        e8(b, 0x00);
    } else {
        e8(b, (uint8_t)(0x04U | r));
        e8(b, sib);
    }
}

/* GP helpers */
static void g_push(x64_buf *b, int r) {
    if (r >= 8) e8(b, 0x41);
    e8(b, (uint8_t)(0x50 + (r & 7)));
}
static void g_pop(x64_buf *b, int r) {
    if (r >= 8) e8(b, 0x41);
    e8(b, (uint8_t)(0x58 + (r & 7)));
}
static void g_mov_rr(x64_buf *b, int dst, int src) {
    emit_rex(b, 1, src, 0, dst);
    e8(b, 0x89);
    emit_modrm_rr(b, src, dst);
}
static void g_mov_r64_imm(x64_buf *b, int dst, uint64_t val) {
    if (val == 0) {
        emit_rex(b, 0, dst, 0, dst);
        e8(b, 0x31);
        emit_modrm_rr(b, dst, dst);
    } else if (val <= 0xFFFFFFFFULL) {
        emit_rex(b, 0, 0, 0, dst);
        e8(b, (uint8_t)(0xB8 + (dst & 7)));
        e32(b, (uint32_t)val);
    } else {
        emit_rex(b, 1, 0, 0, dst);
        e8(b, (uint8_t)(0xB8 + (dst & 7)));
        e64(b, val);
    }
}
static void g_mov_r32_imm(x64_buf *b, int dst, uint32_t val) {
    if (val == 0) {
        emit_rex(b, 0, dst, 0, dst);
        e8(b, 0x31);
        emit_modrm_rr(b, dst, dst);
    } else {
        emit_rex(b, 0, 0, 0, dst);
        e8(b, (uint8_t)(0xB8 + (dst & 7)));
        e32(b, val);
    }
}
static void g_load_r64_disp(x64_buf *b, int dst, int base, int32_t disp) {
    emit_rex(b, 1, dst, 0, base);
    e8(b, 0x8B);
    emit_modrm_disp(b, dst, base, disp);
}
static void g_load_u8_sib(x64_buf *b, int dst, int base, int idx) {
    emit_rex(b, 0, dst, idx, base);
    e8(b, 0x0F);
    e8(b, 0xB6);
    emit_modrm_sib(b, dst, base, idx, 0);
}
static void g_store_u8_disp(x64_buf *b, int base, int32_t disp, int src) {
    if (src >= 4) emit_rex(b, 0, src, 0, base);
    else if (base >= 8) emit_rex(b, 0, 0, 0, base);
    e8(b, 0x88);
    emit_modrm_disp(b, src, base, disp);
}
static void g_store_u8_sib(x64_buf *b, int base, int idx, int src) {
    if (src >= 4 || idx >= 8 || base >= 8) emit_rex(b, 0, src, idx, base);
    e8(b, 0x88);
    emit_modrm_sib(b, src, base, idx, 0);
}
static void g_add_r64_imm(x64_buf *b, int dst, int32_t imm) {
    emit_rex(b, 1, 0, 0, dst);
    if (imm >= -128 && imm <= 127) {
        e8(b, 0x83);
        emit_modrm_rr(b, 0, dst);
        e8(b, (uint8_t)(int8_t)imm);
    } else {
        e8(b, 0x81);
        emit_modrm_rr(b, 0, dst);
        e32(b, (uint32_t)imm);
    }
}
static void g_sub_r64_imm(x64_buf *b, int dst, int32_t imm) {
    emit_rex(b, 1, 0, 0, dst);
    if (imm >= -128 && imm <= 127) {
        e8(b, 0x83);
        emit_modrm_rr(b, 5, dst);
        e8(b, (uint8_t)(int8_t)imm);
    } else {
        e8(b, 0x81);
        emit_modrm_rr(b, 5, dst);
        e32(b, (uint32_t)imm);
    }
}
static void g_cmp_r64_imm(x64_buf *b, int r, int32_t imm) {
    emit_rex(b, 1, 0, 0, r);
    if (imm >= -128 && imm <= 127) {
        e8(b, 0x83);
        emit_modrm_rr(b, 7, r);
        e8(b, (uint8_t)(int8_t)imm);
    } else {
        e8(b, 0x81);
        emit_modrm_rr(b, 7, r);
        e32(b, (uint32_t)imm);
    }
}
static void g_cmp_r64_rr(x64_buf *b, int r1, int r2) {
    emit_rex(b, 1, r2, 0, r1);
    e8(b, 0x39);
    emit_modrm_rr(b, r2, r1);
}
static void g_test_rr(x64_buf *b, int W, int r1, int r2) {
    emit_rex(b, W, r2, 0, r1);
    e8(b, 0x85);
    emit_modrm_rr(b, r2, r1);
}
static int g_jcc_rel32(x64_buf *b, uint8_t cc) {
    e8(b, 0x0F);
    e8(b, (uint8_t)(0x80U + cc));
    int pos = b->len;
    e32(b, 0);
    return pos;
}
static int g_jmp_rel32(x64_buf *b) {
    e8(b, 0xE9);
    int pos = b->len;
    e32(b, 0);
    return pos;
}

/* Vector helpers */
static void v_load_ymm_disp(x64_buf *b, int dst, int base, int32_t disp) {
    emit_vex3(b, 1, 0, 1, 2, 0, dst, 0, base); /* vmovdqu ymm, [base+disp] */
    e8(b, 0x6F);
    emit_modrm_disp(b, dst, base, disp);
}
static void v_store_ymm_disp(x64_buf *b, int base, int32_t disp, int src) {
    emit_vex3(b, 1, 0, 1, 2, 0, src, 0, base); /* vmovdqu [base+disp], ymm */
    e8(b, 0x7F);
    emit_modrm_disp(b, src, base, disp);
}
static void v_load_elem(x64_buf *b, int dst, int base, int sz, bool indexed, int idx) {
    if (sz == 0) {
        /* movzx eax, byte [base...] ; vmovd xmm, eax */
        emit_rex(b, 0, 0, indexed ? idx : 0, base);
        e8(b, 0x0F); e8(b, 0xB6);
        if (indexed) emit_modrm_sib(b, 0, base, idx, 0);
        else emit_modrm_disp(b, 0, base, 0);
        emit_vex3(b, 1, 0, 0, 1, 0, dst, 0, 0);
        e8(b, 0x6E); emit_modrm_rr(b, dst, 0);
    } else if (sz == 1) {
        emit_rex(b, 0, 0, indexed ? idx : 0, base);
        e8(b, 0x0F); e8(b, 0xB7);
        if (indexed) emit_modrm_sib(b, 0, base, idx, 1);
        else emit_modrm_disp(b, 0, base, 0);
        emit_vex3(b, 1, 0, 0, 1, 0, dst, 0, 0);
        e8(b, 0x6E); emit_modrm_rr(b, dst, 0);
    } else if (sz == 2) {
        emit_vex3(b, 1, 0, 0, 2, 0, dst, indexed ? idx : 0, base); /* vmovss */
        e8(b, 0x10);
        if (indexed) emit_modrm_sib(b, dst, base, idx, 2);
        else emit_modrm_disp(b, dst, base, 0);
    } else {
        emit_vex3(b, 1, 0, 0, 3, 0, dst, indexed ? idx : 0, base); /* vmovsd */
        e8(b, 0x10);
        if (indexed) emit_modrm_sib(b, dst, base, idx, 3);
        else emit_modrm_disp(b, dst, base, 0);
    }
}
static void v_store_elem(x64_buf *b, int src, int base, int sz, bool indexed, int idx) {
    if (sz == 0) {
        emit_vex3(b, 1, 0, 0, 1, 0, src, 0, 0); /* vmovd eax, xmm */
        e8(b, 0x7E); emit_modrm_rr(b, src, 0);
        emit_rex(b, 0, 0, indexed ? idx : 0, base);
        e8(b, 0x88);
        if (indexed) emit_modrm_sib(b, 0, base, idx, 0);
        else emit_modrm_disp(b, 0, base, 0);
    } else if (sz == 1) {
        emit_vex3(b, 1, 0, 0, 1, 0, src, 0, 0); /* vmovd eax, xmm */
        e8(b, 0x7E); emit_modrm_rr(b, src, 0);
        e8(b, 0x66);
        emit_rex(b, 0, 0, indexed ? idx : 0, base);
        e8(b, 0x89);
        if (indexed) emit_modrm_sib(b, 0, base, idx, 1);
        else emit_modrm_disp(b, 0, base, 0);
    } else if (sz == 2) {
        emit_vex3(b, 1, 0, 0, 2, 0, src, indexed ? idx : 0, base); /* vmovss */
        e8(b, 0x11);
        if (indexed) emit_modrm_sib(b, src, base, idx, 2);
        else emit_modrm_disp(b, src, base, 0);
    } else {
        emit_vex3(b, 1, 0, 0, 3, 0, src, indexed ? idx : 0, base); /* vmovsd */
        e8(b, 0x11);
        if (indexed) emit_modrm_sib(b, src, base, idx, 3);
        else emit_modrm_disp(b, src, base, 0);
    }
}
static void v_broadcast(x64_buf *b, int dst, int src, bool is_float, int sz) {
    if (is_float) {
        emit_vex3(b, 2, 0, 1, 1, 0, dst, 0, src);
        e8(b, sz == 3 ? 0x19 : 0x18); /* vbroadcastsd / vbroadcastss */
        emit_modrm_rr(b, dst, src);
    } else {
        uint8_t op = (sz == 0) ? 0x78 : (sz == 1) ? 0x79 : (sz == 2) ? 0x58 : 0x59;
        emit_vex3(b, 2, 0, 1, 1, 0, dst, 0, src); /* vpbroadcastb/w/d/q */
        e8(b, op);
        emit_modrm_rr(b, dst, src);
    }
}
static void v_fp_bin(x64_buf *b, int op, int dst, int vn, int vm, int sz, bool vec) {
    uint8_t opc = (op == 0) ? 0x58 : (op == 1) ? 0x5C : (op == 2) ? 0x59 : 0x5E;
    int pp = vec ? (sz == 3 ? 1 : 0) : (sz == 3 ? 3 : 2);
    emit_vex3(b, 1, 0, vec ? 1 : 0, pp, vn, dst, 0, vm);
    e8(b, opc);
    emit_modrm_rr(b, dst, vm);
}
static void v_fp_neg(x64_buf *b, int dst, int vn, int sign_reg, int sz) {
    emit_vex3(b, 1, 0, 1, sz == 3 ? 1 : 0, vn, dst, 0, sign_reg); /* vxorps/vxorpd */
    e8(b, 0x57);
    emit_modrm_rr(b, dst, sign_reg);
}
static void v_fp_abs(x64_buf *b, int dst, int vn, int abs_reg, int sz) {
    emit_vex3(b, 1, 0, 1, sz == 3 ? 1 : 0, vn, dst, 0, abs_reg); /* vandps/vandpd */
    e8(b, 0x54);
    emit_modrm_rr(b, dst, abs_reg);
}
static void v_fp_sqrt(x64_buf *b, int dst, int vn, int sz, bool vec) {
    int pp = vec ? (sz == 3 ? 1 : 0) : (sz == 3 ? 3 : 2);
    emit_vex3(b, 1, 0, vec ? 1 : 0, pp, vec ? 0 : vn, dst, 0, vn);
    e8(b, 0x51);
    emit_modrm_rr(b, dst, vn);
}
static void v_int_bin(x64_buf *b, int op, int dst, int vn, int vm, int sz) {
    if (op == 0) {
        uint8_t opc = (sz == 0) ? 0xFC : (sz == 1) ? 0xFD : (sz == 2) ? 0xFE : 0xD4;
        emit_vex3(b, 1, 0, 1, 1, vn, dst, 0, vm); /* vpadd* */
        e8(b, opc);
        emit_modrm_rr(b, dst, vm);
    } else if (op == 1) {
        uint8_t opc = (sz == 0) ? 0xF8 : (sz == 1) ? 0xF9 : (sz == 2) ? 0xFA : 0xFB;
        emit_vex3(b, 1, 0, 1, 1, vn, dst, 0, vm); /* vpsub* */
        e8(b, opc);
        emit_modrm_rr(b, dst, vm);
    } else if (op == 2 && sz == 1) {
        emit_vex3(b, 1, 0, 1, 1, vn, dst, 0, vm); /* vpmullw */
        e8(b, 0xD5);
        emit_modrm_rr(b, dst, vm);
    } else if (op == 2 && sz == 2) {
        emit_vex3(b, 2, 0, 1, 1, vn, dst, 0, vm); /* vpmulld */
        e8(b, 0x40);
        emit_modrm_rr(b, dst, vm);
    } else if (op == 4) {
        emit_vex3(b, 1, 0, 1, 1, vn, dst, 0, vm); /* vpand */
        e8(b, 0xDB);
        emit_modrm_rr(b, dst, vm);
    } else if (op == 5) {
        emit_vex3(b, 1, 0, 1, 1, vn, dst, 0, vm); /* vpor */
        e8(b, 0xEB);
        emit_modrm_rr(b, dst, vm);
    } else if (op == 6) {
        emit_vex3(b, 1, 0, 1, 1, vn, dst, 0, vm); /* vpxor */
        e8(b, 0xEF);
        emit_modrm_rr(b, dst, vm);
    }
}
static void v_int_shift_imm(x64_buf *b, int op, int dst, int vn, int sz, uint8_t shift, bool is_unsigned) {
    uint8_t opc = (sz == 1) ? 0x71 : (sz == 2) ? 0x72 : 0x73;
    int ext = (op == 7) ? 6 : (is_unsigned ? 2 : 4); /* sll / srl / sra */
    emit_vex3(b, 1, 0, 1, 1, dst, ext, 0, vn);
    e8(b, opc);
    emit_modrm_rr(b, ext, vn);
    e8(b, shift);
}
static void v_pxor(x64_buf *b, int dst, int vn, int vm) {
    emit_vex3(b, 1, 0, 1, 1, vn, dst, 0, vm);
    e8(b, 0xEF);
    emit_modrm_rr(b, dst, vm);
}
static void v_pcmpeq_allones(x64_buf *b, int dst) {
    emit_vex3(b, 1, 0, 1, 1, dst, dst, 0, dst); /* vpcmpeqd dst, dst, dst */
    e8(b, 0x76);
    emit_modrm_rr(b, dst, dst);
}
static void v_blendv(x64_buf *b, int dst, int t_reg, int f_reg, int cond_reg, bool is_float, int sz) {
    uint8_t opc = is_float ? (sz == 3 ? 0x4B : 0x4A) : 0x4C; /* vblendvpd / vblendvps / vpblendvb */
    /* Intel encoding: dst = (cond_msb) ? rm : vvvv -> vvvv=f_reg, rm=t_reg */
    emit_vex3(b, 3, 0, 1, 1, f_reg, dst, 0, t_reg);
    e8(b, opc);
    emit_modrm_rr(b, dst, t_reg);
    e8(b, (uint8_t)((cond_reg & 0xF) << 4));
}
static void v_int_cmp_raw(x64_buf *b, int kind, int dst, int va, int vb, int sz,
                          bool is_unsigned, int allones_reg, int bias_reg, int tmp_reg) {
    me_cmp_kind ck = (me_cmp_kind)kind;
    bool need_gt = (ck != ME_CMP_EQ && ck != ME_CMP_NE);
    int lhs = (ck == ME_CMP_LT || ck == ME_CMP_GE) ? vb : va;
    int rhs = (ck == ME_CMP_LT || ck == ME_CMP_GE) ? va : vb;
    bool invert = (ck == ME_CMP_NE || ck == ME_CMP_LE || ck == ME_CMP_GE);
    if (!need_gt) {
        if (sz == 3) {
            emit_vex3(b, 2, 0, 1, 1, lhs, dst, 0, rhs); /* vpcmpeqq */
            e8(b, 0x29);
        } else {
            uint8_t opc = (sz == 0) ? 0x74 : (sz == 1) ? 0x75 : 0x76;
            emit_vex3(b, 1, 0, 1, 1, lhs, dst, 0, rhs);
            e8(b, opc);
        }
        emit_modrm_rr(b, dst, rhs);
    } else {
        int l = lhs, r = rhs;
        if (is_unsigned) {
            v_pxor(b, dst, lhs, bias_reg);
            v_pxor(b, tmp_reg, rhs, bias_reg);
            l = dst; r = tmp_reg;
        }
        if (sz == 3) {
            emit_vex3(b, 2, 0, 1, 1, l, dst, 0, r); /* vpcmpgtq */
            e8(b, 0x37);
        } else {
            uint8_t opc = (sz == 0) ? 0x64 : (sz == 1) ? 0x65 : 0x66;
            emit_vex3(b, 1, 0, 1, 1, l, dst, 0, r);
            e8(b, opc);
        }
        emit_modrm_rr(b, dst, r);
    }
    if (invert) v_pxor(b, dst, dst, allones_reg);
}
static bool emit_uniform_int_to_fp(x64_buf *b, int dst, int gp_ptr, me_dtype src, int is_f64);

static bool v_emit_array_convert(x64_buf *b, int dst, int ptr, int32_t disp,
                                 me_dtype src, me_dtype dst_dt, bool scalar_lane) {
    bool dst_f = (dst_dt == ME_FLOAT32 || dst_dt == ME_FLOAT64);
    int dst_sz = (dst_dt == ME_FLOAT64 || dst_dt == ME_INT64 || dst_dt == ME_UINT64) ? 3 :
                 (dst_dt == ME_INT16 || dst_dt == ME_UINT16) ? 1 : 2;
    if (scalar_lane) {
        if (src == ME_FLOAT32 && dst_dt == ME_FLOAT64) {
            emit_vex3(b, 1, 0, 0, 2, dst, dst, 0, ptr); /* vcvtss2sd dst, dst, [ptr] */
            e8(b, 0x5A); emit_modrm_disp(b, dst, ptr, disp);
            return true;
        }
        if (dst_f) {
            if (disp != 0) {
                g_mov_rr(b, 11, ptr);
                g_add_r64_imm(b, 11, disp);
                return emit_uniform_int_to_fp(b, dst, 11, src, dst_sz == 3 ? 1 : 0);
            }
            return emit_uniform_int_to_fp(b, dst, ptr, src, dst_sz == 3 ? 1 : 0);
        }
        /* Integer widening scalar: load narrow element into eax and move to xmm */
        switch (src) {
            case ME_INT8:   emit_rex(b, 0, 0, 0, ptr); e8(b, 0x0F); e8(b, 0xBE); emit_modrm_disp(b, 0, ptr, disp); break;
            case ME_UINT8:  emit_rex(b, 0, 0, 0, ptr); e8(b, 0x0F); e8(b, 0xB6); emit_modrm_disp(b, 0, ptr, disp); break;
            case ME_INT16:  emit_rex(b, 0, 0, 0, ptr); e8(b, 0x0F); e8(b, 0xBF); emit_modrm_disp(b, 0, ptr, disp); break;
            case ME_UINT16: emit_rex(b, 0, 0, 0, ptr); e8(b, 0x0F); e8(b, 0xB7); emit_modrm_disp(b, 0, ptr, disp); break;
            case ME_INT32:  emit_rex(b, 1, 0, 0, ptr); e8(b, 0x63); emit_modrm_disp(b, 0, ptr, disp); break; /* movsxd */
            case ME_UINT32: emit_rex(b, 0, 0, 0, ptr); e8(b, 0x8B); emit_modrm_disp(b, 0, ptr, disp); break;
            default: return false;
        }
        emit_vex3(b, 1, dst_sz == 3 ? 1 : 0, 0, 1, 0, dst, 0, 0);
        e8(b, 0x6E); emit_modrm_rr(b, dst, 0);
        return true;
    }
    if (src == ME_FLOAT32 && dst_dt == ME_FLOAT64) {
        emit_vex3(b, 1, 0, 1, 0, 0, dst, 0, ptr); /* vcvtps2pd ymm, [ptr+disp] */
        e8(b, 0x5A); emit_modrm_disp(b, dst, ptr, disp);
        return true;
    }
    if (src == ME_INT32 && dst_dt == ME_FLOAT32) {
        emit_vex3(b, 1, 0, 1, 0, 0, dst, 0, ptr); /* vcvtdq2ps ymm, [ptr+disp] */
        e8(b, 0x5B); emit_modrm_disp(b, dst, ptr, disp);
        return true;
    }
    if (src == ME_INT32 && dst_dt == ME_FLOAT64) {
        emit_vex3(b, 1, 0, 1, 2, 0, dst, 0, ptr); /* vcvtdq2pd ymm, [ptr+disp] */
        e8(b, 0xE6); emit_modrm_disp(b, dst, ptr, disp);
        return true;
    }
    if (dst_dt == ME_FLOAT64) {
        uint8_t opc = 0;
        switch (src) {
            case ME_INT8:   opc = 0x21; break; /* vpmovsxbd xmm, [ptr] */
            case ME_UINT8:  opc = 0x31; break; /* vpmovzxbd xmm, [ptr] */
            case ME_INT16:  opc = 0x23; break; /* vpmovsxwd xmm, [ptr] */
            case ME_UINT16: opc = 0x33; break; /* vpmovzxwd xmm, [ptr] */
            default: return false;
        }
        emit_vex3(b, 2, 0, 0, 1, 0, dst, 0, ptr); /* L=0 (xmm) */
        e8(b, opc); emit_modrm_disp(b, dst, ptr, disp);
        emit_vex3(b, 1, 0, 1, 2, 0, dst, 0, dst); /* vcvtdq2pd ymm, xmm */
        e8(b, 0xE6); emit_modrm_rr(b, dst, dst);
        return true;
    }
    uint8_t opc = 0;
    switch (src) {
        case ME_INT8:   opc = (dst_sz == 1) ? 0x20 : (dst_sz == 2) ? 0x21 : 0x22; break;
        case ME_UINT8:  opc = (dst_sz == 1) ? 0x30 : (dst_sz == 2) ? 0x31 : 0x32; break;
        case ME_INT16:  opc = (dst_sz == 2) ? 0x23 : 0x24; break;
        case ME_UINT16: opc = (dst_sz == 2) ? 0x33 : 0x34; break;
        case ME_INT32:  opc = 0x25; break;
        case ME_UINT32: opc = 0x35; break;
        default: return false;
    }
    emit_vex3(b, 2, 0, 1, 1, 0, dst, 0, ptr); /* vpmovsx/vpmovzx ymm, [ptr+disp] */
    e8(b, opc); emit_modrm_disp(b, dst, ptr, disp);
    if (dst_dt == ME_FLOAT32) {
        emit_vex3(b, 1, 0, 1, 0, 0, dst, 0, dst); /* vcvtdq2ps ymm, ymm */
        e8(b, 0x5B); emit_modrm_rr(b, dst, dst);
    }
    return true;
}
static void v_load_lit_to_reg(x64_buf *b, int dst, uint64_t bits, bool is_float, int sz) {
    if (sz == 3) {
        g_mov_r64_imm(b, 0, bits);
        emit_vex3(b, 1, 1, 0, 1, 0, dst, 0, 0); /* vmovq xmm, rax */
        e8(b, 0x6E); emit_modrm_rr(b, dst, 0);
    } else {
        g_mov_r32_imm(b, 0, (uint32_t)bits);
        emit_vex3(b, 1, 0, 0, 1, 0, dst, 0, 0); /* vmovd xmm, eax */
        e8(b, 0x6E); emit_modrm_rr(b, dst, 0);
    }
    (void)is_float;
}

static bool emit_uniform_int_to_fp(x64_buf *b, int dst, int gp_ptr, me_dtype src, int is_f64) {
    int wide = 0;
    switch (src) {
        case ME_BOOL:
        case ME_UINT8:  emit_rex(b, 0, 0, 0, gp_ptr); e8(b, 0x0F); e8(b, 0xB6); emit_modrm_disp(b, 0, gp_ptr, 0); break;
        case ME_INT8:   emit_rex(b, 0, 0, 0, gp_ptr); e8(b, 0x0F); e8(b, 0xBE); emit_modrm_disp(b, 0, gp_ptr, 0); break;
        case ME_UINT16: emit_rex(b, 0, 0, 0, gp_ptr); e8(b, 0x0F); e8(b, 0xB7); emit_modrm_disp(b, 0, gp_ptr, 0); break;
        case ME_INT16:  emit_rex(b, 0, 0, 0, gp_ptr); e8(b, 0x0F); e8(b, 0xBF); emit_modrm_disp(b, 0, gp_ptr, 0); break;
        case ME_UINT32: emit_rex(b, 0, 0, 0, gp_ptr); e8(b, 0x8B); emit_modrm_disp(b, 0, gp_ptr, 0);
                        /* 32-bit mov zero-extends eax -> rax; convert with W=1. */ wide = 1; break;
        case ME_INT32:  emit_rex(b, 0, 0, 0, gp_ptr); e8(b, 0x8B); emit_modrm_disp(b, 0, gp_ptr, 0); break;
        case ME_INT64:  emit_rex(b, 1, 0, 0, gp_ptr); e8(b, 0x8B); emit_modrm_disp(b, 0, gp_ptr, 0); wide = 1; break;
        default: return false; /* u64 declined cleanly to TCC */
    }
    emit_vex3(b, 1, wide, 0, is_f64 ? 3 : 2, dst, dst, 0, 0); /* vcvtsi2sd/ss dst, dst, rax/eax */
    e8(b, 0x2A);
    emit_modrm_rr(b, dst, 0);
    return true;
}

/* Quiet-on-qNaN, signaling-on-sNaN AVX2 compare predicates */
static int cmp_kind_to_avx_pred(int kind) {
    switch ((me_cmp_kind)kind) {
        case ME_CMP_EQ: return 0x00; /* EQ_OQ */
        case ME_CMP_NE: return 0x04; /* NEQ_UQ */
        case ME_CMP_LT: return 0x11; /* LT_OQ */
        case ME_CMP_LE: return 0x12; /* LE_OQ */
        case ME_CMP_GT: return 0x1E; /* GT_OQ */
        case ME_CMP_GE: return 0x1D; /* GE_OQ */
        default: return -1;
    }
}

static void v_emit_cmp_store_vec(x64_buf *b, int kind, int vd, int va, int vb, int tmp,
                                 int out_ptr, int32_t out_disp, bool is_float, int sz,
                                 bool is_unsigned, int allones_reg, int bias_reg) {
    if (is_float) {
        int pred = cmp_kind_to_avx_pred(kind);
        emit_vex3(b, 1, 0, 1, sz == 3 ? 1 : 0, va, vd, 0, vb); /* vcmpps/pd */
        e8(b, 0xC2);
        emit_modrm_rr(b, vd, vb);
        e8(b, (uint8_t)pred);
    } else {
        v_int_cmp_raw(b, kind, vd, va, vb, sz, is_unsigned, allones_reg, bias_reg, tmp);
    }
    if (sz == 0) {
        /* 32 lanes -> 32 bytes: mask 0xFF/0x00 -> 0x01/0x00 using vpsrlw + vpand 0x01 */
        emit_vex3(b, 1, 0, 1, 1, tmp, 2, 0, allones_reg); /* vpsrlw tmp, allones, 15 -> 0x0001 */
        e8(b, 0x71); emit_modrm_rr(b, 2, allones_reg); e8(b, 15);
        /* vpackuswb tmp, tmp, tmp -> 0x01 per byte */
        emit_vex3(b, 1, 0, 1, 1, tmp, tmp, 0, tmp);
        e8(b, 0x67); emit_modrm_rr(b, tmp, tmp);
        v_int_bin(b, 4, vd, vd, tmp, 0);
        v_store_ymm_disp(b, out_ptr, out_disp, vd);
    } else if (sz == 1) {
        /* 16 lanes -> 16 bytes: vpsrlw vd, vd, 15 */
        emit_vex3(b, 1, 0, 1, 1, vd, 2, 0, vd);
        e8(b, 0x71); emit_modrm_rr(b, 2, vd); e8(b, 15);
        emit_vex3(b, 3, 0, 1, 1, 0, vd, 0, tmp);
        e8(b, 0x39); emit_modrm_rr(b, vd, tmp); e8(b, 1);
        emit_vex3(b, 1, 0, 0, 1, vd, vd, 0, tmp);
        e8(b, 0x63); emit_modrm_rr(b, vd, tmp);
        emit_vex3(b, 1, 0, 0, 2, 0, vd, 0, out_ptr); /* vmovdqu [out_ptr+out_disp], vd_x */
        e8(b, 0x7F); emit_modrm_disp(b, vd, out_ptr, out_disp);
    } else if (sz == 2) {
        /* vpsrld vd, vd, 31 */
        emit_vex3(b, 1, 0, 1, 1, vd, 2, 0, vd);
        e8(b, 0x72); emit_modrm_rr(b, 2, vd); e8(b, 31);
        emit_vex3(b, 3, 0, 1, 1, 0, vd, 0, tmp);
        e8(b, 0x39); emit_modrm_rr(b, vd, tmp); e8(b, 1);
        emit_vex3(b, 1, 0, 0, 1, vd, vd, 0, tmp);
        e8(b, 0x6B); emit_modrm_rr(b, vd, tmp);
        emit_vex3(b, 1, 0, 0, 1, vd, vd, 0, vd);
        e8(b, 0x63); emit_modrm_rr(b, vd, vd);
        emit_vex3(b, 1, 0, 0, 1, 0, vd, 0, out_ptr);
        e8(b, 0xD6); emit_modrm_disp(b, vd, out_ptr, out_disp);
    } else {
        /* FP64/I64: 4 lanes -> 4 bytes. vpsrlq vd, vd, 63 */
        emit_vex3(b, 1, 0, 1, 1, vd, 2, 0, vd);
        e8(b, 0x73); emit_modrm_rr(b, 2, vd); e8(b, 63);
        emit_vex3(b, 3, 0, 1, 1, 0, vd, 0, tmp);
        e8(b, 0x39); emit_modrm_rr(b, vd, tmp); e8(b, 1);
        emit_vex3(b, 1, 0, 0, 0, vd, vd, 0, tmp);
        e8(b, 0xC6); emit_modrm_rr(b, vd, tmp); e8(b, 0x88);
        emit_vex3(b, 1, 0, 0, 1, vd, vd, 0, vd);
        e8(b, 0x6B); emit_modrm_rr(b, vd, vd);
        emit_vex3(b, 1, 0, 0, 1, vd, vd, 0, vd);
        e8(b, 0x63); emit_modrm_rr(b, vd, vd);
        emit_vex3(b, 1, 0, 0, 1, 0, vd, 0, out_ptr);
        e8(b, 0x7E); emit_modrm_disp(b, vd, out_ptr, out_disp);
    }
}

static void v_emit_cmp_store_scalar(x64_buf *b, int kind, int va, int vb,
                                    int out_ptr, bool indexed, int idx,
                                    bool is_float, int sz, bool is_unsigned,
                                    int allones_reg, int bias_reg, int dst_reg, int tmp_reg) {
    if (!is_float) {
        v_int_cmp_raw(b, kind, dst_reg, va, vb, sz, is_unsigned, allones_reg, bias_reg, tmp_reg);
        emit_vex3(b, 1, 0, 0, 1, 0, dst_reg, 0, 0); /* vmovd eax, xmm */
        e8(b, 0x7E); emit_modrm_rr(b, dst_reg, 0);
        e8(b, 0x24); e8(b, 0x01); /* and al, 1 */
        if (indexed) g_store_u8_sib(b, out_ptr, idx, 0);
        else g_store_u8_disp(b, out_ptr, 0, 0);
        return;
    }
    me_cmp_kind ck = (me_cmp_kind)kind;
    int lhs = (ck == ME_CMP_LT || ck == ME_CMP_LE) ? vb : va;
    int rhs = (ck == ME_CMP_LT || ck == ME_CMP_LE) ? va : vb;
    emit_vex3(b, 1, 0, 0, sz == 3 ? 1 : 0, 0, lhs, 0, rhs);
    e8(b, 0x2E);
    emit_modrm_rr(b, lhs, rhs);
    switch (ck) {
        case ME_CMP_EQ:
            e8(b, 0x0F); e8(b, 0x94); e8(b, 0xC0);       /* sete al */
            e8(b, 0x0F); e8(b, 0x9B); e8(b, 0xC4);       /* setnp ah */
            e8(b, 0x20); e8(b, 0xE0);                    /* and al, ah */
            break;
        case ME_CMP_NE:
            e8(b, 0x0F); e8(b, 0x95); e8(b, 0xC0);       /* setne al */
            e8(b, 0x0F); e8(b, 0x9A); e8(b, 0xC4);       /* setp ah */
            e8(b, 0x08); e8(b, 0xE0);                    /* or al, ah */
            break;
        case ME_CMP_GT:
        case ME_CMP_LT:
            e8(b, 0x0F); e8(b, 0x97); e8(b, 0xC0);       /* seta al */
            break;
        case ME_CMP_GE:
        case ME_CMP_LE:
            e8(b, 0x0F); e8(b, 0x93); e8(b, 0xC0);       /* setae al */
            break;
        default:
            break;
    }
    if (indexed) g_store_u8_sib(b, out_ptr, idx, 0);
    else g_store_u8_disp(b, out_ptr, 0, 0);
}

static int ymm_alloc(uint32_t *free_mask) {
    for (int i = 0; i < AVX2_MAX_YMM; i++) {
        if (*free_mask & (1U << i)) {
            *free_mask &= ~(1U << i);
            return i;
        }
    }
    return -1;
}
static void ymm_free(uint32_t *free_mask, int r) {
    if (r >= 0 && r < AVX2_MAX_YMM) *free_mask |= (1U << r);
}

static bool is_unsigned_int_dtype(me_dtype d) {
    return d == ME_UINT8 || d == ME_UINT16 || d == ME_UINT32 || d == ME_UINT64;
}

static void avx2_node_uses(const pj_arith_node *n, int *rem_uses) {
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

typedef struct {
    int sign_reg;
    int abs_reg;
    int zero_reg;
    int allones_reg;
    int bias_reg;
    int cmp_tmp;
} avx2_const_regs;

static uint32_t avx2_reserved_mask(const avx2_const_regs *cr, const pj_arith_dag *dag,
                                   const int *needed_uni, const uint8_t *uni_reg) {
    uint32_t mask = (1U << AVX2_MAX_YMM) - 1U;
    if (cr->sign_reg >= 0) mask &= ~(1U << cr->sign_reg);
    if (cr->abs_reg >= 0) mask &= ~(1U << cr->abs_reg);
    if (cr->zero_reg >= 0) mask &= ~(1U << cr->zero_reg);
    if (cr->allones_reg >= 0) mask &= ~(1U << cr->allones_reg);
    if (cr->bias_reg >= 0) mask &= ~(1U << cr->bias_reg);
    if (cr->cmp_tmp >= 0) mask &= ~(1U << cr->cmp_tmp);
    for (int i = 0; i < dag->count; i++) {
        if (needed_uni[i]) mask &= ~(1U << uni_reg[i]);
    }
    return mask;
}

static bool emit_uniform_init(x64_buf *b, const pj_arith_dag *dag, bool is_float, int sz,
                              const int *needed_uni, const uint8_t *uni_reg,
                              const avx2_const_regs *cr, bool do_broadcast) {
    int is_f64 = (sz == 3) ? 1 : 0;
    bool is_unsigned = is_unsigned_int_dtype(dag->dtype);
    uint32_t free_mask = avx2_reserved_mask(cr, dag, needed_uni, uni_reg);
    if (cr->sign_reg >= 0) {
        uint64_t sbits = is_f64 ? UINT64_C(0x8000000000000000) : UINT64_C(0x80000000);
        v_load_lit_to_reg(b, cr->sign_reg, sbits, true, sz);
        if (do_broadcast) v_broadcast(b, cr->sign_reg, cr->sign_reg, true, sz);
    }
    if (cr->abs_reg >= 0) {
        uint64_t abits = is_f64 ? UINT64_C(0x7FFFFFFFFFFFFFFF) : UINT64_C(0x7FFFFFFF);
        v_load_lit_to_reg(b, cr->abs_reg, abits, true, sz);
        if (do_broadcast) v_broadcast(b, cr->abs_reg, cr->abs_reg, true, sz);
    }
    if (cr->zero_reg >= 0) {
        v_pxor(b, cr->zero_reg, cr->zero_reg, cr->zero_reg);
    }
    if (cr->allones_reg >= 0) {
        v_pcmpeq_allones(b, cr->allones_reg);
    }
    if (cr->bias_reg >= 0) {
        uint64_t bbits = (sz == 0) ? 0x80ULL : (sz == 1) ? 0x8000ULL :
                         (sz == 2) ? 0x80000000ULL : UINT64_C(0x8000000000000000);
        v_load_lit_to_reg(b, cr->bias_reg, bbits, false, sz);
        v_broadcast(b, cr->bias_reg, cr->bias_reg, false, sz);
    }

    int rem_uni[ME_PJ_ARITH_MAX_NODES] = {0};
    int reg_of[ME_PJ_ARITH_MAX_NODES];
    bool is_temp[ME_PJ_ARITH_MAX_NODES];
    memset(reg_of, -1, sizeof(reg_of));
    memset(is_temp, 0, sizeof(is_temp));
    for (int i = 0; i < dag->count; i++) {
        const pj_arith_node *n = &dag->nodes[i];
        if (!n->uniform) continue;
        avx2_node_uses(n, rem_uni);
    }

    for (int i = 0; i < dag->count; i++) {
        const pj_arith_node *n = &dag->nodes[i];
        if (!n->uniform) continue;
        if (!needed_uni[i] && rem_uni[i] == 0) continue;
        int dst;
        if (needed_uni[i]) {
            dst = uni_reg[i];
        } else {
            dst = ymm_alloc(&free_mask);
            if (dst < 0) return false;
            is_temp[i] = true;
        }
        reg_of[i] = dst;
        if (n->kind == PJ_ARITH_NODE_LITERAL) {
            v_load_lit_to_reg(b, dst, n->lit_bits, is_float, sz);
            if (!is_float) v_broadcast(b, dst, dst, false, sz);
        } else if (n->kind == PJ_ARITH_NODE_UNIFORM_VAR) {
            g_load_r64_disp(b, 0, 7, n->var_index * 8);
            v_load_elem(b, dst, 0, sz, false, 0);
            if (!is_float) v_broadcast(b, dst, dst, false, sz);
        } else if (n->kind == PJ_ARITH_NODE_UNIFORM_CONVERSION) {
            if (!is_float) return false;
            g_load_r64_disp(b, 0, 7, n->var_index * 8);
            if (!emit_uniform_int_to_fp(b, dst, 0, n->src_dtype, is_f64)) return false;
        } else if (n->kind == PJ_ARITH_NODE_UNARY) {
            if (is_float) {
                if (n->op == 0) v_fp_neg(b, dst, reg_of[n->left], cr->sign_reg, sz);
                else if (n->op == 1) v_fp_abs(b, dst, reg_of[n->left], cr->abs_reg, sz);
                else if (n->op == 2) v_fp_sqrt(b, dst, reg_of[n->left], sz, false);
                else return false;
            } else {
                if (n->op == 0) v_int_bin(b, 1, dst, cr->zero_reg, reg_of[n->left], sz);
                else if (n->op == 3) v_pxor(b, dst, reg_of[n->left], cr->allones_reg);
                else return false;
            }
        } else if (n->kind == PJ_ARITH_NODE_BINARY) {
            if (is_float) v_fp_bin(b, n->op, dst, reg_of[n->left], reg_of[n->right], sz, false);
            else if (n->op >= 7) v_int_shift_imm(b, n->op, dst, reg_of[n->left], sz, (uint8_t)n->lit_bits, is_unsigned);
            else v_int_bin(b, n->op, dst, reg_of[n->left], reg_of[n->right], sz);
        } else if (n->kind == PJ_ARITH_NODE_COMPARE) {
            if (is_float) {
                int pred = cmp_kind_to_avx_pred(n->op);
                emit_vex3(b, 1, 0, 0, sz == 3 ? 1 : 0, reg_of[n->left], dst, 0, reg_of[n->right]);
                e8(b, 0xC2); emit_modrm_rr(b, dst, reg_of[n->right]); e8(b, (uint8_t)pred);
            } else {
                int s = ymm_alloc(&free_mask);
                if (s < 0) return false;
                v_int_cmp_raw(b, n->op, dst, reg_of[n->left], reg_of[n->right], sz,
                              is_unsigned, cr->allones_reg, cr->bias_reg, s);
                ymm_free(&free_mask, s);
            }
        } else if (n->kind == PJ_ARITH_NODE_SELECT) {
            v_blendv(b, dst, reg_of[n->left], reg_of[n->right], reg_of[n->cond], is_float, sz);
        } else {
            return false;
        }
        if (n->kind == PJ_ARITH_NODE_UNARY && n->left >= 0) {
            if (--rem_uni[n->left] == 0 && is_temp[n->left]) ymm_free(&free_mask, reg_of[n->left]);
        } else if (n->kind == PJ_ARITH_NODE_BINARY || n->kind == PJ_ARITH_NODE_COMPARE) {
            if (n->left >= 0 && --rem_uni[n->left] == 0 && is_temp[n->left]) ymm_free(&free_mask, reg_of[n->left]);
            if ((n->kind == PJ_ARITH_NODE_COMPARE || n->op < 7) &&
                n->right >= 0 && --rem_uni[n->right] == 0 && is_temp[n->right]) ymm_free(&free_mask, reg_of[n->right]);
        } else if (n->kind == PJ_ARITH_NODE_SELECT) {
            int kids[3] = {n->cond, n->left, n->right};
            for (int k = 0; k < 3; k++) {
                if (kids[k] >= 0 && --rem_uni[kids[k]] == 0 && is_temp[kids[k]]) ymm_free(&free_mask, reg_of[kids[k]]);
            }
        }
    }
    if (do_broadcast) {
        for (int i = 0; i < dag->count; i++) {
            if (needed_uni[i]) v_broadcast(b, uni_reg[i], uni_reg[i], is_float, sz);
        }
    }
    return true;
}

static bool emit_scalar_body(x64_buf *b, const pj_arith_dag *dag, bool is_float, int sz,
                             const int *needed_uni, const uint8_t *uni_reg,
                             const avx2_const_regs *cr, const int *in_reg_of_var,
                             int idx_reg, bool indexed) {
    bool is_unsigned = is_unsigned_int_dtype(dag->dtype);
    uint32_t free_mask = avx2_reserved_mask(cr, dag, needed_uni, uni_reg);
    int rem_uses[ME_PJ_ARITH_MAX_NODES] = {0};
    int reg_of[ME_PJ_ARITH_MAX_NODES];
    memset(reg_of, -1, sizeof(reg_of));
    rem_uses[dag->root] = 1;
    for (int i = 0; i < dag->count; i++) {
        const pj_arith_node *n = &dag->nodes[i];
        if (!n->uniform) avx2_node_uses(n, rem_uses);
    }
    for (int i = 0; i < dag->count; i++) {
        const pj_arith_node *n = &dag->nodes[i];
        if (n->uniform) { reg_of[i] = needed_uni[i] ? uni_reg[i] : 0; continue; }
        if (n->kind == PJ_ARITH_NODE_COMPARE && i == dag->root) {
            int d = ymm_alloc(&free_mask);
            int t = ymm_alloc(&free_mask);
            if (d < 0 || t < 0) return false;
            v_emit_cmp_store_scalar(b, n->op, reg_of[n->left], reg_of[n->right], 6, indexed, idx_reg,
                                    is_float, sz, is_unsigned, cr->allones_reg, cr->bias_reg, d, t);
            ymm_free(&free_mask, t);
            ymm_free(&free_mask, d);
            return true;
        }
        int dst = ymm_alloc(&free_mask);
        if (dst < 0) return false;
        reg_of[i] = dst;
        if (n->kind == PJ_ARITH_NODE_VAR) {
            v_load_elem(b, dst, in_reg_of_var[n->var_index], sz, indexed, idx_reg);
        } else if (n->kind == PJ_ARITH_NODE_ARRAY_CONVERT) {
            int gpreg = in_reg_of_var[n->var_index];
            int src_eb = (n->src_dtype == ME_INT8 || n->src_dtype == ME_UINT8) ? 1 :
                         (n->src_dtype == ME_INT16 || n->src_dtype == ME_UINT16) ? 2 : 4;
            if (indexed) {
                /* rax = idx * src_eb + gpreg */
                g_mov_rr(b, 0, idx_reg);
                if (src_eb == 2) { emit_rex(b, 1, 0, 0, 0); e8(b, 0xC1); emit_modrm_rr(b, 4, 0); e8(b, 1); }
                else if (src_eb == 4) { emit_rex(b, 1, 0, 0, 0); e8(b, 0xC1); emit_modrm_rr(b, 4, 0); e8(b, 2); }
                emit_rex(b, 1, gpreg, 0, 0); e8(b, 0x01); emit_modrm_rr(b, gpreg, 0);
                if (!v_emit_array_convert(b, dst, 0, 0, n->src_dtype, dag->dtype, true)) return false;
            } else {
                if (!v_emit_array_convert(b, dst, gpreg, 0, n->src_dtype, dag->dtype, true)) return false;
            }
        } else if (n->kind == PJ_ARITH_NODE_UNARY) {
            if (is_float) {
                if (n->op == 0) v_fp_neg(b, dst, reg_of[n->left], cr->sign_reg, sz);
                else if (n->op == 1) v_fp_abs(b, dst, reg_of[n->left], cr->abs_reg, sz);
                else if (n->op == 2) v_fp_sqrt(b, dst, reg_of[n->left], sz, false);
                else return false;
            } else {
                if (n->op == 0) v_int_bin(b, 1, dst, cr->zero_reg, reg_of[n->left], sz);
                else if (n->op == 3) v_pxor(b, dst, reg_of[n->left], cr->allones_reg);
                else return false;
            }
        } else if (n->kind == PJ_ARITH_NODE_BINARY) {
            if (is_float) v_fp_bin(b, n->op, dst, reg_of[n->left], reg_of[n->right], sz, false);
            else if (n->op >= 7) v_int_shift_imm(b, n->op, dst, reg_of[n->left], sz, (uint8_t)n->lit_bits, is_unsigned);
            else v_int_bin(b, n->op, dst, reg_of[n->left], reg_of[n->right], sz);
        } else if (n->kind == PJ_ARITH_NODE_COMPARE) {
            if (is_float) {
                int pred = cmp_kind_to_avx_pred(n->op);
                emit_vex3(b, 1, 0, 0, sz == 3 ? 1 : 0, reg_of[n->left], dst, 0, reg_of[n->right]);
                e8(b, 0xC2); emit_modrm_rr(b, dst, reg_of[n->right]); e8(b, (uint8_t)pred);
            } else {
                int t = ymm_alloc(&free_mask);
                if (t < 0) return false;
                v_int_cmp_raw(b, n->op, dst, reg_of[n->left], reg_of[n->right], sz,
                              is_unsigned, cr->allones_reg, cr->bias_reg, t);
                ymm_free(&free_mask, t);
            }
        } else if (n->kind == PJ_ARITH_NODE_SELECT) {
            v_blendv(b, dst, reg_of[n->left], reg_of[n->right], reg_of[n->cond], is_float, sz);
        } else {
            return false;
        }
        if (n->kind == PJ_ARITH_NODE_UNARY && !dag->nodes[n->left].uniform) {
            if (--rem_uses[n->left] == 0) ymm_free(&free_mask, reg_of[n->left]);
        } else if (n->kind == PJ_ARITH_NODE_BINARY || n->kind == PJ_ARITH_NODE_COMPARE) {
            if (!dag->nodes[n->left].uniform && --rem_uses[n->left] == 0) ymm_free(&free_mask, reg_of[n->left]);
            if ((n->kind == PJ_ARITH_NODE_COMPARE || n->op < 7) &&
                !dag->nodes[n->right].uniform && --rem_uses[n->right] == 0) ymm_free(&free_mask, reg_of[n->right]);
        } else if (n->kind == PJ_ARITH_NODE_SELECT) {
            int kids[3] = {n->cond, n->left, n->right};
            for (int k = 0; k < 3; k++) {
                if (!dag->nodes[kids[k]].uniform && --rem_uses[kids[k]] == 0) ymm_free(&free_mask, reg_of[kids[k]]);
            }
        }
    }
    v_store_elem(b, reg_of[dag->root], 6, sz, indexed, idx_reg);
    return true;
}

static bool emit_vec_body(x64_buf *b, const pj_arith_dag *dag, bool is_float, int sz, int unroll,
                          const int *needed_uni, const uint8_t *uni_reg,
                          const avx2_const_regs *cr, const int *in_reg_of_var, bool is_compare) {
    bool is_unsigned = is_unsigned_int_dtype(dag->dtype);
    uint32_t free_mask = avx2_reserved_mask(cr, dag, needed_uni, uni_reg);
    int rem_uses[ME_PJ_ARITH_MAX_NODES] = {0};
    int regs[ME_PJ_ARITH_MAX_NODES][4];
    for (int i = 0; i < dag->count; i++) {
        for (int u = 0; u < 4; u++) regs[i][u] = needed_uni[i] ? uni_reg[i] : -1;
    }
    rem_uses[dag->root] = 1;
    for (int i = 0; i < dag->count; i++) {
        const pj_arith_node *n = &dag->nodes[i];
        if (!n->uniform) avx2_node_uses(n, rem_uses);
    }
    int lanes = 32 / (1 << sz);
    for (int i = 0; i < dag->count; i++) {
        const pj_arith_node *n = &dag->nodes[i];
        if (n->uniform) continue;
        bool reused_left = false, reused_right = false, reused_cond = false;
        if (n->kind == PJ_ARITH_NODE_UNARY && !dag->nodes[n->left].uniform && rem_uses[n->left] == 1) {
            reused_left = true;
            for (int u = 0; u < unroll; u++) regs[i][u] = regs[n->left][u];
        } else if (n->kind == PJ_ARITH_NODE_BINARY && n->op < 7 &&
                   !dag->nodes[n->left].uniform && rem_uses[n->left] == 1 && n->left != n->right) {
            reused_left = true;
            for (int u = 0; u < unroll; u++) regs[i][u] = regs[n->left][u];
        } else if (n->kind == PJ_ARITH_NODE_BINARY && n->op < 7 &&
                   !dag->nodes[n->right].uniform && rem_uses[n->right] == 1 && n->left != n->right) {
            reused_right = true;
            for (int u = 0; u < unroll; u++) regs[i][u] = regs[n->right][u];
        } else if (n->kind == PJ_ARITH_NODE_BINARY && n->op >= 7 &&
                   !dag->nodes[n->left].uniform && rem_uses[n->left] == 1) {
            reused_left = true;
            for (int u = 0; u < unroll; u++) regs[i][u] = regs[n->left][u];
        } else if (n->kind == PJ_ARITH_NODE_SELECT &&
                   !dag->nodes[n->cond].uniform && rem_uses[n->cond] == 1 &&
                   n->cond != n->left && n->cond != n->right) {
            reused_cond = true;
            for (int u = 0; u < unroll; u++) regs[i][u] = regs[n->cond][u];
        } else {
            for (int u = 0; u < unroll; u++) {
                int r = ymm_alloc(&free_mask);
                if (r < 0) return false;
                regs[i][u] = r;
            }
        }
        if (n->kind == PJ_ARITH_NODE_VAR) {
            for (int u = 0; u < unroll; u++) {
                v_load_ymm_disp(b, regs[i][u], in_reg_of_var[n->var_index], u * 32);
            }
        } else if (n->kind == PJ_ARITH_NODE_ARRAY_CONVERT) {
            int src_eb = (n->src_dtype == ME_INT8 || n->src_dtype == ME_UINT8) ? 1 :
                         (n->src_dtype == ME_INT16 || n->src_dtype == ME_UINT16) ? 2 : 4;
            int step_bytes = lanes * src_eb;
            for (int u = 0; u < unroll; u++) {
                if (!v_emit_array_convert(b, regs[i][u], in_reg_of_var[n->var_index],
                                          u * step_bytes, n->src_dtype, dag->dtype, false)) {
                    return false;
                }
            }
        } else if (n->kind == PJ_ARITH_NODE_UNARY) {
            for (int u = 0; u < unroll; u++) {
                if (is_float) {
                    if (n->op == 0) v_fp_neg(b, regs[i][u], regs[n->left][u], cr->sign_reg, sz);
                    else if (n->op == 1) v_fp_abs(b, regs[i][u], regs[n->left][u], cr->abs_reg, sz);
                    else if (n->op == 2) v_fp_sqrt(b, regs[i][u], regs[n->left][u], sz, true);
                    else return false;
                } else {
                    if (n->op == 0) v_int_bin(b, 1, regs[i][u], cr->zero_reg, regs[n->left][u], sz);
                    else if (n->op == 3) v_pxor(b, regs[i][u], regs[n->left][u], cr->allones_reg);
                    else return false;
                }
            }
        } else if (n->kind == PJ_ARITH_NODE_BINARY) {
            for (int u = 0; u < unroll; u++) {
                if (is_float) v_fp_bin(b, n->op, regs[i][u], regs[n->left][u], regs[n->right][u], sz, true);
                else if (n->op >= 7) v_int_shift_imm(b, n->op, regs[i][u], regs[n->left][u], sz, (uint8_t)n->lit_bits, is_unsigned);
                else v_int_bin(b, n->op, regs[i][u], regs[n->left][u], regs[n->right][u], sz);
            }
        } else if (n->kind == PJ_ARITH_NODE_COMPARE) {
            if (i == dag->root) {
                for (int u = 0; u < unroll; u++) {
                    v_emit_cmp_store_vec(b, n->op, regs[i][u], regs[n->left][u], regs[n->right][u],
                                         cr->cmp_tmp, 6, u * lanes, is_float, sz, is_unsigned,
                                         cr->allones_reg, cr->bias_reg);
                }
                return true;
            }
            for (int u = 0; u < unroll; u++) {
                if (is_float) {
                    int pred = cmp_kind_to_avx_pred(n->op);
                    emit_vex3(b, 1, 0, 1, sz == 3 ? 1 : 0, regs[n->left][u], regs[i][u], 0, regs[n->right][u]);
                    e8(b, 0xC2); emit_modrm_rr(b, regs[i][u], regs[n->right][u]); e8(b, (uint8_t)pred);
                } else {
                    v_int_cmp_raw(b, n->op, regs[i][u], regs[n->left][u], regs[n->right][u], sz,
                                  is_unsigned, cr->allones_reg, cr->bias_reg, cr->cmp_tmp);
                }
            }
        } else if (n->kind == PJ_ARITH_NODE_SELECT) {
            for (int u = 0; u < unroll; u++) {
                v_blendv(b, regs[i][u], regs[n->left][u], regs[n->right][u], regs[n->cond][u], is_float, sz);
            }
        } else {
            return false;
        }
        if (n->kind == PJ_ARITH_NODE_UNARY && !dag->nodes[n->left].uniform) {
            rem_uses[n->left]--;
            if (!reused_left && rem_uses[n->left] == 0) {
                for (int u = 0; u < unroll; u++) ymm_free(&free_mask, regs[n->left][u]);
            }
        } else if (n->kind == PJ_ARITH_NODE_BINARY || n->kind == PJ_ARITH_NODE_COMPARE) {
            if (!dag->nodes[n->left].uniform) {
                rem_uses[n->left]--;
                if (!reused_left && rem_uses[n->left] == 0) {
                    for (int u = 0; u < unroll; u++) ymm_free(&free_mask, regs[n->left][u]);
                }
            }
            if ((n->kind == PJ_ARITH_NODE_COMPARE || n->op < 7) && !dag->nodes[n->right].uniform) {
                rem_uses[n->right]--;
                if (!reused_right && rem_uses[n->right] == 0) {
                    for (int u = 0; u < unroll; u++) ymm_free(&free_mask, regs[n->right][u]);
                }
            }
        } else if (n->kind == PJ_ARITH_NODE_SELECT) {
            if (!dag->nodes[n->cond].uniform) {
                rem_uses[n->cond]--;
                if (!reused_cond && rem_uses[n->cond] == 0) {
                    for (int u = 0; u < unroll; u++) ymm_free(&free_mask, regs[n->cond][u]);
                }
            }
            if (!dag->nodes[n->left].uniform && --rem_uses[n->left] == 0) {
                for (int u = 0; u < unroll; u++) ymm_free(&free_mask, regs[n->left][u]);
            }
            if (!dag->nodes[n->right].uniform && --rem_uses[n->right] == 0) {
                for (int u = 0; u < unroll; u++) ymm_free(&free_mask, regs[n->right][u]);
            }
        }
    }
    if (!is_compare) {
        for (int u = 0; u < unroll; u++) {
            v_store_ymm_disp(b, 6, u * 32, regs[dag->root][u]);
        }
    }
    return true;
}

static int compute_peak_live_inplace(const pj_arith_dag *dag) {
    uint32_t free_mask = (1U << AVX2_MAX_YMM) - 1U;
    int rem_uses[ME_PJ_ARITH_MAX_NODES] = {0};
    int regs[ME_PJ_ARITH_MAX_NODES];
    memset(regs, -1, sizeof(regs));
    rem_uses[dag->root] = 1;
    for (int i = 0; i < dag->count; i++) {
        const pj_arith_node *n = &dag->nodes[i];
        if (!n->uniform) avx2_node_uses(n, rem_uses);
    }
    int used = 0, peak = 0;
    for (int i = 0; i < dag->count; i++) {
        const pj_arith_node *n = &dag->nodes[i];
        if (n->uniform) continue;
        bool rl = false, rr = false, rc = false;
        if (n->kind == PJ_ARITH_NODE_UNARY && !dag->nodes[n->left].uniform && rem_uses[n->left] == 1) {
            rl = true; regs[i] = regs[n->left];
        } else if (n->kind == PJ_ARITH_NODE_BINARY && n->op < 7 &&
                   !dag->nodes[n->left].uniform && rem_uses[n->left] == 1 && n->left != n->right) {
            rl = true; regs[i] = regs[n->left];
        } else if (n->kind == PJ_ARITH_NODE_BINARY && n->op < 7 &&
                   !dag->nodes[n->right].uniform && rem_uses[n->right] == 1 && n->left != n->right) {
            rr = true; regs[i] = regs[n->right];
        } else if (n->kind == PJ_ARITH_NODE_BINARY && n->op >= 7 &&
                   !dag->nodes[n->left].uniform && rem_uses[n->left] == 1) {
            rl = true; regs[i] = regs[n->left];
        } else if (n->kind == PJ_ARITH_NODE_SELECT &&
                   !dag->nodes[n->cond].uniform && rem_uses[n->cond] == 1 &&
                   n->cond != n->left && n->cond != n->right) {
            rc = true; regs[i] = regs[n->cond];
        } else {
            int r = ymm_alloc(&free_mask);
            if (r < 0) return 999;
            regs[i] = r;
            used++;
            if (used > peak) peak = used;
        }
        if (n->kind == PJ_ARITH_NODE_UNARY && !dag->nodes[n->left].uniform) {
            rem_uses[n->left]--;
            if (!rl && rem_uses[n->left] == 0) { ymm_free(&free_mask, regs[n->left]); used--; }
        } else if (n->kind == PJ_ARITH_NODE_BINARY || n->kind == PJ_ARITH_NODE_COMPARE) {
            if (!dag->nodes[n->left].uniform) {
                rem_uses[n->left]--;
                if (!rl && rem_uses[n->left] == 0) { ymm_free(&free_mask, regs[n->left]); used--; }
            }
            if ((n->kind == PJ_ARITH_NODE_COMPARE || n->op < 7) && !dag->nodes[n->right].uniform) {
                rem_uses[n->right]--;
                if (!rr && rem_uses[n->right] == 0) { ymm_free(&free_mask, regs[n->right]); used--; }
            }
        } else if (n->kind == PJ_ARITH_NODE_SELECT) {
            if (!dag->nodes[n->cond].uniform) {
                rem_uses[n->cond]--;
                if (!rc && rem_uses[n->cond] == 0) { ymm_free(&free_mask, regs[n->cond]); used--; }
            }
            if (!dag->nodes[n->left].uniform && --rem_uses[n->left] == 0) {
                ymm_free(&free_mask, regs[n->left]); used--;
            }
            if (!dag->nodes[n->right].uniform && --rem_uses[n->right] == 0) {
                ymm_free(&free_mask, regs[n->right]); used--;
            }
        }
    }
    return peak;
}

static void *alloc_exec_mem(const uint8_t *code, size_t code_bytes, size_t *out_size) {
#if defined(_WIN32) || defined(_WIN64)
    void *mem = VirtualAlloc(NULL, code_bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!mem) return NULL;
    memcpy(mem, code, code_bytes);
    DWORD old_prot = 0;
    if (!VirtualProtect(mem, code_bytes, PAGE_EXECUTE_READ, &old_prot)) {
        VirtualFree(mem, 0, MEM_RELEASE);
        return NULL;
    }
    FlushInstructionCache(GetCurrentProcess(), mem, code_bytes);
    *out_size = code_bytes;
    return mem;
#else
    long page = sysconf(_SC_PAGESIZE);
    size_t page_size = page > 0 ? (size_t)page : 4096;
    size_t alloc_size = ((code_bytes + page_size - 1) / page_size) * page_size;
    void *mem = mmap(NULL, alloc_size, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) return NULL;
    memcpy(mem, code, code_bytes);
    if (mprotect(mem, alloc_size, PROT_READ | PROT_EXEC) != 0) {
        munmap(mem, alloc_size);
        return NULL;
    }
    *out_size = alloc_size;
    return mem;
#endif
}

static bool dtype_avx2_info(me_dtype d, bool *is_float, int *sz) {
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
    if (!p || !dag) return false;
    if (dsl_menudet_try_emit_avx512(p, dag)) return true;
    if (!dsl_menudet_simd_env_enabled("ME_DSL_JIT_AVX2_FUSED")) return false;
    if (!cpu_has_avx2()) return false;
    if (p->compiler != ME_DSL_COMPILER_LIBTCC || p->fp_mode != ME_DSL_FP_STRICT) return false;
    if (p->output_is_scalar || p->uses_ndim || p->uses_flat_idx ||
        p->uses_i_mask || p->uses_n_mask) return false;
    bool is_float = false;
    int sz = 0;
    if (!dtype_avx2_info(dag->dtype, &is_float, &sz)) return false;
    if (dag->count <= 0 || dag->root < 0 || dag->root >= dag->count) return false;
    bool is_compare = (dag->nodes[dag->root].kind == PJ_ARITH_NODE_COMPARE);
    bool is_unsigned = is_unsigned_int_dtype(dag->dtype);
    if (is_compare && dag->nodes[dag->root].uniform) return false;
    if (!is_compare && dag->nodes[dag->root].uniform) return false;
    if (is_compare && cmp_kind_to_avx_pred(dag->nodes[dag->root].op) < 0) return false;

    int elem_bytes = 1 << sz;
    int lanes = 32 / elem_bytes;
    int out_elem_bytes = is_compare ? 1 : elem_bytes;

    int array_vars[AVX2_MAX_ARRAY_INPUTS];
    int array_elem_bytes[AVX2_MAX_ARRAY_INPUTS];
    int in_reg_of_var[ME_MAX_VARS];
    for (int i = 0; i < ME_MAX_VARS; i++) in_reg_of_var[i] = -1;
    int n_array = 0;
    int needed_uni[ME_PJ_ARITH_MAX_NODES] = {0};
    bool need_fp_sign = false, need_fp_abs = false, need_int_zero = false;
    bool need_allones = false, need_bias = false, need_cmp_tmp = false;

    for (int i = 0; i < dag->count; i++) {
        const pj_arith_node *n = &dag->nodes[i];
        switch (n->kind) {
            case PJ_ARITH_NODE_VAR:
                if (n->var_index < 0 || n->var_index >= p->n_inputs) return false;
                if (in_reg_of_var[n->var_index] < 0) {
                    if (n_array >= AVX2_MAX_ARRAY_INPUTS) return false;
                    in_reg_of_var[n->var_index] = AVX2_IN_GPREGS[n_array];
                    array_elem_bytes[n_array] = elem_bytes;
                    array_vars[n_array++] = n->var_index;
                }
                break;
            case PJ_ARITH_NODE_UNIFORM_VAR:
                if (n->var_index < 0 || n->var_index >= p->n_inputs) return false;
                break;
            case PJ_ARITH_NODE_UNIFORM_CONVERSION:
                if (!is_float || n->var_index < 0 || n->var_index >= p->n_inputs) return false;
                if (n->src_dtype == ME_UINT64) return false; /* decline u64->fp to TCC */
                if (n->src_dtype != ME_BOOL && n->src_dtype != ME_INT8 && n->src_dtype != ME_UINT8 &&
                    n->src_dtype != ME_INT16 && n->src_dtype != ME_UINT16 &&
                    n->src_dtype != ME_INT32 && n->src_dtype != ME_UINT32 &&
                    n->src_dtype != ME_INT64) return false;
                break;
            case PJ_ARITH_NODE_ARRAY_CONVERT: {
                if (n->var_index < 0 || n->var_index >= p->n_inputs) return false;
                int src_eb = 0;
                switch (n->src_dtype) {
                    case ME_INT8:
                    case ME_UINT8:   src_eb = 1; break;
                    case ME_INT16:
                    case ME_UINT16:  src_eb = 2; break;
                    case ME_INT32:   src_eb = 4; break;
                    case ME_UINT32:  if (is_float) return false; src_eb = 4; break; /* no vcvtudq2* in AVX2 */
                    case ME_FLOAT32: if (dag->dtype != ME_FLOAT64) return false; src_eb = 4; break;
                    default: return false;
                }
                if (!is_float && ((is_unsigned && !is_unsigned_int_dtype(n->src_dtype)) || src_eb >= elem_bytes)) {
                    return false;
                }
                if (in_reg_of_var[n->var_index] < 0) {
                    if (n_array >= AVX2_MAX_ARRAY_INPUTS) return false;
                    in_reg_of_var[n->var_index] = AVX2_IN_GPREGS[n_array];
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
                    if (n->op == 0) need_fp_sign = true;
                    else if (n->op == 1) need_fp_abs = true;
                    else if (n->op != 2) return false; /* neg, fabs, sqrt */
                } else {
                    if (n->op == 0) need_int_zero = true;
                    else if (n->op == 3) need_allones = true;
                    else return false;
                }
                if (!n->uniform && dag->nodes[n->left].uniform) needed_uni[n->left] = 1;
                break;
            case PJ_ARITH_NODE_BINARY:
                if (n->left < 0 || n->left >= i) return false;
                if (is_float) {
                    if (n->op < 0 || n->op > 3) return false;
                    if (n->right < 0 || n->right >= i) return false;
                } else if (n->op >= 7 && n->op <= 8) {
                    if (sz == 0) return false; /* no 8-bit shift in AVX2 */
                    if (sz == 3 && n->op == 8 && !is_unsigned) return false; /* no vpsraq in AVX2 */
                    if (n->lit_bits >= (uint64_t)(8 << sz)) return false;
                } else {
                    if (n->op < 0 || n->op > 6 || n->op == 3) return false;
                    if (n->op == 2 && (sz == 0 || sz == 3)) return false; /* no pmullb/pmullq in AVX2 */
                    if (n->right < 0 || n->right >= i) return false;
                }
                if (!n->uniform) {
                    if (dag->nodes[n->left].uniform) needed_uni[n->left] = 1;
                    if (n->op < 7 && dag->nodes[n->right].uniform) needed_uni[n->right] = 1;
                }
                break;
            case PJ_ARITH_NODE_COMPARE: {
                if (n->left < 0 || n->left >= i || n->right < 0 || n->right >= i) return false;
                me_cmp_kind ck = (me_cmp_kind)n->op;
                if (cmp_kind_to_avx_pred(n->op) < 0) return false;
                if (!is_float) {
                    if (ck == ME_CMP_NE || ck == ME_CMP_LE || ck == ME_CMP_GE || (i == dag->root && sz == 0)) {
                        need_allones = true;
                    }
                    if (is_unsigned && ck != ME_CMP_EQ && ck != ME_CMP_NE) {
                        need_bias = true;
                        need_cmp_tmp = true;
                    }
                }
                if (i == dag->root) need_cmp_tmp = true;
                if (!n->uniform) {
                    if (dag->nodes[n->left].uniform) needed_uni[n->left] = 1;
                    if (dag->nodes[n->right].uniform) needed_uni[n->right] = 1;
                }
                break;
            }
            case PJ_ARITH_NODE_SELECT:
                if (n->cond < 0 || n->cond >= i || n->left < 0 || n->left >= i ||
                    n->right < 0 || n->right >= i) return false;
                if (dag->nodes[n->cond].kind != PJ_ARITH_NODE_COMPARE) return false;
                if (!n->uniform) {
                    if (dag->nodes[n->cond].uniform) needed_uni[n->cond] = 1;
                    if (dag->nodes[n->left].uniform) needed_uni[n->left] = 1;
                    if (dag->nodes[n->right].uniform) needed_uni[n->right] = 1;
                }
                break;
            default:
                return false;
        }
    }

    int next_r = 0;
    avx2_const_regs cr = {
        need_fp_sign ? next_r++ : -1,
        need_fp_abs ? next_r++ : -1,
        need_int_zero ? next_r++ : -1,
        need_allones ? next_r++ : -1,
        need_bias ? next_r++ : -1,
        need_cmp_tmp ? next_r++ : -1
    };
    uint8_t uni_reg[ME_PJ_ARITH_MAX_NODES] = {0};
    int n_uni = 0;
    for (int i = 0; i < dag->count; i++) {
        if (needed_uni[i]) {
            if (next_r >= AVX2_MAX_YMM) return false;
            uni_reg[i] = (uint8_t)next_r++;
            n_uni++;
        }
    }

    int peak_live = compute_peak_live_inplace(dag);
    int avail = AVX2_MAX_YMM - next_r;
    int unroll = 0;
    if (peak_live * 4 <= avail) unroll = 4;
    else if (peak_live * 2 <= avail) unroll = 2;
    else if (peak_live <= avail) unroll = 1;
    else return false;

    /* Emit function prologue (save callee-saved regs; normalize Win64 args) */
    x64_buf b = {0};
    g_push(&b, 5);  /* rbp */
    g_push(&b, 3);  /* rbx */
    g_push(&b, 12); /* r12 */
    g_push(&b, 13); /* r13 */
    g_push(&b, 14); /* r14 */
    g_push(&b, 15); /* r15 */
#if defined(_WIN32) || defined(_WIN64)
    g_push(&b, 7);  /* rdi */
    g_push(&b, 6);  /* rsi */
    /* Save xmm6..xmm15 (160 bytes) */
    g_sub_r64_imm(&b, 4, 160);
    for (int xr = 6; xr < 16; xr++) {
        emit_vex3(&b, 1, 0, 0, 2, 0, xr, 0, 4); /* vmovdqu [rsp+off], xmm */
        e8(&b, 0x7F);
        emit_modrm_disp(&b, xr, 4, (xr - 6) * 16);
    }
    /* Win64: rcx=inputs, rdx=output, r8=count -> rdi=inputs, rsi=output, rdx=count */
    g_mov_rr(&b, 7, 1); /* rdi = rcx */
    g_mov_rr(&b, 6, 2); /* rsi = rdx */
    g_mov_rr(&b, 2, 8); /* rdx = r8 */
#endif

    /* Entry guards: count < 0 -> -1; count == 0 -> 0 */
    g_test_rr(&b, 1, 2, 2);
    int j_neg = g_jcc_rel32(&b, 0x0C); /* jl .err_neg */
    int j_zero = g_jcc_rel32(&b, 0x04); /* je .done */

    /* mask = inputs[n_inputs] */
    g_load_r64_disp(&b, 5, 7, p->n_inputs * 8);
    g_test_rr(&b, 1, 5, 5);
    int j_masked = g_jcc_rel32(&b, 0x05); /* jne .masked */

    /* Unmasked path */
    for (int a = 0; a < n_array; a++) {
        g_load_r64_disp(&b, AVX2_IN_GPREGS[a], 7, array_vars[a] * 8);
    }
    if (!emit_uniform_init(&b, dag, is_float, sz, needed_uni, uni_reg, &cr, true)) {
        return false;
    }

    int main_step = unroll * lanes;
    int main_out_bytes = is_compare ? main_step : (unroll * 32);
    g_cmp_r64_imm(&b, 2, main_step);
    int j_skip_main = g_jcc_rel32(&b, 0x0C); /* jl .after_main */
    int lbl_main = b.len;
    if (!emit_vec_body(&b, dag, is_float, sz, unroll, needed_uni, uni_reg,
                       &cr, in_reg_of_var, is_compare)) {
        return false;
    }
    for (int a = 0; a < n_array; a++) g_add_r64_imm(&b, AVX2_IN_GPREGS[a], main_step * array_elem_bytes[a]);
    g_add_r64_imm(&b, 6, main_out_bytes);
    g_sub_r64_imm(&b, 2, main_step);
    g_cmp_r64_imm(&b, 2, main_step);
    int j_back_main = g_jcc_rel32(&b, 0x0D); /* jge lbl_main */
    patch_rel32(&b, j_back_main, lbl_main);
    patch_rel32(&b, j_skip_main, b.len);

    if (unroll > 1) {
        int vec1_out_bytes = is_compare ? lanes : 32;
        g_cmp_r64_imm(&b, 2, lanes);
        int j_skip_v1 = g_jcc_rel32(&b, 0x0C);
        int lbl_v1 = b.len;
        if (!emit_vec_body(&b, dag, is_float, sz, 1, needed_uni, uni_reg,
                           &cr, in_reg_of_var, is_compare)) {
            return false;
        }
        for (int a = 0; a < n_array; a++) g_add_r64_imm(&b, AVX2_IN_GPREGS[a], lanes * array_elem_bytes[a]);
        g_add_r64_imm(&b, 6, vec1_out_bytes);
        g_sub_r64_imm(&b, 2, lanes);
        g_cmp_r64_imm(&b, 2, lanes);
        int j_back_v1 = g_jcc_rel32(&b, 0x0D);
        patch_rel32(&b, j_back_v1, lbl_v1);
        patch_rel32(&b, j_skip_v1, b.len);
    }

    /* Scalar cleanup tail (exact MXCSR flags) */
    g_test_rr(&b, 1, 2, 2);
    int j_skip_sc = g_jcc_rel32(&b, 0x0E); /* jle .done */
    int lbl_sc = b.len;
    if (!emit_scalar_body(&b, dag, is_float, sz, needed_uni, uni_reg,
                          &cr, in_reg_of_var, 0, false)) {
        return false;
    }
    for (int a = 0; a < n_array; a++) g_add_r64_imm(&b, AVX2_IN_GPREGS[a], array_elem_bytes[a]);
    g_add_r64_imm(&b, 6, out_elem_bytes);
    g_sub_r64_imm(&b, 2, 1);
    int j_back_sc = g_jcc_rel32(&b, 0x05); /* jne lbl_sc */
    patch_rel32(&b, j_back_sc, lbl_sc);

    /* .done */
    int lbl_done = b.len;
    patch_rel32(&b, j_zero, lbl_done);
    patch_rel32(&b, j_skip_sc, lbl_done);
    g_mov_r32_imm(&b, 0, 0);
    int j_epilogue = g_jmp_rel32(&b);

    /* .err_neg */
    patch_rel32(&b, j_neg, b.len);
    e8(&b, 0xB8); e32(&b, 0xFFFFFFFFU); /* mov eax, -1 */
    int j_epilogue2 = g_jmp_rel32(&b);

    /* .masked (lazy uniform init on first active lane) */
    patch_rel32(&b, j_masked, b.len);
    for (int a = 0; a < n_array; a++) {
        g_load_r64_disp(&b, AVX2_IN_GPREGS[a], 7, array_vars[a] * 8);
    }
    g_mov_r64_imm(&b, 11, 0); /* r11 = idx = 0 */
    g_mov_r32_imm(&b, 1, 0);  /* ecx = uni_ready = 0 */
    int lbl_ml = b.len;
    g_load_u8_sib(&b, 0, 5, 11); /* eax = mask[idx] */
    g_test_rr(&b, 0, 0, 0);
    int j_mskip = g_jcc_rel32(&b, 0x04); /* je .mskip */
    g_test_rr(&b, 0, 1, 1);
    int j_uready = g_jcc_rel32(&b, 0x05); /* jne .uready */
    if (!emit_uniform_init(&b, dag, is_float, sz, needed_uni, uni_reg, &cr, false)) {
        return false;
    }
    g_mov_r32_imm(&b, 1, 1);
    patch_rel32(&b, j_uready, b.len);
    if (!emit_scalar_body(&b, dag, is_float, sz, needed_uni, uni_reg,
                          &cr, in_reg_of_var, 11, true)) {
        return false;
    }
    patch_rel32(&b, j_mskip, b.len);
    g_add_r64_imm(&b, 11, 1);
    g_cmp_r64_rr(&b, 11, 2);
    int j_back_ml = g_jcc_rel32(&b, 0x0C); /* jl lbl_ml */
    patch_rel32(&b, j_back_ml, lbl_ml);
    g_mov_r32_imm(&b, 0, 0);

    /* .epilogue */
    int lbl_epi = b.len;
    patch_rel32(&b, j_epilogue, lbl_epi);
    patch_rel32(&b, j_epilogue2, lbl_epi);
    /* vzeroupper */
    e8(&b, 0xC5); e8(&b, 0xF8); e8(&b, 0x77);
#if defined(_WIN32) || defined(_WIN64)
    for (int xr = 6; xr < 16; xr++) {
        emit_vex3(&b, 1, 0, 0, 2, 0, xr, 0, 4); /* vmovdqu xmm, [rsp+off] */
        e8(&b, 0x6F);
        emit_modrm_disp(&b, xr, 4, (xr - 6) * 16);
    }
    g_add_r64_imm(&b, 4, 160);
    g_pop(&b, 6);
    g_pop(&b, 7);
#endif
    g_pop(&b, 15);
    g_pop(&b, 14);
    g_pop(&b, 13);
    g_pop(&b, 12);
    g_pop(&b, 3);
    g_pop(&b, 5);
    e8(&b, 0xC3); /* ret */

    if (b.overflow) return false;

    size_t code_bytes = (size_t)b.len;
    size_t alloc_size = 0;
    void *mem = alloc_exec_mem(b.buf, code_bytes, &alloc_size);
    if (!mem) return false;

    p->jit_simd_mem = mem;
    p->jit_simd_mem_size = alloc_size;
    p->jit_simd_fn = (me_dsl_jit_kernel_fn)mem;
    p->jit_kernel_fn = p->jit_simd_fn;
    p->menudet_jit_arith_nnodes = (uint16_t)dag->count;
    p->menudet_jit_arith_ntemps = (uint8_t)peak_live;
    dsl_tracef("menudet jit avx2 fused: dtype=%s cmp=%d nodes=%d uni=%d peak_live=%d unroll=%d bytes=%zu",
               dag->var_type ? dag->var_type : "?", is_compare ? 1 : 0,
               dag->count, n_uni, peak_live, unroll, code_bytes);
    return true;
}

static void g_add_r64_rr(x64_buf *b, int dst, int src) {
    emit_rex(b, 1, src, 0, dst);
    e8(b, 0x01);
    emit_modrm_rr(b, src, dst);
}
static void v_fp_and(x64_buf *b, int dst, int vn, int vm, int sz) {
    emit_vex3(b, 1, 0, 1, sz == 3 ? 1 : 0, vn, dst, 0, vm);
    e8(b, 0x54);
    emit_modrm_rr(b, dst, vm);
}
static void v_fp_andn(x64_buf *b, int dst, int vn, int vm, int sz) {
    /* dst = (~vn) & vm */
    emit_vex3(b, 1, 0, 1, sz == 3 ? 1 : 0, vn, dst, 0, vm);
    e8(b, 0x55);
    emit_modrm_rr(b, dst, vm);
}
static void v_fp_mov(x64_buf *b, int dst, int src, int sz) {
    if (dst == src) return;
    emit_vex3(b, 1, 0, 1, sz == 3 ? 1 : 0, src, dst, 0, src); /* vorps/pd dst, src, src */
    e8(b, 0x56);
    emit_modrm_rr(b, dst, src);
}
static void v_movmsk_to_eax(x64_buf *b, int src, int sz) {
    emit_vex3(b, 1, 0, 1, sz == 3 ? 1 : 0, 0, 0, 0, src); /* vmovmskps/pd eax, ymm */
    e8(b, 0x50);
    emit_modrm_rr(b, 0, src);
}
static void v_cvtsi64_to_fp(x64_buf *b, int dst, int gp_src, int sz) {
    emit_vex3(b, 1, 1, 0, sz == 3 ? 3 : 2, dst, dst, 0, gp_src); /* vcvtsi2sd/ss */
    e8(b, 0x2A);
    emit_modrm_rr(b, dst, gp_src);
}

typedef struct {
    const pj_loop_plan *plan;
    int sz;
    int is_f64;
    int loc_reg[ME_PJ_LOOP_MAX_LOCALS];
    int in_reg[ME_PJ_LOOP_MAX_INPUTS];
    int active_reg;
    int out_reg;
    int sign_reg;
    int abs_reg;
    int n_lit_hoist;
    uint64_t lit_vals[4];
    int lit_regs[4];
    uint32_t tmp_pool_mask;
} a2_loop_state;

static int a2l_alloc_tmp(a2_loop_state *st) {
    for (int i = 0; i < AVX2_MAX_YMM; i++) {
        if (st->tmp_pool_mask & (1U << i)) {
            st->tmp_pool_mask &= ~(1U << i);
            return i;
        }
    }
    return -1;
}
static void a2l_free_tmp(a2_loop_state *st, int r) {
    if (r >= 0 && r < AVX2_MAX_YMM) st->tmp_pool_mask |= (1U << r);
}

static int a2l_eval_expr(x64_buf *b, a2_loop_state *st, int idx, bool vec, bool *out_is_tmp) {
    const pj_loop_node *n = &st->plan->nodes[idx];
    *out_is_tmp = false;
    if (n->kind == PJ_LOOP_NODE_LOCAL) return st->loc_reg[n->idx];
    if (n->kind == PJ_LOOP_NODE_VAR) return st->in_reg[n->idx];
    if (n->kind == PJ_LOOP_NODE_LITERAL) {
        for (int k = 0; k < st->n_lit_hoist; k++) {
            if (st->lit_vals[k] == n->lit_bits) return st->lit_regs[k];
        }
        int r = a2l_alloc_tmp(st);
        if (r < 0) return -1;
        v_load_lit_to_reg(b, r, n->lit_bits, true, st->sz);
        if (vec) v_broadcast(b, r, r, true, st->sz);
        *out_is_tmp = true;
        return r;
    }
    if (n->kind == PJ_LOOP_NODE_ITER) {
        int r = a2l_alloc_tmp(st);
        if (r < 0) return -1;
        v_cvtsi64_to_fp(b, r, 12 /* r12 */, st->sz);
        if (vec) v_broadcast(b, r, r, true, st->sz);
        *out_is_tmp = true;
        return r;
    }
    if (n->kind == PJ_LOOP_NODE_UNARY) {
        bool lt = false;
        int lr = a2l_eval_expr(b, st, n->left, vec, &lt);
        if (lr < 0) return -1;
        int dst = lt ? lr : a2l_alloc_tmp(st);
        if (dst < 0) return -1;
        if (n->op == 0) v_fp_neg(b, dst, lr, st->sign_reg, st->sz);
        else if (n->op == 1) v_fp_abs(b, dst, lr, st->abs_reg, st->sz);
        else v_fp_sqrt(b, dst, lr, st->sz, vec);
        *out_is_tmp = true;
        return dst;
    }
    if (n->kind == PJ_LOOP_NODE_BINARY) {
        bool lt = false, rt = false;
        int lr = a2l_eval_expr(b, st, n->left, vec, &lt);
        int rr = a2l_eval_expr(b, st, n->right, vec, &rt);
        if (lr < 0 || rr < 0) return -1;
        int dst = lt ? lr : rt ? rr : a2l_alloc_tmp(st);
        if (dst < 0) return -1;
        v_fp_bin(b, n->op, dst, lr, rr, st->sz, vec);
        if (lt && dst != lr) a2l_free_tmp(st, lr);
        if (rt && dst != rr) a2l_free_tmp(st, rr);
        *out_is_tmp = true;
        return dst;
    }
    if (n->kind == PJ_LOOP_NODE_COMPARE) {
        me_cmp_kind ck = (me_cmp_kind)n->op;
        bool lt = false, rt = false;
        int lr = a2l_eval_expr(b, st, n->left, vec, &lt);
        int rr = a2l_eval_expr(b, st, n->right, vec, &rt);
        if (lr < 0 || rr < 0) return -1;
        if (!vec) {
            int lhs = (ck == ME_CMP_LT || ck == ME_CMP_LE) ? rr : lr;
            int rhs = (ck == ME_CMP_LT || ck == ME_CMP_LE) ? lr : rr;
            emit_vex3(b, 1, 0, 0, st->sz == 3 ? 1 : 0, 0, lhs, 0, rhs);
            e8(b, 0x2E); emit_modrm_rr(b, lhs, rhs); /* vucomiss/sd */
            if (lt) a2l_free_tmp(st, lr);
            if (rt) a2l_free_tmp(st, rr);
            return ck;
        }
        int dst = a2l_alloc_tmp(st);
        if (dst < 0) return -1;
        emit_vex3(b, 1, 0, 1, st->sz == 3 ? 1 : 0, lr, dst, 0, rr);
        e8(b, 0xC2); emit_modrm_rr(b, dst, rr); e8(b, (uint8_t)cmp_kind_to_avx_pred(ck));
        if (lt) a2l_free_tmp(st, lr);
        if (rt) a2l_free_tmp(st, rr);
        *out_is_tmp = true;
        return dst;
    }
    return -1;
}

static bool a2l_emit_scalar_lane(x64_buf *b, a2_loop_state *st, int idx_reg, bool indexed) {
    const pj_loop_plan *plan = st->plan;
    for (int a = 0; a < plan->n_inputs; a++) {
        if (plan->input_uniform[a]) {
            g_load_r64_disp(b, 0, 7, plan->input_vars[a] * 8);
            v_load_elem(b, st->in_reg[a], 0, st->sz, false, 0);
        } else {
            v_load_elem(b, st->in_reg[a], AVX2_IN_GPREGS[a], st->sz, indexed, idx_reg);
        }
    }
    for (int i = 0; i < plan->n_init; i++) {
        bool t = false;
        int r = a2l_eval_expr(b, st, plan->init[i].expr_node, false, &t);
        if (r < 0) return false;
        int dst = st->loc_reg[plan->init[i].local_idx];
        if (r != dst) v_fp_mov(b, dst, r, st->sz);
        if (t) a2l_free_tmp(st, r);
    }
    g_mov_r64_imm(b, 12, (uint64_t)plan->start);
    g_mov_r64_imm(b, 13, (uint64_t)plan->stop);
    g_mov_r64_imm(b, 14, (uint64_t)plan->step);
    int lbl_l = b->len;
    int j_brk = -1;
    if (plan->has_break) {
        bool t = false;
        int ck = a2l_eval_expr(b, st, plan->break_cond, false, &t);
        if (ck < 0) return false;
        int j_nobrk = -1;
        if (ck == ME_CMP_EQ) {
            e8(b, 0x0F); e8(b, 0x94); e8(b, 0xC0); /* sete al */
            e8(b, 0x0F); e8(b, 0x9B); e8(b, 0xC4); /* setnp ah */
            e8(b, 0x20); e8(b, 0xE0);              /* and al, ah */
            e8(b, 0x84); e8(b, 0xC0);              /* test al, al */
            j_nobrk = g_jcc_rel32(b, 0x04);
        } else if (ck == ME_CMP_NE) {
            e8(b, 0x0F); e8(b, 0x95); e8(b, 0xC0); /* setne al */
            e8(b, 0x0F); e8(b, 0x9A); e8(b, 0xC4); /* setp ah */
            e8(b, 0x08); e8(b, 0xE0);              /* or al, ah */
            e8(b, 0x84); e8(b, 0xC0);              /* test al, al */
            j_nobrk = g_jcc_rel32(b, 0x04);
        } else if (ck == ME_CMP_GT || ck == ME_CMP_LT) {
            j_nobrk = g_jcc_rel32(b, 0x06); /* jbe (false if <= or NaN) */
        } else {
            j_nobrk = g_jcc_rel32(b, 0x02); /* jb (false if < or NaN) */
        }
        for (int j = 0; j < plan->n_break_assign; j++) {
            bool bt = false;
            int br = a2l_eval_expr(b, st, plan->break_assign[j].expr_node, false, &bt);
            if (br < 0) return false;
            int dst = st->loc_reg[plan->break_assign[j].local_idx];
            if (br != dst) v_fp_mov(b, dst, br, st->sz);
            if (bt) a2l_free_tmp(st, br);
        }
        j_brk = g_jmp_rel32(b);
        patch_rel32(b, j_nobrk, b->len);
    }
    for (int i = 0; i < plan->n_body; i++) {
        bool t = false;
        int r = a2l_eval_expr(b, st, plan->body[i].expr_node, false, &t);
        if (r < 0) return false;
        int dst = st->loc_reg[plan->body[i].local_idx];
        if (r != dst) v_fp_mov(b, dst, r, st->sz);
        if (t) a2l_free_tmp(st, r);
    }
    g_add_r64_rr(b, 12, 14);
    g_cmp_r64_rr(b, 12, 13);
    patch_rel32(b, g_jcc_rel32(b, plan->step > 0 ? 0x0C : 0x0F), lbl_l);
    if (j_brk >= 0) patch_rel32(b, j_brk, b->len);
    bool rt = false;
    int rr = a2l_eval_expr(b, st, plan->ret_node, false, &rt);
    if (rr < 0) return false;
    v_store_elem(b, rr, 6, st->sz, indexed, idx_reg);
    if (rt) a2l_free_tmp(st, rr);
    return true;
}

static bool a2l_emit_vec_chunk(x64_buf *b, a2_loop_state *st, bool need_out_snap) {
    const pj_loop_plan *plan = st->plan;
    for (int a = 0; a < plan->n_inputs; a++) {
        if (plan->input_uniform[a]) {
            g_load_r64_disp(b, 0, 7, plan->input_vars[a] * 8);
            v_load_elem(b, st->in_reg[a], 0, st->sz, false, 0);
            v_broadcast(b, st->in_reg[a], st->in_reg[a], true, st->sz);
        } else {
            v_load_ymm_disp(b, st->in_reg[a], AVX2_IN_GPREGS[a], 0);
        }
    }
    if (plan->has_break) v_pcmpeq_allones(b, st->active_reg);
    for (int i = 0; i < plan->n_init; i++) {
        bool t = false;
        int r = a2l_eval_expr(b, st, plan->init[i].expr_node, true, &t);
        if (r < 0) return false;
        int dst = st->loc_reg[plan->init[i].local_idx];
        if (r != dst) v_fp_mov(b, dst, r, st->sz);
        if (t) a2l_free_tmp(st, r);
    }
    g_mov_r64_imm(b, 12, (uint64_t)plan->start);
    g_mov_r64_imm(b, 13, (uint64_t)plan->stop);
    g_mov_r64_imm(b, 14, (uint64_t)plan->step);
    int lbl_l = b->len;
    int j_all_done = -1;
    if (plan->has_break) {
        bool ct = false;
        int cond = a2l_eval_expr(b, st, plan->break_cond, true, &ct);
        if (cond < 0) return false;
        v_fp_and(b, cond, cond, st->active_reg, st->sz);
        v_movmsk_to_eax(b, cond, st->sz);
        g_test_rr(b, 0, 0, 0);
        int j_no_esc = g_jcc_rel32(b, 0x04);
        for (int j = 0; j < plan->n_break_assign; j++) {
            bool bt = false;
            int br = a2l_eval_expr(b, st, plan->break_assign[j].expr_node, true, &bt);
            if (br < 0) return false;
            int dst = st->loc_reg[plan->break_assign[j].local_idx];
            v_blendv(b, dst, br, dst, cond, true, st->sz);
            if (bt) a2l_free_tmp(st, br);
        }
        if (need_out_snap) {
            bool rt = false;
            int rr = a2l_eval_expr(b, st, plan->ret_node, true, &rt);
            if (rr < 0) return false;
            v_blendv(b, st->out_reg, rr, st->out_reg, cond, true, st->sz);
            if (rt) a2l_free_tmp(st, rr);
        }
        v_fp_andn(b, st->active_reg, cond, st->active_reg, st->sz);
        if (ct) a2l_free_tmp(st, cond);
        v_movmsk_to_eax(b, st->active_reg, st->sz);
        g_test_rr(b, 0, 0, 0);
        j_all_done = g_jcc_rel32(b, 0x04);
        for (int j = 0; j < plan->n_locals; j++) {
            if (plan->local_written_in_body & (1U << j)) {
                v_fp_and(b, st->loc_reg[j], st->loc_reg[j], st->active_reg, st->sz);
            }
        }
        for (int a = 0; a < plan->n_inputs; a++) {
            if (plan->input_used_in_body & (1U << a)) {
                v_fp_and(b, st->in_reg[a], st->in_reg[a], st->active_reg, st->sz);
            }
        }
        patch_rel32(b, j_no_esc, b->len);
    }
    for (int i = 0; i < plan->n_body; i++) {
        bool t = false;
        int r = a2l_eval_expr(b, st, plan->body[i].expr_node, true, &t);
        if (r < 0) return false;
        int dst = st->loc_reg[plan->body[i].local_idx];
        if (r != dst) v_fp_mov(b, dst, r, st->sz);
        if (t) a2l_free_tmp(st, r);
    }
    g_add_r64_rr(b, 12, 14);
    g_cmp_r64_rr(b, 12, 13);
    patch_rel32(b, g_jcc_rel32(b, plan->step > 0 ? 0x0C : 0x0F), lbl_l);
    if (j_all_done >= 0) patch_rel32(b, j_all_done, b->len);

    bool rt = false;
    int rr = a2l_eval_expr(b, st, plan->ret_node, true, &rt);
    if (rr < 0) return false;
    if (need_out_snap) {
        v_blendv(b, st->out_reg, rr, st->out_reg, st->active_reg, true, st->sz);
        v_store_ymm_disp(b, 6, 0, st->out_reg);
    } else {
        v_store_ymm_disp(b, 6, 0, rr);
    }
    if (rt) a2l_free_tmp(st, rr);
    return true;
}

bool dsl_menudet_try_emit_loop_simd(me_dsl_compiled_program *p, const pj_loop_plan *plan) {
    if (!p || !plan) return false;
    if (dsl_menudet_try_emit_loop_avx512(p, plan)) return true;
    if (!dsl_menudet_simd_env_enabled("ME_DSL_JIT_AVX2_FUSED") ||
        !dsl_menudet_simd_env_enabled("ME_DSL_JIT_LOOP_FUSED")) return false;
    if (!cpu_has_avx2()) return false;
    if (plan->dtype != ME_FLOAT32 && plan->dtype != ME_FLOAT64) return false;

    bool need_sign = false, need_abs = false;
    for (int i = 0; i < plan->n_nodes; i++) {
        if (plan->nodes[i].kind == PJ_LOOP_NODE_UNARY) {
            if (plan->nodes[i].op == 0) need_sign = true;
            else if (plan->nodes[i].op == 1) need_abs = true;
        }
    }

    a2_loop_state st = {0};
    st.plan = plan;
    st.is_f64 = (plan->dtype == ME_FLOAT64) ? 1 : 0;
    st.sz = st.is_f64 ? 3 : 2;
    st.active_reg = st.out_reg = st.sign_reg = st.abs_reg = -1;
    int next_r = 0;
    if (need_sign) st.sign_reg = next_r++;
    if (need_abs) st.abs_reg = next_r++;
    for (int a = 0; a < plan->n_inputs; a++) {
        if (next_r >= AVX2_MAX_YMM) return false;
        st.in_reg[a] = next_r++;
    }
    for (int j = 0; j < plan->n_locals; j++) {
        if (next_r >= AVX2_MAX_YMM) return false;
        st.loc_reg[j] = next_r++;
    }
    bool ret_is_safe_local = (plan->nodes[plan->ret_node].kind == PJ_LOOP_NODE_LOCAL) &&
                             !(plan->local_written_in_body & (1U << plan->nodes[plan->ret_node].idx));
    bool need_out_snap = plan->vectorizable && plan->has_break && (plan->local_written_in_body != 0) &&
                         !ret_is_safe_local;
    if (plan->vectorizable && plan->has_break) {
        if (next_r >= AVX2_MAX_YMM) return false;
        st.active_reg = next_r++;
    }
    if (need_out_snap) {
        if (next_r >= AVX2_MAX_YMM) return false;
        st.out_reg = next_r++;
    }
    int max_lit = (AVX2_MAX_YMM - next_r >= 7) ? 2 : (AVX2_MAX_YMM - next_r >= 5) ? 1 : 0;
    for (int i = 0; i < plan->n_nodes && st.n_lit_hoist < max_lit; i++) {
        if (plan->nodes[i].kind != PJ_LOOP_NODE_LITERAL) continue;
        uint64_t bits = plan->nodes[i].lit_bits;
        bool seen = false;
        for (int k = 0; k < st.n_lit_hoist; k++) if (st.lit_vals[k] == bits) seen = true;
        if (!seen) { st.lit_vals[st.n_lit_hoist] = bits; st.lit_regs[st.n_lit_hoist++] = next_r++; }
    }
    if (AVX2_MAX_YMM - next_r < 3) return false;
    st.tmp_pool_mask = ((1U << AVX2_MAX_YMM) - 1U) & ~((1U << next_r) - 1U);

    int lanes = st.is_f64 ? 4 : 8;
    int elem_bytes = st.is_f64 ? 8 : 4;

    x64_buf b = {0};
    g_push(&b, 5); g_push(&b, 3); g_push(&b, 12); g_push(&b, 13); g_push(&b, 14); g_push(&b, 15);
#if defined(_WIN32) || defined(_WIN64)
    g_push(&b, 7); g_push(&b, 6);
    g_sub_r64_imm(&b, 4, 160);
    for (int xr = 6; xr < 16; xr++) {
        emit_vex3(&b, 1, 0, 0, 2, 0, xr, 0, 4);
        e8(&b, 0x7F); emit_modrm_disp(&b, xr, 4, (xr - 6) * 16);
    }
    g_mov_rr(&b, 7, 1); g_mov_rr(&b, 6, 2); g_mov_rr(&b, 2, 8);
#endif
    g_test_rr(&b, 1, 2, 2);
    int j_neg = g_jcc_rel32(&b, 0x0C);
    int j_zero = g_jcc_rel32(&b, 0x04);
    g_load_r64_disp(&b, 5, 7, p->n_inputs * 8);
    g_test_rr(&b, 1, 5, 5);
    int j_masked = g_jcc_rel32(&b, 0x05);

    for (int a = 0; a < plan->n_inputs; a++) {
        if (!plan->input_uniform[a]) g_load_r64_disp(&b, AVX2_IN_GPREGS[a], 7, plan->input_vars[a] * 8);
    }
    if (st.sign_reg >= 0) {
        v_load_lit_to_reg(&b, st.sign_reg, st.is_f64 ? UINT64_C(0x8000000000000000) : UINT64_C(0x80000000), true, st.sz);
        if (plan->vectorizable) v_broadcast(&b, st.sign_reg, st.sign_reg, true, st.sz);
    }
    if (st.abs_reg >= 0) {
        v_load_lit_to_reg(&b, st.abs_reg, st.is_f64 ? UINT64_C(0x7FFFFFFFFFFFFFFF) : UINT64_C(0x7FFFFFFF), true, st.sz);
        if (plan->vectorizable) v_broadcast(&b, st.abs_reg, st.abs_reg, true, st.sz);
    }
    for (int k = 0; k < st.n_lit_hoist; k++) {
        v_load_lit_to_reg(&b, st.lit_regs[k], st.lit_vals[k], true, st.sz);
        if (plan->vectorizable) v_broadcast(&b, st.lit_regs[k], st.lit_regs[k], true, st.sz);
    }

    if (plan->vectorizable) {
        g_cmp_r64_imm(&b, 2, lanes);
        int j_skip_v = g_jcc_rel32(&b, 0x0C);
        int lbl_v = b.len;
        if (!a2l_emit_vec_chunk(&b, &st, need_out_snap)) return false;
        for (int a = 0; a < plan->n_inputs; a++) {
            if (!plan->input_uniform[a]) g_add_r64_imm(&b, AVX2_IN_GPREGS[a], lanes * elem_bytes);
        }
        g_add_r64_imm(&b, 6, 32);
        g_sub_r64_imm(&b, 2, lanes);
        g_cmp_r64_imm(&b, 2, lanes);
        patch_rel32(&b, g_jcc_rel32(&b, 0x0D), lbl_v);
        patch_rel32(&b, j_skip_v, b.len);
    }

    g_test_rr(&b, 1, 2, 2);
    int j_skip_sc = g_jcc_rel32(&b, 0x0E);
    int lbl_sc = b.len;
    if (!a2l_emit_scalar_lane(&b, &st, 0, false)) return false;
    for (int a = 0; a < plan->n_inputs; a++) {
        if (!plan->input_uniform[a]) g_add_r64_imm(&b, AVX2_IN_GPREGS[a], elem_bytes);
    }
    g_add_r64_imm(&b, 6, elem_bytes);
    g_sub_r64_imm(&b, 2, 1);
    patch_rel32(&b, g_jcc_rel32(&b, 0x05), lbl_sc);

    int lbl_done = b.len;
    patch_rel32(&b, j_zero, lbl_done);
    patch_rel32(&b, j_skip_sc, lbl_done);
    g_mov_r32_imm(&b, 0, 0);
    int j_epi1 = g_jmp_rel32(&b);

    patch_rel32(&b, j_neg, b.len);
    e8(&b, 0xB8); e32(&b, 0xFFFFFFFFU);
    int j_epi2 = g_jmp_rel32(&b);

    patch_rel32(&b, j_masked, b.len);
    for (int a = 0; a < plan->n_inputs; a++) {
        if (!plan->input_uniform[a]) g_load_r64_disp(&b, AVX2_IN_GPREGS[a], 7, plan->input_vars[a] * 8);
    }
    if (st.sign_reg >= 0) v_load_lit_to_reg(&b, st.sign_reg, st.is_f64 ? UINT64_C(0x8000000000000000) : UINT64_C(0x80000000), true, st.sz);
    if (st.abs_reg >= 0) v_load_lit_to_reg(&b, st.abs_reg, st.is_f64 ? UINT64_C(0x7FFFFFFFFFFFFFFF) : UINT64_C(0x7FFFFFFF), true, st.sz);
    for (int k = 0; k < st.n_lit_hoist; k++) v_load_lit_to_reg(&b, st.lit_regs[k], st.lit_vals[k], true, st.sz);
    g_mov_r64_imm(&b, 11, 0);
    int lbl_ml = b.len;
    g_load_u8_sib(&b, 0, 5, 11);
    g_test_rr(&b, 0, 0, 0);
    int j_mskip = g_jcc_rel32(&b, 0x04);
    if (!a2l_emit_scalar_lane(&b, &st, 11, true)) return false;
    patch_rel32(&b, j_mskip, b.len);
    g_add_r64_imm(&b, 11, 1);
    g_cmp_r64_rr(&b, 11, 2);
    patch_rel32(&b, g_jcc_rel32(&b, 0x0C), lbl_ml);
    g_mov_r32_imm(&b, 0, 0);

    int lbl_epi = b.len;
    patch_rel32(&b, j_epi1, lbl_epi);
    patch_rel32(&b, j_epi2, lbl_epi);
    e8(&b, 0xC5); e8(&b, 0xF8); e8(&b, 0x77);
#if defined(_WIN32) || defined(_WIN64)
    for (int xr = 6; xr < 16; xr++) {
        emit_vex3(&b, 1, 0, 0, 2, 0, xr, 0, 4);
        e8(&b, 0x6F); emit_modrm_disp(&b, xr, 4, (xr - 6) * 16);
    }
    g_add_r64_imm(&b, 4, 160);
    g_pop(&b, 6); g_pop(&b, 7);
#endif
    g_pop(&b, 15); g_pop(&b, 14); g_pop(&b, 13); g_pop(&b, 12); g_pop(&b, 3); g_pop(&b, 5);
    e8(&b, 0xC3);

    if (b.overflow) return false;
    size_t code_bytes = (size_t)b.len, alloc_size = 0;
    void *mem = alloc_exec_mem(b.buf, code_bytes, &alloc_size);
    if (!mem) return false;

    p->jit_simd_mem = mem;
    p->jit_simd_mem_size = alloc_size;
    p->jit_simd_fn = (me_dsl_jit_kernel_fn)mem;
    p->jit_kernel_fn = p->jit_simd_fn;
    dsl_tracef("menudet jit avx2 loop fused: dtype=%s vec=%d locals=%d nodes=%d bytes=%zu",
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
    if (mem && size > 0) {
#if defined(_WIN32) || defined(_WIN64)
        VirtualFree(mem, 0, MEM_RELEASE);
#else
        munmap(mem, size);
#endif
    }
}

void dsl_menudet_simd_free(me_dsl_compiled_program *p) {
    if (!p) return;
    dsl_menudet_fused_plan_free(p);
    if (p->jit_simd_mem && p->jit_simd_mem_size > 0) {
#if defined(_WIN32) || defined(_WIN64)
        VirtualFree(p->jit_simd_mem, 0, MEM_RELEASE);
#else
        munmap(p->jit_simd_mem, p->jit_simd_mem_size);
#endif
    }
    p->jit_simd_mem = NULL;
    p->jit_simd_mem_size = 0;
    p->jit_simd_fn = NULL;
}

#endif
