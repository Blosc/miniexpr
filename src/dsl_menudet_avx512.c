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

#define A512_MAX_BYTES 16384
#define A512_MAX_ARRAY_INPUTS 8

/* On Win64, zmm6..zmm15 are callee-saved (lower 128b). Restricting to the 22
 * caller-saved ZMMs eliminates all XMM save/restore overhead. */
#if defined(_WIN32) || defined(_WIN64)
#define A512_POOL_SIZE 22
static const uint8_t A512_ZMM_POOL[A512_POOL_SIZE] = {
    0, 1, 2, 3, 4, 5,
    16, 17, 18, 19, 20, 21, 22, 23,
    24, 25, 26, 27, 28, 29, 30, 31
};
#else
#define A512_POOL_SIZE 32
static const uint8_t A512_ZMM_POOL[A512_POOL_SIZE] = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
};
#endif

static const uint8_t A512_IN_GPREGS[A512_MAX_ARRAY_INPUTS] = {
    8, 9, 10, 3, 12, 13, 14, 15 /* r8, r9, r10, rbx, r12, r13, r14, r15 */
};

static bool cpu_has_avx512(void) {
    static int cached = -1;
    if (cached >= 0) return cached != 0;
#if defined(_MSC_VER)
    int info[4] = {0};
    __cpuid(info, 0);
    if (info[0] < 7) { cached = 0; return false; }
    __cpuid(info, 1);
    if (((info[2] >> 27) & 3) != 3) { cached = 0; return false; } /* OSXSAVE + AVX */
    unsigned long long xcr0 = _xgetbv(0);
    if ((xcr0 & 0xE6ULL) != 0xE6ULL) { cached = 0; return false; } /* XMM+YMM+opmask+ZMM_Hi256+Hi16_ZMM */
    __cpuidex(info, 7, 0);
    unsigned int need = (1U << 16) | (1U << 17) | (1U << 30) | (1U << 31); /* F|DQ|BW|VL */
    cached = (((unsigned int)info[1] & need) == need) ? 1 : 0;
    return cached != 0;
#elif defined(__GNUC__) || defined(__clang__)
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) { cached = 0; return false; }
    if (((ecx >> 27) & 3U) != 3U) { cached = 0; return false; }
    unsigned int lo = 0, hi = 0;
    __asm__ __volatile__("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    if ((lo & 0xE6U) != 0xE6U) { cached = 0; return false; }
    if (!__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) { cached = 0; return false; }
    unsigned int need = (1U << 16) | (1U << 17) | (1U << 30) | (1U << 31); /* F|DQ|BW|VL */
    cached = ((ebx & need) == need) ? 1 : 0;
    return cached != 0;
#else
    cached = 0;
    return false;
#endif
}

typedef struct {
    uint8_t buf[A512_MAX_BYTES];
    int len;
    bool overflow;
} z64_buf;

static inline void z8(z64_buf *b, uint8_t v) {
    if (b->len >= A512_MAX_BYTES) { b->overflow = true; return; }
    b->buf[b->len++] = v;
}
static inline void z32(z64_buf *b, uint32_t v) {
    z8(b, (uint8_t)(v & 0xFFU));
    z8(b, (uint8_t)((v >> 8) & 0xFFU));
    z8(b, (uint8_t)((v >> 16) & 0xFFU));
    z8(b, (uint8_t)((v >> 24) & 0xFFU));
}
static inline void z64(z64_buf *b, uint64_t v) {
    z32(b, (uint32_t)(v & 0xFFFFFFFFU));
    z32(b, (uint32_t)(v >> 32));
}
static inline void zpatch_rel32(z64_buf *b, int pos, int target) {
    if (pos < 0 || pos + 4 > b->len || b->overflow) return;
    int32_t rel = (int32_t)(target - (pos + 4));
    memcpy(b->buf + pos, &rel, 4);
}

static inline void zrex(z64_buf *b, int W, int R, int X, int B) {
    uint8_t rex = (uint8_t)(0x40U | (W ? 8U : 0U) | ((R >> 3) << 2) |
                            ((X >> 3) << 1) | (B >> 3));
    if (rex != 0x40U) z8(b, rex);
}

/* EVEX reg-reg: EVEX.X encodes bit 4 of rm! */
static inline void zevex_rr(z64_buf *b, int mm, int W, int LL, int pp,
                            int z, int aaa, int vvvv, int reg, int rm) {
    int R = ((reg >> 3) & 1) ^ 1;
    int R2 = ((reg >> 4) & 1) ^ 1;
    int B = ((rm >> 3) & 1) ^ 1;
    int X = ((rm >> 4) & 1) ^ 1;
    int V2 = ((vvvv >> 4) & 1) ^ 1;
    z8(b, 0x62);
    z8(b, (uint8_t)((R << 7) | (X << 6) | (B << 5) | (R2 << 4) | (mm & 7)));
    z8(b, (uint8_t)(((W & 1) << 7) | (((vvvv & 0xF) ^ 0xF) << 3) | 4 | (pp & 3)));
    z8(b, (uint8_t)(((z & 1) << 7) | ((LL & 3) << 5) | (V2 << 3) | (aaa & 7)));
}

/* EVEX mem [base + disp]: EVEX.X encodes bit 3 of idx (0 here). */
static inline void zevex_mem(z64_buf *b, int mm, int W, int LL, int pp,
                             int z, int aaa, int vvvv, int reg, int base) {
    int R = ((reg >> 3) & 1) ^ 1;
    int R2 = ((reg >> 4) & 1) ^ 1;
    int B = ((base >> 3) & 1) ^ 1;
    int X = 1; /* no index */
    int V2 = ((vvvv >> 4) & 1) ^ 1;
    z8(b, 0x62);
    z8(b, (uint8_t)((R << 7) | (X << 6) | (B << 5) | (R2 << 4) | (mm & 7)));
    z8(b, (uint8_t)(((W & 1) << 7) | (((vvvv & 0xF) ^ 0xF) << 3) | 4 | (pp & 3)));
    z8(b, (uint8_t)(((z & 1) << 7) | ((LL & 3) << 5) | (V2 << 3) | (aaa & 7)));
}

static inline void zmodrm_rr(z64_buf *b, int reg, int rm) {
    z8(b, (uint8_t)(0xC0U | ((reg & 7) << 3) | (rm & 7)));
}

static void zmodrm_evex_disp(z64_buf *b, int reg, int base, int32_t disp, int scale_n) {
    int r = (reg & 7) << 3;
    int b3 = base & 7;
    if (disp == 0 && b3 != 5) {
        z8(b, (uint8_t)(r | b3));
        if (b3 == 4) z8(b, 0x24);
    } else if (scale_n > 0 && (disp % scale_n) == 0 &&
               (disp / scale_n) >= -128 && (disp / scale_n) <= 127) {
        z8(b, (uint8_t)(0x40U | r | b3));
        if (b3 == 4) z8(b, 0x24);
        z8(b, (uint8_t)(int8_t)(disp / scale_n));
    } else {
        z8(b, (uint8_t)(0x80U | r | b3));
        if (b3 == 4) z8(b, 0x24);
        z32(b, (uint32_t)disp);
    }
}

static void zmodrm_disp(z64_buf *b, int reg, int base, int32_t disp) {
    zmodrm_evex_disp(b, reg, base, disp, 1);
}

static void zmodrm_sib(z64_buf *b, int reg, int base, int idx, int scale_bits) {
    int r = (reg & 7) << 3;
    int b3 = base & 7;
    uint8_t sib = (uint8_t)((scale_bits << 6) | ((idx & 7) << 3) | b3);
    if (b3 == 5) {
        z8(b, (uint8_t)(0x44U | r));
        z8(b, sib);
        z8(b, 0x00);
    } else {
        z8(b, (uint8_t)(0x04U | r));
        z8(b, sib);
    }
}

/* GP helpers */
static void zg_push(z64_buf *b, int r) { if (r >= 8) z8(b, 0x41); z8(b, (uint8_t)(0x50 + (r & 7))); }
static void zg_pop(z64_buf *b, int r)  { if (r >= 8) z8(b, 0x41); z8(b, (uint8_t)(0x58 + (r & 7))); }
static void zg_mov_rr(z64_buf *b, int dst, int src) { zrex(b, 1, src, 0, dst); z8(b, 0x89); zmodrm_rr(b, src, dst); }
static void zg_mov_r64_imm(z64_buf *b, int dst, uint64_t val) {
    if (val == 0) { zrex(b, 0, dst, 0, dst); z8(b, 0x31); zmodrm_rr(b, dst, dst); }
    else if (val <= 0xFFFFFFFFULL) { zrex(b, 0, 0, 0, dst); z8(b, (uint8_t)(0xB8 + (dst & 7))); z32(b, (uint32_t)val); }
    else { zrex(b, 1, 0, 0, dst); z8(b, (uint8_t)(0xB8 + (dst & 7))); z64(b, val); }
}
static void zg_mov_r32_imm(z64_buf *b, int dst, uint32_t val) {
    if (val == 0) { zrex(b, 0, dst, 0, dst); z8(b, 0x31); zmodrm_rr(b, dst, dst); }
    else { zrex(b, 0, 0, 0, dst); z8(b, (uint8_t)(0xB8 + (dst & 7))); z32(b, val); }
}
static void zg_load_r64_disp(z64_buf *b, int dst, int base, int32_t disp) {
    zrex(b, 1, dst, 0, base); z8(b, 0x8B); zmodrm_disp(b, dst, base, disp);
}
static void zg_load_u8_sib(z64_buf *b, int dst, int base, int idx) {
    zrex(b, 0, dst, idx, base); z8(b, 0x0F); z8(b, 0xB6); zmodrm_sib(b, dst, base, idx, 0);
}
static void zg_store_u8_disp(z64_buf *b, int base, int32_t disp, int src) {
    if (src >= 4 || base >= 8) zrex(b, 0, src, 0, base);
    z8(b, 0x88); zmodrm_disp(b, src, base, disp);
}
static void zg_store_u8_sib(z64_buf *b, int base, int idx, int src) {
    if (src >= 4 || idx >= 8 || base >= 8) zrex(b, 0, src, idx, base);
    z8(b, 0x88); zmodrm_sib(b, src, base, idx, 0);
}
static void zg_add_r64_imm(z64_buf *b, int dst, int32_t imm) {
    zrex(b, 1, 0, 0, dst);
    if (imm >= -128 && imm <= 127) { z8(b, 0x83); zmodrm_rr(b, 0, dst); z8(b, (uint8_t)(int8_t)imm); }
    else { z8(b, 0x81); zmodrm_rr(b, 0, dst); z32(b, (uint32_t)imm); }
}
static void zg_sub_r64_imm(z64_buf *b, int dst, int32_t imm) {
    zrex(b, 1, 0, 0, dst);
    if (imm >= -128 && imm <= 127) { z8(b, 0x83); zmodrm_rr(b, 5, dst); z8(b, (uint8_t)(int8_t)imm); }
    else { z8(b, 0x81); zmodrm_rr(b, 5, dst); z32(b, (uint32_t)imm); }
}
static void zg_cmp_r64_imm(z64_buf *b, int r, int32_t imm) {
    zrex(b, 1, 0, 0, r);
    if (imm >= -128 && imm <= 127) { z8(b, 0x83); zmodrm_rr(b, 7, r); z8(b, (uint8_t)(int8_t)imm); }
    else { z8(b, 0x81); zmodrm_rr(b, 7, r); z32(b, (uint32_t)imm); }
}
static void zg_cmp_r64_rr(z64_buf *b, int r1, int r2) { zrex(b, 1, r2, 0, r1); z8(b, 0x39); zmodrm_rr(b, r2, r1); }
static void zg_test_rr(z64_buf *b, int W, int r1, int r2) { zrex(b, W, r2, 0, r1); z8(b, 0x85); zmodrm_rr(b, r2, r1); }
static int zg_jcc_rel32(z64_buf *b, uint8_t cc) { z8(b, 0x0F); z8(b, (uint8_t)(0x80U + cc)); int p = b->len; z32(b, 0); return p; }
static int zg_jmp_rel32(z64_buf *b) { z8(b, 0xE9); int p = b->len; z32(b, 0); return p; }

/* EVEX Vector helpers */
static void zv_load_zmm(z64_buf *b, int dst, int base, int32_t disp, int sz) {
    int W = (sz == 3) ? 1 : 0;
    zevex_mem(b, 1, W, 2, 2, 0, 0, 0, dst, base); /* vmovdqu32/64 zmm, [base+disp] */
    z8(b, 0x6F);
    zmodrm_evex_disp(b, dst, base, disp, 64);
}
static void zv_store_zmm(z64_buf *b, int base, int32_t disp, int src, int sz) {
    int W = (sz == 3) ? 1 : 0;
    zevex_mem(b, 1, W, 2, 2, 0, 0, 0, src, base); /* vmovdqu32/64 [base+disp], zmm */
    z8(b, 0x7F);
    zmodrm_evex_disp(b, src, base, disp, 64);
}
static void zv_load_elem(z64_buf *b, int dst, int base, int sz, bool indexed, int idx) {
    if (sz == 0) {
        zrex(b, 0, 0, indexed ? idx : 0, base); z8(b, 0x0F); z8(b, 0xB6);
        if (indexed) zmodrm_sib(b, 0, base, idx, 0); else zmodrm_disp(b, 0, base, 0);
        zevex_rr(b, 1, 0, 0, 1, 0, 0, 0, dst, 0); z8(b, 0x6E); zmodrm_rr(b, dst, 0);
    } else if (sz == 1) {
        zrex(b, 0, 0, indexed ? idx : 0, base); z8(b, 0x0F); z8(b, 0xB7);
        if (indexed) zmodrm_sib(b, 0, base, idx, 1); else zmodrm_disp(b, 0, base, 0);
        zevex_rr(b, 1, 0, 0, 1, 0, 0, 0, dst, 0); z8(b, 0x6E); zmodrm_rr(b, dst, 0);
    } else if (sz == 2) {
        /* vmovss dst, [base...] via EVEX (supports zmm16..31) */
        z8(b, 0x62);
        int R = ((dst >> 3) & 1) ^ 1, R2 = ((dst >> 4) & 1) ^ 1;
        int B = ((base >> 3) & 1) ^ 1, X = indexed ? (((idx >> 3) & 1) ^ 1) : 1;
        z8(b, (uint8_t)((R << 7) | (X << 6) | (B << 5) | (R2 << 4) | 1));
        z8(b, 0x7E); /* W=0, vvvv=1111, 1, pp=2 (F3) */
        z8(b, 0x08); /* z=0, LL=0, V'=1, aaa=0 */
        z8(b, 0x10);
        if (indexed) zmodrm_sib(b, dst, base, idx, 2); else zmodrm_disp(b, dst, base, 0);
    } else {
        z8(b, 0x62);
        int R = ((dst >> 3) & 1) ^ 1, R2 = ((dst >> 4) & 1) ^ 1;
        int B = ((base >> 3) & 1) ^ 1, X = indexed ? (((idx >> 3) & 1) ^ 1) : 1;
        z8(b, (uint8_t)((R << 7) | (X << 6) | (B << 5) | (R2 << 4) | 1));
        z8(b, 0xFF); /* W=1, vvvv=1111, 1, pp=3 (F2) */
        z8(b, 0x08);
        z8(b, 0x10);
        if (indexed) zmodrm_sib(b, dst, base, idx, 3); else zmodrm_disp(b, dst, base, 0);
    }
}
static void zv_store_elem(z64_buf *b, int src, int base, int sz, bool indexed, int idx) {
    if (sz == 0 || sz == 1) {
        zevex_rr(b, 1, 0, 0, 1, 0, 0, 0, src, 0); z8(b, 0x7E); zmodrm_rr(b, src, 0);
        if (sz == 1) z8(b, 0x66);
        zrex(b, 0, 0, indexed ? idx : 0, base); z8(b, sz == 0 ? 0x88 : 0x89);
        if (indexed) zmodrm_sib(b, 0, base, idx, sz); else zmodrm_disp(b, 0, base, 0);
    } else if (sz == 2) {
        z8(b, 0x62);
        int R = ((src >> 3) & 1) ^ 1, R2 = ((src >> 4) & 1) ^ 1;
        int B = ((base >> 3) & 1) ^ 1, X = indexed ? (((idx >> 3) & 1) ^ 1) : 1;
        z8(b, (uint8_t)((R << 7) | (X << 6) | (B << 5) | (R2 << 4) | 1));
        z8(b, 0x7E); z8(b, 0x08); z8(b, 0x11);
        if (indexed) zmodrm_sib(b, src, base, idx, 2); else zmodrm_disp(b, src, base, 0);
    } else {
        z8(b, 0x62);
        int R = ((src >> 3) & 1) ^ 1, R2 = ((src >> 4) & 1) ^ 1;
        int B = ((base >> 3) & 1) ^ 1, X = indexed ? (((idx >> 3) & 1) ^ 1) : 1;
        z8(b, (uint8_t)((R << 7) | (X << 6) | (B << 5) | (R2 << 4) | 1));
        z8(b, 0xFF); z8(b, 0x08); z8(b, 0x11);
        if (indexed) zmodrm_sib(b, src, base, idx, 3); else zmodrm_disp(b, src, base, 0);
    }
}
static void zv_load_lit(z64_buf *b, int dst, uint64_t bits, int sz) {
    if (sz == 3) {
        zg_mov_r64_imm(b, 0, bits);
        zevex_rr(b, 1, 1, 0, 1, 0, 0, 0, dst, 0); /* vmovq xmm, rax */
        z8(b, 0x6E); zmodrm_rr(b, dst, 0);
    } else {
        zg_mov_r32_imm(b, 0, (uint32_t)bits);
        zevex_rr(b, 1, 0, 0, 1, 0, 0, 0, dst, 0); /* vmovd xmm, eax */
        z8(b, 0x6E); zmodrm_rr(b, dst, 0);
    }
}
static void zv_broadcast(z64_buf *b, int dst, int src, bool is_float, int sz) {
    if (is_float) {
        zevex_rr(b, 2, sz == 3 ? 1 : 0, 2, 1, 0, 0, 0, dst, src);
        z8(b, sz == 3 ? 0x19 : 0x18); zmodrm_rr(b, dst, src);
    } else {
        uint8_t opc = (sz == 0) ? 0x78 : (sz == 1) ? 0x79 : (sz == 2) ? 0x58 : 0x59;
        zevex_rr(b, 2, sz == 3 ? 1 : 0, 2, 1, 0, 0, 0, dst, src);
        z8(b, opc); zmodrm_rr(b, dst, src);
    }
}
static void zv_fp_bin(z64_buf *b, int op, int dst, int vn, int vm, int sz, bool vec) {
    uint8_t opc = (op == 0) ? 0x58 : (op == 1) ? 0x5C : (op == 2) ? 0x59 : 0x5E;
    int W = (sz == 3) ? 1 : 0;
    int pp = vec ? (sz == 3 ? 1 : 0) : (sz == 3 ? 3 : 2);
    zevex_rr(b, 1, W, vec ? 2 : 0, pp, 0, 0, vn, dst, vm);
    z8(b, opc); zmodrm_rr(b, dst, vm);
}
static void zv_fp_xor(z64_buf *b, int dst, int vn, int vm, int sz) {
    zevex_rr(b, 1, sz == 3 ? 1 : 0, 2, sz == 3 ? 1 : 0, 0, 0, vn, dst, vm);
    z8(b, 0x57); zmodrm_rr(b, dst, vm); /* vxorps/pd (AVX512DQ) */
}
static void zv_fp_and(z64_buf *b, int dst, int vn, int vm, int sz) {
    zevex_rr(b, 1, sz == 3 ? 1 : 0, 2, sz == 3 ? 1 : 0, 0, 0, vn, dst, vm);
    z8(b, 0x54); zmodrm_rr(b, dst, vm); /* vandps/pd (AVX512DQ) */
}
static void zv_fp_sqrt(z64_buf *b, int dst, int vn, int sz, bool vec) {
    int W = (sz == 3) ? 1 : 0;
    int pp = vec ? (sz == 3 ? 1 : 0) : (sz == 3 ? 3 : 2);
    zevex_rr(b, 1, W, vec ? 2 : 0, pp, 0, 0, vec ? 0 : vn, dst, vn);
    z8(b, 0x51); zmodrm_rr(b, dst, vn);
}
static void zv_pxor(z64_buf *b, int dst, int vn, int vm, int sz) {
    zevex_rr(b, 1, sz == 3 ? 1 : 0, 2, 1, 0, 0, vn, dst, vm); /* vpxord/q */
    z8(b, 0xEF); zmodrm_rr(b, dst, vm);
}
static void zv_int_bin(z64_buf *b, int op, int dst, int vn, int vm, int sz) {
    int W = (sz == 3) ? 1 : 0;
    if (op == 0) {
        uint8_t opc = (sz == 0) ? 0xFC : (sz == 1) ? 0xFD : (sz == 2) ? 0xFE : 0xD4;
        zevex_rr(b, 1, W, 2, 1, 0, 0, vn, dst, vm); z8(b, opc); zmodrm_rr(b, dst, vm);
    } else if (op == 1) {
        uint8_t opc = (sz == 0) ? 0xF8 : (sz == 1) ? 0xF9 : (sz == 2) ? 0xFA : 0xFB;
        zevex_rr(b, 1, W, 2, 1, 0, 0, vn, dst, vm); z8(b, opc); zmodrm_rr(b, dst, vm);
    } else if (op == 2 && sz == 1) {
        zevex_rr(b, 1, 0, 2, 1, 0, 0, vn, dst, vm); z8(b, 0xD5); zmodrm_rr(b, dst, vm); /* vpmullw */
    } else if (op == 2 && (sz == 2 || sz == 3)) {
        zevex_rr(b, 2, W, 2, 1, 0, 0, vn, dst, vm); z8(b, 0x40); zmodrm_rr(b, dst, vm); /* vpmulld / vpmullq */
    } else if (op == 4) {
        zevex_rr(b, 1, W, 2, 1, 0, 0, vn, dst, vm); z8(b, 0xDB); zmodrm_rr(b, dst, vm); /* vpandd/q */
    } else if (op == 5) {
        zevex_rr(b, 1, W, 2, 1, 0, 0, vn, dst, vm); z8(b, 0xEB); zmodrm_rr(b, dst, vm); /* vpord/q */
    } else if (op == 6) {
        zv_pxor(b, dst, vn, vm, sz);
    }
}
static void zv_int_shift_imm(z64_buf *b, int op, int dst, int vn, int sz, uint8_t shift, bool is_unsigned) {
    /* vpsraq uses opcode 0x72 /4 W=1 (unlike vpsllq/vpsrlq which use 0x73 W=1). */
    uint8_t opc = (sz == 1) ? 0x71 : (sz == 2 || (sz == 3 && op == 8 && !is_unsigned)) ? 0x72 : 0x73;
    int ext = (op == 7) ? 6 : (is_unsigned ? 2 : 4);
    zevex_rr(b, 1, sz == 3 ? 1 : 0, 2, 1, 0, 0, dst, ext, vn);
    z8(b, opc); zmodrm_rr(b, ext, vn); z8(b, shift);
}
static void zv_allones(z64_buf *b, int dst) {
    /* vpternlogd dst, dst, dst, 0xFF */
    zevex_rr(b, 3, 0, 2, 1, 0, 0, dst, dst, dst);
    z8(b, 0x25); zmodrm_rr(b, dst, dst); z8(b, 0xFF);
}
static void zv_cmp_to_k1(z64_buf *b, int kind, int va, int vb, bool is_float, int sz, bool is_unsigned, bool vec) {
    if (is_float) {
        uint8_t pred;
        switch ((me_cmp_kind)kind) {
            case ME_CMP_EQ: pred = 0x00; break; /* EQ_OQ */
            case ME_CMP_NE: pred = 0x04; break; /* NEQ_UQ */
            case ME_CMP_LT: pred = 0x11; break; /* LT_OQ */
            case ME_CMP_LE: pred = 0x12; break; /* LE_OQ */
            case ME_CMP_GT: pred = 0x1E; break; /* GT_OQ */
            case ME_CMP_GE: pred = 0x1D; break; /* GE_OQ */
            default: pred = 0x00; break;
        }
        int W = (sz == 3) ? 1 : 0;
        int pp = vec ? (sz == 3 ? 1 : 0) : (sz == 3 ? 3 : 2);
        zevex_rr(b, 1, W, vec ? 2 : 0, pp, 0, 0, va, 1 /* k1 */, vb);
        z8(b, 0xC2); zmodrm_rr(b, 1, vb); z8(b, pred);
    } else {
        uint8_t pred;
        switch ((me_cmp_kind)kind) {
            case ME_CMP_EQ: pred = 0; break;
            case ME_CMP_LT: pred = 1; break;
            case ME_CMP_LE: pred = 2; break;
            case ME_CMP_NE: pred = 4; break;
            case ME_CMP_GE: pred = 5; break;
            case ME_CMP_GT: pred = 6; break;
            default: pred = 0; break;
        }
        int W = (sz == 1 || sz == 3) ? 1 : 0;
        uint8_t opc = (sz <= 1) ? (is_unsigned ? 0x3E : 0x3F) : (is_unsigned ? 0x1E : 0x1F);
        zevex_rr(b, 3, W, 2, 1, 0, 0, va, 1 /* k1 */, vb);
        z8(b, opc); zmodrm_rr(b, 1, vb); z8(b, pred);
    }
}
static void zv_blendm(z64_buf *b, int dst, int vt, int vf, bool is_float, int sz) {
    /* EVEX k1: dst = k1 ? vt : vf (vvvv=vf, rm=vt) */
    if (is_float) {
        zevex_rr(b, 2, sz == 3 ? 1 : 0, 2, 1, 0, 1 /* k1 */, vf, dst, vt);
        z8(b, 0x65); /* vblendmps/pd */
    } else {
        int W = (sz == 1 || sz == 3) ? 1 : 0;
        zevex_rr(b, 2, W, 2, 1, 0, 1 /* k1 */, vf, dst, vt);
        z8(b, (sz <= 1) ? 0x66 : 0x64); /* vpblendmb/w / vpblendmd/q */
    }
    zmodrm_rr(b, dst, vt);
}
static void zv_store_k1_bools(z64_buf *b, int tmp, int ones_byte_reg, int out_ptr, int32_t disp, int lanes) {
    int LL = (lanes == 64) ? 2 : (lanes == 32) ? 1 : 0;
    /* vmovdqu8 tmp{k1}{z}, ones_byte_reg */
    zevex_rr(b, 1, 0, LL, 3, 1 /* z */, 1 /* k1 */, 0, tmp, ones_byte_reg);
    z8(b, 0x6F); zmodrm_rr(b, tmp, ones_byte_reg);
    if (lanes == 64) {
        zevex_mem(b, 1, 0, 2, 2, 0, 0, 0, tmp, out_ptr);
        z8(b, 0x7F); zmodrm_evex_disp(b, tmp, out_ptr, disp, 64);
    } else if (lanes == 32) {
        zevex_mem(b, 1, 0, 1, 2, 0, 0, 0, tmp, out_ptr);
        z8(b, 0x7F); zmodrm_evex_disp(b, tmp, out_ptr, disp, 32);
    } else if (lanes == 16) {
        zevex_mem(b, 1, 0, 0, 2, 0, 0, 0, tmp, out_ptr);
        z8(b, 0x7F); zmodrm_evex_disp(b, tmp, out_ptr, disp, 16);
    } else { /* 8 lanes -> vmovq [out_ptr+disp], tmp_x */
        zevex_mem(b, 1, 1, 0, 1, 0, 0, 0, tmp, out_ptr);
        z8(b, 0xD6); zmodrm_evex_disp(b, tmp, out_ptr, disp, 8);
    }
}
static void zv_store_k1_scalar_bool(z64_buf *b, int out_ptr, bool indexed, int idx) {
    /* kmovw eax, k1 (VEX.L0.0F.W0 93 /r) */
    z8(b, 0xC5); z8(b, 0xF8); z8(b, 0x93); z8(b, 0xC1);
    z8(b, 0x24); z8(b, 0x01); /* and al, 1 */
    if (indexed) zg_store_u8_sib(b, out_ptr, idx, 0);
    else zg_store_u8_disp(b, out_ptr, 0, 0);
}
static bool z_uniform_int_to_fp(z64_buf *b, int dst, int gp_ptr, me_dtype src, int is_f64) {
    int wide = 0;
    switch (src) {
        case ME_BOOL:
        case ME_UINT8:  zrex(b, 0, 0, 0, gp_ptr); z8(b, 0x0F); z8(b, 0xB6); zmodrm_disp(b, 0, gp_ptr, 0); break;
        case ME_INT8:   zrex(b, 0, 0, 0, gp_ptr); z8(b, 0x0F); z8(b, 0xBE); zmodrm_disp(b, 0, gp_ptr, 0); break;
        case ME_UINT16: zrex(b, 0, 0, 0, gp_ptr); z8(b, 0x0F); z8(b, 0xB7); zmodrm_disp(b, 0, gp_ptr, 0); break;
        case ME_INT16:  zrex(b, 0, 0, 0, gp_ptr); z8(b, 0x0F); z8(b, 0xBF); zmodrm_disp(b, 0, gp_ptr, 0); break;
        case ME_UINT32: zrex(b, 0, 0, 0, gp_ptr); z8(b, 0x8B); zmodrm_disp(b, 0, gp_ptr, 0); wide = 1; break;
        case ME_INT32:  zrex(b, 0, 0, 0, gp_ptr); z8(b, 0x8B); zmodrm_disp(b, 0, gp_ptr, 0); break;
        case ME_INT64:  zrex(b, 1, 0, 0, gp_ptr); z8(b, 0x8B); zmodrm_disp(b, 0, gp_ptr, 0); wide = 1; break;
        default: return false;
    }
    zevex_rr(b, 1, wide, 0, is_f64 ? 3 : 2, 0, 0, dst, dst, 0); /* vcvtsi2sd/ss */
    z8(b, 0x2A); zmodrm_rr(b, dst, 0);
    return true;
}
static bool z_emit_array_convert(z64_buf *b, int dst, int ptr, int32_t disp,
                                 me_dtype src, me_dtype dst_dt, bool scalar_lane) {
    bool dst_f = (dst_dt == ME_FLOAT32 || dst_dt == ME_FLOAT64);
    int dst_sz = (dst_dt == ME_FLOAT64 || dst_dt == ME_INT64 || dst_dt == ME_UINT64) ? 3 :
                 (dst_dt == ME_INT16 || dst_dt == ME_UINT16) ? 1 : 2;
    if (scalar_lane) {
        if (src == ME_FLOAT32 && dst_dt == ME_FLOAT64) {
            zevex_mem(b, 1, 0, 0, 2, 0, 0, dst, dst, ptr); /* vcvtss2sd */
            z8(b, 0x5A); zmodrm_evex_disp(b, dst, ptr, disp, 4);
            return true;
        }
        if (dst_f) {
            if (disp != 0) { zg_mov_rr(b, 11, ptr); zg_add_r64_imm(b, 11, disp); return z_uniform_int_to_fp(b, dst, 11, src, dst_sz == 3 ? 1 : 0); }
            return z_uniform_int_to_fp(b, dst, ptr, src, dst_sz == 3 ? 1 : 0);
        }
        switch (src) {
            case ME_INT8:   zrex(b, 0, 0, 0, ptr); z8(b, 0x0F); z8(b, 0xBE); zmodrm_disp(b, 0, ptr, disp); break;
            case ME_UINT8:  zrex(b, 0, 0, 0, ptr); z8(b, 0x0F); z8(b, 0xB6); zmodrm_disp(b, 0, ptr, disp); break;
            case ME_INT16:  zrex(b, 0, 0, 0, ptr); z8(b, 0x0F); z8(b, 0xBF); zmodrm_disp(b, 0, ptr, disp); break;
            case ME_UINT16: zrex(b, 0, 0, 0, ptr); z8(b, 0x0F); z8(b, 0xB7); zmodrm_disp(b, 0, ptr, disp); break;
            case ME_INT32:  zrex(b, 1, 0, 0, ptr); z8(b, 0x63); zmodrm_disp(b, 0, ptr, disp); break;
            case ME_UINT32: zrex(b, 0, 0, 0, ptr); z8(b, 0x8B); zmodrm_disp(b, 0, ptr, disp); break;
            default: return false;
        }
        zevex_rr(b, 1, dst_sz == 3 ? 1 : 0, 0, 1, 0, 0, 0, dst, 0);
        z8(b, 0x6E); zmodrm_rr(b, dst, 0);
        return true;
    }
    if (src == ME_FLOAT32 && dst_dt == ME_FLOAT64) {
        zevex_mem(b, 1, 0, 2, 0, 0, 0, 0, dst, ptr); z8(b, 0x5A); zmodrm_evex_disp(b, dst, ptr, disp, 32);
        return true;
    }
    if (src == ME_INT32 && dst_dt == ME_FLOAT32) {
        zevex_mem(b, 1, 0, 2, 0, 0, 0, 0, dst, ptr); z8(b, 0x5B); zmodrm_evex_disp(b, dst, ptr, disp, 64);
        return true;
    }
    if (src == ME_UINT32 && dst_dt == ME_FLOAT32) {
        zevex_mem(b, 1, 0, 2, 3, 0, 0, 0, dst, ptr); z8(b, 0x7A); zmodrm_evex_disp(b, dst, ptr, disp, 64);
        return true;
    }
    if (src == ME_INT32 && dst_dt == ME_FLOAT64) {
        zevex_mem(b, 1, 0, 2, 2, 0, 0, 0, dst, ptr); z8(b, 0xE6); zmodrm_evex_disp(b, dst, ptr, disp, 32);
        return true;
    }
    if (src == ME_UINT32 && dst_dt == ME_FLOAT64) {
        zevex_mem(b, 1, 0, 2, 2, 0, 0, 0, dst, ptr); z8(b, 0x7A); zmodrm_evex_disp(b, dst, ptr, disp, 32);
        return true;
    }
    if (dst_dt == ME_FLOAT64) {
        uint8_t opc = (src == ME_INT8) ? 0x21 : (src == ME_UINT8) ? 0x31 :
                      (src == ME_INT16) ? 0x23 : (src == ME_UINT16) ? 0x33 : 0;
        if (!opc) return false;
        int nscale = (src == ME_INT8 || src == ME_UINT8) ? 8 : 16;
        zevex_mem(b, 2, 0, 1 /* ymm = 8xi32 */, 1, 0, 0, 0, dst, ptr);
        z8(b, opc); zmodrm_evex_disp(b, dst, ptr, disp, nscale);
        zevex_rr(b, 1, 0, 2, 2, 0, 0, 0, dst, dst); /* vcvtdq2pd zmm, ymm */
        z8(b, 0xE6); zmodrm_rr(b, dst, dst);
        return true;
    }
    uint8_t opc = 0; int nscale = 32;
    switch (src) {
        case ME_INT8:   opc = (dst_sz == 1) ? 0x20 : (dst_sz == 2) ? 0x21 : 0x22; nscale = (dst_sz == 1) ? 32 : (dst_sz == 2) ? 16 : 8; break;
        case ME_UINT8:  opc = (dst_sz == 1) ? 0x30 : (dst_sz == 2) ? 0x31 : 0x32; nscale = (dst_sz == 1) ? 32 : (dst_sz == 2) ? 16 : 8; break;
        case ME_INT16:  opc = (dst_sz == 2) ? 0x23 : 0x24; nscale = (dst_sz == 2) ? 32 : 16; break;
        case ME_UINT16: opc = (dst_sz == 2) ? 0x33 : 0x34; nscale = (dst_sz == 2) ? 32 : 16; break;
        case ME_INT32:  opc = 0x25; nscale = 32; break;
        case ME_UINT32: opc = 0x35; nscale = 32; break;
        default: return false;
    }
    zevex_mem(b, 2, 0, 2, 1, 0, 0, 0, dst, ptr);
    z8(b, opc); zmodrm_evex_disp(b, dst, ptr, disp, nscale);
    if (dst_dt == ME_FLOAT32) {
        zevex_rr(b, 1, 0, 2, 0, 0, 0, 0, dst, dst); /* vcvtdq2ps zmm, zmm */
        z8(b, 0x5B); zmodrm_rr(b, dst, dst);
    }
    return true;
}

static bool a512_unsigned_dt(me_dtype d) {
    return d == ME_UINT8 || d == ME_UINT16 || d == ME_UINT32 || d == ME_UINT64;
}

static void a512_node_uses(const pj_arith_node *n, int *rem) {
    if (n->kind == PJ_ARITH_NODE_UNARY && n->left >= 0) rem[n->left]++;
    else if (n->kind == PJ_ARITH_NODE_BINARY) {
        if (n->left >= 0) rem[n->left]++;
        if (n->op < 7 && n->right >= 0) rem[n->right]++;
    } else if (n->kind == PJ_ARITH_NODE_COMPARE) {
        if (n->left >= 0) rem[n->left]++;
        if (n->right >= 0) rem[n->right]++;
    } else if (n->kind == PJ_ARITH_NODE_SELECT) {
        if (n->cond >= 0) rem[n->cond]++;
        if (n->left >= 0) rem[n->left]++;
        if (n->right >= 0) rem[n->right]++;
    }
}

static int zpool_alloc(uint32_t *mask) {
    for (int i = 0; i < A512_POOL_SIZE; i++) {
        if (*mask & (1U << i)) { *mask &= ~(1U << i); return A512_ZMM_POOL[i]; }
    }
    return -1;
}
static int zpool_idx(int reg) {
    for (int i = 0; i < A512_POOL_SIZE; i++) if (A512_ZMM_POOL[i] == reg) return i;
    return -1;
}
static void zpool_free(uint32_t *mask, int reg) {
    int i = zpool_idx(reg);
    if (i >= 0) *mask |= (1U << i);
}

typedef struct {
    int sign_reg;
    int abs_reg;
    int zero_reg;
    int allones_reg;
    int ones_byte_reg;
} a512_cregs;

static uint32_t a512_free_mask(const a512_cregs *cr, const pj_arith_dag *dag,
                               const int *needed_uni, const uint8_t *uni_reg) {
    uint32_t m = (A512_POOL_SIZE == 32) ? 0xFFFFFFFFU : ((1U << A512_POOL_SIZE) - 1U);
    int fixed[5] = {cr->sign_reg, cr->abs_reg, cr->zero_reg, cr->allones_reg, cr->ones_byte_reg};
    for (int k = 0; k < 5; k++) if (fixed[k] >= 0) m &= ~(1U << zpool_idx(fixed[k]));
    for (int i = 0; i < dag->count; i++) if (needed_uni[i]) m &= ~(1U << zpool_idx(uni_reg[i]));
    return m;
}

static bool a512_emit_uni(z64_buf *b, const pj_arith_dag *dag, bool is_float, int sz,
                          const int *needed_uni, const uint8_t *uni_reg,
                          const a512_cregs *cr, bool do_bcast) {
    int is_f64 = (sz == 3) ? 1 : 0;
    bool is_u = a512_unsigned_dt(dag->dtype);
    uint32_t fm = a512_free_mask(cr, dag, needed_uni, uni_reg);
    if (cr->sign_reg >= 0) {
        zv_load_lit(b, cr->sign_reg, is_f64 ? UINT64_C(0x8000000000000000) : UINT64_C(0x80000000), sz);
        if (do_bcast) zv_broadcast(b, cr->sign_reg, cr->sign_reg, true, sz);
    }
    if (cr->abs_reg >= 0) {
        zv_load_lit(b, cr->abs_reg, is_f64 ? UINT64_C(0x7FFFFFFFFFFFFFFF) : UINT64_C(0x7FFFFFFF), sz);
        if (do_bcast) zv_broadcast(b, cr->abs_reg, cr->abs_reg, true, sz);
    }
    if (cr->zero_reg >= 0) zv_pxor(b, cr->zero_reg, cr->zero_reg, cr->zero_reg, 2);
    if (cr->allones_reg >= 0) zv_allones(b, cr->allones_reg);
    if (cr->ones_byte_reg >= 0) {
        zv_load_lit(b, cr->ones_byte_reg, 1, 0);
        zv_broadcast(b, cr->ones_byte_reg, cr->ones_byte_reg, false, 0);
    }
    int rem[ME_PJ_ARITH_MAX_NODES] = {0}, rof[ME_PJ_ARITH_MAX_NODES];
    bool is_tmp[ME_PJ_ARITH_MAX_NODES] = {0};
    memset(rof, -1, sizeof(rof));
    for (int i = 0; i < dag->count; i++) if (dag->nodes[i].uniform) a512_node_uses(&dag->nodes[i], rem);
    for (int i = 0; i < dag->count; i++) {
        const pj_arith_node *n = &dag->nodes[i];
        if (!n->uniform || (!needed_uni[i] && rem[i] == 0)) continue;
        int dst = needed_uni[i] ? uni_reg[i] : zpool_alloc(&fm);
        if (dst < 0) return false;
        if (!needed_uni[i]) is_tmp[i] = true;
        rof[i] = dst;
        if (n->kind == PJ_ARITH_NODE_LITERAL) {
            zv_load_lit(b, dst, n->lit_bits, sz);
            if (!is_float) zv_broadcast(b, dst, dst, false, sz);
        } else if (n->kind == PJ_ARITH_NODE_UNIFORM_VAR) {
            zg_load_r64_disp(b, 0, 7, n->var_index * 8);
            zv_load_elem(b, dst, 0, sz, false, 0);
            if (!is_float) zv_broadcast(b, dst, dst, false, sz);
        } else if (n->kind == PJ_ARITH_NODE_UNIFORM_CONVERSION) {
            zg_load_r64_disp(b, 0, 7, n->var_index * 8);
            if (!z_uniform_int_to_fp(b, dst, 0, n->src_dtype, is_f64)) return false;
        } else if (n->kind == PJ_ARITH_NODE_UNARY) {
            if (is_float) {
                if (n->op == 0) zv_fp_xor(b, dst, rof[n->left], cr->sign_reg, sz);
                else if (n->op == 1) zv_fp_and(b, dst, rof[n->left], cr->abs_reg, sz);
                else if (n->op == 2) zv_fp_sqrt(b, dst, rof[n->left], sz, false);
                else return false;
            } else {
                if (n->op == 0) zv_int_bin(b, 1, dst, cr->zero_reg, rof[n->left], sz);
                else if (n->op == 3) zv_pxor(b, dst, rof[n->left], cr->allones_reg, sz);
                else return false;
            }
        } else if (n->kind == PJ_ARITH_NODE_BINARY) {
            if (is_float) zv_fp_bin(b, n->op, dst, rof[n->left], rof[n->right], sz, false);
            else if (n->op >= 7) zv_int_shift_imm(b, n->op, dst, rof[n->left], sz, (uint8_t)n->lit_bits, is_u);
            else zv_int_bin(b, n->op, dst, rof[n->left], rof[n->right], sz);
        } else {
            return false;
        }
        if (n->kind == PJ_ARITH_NODE_UNARY && --rem[n->left] == 0 && is_tmp[n->left]) zpool_free(&fm, rof[n->left]);
        else if (n->kind == PJ_ARITH_NODE_BINARY) {
            if (--rem[n->left] == 0 && is_tmp[n->left]) zpool_free(&fm, rof[n->left]);
            if (n->op < 7 && --rem[n->right] == 0 && is_tmp[n->right]) zpool_free(&fm, rof[n->right]);
        }
    }
    if (do_bcast) {
        for (int i = 0; i < dag->count; i++) {
            if (needed_uni[i]) zv_broadcast(b, uni_reg[i], uni_reg[i], is_float, sz);
        }
    }
    return true;
}

static bool a512_emit_scalar(z64_buf *b, const pj_arith_dag *dag, bool is_float, int sz,
                             const int *needed_uni, const uint8_t *uni_reg,
                             const a512_cregs *cr, const int *in_reg_of_var,
                             int idx_reg, bool indexed) {
    bool is_u = a512_unsigned_dt(dag->dtype);
    uint32_t fm = a512_free_mask(cr, dag, needed_uni, uni_reg);
    int rem[ME_PJ_ARITH_MAX_NODES] = {0}, rof[ME_PJ_ARITH_MAX_NODES];
    memset(rof, -1, sizeof(rof));
    rem[dag->root] = 1;
    for (int i = 0; i < dag->count; i++) if (!dag->nodes[i].uniform) a512_node_uses(&dag->nodes[i], rem);
    for (int i = 0; i < dag->count; i++) {
        const pj_arith_node *n = &dag->nodes[i];
        if (n->uniform) { rof[i] = needed_uni[i] ? uni_reg[i] : 0; continue; }
        if (n->kind == PJ_ARITH_NODE_COMPARE && i == dag->root) {
            zv_cmp_to_k1(b, n->op, rof[n->left], rof[n->right], is_float, sz, is_u, false);
            zv_store_k1_scalar_bool(b, 6, indexed, idx_reg);
            return true;
        }
        if (n->kind == PJ_ARITH_NODE_COMPARE) {
            /* Evaluated right inside SELECT so k1 stays live without spilling. */
            rof[i] = -1;
            continue;
        }
        int dst = zpool_alloc(&fm);
        if (dst < 0) return false;
        rof[i] = dst;
        if (n->kind == PJ_ARITH_NODE_VAR) {
            zv_load_elem(b, dst, in_reg_of_var[n->var_index], sz, indexed, idx_reg);
        } else if (n->kind == PJ_ARITH_NODE_ARRAY_CONVERT) {
            int gpreg = in_reg_of_var[n->var_index];
            int src_eb = (n->src_dtype == ME_INT8 || n->src_dtype == ME_UINT8) ? 1 :
                         (n->src_dtype == ME_INT16 || n->src_dtype == ME_UINT16) ? 2 : 4;
            if (indexed) {
                zg_mov_rr(b, 0, idx_reg);
                if (src_eb == 2) { zrex(b, 1, 0, 0, 0); z8(b, 0xC1); zmodrm_rr(b, 4, 0); z8(b, 1); }
                else if (src_eb == 4) { zrex(b, 1, 0, 0, 0); z8(b, 0xC1); zmodrm_rr(b, 4, 0); z8(b, 2); }
                zrex(b, 1, gpreg, 0, 0); z8(b, 0x01); zmodrm_rr(b, gpreg, 0);
                if (!z_emit_array_convert(b, dst, 0, 0, n->src_dtype, dag->dtype, true)) return false;
            } else {
                if (!z_emit_array_convert(b, dst, gpreg, 0, n->src_dtype, dag->dtype, true)) return false;
            }
        } else if (n->kind == PJ_ARITH_NODE_UNARY) {
            if (is_float) {
                if (n->op == 0) zv_fp_xor(b, dst, rof[n->left], cr->sign_reg, sz);
                else if (n->op == 1) zv_fp_and(b, dst, rof[n->left], cr->abs_reg, sz);
                else if (n->op == 2) zv_fp_sqrt(b, dst, rof[n->left], sz, false);
                else return false;
            } else {
                if (n->op == 0) zv_int_bin(b, 1, dst, cr->zero_reg, rof[n->left], sz);
                else if (n->op == 3) zv_pxor(b, dst, rof[n->left], cr->allones_reg, sz);
                else return false;
            }
        } else if (n->kind == PJ_ARITH_NODE_BINARY) {
            if (is_float) zv_fp_bin(b, n->op, dst, rof[n->left], rof[n->right], sz, false);
            else if (n->op >= 7) zv_int_shift_imm(b, n->op, dst, rof[n->left], sz, (uint8_t)n->lit_bits, is_u);
            else zv_int_bin(b, n->op, dst, rof[n->left], rof[n->right], sz);
        } else if (n->kind == PJ_ARITH_NODE_SELECT) {
            const pj_arith_node *cn = &dag->nodes[n->cond];
            zv_cmp_to_k1(b, cn->op, rof[cn->left], rof[cn->right], is_float, sz, is_u, false);
            zv_blendm(b, dst, rof[n->left], rof[n->right], is_float, sz);
        } else {
            return false;
        }
        if (n->kind == PJ_ARITH_NODE_UNARY && !dag->nodes[n->left].uniform && --rem[n->left] == 0) {
            zpool_free(&fm, rof[n->left]);
        } else if (n->kind == PJ_ARITH_NODE_BINARY) {
            if (!dag->nodes[n->left].uniform && --rem[n->left] == 0) zpool_free(&fm, rof[n->left]);
            if (n->op < 7 && !dag->nodes[n->right].uniform && --rem[n->right] == 0) zpool_free(&fm, rof[n->right]);
        } else if (n->kind == PJ_ARITH_NODE_SELECT) {
            const pj_arith_node *cn = &dag->nodes[n->cond];
            if (--rem[n->cond] == 0) {
                if (!dag->nodes[cn->left].uniform && --rem[cn->left] == 0) zpool_free(&fm, rof[cn->left]);
                if (!dag->nodes[cn->right].uniform && --rem[cn->right] == 0) zpool_free(&fm, rof[cn->right]);
            }
            if (!dag->nodes[n->left].uniform && --rem[n->left] == 0) zpool_free(&fm, rof[n->left]);
            if (!dag->nodes[n->right].uniform && --rem[n->right] == 0) zpool_free(&fm, rof[n->right]);
        }
    }
    zv_store_elem(b, rof[dag->root], 6, sz, indexed, idx_reg);
    return true;
}

static bool a512_emit_vec(z64_buf *b, const pj_arith_dag *dag, bool is_float, int sz, int unroll,
                          const int *needed_uni, const uint8_t *uni_reg,
                          const a512_cregs *cr, const int *in_reg_of_var, bool is_compare) {
    bool is_u = a512_unsigned_dt(dag->dtype);
    int lanes = 64 / (1 << sz);
    uint32_t fm = a512_free_mask(cr, dag, needed_uni, uni_reg);
    int rem[ME_PJ_ARITH_MAX_NODES] = {0}, regs[ME_PJ_ARITH_MAX_NODES][4];
    for (int i = 0; i < dag->count; i++) {
        for (int u = 0; u < 4; u++) regs[i][u] = needed_uni[i] ? uni_reg[i] : -1;
    }
    rem[dag->root] = 1;
    for (int i = 0; i < dag->count; i++) if (!dag->nodes[i].uniform) a512_node_uses(&dag->nodes[i], rem);

    for (int i = 0; i < dag->count; i++) {
        const pj_arith_node *n = &dag->nodes[i];
        if (n->uniform) continue;
        if (n->kind == PJ_ARITH_NODE_COMPARE) {
            if (i == dag->root) {
                int tmp = zpool_alloc(&fm);
                if (tmp < 0) return false;
                for (int u = 0; u < unroll; u++) {
                    zv_cmp_to_k1(b, n->op, regs[n->left][u], regs[n->right][u], is_float, sz, is_u, true);
                    zv_store_k1_bools(b, tmp, cr->ones_byte_reg, 6, u * lanes, lanes);
                }
                zpool_free(&fm, tmp);
                return true;
            }
            /* Defer to SELECT directly so k1 stays live without wasting a ZMM. */
            continue;
        }
        bool rl = false, rr = false;
        if (n->kind == PJ_ARITH_NODE_UNARY && !dag->nodes[n->left].uniform && rem[n->left] == 1) {
            rl = true; for (int u = 0; u < unroll; u++) regs[i][u] = regs[n->left][u];
        } else if (n->kind == PJ_ARITH_NODE_BINARY && n->op < 7 && !dag->nodes[n->left].uniform &&
                   rem[n->left] == 1 && n->left != n->right) {
            rl = true; for (int u = 0; u < unroll; u++) regs[i][u] = regs[n->left][u];
        } else if (n->kind == PJ_ARITH_NODE_BINARY && n->op < 7 && !dag->nodes[n->right].uniform &&
                   rem[n->right] == 1 && n->left != n->right) {
            rr = true; for (int u = 0; u < unroll; u++) regs[i][u] = regs[n->right][u];
        } else if (n->kind == PJ_ARITH_NODE_BINARY && n->op >= 7 && !dag->nodes[n->left].uniform && rem[n->left] == 1) {
            rl = true; for (int u = 0; u < unroll; u++) regs[i][u] = regs[n->left][u];
        } else {
            for (int u = 0; u < unroll; u++) {
                int r = zpool_alloc(&fm);
                if (r < 0) return false;
                regs[i][u] = r;
            }
        }
        if (n->kind == PJ_ARITH_NODE_VAR) {
            for (int u = 0; u < unroll; u++) zv_load_zmm(b, regs[i][u], in_reg_of_var[n->var_index], u * 64, sz);
        } else if (n->kind == PJ_ARITH_NODE_ARRAY_CONVERT) {
            int src_eb = (n->src_dtype == ME_INT8 || n->src_dtype == ME_UINT8) ? 1 :
                         (n->src_dtype == ME_INT16 || n->src_dtype == ME_UINT16) ? 2 : 4;
            int step = lanes * src_eb;
            for (int u = 0; u < unroll; u++) {
                if (!z_emit_array_convert(b, regs[i][u], in_reg_of_var[n->var_index], u * step, n->src_dtype, dag->dtype, false)) {
                    return false;
                }
            }
        } else if (n->kind == PJ_ARITH_NODE_UNARY) {
            for (int u = 0; u < unroll; u++) {
                if (is_float) {
                    if (n->op == 0) zv_fp_xor(b, regs[i][u], regs[n->left][u], cr->sign_reg, sz);
                    else if (n->op == 1) zv_fp_and(b, regs[i][u], regs[n->left][u], cr->abs_reg, sz);
                    else if (n->op == 2) zv_fp_sqrt(b, regs[i][u], regs[n->left][u], sz, true);
                    else return false;
                } else {
                    if (n->op == 0) zv_int_bin(b, 1, regs[i][u], cr->zero_reg, regs[n->left][u], sz);
                    else if (n->op == 3) zv_pxor(b, regs[i][u], regs[n->left][u], cr->allones_reg, sz);
                    else return false;
                }
            }
        } else if (n->kind == PJ_ARITH_NODE_BINARY) {
            for (int u = 0; u < unroll; u++) {
                if (is_float) zv_fp_bin(b, n->op, regs[i][u], regs[n->left][u], regs[n->right][u], sz, true);
                else if (n->op >= 7) zv_int_shift_imm(b, n->op, regs[i][u], regs[n->left][u], sz, (uint8_t)n->lit_bits, is_u);
                else zv_int_bin(b, n->op, regs[i][u], regs[n->left][u], regs[n->right][u], sz);
            }
        } else if (n->kind == PJ_ARITH_NODE_SELECT) {
            const pj_arith_node *cn = &dag->nodes[n->cond];
            for (int u = 0; u < unroll; u++) {
                zv_cmp_to_k1(b, cn->op, regs[cn->left][u], regs[cn->right][u], is_float, sz, is_u, true);
                zv_blendm(b, regs[i][u], regs[n->left][u], regs[n->right][u], is_float, sz);
            }
        } else {
            return false;
        }
        if (n->kind == PJ_ARITH_NODE_UNARY && !dag->nodes[n->left].uniform) {
            rem[n->left]--;
            if (!rl && rem[n->left] == 0) for (int u = 0; u < unroll; u++) zpool_free(&fm, regs[n->left][u]);
        } else if (n->kind == PJ_ARITH_NODE_BINARY) {
            if (!dag->nodes[n->left].uniform) {
                rem[n->left]--;
                if (!rl && rem[n->left] == 0) for (int u = 0; u < unroll; u++) zpool_free(&fm, regs[n->left][u]);
            }
            if (n->op < 7 && !dag->nodes[n->right].uniform) {
                rem[n->right]--;
                if (!rr && rem[n->right] == 0) for (int u = 0; u < unroll; u++) zpool_free(&fm, regs[n->right][u]);
            }
        } else if (n->kind == PJ_ARITH_NODE_SELECT) {
            const pj_arith_node *cn = &dag->nodes[n->cond];
            if (--rem[n->cond] == 0) {
                if (!dag->nodes[cn->left].uniform && --rem[cn->left] == 0) for (int u = 0; u < unroll; u++) zpool_free(&fm, regs[cn->left][u]);
                if (!dag->nodes[cn->right].uniform && --rem[cn->right] == 0) for (int u = 0; u < unroll; u++) zpool_free(&fm, regs[cn->right][u]);
            }
            if (!dag->nodes[n->left].uniform && --rem[n->left] == 0) for (int u = 0; u < unroll; u++) zpool_free(&fm, regs[n->left][u]);
            if (!dag->nodes[n->right].uniform && --rem[n->right] == 0) for (int u = 0; u < unroll; u++) zpool_free(&fm, regs[n->right][u]);
        }
    }
    if (!is_compare) {
        for (int u = 0; u < unroll; u++) zv_store_zmm(b, 6, u * 64, regs[dag->root][u], sz);
    }
    return true;
}

static int a512_peak_live(const pj_arith_dag *dag) {
    uint32_t fm = (A512_POOL_SIZE == 32) ? 0xFFFFFFFFU : ((1U << A512_POOL_SIZE) - 1U);
    int rem[ME_PJ_ARITH_MAX_NODES] = {0}, regs[ME_PJ_ARITH_MAX_NODES];
    memset(regs, -1, sizeof(regs));
    rem[dag->root] = 1;
    for (int i = 0; i < dag->count; i++) if (!dag->nodes[i].uniform) a512_node_uses(&dag->nodes[i], rem);
    int used = 0, peak = 0;
    for (int i = 0; i < dag->count; i++) {
        const pj_arith_node *n = &dag->nodes[i];
        if (n->uniform) continue;
        if (n->kind == PJ_ARITH_NODE_COMPARE) continue;
        bool rl = false, rr = false;
        if (n->kind == PJ_ARITH_NODE_UNARY && !dag->nodes[n->left].uniform && rem[n->left] == 1) { rl = true; regs[i] = regs[n->left]; }
        else if (n->kind == PJ_ARITH_NODE_BINARY && n->op < 7 && !dag->nodes[n->left].uniform && rem[n->left] == 1 && n->left != n->right) { rl = true; regs[i] = regs[n->left]; }
        else if (n->kind == PJ_ARITH_NODE_BINARY && n->op < 7 && !dag->nodes[n->right].uniform && rem[n->right] == 1 && n->left != n->right) { rr = true; regs[i] = regs[n->right]; }
        else if (n->kind == PJ_ARITH_NODE_BINARY && n->op >= 7 && !dag->nodes[n->left].uniform && rem[n->left] == 1) { rl = true; regs[i] = regs[n->left]; }
        else {
            int r = zpool_alloc(&fm);
            if (r < 0) return 999;
            regs[i] = r;
            if (++used > peak) peak = used;
        }
        if (n->kind == PJ_ARITH_NODE_UNARY && !dag->nodes[n->left].uniform) {
            rem[n->left]--; if (!rl && rem[n->left] == 0) { zpool_free(&fm, regs[n->left]); used--; }
        } else if (n->kind == PJ_ARITH_NODE_BINARY) {
            if (!dag->nodes[n->left].uniform) { rem[n->left]--; if (!rl && rem[n->left] == 0) { zpool_free(&fm, regs[n->left]); used--; } }
            if (n->op < 7 && !dag->nodes[n->right].uniform) { rem[n->right]--; if (!rr && rem[n->right] == 0) { zpool_free(&fm, regs[n->right]); used--; } }
        } else if (n->kind == PJ_ARITH_NODE_SELECT) {
            const pj_arith_node *cn = &dag->nodes[n->cond];
            if (--rem[n->cond] == 0) {
                if (!dag->nodes[cn->left].uniform && --rem[cn->left] == 0) { zpool_free(&fm, regs[cn->left]); used--; }
                if (!dag->nodes[cn->right].uniform && --rem[cn->right] == 0) { zpool_free(&fm, regs[cn->right]); used--; }
            }
            if (!dag->nodes[n->left].uniform && --rem[n->left] == 0) { zpool_free(&fm, regs[n->left]); used--; }
            if (!dag->nodes[n->right].uniform && --rem[n->right] == 0) { zpool_free(&fm, regs[n->right]); used--; }
        }
    }
    return peak > 0 ? peak : 1;
}

static void *a512_alloc_exec(const uint8_t *code, size_t code_bytes, size_t *out_size) {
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
    size_t ps = page > 0 ? (size_t)page : 4096;
    size_t as = ((code_bytes + ps - 1) / ps) * ps;
    void *mem = mmap(NULL, as, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) return NULL;
    memcpy(mem, code, code_bytes);
    if (mprotect(mem, as, PROT_READ | PROT_EXEC) != 0) { munmap(mem, as); return NULL; }
    *out_size = as;
    return mem;
#endif
}

bool dsl_menudet_try_emit_avx512(me_dsl_compiled_program *p, const pj_arith_dag *dag) {
    if (!p || !dag || !dsl_menudet_simd_env_enabled("ME_DSL_JIT_AVX512_FUSED")) return false;
    if (!cpu_has_avx512()) return false;
    if (p->compiler != ME_DSL_COMPILER_LIBTCC || p->fp_mode != ME_DSL_FP_STRICT) return false;
    if (p->output_is_scalar || p->uses_ndim || p->uses_flat_idx || p->uses_i_mask || p->uses_n_mask) return false;
    if (dag->count <= 0 || dag->root < 0 || dag->root >= dag->count) return false;

    bool is_float = false; int sz = 0;
    switch (dag->dtype) {
        case ME_FLOAT32: is_float = true;  sz = 2; break;
        case ME_FLOAT64: is_float = true;  sz = 3; break;
        case ME_INT8: case ME_UINT8:   is_float = false; sz = 0; break;
        case ME_INT16: case ME_UINT16: is_float = false; sz = 1; break;
        case ME_INT32: case ME_UINT32: is_float = false; sz = 2; break;
        case ME_INT64: case ME_UINT64: is_float = false; sz = 3; break;
        default: return false;
    }
    bool is_compare = (dag->nodes[dag->root].kind == PJ_ARITH_NODE_COMPARE);
    bool is_u = a512_unsigned_dt(dag->dtype);
    if (dag->nodes[dag->root].uniform) return false;

    int elem_bytes = 1 << sz;
    int lanes = 64 / elem_bytes;
    int out_elem_bytes = is_compare ? 1 : elem_bytes;

    int array_vars[A512_MAX_ARRAY_INPUTS], array_eb[A512_MAX_ARRAY_INPUTS], in_reg[ME_MAX_VARS];
    for (int i = 0; i < ME_MAX_VARS; i++) in_reg[i] = -1;
    int n_array = 0, needed_uni[ME_PJ_ARITH_MAX_NODES] = {0};
    bool need_sign = false, need_abs = false, need_zero = false, need_allones = false;

    for (int i = 0; i < dag->count; i++) {
        const pj_arith_node *n = &dag->nodes[i];
        switch (n->kind) {
            case PJ_ARITH_NODE_VAR:
                if (n->var_index < 0 || n->var_index >= p->n_inputs) return false;
                if (in_reg[n->var_index] < 0) {
                    if (n_array >= A512_MAX_ARRAY_INPUTS) return false;
                    in_reg[n->var_index] = A512_IN_GPREGS[n_array];
                    array_eb[n_array] = elem_bytes;
                    array_vars[n_array++] = n->var_index;
                }
                break;
            case PJ_ARITH_NODE_UNIFORM_VAR:
                if (n->var_index < 0 || n->var_index >= p->n_inputs) return false;
                break;
            case PJ_ARITH_NODE_UNIFORM_CONVERSION:
                if (!is_float || n->var_index < 0 || n->var_index >= p->n_inputs || n->src_dtype == ME_UINT64) return false;
                break;
            case PJ_ARITH_NODE_ARRAY_CONVERT: {
                if (n->var_index < 0 || n->var_index >= p->n_inputs) return false;
                int src_eb = 0;
                switch (n->src_dtype) {
                    case ME_INT8: case ME_UINT8:   src_eb = 1; break;
                    case ME_INT16: case ME_UINT16: src_eb = 2; break;
                    case ME_INT32: case ME_UINT32: src_eb = 4; break;
                    case ME_FLOAT32: if (dag->dtype != ME_FLOAT64) return false; src_eb = 4; break;
                    default: return false;
                }
                if (!is_float && ((is_u && !a512_unsigned_dt(n->src_dtype)) || src_eb >= elem_bytes)) return false;
                if (in_reg[n->var_index] < 0) {
                    if (n_array >= A512_MAX_ARRAY_INPUTS) return false;
                    in_reg[n->var_index] = A512_IN_GPREGS[n_array];
                    array_eb[n_array] = src_eb;
                    array_vars[n_array++] = n->var_index;
                } else {
                    for (int a = 0; a < n_array; a++) {
                        if (array_vars[a] == n->var_index && array_eb[a] != src_eb) return false;
                    }
                }
                break;
            }
            case PJ_ARITH_NODE_LITERAL:
                break;
            case PJ_ARITH_NODE_UNARY:
                if (n->left < 0 || n->left >= i) return false;
                if (is_float) {
                    if (n->op == 0) need_sign = true;
                    else if (n->op == 1) need_abs = true;
                    else if (n->op != 2) return false;
                } else {
                    if (n->op == 0) need_zero = true;
                    else if (n->op == 3) need_allones = true;
                    else return false;
                }
                if (!n->uniform && dag->nodes[n->left].uniform) needed_uni[n->left] = 1;
                break;
            case PJ_ARITH_NODE_BINARY:
                if (n->left < 0 || n->left >= i) return false;
                if (is_float) {
                    if (n->op < 0 || n->op > 3 || n->right < 0 || n->right >= i) return false;
                } else if (n->op >= 7 && n->op <= 8) {
                    if (sz == 0 || n->lit_bits >= (uint64_t)(8 << sz)) return false;
                } else {
                    if (n->op < 0 || n->op > 6 || n->op == 3 || (n->op == 2 && sz == 0)) return false;
                    if (n->right < 0 || n->right >= i) return false;
                }
                if (!n->uniform) {
                    if (dag->nodes[n->left].uniform) needed_uni[n->left] = 1;
                    if (n->op < 7 && dag->nodes[n->right].uniform) needed_uni[n->right] = 1;
                }
                break;
            case PJ_ARITH_NODE_COMPARE:
                if (n->left < 0 || n->left >= i || n->right < 0 || n->right >= i) return false;
                if (n->uniform) return false; /* keep uniform cmp on AVX2/TCC */
                if (dag->nodes[n->left].uniform) needed_uni[n->left] = 1;
                if (dag->nodes[n->right].uniform) needed_uni[n->right] = 1;
                break;
            case PJ_ARITH_NODE_SELECT:
                if (n->cond < 0 || n->cond >= i || n->left < 0 || n->left >= i || n->right < 0 || n->right >= i) return false;
                if (dag->nodes[n->cond].kind != PJ_ARITH_NODE_COMPARE) return false;
                if (n->uniform) return false;
                if (dag->nodes[n->left].uniform) needed_uni[n->left] = 1;
                if (dag->nodes[n->right].uniform) needed_uni[n->right] = 1;
                break;
            default:
                return false;
        }
    }

    int next_p = 0;
    a512_cregs cr = {
        need_sign ? A512_ZMM_POOL[next_p++] : -1,
        need_abs ? A512_ZMM_POOL[next_p++] : -1,
        need_zero ? A512_ZMM_POOL[next_p++] : -1,
        need_allones ? A512_ZMM_POOL[next_p++] : -1,
        is_compare ? A512_ZMM_POOL[next_p++] : -1
    };
    uint8_t uni_reg[ME_PJ_ARITH_MAX_NODES] = {0};
    int n_uni = 0;
    for (int i = 0; i < dag->count; i++) {
        if (needed_uni[i]) {
            if (next_p >= A512_POOL_SIZE) return false;
            uni_reg[i] = A512_ZMM_POOL[next_p++];
            n_uni++;
        }
    }
    int peak_live = a512_peak_live(dag);
    int avail = A512_POOL_SIZE - next_p - (is_compare ? 1 : 0);
    int unroll = (peak_live * 4 <= avail) ? 4 : (peak_live * 2 <= avail) ? 2 : (peak_live <= avail) ? 1 : 0;
    if (unroll == 0) return false;

    z64_buf b = {0};
    zg_push(&b, 5); zg_push(&b, 3); zg_push(&b, 12); zg_push(&b, 13); zg_push(&b, 14); zg_push(&b, 15);
#if defined(_WIN32) || defined(_WIN64)
    zg_push(&b, 7); zg_push(&b, 6);
    zg_mov_rr(&b, 7, 1); zg_mov_rr(&b, 6, 2); zg_mov_rr(&b, 2, 8);
#endif
    zg_test_rr(&b, 1, 2, 2);
    int j_neg = zg_jcc_rel32(&b, 0x0C);
    int j_zero = zg_jcc_rel32(&b, 0x04);
    zg_load_r64_disp(&b, 5, 7, p->n_inputs * 8);
    zg_test_rr(&b, 1, 5, 5);
    int j_masked = zg_jcc_rel32(&b, 0x05);

    for (int a = 0; a < n_array; a++) zg_load_r64_disp(&b, A512_IN_GPREGS[a], 7, array_vars[a] * 8);
    if (!a512_emit_uni(&b, dag, is_float, sz, needed_uni, uni_reg, &cr, true)) return false;

    int main_step = unroll * lanes;
    int main_out_bytes = is_compare ? main_step : (unroll * 64);
    zg_cmp_r64_imm(&b, 2, main_step);
    int j_skip_main = zg_jcc_rel32(&b, 0x0C);
    int lbl_main = b.len;
    if (!a512_emit_vec(&b, dag, is_float, sz, unroll, needed_uni, uni_reg, &cr, in_reg, is_compare)) return false;
    for (int a = 0; a < n_array; a++) zg_add_r64_imm(&b, A512_IN_GPREGS[a], main_step * array_eb[a]);
    zg_add_r64_imm(&b, 6, main_out_bytes);
    zg_sub_r64_imm(&b, 2, main_step);
    zg_cmp_r64_imm(&b, 2, main_step);
    zpatch_rel32(&b, zg_jcc_rel32(&b, 0x0D), lbl_main);
    zpatch_rel32(&b, j_skip_main, b.len);

    if (unroll > 1) {
        int v1_out = is_compare ? lanes : 64;
        zg_cmp_r64_imm(&b, 2, lanes);
        int j_skip_v1 = zg_jcc_rel32(&b, 0x0C);
        int lbl_v1 = b.len;
        if (!a512_emit_vec(&b, dag, is_float, sz, 1, needed_uni, uni_reg, &cr, in_reg, is_compare)) return false;
        for (int a = 0; a < n_array; a++) zg_add_r64_imm(&b, A512_IN_GPREGS[a], lanes * array_eb[a]);
        zg_add_r64_imm(&b, 6, v1_out);
        zg_sub_r64_imm(&b, 2, lanes);
        zg_cmp_r64_imm(&b, 2, lanes);
        zpatch_rel32(&b, zg_jcc_rel32(&b, 0x0D), lbl_v1);
        zpatch_rel32(&b, j_skip_v1, b.len);
    }

    zg_test_rr(&b, 1, 2, 2);
    int j_skip_sc = zg_jcc_rel32(&b, 0x0E);
    int lbl_sc = b.len;
    if (!a512_emit_scalar(&b, dag, is_float, sz, needed_uni, uni_reg, &cr, in_reg, 0, false)) return false;
    for (int a = 0; a < n_array; a++) zg_add_r64_imm(&b, A512_IN_GPREGS[a], array_eb[a]);
    zg_add_r64_imm(&b, 6, out_elem_bytes);
    zg_sub_r64_imm(&b, 2, 1);
    zpatch_rel32(&b, zg_jcc_rel32(&b, 0x05), lbl_sc);

    int lbl_done = b.len;
    zpatch_rel32(&b, j_zero, lbl_done);
    zpatch_rel32(&b, j_skip_sc, lbl_done);
    zg_mov_r32_imm(&b, 0, 0);
    int j_epi1 = zg_jmp_rel32(&b);

    zpatch_rel32(&b, j_neg, b.len);
    z8(&b, 0xB8); z32(&b, 0xFFFFFFFFU);
    int j_epi2 = zg_jmp_rel32(&b);

    zpatch_rel32(&b, j_masked, b.len);
    for (int a = 0; a < n_array; a++) zg_load_r64_disp(&b, A512_IN_GPREGS[a], 7, array_vars[a] * 8);
    zg_mov_r64_imm(&b, 11, 0);
    zg_mov_r32_imm(&b, 1, 0);
    int lbl_ml = b.len;
    zg_load_u8_sib(&b, 0, 5, 11);
    zg_test_rr(&b, 0, 0, 0);
    int j_mskip = zg_jcc_rel32(&b, 0x04);
    zg_test_rr(&b, 0, 1, 1);
    int j_ur = zg_jcc_rel32(&b, 0x05);
    if (!a512_emit_uni(&b, dag, is_float, sz, needed_uni, uni_reg, &cr, false)) return false;
    zg_mov_r32_imm(&b, 1, 1);
    zpatch_rel32(&b, j_ur, b.len);
    if (!a512_emit_scalar(&b, dag, is_float, sz, needed_uni, uni_reg, &cr, in_reg, 11, true)) return false;
    zpatch_rel32(&b, j_mskip, b.len);
    zg_add_r64_imm(&b, 11, 1);
    zg_cmp_r64_rr(&b, 11, 2);
    zpatch_rel32(&b, zg_jcc_rel32(&b, 0x0C), lbl_ml);
    zg_mov_r32_imm(&b, 0, 0);

    int lbl_epi = b.len;
    zpatch_rel32(&b, j_epi1, lbl_epi);
    zpatch_rel32(&b, j_epi2, lbl_epi);
    z8(&b, 0xC5); z8(&b, 0xF8); z8(&b, 0x77); /* vzeroupper */
#if defined(_WIN32) || defined(_WIN64)
    zg_pop(&b, 6); zg_pop(&b, 7);
#endif
    zg_pop(&b, 15); zg_pop(&b, 14); zg_pop(&b, 13); zg_pop(&b, 12); zg_pop(&b, 3); zg_pop(&b, 5);
    z8(&b, 0xC3);

    if (b.overflow) return false;
    size_t code_bytes = (size_t)b.len, alloc_size = 0;
    void *mem = a512_alloc_exec(b.buf, code_bytes, &alloc_size);
    if (!mem) return false;

    p->jit_simd_mem = mem;
    p->jit_simd_mem_size = alloc_size;
    p->jit_simd_fn = (me_dsl_jit_kernel_fn)mem;
    p->jit_kernel_fn = p->jit_simd_fn;
    p->menudet_jit_arith_nnodes = (uint16_t)dag->count;
    p->menudet_jit_arith_ntemps = (uint8_t)peak_live;
    dsl_tracef("menudet jit avx512 fused: dtype=%s cmp=%d nodes=%d uni=%d peak_live=%d unroll=%d bytes=%zu",
               dag->var_type ? dag->var_type : "?", is_compare ? 1 : 0,
               dag->count, n_uni, peak_live, unroll, code_bytes);
    return true;
}

static void zg_add_r64_rr(z64_buf *b, int dst, int src) {
    zrex(b, 1, src, 0, dst); z8(b, 0x01); zmodrm_rr(b, src, dst);
}
static void zv_fp_mov_k(z64_buf *b, int dst, int src, int sz, int aaa, int z) {
    if (aaa == 0 && dst == src) return;
    zevex_rr(b, 1, sz == 3 ? 1 : 0, 2, sz == 3 ? 1 : 0, z, aaa, 0, dst, src);
    z8(b, 0x28); zmodrm_rr(b, dst, src);
}
static void zv_cvtsi64_to_fp(z64_buf *b, int dst, int gp_src, int sz) {
    zevex_rr(b, 1, 1, 0, sz == 3 ? 3 : 2, 0, 0, dst, dst, gp_src);
    z8(b, 0x2A); zmodrm_rr(b, dst, gp_src);
}
static void zk_movw_k_r32(z64_buf *b, int kdst, int r32) {
    z8(b, 0xC5); z8(b, 0xF8); z8(b, 0x92); zmodrm_rr(b, kdst, r32);
}
static void zk_andw(z64_buf *b, int kdst, int ka, int kb) {
    z8(b, 0xC5); z8(b, (uint8_t)(0xFCU ^ (ka << 3))); z8(b, 0x41); zmodrm_rr(b, kdst, kb);
}
static void zk_andnw(z64_buf *b, int kdst, int ka, int kb) {
    z8(b, 0xC5); z8(b, (uint8_t)(0xFCU ^ (ka << 3))); z8(b, 0x42); zmodrm_rr(b, kdst, kb);
}
static void zk_testw(z64_buf *b, int ka, int kb) {
    z8(b, 0xC5); z8(b, 0xF8); z8(b, 0x98); zmodrm_rr(b, ka, kb);
}

typedef struct {
    const pj_loop_plan *plan;
    int sz;
    int is_f64;
    int loc_reg[ME_PJ_LOOP_MAX_LOCALS];
    int in_reg[ME_PJ_LOOP_MAX_INPUTS];
    int out_reg;
    int sign_reg;
    int abs_reg;
    int n_lit_hoist;
    uint64_t lit_vals[4];
    int lit_regs[4];
    uint32_t tmp_pool_mask;
} a512_loop_state;

static int zloop_alloc_tmp(a512_loop_state *st) { return zpool_alloc(&st->tmp_pool_mask); }
static void zloop_free_tmp(a512_loop_state *st, int r) { zpool_free(&st->tmp_pool_mask, r); }

static int zloop_eval_expr(z64_buf *b, a512_loop_state *st, int idx, bool vec, bool *out_is_tmp) {
    const pj_loop_node *n = &st->plan->nodes[idx];
    *out_is_tmp = false;
    if (n->kind == PJ_LOOP_NODE_LOCAL) return st->loc_reg[n->idx];
    if (n->kind == PJ_LOOP_NODE_VAR) return st->in_reg[n->idx];
    if (n->kind == PJ_LOOP_NODE_LITERAL) {
        for (int k = 0; k < st->n_lit_hoist; k++) {
            if (st->lit_vals[k] == n->lit_bits) return st->lit_regs[k];
        }
        int r = zloop_alloc_tmp(st);
        if (r < 0) return -1;
        zv_load_lit(b, r, n->lit_bits, st->sz);
        if (vec) zv_broadcast(b, r, r, true, st->sz);
        *out_is_tmp = true;
        return r;
    }
    if (n->kind == PJ_LOOP_NODE_ITER) {
        int r = zloop_alloc_tmp(st);
        if (r < 0) return -1;
        zv_cvtsi64_to_fp(b, r, 12, st->sz);
        if (vec) zv_broadcast(b, r, r, true, st->sz);
        *out_is_tmp = true;
        return r;
    }
    if (n->kind == PJ_LOOP_NODE_UNARY) {
        bool lt = false;
        int lr = zloop_eval_expr(b, st, n->left, vec, &lt);
        if (lr < 0) return -1;
        int dst = lt ? lr : zloop_alloc_tmp(st);
        if (dst < 0) return -1;
        if (n->op == 0) zv_fp_xor(b, dst, lr, st->sign_reg, st->sz);
        else if (n->op == 1) zv_fp_and(b, dst, lr, st->abs_reg, st->sz);
        else zv_fp_sqrt(b, dst, lr, st->sz, vec);
        *out_is_tmp = true;
        return dst;
    }
    if (n->kind == PJ_LOOP_NODE_BINARY) {
        bool lt = false, rt = false;
        int lr = zloop_eval_expr(b, st, n->left, vec, &lt);
        int rr = zloop_eval_expr(b, st, n->right, vec, &rt);
        if (lr < 0 || rr < 0) return -1;
        int dst = lt ? lr : rt ? rr : zloop_alloc_tmp(st);
        if (dst < 0) return -1;
        zv_fp_bin(b, n->op, dst, lr, rr, st->sz, vec);
        if (lt && dst != lr) zloop_free_tmp(st, lr);
        if (rt && dst != rr) zloop_free_tmp(st, rr);
        *out_is_tmp = true;
        return dst;
    }
    if (n->kind == PJ_LOOP_NODE_COMPARE) {
        me_cmp_kind ck = (me_cmp_kind)n->op;
        bool lt = false, rt = false;
        int lr = zloop_eval_expr(b, st, n->left, vec, &lt);
        int rr = zloop_eval_expr(b, st, n->right, vec, &rt);
        if (lr < 0 || rr < 0) return -1;
        if (!vec) {
            int lhs = (ck == ME_CMP_LT || ck == ME_CMP_LE) ? rr : lr;
            int rhs = (ck == ME_CMP_LT || ck == ME_CMP_LE) ? lr : rr;
            zevex_rr(b, 1, st->sz == 3 ? 1 : 0, 0, st->sz == 3 ? 1 : 0, 0, 0, 0, lhs, rhs);
            z8(b, 0x2E); zmodrm_rr(b, lhs, rhs);
            if (lt) zloop_free_tmp(st, lr);
            if (rt) zloop_free_tmp(st, rr);
            return ck;
        }
        zv_cmp_to_k1(b, ck, lr, rr, true, st->sz, false, true);
        if (lt) zloop_free_tmp(st, lr);
        if (rt) zloop_free_tmp(st, rr);
        return 1;
    }
    return -1;
}

static bool zloop_emit_scalar_lane(z64_buf *b, a512_loop_state *st, int idx_reg, bool indexed) {
    const pj_loop_plan *plan = st->plan;
    for (int a = 0; a < plan->n_inputs; a++) {
        if (plan->input_uniform[a]) {
            zg_load_r64_disp(b, 0, 7, plan->input_vars[a] * 8);
            zv_load_elem(b, st->in_reg[a], 0, st->sz, false, 0);
        } else {
            zv_load_elem(b, st->in_reg[a], A512_IN_GPREGS[a], st->sz, indexed, idx_reg);
        }
    }
    for (int i = 0; i < plan->n_init; i++) {
        bool t = false;
        int r = zloop_eval_expr(b, st, plan->init[i].expr_node, false, &t);
        if (r < 0) return false;
        int dst = st->loc_reg[plan->init[i].local_idx];
        if (r != dst) zv_fp_mov_k(b, dst, r, st->sz, 0, 0);
        if (t) zloop_free_tmp(st, r);
    }
    zg_mov_r64_imm(b, 12, (uint64_t)plan->start);
    zg_mov_r64_imm(b, 13, (uint64_t)plan->stop);
    zg_mov_r64_imm(b, 14, (uint64_t)plan->step);
    int lbl_l = b->len;
    int j_brk = -1;
    if (plan->has_break) {
        bool t = false;
        int ck = zloop_eval_expr(b, st, plan->break_cond, false, &t);
        if (ck < 0) return false;
        int j_nobrk = -1;
        if (ck == ME_CMP_EQ) {
            z8(b, 0x0F); z8(b, 0x94); z8(b, 0xC0);
            z8(b, 0x0F); z8(b, 0x9B); z8(b, 0xC4);
            z8(b, 0x20); z8(b, 0xE0);
            z8(b, 0x84); z8(b, 0xC0);
            j_nobrk = zg_jcc_rel32(b, 0x04);
        } else if (ck == ME_CMP_NE) {
            z8(b, 0x0F); z8(b, 0x95); z8(b, 0xC0);
            z8(b, 0x0F); z8(b, 0x9A); z8(b, 0xC4);
            z8(b, 0x08); z8(b, 0xE0);
            z8(b, 0x84); z8(b, 0xC0);
            j_nobrk = zg_jcc_rel32(b, 0x04);
        } else if (ck == ME_CMP_GT || ck == ME_CMP_LT) {
            j_nobrk = zg_jcc_rel32(b, 0x06);
        } else {
            j_nobrk = zg_jcc_rel32(b, 0x02);
        }
        for (int j = 0; j < plan->n_break_assign; j++) {
            bool bt = false;
            int br = zloop_eval_expr(b, st, plan->break_assign[j].expr_node, false, &bt);
            if (br < 0) return false;
            int dst = st->loc_reg[plan->break_assign[j].local_idx];
            if (br != dst) zv_fp_mov_k(b, dst, br, st->sz, 0, 0);
            if (bt) zloop_free_tmp(st, br);
        }
        j_brk = zg_jmp_rel32(b);
        zpatch_rel32(b, j_nobrk, b->len);
    }
    for (int i = 0; i < plan->n_body; i++) {
        bool t = false;
        int r = zloop_eval_expr(b, st, plan->body[i].expr_node, false, &t);
        if (r < 0) return false;
        int dst = st->loc_reg[plan->body[i].local_idx];
        if (r != dst) zv_fp_mov_k(b, dst, r, st->sz, 0, 0);
        if (t) zloop_free_tmp(st, r);
    }
    zg_add_r64_rr(b, 12, 14);
    zg_cmp_r64_rr(b, 12, 13);
    zpatch_rel32(b, zg_jcc_rel32(b, plan->step > 0 ? 0x0C : 0x0F), lbl_l);
    if (j_brk >= 0) zpatch_rel32(b, j_brk, b->len);
    bool rt = false;
    int rr = zloop_eval_expr(b, st, plan->ret_node, false, &rt);
    if (rr < 0) return false;
    zv_store_elem(b, rr, 6, st->sz, indexed, idx_reg);
    if (rt) zloop_free_tmp(st, rr);
    return true;
}

static bool zloop_emit_vec_chunk(z64_buf *b, a512_loop_state *st, bool need_out_snap) {
    const pj_loop_plan *plan = st->plan;
    int lanes = st->is_f64 ? 8 : 16;
    for (int a = 0; a < plan->n_inputs; a++) {
        if (plan->input_uniform[a]) {
            zg_load_r64_disp(b, 0, 7, plan->input_vars[a] * 8);
            zv_load_elem(b, st->in_reg[a], 0, st->sz, false, 0);
            zv_broadcast(b, st->in_reg[a], st->in_reg[a], true, st->sz);
        } else {
            zv_load_zmm(b, st->in_reg[a], A512_IN_GPREGS[a], 0, st->sz);
        }
    }
    if (plan->has_break) {
        zg_mov_r32_imm(b, 0, lanes == 16 ? 0xFFFFU : 0x00FFU);
        zk_movw_k_r32(b, 2, 0);
    }
    for (int i = 0; i < plan->n_init; i++) {
        bool t = false;
        int r = zloop_eval_expr(b, st, plan->init[i].expr_node, true, &t);
        if (r < 0) return false;
        int dst = st->loc_reg[plan->init[i].local_idx];
        if (r != dst) zv_fp_mov_k(b, dst, r, st->sz, 0, 0);
        if (t) zloop_free_tmp(st, r);
    }
    zg_mov_r64_imm(b, 12, (uint64_t)plan->start);
    zg_mov_r64_imm(b, 13, (uint64_t)plan->stop);
    zg_mov_r64_imm(b, 14, (uint64_t)plan->step);
    int lbl_l = b->len;
    int j_all_done = -1;
    if (plan->has_break) {
        bool ct = false;
        if (zloop_eval_expr(b, st, plan->break_cond, true, &ct) < 0) return false;
        zk_andw(b, 1, 1, 2);
        zk_testw(b, 1, 1);
        int j_no_esc = zg_jcc_rel32(b, 0x04);
        for (int j = 0; j < plan->n_break_assign; j++) {
            bool bt = false;
            int br = zloop_eval_expr(b, st, plan->break_assign[j].expr_node, true, &bt);
            if (br < 0) return false;
            int dst = st->loc_reg[plan->break_assign[j].local_idx];
            zv_blendm(b, dst, br, dst, true, st->sz);
            if (bt) zloop_free_tmp(st, br);
        }
        if (need_out_snap) {
            bool rt = false;
            int rr = zloop_eval_expr(b, st, plan->ret_node, true, &rt);
            if (rr < 0) return false;
            zv_blendm(b, st->out_reg, rr, st->out_reg, true, st->sz);
            if (rt) zloop_free_tmp(st, rr);
        }
        zk_andnw(b, 2, 1, 2);
        zk_testw(b, 2, 2);
        j_all_done = zg_jcc_rel32(b, 0x04);
        for (int j = 0; j < plan->n_locals; j++) {
            if (plan->local_written_in_body & (1U << j)) {
                zv_fp_mov_k(b, st->loc_reg[j], st->loc_reg[j], st->sz, 2, 1);
            }
        }
        for (int a = 0; a < plan->n_inputs; a++) {
            if (plan->input_used_in_body & (1U << a)) {
                zv_fp_mov_k(b, st->in_reg[a], st->in_reg[a], st->sz, 2, 1);
            }
        }
        zpatch_rel32(b, j_no_esc, b->len);
    }
    for (int i = 0; i < plan->n_body; i++) {
        bool t = false;
        int r = zloop_eval_expr(b, st, plan->body[i].expr_node, true, &t);
        if (r < 0) return false;
        int dst = st->loc_reg[plan->body[i].local_idx];
        if (r != dst) zv_fp_mov_k(b, dst, r, st->sz, 0, 0);
        if (t) zloop_free_tmp(st, r);
    }
    zg_add_r64_rr(b, 12, 14);
    zg_cmp_r64_rr(b, 12, 13);
    zpatch_rel32(b, zg_jcc_rel32(b, plan->step > 0 ? 0x0C : 0x0F), lbl_l);
    if (j_all_done >= 0) zpatch_rel32(b, j_all_done, b->len);

    bool rt = false;
    int rr = zloop_eval_expr(b, st, plan->ret_node, true, &rt);
    if (rr < 0) return false;
    if (need_out_snap) {
        zk_andw(b, 1, 2, 2);
        zv_blendm(b, st->out_reg, rr, st->out_reg, true, st->sz);
        zv_store_zmm(b, 6, 0, st->out_reg, st->sz);
    } else {
        zv_store_zmm(b, 6, 0, rr, st->sz);
    }
    if (rt) zloop_free_tmp(st, rr);
    return true;
}

bool dsl_menudet_try_emit_loop_avx512(me_dsl_compiled_program *p, const pj_loop_plan *plan) {
    if (!p || !plan || !dsl_menudet_simd_env_enabled("ME_DSL_JIT_AVX512_FUSED") ||
        !dsl_menudet_simd_env_enabled("ME_DSL_JIT_LOOP_FUSED")) return false;
    if (!cpu_has_avx512()) return false;
    if (plan->dtype != ME_FLOAT32 && plan->dtype != ME_FLOAT64) return false;

    bool need_sign = false, need_abs = false;
    for (int i = 0; i < plan->n_nodes; i++) {
        if (plan->nodes[i].kind == PJ_LOOP_NODE_UNARY) {
            if (plan->nodes[i].op == 0) need_sign = true;
            else if (plan->nodes[i].op == 1) need_abs = true;
        }
    }

    a512_loop_state st = {0};
    st.plan = plan;
    st.is_f64 = (plan->dtype == ME_FLOAT64) ? 1 : 0;
    st.sz = st.is_f64 ? 3 : 2;
    st.out_reg = st.sign_reg = st.abs_reg = -1;
    int next_p = 0;
    if (need_sign) st.sign_reg = A512_ZMM_POOL[next_p++];
    if (need_abs) st.abs_reg = A512_ZMM_POOL[next_p++];
    for (int a = 0; a < plan->n_inputs; a++) {
        if (next_p >= A512_POOL_SIZE) return false;
        st.in_reg[a] = A512_ZMM_POOL[next_p++];
    }
    for (int j = 0; j < plan->n_locals; j++) {
        if (next_p >= A512_POOL_SIZE) return false;
        st.loc_reg[j] = A512_ZMM_POOL[next_p++];
    }
    bool ret_is_safe_local = (plan->nodes[plan->ret_node].kind == PJ_LOOP_NODE_LOCAL) &&
                             !(plan->local_written_in_body & (1U << plan->nodes[plan->ret_node].idx));
    bool need_out_snap = plan->vectorizable && plan->has_break && (plan->local_written_in_body != 0) &&
                         !ret_is_safe_local;
    if (need_out_snap) {
        if (next_p >= A512_POOL_SIZE) return false;
        st.out_reg = A512_ZMM_POOL[next_p++];
    }
    int max_lit = (A512_POOL_SIZE - next_p >= 8) ? 3 : (A512_POOL_SIZE - next_p >= 6) ? 1 : 0;
    for (int i = 0; i < plan->n_nodes && st.n_lit_hoist < max_lit; i++) {
        if (plan->nodes[i].kind != PJ_LOOP_NODE_LITERAL) continue;
        uint64_t bits = plan->nodes[i].lit_bits;
        bool seen = false;
        for (int k = 0; k < st.n_lit_hoist; k++) if (st.lit_vals[k] == bits) seen = true;
        if (!seen) { st.lit_vals[st.n_lit_hoist] = bits; st.lit_regs[st.n_lit_hoist++] = A512_ZMM_POOL[next_p++]; }
    }
    if (A512_POOL_SIZE - next_p < 4) return false;
    st.tmp_pool_mask = ((A512_POOL_SIZE == 32) ? 0xFFFFFFFFU : ((1U << A512_POOL_SIZE) - 1U)) &
                       ~((1U << next_p) - 1U);

    int lanes = st.is_f64 ? 8 : 16;
    int elem_bytes = st.is_f64 ? 8 : 4;

    z64_buf b = {0};
    zg_push(&b, 5); zg_push(&b, 3); zg_push(&b, 12); zg_push(&b, 13); zg_push(&b, 14); zg_push(&b, 15);
#if defined(_WIN32) || defined(_WIN64)
    zg_push(&b, 7); zg_push(&b, 6);
    zg_mov_rr(&b, 7, 1); zg_mov_rr(&b, 6, 2); zg_mov_rr(&b, 2, 8);
#endif
    zg_test_rr(&b, 1, 2, 2);
    int j_neg = zg_jcc_rel32(&b, 0x0C);
    int j_zero = zg_jcc_rel32(&b, 0x04);
    zg_load_r64_disp(&b, 5, 7, p->n_inputs * 8);
    zg_test_rr(&b, 1, 5, 5);
    int j_masked = zg_jcc_rel32(&b, 0x05);

    for (int a = 0; a < plan->n_inputs; a++) {
        if (!plan->input_uniform[a]) zg_load_r64_disp(&b, A512_IN_GPREGS[a], 7, plan->input_vars[a] * 8);
    }
    if (st.sign_reg >= 0) {
        zv_load_lit(&b, st.sign_reg, st.is_f64 ? UINT64_C(0x8000000000000000) : UINT64_C(0x80000000), st.sz);
        if (plan->vectorizable) zv_broadcast(&b, st.sign_reg, st.sign_reg, true, st.sz);
    }
    if (st.abs_reg >= 0) {
        zv_load_lit(&b, st.abs_reg, st.is_f64 ? UINT64_C(0x7FFFFFFFFFFFFFFF) : UINT64_C(0x7FFFFFFF), st.sz);
        if (plan->vectorizable) zv_broadcast(&b, st.abs_reg, st.abs_reg, true, st.sz);
    }
    for (int k = 0; k < st.n_lit_hoist; k++) {
        zv_load_lit(&b, st.lit_regs[k], st.lit_vals[k], st.sz);
        if (plan->vectorizable) zv_broadcast(&b, st.lit_regs[k], st.lit_regs[k], true, st.sz);
    }

    if (plan->vectorizable) {
        zg_cmp_r64_imm(&b, 2, lanes);
        int j_skip_v = zg_jcc_rel32(&b, 0x0C);
        int lbl_v = b.len;
        if (!zloop_emit_vec_chunk(&b, &st, need_out_snap)) return false;
        for (int a = 0; a < plan->n_inputs; a++) {
            if (!plan->input_uniform[a]) zg_add_r64_imm(&b, A512_IN_GPREGS[a], lanes * elem_bytes);
        }
        zg_add_r64_imm(&b, 6, 64);
        zg_sub_r64_imm(&b, 2, lanes);
        zg_cmp_r64_imm(&b, 2, lanes);
        zpatch_rel32(&b, zg_jcc_rel32(&b, 0x0D), lbl_v);
        zpatch_rel32(&b, j_skip_v, b.len);
    }

    zg_test_rr(&b, 1, 2, 2);
    int j_skip_sc = zg_jcc_rel32(&b, 0x0E);
    int lbl_sc = b.len;
    if (!zloop_emit_scalar_lane(&b, &st, 0, false)) return false;
    for (int a = 0; a < plan->n_inputs; a++) {
        if (!plan->input_uniform[a]) zg_add_r64_imm(&b, A512_IN_GPREGS[a], elem_bytes);
    }
    zg_add_r64_imm(&b, 6, elem_bytes);
    zg_sub_r64_imm(&b, 2, 1);
    zpatch_rel32(&b, zg_jcc_rel32(&b, 0x05), lbl_sc);

    int lbl_done = b.len;
    zpatch_rel32(&b, j_zero, lbl_done);
    zpatch_rel32(&b, j_skip_sc, lbl_done);
    zg_mov_r32_imm(&b, 0, 0);
    int j_epi1 = zg_jmp_rel32(&b);

    zpatch_rel32(&b, j_neg, b.len);
    z8(&b, 0xB8); z32(&b, 0xFFFFFFFFU);
    int j_epi2 = zg_jmp_rel32(&b);

    zpatch_rel32(&b, j_masked, b.len);
    for (int a = 0; a < plan->n_inputs; a++) {
        if (!plan->input_uniform[a]) zg_load_r64_disp(&b, A512_IN_GPREGS[a], 7, plan->input_vars[a] * 8);
    }
    if (st.sign_reg >= 0) zv_load_lit(&b, st.sign_reg, st.is_f64 ? UINT64_C(0x8000000000000000) : UINT64_C(0x80000000), st.sz);
    if (st.abs_reg >= 0) zv_load_lit(&b, st.abs_reg, st.is_f64 ? UINT64_C(0x7FFFFFFFFFFFFFFF) : UINT64_C(0x7FFFFFFF), st.sz);
    for (int k = 0; k < st.n_lit_hoist; k++) zv_load_lit(&b, st.lit_regs[k], st.lit_vals[k], st.sz);
    zg_mov_r64_imm(&b, 11, 0);
    int lbl_ml = b.len;
    zg_load_u8_sib(&b, 0, 5, 11);
    zg_test_rr(&b, 0, 0, 0);
    int j_mskip = zg_jcc_rel32(&b, 0x04);
    if (!zloop_emit_scalar_lane(&b, &st, 11, true)) return false;
    zpatch_rel32(&b, j_mskip, b.len);
    zg_add_r64_imm(&b, 11, 1);
    zg_cmp_r64_rr(&b, 11, 2);
    zpatch_rel32(&b, zg_jcc_rel32(&b, 0x0C), lbl_ml);
    zg_mov_r32_imm(&b, 0, 0);

    int lbl_epi = b.len;
    zpatch_rel32(&b, j_epi1, lbl_epi);
    zpatch_rel32(&b, j_epi2, lbl_epi);
    z8(&b, 0xC5); z8(&b, 0xF8); z8(&b, 0x77);
#if defined(_WIN32) || defined(_WIN64)
    zg_pop(&b, 6); zg_pop(&b, 7);
#endif
    zg_pop(&b, 15); zg_pop(&b, 14); zg_pop(&b, 13); zg_pop(&b, 12); zg_pop(&b, 3); zg_pop(&b, 5);
    z8(&b, 0xC3);

    if (b.overflow) return false;
    size_t code_bytes = (size_t)b.len, alloc_size = 0;
    void *mem = a512_alloc_exec(b.buf, code_bytes, &alloc_size);
    if (!mem) return false;

    p->jit_simd_mem = mem;
    p->jit_simd_mem_size = alloc_size;
    p->jit_simd_fn = (me_dsl_jit_kernel_fn)mem;
    p->jit_kernel_fn = p->jit_simd_fn;
    dsl_tracef("menudet jit avx512 loop fused: dtype=%s vec=%d locals=%d nodes=%d bytes=%zu",
               st.is_f64 ? "double" : "float", plan->vectorizable ? 1 : 0,
               plan->n_locals, plan->n_nodes, code_bytes);
    return true;
}

#else
typedef int dsl_menudet_avx512_unused_;
#endif
