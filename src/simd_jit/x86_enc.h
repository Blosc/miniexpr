/*********************************************************************
  Blosc - Blocked Shuffling and Compression Library

  Copyright (c) 2025-2026  Blosc Development Team <blosc@blosc.org>
  https://blosc.org
  License: BSD 3-Clause (see LICENSE.txt)

  See LICENSE.txt for details about copyright and rights to use.
**********************************************************************/

#ifndef MINIEXPR_SIMD_JIT_X86_ENC_H
#define MINIEXPR_SIMD_JIT_X86_ENC_H

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__EMSCRIPTEN__)

#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#define ME_X64_MAX_BYTES 16384
#define ME_X64_MAX_ARRAY_INPUTS 8

/* Fixed: rdi=inputs, rsi=output, rdx=count/rem, rbp=mask, rax=scratch, r11=idx/scratch, rcx=uni_ready */
extern const uint8_t ME_X64_IN_GPREGS[ME_X64_MAX_ARRAY_INPUTS];

typedef struct {
    uint8_t buf[ME_X64_MAX_BYTES];
    int len;
    bool overflow;
} me_x64_buf;

static inline void x64_e8(me_x64_buf *b, uint8_t v) {
    if (b->len >= ME_X64_MAX_BYTES) {
        b->overflow = true;
        return;
    }
    b->buf[b->len++] = v;
}

static inline void x64_e32(me_x64_buf *b, uint32_t v) {
    x64_e8(b, (uint8_t)(v & 0xFFU));
    x64_e8(b, (uint8_t)((v >> 8) & 0xFFU));
    x64_e8(b, (uint8_t)((v >> 16) & 0xFFU));
    x64_e8(b, (uint8_t)((v >> 24) & 0xFFU));
}

static inline void x64_e64(me_x64_buf *b, uint64_t v) {
    x64_e32(b, (uint32_t)(v & 0xFFFFFFFFU));
    x64_e32(b, (uint32_t)(v >> 32));
}

static inline void x64_patch_rel32(me_x64_buf *b, int patch_pos, int target_pos) {
    if (patch_pos < 0 || patch_pos + 4 > b->len || b->overflow) {
        return;
    }
    int32_t rel = (int32_t)(target_pos - (patch_pos + 4));
    memcpy(b->buf + patch_pos, &rel, 4);
}

static inline void x64_rex(me_x64_buf *b, int W, int R, int X, int B) {
    uint8_t rex = (uint8_t)(0x40U | (W ? 8U : 0U) | ((R >> 3) << 2) |
                            ((X >> 3) << 1) | (B >> 3));
    if (rex != 0x40U) {
        x64_e8(b, rex);
    }
}

static inline void x64_modrm_rr(me_x64_buf *b, int reg, int rm) {
    x64_e8(b, (uint8_t)(0xC0U | ((reg & 7) << 3) | (rm & 7)));
}

/* Out-of-line helpers implemented in src/simd_jit/common.c. */
void x64_modrm_evex_disp(me_x64_buf *b, int reg, int base, int32_t disp, int scale_n);
void x64_modrm_disp(me_x64_buf *b, int reg, int base, int32_t disp);
void x64_modrm_sib(me_x64_buf *b, int reg, int base, int idx, int scale_bits);

void x64_g_push(me_x64_buf *b, int r);
void x64_g_pop(me_x64_buf *b, int r);
void x64_g_mov_rr(me_x64_buf *b, int dst, int src);
void x64_g_mov_r64_imm(me_x64_buf *b, int dst, uint64_t val);
void x64_g_mov_r32_imm(me_x64_buf *b, int dst, uint32_t val);
void x64_g_load_r64_disp(me_x64_buf *b, int dst, int base, int32_t disp);
void x64_g_load_u8_sib(me_x64_buf *b, int dst, int base, int idx);
void x64_g_store_u8_disp(me_x64_buf *b, int base, int32_t disp, int src);
void x64_g_store_u8_sib(me_x64_buf *b, int base, int idx, int src);
void x64_g_add_r64_imm(me_x64_buf *b, int dst, int32_t imm);
void x64_g_sub_r64_imm(me_x64_buf *b, int dst, int32_t imm);
void x64_g_cmp_r64_imm(me_x64_buf *b, int r, int32_t imm);
void x64_g_cmp_r64_rr(me_x64_buf *b, int r1, int r2);
void x64_g_test_rr(me_x64_buf *b, int W, int r1, int r2);
int x64_g_jcc_rel32(me_x64_buf *b, uint8_t cc);
int x64_g_jmp_rel32(me_x64_buf *b);

#endif

#endif
