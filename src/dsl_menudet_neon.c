/*********************************************************************
  Blosc - Blocked Shuffling and Compression Library

  Copyright (c) 2025-2026  Blosc Development Team <blosc@blosc.org>
  https://blosc.org
  License: BSD 3-Clause (see LICENSE.txt)

  See LICENSE.txt for details about copyright and rights to use.
**********************************************************************/

#include "dsl_menudet_neon.h"

#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__) && !defined(__EMSCRIPTEN__)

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
static inline uint32_t enc_ldr_q(int vt, int rn, int idx16) {
    return 0x3DC00000U | ((uint32_t)idx16 << 10) | ((uint32_t)rn << 5) | (uint32_t)vt;
}
static inline uint32_t enc_str_q(int vt, int rn, int idx16) {
    return 0x3D800000U | ((uint32_t)idx16 << 10) | ((uint32_t)rn << 5) | (uint32_t)vt;
}
static inline uint32_t enc_ldr_sd(int vt, int rn, int idx, int is_f64) {
    return (is_f64 ? 0xFD400000U : 0xBD400000U) | ((uint32_t)idx << 10) | ((uint32_t)rn << 5) | (uint32_t)vt;
}
static inline uint32_t enc_str_sd(int vt, int rn, int idx, int is_f64) {
    return (is_f64 ? 0xFD000000U : 0xBD000000U) | ((uint32_t)idx << 10) | ((uint32_t)rn << 5) | (uint32_t)vt;
}
static inline uint32_t enc_ldr_sd_idx(int vt, int rn, int rm, int is_f64) {
    return (is_f64 ? 0xFC607800U : 0xBC607800U) | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)vt;
}
static inline uint32_t enc_str_sd_idx(int vt, int rn, int rm, int is_f64) {
    return (is_f64 ? 0xFC207800U : 0xBC207800U) | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)vt;
}
static inline uint32_t enc_fmov_s_w(int vd, int wn) {
    return 0x1E270000U | ((uint32_t)wn << 5) | (uint32_t)vd;
}
static inline uint32_t enc_fmov_d_x(int vd, int xn) {
    return 0x9E670000U | ((uint32_t)xn << 5) | (uint32_t)vd;
}
static inline uint32_t enc_dup_vec(int vd, int vn, int is_f64) {
    return (is_f64 ? 0x4E080400U : 0x4E040400U) | ((uint32_t)vn << 5) | (uint32_t)vd;
}

static inline uint32_t enc_fp_scalar_unary(int op, int vd, int vn, int is_f64) {
    (void)op;
    return 0x1E214000U | ((uint32_t)is_f64 << 22) | ((uint32_t)vn << 5) | (uint32_t)vd;
}

static inline uint32_t enc_fp_scalar_bin(int op, int vd, int vn, int vm, int is_f64) {
    uint32_t base;
    switch (op) {
        case 0: base = 0x1E202800U; break; /* fadd */
        case 1: base = 0x1E203800U; break; /* fsub */
        case 2: base = 0x1E200800U; break; /* fmul */
        case 3: base = 0x1E201800U; break; /* fdiv */
        default: return 0;
    }
    return base | ((uint32_t)is_f64 << 22) | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | (uint32_t)vd;
}

static inline uint32_t enc_fp_vec_unary(int op, int vd, int vn, int is_f64) {
    (void)op;
    return 0x6EA0F800U | ((uint32_t)is_f64 << 22) | ((uint32_t)vn << 5) | (uint32_t)vd;
}

static inline uint32_t enc_fp_vec_bin(int op, int vd, int vn, int vm, int is_f64) {
    uint32_t base;
    switch (op) {
        case 0: base = 0x4E20D400U; break; /* fadd */
        case 1: base = 0x4EA0D400U; break; /* fsub */
        case 2: base = 0x6E20DC00U; break; /* fmul */
        case 3: base = 0x6E20FC00U; break; /* fdiv */
        default: return 0;
    }
    return base | ((uint32_t)is_f64 << 22) | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | (uint32_t)vd;
}

static void emit_load_lit(a64_buf *b, int vreg, uint64_t bits, int is_f64) {
    if (!is_f64) {
        uint32_t u = (uint32_t)bits;
        emit(b, enc_movz_w(5, (uint16_t)(u & 0xFFFFU), 0));
        if (u >> 16) {
            emit(b, enc_movk_w(5, (uint16_t)((u >> 16) & 0xFFFFU), 1));
        }
        emit(b, enc_fmov_s_w(vreg, 5));
    } else {
        uint16_t p0 = (uint16_t)(bits & 0xFFFFU);
        uint16_t p1 = (uint16_t)((bits >> 16) & 0xFFFFU);
        uint16_t p2 = (uint16_t)((bits >> 32) & 0xFFFFU);
        uint16_t p3 = (uint16_t)((bits >> 48) & 0xFFFFU);
        emit(b, enc_movz_x(5, p0, 0));
        if (p1) emit(b, enc_movk_x(5, p1, 1));
        if (p2) emit(b, enc_movk_x(5, p2, 2));
        if (p3) emit(b, enc_movk_x(5, p3, 3));
        emit(b, enc_fmov_d_x(vreg, 5));
    }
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

static bool emit_uniform_init(a64_buf *b, const pj_arith_dag *dag, int is_f64,
                              const int *needed_uni_vec, const uint8_t *uni_vreg,
                              bool do_dup, bool use_x0_inputs) {
    (void)use_x0_inputs;
    /* Evaluate all uniform nodes in scalar FP using temporary slots from the
     * caller-saved pool, keeping needed_uni_vec[] nodes in their assigned regs. */
    uint32_t free_mask = (1U << NEON_MAX_VREGS) - 1U;
    /* Reserve final destination slots for uniform nodes that feed vector ops. */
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
        if (n->kind == PJ_ARITH_NODE_UNARY && n->left >= 0) {
            rem_uni_uses[n->left]++;
        } else if (n->kind == PJ_ARITH_NODE_BINARY) {
            if (n->left >= 0) rem_uni_uses[n->left]++;
            if (n->right >= 0) rem_uni_uses[n->right]++;
        }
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
            emit_load_lit(b, dst_vreg, n->lit_bits, is_f64);
        } else if (n->kind == PJ_ARITH_NODE_UNIFORM_VAR) {
            emit(b, enc_ldr_x(5, 0, n->var_index));
            emit(b, enc_ldr_sd(dst_vreg, 5, 0, is_f64));
        } else if (n->kind == PJ_ARITH_NODE_UNARY) {
            emit(b, enc_fp_scalar_unary(n->op, dst_vreg, vreg_of[n->left], is_f64));
        } else if (n->kind == PJ_ARITH_NODE_BINARY) {
            emit(b, enc_fp_scalar_bin(n->op, dst_vreg, vreg_of[n->left], vreg_of[n->right], is_f64));
        } else {
            return false;
        }

        if (n->kind == PJ_ARITH_NODE_UNARY && n->left >= 0) {
            if (--rem_uni_uses[n->left] == 0 && temp_slot[n->left] >= 0) {
                vreg_free(&free_mask, temp_slot[n->left]);
                temp_slot[n->left] = -1;
            }
        } else if (n->kind == PJ_ARITH_NODE_BINARY) {
            if (n->left >= 0 && --rem_uni_uses[n->left] == 0 && temp_slot[n->left] >= 0) {
                vreg_free(&free_mask, temp_slot[n->left]);
                temp_slot[n->left] = -1;
            }
            if (n->right >= 0 && --rem_uni_uses[n->right] == 0 && temp_slot[n->right] >= 0) {
                vreg_free(&free_mask, temp_slot[n->right]);
                temp_slot[n->right] = -1;
            }
        }
    }

    if (do_dup) {
        for (int i = 0; i < dag->count; i++) {
            if (needed_uni_vec[i]) {
                emit(b, enc_dup_vec(uni_vreg[i], uni_vreg[i], is_f64));
            }
        }
    }
    return true;
}

static bool emit_scalar_body(a64_buf *b, const pj_arith_dag *dag, int is_f64,
                             const int *needed_uni_vec, const uint8_t *uni_vreg,
                             const int *in_reg_of_var, int idx_reg, bool indexed_mode) {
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
    rem_uses[dag->root] = 1; /* implicit final output store */
    for (int i = 0; i < dag->count; i++) {
        const pj_arith_node *n = &dag->nodes[i];
        if (n->uniform) continue;
        if (n->kind == PJ_ARITH_NODE_UNARY && n->left >= 0) rem_uses[n->left]++;
        else if (n->kind == PJ_ARITH_NODE_BINARY) {
            if (n->left >= 0) rem_uses[n->left]++;
            if (n->right >= 0) rem_uses[n->right]++;
        }
    }

    int vreg_of[ME_PJ_ARITH_MAX_NODES];
    for (int i = 0; i < dag->count; i++) {
        const pj_arith_node *n = &dag->nodes[i];
        if (n->uniform) {
            vreg_of[i] = needed_uni_vec[i] ? uni_vreg[i] : 0;
            continue;
        }
        int slot = vreg_alloc(&free_mask);
        if (slot < 0) return false;
        slot_of[i] = slot;
        int vd = NEON_VREG_POOL[slot];
        vreg_of[i] = vd;

        if (n->kind == PJ_ARITH_NODE_VAR) {
            int gpreg = in_reg_of_var[n->var_index];
            if (indexed_mode) {
                emit(b, enc_ldr_sd_idx(vd, gpreg, idx_reg, is_f64));
            } else {
                emit(b, enc_ldr_sd(vd, gpreg, 0, is_f64));
            }
        } else if (n->kind == PJ_ARITH_NODE_UNARY) {
            emit(b, enc_fp_scalar_unary(n->op, vd, vreg_of[n->left], is_f64));
        } else if (n->kind == PJ_ARITH_NODE_BINARY) {
            emit(b, enc_fp_scalar_bin(n->op, vd, vreg_of[n->left], vreg_of[n->right], is_f64));
        } else {
            return false;
        }

        if (n->kind == PJ_ARITH_NODE_UNARY && n->left >= 0 && !dag->nodes[n->left].uniform) {
            if (--rem_uses[n->left] == 0) vreg_free(&free_mask, slot_of[n->left]);
        } else if (n->kind == PJ_ARITH_NODE_BINARY) {
            if (n->left >= 0 && !dag->nodes[n->left].uniform) {
                if (--rem_uses[n->left] == 0) vreg_free(&free_mask, slot_of[n->left]);
            }
            if (n->right >= 0 && !dag->nodes[n->right].uniform) {
                if (--rem_uses[n->right] == 0) vreg_free(&free_mask, slot_of[n->right]);
            }
        }
    }

    int root_vd = vreg_of[dag->root];
    if (indexed_mode) {
        emit(b, enc_str_sd_idx(root_vd, 1, idx_reg, is_f64));
    } else {
        emit(b, enc_str_sd(root_vd, 6, 0, is_f64));
    }
    return true;
}

static bool emit_vec_body(a64_buf *b, const pj_arith_dag *dag, int is_f64, int unroll,
                          const int *needed_uni_vec, const uint8_t *uni_vreg,
                          const int *in_reg_of_var) {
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
    rem_uses[dag->root] = 1; /* implicit final output store */
    for (int i = 0; i < dag->count; i++) {
        const pj_arith_node *n = &dag->nodes[i];
        if (n->uniform) continue;
        if (n->kind == PJ_ARITH_NODE_UNARY && n->left >= 0) rem_uses[n->left]++;
        else if (n->kind == PJ_ARITH_NODE_BINARY) {
            if (n->left >= 0) rem_uses[n->left]++;
            if (n->right >= 0) rem_uses[n->right]++;
        }
    }

    for (int i = 0; i < dag->count; i++) {
        const pj_arith_node *n = &dag->nodes[i];
        if (n->uniform) continue;

        /* For binary ops, can we reuse a dead child register in place? No need —
         * recycling after last use already handles register pressure cleanly! */
        for (int u = 0; u < unroll; u++) {
            int s = vreg_alloc(&free_mask);
            if (s < 0) return false;
            slots[i][u] = s;
            vregs[i][u] = NEON_VREG_POOL[s];
        }

        if (n->kind == PJ_ARITH_NODE_VAR) {
            int gpreg = in_reg_of_var[n->var_index];
            for (int u = 0; u < unroll; u++) {
                emit(b, enc_ldr_q(vregs[i][u], gpreg, u));
            }
        } else if (n->kind == PJ_ARITH_NODE_UNARY) {
            for (int u = 0; u < unroll; u++) {
                emit(b, enc_fp_vec_unary(n->op, vregs[i][u], vregs[n->left][u], is_f64));
            }
        } else if (n->kind == PJ_ARITH_NODE_BINARY) {
            for (int u = 0; u < unroll; u++) {
                emit(b, enc_fp_vec_bin(n->op, vregs[i][u], vregs[n->left][u], vregs[n->right][u], is_f64));
            }
        } else {
            return false;
        }

        if (n->kind == PJ_ARITH_NODE_UNARY && n->left >= 0 && !dag->nodes[n->left].uniform) {
            if (--rem_uses[n->left] == 0) {
                for (int u = 0; u < unroll; u++) vreg_free(&free_mask, slots[n->left][u]);
            }
        } else if (n->kind == PJ_ARITH_NODE_BINARY) {
            if (n->left >= 0 && !dag->nodes[n->left].uniform) {
                if (--rem_uses[n->left] == 0) {
                    for (int u = 0; u < unroll; u++) vreg_free(&free_mask, slots[n->left][u]);
                }
            }
            if (n->right >= 0 && !dag->nodes[n->right].uniform) {
                if (--rem_uses[n->right] == 0) {
                    for (int u = 0; u < unroll; u++) vreg_free(&free_mask, slots[n->right][u]);
                }
            }
        }
    }

    for (int u = 0; u < unroll; u++) {
        emit(b, enc_str_q(vregs[dag->root][u], 6, u));
    }
    return true;
}

static bool neon_enabled(void) {
    const char *env = getenv("ME_DSL_JIT_NEON_FUSED");
    if (env && strcmp(env, "0") == 0) return false;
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

bool dsl_menudet_try_emit_neon(me_dsl_compiled_program *p, const pj_arith_dag *dag) {
    if (!p || !dag || !neon_enabled()) return false;
    if (p->compiler != ME_DSL_COMPILER_LIBTCC || p->fp_mode != ME_DSL_FP_STRICT) return false;
    if (p->output_is_scalar || p->uses_ndim || p->uses_flat_idx ||
        p->uses_i_mask || p->uses_n_mask) return false;
    if (dag->dtype != ME_FLOAT32 && dag->dtype != ME_FLOAT64) return false;
    if (dag->count <= 0 || dag->root < 0 || dag->root >= dag->count) return false;
    /* Uniform-only fill expressions already hit optimized host fill kernels. */
    if (dag->nodes[dag->root].uniform) return false;

    int is_f64 = (dag->dtype == ME_FLOAT64) ? 1 : 0;
    int elem_bytes = is_f64 ? 8 : 4;
    int lanes = is_f64 ? 2 : 4;

    /* Validate node kinds and collect distinct array inputs. */
    int array_vars[NEON_MAX_ARRAY_INPUTS];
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
                    array_vars[n_array++] = n->var_index;
                }
                break;
            case PJ_ARITH_NODE_UNIFORM_VAR:
                if (n->var_index < 0 || n->var_index >= p->n_inputs) return false;
                break;
            case PJ_ARITH_NODE_LITERAL:
                break;
            case PJ_ARITH_NODE_UNARY:
                if (n->op != 0 || n->left < 0 || n->left >= i) return false;
                if (!n->uniform && dag->nodes[n->left].uniform) needed_uni_vec[n->left] = 1;
                break;
            case PJ_ARITH_NODE_BINARY:
                if (n->op < 0 || n->op > 3) return false;
                if (n->left < 0 || n->left >= i || n->right < 0 || n->right >= i) return false;
                if (!n->uniform) {
                    if (dag->nodes[n->left].uniform) needed_uni_vec[n->left] = 1;
                    if (dag->nodes[n->right].uniform) needed_uni_vec[n->right] = 1;
                }
                break;
            default:
                return false;
        }
    }

    /* Assign permanent caller-saved NEON registers for uniform nodes feeding
     * non-uniform operations. */
    uint8_t uni_vreg[ME_PJ_ARITH_MAX_NODES];
    memset(uni_vreg, 0, sizeof(uni_vreg));
    int n_uni_vec = 0;
    for (int i = 0; i < dag->count; i++) {
        if (needed_uni_vec[i]) {
            if (n_uni_vec >= NEON_MAX_VREGS) return false;
            uni_vreg[i] = NEON_VREG_POOL[n_uni_vec++];
        }
    }

    /* Compute peak simultaneously live per-lane values L. */
    int rem_uses[ME_PJ_ARITH_MAX_NODES];
    memset(rem_uses, 0, sizeof(rem_uses));
    rem_uses[dag->root] = 1; /* implicit final output store */
    for (int i = 0; i < dag->count; i++) {
        const pj_arith_node *n = &dag->nodes[i];
        if (n->uniform) continue;
        if (n->kind == PJ_ARITH_NODE_UNARY && n->left >= 0) rem_uses[n->left]++;
        else if (n->kind == PJ_ARITH_NODE_BINARY) {
            if (n->left >= 0) rem_uses[n->left]++;
            if (n->right >= 0) rem_uses[n->right]++;
        }
    }
    int cur_live = 0, peak_live = 0;
    for (int i = 0; i < dag->count; i++) {
        const pj_arith_node *n = &dag->nodes[i];
        if (n->uniform) continue;
        cur_live++;
        if (cur_live > peak_live) peak_live = cur_live;
        if (n->kind == PJ_ARITH_NODE_UNARY && !dag->nodes[n->left].uniform) {
            if (--rem_uses[n->left] == 0) cur_live--;
        } else if (n->kind == PJ_ARITH_NODE_BINARY) {
            if (!dag->nodes[n->left].uniform && --rem_uses[n->left] == 0) cur_live--;
            if (!dag->nodes[n->right].uniform && --rem_uses[n->right] == 0) cur_live--;
        }
    }

    int avail = NEON_MAX_VREGS - n_uni_vec;
    int unroll = 0;
    if (peak_live * 4 <= avail) unroll = 4;
    else if (peak_live * 2 <= avail) unroll = 2;
    else if (peak_live <= avail) unroll = 1;
    else return false;

    /* Emit code */
    a64_buf b = {0};
    /* Entry guards: count < 0 -> -1; count == 0 -> 0. */
    emit(&b, enc_cmp_x_imm(2, 0));
    int br_neg = b.count;
    emit(&b, enc_bcond(11, 0)); /* b.lt .err_neg */
    int br_zero = b.count;
    emit(&b, enc_bcond(0, 0));  /* b.eq .done */

    /* Load mask pointer inputs[n_inputs] */
    emit(&b, enc_ldr_x(3, 0, p->n_inputs));
    int br_masked = b.count;
    emit(&b, enc_cbnz_x(3, 0)); /* cbnz x3, .masked */

    /* Unmasked path: load array input pointers and output cursor */
    for (int a = 0; a < n_array; a++) {
        emit(&b, enc_ldr_x(NEON_IN_GPREGS[a], 0, array_vars[a]));
    }
    emit(&b, enc_mov_x(6, 1)); /* x6 = out_ptr */
    emit(&b, enc_mov_x(4, 2)); /* x4 = rem */

    /* Hoist literals, uniform vars, and uniform ops, then dup.4s / dup.2d */
    if (!emit_uniform_init(&b, dag, is_f64, needed_uni_vec, uni_vreg, true, true)) {
        return false;
    }

    /* Main F-unrolled NEON loop */
    int main_step = unroll * lanes;
    int main_bytes = unroll * 16;
    emit(&b, enc_cmp_x_imm(4, main_step));
    int br_skip_main = b.count;
    emit(&b, enc_bcond(11, 0)); /* b.lt .after_main */
    int lbl_main = b.count;
    if (!emit_vec_body(&b, dag, is_f64, unroll, needed_uni_vec, uni_vreg, in_reg_of_var)) {
        return false;
    }
    for (int a = 0; a < n_array; a++) {
        emit(&b, enc_add_x_imm(NEON_IN_GPREGS[a], NEON_IN_GPREGS[a], main_bytes));
    }
    emit(&b, enc_add_x_imm(6, 6, main_bytes));
    emit(&b, enc_subs_x_imm(4, 4, main_step));
    emit(&b, enc_cmp_x_imm(4, main_step));
    emit(&b, enc_bcond(10, lbl_main - b.count)); /* b.ge .lbl_main */
    patch_bcond(&b, br_skip_main, b.count);

    /* Optional 1x NEON cleanup loop when unroll > 1 */
    if (unroll > 1) {
        emit(&b, enc_cmp_x_imm(4, lanes));
        int br_skip_vec1 = b.count;
        emit(&b, enc_bcond(11, 0)); /* b.lt .after_vec1 */
        int lbl_vec1 = b.count;
        if (!emit_vec_body(&b, dag, is_f64, 1, needed_uni_vec, uni_vreg, in_reg_of_var)) {
            return false;
        }
        for (int a = 0; a < n_array; a++) {
            emit(&b, enc_add_x_imm(NEON_IN_GPREGS[a], NEON_IN_GPREGS[a], 16));
        }
        emit(&b, enc_add_x_imm(6, 6, 16));
        emit(&b, enc_subs_x_imm(4, 4, lanes));
        emit(&b, enc_cmp_x_imm(4, lanes));
        emit(&b, enc_bcond(10, lbl_vec1 - b.count)); /* b.ge .lbl_vec1 */
        patch_bcond(&b, br_skip_vec1, b.count);
    }

    /* Exact scalar cleanup loop (strict IEEE-754 FPSR flags) */
    emit(&b, enc_cmp_x_imm(4, 0));
    int br_skip_scalar = b.count;
    emit(&b, enc_bcond(13, 0)); /* b.le .done */
    int lbl_scalar = b.count;
    if (!emit_scalar_body(&b, dag, is_f64, needed_uni_vec, uni_vreg, in_reg_of_var, 4, false)) {
        return false;
    }
    for (int a = 0; a < n_array; a++) {
        emit(&b, enc_add_x_imm(NEON_IN_GPREGS[a], NEON_IN_GPREGS[a], elem_bytes));
    }
    emit(&b, enc_add_x_imm(6, 6, elem_bytes));
    emit(&b, enc_subs_x_imm(4, 4, 1));
    emit(&b, enc_bcond(1, lbl_scalar - b.count)); /* b.ne .lbl_scalar */

    /* .done */
    int lbl_done = b.count;
    patch_bcond(&b, br_zero, lbl_done);
    patch_bcond(&b, br_skip_scalar, lbl_done);
    emit(&b, enc_movz_w(0, 0, 0)); /* mov w0, #0 */
    emit(&b, 0xD65F03C0U);         /* ret */

    /* .err_neg */
    patch_bcond(&b, br_neg, b.count);
    emit(&b, 0x12800000U);         /* movn w0, #0 (w0 = -1) */
    emit(&b, 0xD65F03C0U);         /* ret */

    /* .masked: preserve lazy uniform evaluation and inactive-lane silence */
    patch_bcond(&b, br_masked, b.count);
    for (int a = 0; a < n_array; a++) {
        emit(&b, enc_ldr_x(NEON_IN_GPREGS[a], 0, array_vars[a]));
    }
    emit(&b, enc_movz_x(4, 0, 0)); /* x4 = idx = 0 */
    emit(&b, enc_movz_w(8, 0, 0)); /* w8 = uniform_ready = 0 */

    int lbl_mask_loop = b.count;
    emit(&b, enc_ldrb_reg(5, 3, 4));
    int br_mask_skip = b.count;
    emit(&b, enc_cbz_w(5, 0));

    /* Lazily evaluate uniforms on the first active lane so an all-zero mask
     * never raises FP exceptions on uniform ops like 1.0 / 0.0. */
    int br_uni_ready = b.count;
    emit(&b, enc_cbnz_w(8, 0));
    if (!emit_uniform_init(&b, dag, is_f64, needed_uni_vec, uni_vreg, false, true)) {
        return false;
    }
    emit(&b, enc_movz_w(8, 1, 0));
    patch_bcond(&b, br_uni_ready, b.count);

    if (!emit_scalar_body(&b, dag, is_f64, needed_uni_vec, uni_vreg, in_reg_of_var, 4, true)) {
        return false;
    }

    patch_bcond(&b, br_mask_skip, b.count);
    emit(&b, enc_add_x_imm(4, 4, 1));
    emit(&b, enc_cmp_x_reg(4, 2));
    emit(&b, enc_bcond(11, lbl_mask_loop - b.count)); /* b.lt .mask_loop */
    emit(&b, enc_b(lbl_done - b.count));

    if (b.overflow) return false;

    size_t code_bytes = (size_t)b.count * sizeof(uint32_t);
    size_t alloc_size = 0;
    void *mem = alloc_exec_mem(b.insns, code_bytes, &alloc_size);
    if (!mem) return false;

    p->jit_neon_mem = mem;
    p->jit_neon_mem_size = alloc_size;
    p->jit_neon_fn = (me_dsl_jit_kernel_fn)mem;
    p->jit_kernel_fn = p->jit_neon_fn;
    p->menudet_jit_arith_nnodes = (uint16_t)dag->count;
    p->menudet_jit_arith_ntemps = (uint8_t)peak_live;
    dsl_tracef("menudet jit neon fused: dtype=%s nodes=%d uni_vec=%d peak_live=%d unroll=%d bytes=%zu",
               is_f64 ? "double" : "float", dag->count, n_uni_vec, peak_live, unroll, code_bytes);
    return true;
}

void dsl_menudet_neon_free(me_dsl_compiled_program *p) {
    if (!p) return;
    if (p->jit_neon_mem && p->jit_neon_mem_size > 0) {
        munmap(p->jit_neon_mem, p->jit_neon_mem_size);
    }
    p->jit_neon_mem = NULL;
    p->jit_neon_mem_size = 0;
    p->jit_neon_fn = NULL;
}

#else

bool dsl_menudet_try_emit_neon(me_dsl_compiled_program *p, const pj_arith_dag *dag) {
    (void)p;
    (void)dag;
    return false;
}

void dsl_menudet_neon_free(me_dsl_compiled_program *p) {
    (void)p;
}

#endif
