/*********************************************************************
  Blosc - Blocked Shuffling and Compression Library

  Copyright (c) 2025-2026  Blosc Development Team <blosc@blosc.org>
  https://blosc.org
  License: BSD 3-Clause (see LICENSE.txt)

  See LICENSE.txt for details about copyright and rights to use.
**********************************************************************/

#include "simd_jit/simd_jit.h"
#include "simd_jit/x86_enc.h"

#if !defined(__EMSCRIPTEN__)
#if defined(_WIN32) || defined(_WIN64)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <libkern/OSCacheControl.h>
#include <pthread.h>
#endif
#endif
#endif

void *me_simd_alloc_exec_mem(const void *code, size_t code_bytes, size_t *out_size) {
#if defined(__EMSCRIPTEN__)
    (void)code;
    (void)code_bytes;
    (void)out_size;
    return NULL;
#elif defined(_WIN32) || defined(_WIN64)
    void *mem = VirtualAlloc(NULL, code_bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!mem) {
        return NULL;
    }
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
#if defined(__APPLE__) && defined(MAP_JIT)
    void *mem = mmap(NULL, alloc_size, PROT_READ | PROT_WRITE | PROT_EXEC,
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
    void *mem_rw = mmap(NULL, alloc_size, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem_rw == MAP_FAILED) {
        return NULL;
    }
    memcpy(mem_rw, code, code_bytes);
    if (mprotect(mem_rw, alloc_size, PROT_READ | PROT_EXEC) != 0) {
        munmap(mem_rw, alloc_size);
        return NULL;
    }
#if defined(__APPLE__)
    sys_icache_invalidate(mem_rw, code_bytes);
#elif defined(__aarch64__) || defined(__ARM_NEON)
    __builtin___clear_cache((char *)mem_rw, (char *)mem_rw + code_bytes);
#endif
    *out_size = alloc_size;
    return mem_rw;
#endif
}

void dsl_menudet_free_exec_mem(void *mem, size_t size) {
#if defined(__EMSCRIPTEN__)
    (void)mem;
    (void)size;
#elif defined(_WIN32) || defined(_WIN64)
    (void)size;
    if (mem) {
        VirtualFree(mem, 0, MEM_RELEASE);
    }
#else
    if (mem && size > 0) {
        munmap(mem, size);
    }
#endif
}

void dsl_menudet_simd_free(me_dsl_compiled_program *p) {
    if (!p) {
        return;
    }
    dsl_menudet_fused_plan_free(p);
    dsl_menudet_free_exec_mem(p->jit_simd_mem, p->jit_simd_mem_size);
    p->jit_simd_mem = NULL;
    p->jit_simd_mem_size = 0;
    p->jit_simd_fn = NULL;
}

bool me_simd_dtype_info(me_dtype d, bool *is_float, int *sz) {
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

void me_simd_node_uses(const pj_arith_node *n, int *rem_uses) {
    if (n->kind == PJ_ARITH_NODE_UNARY && n->left >= 0) {
        rem_uses[n->left]++;
    } else if (n->kind == PJ_ARITH_NODE_BINARY) {
        if (n->left >= 0) {
            rem_uses[n->left]++;
        }
        if (n->op < 7 && n->right >= 0) {
            rem_uses[n->right]++;
        }
    } else if (n->kind == PJ_ARITH_NODE_COMPARE) {
        if (n->left >= 0) {
            rem_uses[n->left]++;
        }
        if (n->right >= 0) {
            rem_uses[n->right]++;
        }
    } else if (n->kind == PJ_ARITH_NODE_SELECT) {
        if (n->cond >= 0) {
            rem_uses[n->cond]++;
        }
        if (n->left >= 0) {
            rem_uses[n->left]++;
        }
        if (n->right >= 0) {
            rem_uses[n->right]++;
        }
    }
}

int me_simd_peak_live_inplace(const pj_arith_dag *dag, int max_regs, bool compare_uses_mask) {
    int rem[ME_PJ_ARITH_MAX_NODES] = {0};
    rem[dag->root] = 1;
    for (int i = 0; i < dag->count; i++) {
        const pj_arith_node *n = &dag->nodes[i];
        if (!n->uniform) {
            me_simd_node_uses(n, rem);
        }
    }
    int used = 0;
    int peak = 0;
    for (int i = 0; i < dag->count; i++) {
        const pj_arith_node *n = &dag->nodes[i];
        if (n->uniform) {
            continue;
        }
        if (compare_uses_mask && n->kind == PJ_ARITH_NODE_COMPARE) {
            continue;
        }
        bool reused = false;
        if (n->kind == PJ_ARITH_NODE_UNARY && !dag->nodes[n->left].uniform && rem[n->left] == 1) {
            reused = true;
        } else if (n->kind == PJ_ARITH_NODE_BINARY && n->op < 7 &&
                   !dag->nodes[n->left].uniform && rem[n->left] == 1 && n->left != n->right) {
            reused = true;
        } else if (n->kind == PJ_ARITH_NODE_BINARY && n->op < 7 &&
                   !dag->nodes[n->right].uniform && rem[n->right] == 1 && n->left != n->right) {
            reused = true;
        } else if (n->kind == PJ_ARITH_NODE_BINARY && n->op >= 7 &&
                   !dag->nodes[n->left].uniform && rem[n->left] == 1) {
            reused = true;
        } else if (!compare_uses_mask && n->kind == PJ_ARITH_NODE_SELECT &&
                   !dag->nodes[n->cond].uniform && rem[n->cond] == 1 &&
                   n->cond != n->left && n->cond != n->right) {
            reused = true;
        }
        /* Count the result and retire every dying input. Reuse only avoids a transient peak. */
        used++;
        if (!reused) {
            if (max_regs > 0 && used > max_regs) {
                return 999;
            }
            if (used > peak) {
                peak = used;
            }
        }
        if (n->kind == PJ_ARITH_NODE_UNARY && !dag->nodes[n->left].uniform) {
            if (--rem[n->left] == 0) {
                used--;
            }
        } else if (n->kind == PJ_ARITH_NODE_BINARY) {
            if (!dag->nodes[n->left].uniform && --rem[n->left] == 0) {
                used--;
            }
            if (n->op < 7 && !dag->nodes[n->right].uniform && --rem[n->right] == 0) {
                used--;
            }
        } else if (n->kind == PJ_ARITH_NODE_COMPARE) {
            if (!dag->nodes[n->left].uniform && --rem[n->left] == 0) {
                used--;
            }
            if (!dag->nodes[n->right].uniform && --rem[n->right] == 0) {
                used--;
            }
        } else if (n->kind == PJ_ARITH_NODE_SELECT) {
            if (compare_uses_mask) {
                const pj_arith_node *cn = &dag->nodes[n->cond];
                if (--rem[n->cond] == 0) {
                    if (!dag->nodes[cn->left].uniform && --rem[cn->left] == 0) {
                        used--;
                    }
                    if (!dag->nodes[cn->right].uniform && --rem[cn->right] == 0) {
                        used--;
                    }
                }
            } else if (!dag->nodes[n->cond].uniform && --rem[n->cond] == 0) {
                used--;
            }
            if (!dag->nodes[n->left].uniform && --rem[n->left] == 0) {
                used--;
            }
            if (!dag->nodes[n->right].uniform && --rem[n->right] == 0) {
                used--;
            }
        }
    }
    return (compare_uses_mask && peak <= 0) ? 1 : peak;
}

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__EMSCRIPTEN__)

const uint8_t ME_X64_IN_GPREGS[ME_X64_MAX_ARRAY_INPUTS] = {
    8, 9, 10, 3, 12, 13, 14, 15 /* r8, r9, r10, rbx, r12, r13, r14, r15 */
};

void x64_modrm_evex_disp(me_x64_buf *b, int reg, int base, int32_t disp, int scale_n) {
    int r = (reg & 7) << 3;
    int b3 = base & 7;
    if (disp == 0 && b3 != 5) {
        x64_e8(b, (uint8_t)(r | b3));
        if (b3 == 4) {
            x64_e8(b, 0x24);
        }
    } else if (scale_n > 0 && (disp % scale_n) == 0 &&
               (disp / scale_n) >= -128 && (disp / scale_n) <= 127) {
        x64_e8(b, (uint8_t)(0x40U | r | b3));
        if (b3 == 4) {
            x64_e8(b, 0x24);
        }
        x64_e8(b, (uint8_t)(int8_t)(disp / scale_n));
    } else {
        x64_e8(b, (uint8_t)(0x80U | r | b3));
        if (b3 == 4) {
            x64_e8(b, 0x24);
        }
        x64_e32(b, (uint32_t)disp);
    }
}

void x64_modrm_disp(me_x64_buf *b, int reg, int base, int32_t disp) {
    x64_modrm_evex_disp(b, reg, base, disp, 1);
}

void x64_modrm_sib(me_x64_buf *b, int reg, int base, int idx, int scale_bits) {
    int r = (reg & 7) << 3;
    int b3 = base & 7;
    uint8_t sib = (uint8_t)((scale_bits << 6) | ((idx & 7) << 3) | b3);
    if (b3 == 5) {
        x64_e8(b, (uint8_t)(0x44U | r));
        x64_e8(b, sib);
        x64_e8(b, 0x00);
    } else {
        x64_e8(b, (uint8_t)(0x04U | r));
        x64_e8(b, sib);
    }
}

void x64_g_push(me_x64_buf *b, int r) {
    if (r >= 8) {
        x64_e8(b, 0x41);
    }
    x64_e8(b, (uint8_t)(0x50 + (r & 7)));
}

void x64_g_pop(me_x64_buf *b, int r) {
    if (r >= 8) {
        x64_e8(b, 0x41);
    }
    x64_e8(b, (uint8_t)(0x58 + (r & 7)));
}

void x64_g_mov_rr(me_x64_buf *b, int dst, int src) {
    x64_rex(b, 1, src, 0, dst);
    x64_e8(b, 0x89);
    x64_modrm_rr(b, src, dst);
}

void x64_g_mov_r64_imm(me_x64_buf *b, int dst, uint64_t val) {
    if (val == 0) {
        x64_rex(b, 0, dst, 0, dst);
        x64_e8(b, 0x31);
        x64_modrm_rr(b, dst, dst);
    } else if (val <= 0xFFFFFFFFULL) {
        x64_rex(b, 0, 0, 0, dst);
        x64_e8(b, (uint8_t)(0xB8 + (dst & 7)));
        x64_e32(b, (uint32_t)val);
    } else {
        x64_rex(b, 1, 0, 0, dst);
        x64_e8(b, (uint8_t)(0xB8 + (dst & 7)));
        x64_e64(b, val);
    }
}

void x64_g_mov_r32_imm(me_x64_buf *b, int dst, uint32_t val) {
    if (val == 0) {
        x64_rex(b, 0, dst, 0, dst);
        x64_e8(b, 0x31);
        x64_modrm_rr(b, dst, dst);
    } else {
        x64_rex(b, 0, 0, 0, dst);
        x64_e8(b, (uint8_t)(0xB8 + (dst & 7)));
        x64_e32(b, val);
    }
}

void x64_g_load_r64_disp(me_x64_buf *b, int dst, int base, int32_t disp) {
    x64_rex(b, 1, dst, 0, base);
    x64_e8(b, 0x8B);
    x64_modrm_disp(b, dst, base, disp);
}

void x64_g_load_u8_sib(me_x64_buf *b, int dst, int base, int idx) {
    x64_rex(b, 0, dst, idx, base);
    x64_e8(b, 0x0F);
    x64_e8(b, 0xB6);
    x64_modrm_sib(b, dst, base, idx, 0);
}

void x64_g_store_u8_disp(me_x64_buf *b, int base, int32_t disp, int src) {
    if (src >= 4 || base >= 8) {
        x64_rex(b, 0, src, 0, base);
    }
    x64_e8(b, 0x88);
    x64_modrm_disp(b, src, base, disp);
}

void x64_g_store_u8_sib(me_x64_buf *b, int base, int idx, int src) {
    if (src >= 4 || idx >= 8 || base >= 8) {
        x64_rex(b, 0, src, idx, base);
    }
    x64_e8(b, 0x88);
    x64_modrm_sib(b, src, base, idx, 0);
}

static void x64_g_alu_r64_imm(me_x64_buf *b, int ext, int dst, int32_t imm) {
    x64_rex(b, 1, 0, 0, dst);
    if (imm >= -128 && imm <= 127) {
        x64_e8(b, 0x83);
        x64_modrm_rr(b, ext, dst);
        x64_e8(b, (uint8_t)(int8_t)imm);
    } else {
        x64_e8(b, 0x81);
        x64_modrm_rr(b, ext, dst);
        x64_e32(b, (uint32_t)imm);
    }
}

void x64_g_add_r64_imm(me_x64_buf *b, int dst, int32_t imm) {
    x64_g_alu_r64_imm(b, 0, dst, imm);
}

void x64_g_sub_r64_imm(me_x64_buf *b, int dst, int32_t imm) {
    x64_g_alu_r64_imm(b, 5, dst, imm);
}

void x64_g_cmp_r64_imm(me_x64_buf *b, int r, int32_t imm) {
    x64_g_alu_r64_imm(b, 7, r, imm);
}

void x64_g_cmp_r64_rr(me_x64_buf *b, int r1, int r2) {
    x64_rex(b, 1, r2, 0, r1);
    x64_e8(b, 0x39);
    x64_modrm_rr(b, r2, r1);
}

void x64_g_test_rr(me_x64_buf *b, int W, int r1, int r2) {
    x64_rex(b, W, r2, 0, r1);
    x64_e8(b, 0x85);
    x64_modrm_rr(b, r2, r1);
}

int x64_g_jcc_rel32(me_x64_buf *b, uint8_t cc) {
    x64_e8(b, 0x0F);
    x64_e8(b, (uint8_t)(0x80U + cc));
    int pos = b->len;
    x64_e32(b, 0);
    return pos;
}

int x64_g_jmp_rel32(me_x64_buf *b) {
    x64_e8(b, 0xE9);
    int pos = b->len;
    x64_e32(b, 0);
    return pos;
}

#endif
