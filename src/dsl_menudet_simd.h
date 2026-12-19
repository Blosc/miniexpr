/*********************************************************************
  Blosc - Blocked Shuffling and Compression Library

  Copyright (c) 2025-2026  Blosc Development Team <blosc@blosc.org>
  https://blosc.org
  License: BSD 3-Clause (see LICENSE.txt)

  See LICENSE.txt for details about copyright and rights to use.
**********************************************************************/

#ifndef MINIEXPR_DSL_MENUDET_SIMD_H
#define MINIEXPR_DSL_MENUDET_SIMD_H

#include "dsl_compile_internal.h"
#include "functions.h"
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define ME_PJ_ARITH_MAX_NODES 128

typedef enum {
    PJ_ARITH_NODE_VAR,
    PJ_ARITH_NODE_UNIFORM_VAR,
    PJ_ARITH_NODE_UNIFORM_CONVERSION,
    PJ_ARITH_NODE_ARRAY_CONVERT,
    PJ_ARITH_NODE_LITERAL,
    PJ_ARITH_NODE_UNARY,
    PJ_ARITH_NODE_BINARY,
    PJ_ARITH_NODE_COMPARE,
    PJ_ARITH_NODE_SELECT
} pj_arith_node_kind;

typedef struct {
    const me_expr *expr;
    pj_arith_node_kind kind;
    /* unary: 0=neg, 1=fabs, 2=sqrt, 3=bitnot
     * binary: 0=add, 1=sub, 2=mul, 3=div, 4=bitand, 5=bitor, 6=bitxor, 7=shl, 8=shr
     * compare: me_cmp_kind */
    int op;
    int left;           /* operand 0 / SELECT true branch */
    int right;          /* operand 1 / SELECT false branch */
    int cond;           /* SELECT condition node index (COMPARE), else -1 */
    bool uniform;
    int uses;
    int temp_slot;
    int var_index;
    int scalar_id;
    me_dtype src_dtype; /* source dtype for UNIFORM_CONVERSION / ARRAY_CONVERT */
    uint64_t lit_bits;  /* exact IEEE-754 bits (float) or 2's-complement bits (int) */
} pj_arith_node;

typedef struct {
    pj_arith_node nodes[ME_PJ_ARITH_MAX_NODES];
    int count;
    int root;
    int ntemps;
    int nnodes;
    int uniform_ops;
    me_dtype dtype;
    const char *carrier;
    const char *carrier_type;
    const char *var_type;
    int strip;
} pj_arith_dag;

static inline bool dsl_menudet_simd_env_enabled(const char *arch_env) {
    const char *env = getenv("ME_DSL_JIT_SIMD_FUSED");
    if (env && strcmp(env, "0") == 0) {
        return false;
    }
    if (arch_env) {
        env = getenv(arch_env);
        if (env && strcmp(env, "0") == 0) {
            return false;
        }
    }
    return true;
}

/* Returns true and populates program->jit_simd_fn / jit_simd_mem /
 * jit_simd_mem_size and program->jit_kernel_fn when eligible. */
bool dsl_menudet_try_emit_simd(me_dsl_compiled_program *program, const pj_arith_dag *dag);

/* Releases executable memory owned by program->jit_simd_mem, if any. */
void dsl_menudet_simd_free(me_dsl_compiled_program *program);

/* Convenience entry point matching the compiled program's straight-line
 * arithmetic block directly and emitting fused SIMD when eligible. */
bool dsl_menudet_try_prepare_simd(me_dsl_compiled_program *program);

#endif
